//! Muon for hidden matrices, AdamW for the input and output layers.
//!
//! Layers of equal shape are stored back to back and updated as one batch, which keeps the
//! number of GPU calls small.

use anyhow::{Result, ensure};
use cubecl::prelude::*;
use goofppo_model::{NetSpec, Weights};
use serde::{Deserialize, Serialize};

use crate::{
    gpu::{Buf, Gpu, LANES, Mat},
    kernels as k,
    net::WeightSet,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OptimKind {
    /// Muon on hidden layers, AdamW on the first and last.
    Muon,
    /// AdamW everywhere.
    Adamw,
}

/// The `[optimizer]` section of the config file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OptimConfig {
    pub kind: OptimKind,
    pub beta1: f32,
    pub beta2: f32,
    /// Shrinks AdamW weights toward zero.
    pub weight_decay: f32,
    pub muon_momentum: f32,
    /// Newton-Schulz rounds. More makes the step closer to orthogonal.
    pub muon_rounds: usize,
    /// Learning rate of the Muon layers, relative to `ppo.learning_rate`.
    pub muon_scale: f32,
    pub muon_weight_decay: f32,
    /// Limit on the length of the whole gradient.
    pub max_grad_norm: f32,
}

impl Default for OptimConfig {
    fn default() -> Self {
        Self {
            kind: OptimKind::Muon,
            beta1: 0.9,
            beta2: 0.999,
            weight_decay: 0.0,
            muon_momentum: 0.95,
            muon_rounds: 5,
            muon_scale: 1.0,
            muon_weight_decay: 0.0,
            max_grad_norm: 0.5,
        }
    }
}

struct Group {
    rows: usize,
    cols: usize,
    layers: Vec<usize>,
    muon: bool,
    w: Buf,
    fast: Buf,
    g: Buf,
    m: Buf,
    /// AdamW's second moment.
    v: Option<Buf>,
}

/// Everything needed to continue training exactly where it stopped.
#[derive(Clone, Default)]
pub struct OptimState {
    pub steps: u64,
    /// First and second moments, by layer. The second is empty for Muon layers.
    pub m: Weights,
    pub v: Weights,
}

struct Scratch {
    dir: Buf,
    x: Buf,
    next: Buf,
    gram: Buf,
    gram2: Buf,
    poly: Buf,
    squares: Buf,
}

pub struct Optimizer {
    pub cfg: OptimConfig,
    groups: Vec<Group>,
    /// Where each layer lives: group and position.
    place: Vec<(usize, usize)>,
    scratch: Option<Scratch>,
    squares: Buf,
    factor: Buf,
    /// Sum of gradient norms since the last read.
    pub norm_log: Buf,
    pub steps: u64,
}

impl Optimizer {
    pub fn new(gpu: &Gpu, spec: &NetSpec, cfg: &OptimConfig, weights: &Weights) -> Result<Self> {
        let mut groups: Vec<(usize, usize, bool, Vec<usize>)> = Vec::new();
        for (i, l) in spec.layers.iter().enumerate() {
            // Muon suits matrices between hidden layers. The input and output layers are not that.
            let muon = cfg.kind == OptimKind::Muon && l.prev.is_some() && l.activation.is_some();
            match groups.iter_mut().find(|g| (g.0, g.1, g.2) == (l.inputs, l.cols(), muon)) {
                Some(g) => g.3.push(i),
                None => groups.push((l.inputs, l.cols(), muon, vec![i])),
            }
        }
        let mut place = vec![(0, 0); spec.layers.len()];
        let groups: Vec<Group> = groups
            .into_iter()
            .enumerate()
            .map(|(gi, (rows, cols, muon, layers))| {
                for (j, &l) in layers.iter().enumerate() {
                    place[l] = (gi, j);
                }
                let n = rows * cols * layers.len();
                let m = gpu.floats(n);
                gpu.zero(&m);
                let v = (!muon).then(|| {
                    let v = gpu.floats(n);
                    gpu.zero(&v);
                    v
                });
                Group { rows, cols, layers, muon, w: gpu.floats(n), fast: gpu.halves(n), g: gpu.floats(n), m, v }
            })
            .collect();
        let most = |f: &dyn Fn(&Group) -> usize| groups.iter().filter(|g| g.muon).map(f).max().unwrap_or(0);
        let (full, side) = (most(&|g| g.w.len), most(&|g| g.rows.min(g.cols).pow(2) * g.layers.len()));
        let scratch = (full > 0).then(|| Scratch {
            dir: gpu.floats(full),
            x: gpu.halves(full),
            next: gpu.halves(full),
            gram: gpu.halves(side),
            gram2: gpu.halves(side),
            poly: gpu.halves(side),
            squares: gpu.floats(spec.layers.len()),
        });
        let norm_log = gpu.floats(1);
        gpu.zero(&norm_log);
        let out = Self {
            cfg: cfg.clone(),
            groups,
            place,
            scratch,
            squares: gpu.floats(spec.layers.len()),
            factor: gpu.floats(1),
            norm_log,
            steps: 0,
        };
        out.load_weights(gpu, weights)?;
        Ok(out)
    }

    fn part(&self, layer: usize, of: impl Fn(&Group) -> &Buf) -> Buf {
        let (g, j) = self.place[layer];
        let group = &self.groups[g];
        let n = group.rows * group.cols;
        of(group).slice(j * n, n)
    }

    /// The working copies the network reads. They follow every step.
    pub fn weight_set(&self) -> WeightSet {
        WeightSet::whole((0..self.place.len()).map(|i| self.part(i, |g| &g.fast)).collect())
    }
    pub fn grads(&self) -> Vec<Buf> {
        (0..self.place.len()).map(|i| self.part(i, |g| &g.g)).collect()
    }
    pub fn weights(&self) -> Vec<Buf> {
        (0..self.place.len()).map(|i| self.part(i, |g| &g.w)).collect()
    }

    pub fn load_weights(&self, gpu: &Gpu, weights: &Weights) -> Result<()> {
        ensure!(weights.len() == self.place.len(), "the checkpoint has a different number of layers");
        for (i, w) in weights.iter().enumerate() {
            let buf = self.part(i, |g| &g.w);
            ensure!(buf.len == w.len(), "layer {i} of the checkpoint has a different size");
            gpu.write(&buf, w);
            gpu.write_halves(&self.part(i, |g| &g.fast), w);
        }
        Ok(())
    }

    pub fn state(&self, gpu: &Gpu) -> Result<OptimState> {
        let mut out = OptimState { steps: self.steps, ..Default::default() };
        for i in 0..self.place.len() {
            out.m.push(gpu.read(&self.part(i, |g| &g.m)).wait()?);
            let has_v = self.groups[self.place[i].0].v.is_some();
            out.v.push(if has_v { gpu.read(&self.part(i, |g| g.v.as_ref().unwrap())).wait()? } else { Vec::new() });
        }
        Ok(out)
    }

    pub fn load_state(&mut self, gpu: &Gpu, state: &OptimState) -> Result<()> {
        ensure!(state.m.len() == self.place.len(), "the optimizer state has a different number of layers");
        for i in 0..self.place.len() {
            let has_v = self.groups[self.place[i].0].v.is_some();
            // A layer that switched between Muon and AdamW starts its averages over.
            if has_v == state.v[i].is_empty() {
                continue;
            }
            gpu.write(&self.part(i, |g| &g.m), &state.m[i]);
            if has_v {
                gpu.write(&self.part(i, |g| g.v.as_ref().unwrap()), &state.v[i]);
            }
        }
        self.steps = state.steps;
        Ok(())
    }

    /// Apply the summed gradients. `average` turns the sum into a mean.
    pub fn step(&mut self, gpu: &Gpu, lr: f32, average: f32) -> Result<()> {
        self.steps += 1;
        let c = &gpu.client;
        let cfg = &self.cfg;
        let mut first = 0;
        for g in &self.groups {
            self.sum_squares(gpu, &g.g, g, &self.squares, first);
            first += g.layers.len() as u32;
        }
        let one = (CubeCount::Static(1, 1, 1), CubeDim::new_1d(1));
        unsafe {
            k::clip_factor::launch_unchecked(c, one.0, one.1, self.squares.arg(), self.factor.arg(), self.norm_log.arg(), first, average, cfg.max_grad_norm)
        };
        for g in &self.groups {
            let (count, dim) = gpu.per_item(g.w.len / LANES);
            if let Some(v) = &g.v {
                let t = self.steps.min(1_000_000) as i32;
                let (fix1, fix2) = (1.0 / (1.0 - cfg.beta1.powi(t)), 1.0 / (1.0 - cfg.beta2.powi(t)));
                unsafe {
                    k::adamw::launch_unchecked(
                        c, count, dim, LANES, g.w.arg(), g.fast.arg(), g.m.arg(), v.arg(), g.g.arg(), self.factor.arg(), lr, cfg.weight_decay, cfg.beta1,
                        cfg.beta2, fix1, fix2, gpu.half,
                    )
                };
            } else {
                self.muon(gpu, g, lr * cfg.muon_scale)?;
            }
        }
        Ok(())
    }

    fn sum_squares(&self, gpu: &Gpu, data: &Buf, g: &Group, out: &Buf, first: u32) {
        let count = CubeCount::Static(g.layers.len() as u32, 1, 1);
        let lines = (g.rows * g.cols / LANES) as u32;
        unsafe { k::sum_squares::launch_unchecked(&gpu.client, count, CubeDim::new_1d(256), LANES, data.arg(), out.arg(), first, lines) };
    }

    /// Momentum, then Newton-Schulz rounds that push every singular value toward 1.
    fn muon(&self, gpu: &Gpu, g: &Group, lr: f32) -> Result<()> {
        let c = &gpu.client;
        let batch = g.layers.len();
        let (n, side) = (g.w.len, g.rows.min(g.cols));
        let s = self.scratch.as_ref().expect("Muon groups have scratch space");
        let dir = s.dir.slice(0, n);
        let (mut x, mut next) = (s.x.slice(0, n), s.next.slice(0, n));
        let square = side * side * batch;
        let (gram, gram2, poly) = (s.gram.slice(0, square), s.gram2.slice(0, square), s.poly.slice(0, square));
        let (count, dim) = gpu.per_item(n / LANES);
        let lines = (g.rows * g.cols / LANES) as u32;
        unsafe {
            k::muon_momentum::launch_unchecked(
                c, count.clone(), dim, LANES, g.m.arg(), g.g.arg(), dir.arg(), self.factor.arg(), self.cfg.muon_momentum,
            )
        };
        self.sum_squares(gpu, &dir, g, &s.squares, 0);
        unsafe { k::muon_normalize::launch_unchecked(c, count.clone(), dim, LANES, dir.arg(), s.squares.arg(), x.arg(), lines, gpu.half) };
        let wide = g.rows <= g.cols;
        for _ in 0..self.cfg.muon_rounds {
            let m = Mat::new(&x, g.rows, g.cols);
            // Work on the smaller side.
            if wide {
                gpu.matmul(batch, m, m.t(), &gram)?;
            } else {
                gpu.matmul(batch, m.t(), m, &gram)?;
            }
            let gm = Mat::new(&gram, side, side);
            gpu.matmul(batch, gm, gm, &gram2)?;
            let (pc, pd) = gpu.per_item(square);
            // Coefficients from the original Muon write-up by Keller Jordan.
            unsafe {
                k::muon_polynomial::launch_unchecked(c, pc, pd, gram.arg(), gram2.arg(), poly.arg(), 3.4445, -4.7750, 2.0315, side as u32, gpu.half)
            };
            let p = Mat::new(&poly, side, side);
            if wide {
                gpu.matmul(batch, p, m, &next)?;
            } else {
                gpu.matmul(batch, m, p, &next)?;
            }
            std::mem::swap(&mut x, &mut next);
        }
        // Scaled so one learning rate fits both optimizers: a typical entry moves by 0.2 lr.
        let step = lr * 0.2 * (g.rows.max(g.cols) as f32).sqrt();
        let shrink = 1.0 - lr * self.cfg.muon_weight_decay;
        unsafe { k::muon_apply::launch_unchecked(c, count, dim, LANES, g.w.arg(), g.fast.arg(), x.arg(), step, shrink, gpu.half) };
        Ok(())
    }
}
