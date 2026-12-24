use std::sync::Arc;

use anyhow::{Result, ensure};
use cubecl::prelude::*;
use goofppo_model::{Head, NetSpec, Weights};

use crate::{
    actor::Actor,
    gpu::{Buf, Gpu, LANES},
    kernels::{self as k, LossScalarsLaunch, STATS},
    net::{Net, Pass, WeightSet},
    optim::{OptimConfig, OptimState, Optimizer},
};

/// Keeps small per-sample gradients inside the range of `f16`.
const GRAD_SCALE: f32 = 16.0;

/// Most rows to push through the network at once while learning. What a layer reads and writes
/// then mostly fits in the cache of the GPU, which is much faster than its main memory.
pub const SLICE: usize = 8192;

/// How many equal slices of at most `slice` rows to work through a minibatch in.
fn slices(rows: usize, slice: usize) -> usize {
    let least = rows.div_ceil(slice);
    (least..least * 2).find(|n| rows.is_multiple_of(n * 64)).unwrap_or(1)
}

/// How much memory to set aside.
#[derive(Clone, Copy, Debug)]
pub struct Sizes {
    /// Observations the sample store can hold, including replay and spare rows.
    pub samples: usize,
    /// Rows per minibatch, self-imitation rows included.
    pub batch: usize,
    /// Most players that decide together.
    pub seats: usize,
}

/// Loss weights for one update.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LossConfig {
    pub learning_rate: f32,
    pub clip: f32,
    pub entropy: f32,
    pub value: f32,
    pub sil_policy: f32,
    pub sil_value: f32,
}

/// Averages over one update.
#[derive(Clone, Copy, Debug, Default)]
pub struct TrainStats {
    pub kl: f32,
    pub clipped: f32,
    /// 1 = uniform over the allowed actions, 0 = always the same action.
    pub entropy: f32,
    pub value_error: f32,
    pub sil_gain: f32,
    pub grad_norm: f32,
}

pub struct Learner {
    pub gpu: Arc<Gpu>,
    /// Plays the games. It changes with [`Learner::publish`], and while the GPU is shared after
    /// every step.
    pub actor: Arc<Actor>,
    net: Net,
    optim: Optimizer,
    live: WeightSet,
    grads: Vec<Buf>,
    sizes: Sizes,
    /// Most rows at once. It changes the speed and nothing else.
    pub slice: usize,
    obs: Buf,
    ints: Buf,
    floats: Buf,
    row_stats: Buf,
    ema: Option<Vec<Buf>>,
}

impl Learner {
    pub fn new(gpu: Gpu, spec: &NetSpec, optim: &OptimConfig, sizes: Sizes, weights: &Weights) -> Result<Self> {
        ensure!(sizes.batch.is_multiple_of(64), "the minibatch size must be a multiple of 64");
        let optim = Optimizer::new(&gpu, spec, optim, weights)?;
        let rows = sizes.batch;
        let gpu = Arc::new(gpu);
        let live = optim.weight_set();
        let obs = gpu.halves(sizes.samples * spec.obs);
        let actor = Arc::new(Actor::new(gpu.clone(), spec, sizes.seats, obs.clone()));
        actor.follow(&live);
        Ok(Self {
            net: Net::new(&gpu, spec, rows),
            live,
            grads: optim.grads(),
            obs,
            actor,
            ints: gpu.words(sizes.samples * 4),
            floats: gpu.floats(sizes.samples * 4),
            row_stats: gpu.floats(rows * STATS),
            ema: None,
            optim,
            sizes,
            slice: SLICE,
            gpu,
        })
    }

    /// Play with the current network from now on.
    pub fn publish(&self) {
        self.actor.follow(&self.live);
    }

    pub fn spec(&self) -> &NetSpec {
        &self.net.spec
    }

    /// Store `[action, mask, mask, mask]` and `[log-prob, advantage, return, weight]` from `row` on.
    pub fn store_samples(&self, row: usize, ints: &[[u32; 4]], floats: &[[f32; 4]]) {
        self.gpu.write(&self.ints.slice(row * 4, ints.len() * 4), bytemuck::cast_slice::<_, u32>(ints));
        self.gpu.write(&self.floats.slice(row * 4, floats.len() * 4), bytemuck::cast_slice::<_, f32>(floats));
    }

    /// What the current network makes of the stored rows from `base` on: the critic's prediction
    /// for all `rows` of them, and the log-probability of the action taken in the first `moves`.
    pub fn review(&self, base: usize, moves: usize, rows: usize, ints: &[[u32; 4]]) -> Result<(Vec<f32>, Vec<f32>)> {
        let gpu = &self.gpu;
        let spec = &self.net.spec;
        gpu.write(&self.ints.slice(base * 4, ints.len() * 4), bytemuck::cast_slice::<_, u32>(ints));
        let n = self.slice.min(self.sizes.batch).min(self.sizes.samples);
        let (values, logps) = (gpu.floats(self.sizes.samples), gpu.floats(self.sizes.samples));
        for start in (0..rows).step_by(n) {
            let first = (base + start).min(self.sizes.samples - n);
            self.net.forward(gpu, &self.live, &self.obs.slice(first * spec.obs, n * spec.obs), n, Pass::Both)?;
            let (count, dim) = gpu.per_row(n);
            let cols = |h| spec.layers[spec.output(h)].units as u32;
            let known = (base + moves).saturating_sub(first).min(n);
            unsafe {
                k::read_value::launch_unchecked(
                    &gpu.client, count.clone(), dim, self.net.output(Head::Critic, n).arg(), values.arg(), first as u32, n as u32, cols(Head::Critic),
                );
                k::read_logp::launch_unchecked(
                    &gpu.client, count, dim, self.net.output(Head::Policy, n).arg(), self.ints.arg(), logps.arg(), first as u32, known as u32,
                    spec.actions as u32, cols(Head::Policy),
                )
            };
        }
        Ok((gpu.read(&values.slice(base, rows)).wait()?, gpu.read(&logps.slice(base, moves)).wait()?))
    }

    /// Copy stored rows, given as `[from, to]` pairs. Used to keep good samples for replay.
    pub fn move_rows(&self, pairs: &[[u32; 2]]) {
        if pairs.is_empty() {
            return;
        }
        let gpu = &self.gpu;
        let index = Buf { handle: gpu.client.create_from_slice(bytemuck::cast_slice(pairs)), len: pairs.len() * 2, elem: self.ints.elem };
        for (buf, cols) in [(&self.obs, self.net.spec.obs), (&self.ints, 4), (&self.floats, 4)] {
            let lines = cols / LANES;
            let (count, dim) = gpu.per_item(pairs.len() * lines);
            unsafe { k::move_rows::launch_unchecked(&gpu.client, count, dim, LANES, buf.arg(), index.arg(), pairs.len() as u32, lines as u32, buf.elem) };
        }
    }

    fn minibatch(&mut self, index: &Buf, loss: &LossConfig, average: f32, slot: u32, stats: &Buf) -> Result<()> {
        // Slices only change how much is in memory at once. Their gradients add up to those of
        // the whole minibatch, and there is one optimizer step for all of them.
        let rows = index.len / slices(index.len, self.slice);
        for start in (0..index.len).step_by(rows) {
            self.add_gradients(&index.slice(start, rows), loss, start)?;
        }
        let gpu = &self.gpu;
        let (one, dim) = (CubeCount::Static(1, 1, 1), CubeDim::new_1d(256));
        unsafe { k::sum_stats::launch_unchecked(&gpu.client, one, dim, self.row_stats.arg(), stats.arg(), index.len as u32, slot) };
        self.optim.step(gpu, loss.learning_rate, average)
    }

    /// Gradients of the rows in `index`, which are `start` rows into their minibatch.
    fn add_gradients(&self, index: &Buf, loss: &LossConfig, start: usize) -> Result<()> {
        let gpu = &self.gpu;
        let spec = &self.net.spec;
        let rows = index.len;
        let lines = spec.obs / LANES;
        let (count, dim) = gpu.per_item(rows * lines);
        unsafe {
            k::gather::launch_unchecked(&gpu.client, count, dim, LANES, self.obs.arg(), index.arg(), self.net.input.arg(), rows as u32, lines as u32, gpu.half)
        };
        self.net.forward(gpu, &self.live, &self.net.input, rows, Pass::Both)?;
        let (count, dim) = gpu.per_row(rows);
        let scalars = LossScalarsLaunch::new(loss.clip, loss.entropy, loss.value, loss.sil_policy, loss.sil_value, GRAD_SCALE);
        let cols = |h| spec.layers[spec.output(h)].units as u32;
        unsafe {
            k::loss::launch_unchecked(
                &gpu.client,
                count,
                dim,
                self.net.output(Head::Policy, rows).arg(),
                self.net.output(Head::Critic, rows).arg(),
                index.arg(),
                self.ints.arg(),
                self.floats.arg(),
                self.net.d_logits.arg(),
                self.net.d_value.arg(),
                self.row_stats.slice(start * STATS, rows * STATS).arg(),
                rows as u32,
                scalars,
                spec.actions as u32,
                cols(Head::Policy),
                cols(Head::Critic),
                gpu.half,
            )
        };
        self.net.backward(gpu, &self.live, rows, &self.grads, start > 0)
    }

    /// One gradient step per entry of `index` split into chunks of `batch` rows.
    /// `ppo_rows` is how many rows of each chunk are fresh samples, which sets the average.
    pub fn train(&mut self, index: &[u32], batch: usize, ppo_rows: usize, loss: &LossConfig) -> Result<TrainStats> {
        ensure!(batch <= self.sizes.batch && index.len().is_multiple_of(batch), "minibatches must be whole");
        let steps = index.len() / batch;
        if steps == 0 {
            return Ok(TrainStats::default());
        }
        let all = Buf { handle: self.gpu.client.create_from_slice(bytemuck::cast_slice(index)), len: index.len(), elem: self.ints.elem };
        let stats = self.gpu.floats(steps * STATS);
        self.gpu.zero(&self.optim.norm_log);
        let average = 1.0 / (ppo_rows as f32 * GRAD_SCALE);
        for i in 0..steps {
            self.minibatch(&all.slice(i * batch, batch), loss, average, i as u32, &stats)?;
            // Whoever is playing meanwhile should do it with the latest network.
            if self.gpu.is_shared() {
                self.publish();
            }
        }
        let norm = self.gpu.read::<f32>(&self.optim.norm_log).wait()?[0];
        let rows = self.gpu.read::<f32>(&stats).wait()?;
        let mut sum = [0.0f64; STATS];
        for row in rows.chunks_exact(STATS) {
            for (s, v) in sum.iter_mut().zip(row) {
                *s += *v as f64;
            }
        }
        let ppo = sum[6].max(1.0);
        Ok(TrainStats {
            kl: (sum[0] / ppo) as f32,
            clipped: (sum[1] / ppo) as f32,
            entropy: (sum[2] / ppo) as f32,
            value_error: (sum[3] / ppo) as f32,
            sil_gain: (sum[5] / sum[7].max(1.0)) as f32,
            grad_norm: norm / steps as f32,
        })
    }

    pub fn weights(&self) -> Result<Weights> {
        self.optim.weights().iter().map(|b| self.gpu.read(b).wait()).collect()
    }
    pub fn load_weights(&self, weights: &Weights) -> Result<()> {
        self.optim.load_weights(&self.gpu, weights)
    }
    pub fn optimizer_state(&self) -> Result<OptimState> {
        self.optim.state(&self.gpu)
    }
    pub fn load_optimizer_state(&mut self, state: &OptimState) -> Result<()> {
        self.optim.load_state(&self.gpu, state)
    }

    /// Start a slow-moving average of the weights, from `start` or from the current ones.
    pub fn enable_ema(&mut self, start: &Weights) {
        let bufs: Vec<Buf> = start
            .iter()
            .map(|w| {
                let b = self.gpu.floats(w.len());
                self.gpu.write(&b, w);
                b
            })
            .collect();
        self.ema = Some(bufs);
    }
    pub fn update_ema(&self, rate: f32) {
        let Some(ema) = &self.ema else { return };
        for (avg, w) in ema.iter().zip(self.optim.weights()) {
            let (count, dim) = self.gpu.per_item(w.len / LANES);
            unsafe { k::ema::launch_unchecked(&self.gpu.client, count, dim, LANES, avg.arg(), w.arg(), rate) };
        }
    }
    pub fn ema_weights(&self) -> Result<Option<Weights>> {
        self.ema.as_ref().map(|e| e.iter().map(|b| self.gpu.read(b).wait()).collect()).transpose()
    }

    /// Summed gradients of one minibatch, without updating. For tests.
    #[doc(hidden)]
    pub fn debug_gradients(&mut self, index: &[u32], loss: &LossConfig) -> Result<Weights> {
        let n = index.len();
        let all = Buf { handle: self.gpu.client.create_from_slice(bytemuck::cast_slice(index)), len: n, elem: self.ints.elem };
        let stats = self.gpu.floats(STATS);
        let still = LossConfig { learning_rate: 0.0, ..*loss };
        self.minibatch(&all, &still, 1.0, 0, &stats)?;
        let grads: Result<Weights> = self.grads.iter().map(|g| self.gpu.read::<f32>(g).wait()).collect();
        Ok(grads?.into_iter().map(|g| g.into_iter().map(|v| v / GRAD_SCALE).collect()).collect())
    }
}
