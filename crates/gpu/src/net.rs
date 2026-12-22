//! Forward and backward passes, written out by hand over fixed buffers.

use anyhow::Result;
use goofppo_model::{Head, NetSpec, Weights};

use crate::{
    gpu::{Buf, Gpu, LANES, Mat},
    kernels as k,
};

/// Weight gradients are worked out in this many parts at once, each from its share of the rows.
/// Few weights and many rows would otherwise leave most of the GPU without work.
const PARTS: usize = 4;

/// Working-precision weights for the layers a pass needs, for one or more networks at once.
/// Cloning copies the reference, not the weights.
#[derive(Clone)]
pub struct WeightSet {
    /// Indexed like `NetSpec::layers`. Each buffer holds the networks one after the other.
    layers: Vec<Option<Buf>>,
    count: usize,
}

impl WeightSet {
    pub(crate) fn whole(layers: Vec<Buf>) -> Self {
        Self { layers: layers.into_iter().map(Some).collect(), count: 1 }
    }
    /// Several networks that share every matrix multiply. Holds only what choosing actions needs.
    pub fn policies(gpu: &Gpu, spec: &NetSpec, networks: &[&Weights]) -> Self {
        let count = networks.len();
        let set = Self { layers: spec.layers.iter().map(|l| (l.head != Head::Critic).then(|| gpu.halves(count * l.len()))).collect(), count };
        networks.iter().enumerate().for_each(|(i, w)| set.replace(gpu, i, w));
        set
    }
    /// Room for a copy of one network.
    pub(crate) fn blank(gpu: &Gpu, spec: &NetSpec) -> Self {
        Self::whole(spec.layers.iter().map(|l| gpu.halves(l.len())).collect())
    }
    pub(crate) fn copy_from(&self, gpu: &Gpu, other: &WeightSet) {
        for (to, from) in self.layers.iter().flatten().zip(other.layers.iter().flatten()) {
            let (count, dim) = gpu.per_item(to.len / LANES);
            unsafe { k::copy::launch_unchecked(&gpu.client, count, dim, LANES, from.arg(), to.arg(), gpu.half) };
        }
    }
    /// Swap out one of the networks.
    pub fn replace(&self, gpu: &Gpu, at: usize, weights: &Weights) {
        for (buf, w) in self.layers.iter().zip(weights) {
            if let Some(buf) = buf {
                gpu.write_halves(&buf.slice(at * w.len(), w.len()), w);
            }
        }
    }
    fn get(&self, i: usize) -> &Buf {
        self.layers[i].as_ref().expect("layer was not uploaded")
    }
}

/// Buffers for a batch of up to `rows` observations.
pub struct Net {
    pub spec: NetSpec,
    rows: usize,
    /// Gathered minibatch input.
    pub input: Buf,
    /// Before and after each activation. Output layers only have `z`, in full precision.
    z: Vec<Buf>,
    y: Vec<Buf>,
    /// Loss gradients at the two outputs.
    pub d_logits: Buf,
    pub d_value: Buf,
    /// One layer's `dL/dz` at a time.
    dz: Buf,
    /// `dL/dy` along the current branch, and where each branch meets the shared layers.
    dy: Buf,
    joint: [Buf; 2],
    /// One layer's weight gradients, before the parts are added up.
    parts: Buf,
}

#[derive(Clone, Copy, PartialEq)]
pub enum Pass {
    Policy,
    Critic,
    Both,
}

impl Pass {
    fn needs(self, head: Head) -> bool {
        match head {
            Head::Shared => true,
            Head::Policy => self != Pass::Critic,
            Head::Critic => self != Pass::Policy,
        }
    }
}

impl Net {
    pub fn new(gpu: &Gpu, spec: &NetSpec, rows: usize) -> Self {
        let widest_z = spec.layers.iter().map(|l| l.cols()).max().unwrap();
        let widest_y = spec.layers.iter().map(|l| l.units).max().unwrap();
        let out = |h| spec.layers[spec.output(h)].units;
        Self {
            spec: spec.clone(),
            rows,
            input: gpu.halves(rows * spec.obs),
            z: spec
                .layers
                .iter()
                .map(|l| if l.activation.is_some() { gpu.halves(rows * l.cols()) } else { gpu.floats(rows * l.cols()) })
                .collect(),
            y: spec.layers.iter().map(|l| gpu.halves(if l.activation.is_some() { rows * l.units } else { 64 })).collect(),
            d_logits: gpu.halves(rows * out(Head::Policy)),
            d_value: gpu.halves(rows * out(Head::Critic)),
            dz: gpu.halves(rows * widest_z),
            dy: gpu.halves(rows * widest_y),
            joint: [gpu.halves(rows * widest_y), gpu.halves(rows * widest_y)],
            parts: gpu.floats(PARTS * spec.layers.iter().map(|l| l.len()).max().unwrap()),
        }
    }

    /// The last shared layer, where both branches start.
    fn trunk_end(&self) -> usize {
        self.spec.layers.iter().rposition(|l| l.head == Head::Shared).unwrap()
    }

    /// Raw output of one head after [`Net::forward`].
    pub fn output(&self, head: Head, rows: usize) -> Buf {
        let i = self.spec.output(head);
        self.z[i].slice(0, rows * self.spec.layers[i].cols())
    }

    /// With several networks in `weights`, each gets an equal share of the rows.
    pub fn forward(&self, gpu: &Gpu, weights: &WeightSet, input: &Buf, rows: usize, pass: Pass) -> Result<()> {
        let each = rows / weights.count;
        assert!(rows <= self.rows && each * weights.count == rows);
        for (i, l) in self.spec.layers.iter().enumerate().filter(|(_, l)| pass.needs(l.head)) {
            let x = match l.prev {
                Some(p) => &self.y[p],
                None => input,
            };
            let z = self.z[i].slice(0, rows * l.cols());
            gpu.matmul(weights.count, Mat::new(x, each, l.inputs), Mat::new(weights.get(i), l.inputs, l.cols()), &z)?;
            if let Some(act) = l.activation {
                let (count, dim) = gpu.per_row(rows);
                let lines = (l.units / LANES) as u32;
                unsafe {
                    k::act_forward::launch_unchecked(&gpu.client, count, dim, LANES, z.arg(), self.y[i].arg(), rows as u32, lines, act, self.spec.config.norm, gpu.half)
                };
            }
        }
        Ok(())
    }

    /// Weight gradients of both branches, summed over the rows, into `grads[layer]`. With `keep`
    /// they are added to what is there.
    pub fn backward(&self, gpu: &Gpu, weights: &WeightSet, rows: usize, grads: &[Buf], keep: bool) -> Result<()> {
        let trunk = self.trunk_end();
        for (b, head) in [Head::Policy, Head::Critic].into_iter().enumerate() {
            let mut at = Some(self.spec.output(head));
            while let Some(i) = at.filter(|&i| self.spec.layers[i].head == head) {
                let l = &self.spec.layers[i];
                let dz = match l.activation {
                    None if head == Head::Policy => &self.d_logits,
                    None => &self.d_value,
                    Some(_) => {
                        self.through_activation(gpu, i, &self.dy, None, rows);
                        &self.dz
                    }
                };
                let into = if l.prev == Some(trunk) { &self.joint[b] } else { &self.dy };
                self.weight_gradient(gpu, i, dz, rows, &grads[i], keep)?;
                self.through_weights(gpu, weights, i, dz, rows, into)?;
                at = l.prev;
            }
        }
        let mut at = Some(trunk);
        while let Some(i) = at {
            if i == trunk {
                self.through_activation(gpu, i, &self.joint[0], Some(&self.joint[1]), rows);
            } else {
                self.through_activation(gpu, i, &self.dy, None, rows);
            }
            at = self.spec.layers[i].prev;
            self.weight_gradient(gpu, i, &self.dz, rows, &grads[i], keep)?;
            if at.is_some() {
                self.through_weights(gpu, weights, i, &self.dz, rows, &self.dy)?;
            }
        }
        Ok(())
    }

    fn through_activation(&self, gpu: &Gpu, i: usize, dy: &Buf, second: Option<&Buf>, rows: usize) {
        let l = &self.spec.layers[i];
        let (count, dim) = gpu.per_row(rows);
        let act = l.activation.expect("only hidden layers have activations");
        // The unused second input still needs a buffer of its own to bind.
        let other = second.unwrap_or(&self.joint[1]);
        unsafe {
            k::act_backward::launch_unchecked(
                &gpu.client,
                count,
                dim,
                LANES,
                self.z[i].arg(),
                dy.arg(),
                other.arg(),
                self.dz.arg(),
                rows as u32,
                (l.units / LANES) as u32,
                act,
                self.spec.config.norm,
                second.is_some(),
                gpu.half,
            )
        };
    }

    fn weight_gradient(&self, gpu: &Gpu, i: usize, dz: &Buf, rows: usize, grad: &Buf, keep: bool) -> Result<()> {
        let l = &self.spec.layers[i];
        let x = l.prev.map_or(&self.input, |p| &self.y[p]);
        let each = rows / PARTS;
        let parts = self.parts.slice(0, PARTS * l.len());
        gpu.matmul(PARTS, Mat::new(x, each, l.inputs).t(), Mat::new(dz, each, l.cols()), &parts)?;
        let (count, dim) = gpu.per_item(l.len() / LANES);
        unsafe { k::add_parts::launch_unchecked(&gpu.client, count, dim, LANES, parts.arg(), grad.arg(), PARTS as u32, keep) };
        Ok(())
    }

    /// Turns a layer's `dL/dz` into `dL/dy` of the layer before it.
    fn through_weights(&self, gpu: &Gpu, weights: &WeightSet, i: usize, dz: &Buf, rows: usize, into: &Buf) -> Result<()> {
        let l = &self.spec.layers[i];
        let into = into.slice(0, rows * l.inputs);
        gpu.matmul(1, Mat::new(dz, rows, l.cols()), Mat::new(weights.get(i), l.inputs, l.cols()).t(), &into)
    }
}
