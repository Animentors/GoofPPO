//! The network, independent of any GPU code: its layout, weights, files, and a small CPU
//! forward pass. The game bot runs on this crate alone.

mod cpu;
mod file;
mod spec;

pub use file::{load_fitting, load_tensors, load_weights, older_places, save_tensors, save_weights};
pub use spec::{Activation, Head, Layer, ModelConfig, NetSpec, pad};

/// One `Vec` per layer, row-major `[inputs, outputs]`.
pub type Weights = Vec<Vec<f32>>;

/// A policy and critic that run on the CPU, one observation at a time.
#[derive(Clone)]
pub struct CpuNet {
    pub spec: NetSpec,
    pub weights: Weights,
}
