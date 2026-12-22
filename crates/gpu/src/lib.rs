//! The GPU side of training.
//!
//! There is no autograd and no graph: [`Learner`] owns a fixed set of buffers and launches a
//! fixed list of kernels per minibatch. It runs on any GPU with a Vulkan driver and uses
//! tensor cores when the GPU has them.

mod gpu;
mod kernels;
mod learner;
mod net;
mod optim;

pub use gpu::{Gpu, Pending};
pub use learner::{Learner, LossConfig, Players, Sizes, Table, TrainStats};
pub use net::WeightSet;
pub use optim::{OptimConfig, OptimKind, OptimState, Optimizer};
