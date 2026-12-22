use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

use crate::Weights;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Activation {
    /// `silu(a) * b`. Each layer computes two values per unit, so it holds twice the weights.
    Swiglu,
    LeakyRelu,
    Relu,
    Silu,
}

impl Activation {
    /// Values the matrix multiply produces for every unit of the layer.
    pub fn fan(self) -> usize {
        if self == Activation::Swiglu { 2 } else { 1 }
    }
}

/// The `[model]` section of the config file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ModelConfig {
    /// Layers used by both the policy and the critic.
    pub shared: Vec<usize>,
    pub policy: Vec<usize>,
    pub critic: Vec<usize>,
    pub shared_activation: Activation,
    pub policy_activation: Activation,
    pub critic_activation: Activation,
    /// RMS-normalize the output of every hidden layer.
    pub norm: bool,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            shared: vec![512, 512, 512],
            policy: vec![512, 512],
            critic: vec![512, 512],
            shared_activation: Activation::Swiglu,
            policy_activation: Activation::LeakyRelu,
            critic_activation: Activation::LeakyRelu,
            norm: true,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Head {
    Shared,
    Policy,
    Critic,
}

/// One matrix multiply plus what follows it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Layer {
    pub name: String,
    pub head: Head,
    /// The layer feeding this one. `None` reads the observation.
    pub prev: Option<usize>,
    pub inputs: usize,
    /// Units after the activation.
    pub units: usize,
    /// `None` marks an output layer.
    pub activation: Option<Activation>,
}

impl Layer {
    /// Columns of the weight matrix.
    pub fn cols(&self) -> usize {
        self.units * self.activation.map_or(1, Activation::fan)
    }
    pub fn len(&self) -> usize {
        self.inputs * self.cols()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// The full layer list for one observation size and action count.
///
/// Layers carry no bias: every observation contains a constant 1, which gives the first layer
/// its offsets, and the hidden layers do not need any after normalization.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NetSpec {
    pub config: ModelConfig,
    pub obs: usize,
    pub actions: usize,
    pub layers: Vec<Layer>,
}

/// Matrix sides are padded to this so tensor cores never see a ragged edge.
pub fn pad(n: usize) -> usize {
    n.next_multiple_of(16)
}

impl NetSpec {
    pub fn new(config: &ModelConfig, obs: usize, actions: usize) -> Result<Self> {
        ensure!(obs == pad(obs), "observation size {obs} must be a multiple of 16");
        ensure!(!config.shared.is_empty(), "model.shared needs at least one layer");
        for &w in config.shared.iter().chain(&config.policy).chain(&config.critic) {
            ensure!(w >= 32 && w % 32 == 0, "layer width {w} must be a multiple of 32");
        }
        let mut layers: Vec<Layer> = Vec::new();
        let mut add = |name: String, head, prev: Option<usize>, units, activation| {
            let inputs = prev.map_or(obs, |p| layers[p].units);
            layers.push(Layer { name, head, prev, inputs, units, activation });
            layers.len() - 1
        };
        let mut last = None;
        for (i, &w) in config.shared.iter().enumerate() {
            last = Some(add(format!("shared.{i}"), Head::Shared, last, w, Some(config.shared_activation)));
        }
        for (label, head, widths, act, out) in [
            ("policy", Head::Policy, &config.policy, config.policy_activation, pad(actions)),
            ("critic", Head::Critic, &config.critic, config.critic_activation, pad(1)),
        ] {
            let mut prev = last;
            for (i, &w) in widths.iter().enumerate() {
                prev = Some(add(format!("{label}.{i}"), head, prev, w, Some(act)));
            }
            add(format!("{label}.out"), head, prev, out, None);
        }
        Ok(Self { config: config.clone(), obs, actions, layers })
    }

    pub fn params(&self) -> usize {
        self.layers.iter().map(Layer::len).sum()
    }

    pub fn output(&self, head: Head) -> usize {
        self.layers.iter().position(|l| l.head == head && l.activation.is_none()).expect("every head has an output")
    }

    /// This network for a wider observation. `place` says where each input was before, if anywhere.
    pub fn widened(&self, place: &[Option<usize>]) -> Self {
        let mut out = self.clone();
        out.obs = place.len();
        out.layers.iter_mut().filter(|l| l.prev.is_none()).for_each(|l| l.inputs = place.len());
        out
    }

    /// The weights that go with [`NetSpec::widened`]. New inputs get zeros, so nothing changes until
    /// the network learns to use them. Also fits an optimizer's averages, where a layer may be empty.
    pub fn widen(&self, weights: &Weights, place: &[Option<usize>]) -> Weights {
        let widen = |l: &Layer, w: &Vec<f32>| {
            if l.prev.is_some() || w.is_empty() {
                return w.clone();
            }
            let cols = l.cols();
            place.iter().flat_map(|p| p.map_or_else(|| vec![0.0; cols], |p| w[p * cols..][..cols].to_vec())).collect()
        };
        self.layers.iter().zip(weights).map(|(l, w)| widen(l, w)).collect()
    }

    /// Gaussian weights with unit gain. The policy starts near uniform and the critic near zero.
    pub fn init(&self, seed: u64) -> Weights {
        let mut rng = fastrand::Rng::with_seed(seed);
        self.layers
            .iter()
            .map(|l| {
                let gain = match (l.activation, l.head) {
                    (None, Head::Policy) => 0.01,
                    (None, _) => 0.1,
                    (Some(Activation::Swiglu), _) => 1.0,
                    _ => std::f32::consts::SQRT_2,
                };
                let std = gain / (l.inputs as f32).sqrt();
                (0..l.len())
                    .map(|_| {
                        let r = (-2.0 * (1.0 - rng.f32()).ln()).sqrt();
                        std * r * (std::f32::consts::TAU * rng.f32()).cos()
                    })
                    .collect()
            })
            .collect()
    }
}
