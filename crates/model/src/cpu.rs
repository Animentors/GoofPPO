use crate::{Activation, CpuNet, Head, Layer};

/// Added to the mean square before the root. The GPU kernels use the same value.
pub const NORM_EPS: f32 = 1e-6;

impl CpuNet {
    fn layer(&self, i: usize, x: &[f32]) -> Vec<f32> {
        let layer: &Layer = &self.spec.layers[i];
        let cols = layer.cols();
        let mut z = vec![0.0f32; cols];
        for (xi, row) in x.iter().zip(self.weights[i].chunks_exact(cols)) {
            if *xi != 0.0 {
                for (z, w) in z.iter_mut().zip(row) {
                    *z += xi * w;
                }
            }
        }
        let Some(act) = layer.activation else { return z };
        let silu = |a: f32| a / (1.0 + (-a).exp());
        let mut y: Vec<f32> = match act {
            Activation::Swiglu => {
                let (a, b) = z.split_at(layer.units);
                a.iter().zip(b).map(|(&a, &b)| silu(a) * b).collect()
            }
            Activation::LeakyRelu => z.iter().map(|&a| if a > 0.0 { a } else { 0.01 * a }).collect(),
            Activation::Relu => z.iter().map(|&a| a.max(0.0)).collect(),
            Activation::Silu => z.iter().map(|&a| silu(a)).collect(),
        };
        if self.spec.config.norm {
            let rms = (y.iter().map(|v| v * v).sum::<f32>() / y.len() as f32 + NORM_EPS).sqrt();
            y.iter_mut().for_each(|v| *v /= rms);
        }
        y
    }

    fn run(&self, obs: &[f32], head: Head) -> Vec<f32> {
        let mut x = obs.to_vec();
        for (i, l) in self.spec.layers.iter().enumerate() {
            if l.head == Head::Shared || l.head == head {
                x = self.layer(i, &x);
            }
        }
        x
    }

    /// Raw action scores, one per action.
    pub fn logits(&self, obs: &[f32]) -> Vec<f32> {
        let mut out = self.run(obs, Head::Policy);
        out.truncate(self.spec.actions);
        out
    }

    /// Predicted return in normalized units.
    pub fn value(&self, obs: &[f32]) -> f32 {
        self.run(obs, Head::Critic)[0]
    }

    /// The best allowed action, or a sampled one when a random number source is given.
    pub fn act(&self, obs: &[f32], allowed: impl Fn(usize) -> bool, rng: Option<&mut fastrand::Rng>) -> usize {
        let mut logits = self.logits(obs);
        for (i, l) in logits.iter_mut().enumerate() {
            if !allowed(i) {
                *l = f32::NEG_INFINITY;
            }
        }
        if let Some(rng) = rng {
            // Gumbel trick: adding this noise and taking the maximum samples the softmax.
            logits.iter_mut().for_each(|l| *l -= (-(1.0 - rng.f32()).ln()).max(1e-20).ln());
        }
        (0..logits.len()).max_by(|&a, &b| logits[a].total_cmp(&logits[b])).unwrap_or(0)
    }
}
