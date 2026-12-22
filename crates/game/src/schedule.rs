use serde::{Deserialize, Serialize};

/// A number that may change with training steps.
///
/// In a config file, write either `0.01` or `{ from = 0.01, to = 0.001, steps = 1e9 }`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Schedule {
    Fixed(f32),
    Linear {
        from: f32,
        to: f32,
        steps: f64,
        /// Steps to wait before the change begins.
        #[serde(default)]
        after: f64,
    },
}

impl Schedule {
    pub fn at(self, step: u64) -> f32 {
        match self {
            Schedule::Fixed(v) => v,
            Schedule::Linear { from, to, steps, after } => {
                let t = ((step as f64 - after) / steps.max(1.0)).clamp(0.0, 1.0) as f32;
                from + (to - from) * t
            }
        }
    }

    /// True when the value is zero for the whole run.
    pub fn is_off(self) -> bool {
        match self {
            Schedule::Fixed(v) => v == 0.0,
            Schedule::Linear { from, to, .. } => from == 0.0 && to == 0.0,
        }
    }
}

impl Default for Schedule {
    fn default() -> Self {
        Schedule::Fixed(0.0)
    }
}

impl From<f32> for Schedule {
    fn from(v: f32) -> Self {
        Schedule::Fixed(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear() {
        let s = Schedule::Linear { from: 1.0, to: 0.0, steps: 100.0, after: 50.0 };
        assert_eq!([s.at(0), s.at(50), s.at(100), s.at(150), s.at(9999)], [1.0, 1.0, 0.5, 0.0, 0.0]);
    }
}
