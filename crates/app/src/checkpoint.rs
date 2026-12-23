//! A run on disk.
//!
//! ```text
//! runs/<name>/
//!   config.toml       the settings in use
//!   changes.log       every setting change, with the step it happened at
//!   metrics.jsonl     one line per update
//!   tensorboard/
//!   league/           old versions to play against
//!   checkpoints/<step>/
//!     model.safetensors  ema.safetensors  optimizer.safetensors  state.json  config.toml
//! ```

use std::{
    io::Write,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use goofppo_gpu::OptimState;
use goofppo_game::ObsLayout;
use goofppo_model::{NetSpec, Weights, load_fitting, load_tensors, load_weights, older_places, save_tensors, save_weights};
use serde::{Deserialize, Serialize};

use crate::{config::Config, league::League, update::{EntropySteer, ReturnScale}, variety::Variety};

/// Everything besides the weights that has to survive a restart.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct State {
    pub step: u64,
    pub updates: u64,
    pub seconds: f64,
    /// Learning rate multiplier found by `ppo.target_kl`.
    pub lr_scale: f32,
    /// Entropy bonus multiplier found by `ppo.target_entropy`.
    #[serde(default)]
    pub entropy: EntropySteer,
    pub returns: ReturnScale,
    pub league: League,
    /// How goals are scored, for `rewards.repeat_loss`.
    #[serde(default)]
    pub variety: Variety,
}

impl Default for State {
    fn default() -> Self {
        Self { step: 0, updates: 0, seconds: 0.0, lr_scale: 1.0, entropy: EntropySteer::default(), returns: ReturnScale::default(), league: League::default(), variety: Variety::default() }
    }
}

pub struct Loaded {
    pub state: State,
    pub weights: Weights,
    pub ema: Option<Weights>,
    pub optimizer: OptimState,
}

pub struct RunDir(pub PathBuf);

impl RunDir {
    pub fn new(name: &str) -> Self {
        Self(Path::new("runs").join(name))
    }
    pub fn league(&self) -> PathBuf {
        self.0.join("league")
    }
    fn checkpoints(&self) -> PathBuf {
        self.0.join("checkpoints")
    }

    /// Saved steps, oldest first.
    pub fn steps(&self) -> Vec<u64> {
        let Ok(dir) = std::fs::read_dir(self.checkpoints()) else { return Vec::new() };
        let mut steps: Vec<u64> = dir.flatten().filter_map(|e| e.file_name().to_str()?.parse().ok()).collect();
        steps.sort_unstable();
        steps
    }
    pub fn checkpoint(&self, step: u64) -> PathBuf {
        self.checkpoints().join(step.to_string())
    }
    pub fn latest(&self) -> Option<PathBuf> {
        self.steps().last().map(|s| self.checkpoint(*s))
    }

    /// Store the config and note what changed since last time.
    pub fn record_config(&self, config: &Config, step: u64) -> Result<Vec<String>> {
        std::fs::create_dir_all(&self.0)?;
        let path = self.0.join("config.toml");
        let old = path.is_file().then(|| Config::load(Some(&path), &[]));
        let changes = match &old {
            Some(Ok(old)) => config.changes_from(old),
            Some(Err(_)) => vec!["the previous config could not be read, so its differences are unknown".into()],
            None => Vec::new(),
        };
        if !changes.is_empty() {
            let mut log = std::fs::OpenOptions::new().create(true).append(true).open(self.0.join("changes.log"))?;
            writeln!(log, "step {step}")?;
            for c in &changes {
                writeln!(log, "  {c}")?;
            }
        }
        std::fs::write(path, toml::to_string_pretty(config)?)?;
        Ok(changes)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn save(&self, config: &Config, spec: &NetSpec, state: &State, weights: &Weights, ema: Option<&Weights>, optimizer: &OptimState) -> Result<PathBuf> {
        let done = self.checkpoint(state.step);
        // Build it under another name, so a crash cannot leave a broken checkpoint behind.
        let dir = self.checkpoints().join("saving");
        std::fs::create_dir_all(&dir)?;
        save_weights(&dir.join("model.safetensors"), spec, weights)?;
        match ema {
            Some(ema) => save_weights(&dir.join("ema.safetensors"), spec, ema)?,
            // Left over from an interrupted save.
            None => drop(std::fs::remove_file(dir.join("ema.safetensors"))),
        }
        let mut tensors = Vec::new();
        for (kind, data) in [("m", &optimizer.m), ("v", &optimizer.v)] {
            for (layer, data) in spec.layers.iter().zip(data).filter(|(_, d)| !d.is_empty()) {
                tensors.push((format!("{kind}.{}", layer.name), vec![data.len()], data.as_slice()));
            }
        }
        save_tensors(&dir.join("optimizer.safetensors"), &tensors, optimizer.steps.to_string())?;
        std::fs::write(dir.join("state.json"), serde_json::to_string_pretty(state)?)?;
        std::fs::write(dir.join("config.toml"), toml::to_string_pretty(config)?)?;
        if done.exists() {
            std::fs::remove_dir_all(&done)?;
        }
        std::fs::rename(&dir, &done).with_context(|| format!("could not finish {}", done.display()))?;
        if config.run.keep > 0 {
            let steps = self.steps();
            for old in &steps[..steps.len().saturating_sub(config.run.keep)] {
                std::fs::remove_dir_all(self.checkpoint(*old))?;
            }
        }
        Ok(done)
    }
}

/// A checkpoint from when the observation was smaller is fitted to `layout`.
pub fn load(dir: &Path, spec: &NetSpec, layout: ObsLayout) -> Result<Loaded> {
    let state = std::fs::read_to_string(dir.join("state.json")).with_context(|| format!("{} is not a checkpoint", dir.display()))?;
    let before = layout.before();
    let model = dir.join("model.safetensors");
    let old = load_weights(&model)?.0;
    let (saved, weights) = load_fitting(&model, &before)?;
    ensure!(
        saved == *spec,
        "{} holds a different network. [model] and the largest team in [modes] cannot change in the middle of a run; start a new one with another run.name.",
        dir.display()
    );
    let ema = dir.join("ema.safetensors");
    let ema = if ema.is_file() { Some(load_fitting(&ema, &before)?.1) } else { None };
    let (mut tensors, steps) = load_tensors(&dir.join("optimizer.safetensors"))?;
    let mut moments = |kind: &str| {
        let saved: Weights = spec.layers.iter().map(|l| tensors.remove(&format!("{kind}.{}", l.name)).unwrap_or_default()).collect();
        match older_places(&old, &before) {
            Some(place) => old.widen(&saved, place),
            None => saved,
        }
    };
    let optimizer = OptimState { steps: steps.parse()?, m: moments("m"), v: moments("v") };
    Ok(Loaded { state: serde_json::from_str(&state)?, weights, ema, optimizer })
}

#[cfg(test)]
mod tests {
    use goofppo_model::CpuNet;

    use super::*;

    #[test]
    fn round_trip_and_pruning() {
        let root = std::env::temp_dir().join(format!("goofppo-test-{}", std::process::id()));
        let run = RunDir(root.clone());
        let mut config = Config::default();
        config.run.keep = 2;
        config.model.shared = vec![32, 32];
        config.model.policy = vec![32];
        config.model.critic = vec![32];
        let spec = config.spec().unwrap();
        let weights = spec.init(1);
        let mut optimizer = OptimState { steps: 7, m: weights.clone(), v: weights.clone() };
        optimizer.v[1].clear();
        run.record_config(&config, 0).unwrap();
        config.ppo.epochs = 5;
        assert_eq!(run.record_config(&config, 10).unwrap(), ["ppo.epochs: 2 -> 5"]);
        for step in [10, 20, 30] {
            let state = State { step, ..Default::default() };
            run.save(&config, &spec, &state, &weights, (step == 30).then_some(&weights), &optimizer).unwrap();
        }
        assert_eq!(run.steps(), [20, 30]);
        let back = load(&run.latest().unwrap(), &spec, config.layout()).unwrap();
        assert_eq!((back.state.step, back.optimizer.steps), (30, 7));
        assert!(back.weights == weights && back.optimizer.m == optimizer.m && back.optimizer.v == optimizer.v);
        assert!(back.ema.is_some() && load(&run.checkpoint(20), &spec, config.layout()).unwrap().ema.is_none());
        std::fs::remove_dir_all(root).unwrap();
    }

    /// A run from when the observation was smaller goes on, and plays the same at first.
    #[test]
    fn older_runs_continue() {
        let sizes = Config::default().layout().before();
        assert_eq!(sizes.iter().map(|s| s.0).collect::<Vec<_>>(), [112, 128]);
        sizes.into_iter().for_each(older_run_continues);
    }

    fn older_run_continues((width, place): (usize, Vec<Option<usize>>)) {
        let root = std::env::temp_dir().join(format!("goofppo-older-{width}-{}", std::process::id()));
        let run = RunDir(root.clone());
        let mut config = Config::default();
        (config.model.shared, config.model.policy, config.model.critic) = (vec![32, 32], vec![32], vec![32]);
        let (layout, spec) = (config.layout(), config.spec().unwrap());
        let mut older = spec.clone();
        older.obs = width;
        older.layers.iter_mut().filter(|l| l.prev.is_none()).for_each(|l| l.inputs = width);
        let weights = older.init(3);
        let mut optimizer = OptimState { steps: 7, m: older.init(4), v: older.init(5) };
        optimizer.v[1].clear();
        run.save(&config, &older, &State::default(), &weights, Some(&weights), &optimizer).unwrap();

        let back = load(&run.latest().unwrap(), &spec, layout).unwrap();
        assert!(back.ema.as_ref() == Some(&back.weights) && back.optimizer.v[1].is_empty());
        for (l, (m, v)) in spec.layers.iter().zip(back.optimizer.m.iter().zip(&back.optimizer.v)) {
            assert!(m.len() == l.len() && (v.is_empty() || v.len() == l.len()));
        }
        // Whatever the new inputs say.
        let now: Vec<f32> = (0..spec.obs).map(|i| (i as f32 * 0.7).sin()).collect();
        let mut then = vec![0.0; width];
        now.iter().zip(&place).for_each(|(v, p)| if let Some(p) = p { then[*p] = *v });
        let (a, b) = (CpuNet { spec: older, weights }, CpuNet { spec, weights: back.weights });
        assert_eq!(a.logits(&then), b.logits(&now));
        std::fs::remove_dir_all(root).unwrap();
    }
}
