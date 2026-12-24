//! Finds the fastest way to use this computer.
//!
//! How the work is cut up for the CPU and the GPU changes the speed and nothing else, but the best way is different on every computer.
//! The first updates of a run try a few ways. They are normal updates, so nothing is wasted. The best one is saved in
//! `runs/tuning.json`, and is used until the computer or a setting that matters for the speed changes.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result};
use goofppo_gpu::Gpu;
use serde::{Deserialize, Serialize};

use crate::config::Config;

/// Goes up when old results no longer fit.
const VERSION: u32 = 1;
/// Updates to leave out after a change, while kernels are chosen and the games start over.
const SETTLE: usize = 3;
/// Updates to time for each way.
const LOOKS: usize = 4;
/// It has to be this much faster to be worth a change.
const WORTH: f64 = 0.98;

/// How the work is cut up.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Setup {
    /// Groups of players that take turns on the GPU.
    pub shifts: usize,
    /// Most rows to learn from at once.
    pub slice: usize,
    /// Physics threads.
    pub threads: usize,
}

/// `runs/tuning.json`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Tuning {
    computer: String,
    /// The best kernel for every matrix size.
    kernels: BTreeMap<String, String>,
    /// The best setup, by the settings it was found with.
    setups: BTreeMap<String, Setup>,
}

impl Tuning {
    pub fn file() -> PathBuf {
        Path::new("runs").join("tuning.json")
    }

    /// What is known about this computer. A file that is missing, broken or from another computer is as good as none.
    pub fn load(path: &Path, gpu: &str) -> Self {
        let cores = std::thread::available_parallelism().map_or(1, usize::from);
        let computer = format!("{gpu}, {cores} threads, {VERSION}");
        let known = std::fs::read_to_string(path).ok().and_then(|text| serde_json::from_str::<Self>(&text).ok());
        known.filter(|t| t.computer == computer).unwrap_or(Self { computer, ..Self::default() })
    }

    /// Whole or not at all, also when two runs save at the same time.
    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
        std::fs::write(&tmp, serde_json::to_string_pretty(self)?).with_context(|| format!("could not write {}", tmp.display()))?;
        std::fs::rename(&tmp, path).with_context(|| format!("could not write {}", path.display()))
    }

    pub fn tell(&self, gpu: &Gpu) {
        gpu.know(self.kernels.clone());
    }
    /// Add the kernels that `gpu` chose. True if some are new.
    pub fn learn(&mut self, gpu: &Gpu) -> bool {
        let before = self.kernels.clone();
        self.kernels.extend(gpu.winners());
        self.kernels != before
    }
    pub fn setup(&self, cfg: &Config) -> Option<Setup> {
        self.setups.get(&fingerprint(cfg)).copied()
    }
    pub fn keep(&mut self, cfg: &Config, setup: Setup) {
        self.setups.insert(fingerprint(cfg), setup);
    }
    pub fn forget(&mut self) {
        self.kernels.clear();
        self.setups.clear();
    }
}

/// The settings that decide how much work there is and of what kind, as a short number.
fn fingerprint(cfg: &Config) -> String {
    const MATTER: [&str; 15] = [
        "modes.", "model.", "ppo.players", "ppo.horizon", "ppo.epochs", "ppo.minibatch", "ppo.play_ahead", "league.enabled", "league.share", "league.opponents",
        "sil.enabled", "sil.share", "game.tick_skip", "optimizer.kind", "run.threads",
    ];
    let text: String = cfg
        .flat()
        .into_iter()
        .filter(|(key, _)| MATTER.iter().any(|m| if m.ends_with('.') { key.starts_with(m) } else { key == m }))
        .map(|(key, value)| format!("{key}={value};"))
        .collect();
    let hash = text.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3));
    format!("{hash:016x}")
}

/// Tries one change at a time and keeps those that help.
pub struct Tuner {
    best: (Setup, f64),
    now: Setup,
    /// Ways that are left, in the order of trying them. Each changes one thing about the best so far.
    left: Vec<Change>,
    times: Vec<f64>,
    skip: usize,
    /// Seconds per update before anything was changed.
    first: Option<f64>,
}

#[derive(Clone, Copy, Debug)]
enum Change {
    Shifts(usize),
    Slice(usize),
    Threads(usize),
}

/// What to do after an update.
#[derive(Debug, PartialEq)]
pub enum Step {
    Go,
    /// From now on work like this.
    Switch(Setup),
    /// This is the best, this many times as fast as at first.
    Done(Setup, f64),
}

impl Tuner {
    /// `shifts` are the numbers of groups that are possible. The number of threads stays if the user chose it.
    pub fn new(start: Setup, shifts: &[usize], minibatch: usize, free_threads: bool) -> Self {
        let mut left: Vec<Change> = shifts.iter().map(|s| Change::Shifts(*s)).collect();
        // Above a whole minibatch there is nothing left to change.
        left.extend([4096, 16384].into_iter().filter(|s| *s < 2 * minibatch && minibatch > 4096).map(Change::Slice));
        if free_threads {
            left.extend([start.threads * 3 / 4, start.threads / 2].into_iter().filter(|t| *t >= 2).map(Change::Threads));
        }
        left.reverse();
        Self { best: (start, f64::INFINITY), now: start, left, times: Vec::new(), skip: SETTLE, first: None }
    }

    /// After every update, with how long it took.
    pub fn after(&mut self, seconds: f64) -> Step {
        if self.skip > 0 {
            self.skip -= 1;
            return Step::Go;
        }
        self.times.push(seconds);
        if self.times.len() < LOOKS {
            return Step::Go;
        }
        // Others use the computer too, and that only ever makes it slower.
        let time = self.times.drain(..).fold(f64::INFINITY, f64::min);
        self.first.get_or_insert(time);
        if time < self.best.1 * WORTH || self.best.0 == self.now {
            self.best = (self.now, time);
        }
        let mut next = self.best.0;
        while next == self.best.0 {
            match self.left.pop() {
                Some(Change::Shifts(n)) => next.shifts = n,
                Some(Change::Slice(n)) => next.slice = n,
                Some(Change::Threads(n)) => next.threads = n,
                None => return Step::Done(self.best.0, self.first.unwrap_or(time) / self.best.1),
            }
        }
        self.now = next;
        self.skip = SETTLE;
        Step::Switch(next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whatever the computer is like, it ends with the best way it could find.
    #[test]
    fn it_finds_the_best_way() {
        let start = Setup { shifts: 2, slice: 8192, threads: 12 };
        type Speed = fn(Setup) -> f64;
        let fast_gpu: Speed = |s| 1.0 + [0.3, 0.2, 0.0][s.shifts / 2] + s.slice as f64 / 1e5 + 1.0 / s.threads as f64;
        let slow_gpu: Speed = |s| 1.0 + 0.1 * s.shifts as f64 + if s.slice == 16384 { 0.0 } else { 0.1 } + s.threads as f64 / 100.0;
        let all_alike: Speed = |s| 1.0 + s.shifts as f64 / 1e4;
        for (speed, want) in [(fast_gpu, (4, 4096, 12)), (slow_gpu, (1, 16384, 6)), (all_alike, (2, 8192, 12))] {
            let mut tuner = Tuner::new(start, &[1, 2, 4], 13056, true);
            let (mut now, mut updates) = (start, 0);
            let (best, gain) = loop {
                updates += 1;
                // Now and then something else keeps the computer busy.
                let time = speed(now) * if updates % 3 == 0 { 2.0 } else { 1.0 };
                match tuner.after(time) {
                    Step::Go => {}
                    Step::Switch(next) => now = next,
                    Step::Done(best, gain) => break (best, gain),
                }
            };
            assert_eq!((best.shifts, best.slice, best.threads), want);
            assert!(updates < 60 && (gain - speed(start) / speed(best)).abs() < 1e-9, "{updates} {gain}");
        }
        // What the user set stays.
        let mut fixed = Tuner::new(start, &[4], 4096, false);
        let mut seen = Vec::new();
        for _ in 0..40 {
            if let Step::Switch(s) = fixed.after(1.0) {
                seen.push(s);
            }
        }
        assert_eq!(seen, [Setup { shifts: 4, ..start }]);
    }

    /// It is kept until something changes that matters.
    #[test]
    fn results_are_kept() {
        let dir = std::env::temp_dir().join(format!("goofppo-tuning-{}", std::process::id()));
        let path = dir.join("tuning.json");
        let mut cfg = Config::default();
        let mut t = Tuning::load(&path, "a card");
        assert_eq!(t.setup(&cfg), None);
        let setup = Setup { shifts: 4, slice: 4096, threads: 6 };
        t.keep(&cfg, setup);
        t.kernels.insert("1 2 3".into(), "128x64 a".into());
        t.save(&path).unwrap();
        assert_eq!(Tuning::load(&path, "a card"), t);
        assert_eq!(Tuning::load(&path, "another card").setup(&cfg), None);
        (cfg.run.name, cfg.rewards.goal) = ("other".into(), 3.0.into());
        assert_eq!(Tuning::load(&path, "a card").setup(&cfg), Some(setup));
        cfg.ppo.players *= 2;
        assert_eq!(Tuning::load(&path, "a card").setup(&cfg), None);
        std::fs::write(&path, "{ broken").unwrap();
        assert_eq!(Tuning::load(&path, "a card").kernels.len(), 0);
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }
}
