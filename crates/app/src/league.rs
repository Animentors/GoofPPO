//! Old versions of the bot: which to play against, and how strong each one is.

use std::path::{Path, PathBuf};

use anyhow::Result;
use fastrand::Rng;
use goofppo_game::ObsLayout;
use goofppo_model::{NetSpec, Weights, load_fitting, save_weights};
use serde::{Deserialize, Serialize};

use crate::config::{LeagueConfig, Pick};

/// Rating points moved per goal.
const K: f32 = 3.0;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Version {
    pub step: u64,
    /// Rating in 1v1, 2v2 and 3v3 when it was saved.
    pub rating: [f32; 3],
    /// Smoothed share of goals the bot scores against it.
    pub score: f32,
    pub goals: u64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct League {
    pub versions: Vec<Version>,
    /// The learning bot's rating per mode. The first version is 0.
    pub rating: [f32; 3],
}

pub fn expected(mine: f32, theirs: f32) -> f32 {
    1.0 / (1.0 + 10f32.powf((theirs - mine) / 400.0))
}

fn file(dir: &Path, step: u64) -> PathBuf {
    dir.join(format!("{step}.safetensors"))
}

impl League {
    pub fn add(&mut self, cfg: &LeagueConfig, dir: &Path, step: u64, spec: &NetSpec, weights: &Weights) -> Result<()> {
        if self.versions.iter().any(|v| v.step == step) {
            return Ok(());
        }
        std::fs::create_dir_all(dir)?;
        save_weights(&file(dir, step), spec, weights)?;
        self.versions.push(Version { step, rating: self.rating, score: 0.5, goals: 0 });
        while self.versions.len() > cfg.keep {
            let i = self.most_redundant();
            let gone = self.versions.remove(i);
            // The list is what counts; a leftover file is harmless.
            let _ = std::fs::remove_file(file(dir, gone.step));
        }
        Ok(())
    }

    /// Make sure every version has its file in `dir`: a checkpoint of another run brings its old
    /// versions from `source`. Those that no longer exist are dropped. Returns how many were.
    pub fn gather(&mut self, source: &Path, dir: &Path) -> Result<usize> {
        let before = self.versions.len();
        let mut kept = Vec::new();
        for v in self.versions.drain(..) {
            let (there, here) = (file(source, v.step), file(dir, v.step));
            if !here.is_file() && there.is_file() {
                std::fs::create_dir_all(dir)?;
                std::fs::copy(there, &here)?;
            }
            if here.is_file() {
                kept.push(v);
            }
        }
        self.versions = kept;
        Ok(before - self.versions.len())
    }

    /// The version whose neighbours are closest together. The first and last always stay.
    fn most_redundant(&self) -> usize {
        let s = |i: usize| self.versions[i].step;
        (1..self.versions.len() - 1).min_by_key(|&i| s(i + 1) - s(i - 1)).unwrap_or(0)
    }

    pub fn pick(&self, cfg: &LeagueConfig, rng: &mut Rng) -> Option<usize> {
        let n = self.versions.len();
        let weight = |i: usize| match cfg.pick {
            Pick::Pfsp => (1.0 - self.versions[i].score).max(0.02).powf(cfg.pfsp_power),
            Pick::Uniform => 1.0,
            Pick::Latest => f32::from(i + cfg.opponents >= n),
        };
        let mut roll = rng.f32() * (0..n).map(weight).sum::<f32>();
        for i in 0..n {
            roll -= weight(i);
            if roll < 0.0 {
                return Some(i);
            }
        }
        n.checked_sub(1)
    }

    /// The step and the network of version `i`.
    pub fn load(&self, i: usize, dir: &Path, layout: ObsLayout) -> Result<(u64, Weights)> {
        let step = self.versions[i].step;
        Ok((step, load_fitting(&file(dir, step), &layout.before())?.1))
    }

    /// Record a goal between the bot and version `step` in mode `mode` (0 = 1v1).
    pub fn goal(&mut self, step: u64, mode: usize, scored: bool) {
        let Some(v) = self.versions.iter_mut().find(|v| v.step == step) else { return };
        let result = f32::from(scored);
        self.rating[mode] += K * (result - expected(self.rating[mode], v.rating[mode]));
        v.goals += 1;
        v.score += (result - v.score) * (1.0 / v.goals as f32).max(0.02);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn league(scores: &[f32]) -> League {
        let versions = scores.iter().enumerate().map(|(i, &score)| Version { step: i as u64, rating: [0.0; 3], score, goals: 100 }).collect();
        League { versions, rating: [0.0; 3] }
    }

    #[test]
    fn pfsp_prefers_hard_opponents() {
        let l = league(&[0.95, 0.4, 0.8]);
        let cfg = LeagueConfig::default();
        let mut rng = Rng::with_seed(1);
        let mut n = [0; 3];
        (0..3000).for_each(|_| n[l.pick(&cfg, &mut rng).unwrap()] += 1);
        assert!(n[1] > 5 * n[2] && n[2] > n[0] && n[0] > 0, "{n:?}");
        assert!(League::default().pick(&cfg, &mut rng).is_none());
    }

    #[test]
    fn rating_settles_at_the_true_strength() {
        let mut l = league(&[0.5]);
        let mut rng = Rng::with_seed(2);
        let mut late = 0.0;
        for i in 0..20000 {
            // Scores 75% of the goals, which is worth about 191 points.
            l.goal(0, 0, rng.f32() < 0.75);
            if i >= 10000 {
                late += l.rating[0] / 10000.0;
            }
        }
        assert!((late - 191.0).abs() < 20.0, "{late}");
        assert!((l.versions[0].score - 0.75).abs() < 0.2);
    }

    #[test]
    fn versions_follow_a_checkpoint_to_another_run() {
        let root = std::env::temp_dir().join(format!("goofppo-league-{}", std::process::id()));
        let (old, new) = (root.join("old"), root.join("new"));
        std::fs::create_dir_all(&old).unwrap();
        std::fs::write(file(&old, 1), "one").unwrap();
        let version = |step| Version { step, rating: [0.0; 3], score: 0.5, goals: 0 };
        let mut league = League { versions: vec![version(1), version(2)], rating: [0.0; 3] };
        assert_eq!(league.gather(&old, &new).unwrap(), 1);
        assert_eq!(league.versions.iter().map(|v| v.step).collect::<Vec<_>>(), [1]);
        assert_eq!(std::fs::read_to_string(file(&new, 1)).unwrap(), "one");
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn thinning_keeps_the_ends() {
        let mut l = league(&[0.5; 6]);
        for (v, s) in l.versions.iter_mut().zip([0, 10, 11, 30, 50, 70]) {
            v.step = s;
        }
        assert_eq!(l.versions[l.most_redundant()].step, 10);
    }
}
