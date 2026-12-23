//! The config file. Every field has a default, so a file only lists what it changes.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use goofppo_game::{EnvConfig, ObsLayout, Schedule, action::ACTIONS, reward::RewardConfig, start::StartConfig};
use goofppo_gpu::OptimConfig;
use goofppo_model::{ModelConfig, NetSpec};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub run: RunConfig,
    pub game: EnvConfig,
    pub modes: ModeConfig,
    pub starts: StartConfig,
    pub rewards: RewardConfig,
    pub model: ModelConfig,
    pub ppo: PpoConfig,
    pub optimizer: OptimConfig,
    pub league: LeagueConfig,
    pub sil: SilConfig,
    pub ema: EmaConfig,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RunConfig {
    pub name: String,
    pub seed: u64,
    /// Which discrete GPU to use, if there are several.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu: Option<usize>,
    /// Physics threads. 0 = one per logical core.
    pub threads: usize,
    /// Folder holding RocketSim's `soccar` collision meshes.
    pub meshes: PathBuf,
    /// Save a checkpoint every this many steps.
    pub save_every: f64,
    /// Checkpoints to keep. Older ones are deleted. 0 = keep all.
    pub keep: usize,
    /// Stop after this many steps. 0 = never.
    pub max_steps: f64,
}

impl Default for RunConfig {
    fn default() -> Self {
        Self {
            name: "default".into(),
            seed: 1,
            gpu: None,
            threads: 0,
            meshes: "collision_meshes".into(),
            save_every: 10e6,
            keep: 10,
            max_steps: 0.0,
        }
    }
}

/// Share of players in each mode. One network learns all of them.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ModeConfig {
    #[serde(rename = "1v1")]
    pub ones: f32,
    #[serde(rename = "2v2")]
    pub twos: f32,
    #[serde(rename = "3v3")]
    pub threes: f32,
}

impl Default for ModeConfig {
    fn default() -> Self {
        Self { ones: 1.0, twos: 0.0, threes: 0.0 }
    }
}

impl ModeConfig {
    pub fn shares(&self) -> [f32; 3] {
        let sum = self.ones + self.twos + self.threes;
        [self.ones / sum, self.twos / sum, self.threes / sum]
    }
    pub fn largest_team(&self) -> usize {
        self.shares().iter().rposition(|s| *s > 0.0).map_or(1, |i| i + 1)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PpoConfig {
    /// Players simulated at the same time.
    pub players: usize,
    /// Decisions per player between updates.
    pub horizon: usize,
    pub minibatch: usize,
    /// Passes over the data in each update.
    pub epochs: usize,
    pub learning_rate: Schedule,
    pub gamma: Schedule,
    pub lambda: f32,
    pub clip: f32,
    /// Entropy bonus. With a target, the bonus it starts from.
    pub entropy: Schedule,
    /// Steer the bonus so the policy keeps this much entropy, 1 being fully random. 0 = off.
    pub target_entropy: Schedule,
    pub value: f32,
    /// Play the next games while learning from the last ones.
    pub play_ahead: bool,
    /// Steer the learning rate so each update changes the policy by about this much KL. 0 = off.
    pub target_kl: f32,
}

impl Default for PpoConfig {
    fn default() -> Self {
        Self {
            players: 2048,
            horizon: 64,
            minibatch: 16384,
            epochs: 2,
            learning_rate: 3e-4.into(),
            gamma: 0.993.into(),
            lambda: 0.95,
            clip: 0.2,
            entropy: 0.01.into(),
            target_entropy: 0.35.into(),
            value: 0.5,
            play_ahead: true,
            target_kl: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Pick {
    /// Prioritized fictitious self-play: versions that beat the bot come up more often.
    Pfsp,
    /// Every version equally often.
    Uniform,
    /// Only the newest versions.
    Latest,
}

/// Games against saved versions of the bot itself.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LeagueConfig {
    pub enabled: bool,
    /// Share of the learning players that face an old version.
    pub share: f32,
    pub pick: Pick,
    /// Higher focuses harder on versions that are hard to beat.
    pub pfsp_power: f32,
    /// Old versions playing at the same time.
    pub opponents: usize,
    /// Save a version every this many steps.
    pub save_every: f64,
    /// Versions to keep. When full, the crowd is thinned evenly across the run.
    pub keep: usize,
}

impl Default for LeagueConfig {
    fn default() -> Self {
        Self { enabled: true, share: 0.2, pick: Pick::Pfsp, pfsp_power: 2.0, opponents: 4, save_every: 25e6, keep: 40 }
    }
}

/// Self-imitation: replay the bot's own moves that led to goals and beat the critic's estimate.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SilConfig {
    pub enabled: bool,
    pub weight: Schedule,
    pub value_weight: f32,
    /// Moves remembered.
    pub replay: usize,
    /// Replayed moves added to each minibatch, as a share of it.
    pub share: f32,
    /// Only moves at most this many seconds before the goal are kept.
    pub seconds: f32,
}

impl Default for SilConfig {
    fn default() -> Self {
        Self { enabled: false, weight: 0.1.into(), value_weight: 0.05, replay: 131072, share: 0.125, seconds: 5.0 }
    }
}

/// A smoothed copy of the weights, saved beside the real ones.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EmaConfig {
    pub enabled: bool,
    /// Kept per update. 0.99 averages over roughly the last 100 updates.
    pub decay: f32,
}

impl Default for EmaConfig {
    fn default() -> Self {
        Self { enabled: false, decay: 0.99 }
    }
}

impl Config {
    /// Read a file and apply `section.key=value` overrides.
    pub fn load(path: Option<&Path>, overrides: &[String]) -> Result<Self> {
        let mut table = match path {
            Some(p) => {
                let text = std::fs::read_to_string(p).with_context(|| format!("could not read {}", p.display()))?;
                text.parse::<toml::Table>().with_context(|| format!("{} is not valid TOML", p.display()))?
            }
            None => toml::Table::new(),
        };
        for o in overrides {
            let (key, value) = o.split_once('=').with_context(|| format!("`{o}` should look like section.key=value"))?;
            // Bare words are fine for text values.
            let value = format!("v = {value}").parse::<toml::Table>().map_or_else(|_| toml::Value::String(value.into()), |mut t| t.remove("v").unwrap());
            let mut at = &mut table;
            let mut parts = key.trim().split('.').peekable();
            while let Some(part) = parts.next() {
                if parts.peek().is_none() {
                    at.insert(part.into(), value.clone());
                    break;
                }
                at = at.entry(part).or_insert_with(|| toml::Table::new().into()).as_table_mut().with_context(|| format!("{part} is not a section"))?;
            }
        }
        let config: Config = toml::Value::Table(table).try_into().context("the config has a mistake")?;
        config.check()?;
        Ok(config)
    }

    pub fn check(&self) -> Result<()> {
        let p = &self.ppo;
        ensure!(self.modes.shares().iter().all(|s| s.is_finite() && *s >= 0.0), "[modes] needs at least one share above zero");
        ensure!(p.players >= 64 && p.horizon >= 2, "ppo.players must be at least 64 and ppo.horizon at least 2");
        ensure!(p.minibatch >= 256 && p.minibatch.is_multiple_of(256), "ppo.minibatch must be a multiple of 256");
        ensure!(p.epochs >= 1, "ppo.epochs must be at least 1");
        ensure!([0, u64::MAX].iter().all(|s| (0.0..1.0).contains(&p.target_entropy.at(*s))), "ppo.target_entropy must be at least 0 and below 1");
        ensure!((0.0..1.0).contains(&self.league.share), "league.share must be at least 0 and below 1");
        ensure!(self.league.opponents >= 1 && self.league.keep >= 2, "league.opponents must be at least 1 and league.keep at least 2");
        ensure!((0.0..=1.0).contains(&self.sil.share) && self.sil.replay >= 1024, "sil.share must be 0 to 1 and sil.replay at least 1024");
        ensure!([0, u64::MAX].iter().all(|s| (0.0..=1.0).contains(&self.rewards.repeat_loss.at(*s))), "rewards.repeat_loss must be 0 to 1");
        ensure!(self.game.tick_skip >= 1, "game.tick_skip must be at least 1");
        ensure!(!self.run.name.is_empty() && !self.run.name.contains(['/', '\\', ':', '.']), "run.name must be a plain folder name");
        self.spec().map(|_| ())
    }

    pub fn layout(&self) -> ObsLayout {
        ObsLayout::new(self.modes.largest_team()).with_variety(!self.rewards.repeat_loss.is_off())
    }
    pub fn spec(&self) -> Result<NetSpec> {
        NetSpec::new(&self.model, self.layout().padded(), ACTIONS)
    }

    /// `section.key = value` for every setting, for showing what changed between two configs.
    pub fn flat(&self) -> Vec<(String, String)> {
        fn walk(prefix: &str, table: &toml::Table, out: &mut Vec<(String, String)>) {
            for (k, v) in table {
                match v {
                    toml::Value::Table(t) if prefix.is_empty() => walk(k, t, out),
                    v => out.push((format!("{prefix}.{k}"), v.to_string())),
                }
            }
        }
        let mut out = Vec::new();
        // By way of text, where 0.01 stays 0.01 and does not become 0.009999999776.
        let text = toml::to_string(self).expect("configs are plain data");
        walk("", &text.parse().expect("written a moment ago"), &mut out);
        out
    }

    pub fn changes_from(&self, old: &Self) -> Vec<String> {
        let old = old.flat();
        let find = |k: &str| old.iter().find(|(o, _)| o == k).map_or("(unset)", |(_, v)| v);
        self.flat().iter().filter(|(k, v)| find(k) != v).map(|(k, v)| format!("{k}: {} -> {v}", find(k))).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shipped_configs_load() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../configs");
        let mut n = 0;
        for file in std::fs::read_dir(dir).unwrap() {
            let path = file.unwrap().path();
            Config::load(Some(&path), &[]).unwrap_or_else(|e| panic!("{}: {e:#}", path.display()));
            n += 1;
        }
        assert!(n >= 4);
    }

    /// The documented default file must say exactly what the code does.
    #[test]
    fn default_file_matches_the_code() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../configs/default.toml");
        let changes = Config::load(Some(&path), &[]).unwrap().changes_from(&Config::default());
        assert!(changes.is_empty(), "{changes:?}");
        // And list every setting.
        let text = std::fs::read_to_string(path).unwrap();
        for (key, _) in Config::default().flat() {
            let name = key.split_once('.').unwrap().1;
            assert!(text.contains(name), "default.toml does not mention {key}");
        }
    }

    #[test]
    fn overrides() {
        let set = ["ppo.epochs=3", "run.name=abc", "ppo.entropy={from=0.02,to=0.0,steps=1e9}", "modes.2v2=1"].map(String::from);
        let c = Config::load(None, &set).unwrap();
        assert_eq!((c.ppo.epochs, c.run.name.as_str(), c.modes.largest_team()), (3, "abc", 2));
        assert_eq!(c.ppo.entropy.at(500_000_000), 0.01);
        assert!(Config::load(None, &["ppo.typo=1".into()]).is_err());
        assert_eq!(c.changes_from(&Config::default()).len(), 4);
        let louder = Config::load(None, &["ppo.entropy=0.02".into()]).unwrap();
        assert_eq!(louder.changes_from(&Config::default()), ["ppo.entropy: 0.01 -> 0.02"]);
    }
}
