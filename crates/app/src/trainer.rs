//! The training loop: play, judge, learn, repeat.

use std::{collections::VecDeque, path::Path, time::Instant};

use anyhow::{Result, ensure};
use fastrand::Rng;
use goofppo_gpu::{Gpu, Learner, LossConfig, Sizes, TrainStats, WeightSet};

use crate::{
    checkpoint::{self, RunDir, State},
    collector::{Collector, Rollout},
    config::Config,
    metrics::{MetricsLog, Row},
    update::{self, ALIGN, Replay},
};

/// Updates between changing one opponent. With four of them each stays for 16 updates.
const SWAP_EVERY: u64 = 4;
/// Clips learning-rate steering to this factor either way.
const LR_RANGE: f32 = 10.0;

pub struct Trainer {
    pub cfg: Config,
    pub state: State,
    pub run: RunDir,
    learner: Learner,
    collector: Collector,
    /// The networks of the old versions, and the step each was saved at.
    crowd: WeightSet,
    opponents: Vec<Option<u64>>,
    replay: Replay,
    log: Option<MetricsLog>,
    rng: Rng,
    last_save: u64,
    last_version: u64,
    /// Steps and seconds of recent updates, for a steady speed reading.
    recent: VecDeque<(u64, f64)>,
}

/// Where each second of an update went.
#[derive(Clone, Copy, Debug, Default)]
struct Timing {
    play: f64,
    judge: f64,
    learn: f64,
}

impl Trainer {
    /// Start a run, or continue from `resume`. Without `write`, nothing touches the disk.
    pub fn new(cfg: Config, resume: Option<&Path>, write: bool, mut say: impl FnMut(String)) -> Result<Self> {
        cfg.check()?;
        let spec = cfg.spec()?;
        let run = RunDir::new(&cfg.run.name);
        let gpu = Gpu::open(cfg.run.gpu)?;
        let precision = if gpu.is_half() { "half precision" } else { "full precision (this GPU has no usable tensor cores)" };
        say(format!("GPU: {}, {precision}", gpu.name()));

        let loaded = resume.map(|dir| checkpoint::load(dir, &spec)).transpose()?;
        let weights = loaded.as_ref().map_or_else(|| spec.init(cfg.run.seed), |l| l.weights.clone());
        let mut state = loaded.as_ref().map_or_else(State::default, |l| l.state.clone());

        say("Setting up the arenas...".into());
        let collector = Collector::new(&cfg)?;
        let ppo_rows = cfg.ppo.minibatch;
        ensure!(
            collector.players * collector.horizon >= ppo_rows,
            "ppo.players x ppo.horizon must fill at least one minibatch"
        );
        let replay = Replay::new(collector.rows(), &cfg.sil);
        let sizes = Sizes {
            samples: (collector.rows() + if cfg.sil.enabled { cfg.sil.replay } else { 0 }).max(ppo_rows * 2),
            batch: (ppo_rows + sil_rows(&cfg)).max(collector.shift_rows()).next_multiple_of(ALIGN),
        };
        let mut learner = Learner::new(gpu, &spec, &cfg.optimizer, sizes, &weights)?;
        if let Some(l) = &loaded {
            learner.load_optimizer_state(&l.optimizer)?;
        }
        if cfg.ema.enabled {
            learner.enable_ema(loaded.as_ref().and_then(|l| l.ema.as_ref()).unwrap_or(&weights));
        }
        if write {
            for change in run.record_config(&cfg, state.step)? {
                say(format!("Changed {change}"));
            }
            if cfg.league.enabled && state.league.versions.is_empty() {
                state.league.add(&cfg.league, &run.league(), state.step, &spec, &weights)?;
            }
        }
        let crowd = WeightSet::policies(&learner.gpu, &spec, &vec![&weights; cfg.league.opponents]);
        let opponents = vec![None; cfg.league.opponents];
        let mut trainer = Self {
            rng: Rng::with_seed(cfg.run.seed ^ state.updates.wrapping_mul(0x9E37_79B9)),
            last_save: state.step,
            last_version: state.league.versions.last().map_or(0, |v| v.step),
            log: if write { Some(MetricsLog::open(&run.0)?) } else { None },
            recent: VecDeque::new(),
            cfg,
            state,
            run,
            learner,
            collector,
            crowd,
            opponents,
            replay,
        };
        for slot in 0..trainer.opponents.len() {
            trainer.swap_opponent(slot)?;
        }
        Ok(trainer)
    }

    pub fn matches(&self) -> usize {
        self.collector.matches()
    }

    pub fn describe(&self) -> Vec<String> {
        let c = &self.collector;
        let spec = self.learner.spec();
        vec![
            format!("{} matches, {} learning players, {} old-version players", c.matches(), c.players, c.opponent_rows()),
            format!("{:.2}M parameters, {} inputs, {} actions", spec.params() as f64 / 1e6, spec.obs, spec.actions),
        ]
    }

    fn swap_opponent(&mut self, slot: usize) -> Result<()> {
        if self.cfg.league.enabled && self.log.is_some()
            && let Some(i) = self.state.league.pick(&self.cfg.league, &mut self.rng) {
                let (step, weights) = self.state.league.load(i, &self.run.league())?;
                self.crowd.replace(&self.learner.gpu, slot, &weights);
                self.opponents[slot] = Some(step);
            }
        Ok(())
    }

    /// One round of playing and learning.
    pub fn update(&mut self) -> Result<Row> {
        let begin = Instant::now();
        let mut time = Timing::default();
        let step = self.state.step;
        let weights = self.cfg.rewards.at(step);
        let rollout = self.collector.collect(&self.learner, &self.crowd, &weights)?;
        time.play = begin.elapsed().as_secs_f64();
        for g in &rollout.goals {
            if let Some(step) = self.opponents[g.slot] {
                self.state.league.goal(step, g.mode, g.ours);
            }
        }

        let mark = Instant::now();
        let (stats, extra) = self.learn(&rollout, &mut time)?;
        time.learn = mark.elapsed().as_secs_f64() - time.judge;

        self.state.updates += 1;
        self.state.step += rollout.moves.len() as u64;
        self.steer(stats.kl);
        if self.cfg.ema.enabled {
            self.learner.update_ema(1.0 - self.cfg.ema.decay);
        }
        if self.state.updates.is_multiple_of(SWAP_EVERY) {
            self.swap_opponent((self.state.updates / SWAP_EVERY) as usize % self.opponents.len())?;
        }
        self.housekeeping()?;

        let seconds = begin.elapsed().as_secs_f64();
        self.state.seconds += seconds;
        self.recent.push_back((rollout.moves.len() as u64, seconds));
        if self.recent.len() > 20 {
            self.recent.pop_front();
        }
        let row = self.report(&rollout, &stats, &extra, &time);
        if let Some(log) = &mut self.log {
            log.write(self.state.step, &row)?;
        }
        Ok(row)
    }

    fn learn(&mut self, rollout: &Rollout, time: &mut Timing) -> Result<(TrainStats, Extra)> {
        let mark = Instant::now();
        let step = self.state.step;
        let (moves, players) = (&rollout.moves, self.collector.players);
        let gamma = self.cfg.ppo.gamma.at(step);
        let old_scale = self.state.returns.get();
        let mut values = self.learner.values(moves.len(), rollout.stored)?;
        time.judge = mark.elapsed().as_secs_f64();
        values.iter_mut().for_each(|v| *v *= old_scale);
        let targets = update::advantages(moves, &values, players, gamma, self.cfg.ppo.lambda);
        self.state.returns.add(&targets.returns);
        let scale = self.state.returns.get();

        let mut adv = targets.advantages;
        update::normalize(&mut adv);
        let ints: Vec<[u32; 4]> = moves.iter().map(|m| m.ints).collect();
        let mut floats: Vec<[f32; 4]> = (0..moves.len()).map(|i| [moves[i].logp, adv[i], targets.returns[i] / scale, 1.0]).collect();

        // Keep the best new moves for later before they are overwritten.
        let sil = &self.cfg.sil;
        let mut added = 0;
        if sil.enabled {
            let decisions = sil.seconds * 120.0 / self.cfg.game.tick_skip as f32;
            let mut good = update::imitation_candidates(moves, &values, players, gamma, decisions as usize);
            self.rng.shuffle(&mut good);
            // Turn over at most an eighth of the memory per update.
            good.truncate(sil.replay / 8);
            added = good.len();
            let plain: Vec<[f32; 4]> = floats.clone();
            for (row, ret) in &good {
                floats[*row as usize] = [0.0, 0.0, ret / scale, -1.0];
            }
            self.learner.store_samples(0, &ints, &floats);
            let rows: Vec<u32> = good.iter().map(|g| g.0).collect();
            self.learner.move_rows(&self.replay.add(&rows));
            floats = plain;
        }

        let mut rows: Vec<u32> = (0..moves.len() as u32).collect();
        self.learner.store_samples(0, &ints, &floats);
        let extra_rows = if self.replay.len >= 1024 && !sil.weight.is_off() { sil_rows(&self.cfg) } else { 0 };
        let index = update::schedule(&mut rows, &self.cfg.ppo, (extra_rows > 0).then_some((&self.replay, extra_rows)), &mut self.rng);
        let sil_weight = sil.weight.at(step);
        // Replayed rows are averaged over fresh rows, so scale by their share.
        let share = extra_rows as f32 / self.cfg.ppo.minibatch as f32;
        let balance = if share > 0.0 { 1.0 / share } else { 0.0 };
        let loss = LossConfig {
            learning_rate: self.cfg.ppo.learning_rate.at(step) * self.state.lr_scale,
            clip: self.cfg.ppo.clip,
            entropy: self.cfg.ppo.entropy.at(step),
            value: self.cfg.ppo.value,
            sil_policy: sil_weight * balance,
            sil_value: sil_weight * sil.value_weight * balance,
        };
        let batch = self.cfg.ppo.minibatch + extra_rows;
        let stats = self.learner.train(&index, batch, self.cfg.ppo.minibatch, &loss)?;
        ensure!(
            stats.grad_norm.is_finite() && stats.kl.is_finite(),
            "training blew up (the gradient is no longer a number). Lower ppo.learning_rate and continue from the last checkpoint."
        );

        // How much of the returns the critic explains.
        let mean = targets.returns.iter().sum::<f32>() / moves.len() as f32;
        let total: f32 = targets.returns.iter().map(|r| (r - mean).powi(2)).sum();
        let missed: f32 = targets.returns.iter().zip(&values).map(|(r, v)| (r - v).powi(2)).sum();
        let extra = Extra { explained: 1.0 - missed / total.max(1e-9), added, learning_rate: loss.learning_rate, entropy_weight: loss.entropy };
        Ok((stats, extra))
    }

    /// Nudge the learning rate toward the wanted policy change per update.
    fn steer(&mut self, kl: f32) {
        let target = self.cfg.ppo.target_kl;
        if target <= 0.0 {
            self.state.lr_scale = 1.0;
        } else if kl > target * 1.5 {
            self.state.lr_scale = (self.state.lr_scale / 1.2).max(1.0 / LR_RANGE);
        } else if kl < target / 1.5 {
            self.state.lr_scale = (self.state.lr_scale * 1.2).min(LR_RANGE);
        }
    }

    fn housekeeping(&mut self) -> Result<()> {
        if self.log.is_none() {
            return Ok(());
        }
        let league = &self.cfg.league;
        if league.enabled && self.state.step - self.last_version >= league.save_every as u64 {
            self.last_version = self.state.step;
            let weights = self.learner.weights()?;
            self.state.league.add(league, &self.run.league(), self.state.step, self.learner.spec(), &weights)?;
        }
        if self.state.step - self.last_save >= self.cfg.run.save_every as u64 {
            self.save()?;
        }
        Ok(())
    }

    pub fn save(&mut self) -> Result<()> {
        self.last_save = self.state.step;
        let ema = self.learner.ema_weights()?;
        let (weights, optimizer) = (self.learner.weights()?, self.learner.optimizer_state()?);
        self.run.save(&self.cfg, self.learner.spec(), &self.state, &weights, ema.as_ref(), &optimizer)?;
        Ok(())
    }
    pub fn unsaved(&self) -> u64 {
        self.state.step - self.last_save
    }

    /// Matrix multiplication choices made for this GPU.
    pub fn matmul_report(&self) -> Vec<String> {
        self.learner.gpu.matmul_report()
    }

    fn report(&self, rollout: &Rollout, stats: &TrainStats, extra: &Extra, time: &Timing) -> Row {
        let g = &rollout.stats;
        let n = rollout.moves.len() as f64;
        let (steps, seconds) = self.recent.iter().fold((0, 0.0), |a, r| (a.0 + r.0, a.1 + r.1));
        let per = |a: f32, b: f32| if b > 0.0 { (a / b) as f64 } else { f64::NAN };
        let minutes = g.game_seconds / 60.0;
        let mut row: Row = vec![
            ("speed/steps_per_second", steps as f64 / seconds),
            ("speed/play_ms", time.play * 1e3),
            ("speed/judge_ms", time.judge * 1e3),
            ("speed/learn_ms", time.learn * 1e3),
            ("game/reward_per_step", rollout.moves.iter().map(|m| m.reward as f64).sum::<f64>() / n),
            ("game/goals_per_minute", per(g.goals, minutes)),
            ("game/goal_speed", per(g.goal_speed, g.goals)),
            ("game/touches_per_minute", per(g.touches, g.car_seconds / 60.0)),
            ("game/touch_power", per(g.touch_power, g.touches)),
            ("game/air_touch_share", per(g.air_touches, g.touches)),
            ("game/speed", per(g.speed, g.car_seconds)),
            ("game/boost", per(g.boost, g.car_seconds)),
            ("game/air_time_share", per(g.air_seconds, g.car_seconds)),
            ("game/demos_per_minute", per(g.demos, minutes)),
            ("game/bumps_per_minute", per(g.bumps, minutes)),
            ("game/seconds_per_episode", per(g.game_seconds, g.episodes)),
            ("learn/kl", stats.kl as f64),
            ("learn/clipped", stats.clipped as f64),
            ("learn/entropy", stats.entropy as f64),
            ("learn/value_error", stats.value_error as f64),
            ("learn/value_explained", extra.explained as f64),
            ("learn/grad_norm", stats.grad_norm as f64),
            ("learn/learning_rate", extra.learning_rate as f64),
            ("learn/entropy_weight", extra.entropy_weight as f64),
            ("learn/return_scale", self.state.returns.get() as f64),
        ];
        if self.cfg.sil.enabled {
            row.push(("sil/gain", stats.sil_gain as f64));
            row.push(("sil/new_moves", extra.added as f64));
            row.push(("sil/remembered", self.replay.len as f64));
        }
        if self.cfg.league.enabled {
            let shares = self.cfg.modes.shares();
            for (i, name) in ["league/rating_1v1", "league/rating_2v2", "league/rating_3v3"].into_iter().enumerate() {
                if shares[i] > 0.0 {
                    row.push((name, self.state.league.rating[i] as f64));
                }
            }
            row.push(("league/versions", self.state.league.versions.len() as f64));
        }
        row
    }
}

struct Extra {
    explained: f32,
    added: usize,
    learning_rate: f32,
    entropy_weight: f32,
}

/// Replayed rows added to each minibatch.
fn sil_rows(cfg: &Config) -> usize {
    if cfg.sil.enabled { ((cfg.ppo.minibatch as f32 * cfg.sil.share) as usize).next_multiple_of(ALIGN) } else { 0 }
}
