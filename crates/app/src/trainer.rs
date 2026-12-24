//! The training loop: play, learn, repeat. The next games can be played while learning.

use std::{collections::VecDeque, io::Write, path::Path, time::Instant};

use anyhow::{Result, ensure};
use fastrand::Rng;
use goofppo_gpu::{Gpu, Learner, LossConfig, SLICE, Sizes, TrainStats, WeightSet};

use crate::{
    checkpoint::{self, RunDir, State},
    collector::{Collector, Rollout, SHIFTS},
    tune::{Setup, Step, Tuner, Tuning},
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
    /// Games played during the last update, to learn from in the next one.
    ahead: Option<Rollout>,
    /// Minibatch size the GPU kernels were last timed for.
    tuned: usize,
    /// The networks of the old versions, and the step each was saved at.
    crowd: WeightSet,
    opponents: Vec<Option<u64>>,
    replay: Replay,
    /// What is known about this computer, and the search for the best way to use it.
    tuning: Tuning,
    tuner: Option<Tuner>,
    setup: Setup,
    /// Change to this when the games of now are learned from.
    switch: Option<Setup>,
    log: Option<MetricsLog>,
    rng: Rng,
    last_save: u64,
    last_version: u64,
    /// Steps and seconds of recent updates, for a steady speed reading.
    recent: VecDeque<(u64, f64)>,
    /// Things worth telling that happened since the last look.
    pub news: Vec<String>,
}

/// Where each second of an update went.
#[derive(Clone, Copy, Debug, Default)]
struct Timing {
    play: f64,
    learn: f64,
}

impl Trainer {
    /// Start a run, or continue from `resume`. Without `write`, nothing touches the disk.
    pub fn new(cfg: Config, resume: Option<&Path>, write: bool, mut say: impl FnMut(String)) -> Result<Self> {
        cfg.check()?;
        let spec = cfg.spec()?;
        let run = RunDir::new(&cfg.run.name);
        let gpu = Gpu::open(cfg.run.gpu)?;
        let tuning = Tuning::load(&Tuning::file(), gpu.name());
        tuning.tell(&gpu);
        let precision = if gpu.is_half() { "half precision" } else { "full precision (this GPU has no usable tensor cores)" };
        say(format!("GPU: {}, {precision}", gpu.name()));

        let loaded = resume.map(|dir| checkpoint::load(dir, &spec, cfg.layout())).transpose()?;
        let weights = loaded.as_ref().map_or_else(|| spec.init(cfg.run.seed), |l| l.weights.clone());
        let mut state = loaded.as_ref().map_or_else(State::default, |l| l.state.clone());

        say("Setting up the arenas...".into());
        let known = tuning.setup(&cfg).filter(|s| SHIFTS.contains(&s.shifts) && s.slice > 0 && s.threads > 0);
        let setup = known.unwrap_or(Setup { shifts: SHIFTS[0], slice: SLICE, threads: rayon::current_num_threads() });
        let tuner = known.is_none().then(|| Tuner::new(setup, &SHIFTS, cfg.ppo.minibatch + sil_rows(&cfg), cfg.run.threads == 0));
        if tuner.is_some() {
            say("New computer or new settings: the first minute of training also finds out what is fastest here".into());
        }
        let collector = Collector::new(&cfg, setup.shifts, setup.threads)?;
        let ppo_rows = cfg.ppo.minibatch;
        ensure!(
            collector.players * collector.horizon >= ppo_rows,
            "ppo.players x ppo.horizon must fill at least one minibatch"
        );
        // One part of the sample store is learned from while the other fills up.
        let (most_rows, seats) = collector.most(&cfg);
        let store = most_rows * if cfg.ppo.play_ahead { 2 } else { 1 };
        let replay = Replay::new(store, &cfg.sil);
        let sizes = Sizes {
            samples: (store + if cfg.sil.enabled { cfg.sil.replay } else { 0 }).max(ppo_rows * 2),
            batch: ppo_rows + sil_rows(&cfg),
            seats,
        };
        let mut learner = Learner::new(gpu, &spec, &cfg.optimizer, sizes, &weights)?;
        learner.slice = setup.slice;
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
            // A checkpoint lies in `runs/<name>/checkpoints/<step>`, its league in `runs/<name>/league`.
            if let Some(source) = resume.and_then(|dir| dir.ancestors().nth(2)) {
                let lost = state.league.gather(&source.join("league"), &run.league())?;
                if lost > 0 {
                    say(format!("{lost} old versions are gone from the league: their files no longer exist"));
                }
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
            news: Vec::new(),
            cfg,
            state,
            run,
            learner,
            collector,
            ahead: None,
            tuning,
            tuner,
            setup,
            switch: None,
            tuned: 0,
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
                let (step, weights) = self.state.league.load(i, &self.run.league(), self.cfg.layout())?;
                self.crowd.replace(&self.learner.gpu, slot, &weights);
                self.opponents[slot] = Some(step);
            }
        Ok(())
    }

    /// One round of playing and learning.
    pub fn update(&mut self) -> Result<Row> {
        let begin = Instant::now();
        let step = self.state.step;
        let mut weights = self.cfg.rewards.at(step);
        weights.average_worth = self.state.variety.average_worth(weights.repeat_loss);
        let rollout = match self.ahead.take() {
            Some(rollout) => rollout,
            None => {
                self.learner.publish();
                let rollout = self.collector.collect(&self.learner.actor, &self.crowd, &weights, 0)?;
                self.count_goals(&rollout);
                rollout
            }
        };
        let extra_rows = if self.replay.len >= 1024 && !self.cfg.sil.weight.is_off() { sil_rows(&self.cfg) } else { 0 };
        // The kernels for a new size are timed first, which takes a quiet GPU.
        let batch = self.cfg.ppo.minibatch + extra_rows;
        let ready = std::mem::replace(&mut self.tuned, batch) == batch;
        // Games that are played ahead would be split in the old way.
        let ahead = self.cfg.ppo.play_ahead && ready && self.switch.is_none();

        let mark = Instant::now();
        let mut lesson = Lesson { cfg: &self.cfg, state: &mut self.state, learner: &mut self.learner, replay: &mut self.replay, rng: &mut self.rng };
        let (stats, extra, learn) = if ahead {
            lesson.learner.publish();
            let (gpu, actor) = (lesson.learner.gpu.clone(), lesson.learner.actor.clone());
            let base = if rollout.base == 0 { self.collector.rows() } else { 0 };
            let (collector, crowd, weights) = (&mut self.collector, &self.crowd, &weights);
            gpu.share(Some(self.cfg.ppo.horizon));
            let playing = gpu.clone();
            let (learned, next) = std::thread::scope(|s| {
                let next = s.spawn(move || {
                    let next = collector.collect(&actor, crowd, weights, base);
                    // Nobody has to wait for the GPU any more.
                    playing.share(None);
                    next
                });
                let learned = lesson.learn(&rollout, extra_rows).map(|(stats, extra)| (stats, extra, mark.elapsed()));
                (learned, next.join().expect("a play thread panicked"))
            });
            gpu.share(None);
            let next = next?;
            self.count_goals(&next);
            self.ahead = Some(next);
            learned?
        } else {
            let (stats, extra) = lesson.learn(&rollout, extra_rows)?;
            (stats, extra, mark.elapsed())
        };
        let time = Timing { play: rollout.seconds, learn: learn.as_secs_f64() };

        self.state.updates += 1;
        self.state.step += rollout.moves.len() as u64;
        self.steer(stats.kl);
        if self.cfg.layout().variety {
            self.count_kinds(&rollout)?;
        }
        self.state.entropy.update(self.cfg.ppo.target_entropy.at(self.state.step), stats.entropy);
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
        self.tune(seconds)?;
        let row = self.report(&rollout, &stats, &extra, &time);
        if let Some(log) = &mut self.log {
            log.write(self.state.step, &row)?;
        }
        Ok(row)
    }

    /// Is it still finding out what is fastest?
    pub fn is_tuning(&self) -> bool {
        self.tuner.is_some() || self.switch.is_some()
    }
    pub fn setup(&self) -> Setup {
        self.setup
    }
    /// Find out again, as on a new computer.
    pub fn tune_again(&mut self) {
        self.tuning.forget();
        self.tuner = Some(Tuner::new(self.setup, &SHIFTS, self.cfg.ppo.minibatch + sil_rows(&self.cfg), self.cfg.run.threads == 0));
    }

    /// After every update: change how the work is cut up, and remember what was best. Nothing of this changes what the bot learns.
    fn tune(&mut self, seconds: f64) -> Result<()> {
        if self.ahead.is_none() && let Some(to) = self.switch.take() {
            if to.shifts != self.setup.shifts {
                self.collector = Collector::new(&self.cfg, to.shifts, to.threads)?;
            }
            self.collector.set_threads(to.threads);
            self.learner.slice = to.slice;
            self.setup = to;
            self.tuned = 0;
        }
        let mut save = self.tuning.learn(&self.learner.gpu);
        match self.tuner.as_mut().map_or(Step::Go, |t| t.after(seconds)) {
            Step::Go => {}
            Step::Switch(to) => self.switch = Some(to),
            Step::Done(best, gain) => {
                self.tuner = None;
                self.switch = (best != self.setup).then_some(best);
                self.tuning.keep(&self.cfg, best);
                save = true;
                let faster = if gain > 1.005 { format!(", {:.0}% faster than before", 100.0 * (gain - 1.0)) } else { String::new() };
                self.news.push(format!("Tuned for this computer{faster}: {} groups of players, up to {} rows at once, {} CPU threads", best.shifts, best.slice, best.threads));
            }
        }
        if save && let Err(e) = self.tuning.save(&Tuning::file()) {
            // It only has to find out again next time.
            self.news.push(format!("Could not save the tuning: {e:#}"));
        }
        Ok(())
    }

    /// Credit the old versions on the other side. They must not have changed since these games.
    fn count_goals(&mut self, rollout: &Rollout) {
        for g in &rollout.goals {
            if let Some(step) = self.opponents[g.slot] {
                self.state.league.goal(step, g.mode, g.ours);
            }
        }
    }

    /// Kinds of goals. The first of each is written down in `goal_book.txt`.
    fn count_kinds(&mut self, rollout: &Rollout) -> Result<()> {
        let step = self.state.step;
        for kind in self.state.variety.add(&rollout.stats, step) {
            let line = format!("New kind of goal at {} steps: {kind}", crate::dashboard::short(step as f64));
            if self.log.is_some() {
                let mut book = std::fs::OpenOptions::new().create(true).append(true).open(self.run.0.join("goal_book.txt"))?;
                writeln!(book, "{line}")?;
            }
            self.news.push(line);
        }
        Ok(())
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
        if self.cfg.layout().variety {
            self.state.variety.report(&mut row);
        }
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

/// What learning touches. The games being played meanwhile use the rest of the [`Trainer`].
struct Lesson<'a> {
    cfg: &'a Config,
    state: &'a mut State,
    learner: &'a mut Learner,
    replay: &'a mut Replay,
    rng: &'a mut Rng,
}

impl Lesson<'_> {
    fn learn(&mut self, rollout: &Rollout, extra_rows: usize) -> Result<(TrainStats, Extra)> {
        let step = self.state.step;
        let (moves, players) = (&rollout.moves, rollout.players);
        let gamma = self.cfg.ppo.gamma.at(step);
        let ints: Vec<[u32; 4]> = moves.iter().map(|m| m.ints).collect();
        // The network may have changed since it played these moves. Looking at them again lets
        // PPO start from what it would do now.
        let (mut values, logps) = self.learner.review(rollout.base, moves.len(), rollout.stored, &ints)?;
        let scale = self.state.returns.get();
        values.iter_mut().for_each(|v| *v *= scale);
        let targets = update::advantages(moves, &values, players, gamma, self.cfg.ppo.lambda);
        self.state.returns.add(&targets.returns);
        let scale = self.state.returns.get();

        let mut adv = targets.advantages;
        update::normalize(&mut adv);
        for ((a, now), m) in adv.iter_mut().zip(&logps).zip(moves) {
            *a *= update::relevance(m.logp, *now);
        }
        let mut floats: Vec<[f32; 4]> = (0..moves.len()).map(|i| [logps[i], adv[i], targets.returns[i] / scale, 1.0]).collect();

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
            self.learner.store_samples(rollout.base, &ints, &floats);
            let rows: Vec<u32> = good.iter().map(|g| rollout.base as u32 + g.0).collect();
            self.learner.move_rows(&self.replay.add(&rows));
            floats = plain;
        }

        let rows = (0..moves.len()).map(|i| (rollout.base + i) as u32).collect();
        self.learner.store_samples(rollout.base, &ints, &floats);
        let index = update::schedule(rows, &self.cfg.ppo, (extra_rows > 0).then_some((&*self.replay, extra_rows)), self.rng);
        let sil_weight = sil.weight.at(step);
        // Replayed rows are averaged over fresh rows, so scale by their share.
        let share = extra_rows as f32 / self.cfg.ppo.minibatch as f32;
        let balance = if share > 0.0 { 1.0 / share } else { 0.0 };
        let loss = LossConfig {
            learning_rate: self.cfg.ppo.learning_rate.at(step) * self.state.lr_scale,
            clip: self.cfg.ppo.clip,
            entropy: self.cfg.ppo.entropy.at(step) * self.state.entropy.scale,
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
