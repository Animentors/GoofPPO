//! Plays the games.
//!
//! Players are split into shifts. While the GPU picks moves for one, the CPU runs physics for
//! the others, so neither waits for long. The physics threads stay awake for the whole rollout:
//! letting them sleep between two decisions and waking them again costs more than it saves.

use std::{
    sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Instant,
};

use anyhow::{Context, Result};
use crossbeam_channel::{Receiver, Sender, TryRecvError, unbounded};
use fastrand::Rng;
use goofppo_game::{Env, ObsLayout, Team, env::{End, GameStats}, reward::Weights as RewardWeights};
use goofppo_gpu::{Actor, Players, Table, WeightSet};
use half::{f16, slice::HalfFloatSliceExt};
use rayon::prelude::*;
use thread_priority::ThreadPriority;

use crate::{config::Config, update::ALIGN};

/// Rows are handed to the GPU in blocks of this size, which keeps every offset aligned.
const BLOCK: usize = 8;

/// Into how many groups the players can be split, the usual one first. They take turns on the GPU: more
/// of them hide its delay better, but it is slower with small pieces of work.
pub const SHIFTS: [usize; 3] = [2, 1, 4];

/// Matches stepped together. Few, to spread the work evenly over the cores.
const GROUP: usize = 4;

/// What some players see, and what they may do.
#[derive(Default)]
struct Rows {
    obs: Vec<f16>,
    masks: Vec<[u32; 4]>,
}

impl Rows {
    fn clear(&mut self) {
        self.obs.clear();
        self.masks.clear();
    }
    fn extend(&mut self, other: &Rows) {
        self.obs.extend_from_slice(&other.obs);
        self.masks.extend_from_slice(&other.masks);
    }
    fn players(&self) -> Players<'_> {
        Players { obs: &self.obs, masks: &self.masks }
    }
}

/// What the learner's side got out of one decision, one entry per learner row.
#[derive(Clone, Copy)]
struct Outcome {
    reward: f32,
    end: Option<End>,
    orange: bool,
}

/// A few matches of one kind, with everything a physics thread needs to play them.
struct Group {
    env: Env,
    /// Position in the shift, which decides where its rows go.
    place: usize,
    mode: usize,
    /// Slot of the old version on the other side.
    versus: Option<usize>,
    /// Is this car played by the learner?
    mine: Vec<bool>,
    actions: Vec<u32>,
    rewards: Vec<f32>,
    learners: Rows,
    others: Rows,
    outcomes: Vec<Outcome>,
    goals: Vec<LeagueGoal>,
    /// Last look at games that ran out of time, by learner row of the group.
    cut: Vec<(usize, Vec<f16>)>,
    /// One observation, before it is converted.
    view: Vec<f32>,
}

impl Group {
    fn new(cfg: &Config, place: usize, (mode, versus, matches): (usize, Option<usize>, usize), seed: u64) -> Result<Self> {
        let team = mode + 1;
        let env = Env::new(matches, team, &cfg.game, &cfg.starts, cfg.layout(), seed)?;
        let cars = env.cars();
        let mut group = Self {
            env,
            place,
            mode,
            versus,
            // Against old versions the learner is blue in even matches and orange in odd ones.
            mine: (0..cars).map(|c| versus.is_none() || (c / team) % 4 == 0 || (c / team) % 4 == 3).collect(),
            actions: vec![0; cars],
            rewards: vec![0.0; cars],
            learners: Rows::default(),
            others: Rows::default(),
            outcomes: Vec::new(),
            goals: Vec::new(),
            cut: Vec::new(),
            view: vec![0.0; cfg.layout().padded()],
        };
        group.look();
        Ok(group)
    }

    /// Write down what every player sees and may do.
    fn look(&mut self) {
        self.learners.clear();
        self.others.clear();
        for (car, mine) in self.mine.iter().enumerate() {
            let rows = if *mine { &mut self.learners } else { &mut self.others };
            self.env.observe(car, &mut self.view);
            push_halves(&mut rows.obs, &self.view);
            let bits = self.env.mask(car);
            rows.masks.push([bits[0], bits[1], bits[2], 0]);
        }
    }

    /// Play one decision.
    fn play(&mut self, weights: &RewardWeights) {
        self.env.step(&self.actions, weights, &mut self.rewards);
        self.outcomes.clear();
        let n = self.env.cars_each();
        for (car, _) in self.mine.iter().enumerate().filter(|(_, mine)| **mine) {
            let (end, orange) = (self.env.ends[car / n], car % n >= n / 2);
            match (end, self.versus) {
                (Some(End::Timeout), _) => {
                    self.env.observe(car, &mut self.view);
                    let mut obs = Vec::new();
                    push_halves(&mut obs, &self.view);
                    self.cut.push((self.outcomes.len(), obs));
                }
                // Count the goal once per match, not once per teammate.
                (Some(End::Goal(team)), Some(slot)) if car % (n / 2) == 0 => {
                    self.goals.push(LeagueGoal { slot, mode: self.mode, ours: (team == Team::Orange) == orange });
                }
                _ => {}
            }
            self.outcomes.push(Outcome { reward: self.rewards[car], end, orange });
        }
        self.env.reset_ended();
        self.look();
    }
}

fn push_halves(out: &mut Vec<f16>, view: &[f32]) {
    let start = out.len();
    out.resize(start + view.len(), f16::ZERO);
    out[start..].convert_from_f32_slice(view);
}

/// Groups that must all be played before their shift can go on.
struct Turn {
    left: AtomicUsize,
    done: Mutex<Vec<Group>>,
}

/// Work for a physics thread, and where the last one to finish a turn reports.
struct Job {
    group: Group,
    turn: std::sync::Arc<Turn>,
    report: Sender<Vec<Group>>,
}

/// Plays whatever comes up until every shift is over.
fn work(jobs: &Receiver<Job>, weights: &RewardWeights) {
    // The threads that keep the GPU fed go first. It is no loss where this is not possible.
    let _ = ThreadPriority::Crossplatform(30u8.try_into().expect("below 100")).set_for_current();
    loop {
        match jobs.try_recv() {
            Ok(Job { mut group, turn, report }) => {
                group.play(weights);
                let mut done = turn.done.lock().unwrap();
                done.push(group);
                if turn.left.fetch_sub(1, Ordering::Relaxed) == 1 {
                    // A shift that has failed no longer listens.
                    let _ = report.send(std::mem::take(&mut *done));
                }
            }
            Err(TryRecvError::Empty) => std::thread::yield_now(),
            Err(TryRecvError::Disconnected) => return,
        }
    }
}

struct Shift {
    groups: Vec<Group>,
    learners: Rows,
    others: Rows,
    seed: Rng,
    /// Set up when the first game starts.
    table: Option<Table>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fate {
    Playing,
    /// A goal was scored, for or against.
    Goal {
        ours: bool,
    },
    /// Out of time. The number is the row holding the final observation.
    Timeout(u32),
}

/// What one player did in one decision.
#[derive(Clone, Copy, Debug)]
pub struct Move {
    pub ints: [u32; 4],
    pub logp: f32,
    pub reward: f32,
    pub fate: Fate,
}

/// A goal in a match against an old version.
#[derive(Clone, Copy, Debug)]
pub struct LeagueGoal {
    pub slot: usize,
    pub mode: usize,
    pub ours: bool,
}

pub struct Rollout {
    /// Where it starts in the GPU's sample store. All other rows count from here.
    pub base: usize,
    pub players: usize,
    /// Indexed by row: `decision * players + player`.
    pub moves: Vec<Move>,
    /// Rows used in the store: moves, final observations, then timeouts.
    pub stored: usize,
    pub goals: Vec<LeagueGoal>,
    pub stats: GameStats,
    pub seconds: f64,
}

pub struct Collector {
    shifts: Vec<Shift>,
    layout: ObsLayout,
    threads: usize,
    pub players: usize,
    pub horizon: usize,
}

/// Groups of matches that give one shift about `rows` learning players: mode, opponent, matches.
fn plan(cfg: &Config, rows: usize) -> Vec<(usize, Option<usize>, usize)> {
    let league = if cfg.league.enabled { cfg.league.share } else { 0.0 };
    let shares = cfg.modes.shares();
    let (mut solo, mut versus) = (Vec::new(), Vec::new());
    let split = |out: &mut Vec<_>, mode, slot, mut matches: usize| {
        while matches > 0 {
            let n = matches.min(GROUP);
            out.push((mode, slot, n));
            matches -= n;
        }
    };
    for (mode, share) in shares.into_iter().enumerate().filter(|(_, s)| *s > 0.0) {
        let team = mode + 1;
        let want = share * rows as f32;
        let blocks = |players: f32, per_match: usize| (players / per_match as f32 / BLOCK as f32).round() as usize * BLOCK;
        let fights = blocks(want * league / cfg.league.opponents as f32, team);
        for slot in 0..cfg.league.opponents {
            split(&mut versus, mode, Some(slot), fights);
        }
        let left = (want - (fights * team * cfg.league.opponents) as f32).max(0.0);
        split(&mut solo, mode, None, blocks(left, 2 * team).max(BLOCK));
    }
    // Opponent rows must be contiguous per slot.
    versus.sort_by_key(|(_, slot, _)| *slot);
    solo.extend(versus);
    solo
}

impl Shift {
    fn new(cfg: &Config, rows: usize, seed: u64) -> Result<Self> {
        let groups = plan(cfg, rows)
            .into_par_iter()
            .enumerate()
            .map(|(i, kind)| Group::new(cfg, i, kind, seed + i as u64))
            .collect::<Result<_>>()?;
        let mut shift = Self { groups, learners: Rows::default(), others: Rows::default(), seed: Rng::with_seed(!seed), table: None };
        shift.look();
        Ok(shift)
    }

    /// Put the rows of all groups in order. Every opponent slot has equally many, one slot after
    /// the other.
    fn look(&mut self) {
        self.learners.clear();
        self.others.clear();
        for g in &self.groups {
            self.learners.extend(&g.learners);
            self.others.extend(&g.others);
        }
    }

    /// Play one decision per entry of `desk`, which holds a place for every learner's move. What
    /// they see goes into the sample store from row `first` on, in between that of the other shifts.
    fn play(&mut self, actor: &Actor, jobs: &Sender<Job>, first: usize, every: usize, desk: Vec<&mut [Move]>) -> Result<Ends> {
        let mut out = Ends::default();
        let rows = self.learners.masks.len();
        let table = self.table.take().context("the table is set up before playing")?;
        let (report, reports) = unbounded();
        for (t, moves) in desk.into_iter().enumerate() {
            let others = (!self.others.masks.is_empty()).then(|| self.others.players());
            let picks = actor.act(&table, first + every * t * rows, self.learners.players(), others, self.seed.u32(..))?.wait()?;
            for ((m, p), mask) in moves.iter_mut().zip(picks.chunks_exact(2)).zip(&self.learners.masks) {
                (m.ints, m.logp) = ([p[0], mask[0], mask[1], mask[2]], f32::from_bits(p[1]));
            }
            let (mut mine, mut theirs) = (picks.chunks_exact(2), picks[2 * Table::others_at(rows)..].chunks_exact(2));
            let turn = std::sync::Arc::new(Turn { left: AtomicUsize::new(self.groups.len()), done: Mutex::new(Vec::with_capacity(self.groups.len())) });
            for mut group in self.groups.drain(..) {
                for (action, learns) in group.actions.iter_mut().zip(&group.mine) {
                    let from = if *learns { &mut mine } else { &mut theirs };
                    *action = from.next().expect("every player has a choice")[0];
                }
                jobs.send(Job { group, turn: turn.clone(), report: report.clone() }).ok().context("the physics threads are gone")?;
            }
            self.groups = reports.recv().context("the physics threads are gone")?;
            self.groups.sort_unstable_by_key(|g| g.place);
            let mut row = 0;
            for g in &mut self.groups {
                out.goals.append(&mut g.goals);
                out.views.extend(g.cut.drain(..).map(|(i, obs)| (t, row + i, obs)));
                for (m, o) in moves[row..].iter_mut().zip(&g.outcomes) {
                    m.reward = o.reward;
                    if let Some(End::Goal(team)) = o.end {
                        m.fate = Fate::Goal { ours: (team == Team::Orange) == o.orange };
                    }
                }
                row += g.outcomes.len();
            }
            self.look();
        }
        self.table = Some(table);
        Ok(out)
    }
}

/// How the games of one shift ended.
#[derive(Default)]
struct Ends {
    goals: Vec<LeagueGoal>,
    /// Last look at games that ran out of time: decision, learner row, observation.
    views: Vec<(usize, usize, Vec<f16>)>,
}

impl Collector {
    /// `count` is one of [`SHIFTS`], and `threads` how many work on the physics.
    pub fn new(cfg: &Config, count: usize, threads: usize) -> Result<Self> {
        let shift = |i: u64| Shift::new(cfg, cfg.ppo.players / count, cfg.run.seed.wrapping_mul(1_000_003).wrapping_add(i << 32));
        let shifts = (0..count as u64).map(shift).collect::<Result<Vec<_>>>()?;
        let players = shifts.iter().map(|s| s.learners.masks.len()).sum();
        Ok(Self { shifts, layout: cfg.layout(), threads, players, horizon: cfg.ppo.horizon })
    }

    /// Rows of the sample store and seats at the table that are enough for every one of [`SHIFTS`].
    pub fn most(&self, cfg: &Config) -> (usize, usize) {
        let mut most = (self.rows(), self.seats());
        for count in SHIFTS {
            let rows = plan(cfg, cfg.ppo.players / count).iter().map(|(mode, versus, n)| n * (mode + 1) * if versus.is_some() { 1 } else { 2 }).sum::<usize>();
            most = (most.0.max((count * rows * (self.horizon + 2)).next_multiple_of(ALIGN)), most.1.max(rows));
        }
        most
    }
    pub fn set_threads(&mut self, threads: usize) {
        self.threads = threads;
    }

    /// Rows the sample store needs: every move, one final look per player, and timeouts.
    pub fn rows(&self) -> usize {
        (self.players * (self.horizon + 2)).next_multiple_of(ALIGN)
    }
    pub fn opponent_rows(&self) -> usize {
        self.shifts.iter().map(|s| s.others.masks.len()).sum::<usize>()
    }
    pub fn matches(&self) -> usize {
        self.shifts.iter().flat_map(|s| &s.groups).map(|g| g.env.ends.len()).sum()
    }
    /// Most players the GPU has to decide for at once.
    pub fn seats(&self) -> usize {
        self.shifts.iter().map(|s| s.others.masks.len()).max().unwrap_or(0).max(self.shift_rows())
    }
    /// Learning players per shift.
    pub fn shift_rows(&self) -> usize {
        self.shifts[0].learners.masks.len()
    }

    /// Play `horizon` decisions. `crowd` holds one policy per opponent slot. What the players see
    /// goes into the sample store from row `base` on.
    pub fn collect(&mut self, actor: &Actor, crowd: &WeightSet, weights: &RewardWeights, base: usize) -> Result<Rollout> {
        let begin = Instant::now();
        let (players, horizon, width) = (self.players, self.horizon, self.layout.padded());
        let (shift_rows, count) = (self.shift_rows(), self.shifts.len());
        for shift in self.shifts.iter_mut().filter(|s| s.table.is_none()) {
            let others = shift.others.masks.len();
            shift.table = Some(actor.table(shift_rows, (others > 0).then_some((crowd, others)))?);
        }
        let blank = Move { ints: [0; 4], logp: 0.0, reward: 0.0, fate: Fate::Playing };
        let mut moves = vec![blank; players * horizon];
        let mut desks: Vec<Vec<&mut [Move]>> = (0..count).map(|_| Vec::new()).collect();
        moves.chunks_exact_mut(shift_rows).enumerate().for_each(|(i, chunk)| desks[i % count].push(chunk));

        let (jobs, todo) = unbounded();
        let ends: Vec<Ends> = std::thread::scope(|s| {
            for _ in 0..self.threads {
                let todo = todo.clone();
                s.spawn(move || work(&todo, weights));
            }
            let playing: Vec<_> = self
                .shifts
                .iter_mut()
                .zip(desks)
                .enumerate()
                .map(|(h, (shift, desk))| {
                    let jobs = jobs.clone();
                    s.spawn(move || shift.play(actor, &jobs, base + h * shift_rows, count, desk))
                })
                .collect();
            // The physics threads stop when the last shift lets go of the queue.
            drop(jobs);
            playing.into_iter().map(|p| p.join().expect("a play thread panicked")).collect::<Result<_>>()
        })?;

        let mut goals = Vec::new();
        // Final observations of timed-out games, to be judged by the critic.
        let mut cut: Vec<f16> = Vec::new();
        let first_cut = players * (horizon + 1);
        for (h, ends) in ends.into_iter().enumerate() {
            goals.extend(ends.goals);
            for (t, row, obs) in ends.views {
                let spare = first_cut + cut.len() / width;
                // Out of room: treat it as an ending. This takes a rare pile-up of timeouts.
                let fits = spare < players * (horizon + 2);
                moves[t * players + h * shift_rows + row].fate = if fits { Fate::Timeout(spare as u32) } else { Fate::Goal { ours: false } };
                if fits {
                    cut.extend_from_slice(&obs);
                }
            }
        }
        // What everyone sees after the last move, so the critic can finish the story.
        for (h, shift) in self.shifts.iter().enumerate() {
            actor.store_obs(base + horizon * players + h * shift_rows, &shift.learners.obs);
        }
        let cuts = cut.len() / width;
        if cuts > 0 {
            cut.resize(cuts.next_multiple_of(BLOCK) * width, f16::ZERO);
            actor.store_obs(base + first_cut, &cut[..cut.len().min(players * width)]);
        }
        let mut stats = GameStats::default();
        for g in self.shifts.iter_mut().flat_map(|h| &mut h.groups) {
            stats.add(&std::mem::take(&mut g.env.stats));
        }
        Ok(Rollout { base, players, moves, stored: first_cut + cuts, goals, stats, seconds: begin.elapsed().as_secs_f64() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// There is room for the games however they are split.
    #[test]
    fn every_split_fits() {
        let Ok(meshes) = std::env::var("GOOFPPO_MESHES") else { return };
        goofppo_game::load_meshes(std::path::Path::new(&meshes)).unwrap();
        let mut cfg = Config::default();
        (cfg.modes.ones, cfg.modes.twos, cfg.modes.threes) = (0.5, 0.3, 0.2);
        cfg.ppo.players = 1024;
        let all: Vec<Collector> = SHIFTS.iter().map(|n| Collector::new(&cfg, *n, 4).unwrap()).collect();
        let most = all[0].most(&cfg);
        for c in &all {
            assert!(c.rows() <= most.0 && c.seats() <= most.1, "{} {} {most:?}", c.rows(), c.seats());
            assert!(c.players.abs_diff(1024) <= 128, "{}", c.players);
        }
    }

    #[test]
    fn plans_are_aligned_and_close_to_the_request() {
        for (modes, share) in [([1.0, 0.0, 0.0], 0.2), ([1.0, 1.0, 1.0], 0.25), ([0.0, 0.0, 1.0], 0.0)] {
            let mut cfg = Config::default();
            (cfg.modes.ones, cfg.modes.twos, cfg.modes.threes) = (modes[0], modes[1], modes[2]);
            cfg.league.share = share;
            let kinds = plan(&cfg, 1024);
            let learners: usize = kinds.iter().map(|(mode, v, n)| if v.is_some() { n * (mode + 1) } else { n * 2 * (mode + 1) }).sum();
            assert!((900..1150).contains(&learners), "{learners}");
            assert_eq!(learners % BLOCK, 0);
            for slot in 0..cfg.league.opponents {
                let rows: usize = kinds.iter().filter(|(_, v, _)| *v == Some(slot)).map(|(mode, _, n)| n * (mode + 1)).sum();
                assert_eq!(rows % BLOCK, 0);
            }
        }
    }
}
