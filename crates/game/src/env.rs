use fastrand::Rng;
use serde::{Deserialize, Serialize};

use crate::{
    GameView, TICKS_PER_SECOND,
    action::{self, Mask},
    judge::{Card, Judge, PATHS, SETUPS, TOUCHES, Used},
    obs::ObsLayout,
    physics::{Batch, Controls, Team},
    reward::{self, CarEvents, Weights},
    start::{self, StartConfig},
};

const GRAVITY: f32 = 650.0;
/// Goals to make up a past from.
const RECENT: usize = 64;

/// The `[game]` section of the config file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EnvConfig {
    /// Physics ticks per decision. The game runs at 120 per second.
    pub tick_skip: u32,
    /// Ticks before a new action takes effect, to imitate latency in the real game.
    pub action_delay: u32,
    /// End an episode after this many seconds without a touch.
    pub no_touch_seconds: f32,
    /// End every episode after this many seconds.
    pub max_seconds: f32,
    /// Remove pointless actions, such as boosting with an empty tank.
    pub mask_actions: bool,
}

impl Default for EnvConfig {
    fn default() -> Self {
        Self { tick_skip: 8, action_delay: 0, no_touch_seconds: 30.0, max_seconds: 300.0, mask_actions: true }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    Goal(Team),
    /// Time ran out. The game would have gone on, so the critic fills in the rest.
    Timeout,
}

/// Counters for the dashboard. Rates are divided out by the reader.
#[derive(Clone, Copy, Debug, Default)]
pub struct GameStats {
    pub car_seconds: f32,
    pub game_seconds: f32,
    pub touches: f32,
    pub touch_power: f32,
    pub air_touches: f32,
    pub goals: f32,
    pub goal_speed: f32,
    pub episodes: f32,
    pub air_seconds: f32,
    pub speed: f32,
    pub boost: f32,
    pub demos: f32,
    pub bumps: f32,
    /// Sum of how unlike earlier ones the goals were. This and the rest are only counted when goals are judged.
    pub fresh: f32,
    /// Goals by touch and path, and by setup.
    pub kinds: [[f32; PATHS.len()]; TOUCHES.len()],
    pub setups: [f32; SETUPS.len()],
    /// Goals the scoring team had no part in.
    pub unclaimed: f32,
}

impl GameStats {
    pub fn add(&mut self, o: &Self) {
        self.car_seconds += o.car_seconds;
        self.game_seconds += o.game_seconds;
        self.touches += o.touches;
        self.touch_power += o.touch_power;
        self.air_touches += o.air_touches;
        self.goals += o.goals;
        self.goal_speed += o.goal_speed;
        self.episodes += o.episodes;
        self.air_seconds += o.air_seconds;
        self.speed += o.speed;
        self.boost += o.boost;
        self.demos += o.demos;
        self.bumps += o.bumps;
        self.fresh += o.fresh;
        self.kinds.iter_mut().flatten().zip(o.kinds.iter().flatten()).for_each(|(a, b)| *a += b);
        self.setups.iter_mut().zip(o.setups).for_each(|(a, b)| *a += b);
        self.unclaimed += o.unclaimed;
    }
}

/// What the rules remember about one match.
#[derive(Clone)]
struct Match {
    view: GameView,
    ticks: u32,
    ticks_since_touch: u32,
}

/// A batch of matches with the same team size. Cars are numbered match by match, blue first.
pub struct Env {
    batch: Batch,
    cfg: EnvConfig,
    starts: StartConfig,
    layout: ObsLayout,
    teams: Vec<Team>,
    matches: Vec<Match>,
    controls: Vec<Controls>,
    /// Still in effect while a new action waits out `action_delay`.
    held: Vec<Controls>,
    events: Vec<CarEvents>,
    rng: Rng,
    /// Cards of goals scored here lately.
    recent: Vec<Card>,
    pub ends: Vec<Option<End>>,
    pub stats: GameStats,
}

impl Env {
    pub fn new(matches: usize, team_size: usize, cfg: &EnvConfig, starts: &StartConfig, layout: ObsLayout, seed: u64) -> anyhow::Result<Self> {
        let cars = 2 * team_size;
        let blank = Match { view: GameView::default(), ticks: 0, ticks_since_touch: 0 };
        let mut env = Self {
            batch: Batch::new(matches, cars, seed)?,
            cfg: cfg.clone(),
            starts: starts.clone(),
            layout,
            teams: (0..cars).map(|i| if i < team_size { Team::Blue } else { Team::Orange }).collect(),
            matches: vec![blank; matches],
            controls: vec![Controls::default(); matches * cars],
            held: vec![Controls::default(); matches * cars],
            events: vec![CarEvents::default(); matches * cars],
            rng: Rng::with_seed(seed ^ 0x9E37_79B9_7F4A_7C15),
            recent: Vec::new(),
            ends: vec![Some(End::Timeout); matches],
            stats: GameStats::default(),
        };
        if layout.variety {
            env.batch.judges = vec![Judge::default(); matches];
        }
        env.reset_ended();
        Ok(env)
    }

    /// Cars in the whole batch.
    pub fn cars(&self) -> usize {
        self.controls.len()
    }
    pub fn cars_each(&self) -> usize {
        self.teams.len()
    }
    pub fn view(&self, at: usize) -> &GameView {
        &self.matches[at].view
    }
    pub fn controls(&self) -> &[Controls] {
        &self.controls
    }
    pub fn seconds(&self, at: usize) -> f32 {
        self.matches[at].ticks as f32 / TICKS_PER_SECOND
    }

    /// Start every match in `ends` over. [`Env::step`] leaves that to the caller, so the final
    /// observations can still be read.
    pub fn reset_ended(&mut self) {
        let n = self.teams.len();
        for (at, m) in self.matches.iter_mut().enumerate() {
            if self.ends[at].take().is_none() {
                continue;
            }
            if let Some(judge) = self.batch.judges.get_mut(at) {
                // Every past comes up again and again, so the bot has to keep all its ways to score.
                judge.used = std::array::from_fn(|_| Used::deal(&self.recent, &mut self.rng));
            }
            start::reset(&self.starts, &mut self.batch, at, &self.teams, &mut self.rng);
            self.controls[at * n..][..n].fill(Controls::default());
            (m.ticks, m.ticks_since_touch) = (0, 0);
            m.view.read(&self.batch, at, &self.teams, false);
        }
    }

    pub fn observe(&self, car: usize, out: &mut [f32]) {
        let n = self.teams.len();
        self.layout.write(&self.matches[car / n].view, car % n, &self.controls[car], out);
    }

    pub fn mask(&self, car: usize) -> Mask {
        let n = self.teams.len();
        action::mask(&self.matches[car / n].view.cars[car % n], self.cfg.mask_actions)
    }

    /// Advance one decision. Fills `rewards` with one number per car, and `self.ends`.
    pub fn step(&mut self, actions: &[u32], weights: &Weights, rewards: &mut [f32]) {
        self.choose(actions);
        let delay = self.cfg.action_delay.min(self.cfg.tick_skip - 1);
        self.batch.step(&[(&self.held, delay), (&self.controls, self.cfg.tick_skip - delay)]);
        self.judge(weights, rewards);
    }

    fn choose(&mut self, actions: &[u32]) {
        self.held.copy_from_slice(&self.controls);
        for (c, a) in self.controls.iter_mut().zip(actions) {
            *c = action::controls(*a as usize);
        }
    }

    fn judge(&mut self, weights: &Weights, rewards: &mut [f32]) {
        let n = self.teams.len();
        let seconds = self.cfg.tick_skip as f32 / TICKS_PER_SECOND;
        for (at, m) in self.matches.iter_mut().enumerate() {
            let cars = &self.batch.cars[at * n..][..n];
            let events = &mut self.events[at * n..][..n];
            let ball_before = m.view.ball_vel;
            let before: [(f32, bool); 8] = std::array::from_fn(|i| m.view.cars.get(i).map_or((0.0, false), |c| (c.boost, c.demoed)));
            m.view.read(&self.batch, at, &self.teams, true);
            events.fill(CarEvents::default());
            let mut touched = false;
            for (i, car) in cars.iter().enumerate() {
                if car.touched {
                    touched = true;
                    events[i].touched = true;
                    let mut change = m.view.ball_vel - ball_before;
                    change.z += GRAVITY * seconds;
                    events[i].power = change.length();
                }
                // Respawning refills some boost, which is not a pickup.
                if !car.demoed && !before[i].1 {
                    events[i].pickup = (car.boost - before[i].0).max(0.0);
                }
                for other in 0..n {
                    let (bumps, demos) = (u32::from(car.bumps[other]), u32::from(car.demos[other]));
                    // Hitting a teammate is not an achievement.
                    if self.teams[i] != self.teams[other] {
                        events[i].bumps += bumps;
                        events[i].demos += demos;
                    }
                    events[other].was_demoed |= demos > 0;
                }
            }
            m.ticks += self.cfg.tick_skip;
            m.ticks_since_touch = if touched { 0 } else { m.ticks_since_touch + self.cfg.tick_skip };
            let scored = self.batch.balls[at].scored;
            let mut worth = 1.0;
            if let (Some(team), Some(judge)) = (scored, self.batch.judges.get_mut(at)) {
                let card = judge.card(team as usize);
                let fresh = card.map_or(0.0, |c| judge.used[team as usize].freshness(c));
                worth = 1.0 - weights.repeat_loss * (1.0 - fresh);
                self.stats.fresh += fresh;
                if let Some(card) = card {
                    self.stats.kinds[card.touch as usize][card.path as usize] += 1.0;
                    self.stats.setups[card.setup as usize] += 1.0;
                    if self.recent.len() < RECENT {
                        self.recent.push(card);
                    } else {
                        self.recent[self.rng.usize(..RECENT)] = card;
                    }
                } else {
                    self.stats.unclaimed += 1.0;
                }
            }
            reward::pay(weights, &m.view, &self.teams, events, scored.map(|team| (team, worth)), seconds, &mut rewards[at * n..][..n]);
            let limit = |ticks: u32, seconds: f32| ticks as f32 >= seconds * TICKS_PER_SECOND;
            self.ends[at] = match scored {
                Some(team) => Some(End::Goal(team)),
                None if limit(m.ticks_since_touch, self.cfg.no_touch_seconds) || limit(m.ticks, self.cfg.max_seconds) => Some(End::Timeout),
                None => None,
            };
            self.stats.count(&m.view, events, seconds, scored.is_some(), self.ends[at].is_some());
        }
    }
}

impl GameStats {
    fn count(&mut self, view: &GameView, events: &[CarEvents], seconds: f32, goal: bool, over: bool) {
        self.game_seconds += seconds;
        self.goals += f32::from(goal);
        self.episodes += f32::from(over);
        if goal {
            self.goal_speed += view.ball_vel.length();
        }
        for (car, e) in view.cars.iter().zip(events) {
            self.car_seconds += seconds;
            self.speed += car.vel.length() * seconds;
            self.boost += car.boost * seconds;
            self.air_seconds += if car.on_ground { 0.0 } else { seconds };
            if e.touched {
                self.touches += 1.0;
                self.touch_power += e.power;
                self.air_touches += f32::from(!car.on_ground && view.ball_pos.z > 300.0);
            }
            self.demos += e.demos as f32;
            self.bumps += e.bumps as f32;
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use glam::{Mat3A, Vec3A};

    use super::*;
    use crate::{obs::PAD_XY, physics::{PlaceBall, PlaceCar}, reward::RewardConfig};

    /// These need the collision meshes; without them they pass without checking anything.
    pub(crate) fn meshes() -> bool {
        static ONCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ONCE.get_or_init(|| {
            let dir = std::env::var("GOOFPPO_MESHES").unwrap_or("../../collision_meshes".into());
            crate::load_meshes(std::path::Path::new(&dir)).is_ok()
        })
    }

    fn only(kind: usize) -> StartConfig {
        let mut w = [0.0; 6];
        w[kind] = 1.0;
        StartConfig { kickoff: w[0], random: w[1], ground: w[2], shot: w[3], aerial: w[4], dribble: w[5] }
    }

    #[test]
    fn pad_table_matches_the_simulator() {
        if !meshes() {
            return;
        }
        let batch = Batch::new(1, 2, 1).unwrap();
        for (i, (x, y)) in PAD_XY.iter().enumerate() {
            let pos = batch.pad_position(i);
            assert!((pos.x - *x as f32).abs() < 1.0 && (pos.y - *y as f32).abs() < 3.0, "pad {i} is at {pos}, not {x} {y}");
        }
    }

    #[test]
    fn every_start_plays_cleanly() {
        if !meshes() {
            return;
        }
        let weights = RewardConfig { goal: 1.0.into(), concede: (-1.0).into(), ..Default::default() }.at(0);
        for kind in 0..6 {
            for team in 1..=3 {
                let layout = ObsLayout::new(3);
                let cfg = EnvConfig { action_delay: kind as u32 % 3, ..Default::default() };
                let mut env = Env::new(5, team, &cfg, &only(kind), layout, kind as u64).unwrap();
                let mut rng = Rng::with_seed(9);
                let (mut obs, mut rewards) = (vec![0.0; layout.padded()], vec![0.0; env.cars()]);
                for _ in 0..200 {
                    let actions: Vec<u32> = (0..env.cars())
                        .map(|c| loop {
                            let a = rng.usize(..action::ACTIONS);
                            if action::is_allowed(&env.mask(c), a) {
                                break a as u32;
                            }
                        })
                        .collect();
                    env.step(&actions, &weights, &mut rewards);
                    for (at, end) in env.ends.iter().enumerate() {
                        if let Some(End::Goal(t)) = end {
                            let (win, lose) = if *t == Team::Blue { (0, team) } else { (team, 0) };
                            assert!(rewards[at * 2 * team + win] > rewards[at * 2 * team + lose]);
                        }
                    }
                    for c in 0..env.cars() {
                        env.observe(c, &mut obs);
                        assert!(obs.iter().all(|v| v.is_finite() && v.abs() < 12.0), "start {kind}: {obs:?}");
                    }
                    env.reset_ended();
                }
            }
        }
    }

    /// A placed car must drive, jump and touch the ball like one that got there by itself.
    #[test]
    fn placed_states_behave() {
        if !meshes() {
            return;
        }
        let place = |z: f32| {
            let axes = Mat3A::from_cols(Vec3A::Y, -Vec3A::X, Vec3A::Z);
            let far = PlaceCar { pos: Vec3A::new(3000.0, 4000.0, 17.01), vel: Vec3A::ZERO, axes, boost: 50.0 };
            let car = PlaceCar { pos: Vec3A::new(0.0, -800.0, z), vel: Vec3A::Y * 1000.0, axes, boost: 60.0 };
            ([car, far], PlaceBall { pos: Vec3A::Z * 93.15, vel: Vec3A::ZERO })
        };
        let mut batch = Batch::new(3, 2, 4).unwrap();
        for (at, z) in [(1, 17.01), (2, 900.0)] {
            let (cars, ball) = place(z);
            batch.reset(at, 5, Some((&cars, &ball)));
        }
        assert!(batch.cars[2].on_ground && batch.cars[2].boost == 60.0 && !batch.cars[4].on_ground && batch.cars[4].can_jump);
        let mut controls = [Controls::default(); 6];
        controls[2] = Controls { throttle: 1.0, boost: true, ..Default::default() };
        let mut touched = false;
        for i in 0..30 {
            batch.step(&[(&controls, 4)]);
            touched |= batch.cars[2].touched;
            if i == 5 {
                assert!(batch.cars[2].on_ground && batch.cars[2].vel.y > 1100.0 && batch.cars[2].boost < 60.0);
                assert!(batch.cars[4].vel.z < -100.0, "an airborne car must fall");
                assert_eq!(batch.balls[1].vel, Vec3A::ZERO, "nothing has touched the ball yet");
            }
        }
        assert!(touched && batch.balls[1].vel.y > 1000.0);
        assert!(!batch.cars[4].touched && batch.balls[0].scored.is_none());
    }

    /// A car on its roof that has used its flip may jump, and that puts it back on its wheels.
    #[test]
    fn a_car_gets_off_its_roof() {
        if !meshes() {
            return;
        }
        let mut env = Env::new(1, 1, &EnvConfig::default(), &only(0), ObsLayout::new(1), 3).unwrap();
        let axes = |up: f32| Mat3A::from_cols(Vec3A::Y, -Vec3A::X * up, Vec3A::Z * up);
        let far = PlaceCar { pos: Vec3A::new(3000.0, 4000.0, 17.01), vel: Vec3A::ZERO, axes: axes(1.0), boost: 0.0 };
        let car = PlaceCar { pos: Vec3A::new(0.0, -2000.0, 300.0), vel: Vec3A::ZERO, axes: axes(-1.0), boost: 0.0 };
        env.batch.reset(0, 5, Some((&[car, far], &PlaceBall { pos: Vec3A::Z * 93.15, vel: Vec3A::ZERO })));
        let view = |env: &Env| {
            let c = &env.batch.cars[0];
            crate::CarView { pos: c.pos, up: c.up, on_ground: c.on_ground, can_jump: c.can_jump, ..Default::default() }
        };
        let jump = (0..action::ACTIONS).find(|a| action::controls(*a) == Controls { jump: true, ..Default::default() }).unwrap();
        let (idle, press) = ([Controls::default(); 2], [action::controls(jump), Controls::default()]);
        // Use the jump up in the air, then fall on the roof.
        env.batch.step(&[(&press, 8), (&idle, 8)]);
        assert!(!action::is_allowed(&action::mask(&view(&env), true), jump), "nothing left to jump with in the air");
        env.batch.step(&[(&idle, 240)]);
        let car = view(&env);
        assert!(!car.can_jump && !car.on_ground && car.up.z < -0.9, "{car:?}");
        assert!(action::is_allowed(&action::mask(&car, true), jump), "{car:?}");
        env.batch.step(&[(&press, 8), (&idle, 240)]);
        assert!(env.batch.cars[0].on_ground);
    }

    #[test]
    fn a_goal_stops_the_match_and_a_reset_clears_it() {
        if !meshes() {
            return;
        }
        let axes = Mat3A::IDENTITY;
        let cars = [-3000.0, 3000.0].map(|x| PlaceCar { pos: Vec3A::new(x, 0.0, 17.01), vel: Vec3A::ZERO, axes, boost: 0.0 });
        let mut batch = Batch::new(1, 2, 4).unwrap();
        for (side, team) in [(1.0, Team::Blue), (-1.0, Team::Orange)] {
            let ball = PlaceBall { pos: Vec3A::new(0.0, side * 4900.0, 300.0), vel: Vec3A::Y * side * 3000.0 };
            batch.reset(0, 1, Some((&cars, &ball)));
            assert_eq!(batch.balls[0].scored, None);
            batch.step(&[(&[Controls::default(); 2], 40)]);
            assert_eq!(batch.balls[0].scored, Some(team));
        }
    }
}
