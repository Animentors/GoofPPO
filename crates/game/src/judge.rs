//! Says how each goal was scored, for a bot that should not score the same goal twice.
//!
//! Every goal gets a [`Card`] with three stamps: how the ball was last touched, what it did after
//! that, and how the chance came about. The stamps are few and far apart on purpose. With finer ones,
//! nearly every goal would count as new without the bot doing anything new.

use fastrand::Rng;
use glam::Vec3A;
use rocketsim::{Arena, ArenaEvent};

pub const TOUCHES: [&str; 8] = ["ground hit", "low jump", "low flip", "wall hit", "aerial", "air flip", "flip reset", "pinch"];
pub const PATHS: [&str; 6] = ["straight", "floor bounce", "lob", "side wall", "backboard", "ceiling"];
pub const SETUPS: [&str; 7] = ["first touch", "follow-up", "dribble", "steal", "double tap", "off a demo", "from kickoff"];
pub const STAMPS: usize = TOUCHES.len() + PATHS.len() + SETUPS.len();
/// Kinds of goals by touch and path alone, for measuring variety.
pub const KINDS: usize = TOUCHES.len() * PATHS.len();

const TICKS: u32 = 120;
/// A car above this is in the air for real, and not just hopping.
const HIGH: f32 = 300.0;
/// A ball that went above this on its way was lobbed.
const LOB: f32 = 900.0;
/// Where the backboard begins, just above the crossbar.
const BOARD: f32 = 650.0;
/// A car this low has landed, if only on its roof.
const ROOF: f32 = 70.0;
/// How much of a stamp's use is still remembered after each further goal.
const MEMORY: f32 = 0.75;

/// Place of each of the three stamps in its list.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Card {
    pub touch: u8,
    pub path: u8,
    pub setup: u8,
}

impl Card {
    /// Where the three stamps are in a list of all of them.
    pub fn places(self) -> [usize; 3] {
        [self.touch as usize, TOUCHES.len() + self.path as usize, TOUCHES.len() + PATHS.len() + self.setup as usize]
    }
    pub fn kind(self) -> usize {
        self.touch as usize * PATHS.len() + self.path as usize
    }
    pub fn names(self) -> [&'static str; 3] {
        [TOUCHES[self.touch as usize], PATHS[self.path as usize], SETUPS[self.setup as usize]]
    }
    fn any(rng: &mut Rng) -> Self {
        Self { touch: rng.u8(..TOUCHES.len() as u8), path: rng.u8(..PATHS.len() as u8), setup: rng.u8(..SETUPS.len() as u8) }
    }
}

/// How recently a team has used each stamp: 1 in its last goal, less with every goal since.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Used(pub [f32; STAMPS]);

impl Used {
    /// 1 for a goal with three new stamps, 0 for the same goal again.
    pub fn freshness(&self, card: Card) -> f32 {
        1.0 - card.places().iter().map(|p| self.0[*p]).sum::<f32>() / 3.0
    }
    pub fn add(&mut self, card: Card) {
        self.0.iter_mut().for_each(|u| *u *= MEMORY);
        card.places().iter().for_each(|p| self.0[*p] = 1.0);
    }
    /// What a team may have done in a match so far: up to six goals, from those scored lately and from
    /// all there are.
    pub fn deal(recent: &[Card], rng: &mut Rng) -> Self {
        let mut used = Self::default();
        for _ in 0..rng.usize(..=6) {
            used.add(if recent.is_empty() || rng.bool() { Card::any(rng) } else { recent[rng.usize(..recent.len())] });
        }
        used
    }
}

/// What the ball did since it was last touched.
#[derive(Clone, Copy, Debug, Default)]
struct Flight {
    floor: bool,
    side: bool,
    back: bool,
    ceiling: bool,
    top: f32,
}

impl Flight {
    fn stamp(&self) -> u8 {
        match self {
            Flight { ceiling: true, .. } => 5,
            Flight { back: true, .. } => 4,
            Flight { side: true, .. } => 3,
            f if f.top > LOB => 2,
            Flight { floor: true, .. } => 1,
            _ => 0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Touch {
    car: usize,
    stamp: u8,
    at: u32,
    /// Speed of the ball before it.
    speed: f32,
    /// Touches in a row by this car.
    count: u32,
    /// The other team had touched the ball less than a second before the first of them.
    stolen: bool,
    /// The ball came back to this car off the backboard.
    double: bool,
}

/// The state of play in one match, as far as goals are concerned.
#[derive(Clone, Debug, Default)]
pub struct Judge {
    pub used: [Used; 2],
    cars: usize,
    clock: u32,
    kickoff: bool,
    last: Option<Touch>,
    flight: Flight,
    /// The last touch of the team that does not have the last touch, and the ball's way from there.
    other: Option<(Touch, Flight)>,
    /// Cars that got their dodge back from the ball and have not landed since.
    reset: [bool; 8],
    /// When a car of each team was last demolished.
    wrecked: [Option<u32>; 2],
    ball_vel: Vec3A,
    bounced: u32,
}

/// What the players see of it.
#[derive(Clone, Copy, Debug, Default)]
pub struct Story {
    /// By team, as is everything here.
    pub used: [Used; 2],
    /// What the goal would be if the ball went in now.
    pub card: [Option<Card>; 2],
    /// Seconds since the last touch, if there was one.
    pub since: [Option<f32>; 2],
    /// Touches in a row by one car. 0 for the team that does not have the last touch.
    pub count: [u32; 2],
    /// A car of the team holds a dodge it got from the ball.
    pub reset: [bool; 2],
}

impl Judge {
    /// A new start. What was used before stays.
    pub fn begin(&mut self, cars: usize, kickoff: bool) {
        *self = Self { used: self.used, cars, kickoff, ..Self::default() };
    }

    fn team(&self, car: usize) -> usize {
        usize::from(car >= self.cars / 2)
    }

    /// Look at the tick that was just simulated.
    pub fn watch(&mut self, arena: &Arena) {
        self.clock += 1;
        let ball = arena.get_ball_state().phys;
        let before = std::mem::replace(&mut self.ball_vel, ball.vel);
        for car in 0..self.cars {
            let s = arena.get_car_state(car);
            if s.is_demoed {
                let team = self.team(car);
                self.wrecked[team] = Some(self.clock);
            }
            if s.is_on_ground() {
                // Wheels on the ball give the dodge back. Wheels on the field end the flight.
                self.reset[car] = on_ball(s.phys.pos, s.phys.rot_mat.z_axis, ball.pos);
                if self.reset[car] {
                    // The simulator does not report wheels as a touch.
                    self.touch(arena, car, ball.pos, before.length());
                }
            } else if s.phys.pos.z < ROOF {
                self.reset[car] = false;
            }
        }
        for event in arena.get_last_step_events() {
            match event {
                ArenaEvent::BallHitWorld(hit) => {
                    self.bounced = self.clock;
                    let n = hit.contact_normal;
                    // A rolling ball touches the floor all the time. Only a change of direction counts.
                    if (ball.vel - before).dot(n) < 150.0 {
                        continue;
                    }
                    let f = &mut self.flight;
                    if n.z > 0.7 {
                        f.floor = true;
                    } else if n.z < -0.7 {
                        // The goal has a roof and posts as well, and they are no ceiling and no wall.
                        f.ceiling |= hit.contact_point.z > 1500.0;
                    } else if n.y.abs() > 0.75 {
                        // Low rebounds next to the goal happen by themselves.
                        f.back |= hit.contact_point.z > BOARD;
                    } else if n.x.abs() > 0.6 {
                        f.side |= hit.contact_point.x.abs() > 2500.0;
                    }
                }
                ArenaEvent::CarHitBall(hit) => self.touch(arena, hit.car_idx, ball.pos, before.length()),
                _ => {}
            }
        }
        self.flight.top = self.flight.top.max(ball.pos.z);
        // Squeezed between a car and the field, the ball shoots off faster than any hit could send it.
        if let Some(t) = &mut self.last
            && self.clock - t.at <= 4
            && self.clock.abs_diff(self.bounced) <= 4
            && ball.vel.length() > 3500.0
            && ball.vel.length() - t.speed > 1800.0
        {
            t.stamp = 7;
        }
    }

    fn touch(&mut self, arena: &Arena, car: usize, ball: Vec3A, speed: f32) {
        let s = arena.get_car_state(car);
        let up = s.phys.rot_mat.z_axis;
        let driving = s.is_on_ground() && !on_ball(s.phys.pos, up, ball);
        let high = s.phys.pos.z > HIGH;
        let stamp = match (driving, s.is_flipping) {
            (true, _) if up.z < 0.5 => 3,
            (true, _) => 0,
            (false, true) if self.reset[car] => 6,
            (false, true) => if high { 5 } else { 2 },
            (false, false) => if high { 4 } else { 1 },
        };
        let now = self.clock;
        let mut touch = Touch { car, stamp, at: now, speed, count: 1, stolen: false, double: false };
        match self.last {
            Some(t) if t.car == car => {
                // One long contact is one touch.
                let same = now - t.at <= 12;
                touch.count = t.count + u32::from(!same);
                touch.stolen = t.stolen;
                touch.double = if same { t.double } else { self.flight.back };
                if same && t.stamp >= 6 {
                    (touch.stamp, touch.speed) = (t.stamp, t.speed);
                }
            }
            Some(t) if self.team(t.car) != self.team(car) => {
                touch.stolen = now - t.at < TICKS;
                self.other = Some((t, self.flight));
            }
            _ => {}
        }
        self.last = Some(touch);
        self.flight = Flight { top: ball.z, ..Flight::default() };
    }

    /// The card of a goal by `team` at this moment. None if it was none of its doing.
    pub fn card(&self, team: usize) -> Option<Card> {
        let last = self.last?;
        let (touch, flight) = if self.team(last.car) == team {
            (last, self.flight)
        } else {
            // A defender who only got a piece of it does not make it another goal.
            self.other.filter(|(t, _)| self.team(t.car) == team && self.clock - t.at < TICKS)?
        };
        let wrecked = self.wrecked[1 - team].is_some_and(|at| self.clock - at < 3 * TICKS);
        let setup = match touch {
            _ if wrecked => 5,
            Touch { double: true, .. } => 4,
            _ if self.kickoff && self.clock < 6 * TICKS => 6,
            Touch { stolen: true, count: ..=2, .. } => 3,
            Touch { count: 4.., .. } => 2,
            Touch { count: 1, .. } => 0,
            _ => 1,
        };
        Some(Card { touch: touch.stamp, path: flight.stamp(), setup })
    }

    pub fn story(&self) -> Story {
        let mut story = Story { used: self.used, ..Story::default() };
        for team in 0..2 {
            story.card[team] = self.card(team);
            let last = self.last.filter(|t| self.team(t.car) == team);
            story.count[team] = last.map_or(0, |t| t.count);
            let touch = last.or(self.other.map(|o| o.0).filter(|t| self.team(t.car) == team));
            story.since[team] = touch.map(|t| (self.clock - t.at) as f32 / TICKS as f32);
        }
        for car in 0..self.cars {
            story.reset[self.team(car)] |= self.reset[car];
        }
        story
    }
}

/// Are these the wheels of a car that stands on the ball?
fn on_ball(car: Vec3A, up: Vec3A, ball: Vec3A) -> bool {
    (ball - car).dot(up) < -80.0 && ball.distance_squared(car) < 200.0 * 200.0
}

#[cfg(test)]
mod tests {
    use glam::Mat3A;

    use super::*;
    use crate::{env::tests::meshes, physics::{Batch, Controls, PlaceBall, PlaceCar}};

    #[test]
    fn repeats_wear_off() {
        let (a, b) = (Card { touch: 2, path: 1, setup: 0 }, Card { touch: 5, path: 4, setup: 4 });
        let mut used = Used::default();
        assert_eq!(used.freshness(a), 1.0);
        used.add(a);
        assert_eq!((used.freshness(a), used.freshness(b)), (0.0, 1.0));
        // One stamp in common.
        assert!((used.freshness(Card { path: 4, setup: 4, ..a }) - 2.0 / 3.0).abs() < 1e-6);
        used.add(b);
        assert!((used.freshness(a) - 0.25).abs() < 1e-6 && used.freshness(b) == 0.0);
    }

    #[test]
    fn stamps_have_their_own_places() {
        let mut seen = [0; STAMPS];
        for touch in 0..8 {
            Card { touch, path: touch.min(5), setup: touch.min(6) }.places().iter().for_each(|p| seen[*p] += 1);
        }
        assert!(seen.iter().all(|n| *n > 0));
    }

    /// Play a blue car and a ball for some ticks, the other car parked far away. `drive` gives the
    /// controls for each tick.
    fn act(car: PlaceCar, ball: PlaceBall, ticks: u32, drive: impl Fn(u32, &Judge) -> Controls) -> (Judge, Batch) {
        let mut batch = Batch::new(1, 2, 1).unwrap();
        batch.judges = vec![Judge::default()];
        let away = PlaceCar { pos: Vec3A::new(-3000.0, -4000.0, 17.01), ..parked() };
        batch.reset(0, 1, Some((&[car, away], &ball)));
        for t in 0..ticks {
            let controls = [drive(t, &batch.judges[0]), Controls::default()];
            batch.step(&[(&controls, 1)]);
        }
        (batch.judges[0].clone(), batch)
    }

    fn parked() -> PlaceCar {
        let axes = Mat3A::from_cols(Vec3A::Y, -Vec3A::X, Vec3A::Z);
        PlaceCar { pos: Vec3A::new(3000.0, -4000.0, 17.01), vel: Vec3A::ZERO, axes, boost: 50.0 }
    }

    #[test]
    fn follows_the_ball() {
        if !meshes() {
            return;
        }
        let path = |pos: [f32; 3], vel: [f32; 3], ticks| {
            let (judge, _) = act(parked(), PlaceBall { pos: pos.into(), vel: vel.into() }, ticks, |_, _| Controls::default());
            PATHS[judge.flight.stamp() as usize]
        };
        assert_eq!(path([0.0, 0.0, 93.15], [0.0, 900.0, 0.0], 200), "straight");
        assert_eq!(path([0.0, 0.0, 600.0], [0.0, 900.0, 0.0], 200), "floor bounce");
        assert_eq!(path([0.0, 0.0, 200.0], [0.0, 900.0, 1100.0], 120), "lob");
        assert_eq!(path([3500.0, 0.0, 400.0], [1500.0, 300.0, 300.0], 60), "side wall");
        assert_eq!(path([0.0, 4300.0, 1100.0], [0.0, 1500.0, 300.0], 80), "backboard");
        assert_eq!(path([1800.0, 4300.0, 200.0], [0.0, 1500.0, 100.0], 60), "straight");
        // Up into the crossbar's underside and off the inside of a post, it still went straight in.
        assert_eq!(path([0.0, 4950.0, 400.0], [0.0, 150.0, 1300.0], 40), "straight");
        assert_eq!(path([700.0, 4950.0, 200.0], [900.0, 700.0, 100.0], 40), "straight");
        assert_eq!(path([0.0, 0.0, 1600.0], [0.0, 500.0, 1300.0], 80), "ceiling");
    }

    #[test]
    fn names_the_touch() {
        if !meshes() {
            return;
        }
        let touch = |judge: &Judge| judge.last.map(|t| TOUCHES[t.stamp as usize]);
        let ball = |y, z| PlaceBall { pos: Vec3A::new(3000.0, y, z), vel: Vec3A::ZERO };
        let still = |_: u32, _: &Judge| Controls::default();
        // Presses jump at once and dodges forward.
        let dodge = |t: u32, _: &Judge| Controls { jump: t == 0, pitch: -1.0, ..Controls::default() };

        let ground = PlaceCar { vel: Vec3A::Y * 1200.0, ..parked() };
        let (judge, _) = act(ground, ball(-3600.0, 93.15), 60, still);
        assert_eq!(touch(&judge), Some("ground hit"));
        let card = judge.card(0).unwrap();
        assert_eq!((card.path, SETUPS[card.setup as usize], judge.card(1)), (0, "first touch", None));

        let high = PlaceCar { pos: Vec3A::new(3000.0, -4000.0, 700.0), vel: Vec3A::new(0.0, 1000.0, 200.0), ..parked() };
        let held = PlaceBall { pos: Vec3A::new(3000.0, -3650.0, 760.0), vel: Vec3A::new(0.0, 0.0, 200.0) };
        assert_eq!(touch(&act(high, held, 50, still).0), Some("aerial"));
        assert_eq!(touch(&act(high, held, 50, dodge).0), Some("air flip"));

        let hop = PlaceCar { pos: Vec3A::new(3000.0, -4000.0, 100.0), vel: Vec3A::new(0.0, 1200.0, 100.0), ..parked() };
        assert_eq!(touch(&act(hop, ball(-3700.0, 110.0), 40, dodge).0), Some("low flip"));
    }

    #[test]
    fn a_dodge_from_the_ball_is_a_flip_reset() {
        if !meshes() {
            return;
        }
        // The air flip from above, with the dodge owed to the ball.
        let mut batch = Batch::new(1, 2, 1).unwrap();
        batch.judges = vec![Judge::default()];
        let car = PlaceCar { pos: Vec3A::new(3000.0, -4000.0, 700.0), vel: Vec3A::new(0.0, 1000.0, 200.0), ..parked() };
        let away = PlaceCar { pos: Vec3A::new(-3000.0, -4000.0, 17.01), ..parked() };
        batch.reset(0, 1, Some((&[car, away], &PlaceBall { pos: Vec3A::new(3000.0, -3650.0, 760.0), vel: Vec3A::Z * 200.0 })));
        batch.judges[0].reset[0] = true;
        for t in 0..50 {
            batch.step(&[(&[Controls { jump: t == 0, pitch: -1.0, ..Controls::default() }, Controls::default()], 1)]);
        }
        assert_eq!(batch.judges[0].last.map(|t| TOUCHES[t.stamp as usize]), Some("flip reset"));
    }

    #[test]
    fn sees_a_flip_reset() {
        if !meshes() {
            return;
        }
        // Upside down under the ball and rising into it, with no dodge left.
        let axes = Mat3A::from_cols(Vec3A::Y, Vec3A::X, -Vec3A::Z);
        let car = PlaceCar { pos: Vec3A::new(3000.0, 0.0, 840.0), vel: Vec3A::Z * 600.0, axes, ..parked() };
        let ball = PlaceBall { pos: Vec3A::new(3000.0, 0.0, 1000.0), vel: Vec3A::Z * 200.0 };
        let (judge, _) = act(car, ball, 25, |_, _| Controls::default());
        assert!(judge.reset[0], "the wheels are on the ball");
        assert_eq!(judge.last.map(|t| (t.car, t.stamp)), Some((0, 4)));
        let (judge, _) = act(car, ball, 60, |_, _| Controls::default());
        assert!(judge.reset[0], "it counts until the car lands");
        // On the ground it is over.
        let (judge, _) = act(car, ball, 400, |_, _| Controls::default());
        assert!(!judge.reset[0]);
    }

    #[test]
    fn dealt_lists_differ() {
        let mut rng = Rng::with_seed(1);
        let lists: Vec<Used> = (0..200).map(|_| Used::deal(&[Card::default()], &mut rng)).collect();
        assert!(lists.iter().any(|u| *u == Used::default()));
        assert!(lists.iter().filter(|u| u.0.iter().filter(|v| **v > 0.0).count() > 6).count() > 50);
        assert!(lists.iter().all(|u| u.0.iter().all(|v| (0.0..=1.0).contains(v))));
    }
}
