//! Where episodes begin. Starting only from kickoffs is slow to learn from, so a run mixes in
//! other situations. The weights in `[starts]` are relative; zero turns one off.

use std::f32::consts::{PI, TAU};

use fastrand::Rng;
use glam::{Mat3A, Vec3A};
use serde::{Deserialize, Serialize};

use crate::physics::{Batch, PlaceBall, PlaceCar, Team};

const CAR_Z: f32 = 17.01;
const BALL_R: f32 = 93.15;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct StartConfig {
    pub kickoff: f32,
    /// Ball and cars anywhere, in the air or on the ground, moving in any direction.
    pub random: f32,
    /// Cars on the ground and a rolling ball.
    pub ground: f32,
    /// One car chasing a ball that is heading for the other goal.
    pub shot: f32,
    /// A high ball with one car underneath it.
    pub aerial: f32,
    /// The ball sitting on one car's roof.
    pub dribble: f32,
}

impl Default for StartConfig {
    fn default() -> Self {
        Self { kickoff: 0.4, random: 0.3, ground: 0.3, shot: 0.0, aerial: 0.0, dribble: 0.0 }
    }
}

impl StartConfig {
    pub fn kickoffs() -> Self {
        Self { kickoff: 1.0, random: 0.0, ground: 0.0, shot: 0.0, aerial: 0.0, dribble: 0.0 }
    }
}

fn range(rng: &mut Rng, lo: f32, hi: f32) -> f32 {
    lo + (hi - lo) * rng.f32()
}

/// Uniform direction in the horizontal plane, scaled.
fn flat(rng: &mut Rng, speed: f32) -> Vec3A {
    let a = rng.f32() * TAU;
    Vec3A::new(a.cos(), a.sin(), 0.0) * speed
}

/// Rotation facing `yaw`, nose raised by `pitch`, then rolled.
fn rotation(yaw: f32, pitch: f32, roll: f32) -> Mat3A {
    let forward = Vec3A::new(yaw.cos() * pitch.cos(), yaw.sin() * pitch.cos(), pitch.sin());
    let flat_right = Vec3A::new(-yaw.sin(), yaw.cos(), 0.0);
    let flat_up = forward.cross(flat_right);
    let right = flat_right * roll.cos() + flat_up * roll.sin();
    Mat3A::from_cols(forward, right, forward.cross(right))
}

struct Placer<'a> {
    rng: &'a mut Rng,
    cars: Vec<Option<PlaceCar>>,
    ball: PlaceBall,
    taken: Vec<Vec3A>,
}

impl Placer<'_> {
    fn ball(&mut self, pos: Vec3A, vel: Vec3A) {
        self.taken.push(pos);
        self.ball = PlaceBall { pos, vel };
    }

    fn car(&mut self, i: usize, pos: Vec3A, vel: Vec3A, axes: Mat3A, boost: f32) {
        self.taken.push(pos);
        self.cars[i] = Some(PlaceCar { pos, vel, axes, boost });
    }

    /// A spot at least 400 units from everything placed so far.
    fn free_spot(&mut self, mut pick: impl FnMut(&mut Rng) -> Vec3A) -> Vec3A {
        let mut pos = pick(self.rng);
        for _ in 0..50 {
            if self.taken.iter().all(|t| t.distance_squared(pos) > 400.0 * 400.0) {
                break;
            }
            pos = pick(self.rng);
        }
        pos
    }

    fn grounded_car(&mut self, i: usize) {
        let pos = self.free_spot(|r| Vec3A::new(range(r, -3500.0, 3500.0), range(r, -4500.0, 4500.0), CAR_Z));
        let yaw = self.rng.f32() * TAU;
        let speed = range(self.rng, 0.0, 1400.0);
        let boost = self.rng.f32() * 100.0;
        self.car(i, pos, Vec3A::new(yaw.cos(), yaw.sin(), 0.0) * speed, rotation(yaw, 0.0, 0.0), boost);
    }
}

/// Put match `at` of a batch into a fresh starting position.
pub fn reset(cfg: &StartConfig, batch: &mut Batch, at: usize, teams: &[Team], rng: &mut Rng) {
    let weights = [cfg.kickoff, cfg.random, cfg.ground, cfg.shot, cfg.aerial, cfg.dribble];
    let mut roll = rng.f32() * weights.iter().sum::<f32>();
    let kind = weights.iter().position(|w| {
        roll -= w;
        roll < 0.0
    });
    // Kickoffs need no placing.
    let Some(kind @ 1..) = kind else {
        batch.reset(at, rng.u64(..), None);
        return;
    };
    let hero = rng.usize(..teams.len());
    // +1 when the hero attacks +Y.
    let side = if teams[hero] == Team::Blue { 1.0 } else { -1.0 };
    let mut p = Placer { rng, cars: vec![None; teams.len()], ball: PlaceBall { pos: Vec3A::ZERO, vel: Vec3A::ZERO }, taken: Vec::new() };
    match kind {
        1 => {
            let ball = Vec3A::new(range(p.rng, -3500.0, 3500.0), range(p.rng, -4500.0, 4500.0), range(p.rng, BALL_R, 1800.0));
            let speed = range(p.rng, 0.0, 2500.0);
            let vel = flat(p.rng, speed) + Vec3A::Z * range(p.rng, -800.0, 800.0);
            p.ball(ball, vel);
            for i in 0..teams.len() {
                if p.rng.bool() {
                    p.grounded_car(i);
                    continue;
                }
                let pos = p.free_spot(|r| Vec3A::new(range(r, -3500.0, 3500.0), range(r, -4500.0, 4500.0), range(r, 100.0, 1700.0)));
                let speed = range(p.rng, 0.0, 1800.0);
                let vel = flat(p.rng, speed) + Vec3A::Z * range(p.rng, -500.0, 500.0);
                let rot = rotation(p.rng.f32() * TAU, range(p.rng, -PI / 2.0, PI / 2.0), range(p.rng, -PI, PI));
                let boost = p.rng.f32() * 100.0;
                p.car(i, pos, vel, rot, boost);
            }
        }
        2 => {
            let ball = Vec3A::new(range(p.rng, -3300.0, 3300.0), range(p.rng, -4300.0, 4300.0), BALL_R);
            let speed = range(p.rng, 0.0, 1500.0);
            let vel = flat(p.rng, speed);
            p.ball(ball, vel);
            (0..teams.len()).for_each(|i| p.grounded_car(i));
        }
        3 => {
            let ball = Vec3A::new(range(p.rng, -2500.0, 2500.0), side * range(p.rng, -500.0, 3000.0), range(p.rng, BALL_R, 500.0));
            let aim = Vec3A::new(range(p.rng, -800.0, 800.0), side * 5120.0, ball.z);
            let dir = (aim - ball).normalize();
            let speed = range(p.rng, 500.0, 1500.0);
            p.ball(ball, dir * speed);
            let pos = (ball - dir * range(p.rng, 500.0, 1300.0)).with_z(CAR_Z);
            let boost = range(p.rng, 20.0, 100.0);
            p.car(hero, pos, dir.with_z(0.0) * (speed + 300.0), rotation(dir.y.atan2(dir.x), 0.0, 0.0), boost);
            others(&mut p, hero, teams, side);
        }
        4 => {
            let ball = Vec3A::new(range(p.rng, -2500.0, 2500.0), side * range(p.rng, -2000.0, 3500.0), range(p.rng, 700.0, 1500.0));
            let speed = range(p.rng, 0.0, 700.0);
            let vel = flat(p.rng, speed) + Vec3A::Z * range(p.rng, 100.0, 600.0);
            p.ball(ball, vel);
            let away = flat(p.rng, 1.0);
            let pos = (ball + away * range(p.rng, 500.0, 1200.0)).with_z(CAR_Z).clamp(Vec3A::new(-3600.0, -4600.0, 0.0), Vec3A::new(3600.0, 4600.0, 99.0));
            let boost = range(p.rng, 50.0, 100.0);
            let speed = range(p.rng, 300.0, 1300.0);
            p.car(hero, pos, -away * speed, rotation((-away.y).atan2(-away.x), 0.0, 0.0), boost);
            others(&mut p, hero, teams, side);
        }
        _ => {
            let pos = Vec3A::new(range(p.rng, -2500.0, 2500.0), side * range(p.rng, -3000.0, 1500.0), CAR_Z);
            let yaw = side * PI / 2.0 + range(p.rng, -0.5, 0.5);
            let vel = Vec3A::new(yaw.cos(), yaw.sin(), 0.0) * range(p.rng, 700.0, 1400.0);
            let boost = p.rng.f32() * 100.0;
            p.car(hero, pos, vel, rotation(yaw, 0.0, 0.0), boost);
            // Roof height plus the ball's radius, a touch ahead of the car's centre.
            p.ball(pos + vel.normalize() * 20.0 + Vec3A::Z * 132.0, vel);
            others(&mut p, hero, teams, side);
        }
    }
    let cars: Vec<PlaceCar> = p.cars.into_iter().map(|c| c.expect("every start places every car")).collect();
    batch.reset(at, p.rng.u64(..), Some((&cars, &p.ball)));
}

/// Defenders wait near their goal and teammates follow the play.
fn others(p: &mut Placer, hero: usize, teams: &[Team], side: f32) {
    for i in (0..teams.len()).filter(|&i| i != hero) {
        let (near, far) = if teams[i] == teams[hero] { (-4500.0, -500.0) } else { (2500.0, 4800.0) };
        let pos = p.free_spot(|r| Vec3A::new(range(r, -2500.0, 2500.0), side * range(r, near, far), CAR_Z));
        let yaw = p.rng.f32() * TAU;
        let boost = p.rng.f32() * 100.0;
        p.car(i, pos, Vec3A::ZERO, rotation(yaw, 0.0, 0.0), boost);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotations_are_proper() {
        let mut rng = Rng::with_seed(3);
        for _ in 0..100 {
            let m = rotation(rng.f32() * TAU, range(&mut rng, -1.5, 1.5), range(&mut rng, -3.0, 3.0));
            assert!((m.determinant() - 1.0).abs() < 1e-4);
            assert!((m * m.transpose()).abs_diff_eq(Mat3A::IDENTITY, 1e-4));
        }
        assert!(rotation(0.0, 0.0, 0.0).abs_diff_eq(Mat3A::IDENTITY, 1e-6));
    }
}
