//! Batches of matches, simulated by [RocketSim](https://github.com/ZealanL/RocketSim).

use std::path::Path;

use anyhow::{Context, Result, ensure};
use glam::{Mat3A, Vec3A};
pub use rocketsim::{CarControls as Controls, Team};
use rocketsim::{Arena, ArenaConfig, ArenaEvent, ArenaMemWeightMode, ArenaStepBuffers, BallState, CarBodyConfig, CarCore, GameMode, PhysState};

use crate::{TICKS_PER_SECOND, judge::Judge, view::flip_left};

pub const PADS: usize = 34;

#[derive(Clone, Copy, Debug, Default)]
pub struct Car {
    pub pos: Vec3A,
    pub vel: Vec3A,
    pub ang: Vec3A,
    pub forward: Vec3A,
    pub up: Vec3A,
    /// 0 to 100.
    pub boost: f32,
    pub on_ground: bool,
    /// On the ground, or with a double jump or dodge left.
    pub can_jump: bool,
    /// See [`crate::CarView`] for these.
    pub flip_left: f32,
    pub jumping: bool,
    pub flipping: bool,
    pub flip_seconds: f32,
    pub jumped: bool,
    pub double_jumped: bool,
    pub flipped: bool,
    pub air_seconds: f32,
    pub jump_seconds: f32,
    pub handbrake: f32,
    pub demoed: bool,
    /// Touched the ball during the last step.
    pub touched: bool,
    /// Bumps and demolitions dealt during the last step, by victim.
    pub bumps: [u8; 8],
    pub demos: [u8; 8],
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Ball {
    pub pos: Vec3A,
    pub vel: Vec3A,
    pub ang: Vec3A,
    /// The team that has scored since the last reset. The match stands still from then on.
    pub scored: Option<Team>,
}

/// Where to put a car.
#[derive(Clone, Copy, Debug)]
pub struct PlaceCar {
    pub pos: Vec3A,
    pub vel: Vec3A,
    /// Columns: forward, right, up.
    pub axes: Mat3A,
    pub boost: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct PlaceBall {
    pub pos: Vec3A,
    pub vel: Vec3A,
}

/// Load the collision meshes: a folder that contains `soccar`. Call this before creating batches.
pub fn load_meshes(folder: &Path) -> Result<()> {
    ensure!(folder.join("soccar").is_dir(), "no soccar folder in {}", folder.display());
    rocketsim::init(folder, true).with_context(|| format!("loading the meshes in {}", folder.display()))
}

/// Matches with the same team size that one thread steps together.
pub struct Batch {
    arenas: Vec<Arena>,
    buffers: ArenaStepBuffers,
    cars_each: usize,
    /// Match by match, blue first.
    pub cars: Vec<Car>,
    pub balls: Vec<Ball>,
    /// Seconds until each pad is back, in the order of [`crate::obs::PAD_XY`]. [`PADS`] per match.
    pub pads: Vec<f32>,
    /// One per match that watches how goals come about, or none.
    pub judges: Vec<Judge>,
}

impl Batch {
    /// `cars_each` cars per match. The first half of them are blue.
    pub fn new(matches: usize, cars_each: usize, seed: u64) -> Result<Self> {
        ensure!(matches > 0 && (2..=8).contains(&cars_each) && cars_each.is_multiple_of(2), "a match has 2, 4, 6 or 8 cars");
        let mut arenas = Vec::with_capacity(matches);
        for i in 0..matches as u64 {
            let config = ArenaConfig::new(GameMode::Soccar)
                .with_rng_seed(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(i))
                // Smaller arenas suit the cache when there are many of them.
                .with_mem_weight_mode(ArenaMemWeightMode::Light);
            let mut arena = Arena::try_new_with_config(config)?;
            for car in 0..cars_each {
                arena.add_car(if car < cars_each / 2 { Team::Blue } else { Team::Orange }, CarBodyConfig::OCTANE);
            }
            arena.reset_to_random_kickoff(None);
            arenas.push(arena);
        }
        let mut batch = Self {
            arenas,
            buffers: ArenaStepBuffers::new(),
            cars_each,
            cars: vec![Car::default(); matches * cars_each],
            balls: vec![Ball::default(); matches],
            pads: vec![0.0; matches * PADS],
            judges: Vec::new(),
        };
        (0..matches).for_each(|at| batch.read(at));
        Ok(batch)
    }

    /// Advance every match. Each phase holds its controls, one per car, for some ticks.
    pub fn step(&mut self, phases: &[(&[Controls], u32)]) {
        let n = self.cars_each;
        for at in 0..self.arenas.len() {
            let (arena, cars) = (&mut self.arenas[at], &mut self.cars[at * n..][..n]);
            for car in cars.iter_mut() {
                (car.touched, car.bumps, car.demos) = (false, [0; 8], [0; 8]);
            }
            'step: for (controls, ticks) in phases {
                for (i, c) in controls[at * n..][..n].iter().enumerate() {
                    arena.set_car_controls(i, *c);
                }
                for _ in 0..*ticks {
                    if self.balls[at].scored.is_some() {
                        break 'step;
                    }
                    for event in arena.step_tick_with_buffers(&mut self.buffers) {
                        match event {
                            ArenaEvent::CarHitBall(hit) => cars[hit.car_idx].touched = true,
                            ArenaEvent::CarHitCar(hit) => {
                                let by = &mut cars[hit.bumper_car_idx];
                                let count = if hit.is_demo { &mut by.demos } else { &mut by.bumps };
                                count[hit.victim_car_idx] = count[hit.victim_car_idx].saturating_add(1);
                            }
                            _ => {}
                        }
                    }
                    if let Some(judge) = self.judges.get_mut(at) {
                        judge.watch(arena);
                    }
                    if arena.is_ball_scored() {
                        let blue = arena.get_ball_state().phys.pos.y > 0.0;
                        self.balls[at].scored = Some(if blue { Team::Blue } else { Team::Orange });
                    }
                }
            }
            self.read(at);
        }
    }

    /// Start match `at` over from a kickoff, or from the given positions.
    pub fn reset(&mut self, at: usize, seed: u64, place: Option<(&[PlaceCar], &PlaceBall)>) {
        let arena = &mut self.arenas[at];
        arena.reset_to_random_kickoff(Some(seed));
        if let Some((cars, ball)) = place {
            assert_eq!(cars.len(), self.cars_each);
            arena.clear_persistent_manifolds();
            for (i, car) in cars.iter().enumerate() {
                let phys = PhysState { pos: car.pos, rot_mat: car.axes, vel: car.vel, ang_vel: Vec3A::ZERO };
                arena.place_car(i, CarCore::grounded(phys, car.boost));
                arena.refresh_car_contacts(i);
            }
            let phys = PhysState { pos: ball.pos, rot_mat: Mat3A::IDENTITY, vel: ball.vel, ang_vel: Vec3A::ZERO };
            arena.set_ball_state(BallState { phys, ..BallState::default() });
        }
        self.balls[at].scored = None;
        if let Some(judge) = self.judges.get_mut(at) {
            judge.begin(self.cars_each, place.is_none());
        }
        for car in &mut self.cars[at * self.cars_each..][..self.cars_each] {
            (car.touched, car.bumps, car.demos) = (false, [0; 8], [0; 8]);
        }
        self.read(at);
    }

    fn read(&mut self, at: usize) {
        let arena = &self.arenas[at];
        for (i, car) in self.cars[at * self.cars_each..][..self.cars_each].iter_mut().enumerate() {
            let s = arena.get_car_state(i);
            *car = Car {
                pos: s.phys.pos,
                vel: s.phys.vel,
                ang: s.phys.ang_vel,
                forward: s.phys.rot_mat.x_axis,
                up: s.phys.rot_mat.z_axis,
                boost: s.boost,
                on_ground: s.is_on_ground(),
                can_jump: s.has_flip_or_jump(),
                flip_left: flip_left(s.has_flip_or_jump(), s.has_jumped && !s.is_on_ground(), s.air_time_since_jump),
                jumping: s.is_jumping,
                flipping: s.is_flipping,
                flip_seconds: if s.is_flipping { s.flip_time } else { 0.0 },
                jumped: s.has_jumped,
                double_jumped: s.has_double_jumped,
                flipped: s.has_flipped,
                air_seconds: s.air_time_since_jump,
                jump_seconds: if s.is_jumping { s.jump_ticks as f32 / TICKS_PER_SECOND } else { 0.0 },
                handbrake: s.handbrake_val,
                demoed: s.is_demoed,
                ..*car
            };
        }
        let phys = &arena.get_ball_state().phys;
        let ball = &mut self.balls[at];
        (ball.pos, ball.vel, ball.ang) = (phys.pos, phys.vel, phys.ang_vel);
        for (i, pad) in self.pads[at * PADS..][..PADS].iter_mut().enumerate() {
            *pad = arena.get_boost_pad_state(i).cooldown;
        }
    }

    #[cfg(test)]
    pub(crate) fn pad_position(&self, pad: usize) -> Vec3A {
        self.arenas[0].get_boost_pad_config(pad).pos
    }
}
