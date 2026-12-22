use glam::Vec3A;

use crate::physics::{Batch, PADS, Team};

/// What a player can know about one car. Filled from the simulator or from the real game.
#[derive(Clone, Copy, Debug, Default)]
pub struct CarView {
    pub orange: bool,
    pub pos: Vec3A,
    pub vel: Vec3A,
    pub ang: Vec3A,
    pub forward: Vec3A,
    pub up: Vec3A,
    /// 0 to 100.
    pub boost: f32,
    pub on_ground: bool,
    /// A jump, double jump or dodge is still available.
    pub can_jump: bool,
    pub demoed: bool,
}

#[derive(Clone, Debug)]
pub struct GameView {
    pub ball_pos: Vec3A,
    pub ball_vel: Vec3A,
    pub ball_ang: Vec3A,
    pub cars: Vec<CarView>,
    /// Seconds until each pad is back. 0 means it is there. In the order of [`crate::obs::PAD_XY`].
    pub pads: [f32; PADS],
}

impl Default for GameView {
    fn default() -> Self {
        Self { ball_pos: Vec3A::ZERO, ball_vel: Vec3A::ZERO, ball_ang: Vec3A::ZERO, cars: Vec::new(), pads: [0.0; PADS] }
    }
}

impl GameView {
    /// Read match `at` of a batch.
    pub fn read(&mut self, batch: &Batch, at: usize, teams: &[Team]) {
        let ball = &batch.balls[at];
        (self.ball_pos, self.ball_vel, self.ball_ang) = (ball.pos, ball.vel, ball.ang);
        self.cars.clear();
        self.cars.extend(batch.cars[at * teams.len()..].iter().zip(teams).map(|(car, team)| CarView {
            orange: *team == Team::Orange,
            pos: car.pos,
            vel: car.vel,
            ang: car.ang,
            forward: car.forward,
            up: car.up,
            boost: car.boost,
            on_ground: car.on_ground,
            can_jump: car.can_jump,
            demoed: car.demoed,
        }));
        self.pads.copy_from_slice(&batch.pads[at * PADS..][..PADS]);
    }
}
