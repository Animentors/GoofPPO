use glam::Vec3A;

use crate::{judge::Story, physics::{Batch, PADS, Team}};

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
    /// Share of the time to use that dodge that is left: 1 without a time limit, 0 when it is gone.
    pub flip_left: f32,
    /// Still rising from the jump button.
    pub jumping: bool,
    /// In the middle of a dodge, and for how long. 0 seconds otherwise.
    pub flipping: bool,
    pub flip_seconds: f32,
    /// What it has used since it was last on its wheels.
    pub jumped: bool,
    pub double_jumped: bool,
    pub flipped: bool,
    /// Seconds in the air since the jump ended, and seconds of the jump so far. 0 otherwise.
    pub air_seconds: f32,
    pub jump_seconds: f32,
    /// How far the handbrake has come on, 0 to 1.
    pub handbrake: f32,
    pub demoed: bool,
    /// Change of position and speed since the last decision. Zero if there was none, or if the car
    /// was demolished in between.
    pub moved: Vec3A,
    pub sped: Vec3A,
}

/// Seconds after a jump in which a car can still dodge.
pub const FLIP_WINDOW: f32 = 1.25;

/// [`CarView::flip_left`]. `since` counts the seconds since a jump ended, if `jumped`.
pub fn flip_left(can_jump: bool, jumped: bool, since: f32) -> f32 {
    match (can_jump, jumped) {
        (false, _) => 0.0,
        (true, false) => 1.0,
        (true, true) => (1.0 - since / FLIP_WINDOW).clamp(0.0, 1.0),
    }
}

#[derive(Clone, Debug)]
pub struct GameView {
    pub ball_pos: Vec3A,
    pub ball_vel: Vec3A,
    pub ball_ang: Vec3A,
    /// Change of position and speed since the last decision.
    pub ball_moved: Vec3A,
    pub ball_sped: Vec3A,
    pub cars: Vec<CarView>,
    /// Seconds until each pad is back. 0 means it is there. In the order of [`crate::obs::PAD_XY`].
    pub pads: [f32; PADS],
    /// How the next goal is shaping up. Only filled in for bots that care.
    pub story: Story,
}

impl Default for GameView {
    fn default() -> Self {
        Self { ball_pos: Vec3A::ZERO, ball_vel: Vec3A::ZERO, ball_ang: Vec3A::ZERO, ball_moved: Vec3A::ZERO, ball_sped: Vec3A::ZERO, cars: Vec::new(), pads: [0.0; PADS], story: Story::default() }
    }
}

impl CarView {
    /// Fill in what changed since `before`. `pace` corrects for a decision that came early or late.
    pub fn compare(&mut self, before: &CarView, pace: f32) {
        if !self.demoed && !before.demoed {
            (self.moved, self.sped) = ((self.pos - before.pos) * pace, (self.vel - before.vel) * pace);
        }
    }
}

impl GameView {
    /// [`CarView::compare`] for the ball and every car.
    pub fn compare(&mut self, before: &GameView, pace: f32) {
        (self.ball_moved, self.ball_sped) = ((self.ball_pos - before.ball_pos) * pace, (self.ball_vel - before.ball_vel) * pace);
        self.cars.iter_mut().zip(&before.cars).for_each(|(now, then)| now.compare(then, pace));
    }

    /// Read match `at` of a batch. `goes_on` if this view is of the same game, one decision earlier.
    pub fn read(&mut self, batch: &Batch, at: usize, teams: &[Team], goes_on: bool) {
        let ball = &batch.balls[at];
        let (moved, sped) = (ball.pos - self.ball_pos, ball.vel - self.ball_vel);
        (self.ball_moved, self.ball_sped) = if goes_on { (moved, sped) } else { (Vec3A::ZERO, Vec3A::ZERO) };
        (self.ball_pos, self.ball_vel, self.ball_ang) = (ball.pos, ball.vel, ball.ang);
        self.cars.resize(teams.len(), CarView::default());
        for ((view, car), team) in self.cars.iter_mut().zip(&batch.cars[at * teams.len()..]).zip(teams) {
            let before = *view;
            *view = CarView {
                orange: *team == Team::Orange,
                pos: car.pos,
                vel: car.vel,
                ang: car.ang,
                forward: car.forward,
                up: car.up,
                boost: car.boost,
                on_ground: car.on_ground,
                can_jump: car.can_jump,
                flip_left: car.flip_left,
                jumping: car.jumping,
                flipping: car.flipping,
                flip_seconds: car.flip_seconds,
                jumped: car.jumped,
                double_jumped: car.double_jumped,
                flipped: car.flipped,
                air_seconds: car.air_seconds,
                jump_seconds: car.jump_seconds,
                handbrake: car.handbrake,
                demoed: car.demoed,
                moved: Vec3A::ZERO,
                sped: Vec3A::ZERO,
            };
            if goes_on {
                view.compare(&before, 1.0);
            }
        }
        self.pads.copy_from_slice(&batch.pads[at * PADS..][..PADS]);
        self.story = batch.judges.get(at).map_or_else(Story::default, |j| j.story());
    }
}
