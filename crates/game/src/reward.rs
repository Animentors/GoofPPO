//! Rewards. Every weight can be a number or a schedule.
//!
//! Rewards that describe a state are paid per second, so changing the tick skip does not
//! change their size. Rewards that describe an event are paid once.

use glam::Vec3A;
use serde::{Deserialize, Serialize};

use crate::{GameView, Schedule, Team};

const MAX_SPEED: f32 = 2300.0;
const GOAL_Y: f32 = 5120.0;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RewardConfig {
    /// Your team scored.
    pub goal: Schedule,
    /// The other team scored. Paid as written, so use a negative number.
    pub concede: Schedule,
    /// Share of the pay for a goal that is lost when it was scored in the same way as earlier ones. See
    /// [`crate::judge`]. The average goal pays `goal` all the same, so attacking stays worth it.
    pub repeat_loss: Schedule,
    /// Touching the ball.
    pub touch: Schedule,
    /// Changing the ball's speed with a touch, per 2300 uu/s.
    pub hard_touch: Schedule,
    /// Touching the ball in the air, scaled by height.
    pub air_touch: Schedule,
    /// Ball moving toward the other goal.
    pub ball_to_goal: Schedule,
    /// Driving toward the ball.
    pub to_ball: Schedule,
    /// Facing the ball.
    pub face_ball: Schedule,
    /// Being off the ground.
    pub air: Schedule,
    /// Picking up boost, per full tank.
    pub boost_pickup: Schedule,
    /// Having boost, on a square-root curve so the first units matter most.
    pub boost_held: Schedule,
    pub bump: Schedule,
    pub demo: Schedule,
    /// Being demolished. Use a negative number.
    pub demoed: Schedule,
    /// 0 = each player keeps its own reward, 1 = teammates share everything equally.
    pub team_spirit: Schedule,
    /// Subtract the other team's average reward, so helping them is never worth it.
    pub zero_sum: bool,
}

impl Default for RewardConfig {
    fn default() -> Self {
        Self {
            goal: 10.0.into(),
            concede: (-10.0).into(),
            repeat_loss: 0.0.into(),
            touch: 0.5.into(),
            hard_touch: 1.0.into(),
            air_touch: 0.0.into(),
            ball_to_goal: 0.5.into(),
            to_ball: 0.1.into(),
            face_ball: 0.02.into(),
            air: 0.02.into(),
            boost_pickup: 0.3.into(),
            boost_held: 0.05.into(),
            bump: 0.0.into(),
            demo: 0.0.into(),
            demoed: 0.0.into(),
            team_spirit: 0.3.into(),
            zero_sum: true,
        }
    }
}

/// The weights at one moment of training.
#[derive(Clone, Copy, Debug, Default)]
pub struct Weights {
    pub goal: f32,
    pub concede: f32,
    pub repeat_loss: f32,
    /// What the average goal keeps of its pay, to divide it out. 0 is read as 1.
    pub average_worth: f32,
    pub touch: f32,
    pub hard_touch: f32,
    pub air_touch: f32,
    pub ball_to_goal: f32,
    pub to_ball: f32,
    pub face_ball: f32,
    pub air: f32,
    pub boost_pickup: f32,
    pub boost_held: f32,
    pub bump: f32,
    pub demo: f32,
    pub demoed: f32,
    pub team_spirit: f32,
    pub zero_sum: bool,
}

impl RewardConfig {
    pub fn at(&self, step: u64) -> Weights {
        Weights {
            goal: self.goal.at(step),
            concede: self.concede.at(step),
            repeat_loss: self.repeat_loss.at(step),
            average_worth: 1.0,
            touch: self.touch.at(step),
            hard_touch: self.hard_touch.at(step),
            air_touch: self.air_touch.at(step),
            ball_to_goal: self.ball_to_goal.at(step),
            to_ball: self.to_ball.at(step),
            face_ball: self.face_ball.at(step),
            air: self.air.at(step),
            boost_pickup: self.boost_pickup.at(step),
            boost_held: self.boost_held.at(step),
            bump: self.bump.at(step),
            demo: self.demo.at(step),
            demoed: self.demoed.at(step),
            team_spirit: self.team_spirit.at(step),
            zero_sum: self.zero_sum,
        }
    }
}

/// What one car did during a step.
#[derive(Clone, Copy, Debug, Default)]
pub struct CarEvents {
    pub touched: bool,
    /// Change of ball velocity caused by the touches, in uu/s.
    pub power: f32,
    pub pickup: f32,
    pub bumps: u32,
    pub demos: u32,
    pub was_demoed: bool,
}

/// Fill `out` with one reward per car. `scored` is the team that scored this step and what its goal keeps
/// of its pay.
pub fn pay(w: &Weights, view: &GameView, teams: &[Team], events: &[CarEvents], scored: Option<(Team, f32)>, seconds: f32, out: &mut [f32]) {
    for (i, r) in out.iter_mut().enumerate() {
        let car = &view.cars[i];
        let e = &events[i];
        let goal = Vec3A::new(0.0, if car.orange { -GOAL_Y } else { GOAL_Y }, 320.0);
        let to_ball = (view.ball_pos - car.pos).normalize_or_zero();
        let to_goal = (goal - view.ball_pos).normalize_or_zero();
        let mut rate = w.ball_to_goal * view.ball_vel.dot(to_goal) / MAX_SPEED + w.boost_held * (car.boost / 100.0).max(0.0).sqrt();
        if !car.demoed {
            rate += w.to_ball * car.vel.dot(to_ball) / MAX_SPEED;
            rate += w.face_ball * car.forward.dot(to_ball);
            rate += if car.on_ground { 0.0 } else { w.air };
        }
        *r = rate * seconds + w.boost_pickup * e.pickup / 100.0 + w.bump * e.bumps as f32 + w.demo * e.demos as f32;
        if e.touched {
            *r += w.touch + w.hard_touch * e.power / MAX_SPEED;
            if !car.on_ground {
                *r += w.air_touch * (view.ball_pos.z / 1800.0).clamp(0.0, 1.0);
            }
        }
        if e.was_demoed {
            *r += w.demoed;
        }
    }
    let average = |out: &[f32], team: Team| {
        let (mut sum, mut n) = (0.0, 0);
        for (r, t) in out.iter().zip(teams) {
            if *t == team {
                sum += r;
                n += 1;
            }
        }
        if n == 0 { 0.0 } else { sum / n as f32 }
    };
    let (blue, orange) = (average(out, Team::Blue), average(out, Team::Orange));
    for (r, team) in out.iter_mut().zip(teams) {
        let (mine, theirs) = if *team == Team::Blue { (blue, orange) } else { (orange, blue) };
        *r += (mine - *r) * w.team_spirit;
        if w.zero_sum {
            *r -= theirs;
        }
        // Goals always belong to the whole team.
        *r += match scored {
            Some((t, worth)) if t == *team => w.goal * worth / if w.average_worth > 0.0 { w.average_worth } else { 1.0 },
            Some(_) => w.concede,
            None => 0.0,
        };
    }
}
