//! Turns RLBot packets into what the network was trained on.
//!
//! With a `catsim_data` folder next to the model, [catSim input
//! correction](https://github.com/adventure-gpt/catsim-better-inputs) repairs wrong flags and
//! predicts the state at the moment the next input takes effect. Without it, the packet is used
//! as it is.

use std::path::Path;

use catsim_correct::core::{CarIn, CarOut, Corrected, Corrector, Frame, Phase};
use goofppo_game::{BotSettings, CarView, FLIP_WINDOW, GameView, PADS, action::Controls, flip_left, obs::PAD_XY};
use glam::Vec3A;
use rlbot::flat::{AirState, FieldInfo, GamePacket, PlayerInfo, Vector3};

pub struct Eyes {
    corrector: Option<Corrector>,
    pads: Pads,
    /// By player.
    habits: Vec<Habit>,
}

/// What a packet does not say about a car, followed from one packet to the next.
#[derive(Clone, Copy, Default)]
struct Habit {
    seen: f32,
    handbrake: f32,
    jump_seconds: f32,
}

impl Habit {
    fn follow(&mut self, now: f32, handbrake: bool, jumping: bool) {
        // Clamped, because the clock can jump between rounds.
        let passed = (now - self.seen).clamp(0.0, 0.1);
        self.seen = now;
        // The handbrake comes on in 0.2 seconds and takes 0.5 to let go.
        self.handbrake = (self.handbrake + passed * if handbrake { 5.0 } else { -2.0 }).clamp(0.0, 1.0);
        self.jump_seconds = if jumping { self.jump_seconds + passed } else { 0.0 };
    }
}

/// RLBot's pad timers differ between versions, so count the seconds here.
struct Pads {
    big: Vec<bool>,
    /// Place of each of RLBot's pads in the network's list.
    spots: Vec<Option<usize>>,
    locations: Vec<(f32, f32)>,
    taken_at: Vec<Option<f32>>,
}

fn v3(v: &Vector3) -> [f32; 3] {
    [v.x, v.y, v.z]
}
fn narrow(v: [f64; 3]) -> Vec3A {
    Vec3A::new(v[0] as f32, v[1] as f32, v[2] as f32)
}

/// Nose and roof directions from Unreal's rotation angles.
pub fn axes(pitch: f32, yaw: f32, roll: f32) -> (Vec3A, Vec3A) {
    let ((sp, cp), (sy, cy), (sr, cr)) = (pitch.sin_cos(), yaw.sin_cos(), roll.sin_cos());
    (Vec3A::new(cp * cy, cp * sy, sp), Vec3A::new(-cr * cy * sp - sr * sy, -cr * sy * sp + sr * cy, cp * cr))
}

impl Eyes {
    pub fn new(me: usize, settings: &BotSettings, field: &FieldInfo) -> Self {
        let data = Path::new("catsim_data");
        let corrector = if data.is_dir() {
            match Corrector::new(data, vec![me], settings.action_delay as i32, None) {
                Ok(c) => {
                    println!("catSim input correction is on");
                    Some(c)
                }
                Err(e) => {
                    eprintln!("catsim_data cannot be used, so packets stay uncorrected: {e}");
                    None
                }
            }
        } else {
            println!("No catsim_data folder, so packets are used uncorrected");
            None
        };
        let pads = Pads {
            big: field.boost_pads.iter().map(|p| p.is_full_boost).collect(),
            spots: field.boost_pads.iter().map(|p| spot(p.location.x, p.location.y)).collect(),
            locations: field.boost_pads.iter().map(|p| (p.location.x, p.location.y)).collect(),
            taken_at: vec![None; field.boost_pads.len()],
        };
        Self { corrector, pads, habits: Vec::new() }
    }

    pub fn see(&mut self, packet: &GamePacket) {
        let now = packet.match_info.seconds_elapsed;
        for (taken, pad) in self.pads.taken_at.iter_mut().zip(&packet.boost_pads) {
            *taken = if pad.is_active { None } else { taken.or(Some(now)) };
        }
        self.habits.resize(packet.players.len(), Habit::default());
        for (habit, p) in self.habits.iter_mut().zip(&packet.players) {
            habit.follow(now, p.last_input.handbrake, p.air_state == AirState::Jumping);
        }
        let Some(corrector) = &mut self.corrector else { return };
        let ball = packet.balls.first().map(|b| (v3(&b.physics.location), v3(&b.physics.velocity), v3(&b.physics.angular_velocity)));
        let frame = Frame {
            frame: packet.match_info.frame_num as i32,
            cars: packet.players.iter().map(car_in).collect(),
            ball,
            pads: Some(packet.boost_pads.iter().map(|p| (p.is_active, p.timer)).collect()),
            phase: Phase::from_rlbot(packet.match_info.match_phase as i32),
            pad_locations: Some(self.pads.locations.clone()),
        };
        if let Err(e) = corrector.update(&frame) {
            eprintln!("catSim correction stopped: {e}");
            self.corrector = None;
        }
    }

    /// Tell the tracker what was just sent, so it can predict our own car exactly.
    pub fn sent(&mut self, c: &Controls) {
        if let Some(corrector) = &mut self.corrector {
            corrector.sent(inputs(c.throttle, c.steer, c.pitch, c.yaw, c.roll, c.jump, c.boost, c.handbrake), None);
        }
    }

    pub fn view(&mut self, packet: &GamePacket) -> Option<GameView> {
        let corrected = self.corrector.as_mut().and_then(|c| c.predict(None)).filter(|c| c.cars.len() == packet.players.len());
        let mut view = GameView { pads: self.pads.waits(packet.match_info.seconds_elapsed), ..GameView::default() };
        match corrected {
            Some(Corrected { cars, ball: Some((pos, _, vel, ang)), horizon, .. }) => {
                (view.ball_pos, view.ball_vel, view.ball_ang) = (narrow(pos), narrow(vel), narrow(ang));
                view.cars = cars.iter().zip(&packet.players).map(|(c, p)| corrected_car(c, p)).collect();
                view.pads.iter_mut().for_each(|p| *p = (*p - horizon as f32 / 120.0).max(0.0));
            }
            _ => {
                let ball = &packet.balls.first()?.physics;
                (view.ball_pos, view.ball_vel, view.ball_ang) =
                    (v3(&ball.location).into(), v3(&ball.velocity).into(), v3(&ball.angular_velocity).into());
                view.cars = packet.players.iter().zip(&self.habits).map(|(p, h)| plain_car(p, h)).collect();
            }
        }
        Some(view)
    }
}

impl Pads {
    fn waits(&self, now: f32) -> [f32; PADS] {
        let mut out = [0.0; PADS];
        for ((spot, taken), big) in self.spots.iter().zip(&self.taken_at).zip(&self.big) {
            if let (Some(spot), Some(taken)) = (spot, taken) {
                let full = if *big { 10.0 } else { 4.0 };
                // A taken pad never counts as ready, even if it is overdue.
                out[*spot] = (full - (now - taken)).clamp(0.05, full);
            }
        }
        out
    }
}

fn spot(x: f32, y: f32) -> Option<usize> {
    PAD_XY.iter().position(|p| (p.0 as f32 - x).abs() < 50.0 && (p.1 as f32 - y).abs() < 50.0)
}

#[allow(clippy::too_many_arguments)]
fn inputs(throttle: f32, steer: f32, pitch: f32, yaw: f32, roll: f32, jump: bool, boost: bool, handbrake: bool) -> [f64; 8] {
    let on = |b: bool| f64::from(u8::from(b));
    [throttle.into(), steer.into(), pitch.into(), yaw.into(), roll.into(), on(jump), on(boost), on(handbrake)]
}

fn car_in(p: &PlayerInfo) -> CarIn {
    let i = &p.last_input;
    let r = &p.physics.rotation;
    CarIn {
        team: p.team as u8,
        pos: v3(&p.physics.location),
        vel: v3(&p.physics.velocity),
        ang_vel: v3(&p.physics.angular_velocity),
        rot: [r.pitch, r.yaw, r.roll],
        boost: p.boost,
        hitbox: [p.hitbox.length, p.hitbox.width, p.hitbox.height],
        hitbox_offset: v3(&p.hitbox_offset),
        demolished: p.demolished_timeout > 0.0,
        demo_left: p.demolished_timeout,
        supersonic: p.is_supersonic,
        has_jumped: Some(p.has_jumped),
        has_double_jumped: Some(p.has_double_jumped),
        has_dodged: Some(p.has_dodged),
        air_state: Some(p.air_state as i32),
        on_ground: None,
        dodge_timeout: Some(p.dodge_timeout),
        dodge_elapsed: Some(p.dodge_elapsed),
        dodge_dir: Some([p.dodge_dir.x, p.dodge_dir.y]),
        last_input: Some(inputs(i.throttle, i.steer, i.pitch, i.yaw, i.roll, i.jump, i.boost, i.handbrake)),
    }
}

fn corrected_car(c: &CarOut, p: &PlayerInfo) -> CarView {
    let can_jump = c.is_on_ground || (!c.has_flipped && !c.has_double_jumped && c.air_time_since_jump < 1.25);
    CarView {
        orange: p.team == 1,
        pos: narrow(c.pos),
        vel: narrow(c.vel),
        ang: narrow(c.ang_vel),
        forward: narrow(c.rot[0]),
        up: narrow(c.rot[2]),
        boost: c.boost as f32,
        on_ground: c.is_on_ground,
        can_jump,
        flip_left: flip_left(can_jump, c.has_jumped && !c.is_on_ground, c.air_time_since_jump as f32),
        jumping: c.is_jumping,
        flipping: c.is_flipping,
        flip_seconds: if c.is_flipping { c.flip_time as f32 } else { 0.0 },
        jumped: c.has_jumped,
        double_jumped: c.has_double_jumped,
        flipped: c.has_flipped,
        air_seconds: c.air_time_since_jump as f32,
        jump_seconds: if c.is_jumping { c.jump_time as f32 } else { 0.0 },
        handbrake: c.handbrake_val as f32,
        demoed: c.is_demoed,
        ..CarView::default()
    }
}

fn plain_car(p: &PlayerInfo, habit: &Habit) -> CarView {
    let r = &p.physics.rotation;
    let (forward, up) = axes(r.pitch, r.yaw, r.roll);
    let on_ground = p.air_state == AirState::OnGround;
    // The jump timer only runs after a jump; falling off a wall leaves the dodge available.
    let can_jump = on_ground || (!p.has_double_jumped && !p.has_dodged && (!p.has_jumped || p.dodge_timeout > 0.0));
    let flipping = p.air_state == AirState::Dodging;
    let jumping = p.air_state == AirState::Jumping;
    let since_jump = if p.has_jumped && !on_ground && !jumping { (FLIP_WINDOW - p.dodge_timeout.max(0.0)).max(0.0) } else { 0.0 };
    CarView {
        orange: p.team == 1,
        pos: v3(&p.physics.location).into(),
        vel: v3(&p.physics.velocity).into(),
        ang: v3(&p.physics.angular_velocity).into(),
        forward,
        up,
        boost: p.boost,
        on_ground,
        can_jump,
        flip_left: flip_left(can_jump, p.has_jumped && !on_ground, FLIP_WINDOW - p.dodge_timeout),
        jumping,
        flipping,
        flip_seconds: if flipping { p.dodge_elapsed.max(0.0) } else { 0.0 },
        jumped: p.has_jumped,
        double_jumped: p.has_double_jumped,
        flipped: p.has_dodged,
        air_seconds: since_jump,
        jump_seconds: habit.jump_seconds,
        handbrake: habit.handbrake,
        demoed: p.demolished_timeout > 0.0,
        ..CarView::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::FRAC_PI_2;

    #[test]
    fn rotations_match_the_simulator() {
        let near = |a: Vec3A, b: Vec3A| assert!(a.abs_diff_eq(b, 1e-5), "{a} {b}");
        let (forward, up) = axes(0.0, FRAC_PI_2, 0.0);
        near(forward, Vec3A::Y);
        near(up, Vec3A::Z);
        // Nose up: the roof points backwards.
        let (forward, up) = axes(FRAC_PI_2, 0.0, 0.0);
        near(forward, Vec3A::Z);
        near(up, -Vec3A::X);
        // Rolling right tips the roof to the car's right, which is +Y when facing +X.
        near(axes(0.0, 0.0, FRAC_PI_2).1, Vec3A::Y);
    }

    #[test]
    fn handbrake_and_jump_are_followed() {
        let mut habit = Habit::default();
        habit.follow(5.0, false, false);
        (1..=12).for_each(|i| habit.follow(5.0 + i as f32 / 120.0, true, true));
        assert!((habit.handbrake - 0.5).abs() < 1e-3 && (habit.jump_seconds - 0.1).abs() < 1e-3);
        (13..=24).for_each(|i| habit.follow(5.0 + i as f32 / 120.0, false, false));
        assert!((habit.handbrake - 0.3).abs() < 1e-3 && habit.jump_seconds == 0.0);
    }

    #[test]
    fn pad_timers_count_down() {
        let (big, small) = (spot(-3072.0, -4096.0).unwrap(), spot(0.0, -4240.0).unwrap());
        let pads = Pads { big: vec![true, false], spots: vec![Some(big), Some(small)], locations: vec![], taken_at: vec![Some(5.0), None] };
        let waits = pads.waits(8.0);
        assert_eq!((waits[big], waits[small]), (7.0, 0.0));
        assert!(pads.waits(100.0)[big] > 0.0);
    }
}
