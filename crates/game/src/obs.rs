//! Observations.
//!
//! The field is always turned so the player attacks +Y, so blue and orange see the same game.
//! Every other car also gets its position and speed measured from the player's own seat, which
//! is what lets a network learn precise touches. Teammates and opponents are each sorted by
//! distance to the ball, so the network never has to care about player order.

use glam::Vec3A;

use crate::{CarView, GameView, PADS, action::Controls};

const POS: f32 = 1.0 / 2300.0;
const VEL: f32 = 1.0 / 2300.0;
const ANG: f32 = 1.0 / 5.5;
const GOAL: Vec3A = Vec3A::new(0.0, 5120.0, 320.0);

const BALL: usize = 9;
const CONTROLS: usize = 8;
const CAR: usize = 19;
const SELF_EXTRA: usize = 12;
const OTHER: usize = 1 + CAR + 9;
/// Per car: how its jump and its dodge are going.
const FLIPS: usize = 4;
/// How long a dodge turns the car.
const FLIP_SECONDS: f32 = 0.65;

/// Size and options of the observation. The bot reads this from the exported model.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ObsLayout {
    /// Largest team size the model must handle. Empty seats are zeros.
    pub max_team: usize,
    /// With jump and dodge timers. Bots exported before there were any go without.
    #[serde(default)]
    pub flips: bool,
}

struct Writer<'a> {
    out: &'a mut [f32],
    at: usize,
}

impl Writer<'_> {
    fn num(&mut self, v: f32) {
        self.out[self.at] = v;
        self.at += 1;
    }
    fn vec(&mut self, v: Vec3A) {
        self.out[self.at..self.at + 3].copy_from_slice(&v.to_array());
        self.at += 3;
    }
}

struct Seat {
    pos: Vec3A,
    vel: Vec3A,
    ang: Vec3A,
    forward: Vec3A,
    right: Vec3A,
    up: Vec3A,
}

impl Seat {
    fn new(car: &CarView, turn: Vec3A) -> Self {
        let forward = car.forward * turn;
        let up = car.up * turn;
        Self {
            pos: car.pos * turn,
            vel: car.vel * turn,
            ang: car.ang * turn,
            forward,
            right: up.cross(forward),
            up,
        }
    }
    fn local(&self, v: Vec3A) -> Vec3A {
        Vec3A::new(self.forward.dot(v), self.right.dot(v), self.up.dot(v))
    }
}

fn write_car(w: &mut Writer, car: &CarView, seat: &Seat, flips: bool) {
    w.vec(seat.pos * POS);
    w.vec(seat.vel * VEL);
    w.vec(seat.ang * ANG);
    w.vec(seat.forward);
    w.vec(seat.up);
    w.num(car.boost / 100.0);
    w.num(f32::from(car.on_ground));
    w.num(f32::from(car.can_jump));
    w.num(f32::from(car.demoed));
    if flips {
        w.num(car.flip_left);
        w.num(f32::from(car.jumping));
        w.num(f32::from(car.flipping));
        w.num((car.flip_seconds / FLIP_SECONDS).min(1.0));
    }
}

impl ObsLayout {
    pub fn new(max_team: usize) -> Self {
        Self { max_team, flips: true }
    }
    fn flip_len(&self) -> usize {
        if self.flips { FLIPS } else { 0 }
    }
    /// Numbers for each of the other cars.
    fn other_len(&self) -> usize {
        OTHER + self.flip_len()
    }
    /// Numbers actually used.
    pub fn len(&self) -> usize {
        1 + BALL + PADS + CONTROLS + CAR + self.flip_len() + SELF_EXTRA + (2 * self.max_team - 1) * self.other_len()
    }
    /// The size of this observation before it had jump and dodge timers, and where each of today's
    /// numbers was in it. Older networks are fitted with this.
    pub fn before(&self) -> (usize, Vec<Option<usize>>) {
        let old = Self { flips: false, ..*self };
        let mut place = Vec::new();
        let mut from = 0;
        let mut keep = |place: &mut Vec<Option<usize>>, n: usize| {
            place.extend((from..from + n).map(Some));
            from += n;
        };
        let new = [None; FLIPS];
        keep(&mut place, 1 + BALL + PADS + CONTROLS + CAR);
        place.extend(new);
        keep(&mut place, SELF_EXTRA);
        for _ in 0..2 * self.max_team - 1 {
            keep(&mut place, 1 + CAR);
            place.extend(new);
            keep(&mut place, OTHER - 1 - CAR);
        }
        place.resize(self.padded(), None);
        (old.padded(), place)
    }
    pub fn is_empty(&self) -> bool {
        false
    }
    /// Size the network sees, padded for the GPU.
    pub fn padded(&self) -> usize {
        self.len().next_multiple_of(16)
    }

    /// Fill `out` with what car `me` sees. `last` is its previous action.
    pub fn write(&self, view: &GameView, me: usize, last: &Controls, out: &mut [f32]) {
        let on = |b: bool| f32::from(b);
        let last = [last.throttle, last.steer, last.pitch, last.yaw, last.roll, on(last.jump), on(last.boost), on(last.handbrake)];
        out.fill(0.0);
        let car = &view.cars[me];
        // Half a turn around the middle of the field puts orange in blue's place.
        let side = if car.orange { -1.0 } else { 1.0 };
        let turn = Vec3A::new(side, side, 1.0);
        let ball_pos = view.ball_pos * turn;
        let ball_vel = view.ball_vel * turn;
        let seat = Seat::new(car, turn);

        let mut w = Writer { out, at: 0 };
        // The network has no bias terms; this constant takes their place.
        w.num(1.0);
        w.vec(ball_pos * POS);
        w.vec(ball_vel * VEL);
        w.vec(view.ball_ang * turn * ANG);
        for i in 0..PADS {
            let wait = view.pads[if car.orange { TURNED[i] } else { i }];
            w.num(if wait <= 0.0 { 1.0 } else { 0.5 - wait * 0.05 });
        }
        last.into_iter().for_each(|v| w.num(v));
        write_car(&mut w, car, &seat, self.flips);
        w.vec(seat.local(ball_pos - seat.pos) * POS);
        w.vec(seat.local(ball_vel - seat.vel) * VEL);
        w.vec(seat.local(seat.vel) * VEL);
        w.vec(seat.local(GOAL - seat.pos) * POS);

        let mut slots: [(f32, usize); 8] = [(f32::MAX, usize::MAX); 8];
        for (same_team, seats) in [(true, self.max_team - 1), (false, self.max_team)] {
            let mut n = 0;
            for (i, other) in view.cars.iter().enumerate() {
                if i != me && (other.orange == car.orange) == same_team && n < slots.len() {
                    slots[n] = (other.pos.distance_squared(view.ball_pos), i);
                    n += 1;
                }
            }
            slots[..n].sort_by(|a, b| a.0.total_cmp(&b.0));
            for s in 0..seats {
                if s >= n {
                    w.at += self.other_len();
                    continue;
                }
                let other = &view.cars[slots[s].1];
                let them = Seat::new(other, turn);
                w.num(1.0);
                write_car(&mut w, other, &them, self.flips);
                w.vec(seat.local(them.pos - seat.pos) * POS);
                w.vec(seat.local(them.vel - seat.vel) * VEL);
                w.vec(them.local(ball_pos - them.pos) * POS);
            }
        }
        debug_assert_eq!(w.at, self.len());
    }
}

/// X and Y of each pad, in the simulator's order.
pub const PAD_XY: [(i32, i32); PADS] = [
    (0, -4240), (-1792, -4184), (1792, -4184), (-3072, -4096), (3072, -4096), (-940, -3308), (940, -3308),
    (0, -2816), (-3584, -2484), (3584, -2484), (-1788, -2302), (1788, -2302), (-2048, -1036), (2048, -1036),
    (0, -1024), (-3584, 0), (-1024, 0), (1024, 0), (3584, 0), (0, 1024), (-2048, 1036), (2048, 1036),
    (-1788, 2302), (1788, 2302), (-3584, 2484), (3584, 2484), (0, 2816), (-940, 3308), (940, 3308),
    (-3072, 4096), (3072, 4096), (-1792, 4184), (1792, 4184), (0, 4240),
];

/// The pad half a turn around the middle from each pad.
const TURNED: [usize; PADS] = {
    let mut out = [PADS; PADS];
    let mut i = 0;
    while i < PADS {
        let mut j = 0;
        while j < PADS {
            if PAD_XY[i].0 == -PAD_XY[j].0 && PAD_XY[i].1 == -PAD_XY[j].1 {
                out[i] = j;
            }
            j += 1;
        }
        assert!(out[i] < PADS, "every pad has a partner");
        i += 1;
    }
    out
};

#[cfg(test)]
mod tests {
    use super::*;

    fn car(orange: bool, pos: [f32; 3], yaw: f32) -> CarView {
        CarView {
            orange,
            pos: pos.into(),
            vel: Vec3A::new(yaw.cos() * 900.0, yaw.sin() * 900.0, 40.0),
            ang: Vec3A::new(0.5, -1.0, 2.0),
            forward: Vec3A::new(yaw.cos(), yaw.sin(), 0.0),
            up: Vec3A::Z,
            boost: 40.0,
            can_jump: true,
            flip_left: 0.4,
            flipping: orange,
            flip_seconds: if orange { 0.3 } else { 0.0 },
            ..CarView::default()
        }
    }

    fn scene() -> GameView {
        let mut pads = [0.0; PADS];
        pads[3] = 4.0;
        pads[15] = 2.0;
        GameView {
            ball_pos: Vec3A::new(700.0, -900.0, 300.0),
            ball_vel: Vec3A::new(300.0, 1200.0, 50.0),
            ball_ang: Vec3A::new(1.0, 2.0, 3.0),
            cars: vec![car(false, [1500.0, -2000.0, 17.0], 1.0), car(true, [-500.0, 2500.0, 17.0], -2.0)],
            pads,
        }
    }

    fn same(a: &[f32], b: &[f32]) {
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert!((x - y).abs() < 1e-5, "value {i}: {x} vs {y}");
        }
    }

    /// Apply a sign to X and Y of everything, and reorder pads to match.
    fn transform(v: &GameView, sx: f32, sy: f32, swap_teams: bool) -> GameView {
        let t = Vec3A::new(sx, sy, 1.0);
        let spin = Vec3A::new(sy, sx, sx * sy);
        let mut out = v.clone();
        out.ball_pos *= t;
        out.ball_vel *= t;
        out.ball_ang *= spin;
        for c in &mut out.cars {
            c.pos *= t;
            c.vel *= t;
            c.ang *= spin;
            c.forward *= t;
            c.up *= t;
            c.orange ^= swap_teams;
        }
        for i in 0..PADS {
            let (x, y) = PAD_XY[i];
            let j = PAD_XY.iter().position(|p| p.0 == (x as f32 * sx) as i32 && (p.1 - (y as f32 * sy) as i32).abs() < 5);
            out.pads[j.unwrap()] = v.pads[i];
        }
        out
    }

    #[test]
    fn both_teams_see_the_same_game() {
        let layout = ObsLayout::new(1);
        let (a, b) = (scene(), transform(&scene(), -1.0, -1.0, true));
        let (mut x, mut y) = (vec![0.0; layout.padded()], vec![0.0; layout.padded()]);
        layout.write(&a, 0, &Controls::default(), &mut x);
        layout.write(&b, 0, &Controls::default(), &mut y);
        same(&x, &y);
    }

    /// What older networks saw is all still there, and the rest is about jumps and dodges.
    #[test]
    fn older_observations_are_part_of_todays() {
        for max_team in 1..=3 {
            let layout = ObsLayout::new(max_team);
            let old = ObsLayout { flips: false, ..layout };
            let (mut x, mut y) = (vec![0.0; layout.padded()], vec![0.0; old.padded()]);
            layout.write(&scene(), 0, &Controls::default(), &mut x);
            old.write(&scene(), 0, &Controls::default(), &mut y);
            let (width, place) = layout.before();
            assert_eq!((width, place.len()), (old.padded(), layout.padded()));
            assert_eq!(place.iter().flatten().copied().collect::<Vec<_>>(), (0..old.len()).collect::<Vec<_>>());
            for (v, p) in x.iter().zip(&place) {
                assert!(p.is_none_or(|p| *v == y[p]));
            }
            let added: Vec<f32> = x.iter().zip(&place).filter(|(v, p)| p.is_none() && **v != 0.0).map(|(v, _)| *v).collect();
            assert_eq!(added, [0.4, 0.4, 1.0, 0.3 / FLIP_SECONDS]);
        }
    }

    #[test]
    fn player_order_does_not_matter() {
        let layout = ObsLayout::new(3);
        let mut v = scene();
        v.cars.push(car(true, [900.0, 100.0, 17.0], 0.3));
        v.cars.push(car(false, [-900.0, 1100.0, 17.0], 0.7));
        let (mut x, mut y) = (vec![0.0; layout.padded()], vec![0.0; layout.padded()]);
        layout.write(&v, 0, &Controls::default(), &mut x);
        v.cars.swap(1, 2);
        layout.write(&v, 0, &Controls::default(), &mut y);
        same(&x, &y);
    }
}
