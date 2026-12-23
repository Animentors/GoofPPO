//! Observations.
//!
//! The field is always turned so the player attacks +Y, so blue and orange see the same game.
//! Every other car also gets its position and speed measured from the player's own seat, which
//! is what lets a network learn precise touches. Teammates and opponents are each sorted by
//! distance to the ball, so the network never has to care about player order.

use glam::Vec3A;

use crate::{CarView, FLIP_WINDOW, GameView, PADS, TICKS_PER_SECOND, action::Controls, judge::{STAMPS, Story}};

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
/// How long a dodge turns the car, and how long a jump can be held.
const FLIP_SECONDS: f32 = 0.65;
const JUMP_SECONDS: f32 = 0.2;
/// Per car: speed, sides, what it has used, timers, and how it stands to the ball.
const CAR_DETAILS: usize = 21;
/// The ball, the player's car, its place on the field, pads, changes and the kickoff.
const SELF_DETAILS: usize = 4 + CAR_DETAILS + 4 + 2 * PADS + 12 + 1;
/// Stamps used, stamps of the next goal, how fresh it would be, and who has the ball since when.
const VARIETY: usize = 2 * STAMPS + 7;
const OTHER_DETAILS: usize = CAR_DETAILS + 10 + 6;

const SIDE_WALL: f32 = 4096.0;
const BACK_WALL: f32 = 5120.0;
const CEILING: f32 = 2044.0;
const DISTANCE: f32 = 1.0 / 6000.0;
const FIELD: f32 = 1.0 / 10240.0;
const APPROACH: f32 = 1.0 / 3000.0;
const GRAVITY: f32 = 650.0;
const MAX_SPIN: f32 = 5.5;
/// Average speed on the way to a boost pad.
const PAD_SPEED: f32 = 1600.0;
const RESPAWN_SECONDS: f32 = 3.0;

/// Size and options of the observation. The bot reads this from the exported model.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ObsLayout {
    /// Largest team size the model must handle. Empty seats are zeros.
    pub max_team: usize,
    /// With jump and dodge timers. Bots exported before there were any go without.
    #[serde(default)]
    pub flips: bool,
    /// With distances, speeds, pad races and what changed since the last decision. Came later too.
    #[serde(default)]
    pub details: bool,
    /// With the goals scored so far and the way the next one is shaping up, for `rewards.repeat_loss`.
    #[serde(default)]
    pub variety: bool,
}

/// A stretch of the observation, by when it was added.
#[derive(Clone, Copy)]
enum Part {
    Base(usize),
    Flips,
    Details(usize),
    Variety,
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

/// How fast something moves along `way`.
fn along(vel: Vec3A, way: Vec3A) -> f32 {
    vel.dot(way.normalize_or_zero())
}

/// Distance to a goal, on the ground.
fn goal_distance(pos: Vec3A, goal_y: f32) -> f32 {
    Vec3A::new(pos.x, goal_y - pos.y, 0.0).length() * FIELD
}

fn write_car_details(w: &mut Writer, car: &CarView, seat: &Seat, ball_pos: Vec3A) {
    let speed = seat.vel.length();
    w.num(speed * VEL);
    w.vec(seat.right);
    w.num(f32::from(car.jumped));
    w.num(f32::from(car.double_jumped));
    w.num(f32::from(car.flipped));
    w.num(car.handbrake);
    w.num((car.air_seconds / FLIP_WINDOW).min(2.0));
    w.num((car.jump_seconds / JUMP_SECONDS).min(1.5));
    w.num(f32::from(speed >= 2200.0));
    // A crash can leave a car spinning faster than it may for a moment.
    w.vec(seat.local(seat.ang).clamp(Vec3A::splat(-MAX_SPIN), Vec3A::splat(MAX_SPIN)) / 3.0);
    let to_ball = ball_pos - seat.pos;
    let distance = to_ball.length();
    w.num(distance * DISTANCE);
    w.num(along(seat.vel, to_ball) * APPROACH);
    // Where on the car the ball would touch, even from up close.
    w.vec(seat.local(to_ball) / (distance + 16.0));
    // Free fall until the wheels are down, up to about a second.
    let fall = if car.on_ground { 0.0 } else { (seat.vel.z + (seat.vel.z.powi(2) + 2.0 * GRAVITY * (seat.pos.z - 17.0).max(0.0)).sqrt()) / GRAVITY };
    w.num((fall / (128.0 / TICKS_PER_SECOND)).clamp(0.0, 1.0));
    w.num(f32::from(!car.on_ground && car.can_jump));
}

fn write_variety(w: &mut Writer, story: &Story, us: usize) {
    let them = 1 - us;
    let used = &story.used[us];
    used.0.iter().for_each(|u| w.num(*u));
    if let Some(card) = story.card[us] {
        card.places().iter().for_each(|p| w.out[w.at + p] = 1.0);
    }
    w.at += STAMPS;
    w.num(story.card[us].map_or(0.0, |c| used.freshness(c)));
    w.num(f32::from(story.count[us] > 0) - f32::from(story.count[them] > 0));
    for team in [us, them] {
        w.num(story.since[team].map_or(1.0, |s| (s / 3.0).min(1.0)));
    }
    w.num(story.count[us].min(5) as f32 / 5.0);
    w.num(f32::from(story.reset[us]));
    w.num(f32::from(story.reset[them]));
}

/// Changes of position and speed. The ball changes speed more abruptly than a car.
fn write_change(w: &mut Writer, moved: Vec3A, sped: Vec3A, turn: Vec3A, unit: f32) {
    w.vec(moved * turn / (600.0 * unit));
    w.vec(sped * turn / (2000.0 * unit));
}

impl ObsLayout {
    pub fn new(max_team: usize) -> Self {
        Self { max_team, flips: true, details: true, variety: false }
    }
    pub fn with_variety(self, variety: bool) -> Self {
        Self { variety, ..self }
    }
    /// Numbers in a part, if this layout has it.
    fn size(&self, part: Part) -> usize {
        match part {
            Part::Base(n) => n,
            Part::Flips => if self.flips { FLIPS } else { 0 },
            Part::Details(n) => if self.details { n } else { 0 },
            Part::Variety => if self.variety { VARIETY } else { 0 },
        }
    }
    const OWN: [Part; 5] = [Part::Base(1 + BALL + PADS + CONTROLS + CAR), Part::Flips, Part::Base(SELF_EXTRA), Part::Details(SELF_DETAILS), Part::Variety];
    const EACH: [Part; 4] = [Part::Base(1 + CAR), Part::Flips, Part::Base(OTHER - 1 - CAR), Part::Details(OTHER_DETAILS)];

    /// Numbers for each of the other cars.
    fn other_len(&self) -> usize {
        Self::EACH.iter().map(|p| self.size(*p)).sum()
    }
    /// Numbers actually used.
    pub fn len(&self) -> usize {
        let own: usize = Self::OWN.iter().map(|p| self.size(*p)).sum();
        own + (2 * self.max_team - 1) * self.other_len()
    }
    /// Earlier forms of this observation, for fitting older networks: the size of each, and where each
    /// of today's numbers was in it.
    pub fn before(&self) -> Vec<(usize, Vec<Option<usize>>)> {
        let plain = self.with_variety(false);
        let older = [Self { flips: false, details: false, ..plain }, Self { details: false, ..plain }, plain];
        older.iter().filter(|old| *old != self).map(|old| (old.padded(), self.places_in(old))).collect()
    }
    fn places_in(&self, old: &Self) -> Vec<Option<usize>> {
        let mut place = Vec::new();
        let mut from = 0;
        let others = (0..2 * self.max_team - 1).flat_map(|_| Self::EACH);
        for part in Self::OWN.into_iter().chain(others) {
            let known = old.size(part) > 0;
            place.extend((0..self.size(part)).map(|i| known.then_some(from + i)));
            from += old.size(part);
        }
        place.resize(self.padded(), None);
        place
    }
    pub fn is_empty(&self) -> bool {
        false
    }
    /// Numbers before the other cars, and numbers for each of them.
    pub fn parts(&self) -> (usize, usize) {
        (self.len() - (2 * self.max_team - 1) * self.other_len(), self.other_len())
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
        if self.details {
            let to_goal = GOAL - ball_pos;
            w.num(ball_vel.length() * DISTANCE);
            w.num(to_goal.length() * FIELD);
            w.num((GOAL * Vec3A::new(1.0, -1.0, 1.0) - ball_pos).length() * FIELD);
            w.num(along(ball_vel, to_goal) * DISTANCE);
            write_car_details(&mut w, car, &seat, ball_pos);
            w.num(1.0 - seat.pos.x.abs() / SIDE_WALL);
            w.num(1.0 - seat.pos.y.abs() / BACK_WALL);
            w.num(1.0 - seat.pos.z / CEILING);
            w.num(goal_distance(seat.pos, BACK_WALL));
            self.write_pads(&mut w, view, car, turn);
            write_change(&mut w, car.moved, car.sped, turn, 1.0);
            write_change(&mut w, view.ball_moved, view.ball_sped, turn, 1.5);
            // The ball waits in the middle until someone touches it.
            let still = |v: Vec3A| v.x.abs() < 1.0 && v.y.abs() < 1.0;
            w.num(f32::from(still(ball_pos) && still(ball_vel)));
        }
        if self.variety {
            write_variety(&mut w, &view.story, usize::from(car.orange));
        }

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
                if self.details {
                    let to_them = them.pos - seat.pos;
                    write_car_details(&mut w, other, &them, ball_pos);
                    w.vec(them.local(ball_vel - them.vel) * VEL);
                    w.num(to_them.length() * DISTANCE);
                    w.vec(them.local(-to_them) * POS);
                    w.num(goal_distance(them.pos, if same_team { BACK_WALL } else { -BACK_WALL }));
                    w.num(along(them.vel, -to_them) * APPROACH);
                    w.num(along(seat.vel - them.vel, to_them) * VEL);
                    write_change(&mut w, other.moved, other.sped, turn, 1.0);
                }
            }
        }
        debug_assert_eq!(w.at, self.len());
    }

    /// For each pad how far away it is, and who gets there first: above 0 if it is this car, below 0
    /// if it is an opponent. A pad that is not back yet is no use to either.
    fn write_pads(&self, w: &mut Writer, view: &GameView, car: &CarView, turn: Vec3A) {
        for (i, (x, y)) in PAD_XY.into_iter().enumerate() {
            let pad = Vec3A::new(x as f32, y as f32, 70.0);
            let wait = view.pads[if car.orange { TURNED[i] } else { i }];
            let arrival = |c: &CarView| {
                let distance = (c.pos * turn).distance(pad);
                (distance, (distance / PAD_SPEED + if c.demoed { RESPAWN_SECONDS } else { 0.0 }).max(wait))
            };
            let (distance, mine) = arrival(car);
            let theirs = view.cars.iter().filter(|c| c.orange != car.orange).map(|c| arrival(c).1).fold(f32::MAX, f32::min);
            w.num(distance * DISTANCE);
            w.num(((theirs - mine) / 1.5).tanh());
        }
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
    use crate::judge::Card;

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
            jumped: orange,
            handbrake: 0.6,
            moved: Vec3A::new(60.0, -30.0, 6.0),
            sped: Vec3A::new(-100.0, 200.0, 20.0),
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
            ball_moved: Vec3A::new(20.0, 80.0, 3.0),
            ball_sped: Vec3A::new(300.0, -600.0, 90.0),
            story: story(),
            cars: vec![car(false, [1500.0, -2000.0, 17.0], 1.0), car(true, [-500.0, 2500.0, 17.0], -2.0)],
            pads,
        }
    }

    fn story() -> Story {
        let card = |touch, path, setup| Card { touch, path, setup };
        let mut story = Story { card: [Some(card(4, 4, 0)), None], since: [Some(0.6), None], count: [3, 0], reset: [true, false], ..Story::default() };
        story.used[0].add(card(2, 4, 1));
        story.used[1].add(card(1, 1, 1));
        story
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
        out.ball_moved *= t;
        out.ball_sped *= t;
        if swap_teams {
            let s = &mut out.story;
            s.used.swap(0, 1);
            s.card.swap(0, 1);
            s.since.swap(0, 1);
            s.count.swap(0, 1);
            s.reset.swap(0, 1);
        }
        for c in &mut out.cars {
            c.pos *= t;
            c.vel *= t;
            c.ang *= spin;
            c.forward *= t;
            c.up *= t;
            c.moved *= t;
            c.sped *= t;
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
        let layout = ObsLayout::new(1).with_variety(true);
        let (a, b) = (scene(), transform(&scene(), -1.0, -1.0, true));
        let (mut x, mut y) = (vec![0.0; layout.padded()], vec![0.0; layout.padded()]);
        layout.write(&a, 0, &Controls::default(), &mut x);
        layout.write(&b, 0, &Controls::default(), &mut y);
        same(&x, &y);
    }

    /// What older networks saw is all still there.
    #[test]
    fn older_observations_are_part_of_todays() {
        for max_team in 1..=3 {
            let layout = ObsLayout::new(max_team);
            let older = [ObsLayout { flips: false, details: false, ..layout }, ObsLayout { details: false, ..layout }];
            let before = layout.before();
            assert_eq!(before.len(), older.len());
            assert!(older[0].before().is_empty() && older[1].before().len() == 1);
            let mut x = vec![0.0; layout.padded()];
            layout.write(&scene(), 0, &Controls::default(), &mut x);
            for (old, (width, place)) in older.iter().zip(&before) {
                let mut y = vec![0.0; old.padded()];
                old.write(&scene(), 0, &Controls::default(), &mut y);
                assert_eq!((*width, place.len()), (old.padded(), layout.padded()));
                assert_eq!(place.iter().flatten().copied().collect::<Vec<_>>(), (0..old.len()).collect::<Vec<_>>());
                assert!(x.iter().zip(place).all(|(v, p)| p.is_none_or(|p| *v == y[p])));
            }
        }
    }

    #[test]
    fn variety_is_written_in_order() {
        let layout = ObsLayout::new(1).with_variety(true);
        assert_eq!((layout.padded(), layout.before().len()), (320, 3));
        let mut x = vec![0.0; layout.padded()];
        layout.write(&scene(), 0, &Controls::default(), &mut x);
        let own = layout.parts().0;
        let v = &x[own - VARIETY..own];
        let on = |list: &[f32]| list.iter().enumerate().filter(|(_, v)| **v > 0.0).map(|(i, _)| i).collect::<Vec<_>>();
        assert_eq!(on(&v[..STAMPS]), [2, 12, 15]);
        assert_eq!(on(&v[STAMPS..2 * STAMPS]), [4, 12, 14]);
        // The backboard was used before, the rest is new.
        same(&v[2 * STAMPS..], &[2.0 / 3.0, 1.0, 0.2, 1.0, 0.6, 1.0, 0.0]);
        // Without it the rest is unchanged.
        let plain = ObsLayout::new(1);
        let mut y = vec![0.0; plain.padded()];
        plain.write(&scene(), 0, &Controls::default(), &mut y);
        let (_, place) = layout.before().pop().unwrap();
        assert!(x.iter().zip(&place).all(|(v, p)| p.is_none_or(|p| *v == y[p])));
    }

    /// Worked out by hand for a simple scene.
    #[test]
    fn details_say_the_right_thing() {
        let layout = ObsLayout::new(1);
        let mut v = scene();
        v.ball_pos = Vec3A::new(0.0, 0.0, 17.0);
        v.ball_vel = Vec3A::ZERO;
        let mut me = CarView { pos: Vec3A::new(0.0, -3000.0, 17.0), vel: Vec3A::Y * 1500.0, on_ground: true, ..car(false, [0.0; 3], 0.0) };
        me.forward = Vec3A::Y;
        let them = CarView { pos: Vec3A::new(0.0, 1000.0, 342.0), vel: Vec3A::Y * -2250.0, forward: -Vec3A::Y, up: Vec3A::Z, demoed: true, ..me };
        v.cars = vec![me, CarView { orange: true, on_ground: false, ..them }];
        v.pads = [0.0; PADS];
        let mut x = vec![0.0; layout.padded()];
        layout.write(&v, 0, &Controls::default(), &mut x);
        let own = layout.parts().0;
        let d = &x[own - SELF_DETAILS..own];
        let near = |a: f32, b: f32| assert!((a - b).abs() < 1e-4, "{a} is not {b}");
        near(d[1], (5120.0f32.powi(2) + 303.0f32.powi(2)).sqrt() / 10240.0);
        let c = &d[4..][..CAR_DETAILS];
        near(c[0], 1500.0 / 2300.0);
        // Its right side while it looks up the field.
        same(&c[1..4], &[-1.0, 0.0, 0.0]);
        near(c[7], 0.6);
        near(c[10], 0.0);
        near(c[14], 0.5);
        near(c[15], 0.5);
        same(&c[16..19], &[3000.0 / 3016.0, 0.0, 0.0]);
        near(c[19], 0.0);
        same(&d[25..29], &[1.0, 1.0 - 3000.0 / 5120.0, 1.0 - 17.0 / 2044.0, 8120.0 / 10240.0]);
        let pads = &d[29..][..2 * PADS];
        // Pad 0 is behind us, pad 33 is behind the wreck.
        assert!(pads[1] > 0.9 && pads[0] < 0.25 && pads[67] > 0.0 && pads[66] > 1.2);
        let changes = &d[29 + 2 * PADS..];
        same(&changes[..6], &[0.1, -0.05, 0.01, -0.05, 0.1, 0.01]);
        near(changes[7], 80.0 / 900.0);
        assert_eq!(changes[12], 1.0);
        let e = &x[own + 1 + CAR + FLIPS + 9..][..OTHER_DETAILS];
        assert_eq!((e[10], e[20]), (1.0, 1.0));
        // One second of free fall from 325 up.
        near(e[19], 1.0 / (128.0 / 120.0));
        let away = (4000.0f32.powi(2) + 325.0f32.powi(2)).sqrt();
        near(e[24], away / 6000.0);
        near(e[28], 6120.0 / 10240.0);
        near(e[29], 2250.0 * 4000.0 / away / 3000.0);
        near(e[30], 3750.0 * 4000.0 / away / 2300.0);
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
