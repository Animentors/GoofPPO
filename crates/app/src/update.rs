//! Turns raw experience into training samples: advantages and self-imitation.

use fastrand::Rng;

use crate::{
    collector::{Fate, Move},
    config::{PpoConfig, SilConfig},
};

/// Rows per block. Index lists are cut to multiples of this for the GPU.
pub const ALIGN: usize = 64;

/// Running size of the returns, so the critic always learns numbers near 1.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct ReturnScale {
    var: f64,
    weight: f64,
}

impl Default for ReturnScale {
    fn default() -> Self {
        Self { var: 0.0, weight: 0.0 }
    }
}

impl ReturnScale {
    pub fn get(&self) -> f32 {
        if self.weight == 0.0 { 1.0 } else { (self.var / self.weight).sqrt().max(1e-3) as f32 }
    }
    pub fn add(&mut self, returns: &[f32]) {
        const KEEP: f64 = 0.99;
        // Around zero, not the mean: the critic's output is divided by this but never shifted.
        let square = returns.iter().map(|r| (*r as f64).powi(2)).sum::<f64>() / returns.len().max(1) as f64;
        self.var = KEEP * self.var + (1.0 - KEEP) * square;
        self.weight = KEEP * self.weight + (1.0 - KEEP);
    }
}

pub struct Targets {
    pub advantages: Vec<f32>,
    /// What the critic should have said, in reward units.
    pub returns: Vec<f32>,
}

/// Generalized advantage estimation. `values` covers the moves, one more row per player, and
/// then the final looks of timed-out games, all in reward units.
pub fn advantages(moves: &[Move], values: &[f32], players: usize, gamma: f32, lambda: f32) -> Targets {
    let mut out = Targets { advantages: vec![0.0; moves.len()], returns: vec![0.0; moves.len()] };
    let mut carry = vec![0.0f32; players];
    for (i, m) in moves.iter().enumerate().rev() {
        let player = i % players;
        let (next, keep) = match m.fate {
            Fate::Playing => (values[i + players], 1.0),
            Fate::Goal { .. } => (0.0, 0.0),
            Fate::Timeout(row) => (values[row as usize], 0.0),
        };
        let delta = m.reward + gamma * next - values[i];
        carry[player] = delta + gamma * lambda * keep * carry[player];
        out.advantages[i] = carry[player];
        out.returns[i] = carry[player] + values[i];
    }
    out
}

/// How much a move counts, given its log-probability when it was played and now. Moves the bot
/// would hardly make any more say little about what it does now.
pub fn relevance(then: f32, now: f32) -> f32 {
    (now - then).exp().min(2.0)
}

pub fn normalize(x: &mut [f32]) {
    let n = x.len().max(1) as f64;
    let mean = x.iter().map(|v| *v as f64).sum::<f64>() / n;
    let std = (x.iter().map(|v| (*v as f64 - mean).powi(2)).sum::<f64>() / n).sqrt().max(1e-6);
    x.iter_mut().for_each(|v| *v = ((*v as f64 - mean) / std) as f32);
}

/// Rows of good moves that led to a goal, with the discounted reward they earned.
pub fn imitation_candidates(moves: &[Move], values: &[f32], players: usize, gamma: f32, max_moves: usize) -> Vec<(u32, f32)> {
    let mut out = Vec::new();
    for player in 0..players {
        let mut run: Option<(f32, usize)> = None;
        for i in (player..moves.len()).step_by(players).rev() {
            match moves[i].fate {
                Fate::Goal { ours: true } => run = Some((0.0, 0)),
                Fate::Goal { ours: false } | Fate::Timeout(_) => run = None,
                Fate::Playing => {}
            }
            let Some((ret, n)) = &mut run else { continue };
            *ret = moves[i].reward + gamma * *ret;
            *n += 1;
            if *n > max_moves {
                run = None;
            } else if *ret > values[i] {
                out.push((i as u32, *ret));
            }
        }
    }
    out
}

/// Where replayed moves live in the sample store.
#[derive(Clone, Debug)]
pub struct Replay {
    start: usize,
    room: usize,
    pub len: usize,
    next: usize,
}

impl Replay {
    pub fn new(start: usize, cfg: &SilConfig) -> Self {
        Self { start, room: if cfg.enabled { cfg.replay } else { 0 }, len: 0, next: 0 }
    }
    /// Claim rows for up to `rows.len()` new entries, overwriting the oldest.
    pub fn add(&mut self, rows: &[u32]) -> Vec<[u32; 2]> {
        rows.iter()
            .take(self.room)
            .map(|&from| {
                let to = (self.start + self.next) as u32;
                self.next = (self.next + 1) % self.room;
                self.len = (self.len + 1).min(self.room);
                [from, to]
            })
            .collect()
    }
    pub fn draw(&self, rng: &mut Rng) -> u32 {
        (self.start + rng.usize(..self.len)) as u32
    }
}

/// Shuffle `rows` once per epoch and cut them into minibatches, adding replayed moves to each.
pub fn schedule(mut rows: Vec<u32>, ppo: &PpoConfig, replay: Option<(&Replay, usize)>, rng: &mut Rng) -> Vec<u32> {
    let mut out = Vec::new();
    for _ in 0..ppo.epochs {
        rng.shuffle(&mut rows);
        for chunk in rows.chunks_exact(ppo.minibatch) {
            out.extend_from_slice(chunk);
            if let Some((replay, n)) = replay {
                out.extend((0..n).map(|_| replay.draw(rng)));
            }
        }
    }
    out
}

/// Holds the policy's entropy at a target by scaling the entropy bonus.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EntropySteer {
    /// Multiplies the bonus.
    pub scale: f32,
    /// Slowly learned part of the scale, as a logarithm: what it takes to stay on target.
    drift: f32,
}

impl Default for EntropySteer {
    fn default() -> Self {
        Self { scale: 1.0, drift: 0.0 }
    }
}

impl EntropySteer {
    /// The scale stays within this factor either way.
    const RANGE: f32 = 10.0;

    pub fn update(&mut self, target: f32, entropy: f32) {
        if target <= 0.0 {
            *self = Self::default();
            return;
        }
        let limit = Self::RANGE.ln();
        let miss = target - entropy;
        // The direct part answers at once and keeps the slow part from swinging back and forth.
        let wanted = self.drift + 10.0 * miss;
        // At the limit there is nothing to learn from missing further.
        if wanted.abs() < limit || wanted * miss < 0.0 {
            self.drift = (self.drift + 0.1 * miss).clamp(-limit, limit);
        }
        self.scale = (self.drift + 10.0 * miss).clamp(-limit, limit).exp();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mv(reward: f32, fate: Fate) -> Move {
        Move { ints: [0; 4], logp: 0.0, reward, fate }
    }

    #[test]
    fn advantages_match_a_hand_calculation() {
        use Fate::*;
        // One player: play, score, play, time out, play.
        let moves = [mv(1.0, Playing), mv(5.0, Goal { ours: true }), mv(0.0, Playing), mv(2.0, Timeout(6)), mv(1.0, Playing)];
        let values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 10.0];
        let t = advantages(&moves, &values, 1, 0.5, 0.5);
        let d = [1.0 + 1.0 - 1.0, 5.0 - 2.0, 0.0 + 2.0 - 3.0, 2.0 + 5.0 - 4.0, 1.0 + 3.0 - 5.0];
        assert_eq!(t.advantages, [d[0] + 0.25 * d[1], d[1], d[2] + 0.25 * d[3], d[3], d[4]]);
        assert_eq!(t.returns[1], 5.0);
    }

    #[test]
    fn imitation_keeps_only_the_way_to_our_goals() {
        use Fate::*;
        let goal = |ours| Goal { ours };
        // Two players side by side. The first scores on its third move.
        let moves = [
            mv(0.0, goal(false)), mv(0.0, Playing),
            mv(0.0, Playing), mv(0.0, Playing),
            mv(8.0, goal(true)), mv(-8.0, goal(false)),
            mv(1.0, Playing), mv(1.0, Playing),
        ];
        let mut got = imitation_candidates(&moves, &[0.0; 8], 2, 0.5, 10);
        got.sort_by_key(|g| g.0);
        assert_eq!(got, [(2, 4.0), (4, 8.0)]);
        assert_eq!(imitation_candidates(&moves, &[5.0; 8], 2, 0.5, 10), [(4, 8.0)]);
        assert_eq!(imitation_candidates(&moves, &[0.0; 8], 2, 0.5, 1), [(4, 8.0)]);
    }

    #[test]
    fn relevance_follows_the_change() {
        assert_eq!(relevance(-1.5, -1.5), 1.0);
        assert!((relevance(-1.0, -1.0 + 0.5f32.ln()) - 0.5).abs() < 1e-6);
        assert_eq!(relevance(-9.0, -1.0), 2.0);
    }

    #[test]
    fn replay_wraps_around() {
        let mut r = Replay::new(100, &SilConfig { enabled: true, replay: 3, ..Default::default() });
        assert_eq!(r.add(&[7, 8]), [[7, 100], [8, 101]]);
        assert_eq!(r.add(&[9, 10]), [[9, 102], [10, 100]]);
        assert_eq!(r.len, 3);
    }

    /// A made-up policy that slowly settles where the bonus pushes it.
    #[test]
    fn entropy_reaches_its_target_and_stays() {
        for lag in [30.0, 100.0, 300.0] {
            let (mut steer, mut entropy) = (EntropySteer::default(), 0.95f32);
            for (target, updates) in [(0.6, 6000), (0.35, 6000), (0.5, 6000)] {
                for i in 0..updates {
                    steer.update(target, entropy);
                    let settles = (0.6 + 0.3 * steer.scale.ln()).clamp(0.0, 1.0);
                    entropy += (settles - entropy) / lag;
                    assert!(entropy > 0.3, "fell to {entropy} with lag {lag}");
                    assert!(i < 4000 || (entropy - target).abs() < 0.01, "{entropy} is not {target} with lag {lag}");
                }
            }
        }
        let mut steer = EntropySteer { scale: 3.0, drift: 1.0 };
        steer.update(0.0, 0.5);
        assert_eq!(steer, EntropySteer::default());
    }
}
