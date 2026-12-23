//! Keeps count of how goals are scored, for `rewards.repeat_loss`.

use std::collections::BTreeMap;

use goofppo_game::{env::GameStats, judge::{PATHS, SETUPS, TOUCHES}};
use serde::{Deserialize, Serialize};

use crate::metrics::Row;

/// Share of the old counts that is kept per update.
const KEEP: f32 = 0.97;

/// In the order of the lists in [`goofppo_game::judge`].
const TOUCH_ROWS: [&str; 8] = [
    "goals/touch_ground_hit", "goals/touch_low_jump", "goals/touch_low_flip", "goals/touch_wall_hit", "goals/touch_aerial", "goals/touch_air_flip", "goals/touch_flip_reset", "goals/touch_pinch",
];
const PATH_ROWS: [&str; 6] = ["goals/path_straight", "goals/path_floor_bounce", "goals/path_lob", "goals/path_side_wall", "goals/path_backboard", "goals/path_ceiling"];
const SETUP_ROWS: [&str; 7] = [
    "goals/setup_first_touch", "goals/setup_follow_up", "goals/setup_dribble", "goals/setup_steal", "goals/setup_double_tap", "goals/setup_off_a_demo", "goals/setup_from_kickoff",
];

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Variety {
    goals: f32,
    fresh: f32,
    unclaimed: f32,
    kinds: [[f32; PATHS.len()]; TOUCHES.len()],
    setups: [f32; SETUPS.len()],
    /// Kinds of goals seen so far, and the step they first came up at.
    seen: BTreeMap<String, u64>,
}

impl Variety {
    /// Count the goals of one update. Returns the kinds that were never seen before.
    pub fn add(&mut self, stats: &GameStats, step: u64) -> Vec<String> {
        let mix = |old: &mut f32, new: f32| *old = *old * KEEP + new;
        mix(&mut self.goals, stats.goals);
        mix(&mut self.fresh, stats.fresh);
        mix(&mut self.unclaimed, stats.unclaimed);
        self.setups.iter_mut().zip(stats.setups).for_each(|(a, b)| mix(a, b));
        let mut new = Vec::new();
        for (t, (row, counts)) in self.kinds.iter_mut().zip(stats.kinds).enumerate() {
            for (p, (a, b)) in row.iter_mut().zip(counts).enumerate() {
                mix(a, b);
                let name = format!("{}, {}", TOUCHES[t], PATHS[p]);
                if b > 0.0 && !self.seen.contains_key(&name) {
                    self.seen.insert(name.clone(), step);
                    new.push(name);
                }
            }
        }
        new
    }

    /// What the average goal keeps of its pay when repeats lose `loss` of it.
    pub fn average_worth(&self, loss: f32) -> f32 {
        // A few imagined goals keep the first real ones from swinging it.
        let fresh = (self.fresh + 10.0) / (self.goals + 10.0);
        (1.0 - loss * (1.0 - fresh)).max(0.3)
    }

    /// As many kinds, all equally common, would be just as varied.
    fn kinds(&self) -> f32 {
        let all = self.kinds.iter().flatten();
        let total: f32 = all.clone().sum();
        (-all.filter(|n| **n > 0.0).map(|n| n / total * (n / total).ln()).sum::<f32>()).exp()
    }

    pub fn report(&self, row: &mut Row) {
        let share = |n: f32| f64::from(n / self.goals.max(1e-6));
        row.push(("goals/kinds", f64::from(self.kinds())));
        row.push(("goals/freshness", share(self.fresh)));
        row.extend(TOUCH_ROWS.iter().zip(&self.kinds).map(|(name, paths)| (*name, share(paths.iter().sum()))));
        row.extend(PATH_ROWS.iter().enumerate().map(|(p, name)| (*name, share(self.kinds.iter().map(|t| t[p]).sum()))));
        row.extend(SETUP_ROWS.iter().zip(self.setups).map(|(name, n)| (*name, share(n))));
        row.push(("goals/given_away", share(self.unclaimed)));
        row.push(("goals/kinds_ever", self.seen.len() as f64));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_kinds() {
        let mut stats = GameStats { goals: 4.0, fresh: 2.0, ..GameStats::default() };
        stats.kinds[2][0] = 2.0;
        stats.kinds[5][4] = 2.0;
        let mut v = Variety::default();
        assert_eq!(v.average_worth(0.9), 1.0);
        assert_eq!(v.add(&stats, 7), ["low flip, straight", "air flip, backboard"]);
        assert!(v.add(&stats, 8).is_empty() && (v.kinds() - 2.0).abs() < 1e-4);
        assert!((0.3..1.0).contains(&v.average_worth(0.9)) && v.average_worth(0.0) == 1.0);
        let back: Variety = serde_json::from_str(&serde_json::to_string(&v).unwrap()).unwrap();
        assert_eq!((back.seen, back.goals), (v.seen, v.goals));
    }

    #[test]
    fn rows_match_the_stamps() {
        let same = |rows: &[&str], names: &[&str]| rows.iter().zip(names).all(|(r, n)| r.ends_with(&n.replace([' ', '-'], "_")));
        assert!(same(&TOUCH_ROWS, &TOUCHES) && same(&PATH_ROWS, &PATHS) && same(&SETUP_ROWS, &SETUPS));
    }
}
