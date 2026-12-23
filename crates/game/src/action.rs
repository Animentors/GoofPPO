//! The 90-action table popularized by RLGym: 24 ground actions and 66 air actions.

use std::sync::LazyLock;

use crate::CarView;
pub use crate::physics::Controls;

pub const ACTIONS: usize = 90;
/// `u32` words holding one bit per action.
pub const MASK_WORDS: usize = 3;
pub type Mask = [u32; MASK_WORDS];

static TABLE: LazyLock<[Controls; ACTIONS]> = LazyLock::new(|| {
    let mut out = Vec::with_capacity(ACTIONS);
    let axis = [-1.0f32, 0.0, 1.0];
    // On the ground: throttle, steering, boost, powerslide. Boost implies full throttle.
    for throttle in axis {
        for steer in axis {
            for boost in [false, true] {
                for handbrake in [false, true] {
                    if boost && throttle != 1.0 {
                        continue;
                    }
                    out.push(Controls { throttle, steer, yaw: steer, boost, handbrake, ..Controls::DEFAULT });
                }
            }
        }
    }
    // In the air: every tilt, with jump and boost.
    for pitch in axis {
        for yaw in axis {
            for roll in axis {
                for jump in [false, true] {
                    for boost in [false, true] {
                        // Side dodges come from roll alone.
                        if jump && yaw != 0.0 {
                            continue;
                        }
                        // Already covered by the ground actions.
                        if pitch == 0.0 && roll == 0.0 && !jump {
                            continue;
                        }
                        // Holding powerslide through a dodge helps landings and wavedashes.
                        let handbrake = jump && (pitch != 0.0 || yaw != 0.0 || roll != 0.0);
                        let throttle = if boost { 1.0 } else { 0.0 };
                        out.push(Controls { throttle, steer: yaw, pitch, yaw, roll, jump, boost, handbrake });
                    }
                }
            }
        }
    }
    out.try_into().expect("the table has exactly 90 actions")
});

static USES_BOOST: LazyLock<Mask> = LazyLock::new(|| bits(|c| c.boost));
static USES_JUMP: LazyLock<Mask> = LazyLock::new(|| bits(|c| c.jump));

fn bits(test: impl Fn(&Controls) -> bool) -> Mask {
    let mut mask = [0; MASK_WORDS];
    for (i, c) in TABLE.iter().enumerate() {
        mask[i / 32] |= u32::from(test(c)) << (i % 32);
    }
    mask
}

const ALL: Mask = [u32::MAX, u32::MAX, (1 << (ACTIONS - 64)) - 1];

pub fn controls(action: usize) -> Controls {
    TABLE[action]
}

/// Actions worth choosing from. With `filter` on, boosting on an empty tank and jumping with
/// no jump left are removed, because they duplicate other actions. On its roof a car can always jump
/// to get back on its wheels.
pub fn mask(car: &CarView, filter: bool) -> Mask {
    let mut mask = ALL;
    if filter {
        let can_jump = car.can_jump || on_roof(car);
        for i in 0..MASK_WORDS {
            if car.boost < 0.5 {
                mask[i] &= !USES_BOOST[i];
            }
            if !can_jump {
                mask[i] &= !USES_JUMP[i];
            }
        }
    }
    mask
}

/// Lying on its roof or close to it, where a jump flips the car over even after it has used its flip.
pub fn on_roof(car: &CarView) -> bool {
    !car.on_ground && car.up.z < -0.2 && car.pos.z < 50.0
}

pub fn is_allowed(mask: &Mask, action: usize) -> bool {
    mask[action / 32] >> (action % 32) & 1 == 1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_is_complete_and_unique() {
        let mut seen: Vec<String> = TABLE.iter().map(|c| format!("{c:?}")).collect();
        seen.sort();
        seen.dedup();
        assert_eq!(seen.len(), ACTIONS);
    }

    #[test]
    fn filter_always_leaves_choices() {
        let empty = CarView::default();
        let m = mask(&empty, true);
        assert!((0..ACTIONS).filter(|&a| is_allowed(&m, a)).all(|a| !TABLE[a].boost && !TABLE[a].jump));
        assert!(m.iter().map(|w| w.count_ones()).sum::<u32>() >= 18);
        assert_eq!(mask(&empty, false).iter().map(|w| w.count_ones()).sum::<u32>(), ACTIONS as u32);
    }
}
