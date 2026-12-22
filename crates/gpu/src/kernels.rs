//! Every GPU kernel except matrix multiplication, which comes from `cubek-matmul`.
//!
//! `H` is the element type of activations and working weights: `f16` where the GPU has it,
//! `f32` otherwise. Arithmetic inside a kernel is always `f32`.
//!
//! Row kernels give each row of the batch to one plane (a SIMD group, 32 threads on NVIDIA),
//! which walks the row together and uses plane sums for anything that spans the row.

// Kernels cannot call `div_ceil`.
#![allow(clippy::manual_div_ceil)]

use cubecl::prelude::*;
use goofppo_model::Activation;

/// Same value as the CPU path.
const NORM_EPS: f32 = 1e-6;
const MASKED: f32 = -1e30;

/// Which row this plane owns.
#[cube]
fn plane_row() -> usize {
    CUBE_POS * (CUBE_DIM / PLANE_DIM) as usize + PLANE_POS as usize
}

/// Trips a plane needs to cover `n` items.
#[cube]
fn plane_trips(n: u32) -> u32 {
    (n + PLANE_DIM - 1) / PLANE_DIM
}

#[cube]
fn silu<N: Size>(a: Vector<f32, N>) -> Vector<f32, N> {
    a / (Vector::new(1.0) + (-a).exp())
}

#[cube]
fn silu_slope<N: Size>(a: Vector<f32, N>) -> Vector<f32, N> {
    let s = Vector::new(1.0) / (Vector::new(1.0) + (-a).exp());
    s * (Vector::new(1.0) + a * (Vector::new(1.0) - s))
}

/// Slope of the leaky side.
#[cube]
fn leak(#[comptime] act: Activation) -> f32 {
    if comptime!(act == Activation::LeakyRelu) { 0.01f32 } else { 0.0f32 }
}

/// Activation output for line `i` of a row starting at `base`.
#[cube]
fn activate<H: Float, N: Size>(z: &[Vector<H, N>], base: usize, i: usize, #[comptime] lines: u32, #[comptime] act: Activation) -> Vector<f32, N> {
    let a = Vector::<f32, N>::cast_from(z[base + i]);
    if comptime!(act == Activation::Swiglu) {
        silu(a) * Vector::<f32, N>::cast_from(z[base + i + lines as usize])
    } else if comptime!(act == Activation::Silu) {
        silu(a)
    } else {
        select_many(a.greater_than(&Vector::new(0.0)), a, a * Vector::new(leak(act)))
    }
}

#[cube]
fn line_sum<N: Size>(v: Vector<f32, N>) -> f32 {
    let mut s = 0.0f32;
    #[unroll]
    for k in 0..v.vector_size() {
        s += v.extract(k);
    }
    s
}

/// `y = act(z)`, then divided by its root mean square when `norm` is set.
#[cube(launch_unchecked)]
pub fn act_forward<H: Float, N: Size>(
    z: &[Vector<H, N>],
    y: &mut [Vector<H, N>],
    rows: u32,
    #[comptime] lines: u32,
    #[comptime] act: Activation,
    #[comptime] norm: bool,
    #[define(H)] _h: ElemType,
) {
    let row = plane_row();
    if row < rows as usize {
        let units = comptime!(lines as usize) * N::value();
        let z_base = row * comptime!(lines as usize * act.fan());
        let y_base = row * comptime!(lines as usize);
        let trips = plane_trips(lines);
        let mut scale = 1.0f32;
        if norm {
            let mut sq = 0.0f32;
            for t in 0..trips {
                let i = t * PLANE_DIM + UNIT_POS_PLANE;
                if i < lines {
                    let v = activate::<H, N>(z, z_base, i as usize, lines, act);
                    sq += line_sum(v * v);
                }
            }
            scale = 1.0 / (plane_sum(sq) / units as f32 + NORM_EPS).sqrt();
        }
        for t in 0..trips {
            let i = t * PLANE_DIM + UNIT_POS_PLANE;
            if i < lines {
                let v = activate::<H, N>(z, z_base, i as usize, lines, act);
                y[y_base + i as usize] = Vector::cast_from(v * Vector::new(scale));
            }
        }
    }
}

/// Gradient of [`act_forward`]: turns `dL/dy` into `dL/dz`. `dy2` is a second gradient to add
/// first, used where the policy and critic meet the shared layers.
#[cube(launch_unchecked)]
pub fn act_backward<H: Float, N: Size>(
    z: &[Vector<H, N>],
    dy: &[Vector<H, N>],
    dy2: &[Vector<H, N>],
    dz: &mut [Vector<H, N>],
    rows: u32,
    #[comptime] lines: u32,
    #[comptime] act: Activation,
    #[comptime] norm: bool,
    #[comptime] two: bool,
    #[define(H)] _h: ElemType,
) {
    let row = plane_row();
    if row < rows as usize {
        let units = comptime!(lines as usize) * N::value();
        let z_base = row * comptime!(lines as usize * act.fan());
        let y_base = row * comptime!(lines as usize);
        let trips = plane_trips(lines);
        let mut inv = 1.0f32;
        let mut pull = 0.0f32;
        if norm {
            let mut sq = 0.0f32;
            let mut dot = 0.0f32;
            for t in 0..trips {
                let i = t * PLANE_DIM + UNIT_POS_PLANE;
                if i < lines {
                    let v = activate::<H, N>(z, z_base, i as usize, lines, act);
                    sq += line_sum(v * v);
                    dot += line_sum(v * incoming::<H, N>(dy, dy2, y_base + i as usize, two));
                }
            }
            let mean = plane_sum(sq) / units as f32 + NORM_EPS;
            inv = 1.0 / mean.sqrt();
            pull = plane_sum(dot) / (units as f32 * mean);
        }
        for t in 0..trips {
            let i = t * PLANE_DIM + UNIT_POS_PLANE;
            if i < lines {
                let at = z_base + i as usize;
                let a = Vector::<f32, N>::cast_from(z[at]);
                let mut g = incoming::<H, N>(dy, dy2, y_base + i as usize, two);
                if norm {
                    let v = activate::<H, N>(z, z_base, i as usize, lines, act);
                    g = (g - v * Vector::new(pull)) * Vector::new(inv);
                }
                if comptime!(act == Activation::Swiglu) {
                    let b = Vector::<f32, N>::cast_from(z[at + lines as usize]);
                    dz[at] = Vector::cast_from(g * b * silu_slope(a));
                    dz[at + lines as usize] = Vector::cast_from(g * silu(a));
                } else if comptime!(act == Activation::Silu) {
                    dz[at] = Vector::cast_from(g * silu_slope(a));
                } else {
                    dz[at] = Vector::cast_from(select_many(a.greater_than(&Vector::new(0.0)), g, g * Vector::new(leak(act))));
                }
            }
        }
    }
}

#[cube]
fn incoming<H: Float, N: Size>(dy: &[Vector<H, N>], dy2: &[Vector<H, N>], at: usize, #[comptime] two: bool) -> Vector<f32, N> {
    let g = Vector::<f32, N>::cast_from(dy[at]);
    if two { g + Vector::<f32, N>::cast_from(dy2[at]) } else { g }
}

/// Copy rows `index[i]` of `src` to consecutive rows of `dst`.
#[cube(launch_unchecked)]
pub fn gather<H: Float, N: Size>(src: &[Vector<H, N>], index: &[u32], dst: &mut [Vector<H, N>], count: u32, #[comptime] lines: u32, #[define(H)] _h: ElemType) {
    let row = ABSOLUTE_POS / comptime!(lines as usize);
    if row < count as usize {
        let col = ABSOLUTE_POS % comptime!(lines as usize);
        dst[ABSOLUTE_POS] = src[index[row] as usize * comptime!(lines as usize) + col];
    }
}

/// Copy row `index[2i]` to row `index[2i + 1]` inside one buffer.
#[cube(launch_unchecked)]
pub fn move_rows<E: Numeric, N: Size>(data: &mut [Vector<E, N>], index: &[u32], count: u32, #[comptime] lines: u32, #[define(E)] _e: ElemType) {
    let row = ABSOLUTE_POS / comptime!(lines as usize);
    if row < count as usize {
        let col = ABSOLUTE_POS % comptime!(lines as usize);
        data[index[row * 2 + 1] as usize * comptime!(lines as usize) + col] = data[index[row * 2] as usize * comptime!(lines as usize) + col];
    }
}

/// PCG hash: one well-mixed 32-bit value per input.
#[cube]
fn hash(x: u32) -> u32 {
    let s = x * 747796405 + 2891336453;
    let w = ((s >> ((s >> 28) + 4)) ^ s) * 277803737;
    (w >> 22) ^ w
}

#[cube]
fn allowed(mask: &[u32], base: usize, action: u32) -> bool {
    (mask[base + (action / 32) as usize] >> (action % 32)) & 1 == 1
}

/// Copy observations into the sample store, starting at row `turn[1]`.
#[cube(launch_unchecked)]
pub fn store_obs<H: Float, N: Size>(from: &[Vector<H, N>], store: &mut [Vector<H, N>], turn: &[u32], lines: u32, #[define(H)] _h: ElemType) {
    if ABSOLUTE_POS < from.len() {
        store[(turn[1] * lines) as usize + ABSOLUTE_POS] = from[ABSOLUTE_POS];
    }
}

/// Sample one action per row. Writes the action and the bits of its log-probability.
/// `mask` holds four words per row, allowed actions in the first three. `turn` starts with the seed.
#[cube(launch_unchecked)]
pub fn sample(logits: &[f32], mask: &[u32], out: &mut [u32], turn: &[u32], rows: u32, #[comptime] actions: u32, #[comptime] cols: u32, #[comptime] greedy: bool) {
    let row = plane_row();
    if row < rows as usize {
        let base = row * comptime!(cols as usize);
        let trips = plane_trips(actions);
        let mut top = f32::new(MASKED);
        let mut best = f32::new(MASKED);
        let mut pick = 0u32;
        let row_key = hash(row as u32 ^ turn[0]);
        for t in 0..trips {
            let i = t * PLANE_DIM + UNIT_POS_PLANE;
            if i < actions && allowed(mask, row * 4, i) {
                let l = logits[base + i as usize];
                top = max(top, l);
                let mut score = l;
                if !greedy {
                    let u = (f32::cast_from(hash(row_key + i) >> 9) + 0.5) / 8388608.0;
                    score = l - (-(u.ln())).ln();
                }
                if score > best {
                    best = score;
                    pick = i;
                }
            }
        }
        let top = plane_max(top);
        let mut sum = 0.0f32;
        for t in 0..trips {
            let i = t * PLANE_DIM + UNIT_POS_PLANE;
            if i < actions && allowed(mask, row * 4, i) {
                sum += (logits[base + i as usize] - top).exp();
            }
        }
        let log_sum = plane_sum(sum).ln() + top;
        let winner = plane_max(best);
        // Ties go to the highest action so exactly one thread writes.
        let mut mine = 0u32;
        if best == winner && best > f32::new(MASKED) {
            mine = pick + 1;
        }
        let chosen = plane_max(mine);
        if mine == chosen && chosen > 0 {
            out[row * 2] = pick;
            out[row * 2 + 1] = u32::reinterpret(logits[base + pick as usize] - log_sum);
        }
    }
}

/// Copy the predicted return of each row to `out`, from row `first` on.
#[cube(launch_unchecked)]
pub fn read_value(raw: &[f32], out: &mut [f32], first: u32, rows: u32, #[comptime] cols: u32) {
    let row = plane_row();
    if row < rows as usize && UNIT_POS_PLANE == 0 {
        out[first as usize + row] = raw[row * comptime!(cols as usize)];
    }
}

/// Log-probability of the stored action in each row, from row `first` of the store on.
#[cube(launch_unchecked)]
pub fn read_logp(logits: &[f32], ints: &[u32], out: &mut [f32], first: u32, rows: u32, #[comptime] actions: u32, #[comptime] cols: u32) {
    let row = plane_row();
    if row < rows as usize {
        let at = first as usize + row;
        let sample = at * 4;
        let base = row * comptime!(cols as usize);
        let trips = plane_trips(actions);
        let mut top = f32::new(MASKED);
        for t in 0..trips {
            let i = t * PLANE_DIM + UNIT_POS_PLANE;
            if i < actions && allowed(ints, sample + 1, i) {
                top = max(top, logits[base + i as usize]);
            }
        }
        let top = plane_max(top);
        let mut sum = 0.0f32;
        for t in 0..trips {
            let i = t * PLANE_DIM + UNIT_POS_PLANE;
            if i < actions && allowed(ints, sample + 1, i) {
                sum += (logits[base + i as usize] - top).exp();
            }
        }
        let log_sum = plane_sum(sum).ln() + top;
        if UNIT_POS_PLANE == 0 {
            out[at] = logits[base + ints[sample] as usize] - log_sum;
        }
    }
}

/// Numbers the loss needs that can change between updates.
#[derive(CubeType, CubeLaunch, Clone, Copy)]
pub struct LossScalars {
    pub clip: f32,
    pub entropy: f32,
    pub value: f32,
    pub sil_policy: f32,
    pub sil_value: f32,
    /// Gradients are multiplied by this so small ones survive `f16`. The optimizer divides it out.
    pub scale: f32,
}

pub const STATS: usize = 8;

/// Loss and its gradient with respect to both network outputs, one row per sample.
///
/// `ints` holds `[action, mask0, mask1, mask2]` and `floats` holds
/// `[old log-prob, advantage, return, weight]` per stored sample. A negative weight marks a
/// self-imitation sample. `stats` receives
/// `[kl, clipped, entropy, value error², ratio, sil gain, ppo rows, sil rows]`.
#[cube(launch_unchecked)]
pub fn loss<H: Float>(
    logits: &[f32],
    raw_value: &[f32],
    index: &[u32],
    ints: &[u32],
    floats: &[f32],
    d_logits: &mut [H],
    d_value: &mut [H],
    stats: &mut [f32],
    rows: u32,
    s: &LossScalars,
    #[comptime] actions: u32,
    #[comptime] cols: u32,
    #[comptime] value_cols: u32,
    #[define(H)] _h: ElemType,
) {
    let row = plane_row();
    if row < rows as usize {
        let sample = index[row] as usize * 4;
        let action = ints[sample];
        let old_logp = floats[sample];
        let advantage = floats[sample + 1];
        let target = floats[sample + 2];
        let weight = floats[sample + 3];
        let is_sil = weight < 0.0;
        let scale = s.scale * weight.abs();

        // Critic.
        let vbase = row * comptime!(value_cols as usize);
        let vtrips = plane_trips(value_cols);
        let value = raw_value[vbase];
        let error = value - target;
        let gain = max(-error, 0.0);
        let mut value_weight = s.value;
        if is_sil {
            // Self-imitation only learns from returns that beat the prediction.
            value_weight = 0.0;
            if gain > 0.0 {
                value_weight = s.sil_value;
            }
        }
        for t in 0..vtrips {
            let i = t * PLANE_DIM + UNIT_POS_PLANE;
            if i < value_cols {
                let mut g = 0.0f32;
                if i == 0 {
                    g = clamp(error, -10.0, 10.0);
                }
                d_value[vbase + i as usize] = H::cast_from(g * value_weight * scale);
            }
        }

        // Policy.
        let base = row * comptime!(cols as usize);
        let trips = plane_trips(cols);
        let mut top = f32::new(MASKED);
        for t in 0..trips {
            let i = t * PLANE_DIM + UNIT_POS_PLANE;
            if i < actions && allowed(ints, sample + 1, i) {
                top = max(top, logits[base + i as usize]);
            }
        }
        let top = plane_max(top);
        let mut sum = 0.0f32;
        for t in 0..trips {
            let i = t * PLANE_DIM + UNIT_POS_PLANE;
            if i < actions && allowed(ints, sample + 1, i) {
                sum += (logits[base + i as usize] - top).exp();
            }
        }
        let log_sum = plane_sum(sum).ln() + top;
        let mut entropy = 0.0f32;
        let mut choices = 0.0f32;
        for t in 0..trips {
            let i = t * PLANE_DIM + UNIT_POS_PLANE;
            if i < actions && allowed(ints, sample + 1, i) {
                let logp = logits[base + i as usize] - log_sum;
                entropy -= logp.exp() * logp;
                choices += 1.0;
            }
        }
        let entropy = plane_sum(entropy);
        let choices = plane_sum(choices);
        let logp = logits[base + action as usize] - log_sum;
        let log_ratio = clamp(logp - old_logp, -20.0, 20.0);
        let ratio = log_ratio.exp();
        let mut pull = 0.0f32;
        let mut entropy_weight = s.entropy;
        let mut clipped = 0.0f32;
        if is_sil {
            pull = -s.sil_policy * gain;
            entropy_weight = 0.0;
        } else {
            let past_edge = (advantage >= 0.0 && ratio > 1.0 + s.clip) || (advantage < 0.0 && ratio < 1.0 - s.clip);
            if past_edge {
                clipped = 1.0;
            } else {
                pull = -advantage * ratio;
            }
        }
        for t in 0..trips {
            let i = t * PLANE_DIM + UNIT_POS_PLANE;
            if i < cols {
                let mut g = 0.0f32;
                if i < actions && allowed(ints, sample + 1, i) {
                    let lp = logits[base + i as usize] - log_sum;
                    let p = lp.exp();
                    g = entropy_weight * p * (lp + entropy) - pull * p;
                    if i == action {
                        g += pull;
                    }
                }
                d_logits[base + i as usize] = H::cast_from(g * scale);
            }
        }

        if UNIT_POS_PLANE == 0 {
            let at = row * comptime!(STATS);
            let mut ppo = 1.0f32;
            if is_sil {
                ppo = 0.0;
            }
            stats[at] = ppo * (ratio - 1.0 - log_ratio);
            stats[at + 1] = ppo * clipped;
            stats[at + 2] = ppo * entropy / max(choices.ln(), 0.01);
            stats[at + 3] = ppo * error * error;
            stats[at + 4] = ppo * ratio;
            stats[at + 5] = (1.0 - ppo) * gain;
            stats[at + 6] = ppo;
            stats[at + 7] = 1.0 - ppo;
        }
    }
}

/// Add up each column of the per-row statistics.
#[cube(launch_unchecked)]
pub fn sum_stats(stats: &[f32], out: &mut [f32], rows: u32, slot: u32) {
    let mut shared = Shared::<[f32]>::new_slice(256usize * STATS);
    let mut acc = Array::<f32>::new(STATS);
    #[unroll]
    for k in 0..STATS {
        acc[k] = 0.0;
    }
    let trips = (rows + CUBE_DIM - 1) / CUBE_DIM;
    for t in 0..trips {
        let row = t * CUBE_DIM + UNIT_POS;
        if row < rows {
            #[unroll]
            for k in 0..STATS {
                acc[k] += stats[row as usize * STATS + k];
            }
        }
    }
    #[unroll]
    for k in 0..STATS {
        shared[UNIT_POS as usize * STATS + k] = acc[k];
    }
    sync_cube();
    if UNIT_POS < comptime!(STATS as u32) {
        let mut total = 0.0f32;
        for u in 0..CUBE_DIM {
            total += shared[u as usize * STATS + UNIT_POS as usize];
        }
        out[slot as usize * STATS + UNIT_POS as usize] = total;
    }
}

#[cube(launch_unchecked)]
pub fn copy<H: Float, N: Size>(from: &[Vector<H, N>], to: &mut [Vector<H, N>], #[define(H)] _h: ElemType) {
    if ABSOLUTE_POS < to.len() {
        to[ABSOLUTE_POS] = from[ABSOLUTE_POS];
    }
}

/// Sum the `count` matrices that lie one after the other in `parts`, on top of what `out` holds
/// if `keep` is set.
#[cube(launch_unchecked)]
pub fn add_parts<N: Size>(parts: &[Vector<f32, N>], out: &mut [Vector<f32, N>], #[comptime] count: u32, #[comptime] keep: bool) {
    let lines = out.len();
    if ABSOLUTE_POS < lines {
        let mut total = parts[ABSOLUTE_POS];
        #[unroll]
        for i in 1..count {
            total += parts[i as usize * lines + ABSOLUTE_POS];
        }
        if keep {
            total += out[ABSOLUTE_POS];
        }
        out[ABSOLUTE_POS] = total;
    }
}

/// Sum of squares of each matrix in a group, one workgroup per matrix.
#[cube(launch_unchecked)]
pub fn sum_squares<N: Size>(data: &[Vector<f32, N>], out: &mut [f32], first: u32, #[comptime] lines: u32) {
    let mut shared = Shared::<[f32]>::new_slice(256usize);
    let base = CUBE_POS * comptime!(lines as usize);
    let trips = (lines + CUBE_DIM - 1) / CUBE_DIM;
    let mut acc = 0.0f32;
    for t in 0..trips {
        let i = t * CUBE_DIM + UNIT_POS;
        if i < lines {
            let v = data[base + i as usize];
            acc += line_sum(v * v);
        }
    }
    shared[UNIT_POS as usize] = acc;
    sync_cube();
    if UNIT_POS == 0 {
        let mut total = 0.0f32;
        for u in 0..CUBE_DIM {
            total += shared[u as usize];
        }
        out[first as usize + CUBE_POS] = total;
    }
}

/// Turn the squared norms into one gradient multiplier: the averaging factor times the clip.
/// Also adds the total norm to `norm_log` so it can be reported.
#[cube(launch_unchecked)]
pub fn clip_factor(squares: &[f32], out: &mut [f32], norm_log: &mut [f32], count: u32, average: f32, max_norm: f32) {
    if UNIT_POS == 0 {
        let mut total = 0.0f32;
        for i in 0..count {
            total += squares[i as usize];
        }
        let norm = total.sqrt() * average;
        out[0] = average * min(1.0, max_norm / (norm + 1e-8));
        norm_log[0] += norm;
    }
}

/// AdamW. `fast` is the working copy the matrix multiplies read.
#[cube(launch_unchecked)]
pub fn adamw<H: Float, N: Size>(
    w: &mut [Vector<f32, N>],
    fast: &mut [Vector<H, N>],
    m: &mut [Vector<f32, N>],
    v: &mut [Vector<f32, N>],
    g: &[Vector<f32, N>],
    factor: &[f32],
    lr: f32,
    decay: f32,
    beta1: f32,
    beta2: f32,
    fix1: f32,
    fix2: f32,
    #[define(H)] _h: ElemType,
) {
    if ABSOLUTE_POS < w.len() {
        let g = g[ABSOLUTE_POS] * Vector::new(factor[0]);
        let m1 = m[ABSOLUTE_POS] * Vector::new(beta1) + g * Vector::new(1.0 - beta1);
        let v1 = v[ABSOLUTE_POS] * Vector::new(beta2) + g * g * Vector::new(1.0 - beta2);
        m[ABSOLUTE_POS] = m1;
        v[ABSOLUTE_POS] = v1;
        let step = m1 * Vector::new(fix1) / ((v1 * Vector::new(fix2)).sqrt() + Vector::new(1e-8));
        let new = w[ABSOLUTE_POS] * Vector::new(1.0 - lr * decay) - step * Vector::new(lr);
        w[ABSOLUTE_POS] = new;
        fast[ABSOLUTE_POS] = Vector::cast_from(new);
    }
}

/// Muon, part 1: update the momentum and write the Nesterov direction.
#[cube(launch_unchecked)]
pub fn muon_momentum<N: Size>(m: &mut [Vector<f32, N>], g: &[Vector<f32, N>], dir: &mut [Vector<f32, N>], factor: &[f32], beta: f32) {
    if ABSOLUTE_POS < m.len() {
        let g = g[ABSOLUTE_POS] * Vector::new(factor[0]);
        let m1 = m[ABSOLUTE_POS] * Vector::new(beta) + g;
        m[ABSOLUTE_POS] = m1;
        dir[ABSOLUTE_POS] = g + m1 * Vector::new(beta);
    }
}

/// Muon, part 2: scale each direction to unit norm in the working precision.
#[cube(launch_unchecked)]
pub fn muon_normalize<H: Float, N: Size>(dir: &[Vector<f32, N>], squares: &[f32], x: &mut [Vector<H, N>], #[comptime] lines: u32, #[define(H)] _h: ElemType) {
    if ABSOLUTE_POS < dir.len() {
        let norm = squares[ABSOLUTE_POS / comptime!(lines as usize)].sqrt() + 1e-20;
        x[ABSOLUTE_POS] = Vector::cast_from(dir[ABSOLUTE_POS] / Vector::new(norm));
    }
}

/// Muon, part 3: `p = a I + b G + c G²` for square matrices of side `n`.
#[cube(launch_unchecked)]
pub fn muon_polynomial<H: Float>(gram: &[H], gram2: &[H], p: &mut [H], a: f32, b: f32, c: f32, #[comptime] n: u32, #[define(H)] _h: ElemType) {
    if ABSOLUTE_POS < gram.len() {
        let at = (ABSOLUTE_POS % comptime!((n * n) as usize)) as u32;
        let mut v = b * f32::cast_from(gram[ABSOLUTE_POS]) + c * f32::cast_from(gram2[ABSOLUTE_POS]);
        if at / n == at % n {
            v += a;
        }
        p[ABSOLUTE_POS] = H::cast_from(v);
    }
}

/// Muon, part 4: step along the orthogonalized direction.
#[cube(launch_unchecked)]
pub fn muon_apply<H: Float, N: Size>(w: &mut [Vector<f32, N>], fast: &mut [Vector<H, N>], x: &[Vector<H, N>], lr: f32, shrink: f32, #[define(H)] _h: ElemType) {
    if ABSOLUTE_POS < w.len() {
        let new = w[ABSOLUTE_POS] * Vector::new(shrink) - Vector::<f32, N>::cast_from(x[ABSOLUTE_POS]) * Vector::new(lr);
        w[ABSOLUTE_POS] = new;
        fast[ABSOLUTE_POS] = Vector::cast_from(new);
    }
}

/// `avg += (w - avg) * rate`
#[cube(launch_unchecked)]
pub fn ema<N: Size>(avg: &mut [Vector<f32, N>], w: &[Vector<f32, N>], rate: f32) {
    if ABSOLUTE_POS < w.len() {
        let a = avg[ABSOLUTE_POS];
        avg[ABSOLUTE_POS] = a + (w[ABSOLUTE_POS] - a) * Vector::new(rate);
    }
}
