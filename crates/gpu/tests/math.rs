//! Checks the handwritten GPU math against slow, simple CPU versions.
//! These need a GPU. On a machine without one they are skipped.

use goofppo_gpu::{Gpu, Learner, LossConfig, OptimConfig, OptimKind, Players, Sizes, Table, WeightSet};
use goofppo_model::{Activation, CpuNet, Head, ModelConfig, NetSpec, Weights};
use half::f16;

const ACTIONS: usize = 90;
const OBS: usize = 32;
const ROWS: usize = 64;
const LOSS: LossConfig = LossConfig { learning_rate: 1e-3, clip: 0.2, entropy: 0.05, value: 0.7, sil_policy: 0.4, sil_value: 0.3 };

fn gpu() -> Option<Gpu> {
    Gpu::open(None).ok()
}

struct Data {
    obs: Vec<Vec<f32>>,
    ints: Vec<[u32; 4]>,
    floats: Vec<[f32; 4]>,
}

fn data(rng: &mut fastrand::Rng) -> Data {
    let mut d = Data { obs: vec![], ints: vec![], floats: vec![] };
    for i in 0..ROWS {
        d.obs.push((0..OBS).map(|j| if j == 0 { 1.0 } else { f16::from_f32(rng.f32() * 2.0 - 1.0).to_f32() }).collect());
        let action = rng.u32(..ACTIONS as u32);
        let mut mask = [rng.u32(..), rng.u32(..), rng.u32(..) & ((1 << 26) - 1)];
        mask[(action / 32) as usize] |= 1 << (action % 32);
        d.ints.push([action, mask[0], mask[1], mask[2]]);
        let logp = -(3.6 + rng.f32() * 0.4);
        d.floats.push([logp, rng.f32() * 4.0 - 2.0, rng.f32() * 3.0 - 1.5, [1.0, 0.5, 1.5, -1.0][i % 4]]);
    }
    d
}

/// The whole loss in `f64`, written the obvious way.
fn cpu_loss(spec: &NetSpec, w: &[Vec<f64>], d: &Data) -> f64 {
    let mut total = 0.0;
    for i in 0..ROWS {
        let run = |head: Head| -> Vec<f64> {
            let mut x: Vec<f64> = d.obs[i].iter().map(|&v| v as f64).collect();
            for (l, w) in spec.layers.iter().zip(w).filter(|(l, _)| l.head == Head::Shared || l.head == head) {
                let cols = l.cols();
                let z: Vec<f64> = (0..cols).map(|c| (0..l.inputs).map(|r| x[r] * w[r * cols + c]).sum()).collect();
                let silu = |a: f64| a / (1.0 + (-a).exp());
                let y: Vec<f64> = match l.activation {
                    None => {
                        x = z;
                        continue;
                    }
                    Some(Activation::Swiglu) => (0..l.units).map(|u| silu(z[u]) * z[u + l.units]).collect(),
                    Some(Activation::Silu) => z.iter().map(|&a| silu(a)).collect(),
                    Some(Activation::LeakyRelu) => z.iter().map(|&a| if a > 0.0 { a } else { 0.01 * a }).collect(),
                    Some(Activation::Relu) => z.iter().map(|&a| a.max(0.0)).collect(),
                };
                let rms = (y.iter().map(|v| v * v).sum::<f64>() / y.len() as f64 + 1e-6).sqrt();
                x = if spec.config.norm { y.iter().map(|v| v / rms).collect() } else { y };
            }
            x
        };
        let [logp_old, adv, ret, weight] = d.floats[i].map(|v| v as f64);
        let sil = weight < 0.0;
        let mut loss = 0.0;
        let value = run(Head::Critic)[0];
        let value_loss = 0.5 * (value - ret).powi(2);
        let logits = run(Head::Policy);
        let ok = |a: usize| d.ints[i][1 + a / 32] >> (a % 32) & 1 == 1;
        let sum: f64 = (0..ACTIONS).filter(|&a| ok(a)).map(|a| logits[a].exp()).sum();
        let logp = |a: usize| logits[a] - sum.ln();
        let entropy: f64 = (0..ACTIONS).filter(|&a| ok(a)).map(|a| -logp(a).exp() * logp(a)).sum();
        let chosen = logp(d.ints[i][0] as usize);
        if sil {
            // The gain is a constant for the policy term, so freeze it outside.
            let gain = GAIN.with_borrow_mut(|g| *g.entry(i).or_insert((ret - value).max(0.0)));
            loss += -LOSS.sil_policy as f64 * chosen * gain;
            if ret > value {
                loss += LOSS.sil_value as f64 * value_loss;
            }
        } else {
            let ratio = (chosen - logp_old).exp();
            let clip = LOSS.clip as f64;
            loss += -(ratio * adv).min(ratio.clamp(1.0 - clip, 1.0 + clip) * adv) - LOSS.entropy as f64 * entropy + LOSS.value as f64 * value_loss;
        }
        total += loss * weight.abs();
    }
    total
}

thread_local! {
    static GAIN: std::cell::RefCell<std::collections::HashMap<usize, f64>> = Default::default();
}

fn check_gradients(config: ModelConfig) {
    for full in [true, false] {
        let Ok(gpu) = Gpu::open_with(None, full) else { return };
        check_gradients_on(gpu, &config, full);
    }
}

fn check_gradients_on(gpu: Gpu, config: &ModelConfig, full: bool) {
    // Half precision can push a unit across the kink of a ReLU, which moves a few entries.
    let slack = if full { 0.005 } else { 0.1 };
    let mut rng = fastrand::Rng::with_seed(5);
    let spec = NetSpec::new(config, OBS, ACTIONS).unwrap();
    let mut weights = spec.init(2);
    // Large outputs make every part of the loss matter.
    for h in [Head::Policy, Head::Critic] {
        weights[spec.output(h)].iter_mut().for_each(|v| *v *= if h == Head::Policy { 60.0 } else { 5.0 });
    }
    // Compare at weights f16 can hold exactly.
    weights.iter_mut().flatten().for_each(|v| *v = f16::from_f32(*v).to_f32());
    let d = data(&mut rng);
    let sizes = Sizes { samples: 256, batch: ROWS, seats: ROWS };
    let mut learner = Learner::new(gpu, &spec, &OptimConfig::default(), sizes, &weights).unwrap();
    let flat: Vec<f16> = d.obs.iter().flatten().map(|&v| f16::from_f32(v)).collect();
    // Store the samples away from row 0 and in reverse, so indexing is tested too.
    learner.actor.store_obs(128, &flat);
    learner.store_samples(128, &d.ints, &d.floats);
    let index: Vec<u32> = (0..ROWS as u32).rev().map(|i| 128 + i).collect();
    let grads = learner.debug_gradients(&index, &LOSS).unwrap();

    GAIN.with_borrow_mut(|g| g.clear());
    let mut w: Vec<Vec<f64>> = weights.iter().map(|l| l.iter().map(|&v| v as f64).collect()).collect();
    cpu_loss(&spec, &w, &d);
    for (l, layer) in spec.layers.iter().enumerate() {
        let norm = (grads[l].iter().map(|g| (g * g) as f64).sum::<f64>() / grads[l].len() as f64).sqrt();
        let cols = layer.cols();
        let used = match (layer.activation, layer.head) {
            (None, Head::Policy) => ACTIONS,
            (None, _) => 1,
            _ => cols,
        };
        for _ in 0..12 {
            let at = rng.usize(..layer.inputs) * cols + rng.usize(..used);
            let keep = w[l][at];
            let step = 1e-5;
            w[l][at] = keep + step;
            let up = cpu_loss(&spec, &w, &d);
            w[l][at] = keep - step;
            let down = cpu_loss(&spec, &w, &d);
            w[l][at] = keep;
            let expected = (up - down) / (2.0 * step);
            let got = grads[l][at] as f64;
            assert!((expected - got).abs() < slack * norm + 0.005 * expected.abs(), "{} [{at}]: expected {expected}, got {got} (typical size {norm})", layer.name);
        }
    }
}

fn small(shared: Activation, heads: Activation, norm: bool) -> ModelConfig {
    ModelConfig {
        shared: vec![64, 64],
        policy: vec![64, 32],
        critic: vec![96],
        shared_activation: shared,
        policy_activation: heads,
        critic_activation: heads,
        norm,
    }
}

#[test]
fn gradients_swiglu_leaky() {
    check_gradients(small(Activation::Swiglu, Activation::LeakyRelu, true));
}

#[test]
fn gradients_silu_swiglu() {
    check_gradients(small(Activation::Silu, Activation::Swiglu, true));
}

#[test]
fn gradients_plain() {
    check_gradients(small(Activation::LeakyRelu, Activation::Relu, false));
}

#[test]
fn slices_add_up_to_the_minibatch() {
    const BIG: usize = 12288;
    let Ok(gpu) = Gpu::open(None) else { return };
    let spec = NetSpec::new(&small(Activation::Swiglu, Activation::LeakyRelu, true), OBS, ACTIONS).unwrap();
    let mut learner = Learner::new(gpu, &spec, &OptimConfig::default(), Sizes { samples: 256, batch: BIG, seats: ROWS }, &spec.init(2)).unwrap();
    let mut rng = fastrand::Rng::with_seed(7);
    let d = data(&mut rng);
    let flat: Vec<f16> = d.obs.iter().flatten().map(|&v| f16::from_f32(v)).collect();
    learner.actor.store_obs(0, &flat);
    learner.store_samples(0, &d.ints, &d.floats);
    // Every piece draws other rows, so losing or repeating one shows.
    let index: Vec<u32> = (0..BIG).map(|i| rng.u32(..(1 + i * ROWS / BIG) as u32)).collect();
    let whole = learner.debug_gradients(&index, &LOSS).unwrap();
    let mut sum: Vec<Vec<f32>> = whole.iter().map(|l| vec![0.0; l.len()]).collect();
    for piece in index.chunks(BIG / 12) {
        for (s, g) in sum.iter_mut().flatten().zip(learner.debug_gradients(piece, &LOSS).unwrap().iter().flatten()) {
            *s += g;
        }
    }
    for (l, (a, b)) in whole.iter().zip(&sum).enumerate() {
        let size = b.iter().map(|v| v * v).sum::<f32>().sqrt();
        let off = a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum::<f32>().sqrt();
        assert!(size > 0.0 && off < 1e-3 * size, "{}: off by {off} of {size}", spec.layers[l].name);
    }
}

fn learner(config: &ModelConfig, optim: &OptimConfig) -> Option<(Learner, Weights)> {
    let spec = NetSpec::new(config, OBS, ACTIONS).unwrap();
    let mut weights = spec.init(3);
    weights[spec.output(Head::Policy)].iter_mut().for_each(|v| *v *= 100.0);
    let sizes = Sizes { samples: 256, batch: ROWS, seats: ROWS };
    Some((Learner::new(gpu()?, &spec, optim, sizes, &weights).unwrap(), weights))
}

#[test]
fn acting_matches_the_cpu() {
    {
        let Some((learner, weights)) = learner(&small(Activation::Swiglu, Activation::LeakyRelu, true), &OptimConfig::default()) else { return };
        let cpu = CpuNet { spec: learner.spec().clone(), weights };
        let mut rng = fastrand::Rng::with_seed(8);
        let d = data(&mut rng);
        let flat: Vec<f16> = d.obs.iter().flatten().map(|&v| f16::from_f32(v)).collect();
        let masks: Vec<[u32; 4]> = d.ints.iter().map(|m| [m[1], m[2], m[3], 0]).collect();
        let table = learner.actor.table(ROWS, None).unwrap();
        let mut counts = vec![[0u32; ACTIONS]; ROWS];
        const DRAWS: u32 = 400;
        for draw in 0..DRAWS {
            let picks = learner.actor.act(&table, 64, Players { obs: &flat, masks: &masks }, None, draw.wrapping_mul(7919)).unwrap().wait().unwrap();
            for (i, pick) in picks.chunks(2).enumerate() {
                counts[i][pick[0] as usize] += 1;
                if draw == 0 {
                    let ok = |a: usize| masks[i][a / 32] >> (a % 32) & 1 == 1;
                    let logits = cpu.logits(&d.obs[i]);
                    let sum: f32 = (0..ACTIONS).filter(|&a| ok(a)).map(|a| logits[a].exp()).sum();
                    let a = pick[0] as usize;
                    assert!(ok(a));
                    assert!((logits[a] - sum.ln() - f32::from_bits(pick[1])).abs() < 0.02);
                }
            }
        }
        // The sampled frequencies follow the CPU's probabilities.
        let mut error = 0.0;
        for i in 0..ROWS {
            let ok = |a: usize| masks[i][a / 32] >> (a % 32) & 1 == 1;
            let logits = cpu.logits(&d.obs[i]);
            let sum: f32 = (0..ACTIONS).filter(|&a| ok(a)).map(|a| logits[a].exp()).sum();
            for a in 0..ACTIONS {
                let p = if ok(a) { logits[a].exp() / sum } else { 0.0 };
                assert!(ok(a) || counts[i][a] == 0, "picked a forbidden action");
                error += (counts[i][a] as f32 / DRAWS as f32 - p).powi(2) / (p * (1.0 - p) / DRAWS as f32 + 1e-9) / (ROWS * ACTIONS) as f32;
            }
        }
        assert!(error < 1.3, "sampling is off by {error} times the expected noise");
        // Looking at the stored rows again gives the same answers, for the critic too.
        let (values, logps) = learner.review(64, ROWS, ROWS, &d.ints).unwrap();
        for i in 0..ROWS {
            let ok = |a: usize| masks[i][a / 32] >> (a % 32) & 1 == 1;
            let logits = cpu.logits(&d.obs[i]);
            let sum: f32 = (0..ACTIONS).filter(|&a| ok(a)).map(|a| logits[a].exp()).sum();
            let (value, logp) = (cpu.value(&d.obs[i]), logits[d.ints[i][0] as usize] - sum.ln());
            assert!((values[i] - value).abs() < 0.02, "{} vs {value}", values[i]);
            assert!((logps[i] - logp).abs() < 0.02, "{} vs {logp}", logps[i]);
        }
    }
}

/// The collector queues one half of the players while still waiting for the other.
#[test]
fn queued_choices_do_not_mix() {
    let Some((learner, _)) = learner(&small(Activation::Swiglu, Activation::LeakyRelu, true), &OptimConfig::default()) else { return };
    let mut rng = fastrand::Rng::with_seed(6);
    let batches: Vec<(Vec<f16>, Vec<[u32; 4]>)> = (0..4)
        .map(|_| {
            let d = data(&mut rng);
            (d.obs.iter().flatten().map(|&v| f16::from_f32(v)).collect(), d.ints.iter().map(|m| [m[1], m[2], m[3], 0]).collect())
        })
        .collect();
    let tables = [(); 4].map(|_| learner.actor.table(ROWS, None).unwrap());
    let alone: Vec<Vec<u32>> = batches.iter().map(|(o, m)| learner.actor.act(&tables[0], 0, Players { obs: o, masks: m }, None, 5).unwrap().wait().unwrap()).collect();
    let queued: Vec<_> = batches.iter().enumerate().map(|(i, (o, m))| learner.actor.act(&tables[i], i * 64, Players { obs: o, masks: m }, None, 5).unwrap()).collect();
    for (a, q) in alone.iter().zip(queued) {
        assert_eq!(a, &q.wait().unwrap());
    }
}

/// Old versions share one pass, and each must still play as itself.
#[test]
fn a_crowd_plays_like_its_members() {
    let Some((learner, own)) = learner(&small(Activation::Swiglu, Activation::LeakyRelu, true), &OptimConfig::default()) else { return };
    let spec = learner.spec().clone();
    let nets: Vec<Weights> = [11, 12, 13, 14].map(|seed| spec.init(seed).into_iter().map(|w| w.iter().map(|v| v * 3.0).collect()).collect()).into();
    let crowd = WeightSet::policies(&learner.gpu, &spec, &[&nets[0], &own, &nets[2], &nets[3]]);
    let table = learner.actor.table(ROWS, Some((&crowd, ROWS))).unwrap();
    // Swapping a network must reach a pass that was recorded earlier.
    crowd.replace(&learner.gpu, 1, &nets[1]);
    let d = data(&mut fastrand::Rng::with_seed(4));
    let obs: Vec<f16> = d.obs.iter().flatten().map(|&v| f16::from_f32(v)).collect();
    let masks: Vec<[u32; 4]> = d.ints.iter().map(|m| [m[1], m[2], m[3], 0]).collect();
    let all = Players { obs: &obs, masks: &masks };
    let picks = learner.actor.act(&table, 0, all, Some(all), 5).unwrap().wait().unwrap();
    assert_eq!(picks.len(), 2 * (Table::others_at(ROWS) + ROWS));
    // What the learning players saw was kept, at the row it was asked for.
    learner.actor.act(&table, ROWS, all, Some(all), 6).unwrap().wait().unwrap();
    let (values, _) = learner.review(0, ROWS, 2 * ROWS, &d.ints).unwrap();
    let cpu = CpuNet { spec: spec.clone(), weights: own.clone() };
    for (row, v) in values.iter().enumerate() {
        assert!((v - cpu.value(&d.obs[row % ROWS])).abs() < 0.02, "row {row}: {v}");
    }
    for (i, pick) in picks[2 * Table::others_at(ROWS)..].chunks(2).enumerate() {
        let cpu = CpuNet { spec: spec.clone(), weights: nets[i / 16].clone() };
        let ok = |a: usize| masks[i][a / 32] >> (a % 32) & 1 == 1;
        let logits = cpu.logits(&d.obs[i]);
        let sum: f32 = (0..ACTIONS).filter(|&a| ok(a)).map(|a| logits[a].exp()).sum();
        let a = pick[0] as usize;
        assert!(ok(a));
        assert!((logits[a] - sum.ln() - f32::from_bits(pick[1])).abs() < 0.03, "row {i} was played by another network");
    }
}

#[test]
fn optimizers_do_what_they_say() {
    let cfg = OptimConfig { max_grad_norm: 1e9, ..Default::default() };
    let Some((mut learner, before)) = learner(&small(Activation::Swiglu, Activation::LeakyRelu, true), &cfg) else { return };
    let d = data(&mut fastrand::Rng::with_seed(8));
    let flat: Vec<f16> = d.obs.iter().flatten().map(|&v| f16::from_f32(v)).collect();
    learner.actor.store_obs(0, &flat);
    learner.store_samples(0, &d.ints, &d.floats);
    let index: Vec<u32> = (0..ROWS as u32).collect();
    learner.train(&index, ROWS, ROWS, &LOSS).unwrap();
    let after = learner.weights().unwrap();
    assert_eq!(OptimConfig::default().kind, OptimKind::Muon);
    for (i, l) in learner.spec().layers.clone().iter().enumerate() {
        let (rows, cols) = (l.inputs, l.cols());
        let muon = l.prev.is_some() && l.activation.is_some();
        let delta: Vec<f32> = after[i].iter().zip(&before[i]).map(|(a, b)| (b - a) / LOSS.learning_rate).collect();
        if !muon {
            // AdamW's first step moves every weight that has a gradient by the learning rate.
            let moved = delta.iter().filter(|d| (d.abs() - 1.0).abs() < 0.05).count();
            let still = delta.iter().filter(|d| d.abs() < 0.05).count();
            assert!(moved + still > delta.len() * 9 / 10 && moved > delta.len() / 20, "{}: {moved} moved, {still} still", l.name);
            continue;
        }
        // Muon's step has nearly equal singular values, so its Gram matrix is close to a
        // multiple of the identity in the directions the gradient spans.
        let scale = 0.2 * (rows.max(cols) as f32).sqrt();
        let x: Vec<f32> = delta.iter().map(|d| d / scale).collect();
        // Largest singular value by power iteration.
        let mut v = vec![1.0f32; cols];
        let mut top = 0.0;
        for _ in 0..200 {
            let u: Vec<f32> = (0..rows).map(|r| (0..cols).map(|c| x[r * cols + c] * v[c]).sum()).collect();
            v = (0..cols).map(|c| (0..rows).map(|r| x[r * cols + c] * u[r]).sum()).collect();
            let n = v.iter().map(|a| a * a).sum::<f32>().sqrt();
            top = n.sqrt();
            v.iter_mut().for_each(|a| *a /= n);
        }
        let energy: f32 = x.iter().map(|v| v * v).sum();
        assert!((0.7..1.35).contains(&top), "{}: largest singular value {top}", l.name);
        assert!(energy > 0.3 * rows.min(cols) as f32, "{}: total energy {energy} for side {}", l.name, rows.min(cols));
    }
}

#[test]
fn learning_reduces_the_critic_error() {
    let Some((mut learner, _)) = learner(&small(Activation::Swiglu, Activation::LeakyRelu, true), &OptimConfig::default()) else { return };
    let mut rng = fastrand::Rng::with_seed(1);
    let mut d = data(&mut rng);
    for (f, o) in d.floats.iter_mut().zip(&d.obs) {
        *f = [-4.0, 0.0, (o[1] * 2.0 + o[2]).sin(), 1.0];
    }
    let flat: Vec<f16> = d.obs.iter().flatten().map(|&v| f16::from_f32(v)).collect();
    learner.actor.store_obs(0, &flat);
    learner.store_samples(0, &d.ints, &d.floats);
    let index: Vec<u32> = (0..300).flat_map(|_| 0..ROWS as u32).collect();
    let first = learner.train(&index[..ROWS], ROWS, ROWS, &LOSS).unwrap();
    learner.train(&index, ROWS, ROWS, &LOSS).unwrap();
    let last = learner.train(&index[..ROWS], ROWS, ROWS, &LOSS).unwrap();
    assert!(last.value_error < 0.02 * first.value_error, "{first:?} -> {last:?}");
}

/// Games go on while the network learns. They must not disturb it, and should follow it.
#[test]
fn playing_and_learning_do_not_mix() {
    let Some((mut learner, before)) = learner(&small(Activation::Swiglu, Activation::LeakyRelu, true), &OptimConfig::default()) else { return };
    let d = data(&mut fastrand::Rng::with_seed(9));
    let obs: Vec<f16> = d.obs.iter().flatten().map(|&v| f16::from_f32(v)).collect();
    let masks: Vec<[u32; 4]> = d.ints.iter().map(|m| [m[1], m[2], m[3], 0]).collect();
    let players = Players { obs: &obs, masks: &masks };
    let start = learner.optimizer_state().unwrap();
    // Setting up a table clears the first rows of the store.
    let table = learner.actor.table(ROWS, None).unwrap();
    learner.actor.store_obs(0, &obs);
    learner.store_samples(0, &d.ints, &d.floats);
    let index: Vec<u32> = (0..20).flat_map(|_| 0..ROWS as u32).collect();
    let act = |actor: &goofppo_gpu::Actor| actor.act(&table, 128, players, None, 5).unwrap().wait().unwrap();
    let first = act(&learner.actor);

    learner.train(&index, ROWS, ROWS, &LOSS).unwrap();
    let alone = learner.weights().unwrap();
    assert_ne!(alone, before);
    learner.load_weights(&before).unwrap();
    learner.load_optimizer_state(&start).unwrap();

    let actor = learner.actor.clone();
    learner.gpu.share(Some(64));
    std::thread::scope(|s| {
        s.spawn(|| (0..50).for_each(|_| assert_eq!(act(&actor).len(), first.len())));
        learner.train(&index, ROWS, ROWS, &LOSS).unwrap();
    });
    learner.gpu.share(None);
    for (x, y) in alone.iter().flatten().zip(learner.weights().unwrap().iter().flatten()) {
        assert!((x - y).abs() < 1e-5, "{x} alone, {y} with games going on");
    }
    let last = act(&actor);
    assert_ne!(last, first);
    learner.publish();
    assert_eq!(act(&actor), last);
    // On its own, learning leaves the player alone until it is told otherwise.
    learner.train(&index, ROWS, ROWS, &LOSS).unwrap();
    assert_eq!(act(&actor), last);
}

#[test]
fn state_survives_a_round_trip() {
    let config = small(Activation::Swiglu, Activation::LeakyRelu, true);
    let Some((mut a, _)) = learner(&config, &OptimConfig::default()) else { return };
    let Some((mut b, _)) = learner(&config, &OptimConfig::default()) else { return };
    let d = data(&mut fastrand::Rng::with_seed(4));
    let flat: Vec<f16> = d.obs.iter().flatten().map(|&v| f16::from_f32(v)).collect();
    let index: Vec<u32> = (0..ROWS as u32).collect();
    for l in [&a, &b] {
        l.actor.store_obs(0, &flat);
        l.store_samples(0, &d.ints, &d.floats);
    }
    for _ in 0..3 {
        a.train(&index, ROWS, ROWS, &LOSS).unwrap();
    }
    b.load_weights(&a.weights().unwrap()).unwrap();
    b.load_optimizer_state(&a.optimizer_state().unwrap()).unwrap();
    a.train(&index, ROWS, ROWS, &LOSS).unwrap();
    b.train(&index, ROWS, ROWS, &LOSS).unwrap();
    for (x, y) in a.weights().unwrap().iter().flatten().zip(b.weights().unwrap().iter().flatten()) {
        assert!((x - y).abs() < 1e-5, "{x} vs {y}");
    }
}

#[test]
fn moved_rows_keep_their_contents() {
    let Some((learner, _)) = learner(&small(Activation::Swiglu, Activation::LeakyRelu, true), &OptimConfig::default()) else { return };
    let d = data(&mut fastrand::Rng::with_seed(4));
    let flat: Vec<f16> = d.obs.iter().flatten().map(|&v| f16::from_f32(v)).collect();
    learner.actor.store_obs(0, &flat);
    learner.store_samples(0, &d.ints, &d.floats);
    learner.move_rows(&[[3, 200], [10, 201]]);
    let (v, _) = learner.review(0, ROWS, 256, &d.ints).unwrap();
    assert_eq!((v[3], v[10]), (v[200], v[201]));
    assert_ne!(v[3], v[10]);
}

/// Every kernel for matrix multiplies gives the right answer, also where its blocks stick out at the edges.
#[test]
fn every_multiply_is_right() {
    let Ok(gpu) = Gpu::open(None) else { return };
    if !gpu.is_half() {
        return;
    }
    let mut rng = fastrand::Rng::with_seed(8);
    let mut ways = std::collections::HashSet::new();
    for (batch, m, k, n, lt, rt) in [(1, 384, 96, 416, false, false), (4, 416, 272, 208, true, false), (1, 320, 208, 416, false, true), (2, 272, 144, 272, true, false), (3, 208, 208, 208, false, true)] {
        let mut some = |len: usize| -> Vec<f32> { (0..len).map(|_| half::f16::from_f32(rng.f32() * 2.0 - 1.0).to_f32()).collect() };
        let (a, b) = (some(batch * m * k), some(batch * k * n));
        let (left, right, out) = (gpu.halves(a.len()), gpu.halves(b.len()), gpu.floats(batch * m * n));
        gpu.write_halves(&left, &a);
        gpu.write_halves(&right, &b);
        let at_a = |i: usize, r: usize, c: usize| f64::from(if lt { a[i * m * k + c * m + r] } else { a[i * m * k + r * k + c] });
        let at_b = |i: usize, r: usize, c: usize| f64::from(if rt { b[i * k * n + c * k + r] } else { b[i * k * n + r * n + c] });
        let mut want = vec![0.0; batch * m * n];
        for (at, w) in want.iter_mut().enumerate() {
            let (i, r, c) = (at / (m * n), at / n % m, at % n);
            *w = (0..k).map(|x| at_a(i, r, x) * at_b(i, x, c)).sum::<f64>();
        }
        let left = if lt { goofppo_gpu::Mat::new(&left, k, m).t() } else { goofppo_gpu::Mat::new(&left, m, k) };
        let right = if rt { goofppo_gpu::Mat::new(&right, n, k).t() } else { goofppo_gpu::Mat::new(&right, k, n) };
        for (name, got) in gpu.every_way(batch, left, right, &out).unwrap() {
            let off = got.iter().zip(&want).map(|(g, w)| (f64::from(*g) - w).abs()).fold(0.0, f64::max);
            assert!(off < 0.05, "{name} is off by {off} for {batch}x[{m}x{k}x{n}]");
            ways.insert(name);
        }
    }
    println!("{ways:?}");
    assert!(ways.len() >= 8, "{ways:?}");
}
