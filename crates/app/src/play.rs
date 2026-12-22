//! Bot against bot on the GPU, for ratings.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use goofppo_game::{Env, ObsLayout, Team, env::End, reward::RewardConfig, start::StartConfig};
use goofppo_gpu::{Gpu, Learner, OptimConfig, Players, Sizes, WeightSet};
use goofppo_model::{NetSpec, Weights, load_fitting};
use half::{f16, slice::HalfFloatSliceExt};
use rayon::prelude::*;

use crate::{config::Config, league::expected};

/// Matches played at once.
const MATCHES: usize = 256;
/// Matches per physics batch.
const GROUP: usize = 16;

/// A saved bot with the settings it was trained under.
pub struct Bot {
    pub name: String,
    pub config: Config,
    pub spec: NetSpec,
    pub weights: Weights,
}

impl Bot {
    pub fn load(dir: &Path) -> Result<Self> {
        let config = Config::load(Some(&dir.join("config.toml")), &[])?;
        let (spec, weights) = load_fitting(&dir.join("model.safetensors"), &config.layout().before())?;
        // runs/<name>/checkpoints/<step>
        let step = dir.file_name().map_or("bot".into(), |n| n.to_string_lossy().into_owned());
        let step = step.parse::<f64>().map_or(step, crate::dashboard::short);
        Ok(Self { name: format!("{} {step}", config.run.name), config, spec, weights })
    }
    pub fn layout(&self) -> ObsLayout {
        self.config.layout()
    }
    pub fn fits(&self, team: usize) -> Result<()> {
        let max = self.layout().max_team;
        ensure!((1..=max).contains(&team), "{} was trained for up to {max}v{max}", self.name);
        Ok(())
    }
}

/// Goals scored by `a` and `b` against each other.
fn duel(learner: &Learner, pair: &WeightSet, bot: &Bot, team: usize, goals: u32, greedy: bool) -> Result<[u32; 2]> {
    let (layout, cars) = (bot.layout(), 2 * team);
    let width = layout.padded();
    let quiet = RewardConfig { zero_sum: false, ..Default::default() }.at(0);
    let mut envs: Vec<Env> = (0..MATCHES / GROUP)
        .into_par_iter()
        .map(|i| Env::new(GROUP, team, &bot.config.game, &StartConfig::kickoffs(), layout, 77 + i as u64))
        .collect::<Result<_>>()?;
    let (rows, env_count) = (MATCHES * team, MATCHES / GROUP);
    let mut score = [0; 2];
    let mut seed = 0u32;
    // `a` is blue in even matches and orange in odd ones.
    let car = |m: usize, side: usize, i: usize| m * cars + (m + side) % 2 * team + i;
    while score[0] + score[1] < goals {
        let mut obs = vec![f16::ZERO; 2 * rows * width];
        let mut masks = vec![[0u32; 4]; 2 * rows];
        let per = GROUP * team;
        obs.par_chunks_mut(per * width).zip(masks.par_chunks_mut(per)).enumerate().for_each(|(i, (obs, masks))| {
            let (side, env) = (i / envs.len(), &envs[i % envs.len()]);
            let mut view = vec![0.0; width];
            for (row, mask) in masks.iter_mut().enumerate() {
                let car = car(row / team, side, row % team);
                env.observe(car, &mut view);
                obs[row * width..][..width].convert_from_f32_slice(&view);
                mask[..3].copy_from_slice(&env.mask(car));
            }
        });
        seed = seed.wrapping_add(0x9E37_79B9);
        let picks = learner.actor.act_as(pair, Players { obs: &obs, masks: &masks }, seed, greedy)?.wait()?;
        let results: Vec<Vec<bool>> = envs
            .par_iter_mut()
            .enumerate()
            .map(|(g, env)| {
                let mut actions = vec![0; env.cars()];
                for side in 0..2 {
                    for row in 0..GROUP * team {
                        actions[car(row / team, side, row % team)] = picks[((side * env_count + g) * per + row) * 2];
                    }
                }
                env.step(&actions, &quiet, &mut vec![0.0; actions.len()]);
                let won = |(m, end): (usize, &Option<End>)| match end {
                    Some(End::Goal(t)) => Some((*t == Team::Blue) == (m % 2 == 0)),
                    _ => None,
                };
                let won = env.ends.iter().enumerate().filter_map(won).collect();
                env.reset_ended();
                Ok(won)
            })
            .collect::<Result<_>>()?;
        for by_a in results.into_iter().flatten() {
            score[usize::from(!by_a)] += 1;
        }
    }
    Ok(score)
}

/// Ratings that best explain the scores, with the average at 0.
fn rate(scores: &[Vec<f32>]) -> Vec<f32> {
    let n = scores.len();
    let mut r = vec![0.0f32; n];
    for _ in 0..4000 {
        for i in 0..n {
            let mut push = 0.0;
            let mut games = 1.0;
            for j in (0..n).filter(|j| *j != i) {
                let played = scores[i][j] + scores[j][i];
                push += scores[i][j] - played * expected(r[i], r[j]);
                games += played;
            }
            r[i] += 400.0 * push / games;
        }
        let mean = r.iter().sum::<f32>() / n as f32;
        r.iter_mut().for_each(|v| *v -= mean);
    }
    r
}

pub fn eval(dirs: &[PathBuf], team: usize, goals: u32, greedy: bool) -> Result<()> {
    ensure!(dirs.len() >= 2, "rating needs at least two bots or checkpoints");
    let bots: Vec<Bot> = dirs.iter().map(|d| Bot::load(d)).collect::<Result<_>>()?;
    let first = bots.first().context("no bots")?;
    for b in &bots {
        b.fits(team)?;
        ensure!(
            b.spec.obs == first.spec.obs && b.spec.config == first.spec.config && b.config.game == first.config.game,
            "{} and {} use different networks or [game] settings, so they cannot share an arena here",
            first.name,
            b.name
        );
    }
    let rows = MATCHES * team;
    let sizes = Sizes { samples: rows, batch: 2 * rows, seats: 2 * rows };
    let learner = Learner::new(Gpu::open(None)?, &first.spec, &OptimConfig::default(), sizes, &first.weights)?;
    // Half a goal each way keeps a clean sweep from meaning an infinite rating.
    let mut scores = vec![vec![0.5f32; bots.len()]; bots.len()];
    for i in 0..bots.len() {
        for j in i + 1..bots.len() {
            let pair = WeightSet::policies(&learner.gpu, &first.spec, &[&bots[i].weights, &bots[j].weights]);
            let [a, b] = duel(&learner, &pair, &bots[i], team, goals, greedy)?;
            println!("{:<28} {a:>5} : {b:<5} {:>28}", bots[i].name, bots[j].name);
            scores[i][j] += a as f32;
            scores[j][i] += b as f32;
        }
    }
    let ratings = rate(&scores);
    let mut order: Vec<usize> = (0..bots.len()).collect();
    order.sort_by(|a, b| ratings[*b].total_cmp(&ratings[*a]));
    println!("\nRatings (0 is the average of this group)");
    for i in order {
        println!("{:>7.0}  {}", ratings[i], bots[i].name);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ratings_recover_known_gaps() {
        let truth = [150.0, 0.0, -150.0];
        let scores: Vec<Vec<f32>> = truth.iter().map(|a| truth.iter().map(|b| 1000.0 * expected(*a, *b)).collect()).collect();
        for (r, t) in rate(&scores).iter().zip(truth) {
            assert!((r - t).abs() < 2.0, "{r} vs {t}");
        }
    }
}
