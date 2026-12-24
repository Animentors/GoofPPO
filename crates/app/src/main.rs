mod checkpoint;
mod collector;
mod config;
mod dashboard;
mod export;
mod hat;
mod league;
mod metrics;
mod play;
mod trainer;
mod tune;
mod update;
mod variety;

use std::{
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

use anyhow::{Context, Result, bail, ensure};
use clap::{Args, Parser, Subcommand};
use goofppo_game::action;
use rayon::prelude::*;

use crate::{
    checkpoint::RunDir,
    config::Config,
    dashboard::{Command as Key, Dashboard, short},
    trainer::Trainer,
};

/// Train Rocket League bots, fast.
#[derive(Parser)]
#[command(version, arg_required_else_help = true)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Args, Clone)]
struct ConfigArgs {
    /// Config file. Without one, the built-in defaults are used.
    #[arg(short, long)]
    config: Option<PathBuf>,
    /// Change a single setting, for example --set ppo.epochs=3. Can be repeated.
    #[arg(long = "set", value_name = "KEY=VALUE")]
    set: Vec<String>,
}

#[derive(Subcommand)]
enum Command {
    /// Train a bot. Continues the run of that name if there is one.
    Train {
        #[command(flatten)]
        config: ConfigArgs,
        /// Continue from this checkpoint instead of the newest one.
        #[arg(long, value_name = "FOLDER")]
        from: Option<PathBuf>,
        /// Print plain lines instead of the live dashboard.
        #[arg(long)]
        plain: bool,
    },
    /// Play bots against each other and rate them.
    Eval {
        /// Run names or checkpoint folders. One run name alone rates its saved checkpoints.
        #[arg(required = true)]
        bots: Vec<String>,
        /// Players per team.
        #[arg(long, default_value_t = 1)]
        team: usize,
        /// Goals to play per pairing.
        #[arg(long, default_value_t = 200)]
        goals: u32,
        #[arg(long)]
        greedy: bool,
        #[arg(long, default_value = "collision_meshes")]
        meshes: PathBuf,
    },
    /// Make a folder RLBot can load.
    Export {
        /// Run name or checkpoint folder.
        bot: String,
        /// Name shown in the game.
        #[arg(long)]
        name: Option<String>,
        #[arg(long, default_value = "exports")]
        out: PathBuf,
        /// Use the smoothed weights.
        #[arg(long)]
        ema: bool,
        /// Always take the most likely action.
        #[arg(long)]
        greedy: bool,
    },
    /// Measure training speed on this computer. Saves nothing but the tuning.
    Bench {
        #[command(flatten)]
        config: ConfigArgs,
        /// Updates to time, after a warm-up.
        #[arg(long, default_value_t = 10)]
        updates: usize,
        /// Find out again what is fastest here, for example after changing the power settings.
        #[arg(long)]
        retune: bool,
    },
    /// Check a config file, and show every setting.
    Check {
        #[command(flatten)]
        config: ConfigArgs,
    },
}

static STOP: AtomicBool = AtomicBool::new(false);

fn main() {
    if let Err(e) = run(Cli::parse()) {
        eprintln!("\nError: {e:#}");
        std::process::exit(1);
    }
}

pub fn load_meshes(dir: &Path) -> Result<()> {
    ensure!(
        dir.join("soccar").is_dir(),
        "no collision meshes in {}. The simulator needs the arena's shape, dumped from your own copy of the game. \
         See \"Collision meshes\" in the README, then set run.meshes or pass --meshes.",
        dir.display()
    );
    goofppo_game::load_meshes(dir)
}

fn run(cli: Cli) -> Result<()> {
    match cli.command {
        Command::Train { config, from, plain } => train(load(&config)?, from, plain),
        Command::Eval { bots, team, goals, greedy, meshes } => {
            load_meshes(&meshes)?;
            let bots = match &bots[..] {
                [one] if !Path::new(one).is_dir() => {
                    let run = RunDir::new(one);
                    run.steps().iter().map(|s| run.checkpoint(*s)).collect()
                }
                many => many.iter().map(|b| find(b)).collect::<Result<Vec<_>>>()?,
            };
            play::eval(&bots, team, goals, greedy)
        }
        Command::Export { bot, name, out, ema, greedy } => export::export(&find(&bot)?, name, &out, ema, greedy),
        Command::Bench { config, updates, retune } => bench(load(&config)?, updates, retune),
        Command::Check { config } => {
            let config = load(&config)?;
            print!("{}", toml::to_string_pretty(&config)?);
            let spec = config.spec()?;
            println!("\n# Fine. {:.2}M parameters, {} inputs.", spec.params() as f64 / 1e6, spec.obs);
            Ok(())
        }
    }
}

fn load(args: &ConfigArgs) -> Result<Config> {
    Config::load(args.config.as_deref(), &args.set)
}

/// A checkpoint folder, given itself or the name of its run.
fn find(name: &str) -> Result<PathBuf> {
    let path = PathBuf::from(name);
    if path.join("model.safetensors").is_file() {
        return Ok(path);
    }
    RunDir::new(name).latest().with_context(|| format!("no checkpoint found for `{name}`"))
}

fn threads(config: &Config) -> Result<()> {
    rayon::ThreadPoolBuilder::new().num_threads(config.run.threads).build_global().context("could not start the physics threads")
}

fn train(config: Config, from: Option<PathBuf>, plain: bool) -> Result<()> {
    load_meshes(&config.run.meshes)?;
    threads(&config)?;
    ctrlc::set_handler(|| STOP.store(true, Ordering::Relaxed))?;
    let run = RunDir::new(&config.run.name);
    let resume = match from {
        Some(dir) if !dir.join("model.safetensors").is_file() => bail!("{} is not a checkpoint", dir.display()),
        Some(dir) => Some(dir),
        None => run.latest(),
    };
    let mut notes = Vec::new();
    match &resume {
        Some(dir) => println!("Continuing from {}", dir.display()),
        None => println!("Starting a new run: {}", config.run.name),
    }
    let max_steps = config.run.max_steps;
    let mut trainer = Trainer::new(config, resume.as_deref(), true, |line| {
        println!("{line}");
        notes.push(line);
    })?;
    notes.extend(trainer.describe());
    let mut screen = Dashboard::new(plain, trainer.cfg.run.name.clone(), notes)?;
    let result = train_loop(&mut trainer, &mut screen, max_steps);
    screen.close();
    result?;
    if trainer.unsaved() > 0 {
        trainer.save()?;
    }
    println!("Saved at {} steps in {}", short(trainer.state.step as f64), trainer.run.0.display());
    Ok(())
}

fn train_loop(trainer: &mut Trainer, screen: &mut Dashboard, max_steps: f64) -> Result<()> {
    let mut paused = false;
    while !STOP.load(Ordering::Relaxed) && (max_steps <= 0.0 || (trainer.state.step as f64) < max_steps) {
        if !paused {
            let row = trainer.update()?;
            trainer.news.drain(..).for_each(|line| screen.note(line));
            screen.show(trainer, &row)?;
        }
        for key in screen.commands(trainer)? {
            match key {
                Key::Quit => return Ok(()),
                Key::Pause => paused = !paused,
                // Nothing new since the last save: leave the older checkpoints alone.
                Key::Save if trainer.unsaved() == 0 => {}
                Key::Save => {
                    trainer.save()?;
                    screen.note(format!("Saved at {} steps", short(trainer.state.step as f64)));
                }
            }
        }
    }
    Ok(())
}

fn bench(config: Config, updates: usize, retune: bool) -> Result<()> {
    load_meshes(&config.run.meshes)?;
    threads(&config)?;
    let mut trainer = Trainer::new(config, None, false, |line| println!("{line}"))?;
    trainer.describe().iter().for_each(|l| println!("{l}"));
    if retune {
        trainer.tune_again();
    }
    println!("{}", if trainer.is_tuning() { "Finding out what is fastest here. This takes about a minute..." } else { "Warming up..." });
    while trainer.is_tuning() {
        live(&mut trainer)?;
    }
    for _ in 0..4 {
        live(&mut trainer)?;
    }
    println!("Measuring...");
    let steps = trainer.state.step;
    let mut times: Vec<(&str, Vec<f64>)> = vec![("speed/total_ms", Vec::new())];
    for _ in 0..updates {
        let (seconds, row) = live(&mut trainer)?;
        times[0].1.push(seconds * 1e3);
        for (name, v) in row.into_iter().filter(|(n, _)| n.ends_with("_ms")) {
            match times.iter_mut().find(|(n, _)| *n == name) {
                Some(t) => t.1.push(v),
                None => times.push((name, vec![v])),
            }
        }
    }
    // The middle update, so that a hiccup of the computer does not count.
    let middle = |times: &mut Vec<f64>| {
        times.sort_by(f64::total_cmp);
        times[times.len() / 2]
    };
    let seconds = middle(&mut times[0].1) / 1e3;
    println!("\n{} steps per second", short((trainer.state.step - steps) as f64 / updates as f64 / seconds));
    let ticks = trainer.matches() * trainer.cfg.ppo.horizon * trainer.cfg.game.tick_skip as usize;
    println!("{} physics ticks per second while training", short(ticks as f64 / seconds));
    for (name, times) in &mut times[1..] {
        println!("  {:<6} {:>6.0} ms per update", name.trim_start_matches("speed/").trim_end_matches("_ms"), middle(times));
    }
    println!("\nPhysics alone, with random driving:");
    for (mode, _) in trainer.cfg.modes.shares().into_iter().enumerate().filter(|(_, s)| *s > 0.0) {
        println!("  {0}v{0}  {1} ticks per second", mode + 1, short(physics_speed(mode + 1)?));
    }
    println!("\nMatrix kernels picked for this GPU:");
    trainer.matmul_report().iter().for_each(|l| println!("  {l}"));
    Ok(())
}

/// One update of the speed test, and a line about it.
fn live(trainer: &mut Trainer) -> Result<(f64, metrics::Row)> {
    let (setup, before, start) = (trainer.setup(), trainer.state.step, Instant::now());
    let row = trainer.update()?;
    let seconds = start.elapsed().as_secs_f64();
    let speed = short((trainer.state.step - before) as f64 / seconds);
    println!("  update {:>3}  {speed:>7} steps/s   {} groups, {} rows, {} threads", trainer.state.updates, setup.shifts, setup.slice, setup.threads);
    trainer.news.drain(..).for_each(|line| println!("{line}"));
    Ok((seconds, row))
}

/// Game ticks simulated per second over all cores, summed over matches.
fn physics_speed(team: usize) -> Result<f64> {
    const MATCHES: usize = 16;
    const DECISIONS: usize = 100;
    let mut batches: Vec<_> =
        (0..4 * rayon::current_num_threads()).map(|i| goofppo_game::physics::Batch::new(MATCHES, 2 * team, i as u64)).collect::<Result<_>>()?;
    let start = Instant::now();
    let mut rounds = 0;
    while start.elapsed().as_secs_f64() < 4.0 {
        batches.par_iter_mut().with_max_len(1).enumerate().for_each(|(i, batch)| {
            let mut rng = fastrand::Rng::with_seed((rounds * 1000 + i) as u64);
            for _ in 0..DECISIONS {
                let controls: Vec<_> = (0..batch.cars.len()).map(|_| action::controls(rng.usize(..action::ACTIONS))).collect();
                batch.step(&[(&controls, 8)]);
                for at in 0..MATCHES {
                    if batch.balls[at].scored.is_some() {
                        batch.reset(at, rng.u64(..), None);
                    }
                }
            }
        });
        rounds += 1;
    }
    Ok((rounds * batches.len() * MATCHES * DECISIONS * 8) as f64 / start.elapsed().as_secs_f64())
}
