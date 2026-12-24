# Changelog

Newest first. Speeds are from a laptop with a Ryzen 7 7445HS and an RTX 4050, see
[the README](README.md#-speed) for the settings.

## 2026-12-24: Tests without a GPU

**Fixed**
- One test needed a GPU and failed on computers without one, such as GitHub's. Training is not affected.

## 2026-12-24: Version 1.0

The first numbered version. Everything below is in it, and nothing else has changed.

## 2026-12-24: Faster, and it tunes itself

**Added**
- GoofPPO finds the fastest way to use your CPU and GPU by itself, during the first minute of training. It
  tries different numbers of player groups, slice sizes and physics threads, and keeps the best. There is
  nothing to set.
- The result is saved in `runs/tuning.json` and used until your computer or a setting that matters for the
  speed changes. See [Tuning itself](docs/how-it-works.md#tuning-itself).
- `goofppo bench --retune` looks again, for example after you change the power settings.
- `goofppo bench` shows a line for every update, instead of nothing until the end.

**Changed**
- New matrix kernels for GPUs with cooperative matrices, up to a third faster for some sizes.
- Learning no longer holds back once the next games have been played.
- Together: 404,000 steps per second, up from 391,000.
- Later starts are quicker, since the kernels are remembered too.
- The dashboard and `bench` show the real name of your GPU.

**Good to know**
- What the bot learns stays the same, and runs you already have continue as they are.
- The speeds by number of cars in the README are new too. They are lower than before because the bot has more
  than twice as many inputs since they were last measured. Bathysphere is now ahead at 16,384 cars.

## 2026-12-24: RocketForge in the speed table

**Changed**
- The README now compares with RocketForge: 199,000 steps per second, with the same network, batch and game
  settings. GoofPPO was measured again next to it and does 391,000.

## 2026-12-23: Getting off the roof

**Fixed**
- With `mask_actions` on, a car that had used its flip and landed on its roof was not allowed to jump, so
  it could not flip itself back onto its wheels. Now it can. Runs you already have pick this up when you
  continue them. Rebuild before you use exported bots in RLBot.

## 2026-12-22: Propeller hat

**Added**
- A propeller hat in ASCII spins in the corner of the dashboard while your bot trains. The window needs
  at least 104 columns and 29 rows for it, and it gets bigger from 136 by 38.
- The dashboard opens right away with a message, instead of staying black until the first update is done.

## 2026-12-22: The bot sees more

**Added**
- The bot now sees 267 numbers in 1v1 instead of 120. New are distances and speeds toward the ball and the
  goals, what every car has used of its jump and flip, when it lands, its handbrake, who gets to each boost
  pad first, what changed since the last decision, and more. See
  [the full list](docs/extending.md#observations).
- `rewards.repeat_loss` makes a goal worth less when it was scored like earlier ones, for a bot that keeps
  finding new ways to score. It is off by default. See [the options](docs/configuration.md#rewards).

**Good to know**
- Runs you already have continue by themselves. The new inputs start at zero weight, so the bot plays the
  same at first and learns to use them from there. Old opponents still work too.
- Rebuild the in-game bot with `cargo build --release -p goofppo-bot` before you export again. Bots you
  exported earlier keep working as they are.
- Checkpoints saved from now on do not open in older versions of GoofPPO.
- Bots trained with `repeat_loss` cannot be exported yet.

## 2026-12-22: Jump and flip timers

**Added**
- The bot now sees how much time every car has left to use its flip, whether it is jumping or flipping, and
  how far into the flip it is. Before, it only knew whether a jump was left.

**Good to know**
- Runs you already have continue by themselves. The new inputs start at zero weight, so the bot plays the
  same at first and learns to use them from there. Old opponents still work too.
- Rebuild the in-game bot with `cargo build --release -p goofppo-bot` before you export again. Bots you
  exported earlier keep working as they are.
- Checkpoints saved from now on do not open in older versions of GoofPPO.

## 2026-12-22: Entropy target

**Added**
- `ppo.target_entropy` holds the bot at a chosen amount of randomness by adjusting the entropy bonus as it
  trains. It takes a number or a schedule, and is 0.35 by default. See
  [the options](docs/configuration.md).

**Good to know**
- It is on by default, also for runs you already have. Go back to a plain bonus with
  `--set ppo.target_entropy=0.0`.

## 2026-12-22: Faster training

**Faster**
- The next games are played while the bot learns from the last ones. Self-play went from 257,000 to
  405,000 steps per second, and training against old opponents from 221,000 to 344,000.
- To keep the learning good, the players get the latest network after every optimizer step, and games are
  scored again before the bot learns from them.
- The learning step itself is faster too, with the same optimizer steps as before.

**Changed**
- Checkpoints are saved every 10M steps instead of 50M. Change it with `run.save_every`.
- The dashboard no longer shows the same thing twice. The graphs and logs still have every number, except
  `judge_ms`, which is now part of learning.
- "speed" under "game" is now called "car speed" on the dashboard.

**Fixed**
- Holding <kbd>s</kbd> saved over and over. It now saves once, and only if there is something new to save.
- Starting a run from another run's checkpoint now brings its old opponents along.

**Good to know**
- `ppo.play_ahead` is on by default, also for runs you already have. Turn it off with
  `--set ppo.play_ahead=false`.

## 2026-12-22: First release

- PPO trainer for 1v1, 2v2 and 3v3, with RocketSim v3 on the CPU and learning on the GPU through Vulkan.
- League of old versions (PFSP), Muon and AdamW, self-imitation (SIL), weight averaging (EMA), schedules.
- Live dashboard, TensorBoard logs, checkpoint ratings, and export to RLBot v5.
