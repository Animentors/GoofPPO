# Changelog

Newest first. Speeds are from a laptop with a Ryzen 7 7445HS and an RTX 4050, see
[the README](README.md#-speed) for the settings.

## 2026-12-22: Entropy target

**Added**
- `ppo.target_entropy` holds the bot at a chosen amount of randomness by adjusting the entropy bonus as it
  trains. It takes a number or a schedule. By default it stays at 0.6 for 2 billion steps, then falls to
  0.35 over the next 10 billion. See [the options](docs/configuration.md).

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
