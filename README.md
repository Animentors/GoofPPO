<p align="center">
  <a href="https://animentors.github.io/GoofPPO/"><img src="assets/banner.gif" alt="A car with a propeller cap and a lollipop, next to a neural-network brain, all drawn in moving text" width="100%"></a><br>
  <sub>Click it and the car will chase your mouse.</sub>
</p>

<h1 align="center">GoofPPO</h1>

<p align="center">
  Out-of-the-box PPO trainer for Rocket League bots, written in Rust.<br>
  Physics on your CPU, learning on your GPU. No Python, PyTorch or CUDA toolkit to install.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Rust-1.95+-2668CD" alt="Rust 1.95 or newer">
  <img src="https://img.shields.io/badge/GPU-Vulkan-D61E34" alt="Runs on Vulkan">
  <img src="https://img.shields.io/badge/physics-RocketSim_v3-F7BA3E" alt="RocketSim v3 physics">
  <img src="https://img.shields.io/badge/RLBot-v5-229E58" alt="RLBot v5">
  <img src="https://img.shields.io/badge/license-MIT_/_Apache_2.0-2668CD" alt="MIT or Apache 2.0">
</p>

<p align="center">
  <a href="#-get-started">Get started</a> ·
  <a href="#-commands">Commands</a> ·
  <a href="#-where-to-change-things">Configs</a> ·
  <a href="#-speed">Speed</a> ·
  <a href="#-play-against-it">Play against it</a>
</p>

| | In the box |
|:-:|---|
| 🎯 | **Starter rewards** that get a new bot driving, touching and scoring. Change them in one place |
| 🏆 | **PFSP league**: plays its old selves, mostly the ones that still beat it, and gets an Elo rating |
| 💡 | **Muon + AdamW**, SwiGLU, LeakyReLU, RMS norm. Half precision where the GPU is good at it |
| 🔁 | **Switches** for self-imitation (SIL), weight averaging (EMA), a KL target, an entropy target and schedules |
| 👥 | **1v1, 2v2, 3v3**, or all three in one network |
| ⚙️ | **Tunes itself** to your CPU and GPU in the first minute, and remembers it |
| 💾 | **Stop whenever you like.** The same command continues where it left off |

## 🚀 Get started

You need 64-bit Windows or Linux, a CPU from about 2015 or later (AVX2), a GPU with a current Vulkan driver,
and [Rust](https://rustup.rs) 1.95+. Developed on Windows 11; Linux is not tested yet.

**1. Build**

```
git clone https://github.com/Animentors/GoofPPO.git
cd GoofPPO
cargo build --release
```

The first build takes several minutes and needs about 3 GB of disk space. `cargo clean` gives it back.

**2. Add the arena.** It belongs to the game, so it is not included. Make it from your own copy with
[RLArenaCollisionDumper](https://github.com/ZealanL/RLArenaCollisionDumper), and put the `soccar` folder in
`collision_meshes/`. Already have one from another trainer? It is the same.

**3. Train**

```
cargo run --release -- train -c configs/default.toml
```

A live dashboard opens. <kbd>s</kbd> saves, <kbd>p</kbd> pauses, <kbd>←</kbd> <kbd>→</kbd> change the
chart, <kbd>q</kbd> saves and quits.

## 🎮 Commands

`goofppo` is `target/release/goofppo`. Run it from this folder.

| | Command | What it does |
|:-:|---|---|
| 🏋️ | `goofppo train -c configs/default.toml` | Train, or continue a run |
| 🎛️ | `goofppo train -c FILE --set ppo.gamma=0.995` | Change any setting without editing a file |
| 🥊 | `goofppo eval my_run` | Let a run's checkpoints play each other, and rate them |
| 📦 | `goofppo export my_run --name "My Bot"` | Make a bot for RLBot |
| ⏱️ | `goofppo bench` | Measure the speed of this PC. `--retune` finds the fastest way to use it again |
| ✅ | `goofppo check -c FILE` | Check a config, and print every setting |
| 📈 | `tensorboard --logdir runs` | Charts |

## 🔧 Where to change things

| | Where | What |
|:-:|---|---|
| 📖 | [`configs/default.toml`](configs/default.toml) | **Every setting, explained.** 1v1 with rewards and the league |
| 🪞 | [`configs/self_play.toml`](configs/self_play.toml) | Plain self-play, the simplest and fastest |
| 🥅 | [`configs/goals_only.toml`](configs/goals_only.toml) | Paid for goals and nothing else |
| 💡 | [`configs/sil.toml`](configs/sil.toml) | League and self-imitation |
| 👥 | [`configs/teams.toml`](configs/teams.toml) · [`all_modes.toml`](configs/all_modes.toml) | 2v2 · one network for every mode |
| 🐣 | [`configs/small.toml`](configs/small.toml) | A small network for weak GPUs |
| 🍬 | [`crates/game/src/reward.rs`](crates/game/src/reward.rs) | Write your own rewards |
| 🗂️ | `runs/<name>/` | Checkpoints, metrics, and `changes.log` with every setting you changed |

Your own config only lists what it changes:

```toml
[run]
name = "my_run"

[rewards]
goal = 10.0
concede = -10.0
touch = 0.5
ball_to_goal = 0.5                                  # paid while the ball moves toward their goal
to_ball = { from = 0.1, to = 0.0, steps = 5e8 }     # fades out over 500M steps
```

➡️ [Configuration](docs/configuration.md) explains the options, the numbers on the dashboard and common errors.

## ⚡ Speed

1v1 self-play on a laptop with a Ryzen 7 7445HS and an RTX 4050. Each trainer ran alone.

| | Steps per second | Physics ticks per second |
|---|--:|--:|
| **GoofPPO** | **404,000** | **1,620,000** |
| [Bathysphere](https://github.com/NotFabii/Bathysphere) * | 259,000 | 1,030,000 |
| [buta-ppo](https://github.com/ButaMasta/buta-ppo) | 232,000 | 930,000 |
| [RocketForge](https://github.com/DevQuaxalotl/RocketForge) | 199,000 | 800,000 |
| [GigaLearnCPP](https://github.com/ZealanL/GigaLearnCPP-Leak) | 61,000 | 250,000 |

<sub>* With slightly different settings, where GoofPPO does 403,000. Bathysphere catches up with more cars, and is ahead at 16,384.</sub>

<details>
<summary><b>More results and settings</b></summary>

**By number of cars**, in steps per second. Bathysphere runs its physics on the GPU, so it gains the most,
and at 16,384 it is the faster one.

| | 2,048 | 4,096 | 8,192 | 16,384 |
|---|--:|--:|--:|--:|
| GoofPPO | 403,000 | 400,000 | 419,000 | 422,000 |
| Bathysphere | 259,000 | 338,000 | 403,000 | 441,000 |

**With Muon and 20% old opponents:** GoofPPO 362,000 and buta-ppo 207,000 steps per second.

**Settings**

| | GoofPPO, buta-ppo, RocketForge, GigaLearnCPP | Against Bathysphere |
|---|---|---|
| Network | shared 512 × 3, policy 512 × 2, critic 512 × 2, ReLU, about 1.7M parameters | the same |
| Normalized layers | yes | no |
| Batch | 2048 players × 64 decisions = 131,072 steps per update | 131,072 steps per update, so more cars means fewer decisions each |
| Learning | 2 epochs, minibatches of 16,384, learning rate 3e-4, entropy 0.01 | 2 epochs, minibatches of 16,384, Adam, self-play |
| Game | tick skip 8, 30% kickoffs and 70% random starts, episodes end after 10 s without a touch | tick skip 8, kickoffs only, episodes end after 150 s |
| Physics | RocketSim v3 (GoofPPO, RocketForge), 0.3.3 (buta-ppo), 2.1.1 C++ (GigaLearnCPP) | RocketSim v3 (GoofPPO), its own on the GPU (Bathysphere) |

- Every test ran twice, and GoofPPO's by number of cars four times. The numbers are the middle of 25 updates. GigaLearnCPP waits for games to finish, so its updates vary in
  size: its number is all steps divided by all time, scaled to 131,072 steps per update. The middle of its own
  readout was 72,000. Half-precision inference did not make it faster here.
- GoofPPO plays the next games while it learns from the last ones (`ppo.play_ahead`), the others take turns.
  Bots trained for 40M steps with and without it were about equally good, two of each.
- GoofPPO's bot sees more than twice as many inputs as when the others were first measured, which costs it some speed.
- buta-ppo and GigaLearnCPP were measured when GoofPPO first came out, and not again since.
- RocketForge ran in its `--lean` mode, without its training extras. With TF32 turned on it does 206,000. By default it uses
  an attention network.
- Bathysphere's own trainer was given the network and batch settings above. By default it uses others.
- Observations and rewards are similar, not identical. GoofPPO uses AdamW without weight decay, which equals Adam.
- Physics alone, without a network: 3.3 million ticks per second in 1v1.
- Every PC is different. Run `goofppo bench` for yours, with games and browsers closed.

</details>

## 🤖 Play against it

```
cargo build --release -p goofppo-bot
goofppo export my_run --name "My Bot"
```

Load `exports/My Bot` in [RLBot v5](https://rlbot.org). Optional lag correction comes from
[catSim](https://github.com/adventure-gpt/catsim-better-inputs): see [the guide](docs/rlbot.md).
Offline matches only. Never use bots in online matchmaking.

## 📚 More

[How it works](docs/how-it-works.md) · [Configuration](docs/configuration.md) ·
[Rewards, starts and observations](docs/extending.md) · [RLBot](docs/rlbot.md) ·
[Changelog](CHANGELOG.md)

Pull requests are welcome. Please run `cargo clippy --workspace --all-targets --release` and
`cargo test --workspace --release` first.

## 💜 Thanks

[RocketSim](https://github.com/ZealanL/RocketSim) by ZealanL,
[catsim-better-inputs](https://github.com/adventure-gpt/catsim-better-inputs),
[RLBot](https://rlbot.org) and [CubeCL](https://github.com/tracel-ai/cubecl).

[MIT](LICENSE-MIT) or [Apache 2.0](LICENSE-APACHE), as you prefer. Not affiliated with Psyonix or Epic Games.
