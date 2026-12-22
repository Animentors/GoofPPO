<p align="center">
  <img src="assets/banner.svg" alt="GoofPPO: Rocket League bots, trained from zero on your own PC" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/100%25-Rust-ff9b3d?style=for-the-badge&logo=rust&logoColor=white&labelColor=1b1147" alt="100% Rust">
  <img src="https://img.shields.io/badge/GPU-Vulkan-ff5d6c?style=for-the-badge&logo=vulkan&logoColor=white&labelColor=1b1147" alt="Runs on Vulkan">
  <img src="https://img.shields.io/badge/Physics-RocketSim_v3-5b1f8a?style=for-the-badge&labelColor=1b1147" alt="RocketSim v3 physics">
  <img src="https://img.shields.io/badge/Plays_in-RLBot_v5-4fe3ff?style=for-the-badge&labelColor=1b1147" alt="RLBot v5">
  <img src="https://img.shields.io/badge/License-MIT_or_Apache_2.0-fff1a8?style=for-the-badge&labelColor=1b1147" alt="MIT or Apache 2.0">
</p>

<p align="center">
  <b>One program. One command. No Python, no PyTorch, no CUDA toolkit.</b><br>
  <a href="#-get-started">Get started</a> ·
  <a href="#-commands">Commands</a> ·
  <a href="#-where-to-change-things">Configs</a> ·
  <a href="#-speed">Speed</a> ·
  <a href="#-play-against-it">Play against it</a>
</p>

```mermaid
flowchart LR
    A["🚗 <b>Play</b><br>RocketSim v3<br>on every CPU core"] --> B["🧠 <b>Judge</b><br>critic + GAE"]
    B --> C["⚡ <b>Learn</b><br>PPO with Muon<br>on the GPU"]
    C --> A
    C -.-> D["🏆 <b>League</b><br>old versions<br>+ Elo rating"]
    D -.-> A
    style A fill:#4fe3ff,stroke:#1b1147,color:#1b1147
    style B fill:#fff1a8,stroke:#1b1147,color:#1b1147
    style C fill:#ff9b3d,stroke:#1b1147,color:#1b1147
    style D fill:#ff5d6c,stroke:#1b1147,color:#ffffff
```

| | In the box |
|:-:|---|
| 🎯 | **Starter rewards** that get a new bot driving, touching and scoring. Change them in one place |
| 🏆 | **PFSP league**: plays its old selves, mostly the ones that still beat it, and gets an Elo rating |
| 💡 | **Muon + AdamW**, SwiGLU, LeakyReLU, RMS norm. Half precision where the GPU is good at it |
| 🔁 | **Switches** for self-imitation (SIL), weight averaging (EMA), a KL target and schedules |
| 👥 | **1v1, 2v2, 3v3**, or all three in one network |
| 💾 | **Stop whenever you like.** The same command continues where it left off |

## 🚀 Get started

You need 64-bit Windows or Linux, a CPU from about 2015 or later (AVX2), a GPU with a current Vulkan driver,
and [Rust](https://rustup.rs) 1.95+. Developed on Windows 11; Linux is not tested yet.

**1. Build**

```
git clone <this repository>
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
| ⏱️ | `goofppo bench` | Measure the speed of this PC |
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

Same laptop (Ryzen 7 7445HS, RTX 4050 6 GB), same settings, 1v1. Each trainer ran **alone**, twice.

| 🥊 Self-play, Adam | **GoofPPO** | [buta-ppo](https://github.com/ButaMasta/buta-ppo) | [GigaLearnCPP](https://github.com/ZealanL/GigaLearnCPP-Leak) |
|---|:-:|:-:|:-:|
| **Steps per second** | 🟩 **257,000** | 🟨 232,000 | 🟥 61,000 |
| Physics ticks per second, while training | **1,030,000** | 930,000 | 250,000 |
| Playing, per update | **252 ms** | 268 ms | 860 ms |
| Learning, per update | **257 ms** | 295 ms | 1,270 ms |

| 🏆 Muon, 20% old opponents | **GoofPPO** | buta-ppo | GigaLearnCPP |
|---|:-:|:-:|:-:|
| **Steps per second** | 🟩 **221,000** | 🟨 207,000 | not available |
| Physics ticks per second, while training | **1,050,000** | 920,000 | |

<details>
<summary><b>Settings used</b>, and how it was measured</summary>

| | |
|---|---|
| Network | shared 512 × 3, policy 512 × 2, critic 512 × 2, ReLU, normalized layers, about 1.7M parameters |
| Batch | 2048 players × 64 decisions = 131,072 steps per update |
| Learning | 2 epochs, minibatches of 16,384, learning rate 3e-4, entropy 0.01 |
| Game | tick skip 8, 30% kickoffs and 70% random starts, episodes end after 10 s without a touch |
| Physics | RocketSim v3 (GoofPPO), 0.3.3 (buta-ppo), 2.1.1 C++ (GigaLearnCPP) |

- The numbers for GoofPPO and buta-ppo are the middle of 25 updates. GigaLearnCPP waits for games to finish, so
  its updates vary in size: its number is all steps divided by all time, scaled to 131,072 steps per update. The
  middle of its own readout was 72,000. Half-precision inference did not make it faster here.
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
[Rewards, starts and observations](docs/extending.md) · [RLBot](docs/rlbot.md)

Pull requests are welcome. Please run `cargo clippy --workspace --all-targets --release` and
`cargo test --workspace --release` first.

## 💜 Thanks

[RocketSim](https://github.com/ZealanL/RocketSim) by ZealanL,
[catsim-better-inputs](https://github.com/adventure-gpt/catsim-better-inputs),
[RLBot](https://rlbot.org) and [CubeCL](https://github.com/tracel-ai/cubecl).

[MIT](LICENSE-MIT) or [Apache 2.0](LICENSE-APACHE), as you prefer. Not affiliated with Psyonix or Epic Games.
