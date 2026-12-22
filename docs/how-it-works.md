# How it works

## One update

1. **Play.** The players are split in four shifts. While the GPU picks actions for one, the CPU
   steps the physics of the others, so neither waits for long. This repeats `horizon` times. The GPU
   work of a decision is recorded once and replayed, which saves the CPU from describing it again
   every time, and the physics threads stay awake for the whole phase. The critic scores each
   position in the same pass.
2. **Judge.** The CPU turns those scores into advantages (GAE). A game that ran out of time counts the
   critic's estimate of what would have followed. A goal does not.
3. **Learn.** PPO goes over the data `epochs` times in shuffled minibatches.

Observations are written to GPU memory once, while playing, and stay there. Learning only sends row
numbers.

## The crates

| Crate | What it does |
|---|---|
| `game` | Physics batches (RocketSim), observations, actions, rewards, starts and episode limits |
| `model` | Network layout, checkpoint files, and CPU inference for the bot |
| `gpu` | The training step |
| `app` | The `goofppo` command: PPO, league, self-imitation, dashboard, export |
| `bot` | The program RLBot starts |

## The training step

There is no autodiff framework. The network is a few matrix multiplies, so `gpu` writes the forward
pass, the backward pass and the optimizers as compute kernels with
[CubeCL](https://github.com/tracel-ai/cubecl), which runs on Vulkan. The tests compare its gradients
with numerical ones computed on the CPU.

On GPUs with cooperative matrices (NVIDIA RTX, among others) the multiplies use half precision.
The weights and optimizer state stay in full precision, and gradients are scaled so small ones
survive.

## The network

Each hidden layer is a matrix multiply, an activation, and an RMS normalization. There are no bias
terms; a constant 1 in the observation does that job. SwiGLU computes `silu(a) * b` from two halves,
so a SwiGLU layer of 512 units has 1024 rows of weights.

**Muon** updates the hidden matrices. It makes each step close to orthogonal, so that no direction
dominates. The first layer and the output layers use **AdamW**, since their rows stand for inputs and
actions, where Muon's reasoning does not hold.

## The league

Every `league.save_every` steps the bot is saved as a new opponent. A share of the players faces one
of these versions, and only the bot's own side of such a match is trained on.

With `pfsp`, a version is chosen more often the lower the bot's chance to beat it:
`(1 - chance) ^ pfsp_power`. The goals of these matches also update an Elo rating, separately for
each mode. The first version is 0. Ratings compare versions within one run, not between runs.

## Self-imitation

When a team scores, its moves from the last `sil.seconds` are remembered, if things went better than
the critic expected. Every minibatch then includes some of them, with a loss that makes those moves
more likely. Moves the critic has caught up with stop counting by themselves.

## Return normalization

Rewards can be any size. The critic learns returns divided by their running RMS, so
`learning_rate` and `value` do not have to change with the rewards.
