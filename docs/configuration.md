# Configuration

A config file only lists what it changes. Everything else keeps its default.
[`configs/default.toml`](../configs/default.toml) names and explains **every** setting.

Any setting can also be changed from the command line:

```
goofppo train -c configs/teams.toml --set run.name=fast_teams --set ppo.gamma=0.995
```

The settings you are most likely to touch:

| Setting | Default | |
|---|---|---|
| `run.name` | `"default"` | Where the run is saved. A new name starts a new run |
| `modes.1v1`, `2v2`, `3v3` | `1, 0, 0` | Share of the players in each mode |
| `rewards.*` | | What the bot is paid for. Below |
| `starts.*` | | Situations in which episodes begin |
| `model.shared` | `[512, 512, 512]` | Layers used by both the policy and the critic |
| `model.policy`, `critic` | `[512, 512]` | Layers of their own |
| `ppo.players` | `2048` | More is faster and smoother, and uses more memory |
| `ppo.horizon` | `64` | Decisions per player between updates |
| `ppo.epochs` | `2` | Passes over the data |
| `ppo.play_ahead` | `true` | Play the next games while learning from the last ones. Much faster |
| `ppo.learning_rate` | `3e-4` | |
| `ppo.gamma` | `0.993` | How far ahead the bot looks: about 10 seconds |
| `ppo.target_entropy` | `0.35` | How random the bot stays, 1 being fully random. Higher explores more |
| `game.tick_skip` | `8` | Physics ticks per decision, 120 ticks per second |

### Schedules

Settings marked `(S)` in `default.toml` accept a number, or a change over time:

```toml
[ppo]
gamma = { from = 0.99, to = 0.995, steps = 2e9 }                   # over the first 2 billion steps
learning_rate = { from = 3e-4, to = 1e-4, steps = 1e9, after = 1e9 } # between 1B and 2B
```

### Rewards

Goals should be worth far more than everything else together. The small rewards exist to get a new
bot moving, and are best faded out later:

```toml
[rewards]
to_ball = { from = 0.1, to = 0.0, steps = 5e8 }
```

Rewards for a *state*, such as facing the ball, are paid per second, so they do not depend on the tick
skip. Rewards for an *event*, such as a touch, are paid once.

With `zero_sum` on, each team also loses what the other team earns on average. `team_spirit` sets how
much teammates share.

**Never the same goal twice** (`repeat_loss`, off). Makes a goal worth less when it was scored like earlier
ones. Every goal gets three stamps: how the ball was last touched, the way it took, and how the chance came
about. With `repeat_loss = 0.9`, a goal whose stamps were all just used pays 10% of what a brand new one
pays, and the average goal still pays `goal`. The bot sees which stamps its team has used. Every episode
begins with a made-up list of them, so it has to keep all its ways to score. Let it learn to score first:

```toml
[rewards]
repeat_loss = { from = 0.0, to = 0.9, steps = 3e8, after = 2e8 }
```

The dashboard then shows how varied the goals are, and `goal_book.txt` in the run's folder lists when each
kind came up for the first time. Decide on it before you start a run: it changes what the bot sees. Bots
trained with it cannot be exported for RLBot yet, because the in-game bot does not keep track of its goals.

To add your own, see [Changing the game side](extending.md).

## Options in detail

**League and PFSP** (`[league]`, on). A bot that only plays its newest self can forget how to beat
older ones. A share of the players therefore faces saved versions. With `pick = "pfsp"`, the versions
that are hardest to beat come up most. These games also give the Elo rating.

**Self-imitation, SIL** (`[sil]`, off). Remembers moves that led to a goal and went better than the
critic expected, and trains on them again. It helps most when goals are rare: early on, or with only
goal rewards. Fade it out with a schedule once the bot scores regularly.

**Weight averaging, EMA** (`[ema]`, off). Keeps a smoothed copy of the network beside the real one.
Compare them in the game before relying on it: `goofppo export RUN --ema`.

**Muon** (`optimizer.kind = "muon"`, on). Updates the hidden layers with Muon, and the input and
output layers with AdamW. `"adamw"` uses AdamW for everything.

**KL target** (`ppo.target_kl`, off). Raises or lowers the learning rate so that every update changes
the policy by about the same amount. Try 0.01.

**Entropy target** (`ppo.target_entropy`, on). Steers the entropy bonus so that the bot stays this
random, where 1 is fully random. `ppo.entropy` is then the bonus it starts from, and it moves at most
10 times up or down from there. The default is 0.35. A high target early on, such as 0.6, can keep a new
bot from settling on anything. `target_entropy = 0.0` turns it off and leaves the bonus to `ppo.entropy`.
It can also change over time:

```toml
[ppo]
target_entropy = { from = 0.35, to = 0.3, steps = 5e9, after = 5e9 }
```

**Action delay** (`game.action_delay`, off). New actions take effect a few ticks late, as in the real
game.

## Reading the numbers

| Number | Healthy |
|---|---|
| Rating | Rises, quickly at first. It compares versions of this run only, starting at 0 |
| KL | About 0.005 to 0.02. Much higher: lower `learning_rate` |
| Clipped | 5 to 20 percent |
| Entropy | Falls toward `target_entropy` and stays near it. Raise the target if the bot stops trying new things |
| Explained | How well the critic predicts returns. Climbs toward 1 |
| Touches, goals, speed, time in air | How the bot actually plays. Trust these over the losses |

Ratings go up and down between updates. Judge a change over tens of millions of steps.

A *step* is one decision by one learning player. Old versions in the league are not counted.

## Notes

- The simulator covers standard soccar with the Octane hitbox.
- `[model]` and the largest team size cannot change in the middle of a run. Everything else can.
- One GPU per run.
- `max_seconds` ends long episodes, but the critic then fills in the rest. The bot does not learn that
  the clock matters.
- Physics results do not depend on the number of threads. GPU results can differ in the last digits
  between runs and drivers, so two runs with the same seed drift apart.

- The first minute of training on a new computer, or with a new network size, is slower: GoofPPO is
  finding out what is fastest there. It remembers that. See [Tuning itself](how-it-works.md#tuning-itself).

## Troubleshooting

| Message | |
|---|---|
| `no collision meshes in ...` | See [the README](../README.md#-get-started) |
| `holds a different network` | `[model]` or the team size changed. Use a new `run.name` |
| `training blew up` | Lower `ppo.learning_rate`, then start again. It continues from the last checkpoint |
| No GPU found | Update the graphics driver. `vulkaninfo` should list the GPU |
