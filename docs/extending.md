# Changing the game side

Rewards, observations, actions and starts are ordinary Rust in `crates/game`. Nothing there touches
the GPU, and after a change only the small crates are rebuilt.

## A new reward

All of it happens in [`crates/game/src/reward.rs`](../crates/game/src/reward.rs):

1. Add a field to `RewardConfig`, and give it a value in `Default`. Use `0.0` so nobody's run changes.
2. Add the same field to `Weights`, and copy it in `RewardConfig::at`.
3. Pay it in `pay`. Things that describe a *state* are multiplied by `seconds`, so they do not
   depend on the tick skip. Things that *happen* are paid once.
4. Add a line to `configs/default.toml`. A test fails if a setting is missing there.

`pay` receives a `GameView` (positions, speeds, boost, pads) and one `CarEvents` per car (touches,
pickups, bumps, demos). Team spirit and zero-sum are applied afterwards to whatever you paid.

## A new start

In [`start.rs`](../crates/game/src/start.rs), add a weight to `StartConfig` and a branch to `reset`.
`Placer` places cars and the ball, and `free_spot` finds a place that is not taken. Use `side`, which
is 1 or -1, so that both teams get the situation equally often.

## Observations

[`obs.rs`](../crates/game/src/obs.rs) writes the observation in field coordinates that are turned so
the player always attacks +Y. The bot sees:

- **Ball**: position, speed, spin, distance to both goals, and how fast it moves toward the other goal.
- **Every car**: position, speed, spin, direction, boost, handbrake, what is left of its jump and flip, how
  it stands to the ball, the surface it touches, and when it will land.
- **Its own car**, on top of that: its last action, the ball and the goal from its own seat, and the room
  to the walls and the ceiling.
- **Other cars**, on top of that: where they are from its own seat, what the ball looks like from theirs,
  how fast they close in, and how far they are from the goal they attack.
- **Boost pads**: when each is back, how far it is, and who can get there first.
- **Changes** of position and speed since the last decision, and whether the ball waits for a kickoff.
- **Goals**, only with `rewards.repeat_loss`: how its team scored lately, and what the next goal would
  count as.

That is 267 numbers in 1v1, or 316 with the goals.

If you add a value, raise the matching size constant. Networks trained before the change no longer fit,
unless the new values are a `Part` of their own that older layouts go without. `before` then says where
the old values are, and the new inputs start at zero weight, so the network plays the same until it learns
to use them. The test `both_teams_see_the_same_game` catches the usual mistake of forgetting to turn a value
for orange.

The exported bot uses the same code, so there is no second version to keep up to date. Rebuild it
with `cargo build --release -p goofppo-bot` before exporting.

## Actions

[`action.rs`](../crates/game/src/action.rs) builds a table of 90 actions. `mask` hides those that do
nothing at the moment. The bits fit up to 96 actions.

## Checking your change

```
cargo test --release -p goofppo-game
```

The simulator tests need the collision meshes. Without them they pass without checking anything. If
the meshes are not in `collision_meshes`, set `GOOFPPO_MESHES` to their folder.
