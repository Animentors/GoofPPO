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
the player always attacks +Y. If you add a value, raise the matching size constant.

Networks trained before your change no longer fit, unless you teach `ObsLayout::before` where the old
values were. It does this for the jump and flip timers: networks from before them get those inputs with
zero weights when they are loaded. The test `both_teams_see_the_same_game` catches the
usual mistake of forgetting to turn a value for orange.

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
