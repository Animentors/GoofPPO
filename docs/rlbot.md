# Playing in Rocket League

GoofPPO exports bots for [RLBot v5](https://rlbot.org).

## Export

```
cargo build --release -p goofppo-bot
goofppo export my_run --name "My Bot"
```

This makes `exports/My Bot` with everything the bot needs:

| File | What it is |
|---|---|
| `goofppo-bot.exe` | The bot program. The same one for every model |
| `model.safetensors` | The network |
| `bot.json` | Tick skip, observation layout and similar facts it was trained with |
| `bot.toml` | What RLBot shows and starts. Yours to edit; exporting again leaves it alone |

In RLBot, choose **Add > Load folder** and pick that folder.

`--ema` uses the smoothed weights, if the run saved them. `--greedy` always takes the most likely
action. Without it the bot draws from its policy, as it did while training.

## Lag and wrong flags

What RLBot tells a bot differs from what the bot saw in training. Packets arrive a tick or more
late, and some flags, such as whether a flip is still available, are sometimes wrong. The bot
fixes this with [catSim input correction](https://github.com/adventure-gpt/catsim-better-inputs):
it simulates the match alongside the game, repairs the flags, and predicts the moment at which
its next input will take effect.

catSim needs data from your own copy of Rocket League. It is not included here, and it must not be
shared. Make it once per computer, following
[its instructions](https://github.com/adventure-gpt/catsim-better-inputs#readme):

```
pip install "catsim-better-inputs[dump]"
python -m catsim_better_inputs.setup --keys path/to/keys.txt
```

Then copy the `catsim_data` folder it makes into the exported bot's folder. When a match starts,
the bot prints `catSim input correction is on`. Without the folder it plays from RLBot's packets
as they are.

If you trained with `game.action_delay`, the corrector takes it into account, so the delay is not
corrected twice.

## If something is wrong

| What happens | Why |
|---|---|
| "could not reach RLBot" | The bot was started by hand. Let RLBot start it |
| "do not belong together" | `model.safetensors` and `bot.json` come from different exports. Export again |
| It stands still | It only plays while the clock runs. Look for an error in RLBot's log |
| It plays much worse than its rating suggests | Try the correction above, and check that nothing limits the game below 120 FPS |
