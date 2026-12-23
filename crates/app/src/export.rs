//! Makes a folder that RLBot v5 can load.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use goofppo_game::{BOT_FILE, BotSettings};
use goofppo_model::{NetSpec, load_fitting, save_weights};

use crate::play::Bot;

const BOT_EXE: &str = if cfg!(windows) { "goofppo-bot.exe" } else { "goofppo-bot" };

pub fn export(from: &Path, name: Option<String>, out: &Path, ema: bool, greedy: bool) -> Result<()> {
    let bot = Bot::load(from)?;
    let name = name.unwrap_or_else(|| bot.config.run.name.clone());
    ensure!(
        !name.is_empty() && name.chars().all(|c| c.is_alphanumeric() || " -_.".contains(c)) && !name.starts_with('.'),
        "`{name}` cannot be a folder name; use letters, numbers, spaces, dots, dashes and underscores"
    );
    let layout = bot.config.layout();
    // Without its own goals to look at, it would play as if every goal was its first.
    ensure!(!layout.variety, "{} was trained with rewards.repeat_loss, and the in-game bot cannot keep track of its goals yet", bot.name);
    let (spec, weights): (NetSpec, _) = if ema {
        let path = from.join("ema.safetensors");
        ensure!(path.is_file(), "this checkpoint has no smoothed weights; turn on [ema] while training");
        load_fitting(&path, &layout.before())?
    } else {
        (bot.spec.clone(), bot.weights)
    };
    let program = std::env::current_exe()?.with_file_name(BOT_EXE);
    ensure!(program.is_file(), "{} is missing. Build it with `cargo build --release -p goofppo-bot`.", program.display());

    let dir = out.join(&name);
    std::fs::create_dir_all(&dir)?;
    save_weights(&dir.join("model.safetensors"), &spec, &weights)?;
    let game = &bot.config.game;
    let settings = BotSettings {
        name: name.clone(),
        layout,
        tick_skip: game.tick_skip,
        action_delay: game.action_delay,
        mask_actions: game.mask_actions,
        greedy,
    };
    std::fs::write(dir.join(BOT_FILE), serde_json::to_string_pretty(&settings)?)?;
    std::fs::copy(&program, dir.join(BOT_EXE)).with_context(|| format!("could not replace {BOT_EXE}; is the bot still in a match?"))?;
    let toml = dir.join("bot.toml");
    // Keep a file the user may have edited.
    if !toml.exists() {
        std::fs::write(&toml, bot_toml(&name, layout.max_team, &bot.name))?;
    }
    println!("Exported {} to {}", bot.name, dir.display());
    println!("In RLBot, choose Add > Load folder and pick that folder.");
    if !dir.join("catsim_data").is_dir() {
        println!("Optional: copy your catsim_data folder into it for lag correction (see docs/rlbot.md).");
    }
    Ok(())
}

fn bot_toml(name: &str, max_team: usize, source: &str) -> String {
    let id: String = name.to_lowercase().chars().map(|c| if c.is_alphanumeric() { c } else { '-' }).collect();
    let tags = if max_team == 1 { "[\"1v1\"]" } else { "[\"1v1\", \"teamplay\"]" };
    format!(
        r#"#:schema https://rlbot.org/schemas/agent.json

[settings]
name = "{name}"
agent_id = "goofppo/{id}"
run_command = "{BOT_EXE}"
run_command_linux = "./goofppo-bot"
hivemind = false

[details]
description = "Trained with GoofPPO ({source})"
developer = ""
language = "rust"
tags = {tags}
"#
    )
}

#[cfg(test)]
mod tests {
    #[test]
    fn bot_toml_is_valid() {
        let text = super::bot_toml("My Bot 1.0", 3, "main 1.2B");
        let parsed: toml::Table = toml::from_str(&text).unwrap();
        assert_eq!(parsed["settings"]["agent_id"].as_str(), Some("goofppo/my-bot-1-0"));
        assert_eq!(parsed["details"]["tags"].as_array().unwrap().len(), 2);
    }
}
