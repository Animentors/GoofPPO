//! Everything Rocket League: the simulated environment and the exact observation and action
//! code that training and the in-game bot share.

pub mod action;
pub mod env;
pub mod judge;
pub mod obs;
pub mod physics;
pub mod reward;
pub mod schedule;
pub mod start;
pub mod view;

pub use env::{Env, EnvConfig};
pub use obs::ObsLayout;
pub use physics::{PADS, Team, load_meshes};
pub use schedule::Schedule;
pub use view::{CarView, FLIP_WINDOW, GameView, flip_left};

pub const TICKS_PER_SECOND: f32 = 120.0;

/// Name of the settings file in an exported bot.
pub const BOT_FILE: &str = "bot.json";

/// What the in-game bot needs to know besides the network.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct BotSettings {
    pub name: String,
    pub layout: ObsLayout,
    pub tick_skip: u32,
    pub action_delay: u32,
    pub mask_actions: bool,
    /// Always take the most likely action instead of drawing one.
    pub greedy: bool,
}
