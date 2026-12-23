//! The in-game bot. RLBot starts it in the folder made by `goofppo export`.

mod eyes;

use std::{path::Path, sync::Arc};

use anyhow::{Context, Result, ensure};
use fastrand::Rng;
use goofppo_game::{BOT_FILE, BotSettings, GameView, action};
use goofppo_model::{CpuNet, load_weights};
use rlbot::{
    RLBotConnection,
    agents::{BotAgent, run_bot_agents},
    flat::{ControllableInfo, ControllerState, FieldInfo, GamePacket, MatchConfiguration, MatchPhase, PlayerInput},
    util::{AgentEnvironment, PacketQueue},
};

use crate::eyes::Eyes;

struct Bot {
    me: usize,
    net: CpuNet,
    settings: BotSettings,
    eyes: Eyes,
    rng: Rng,
    obs: Vec<f32>,
    held: action::Controls,
    /// Frame and view of the last decision of this round.
    before: Option<(u32, GameView)>,
    /// Frame at which the next decision is due.
    due: u32,
    last_frame: u32,
    too_many_cars: bool,
}

fn load() -> Result<(CpuNet, BotSettings)> {
    let settings = std::fs::read_to_string(BOT_FILE).with_context(|| format!("no {BOT_FILE} here; run this from an exported bot's folder"))?;
    let settings: BotSettings = serde_json::from_str(&settings)?;
    let (spec, weights) = load_weights(Path::new("model.safetensors"))?;
    ensure!(spec.obs == settings.layout.padded(), "model.safetensors and {BOT_FILE} do not belong together");
    Ok((CpuNet { spec, weights }, settings))
}

impl BotAgent for Bot {
    fn new(_: u32, info: ControllableInfo, _: Arc<MatchConfiguration>, field: Arc<FieldInfo>, _: &mut PacketQueue) -> Self {
        let (net, settings) = load().expect("the bot's files are readable");
        let me = info.index as usize;
        Self {
            me,
            eyes: Eyes::new(me, &settings, &field),
            obs: vec![0.0; net.spec.obs],
            net,
            settings,
            rng: Rng::new(),
            held: action::Controls::default(),
            before: None,
            due: 0,
            last_frame: 0,
            too_many_cars: false,
        }
    }

    fn tick(&mut self, packet: &GamePacket, queue: &mut PacketQueue) {
        let info = &packet.match_info;
        let frame = info.frame_num;
        if packet.players.len() <= self.me || packet.balls.is_empty() {
            return;
        }
        // The tracker wants every packet, even between decisions.
        self.eyes.see(packet);
        let playing = matches!(info.match_phase, MatchPhase::Kickoff | MatchPhase::Active);
        if !playing {
            self.held = action::Controls::default();
            self.before = None;
            self.due = frame;
        } else if frame >= self.due || frame < self.last_frame {
            if let Some(mut view) = self.eyes.view(packet) {
                // Changes are per decision. After a long gap they would say nothing.
                let skip = self.settings.tick_skip;
                if let Some((then, before)) = &self.before
                    && (1..=3 * skip).contains(&frame.wrapping_sub(*then))
                    && before.cars.len() == view.cars.len()
                {
                    view.compare(before, skip as f32 / (frame - then) as f32);
                }
                let team = view.cars.iter().filter(|c| c.orange).count().max(view.cars.iter().filter(|c| !c.orange).count());
                if team > self.settings.layout.max_team && !self.too_many_cars {
                    self.too_many_cars = true;
                    eprintln!("This model was trained for {0}v{0}. It only sees the players closest to the ball.", self.settings.layout.max_team);
                }
                let car = &view.cars[self.me];
                self.settings.layout.write(&view, self.me, &self.held, &mut self.obs);
                let mask = action::mask(car, self.settings.mask_actions);
                let rng = (!self.settings.greedy).then_some(&mut self.rng);
                let pick = self.net.act(&self.obs, |a| action::is_allowed(&mask, a), rng);
                self.held = action::controls(pick);
                self.before = Some((frame, view));
            }
            // Keep the rhythm after a late packet, but never try to catch up.
            let next = self.due + self.settings.tick_skip;
            self.due = if next > frame && next <= frame + self.settings.tick_skip { next } else { frame + self.settings.tick_skip };
        }
        self.last_frame = frame;
        self.eyes.sent(&self.held);
        let c = &self.held;
        queue.push(PlayerInput {
            player_index: self.me as u32,
            controller_state: ControllerState {
                throttle: c.throttle,
                steer: c.steer,
                pitch: c.pitch,
                yaw: c.yaw,
                roll: c.roll,
                jump: c.jump,
                boost: c.boost,
                handbrake: c.handbrake,
                use_item: false,
            },
        });
    }
}

fn main() -> Result<()> {
    let (_, settings) = load()?;
    let env = AgentEnvironment::from_env();
    let agent_id = env.agent_id.unwrap_or_else(|| format!("goofppo/{}", settings.name));
    println!("{} is connecting to RLBot", settings.name);
    let connection = RLBotConnection::new(&env.server_addr).context("could not reach RLBot")?;
    run_bot_agents::<Bot>(agent_id, false, true, connection).context("the connection to RLBot broke")
}
