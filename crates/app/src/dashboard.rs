//! The live terminal view, and the plain text one for logs and pipes.

use std::{
    collections::VecDeque,
    time::{Duration, Instant},
};

use anyhow::Result;
use ratatui::{
    DefaultTerminal, Frame,
    crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers},
    layout::{Constraint, Layout, Rect},
    style::{Color, Stylize},
    symbols::Marker,
    text::{Line, Span},
    widgets::{Axis, Block, BorderType, Chart, Dataset, GraphType, Padding, Paragraph},
};

use goofppo_game::Schedule;

use crate::{config::Config, hat::{self, Hat, Spot}, metrics::Row, trainer::Trainer};

const ACCENT: Color = Color::Cyan;
const KEEP: usize = 2000;
const SAVE_KEY_REST: Duration = Duration::from_secs(3);

pub enum Command {
    Save,
    Pause,
    Quit,
}

pub enum Dashboard {
    Live(Box<Live>),
    Plain { last: std::time::Instant },
}

pub struct Live {
    terminal: DefaultTerminal,
    title: String,
    notes: VecDeque<String>,
    history: Vec<(f64, Row)>,
    /// Which graph the second panel shows.
    graph: usize,
    paused: bool,
    /// When the save key was last seen down.
    save_key: Option<Instant>,
    hat: Hat,
}

/// 1234567 -> "1.23M"
pub fn short(n: f64) -> String {
    match n.abs() {
        a if a >= 1e9 => format!("{:.2}B", n / 1e9),
        a if a >= 1e6 => format!("{:.2}M", n / 1e6),
        a if a >= 1e4 => format!("{:.1}k", n / 1e3),
        a if a >= 100.0 || a == 0.0 => format!("{n:.0}"),
        a if a >= 1.0 => format!("{n:.2}"),
        a if a >= 1e-3 => format!("{n:.4}"),
        _ => format!("{n:.1e}"),
    }
}

pub fn clock(seconds: f64) -> String {
    let s = seconds as u64;
    if s >= 86400 { format!("{}d {}h", s / 86400, s / 3600 % 24) } else { format!("{}h {:02}m", s / 3600, s / 60 % 60) }
}

fn get(row: &Row, name: &str) -> f64 {
    row.iter().find(|(n, _)| *n == name).map_or(f64::NAN, |(_, v)| *v)
}

impl Dashboard {
    pub fn new(plain: bool, title: String, notes: Vec<String>) -> Result<Self> {
        if plain {
            notes.iter().for_each(|n| println!("{n}"));
            return Ok(Self::Plain { last: std::time::Instant::now() - Duration::from_secs(60) });
        }
        let terminal = ratatui::try_init()?;
        let mut live = Live { terminal, title, notes: notes.into(), history: Vec::new(), graph: 0, paused: false, save_key: None, hat: Hat::put_on() };
        live.wait()?;
        Ok(Self::Live(Box::new(live)))
    }

    pub fn note(&mut self, text: String) {
        match self {
            Self::Plain { .. } => println!("{text}"),
            Self::Live(l) => {
                l.notes.push_back(text);
                while l.notes.len() > 50 {
                    l.notes.pop_front();
                }
            }
        }
    }

    pub fn show(&mut self, trainer: &Trainer, row: &Row) -> Result<()> {
        match self {
            Self::Plain { last } => {
                if last.elapsed() >= Duration::from_secs(5) {
                    *last = std::time::Instant::now();
                    let rating = row.iter().find(|(n, _)| n.starts_with("league/rating")).map_or(String::new(), |(_, v)| format!("  rating {v:.0}"));
                    println!(
                        "{:>8} steps  {:>7}/s  reward {:>7}  goals/min {:.2}  kl {:.4}  entropy {:.2}{rating}",
                        short(trainer.state.step as f64),
                        short(get(row, "speed/steps_per_second")),
                        short(get(row, "game/reward_per_step")),
                        get(row, "game/goals_per_minute"),
                        get(row, "learn/kl"),
                        get(row, "learn/entropy"),
                    );
                }
            }
            Self::Live(l) => {
                l.history.push((trainer.state.step as f64, row.clone()));
                if l.history.len() > KEEP {
                    // Halve the detail of the older half, so graphs always cover the whole session.
                    let mut i = 0;
                    l.history.retain(|_| {
                        i += 1;
                        i > KEEP / 2 || i % 2 == 0
                    });
                }
                l.draw(trainer)?;
            }
        }
        Ok(())
    }

    /// Handle key presses without waiting. While paused, waits until something happens.
    pub fn commands(&mut self, trainer: &Trainer) -> Result<Vec<Command>> {
        let Self::Live(l) = self else { return Ok(Vec::new()) };
        let mut out = Vec::new();
        let mut save = false;
        while event::poll(Duration::from_millis(if l.paused { 200 } else { 0 }))? {
            let Event::Key(key) = event::read()? else { continue };
            if key.kind != KeyEventKind::Press {
                continue;
            }
            match key.code {
                KeyCode::Char('q') | KeyCode::Esc => out.push(Command::Quit),
                KeyCode::Char('c') if key.modifiers.contains(KeyModifiers::CONTROL) => out.push(Command::Quit),
                // Holding the key down repeats it, and must not save over and over.
                KeyCode::Char('s') => {
                    if l.save_key.replace(Instant::now()).is_none_or(|t| t.elapsed() > SAVE_KEY_REST) {
                        save = true;
                    }
                }
                KeyCode::Char('p') | KeyCode::Char(' ') => {
                    l.paused = !l.paused;
                    l.hat.pause(l.paused);
                    out.push(Command::Pause);
                }
                KeyCode::Right | KeyCode::Tab => l.graph += 1,
                KeyCode::Left => l.graph = l.graph.wrapping_sub(1),
                _ => {}
            }
            if !l.history.is_empty() {
                l.draw(trainer)?;
            }
            if !out.is_empty() {
                break;
            }
        }
        if save {
            out.insert(0, Command::Save);
        }
        Ok(out)
    }

    pub fn close(self) {
        if let Self::Live(l) = self {
            // The hat must not draw on the normal screen.
            drop(l);
            ratatui::restore();
        }
    }
}

fn panel(title: &str) -> Block<'_> {
    Block::bordered().border_type(BorderType::Rounded).border_style(Color::DarkGray).title(format!(" {title} ").fg(ACCENT).bold()).padding(Padding::horizontal(1))
}

/// The rows of the dashboard. The hat sits in the corner, as large as there is room for.
fn rows(area: Rect) -> ([Rect; 5], Option<Spot>) {
    let [head, top, middle, bottom, keys] =
        Layout::vertical([Constraint::Length(3), Constraint::Length(12), Constraint::Min(6), Constraint::Length(5), Constraint::Length(1)]).areas(area);
    let window = (area.width, area.height);
    let size = hat::SIZES.iter().position(|(w, h)| (middle.height + bottom.height) as usize >= *h && window.0 as usize >= 4 * w);
    let room = size.map_or(0, |s| hat::SIZES[s].0 as u16 + 1);
    let beside = |r: Rect| Rect { width: r.width - room, ..r };
    let (middle, bottom) = (beside(middle), beside(bottom));
    let spot = size.map(|size| Spot { x: middle.right() + 1, y: bottom.bottom() - hat::SIZES[size].1 as u16, size, window });
    ([head, top, middle, bottom, keys], spot)
}

impl Live {
    /// Something to look at until the first update is done.
    fn wait(&mut self) -> Result<()> {
        let Self { terminal, title, notes, hat, .. } = self;
        let mut spot = hat.screen();
        terminal.draw(|f| {
            let ([head, top, middle, ..], corner) = rows(f.area());
            *spot = corner;
            f.render_widget(Paragraph::new(Line::from("Getting ready. The first update takes longer, because it tunes itself for this GPU.").bold()).block(panel(title)), head);
            let lines: Vec<Line> = notes.iter().map(|n| Line::from(n.as_str())).collect();
            f.render_widget(Paragraph::new(lines).block(panel("Messages")), Rect { width: middle.width, ..top });
        })?;
        Ok(())
    }

    fn draw(&mut self, trainer: &Trainer) -> Result<()> {
        let Self { terminal, title, notes, history, graph, paused, hat, .. } = self;
        let mut names: Vec<&str> = history[history.len() - 1].1.iter().map(|(n, _)| *n).collect();
        // The header has the speed already, so begin with something else.
        let begin = names.iter().position(|n| *n == "game/goals_per_minute").unwrap_or(0);
        names.rotate_left(begin);
        *graph %= names.len();
        let mut spot = hat.screen();
        terminal.draw(|f| {
            let ([head, top, middle, bottom, keys], corner) = rows(f.area());
            *spot = corner;
            header(f, head, trainer, title, &history[history.len() - 1].1, *paused);
            tables(f, top, &history[history.len() - 1].1, &trainer.cfg);
            let [a, b] = Layout::horizontal([Constraint::Percentage(50); 2]).areas(middle);
            let first = if names.contains(&"league/rating_1v1") { "league/rating_1v1" } else { "game/reward_per_step" };
            plot(f, a, history, first);
            plot(f, b, history, names[*graph]);
            let shown = (bottom.height as usize).saturating_sub(2);
            let lines: Vec<Line> = notes.iter().skip(notes.len().saturating_sub(shown)).map(|n| Line::from(n.as_str())).collect();
            f.render_widget(Paragraph::new(lines).block(panel("Messages")), bottom);
            let hint = |k: &'static str, what: &'static str| [Span::from(k).fg(ACCENT).bold(), Span::from(what).dim()];
            let line: Vec<Span> = [hint(" s", " save   "), hint("p", " pause   "), hint("← →", " change graph   "), hint("q", " save and quit")].concat();
            f.render_widget(Line::from(line), keys);
        })?;
        Ok(())
    }
}

fn header(f: &mut Frame, area: Rect, trainer: &Trainer, title: &str, row: &Row, paused: bool) {
    let s = &trainer.state;
    let mut spans = vec![
        Span::from(title.to_string()).bold(),
        "   ".into(),
        format!("{} steps", short(s.step as f64)).fg(ACCENT).bold(),
        "   ".into(),
        format!("{} per second", short(get(row, "speed/steps_per_second"))).green().bold(),
        format!("   trained for {}", clock(s.seconds)).into(),
        format!("   last save {} steps ago", short(trainer.unsaved() as f64)).dim(),
    ];
    if paused {
        spans.push("   PAUSED".yellow().bold());
    }
    f.render_widget(Paragraph::new(Line::from(spans)).block(panel("GoofPPO")), area);
}

/// Numbers the tables leave out, because another one already says the same or they are plain
/// settings. The graphs and the logs have all of them.
fn hidden(name: &str, cfg: &Config) -> bool {
    match name {
        // In the header.
        "speed/steps_per_second" => true,
        // `kl` and `value_explained` cover these.
        "learn/clipped" | "learn/value_error" | "learn/return_scale" => true,
        _ if name.starts_with("goals/path") || name.starts_with("goals/setup") || matches!(name, "goals/given_away" | "goals/kinds_ever") => true,
        "learn/learning_rate" => cfg.ppo.target_kl <= 0.0 && matches!(cfg.ppo.learning_rate, Schedule::Fixed(_)),
        "learn/entropy_weight" => cfg.ppo.target_entropy == Schedule::Fixed(0.0) && matches!(cfg.ppo.entropy, Schedule::Fixed(_)),
        _ => false,
    }
}

/// One panel per metric group, `speed` last.
fn tables(f: &mut Frame, area: Rect, row: &Row, cfg: &Config) {
    let mut groups: Vec<(&str, Vec<(&str, f64)>)> = Vec::new();
    for (name, value) in row.iter().filter(|(n, _)| !hidden(n, cfg)) {
        let (group, name) = name.split_once('/').unwrap_or(("", name));
        match groups.iter_mut().find(|(g, _)| *g == group) {
            Some((_, rows)) => rows.push((name, *value)),
            None => groups.push((group, vec![(name, *value)])),
        }
    }
    groups.rotate_left(1);
    let areas = Layout::horizontal(groups.iter().map(|(g, _)| Constraint::Fill(if *g == "game" || *g == "learn" { 2 } else { 1 }))).split(area);
    for ((group, rows), area) in groups.iter().zip(areas.iter()) {
        let title = match *group {
            "game" => "Game",
            "learn" => "Learning",
            "league" => "League",
            "goals" => "Goals",
            "sil" => "Self-imitation",
            _ => "Speed",
        };
        let block = panel(title);
        let inner = block.inner(*area);
        f.render_widget(block, *area);
        // Long groups flow into a second column.
        let height = inner.height.max(1) as usize;
        let columns = Layout::horizontal(vec![Constraint::Fill(1); rows.len().div_ceil(height).max(1)]).spacing(2).split(inner);
        for (part, column) in rows.chunks(height).zip(columns.iter()) {
            let width = column.width as usize;
            let lines: Vec<Line> = part
                .iter()
                .map(|(name, value)| {
                    let name = if (*group, *name) == ("game", "speed") { "car speed".into() } else { name.replace('_', " ") };
                    let value = if value.is_nan() { "-".into() } else { short(*value) };
                    let gap = width.saturating_sub(name.len() + value.len()).max(1);
                    Line::from(vec![Span::from(name).dim(), " ".repeat(gap).into(), Span::from(value).bold()])
                })
                .collect();
            f.render_widget(Paragraph::new(lines), *column);
        }
    }
}

fn plot(f: &mut Frame, area: Rect, history: &[(f64, Row)], name: &str) {
    // Smooth a little, so the trend is visible through the noise.
    let mut smooth = f64::NAN;
    let points: Vec<(f64, f64)> = history
        .iter()
        .map(|(x, row)| (*x, get(row, name)))
        .filter(|(_, y)| y.is_finite())
        .map(|(x, y)| {
            smooth = if smooth.is_nan() { y } else { smooth + 0.15 * (y - smooth) };
            (x, smooth)
        })
        .collect();
    let title = name.replace(['/', '_'], " ");
    let Some((&first, &last)) = points.first().zip(points.last()) else {
        f.render_widget(Paragraph::new("no data yet").block(panel(&title)), area);
        return;
    };
    let (mut lo, mut hi) = points.iter().fold((f64::MAX, f64::MIN), |(a, b), p| (a.min(p.1), b.max(p.1)));
    let pad = ((hi - lo) * 0.1).max(hi.abs() * 1e-3).max(1e-9);
    (lo, hi) = (lo - pad, hi + pad);
    let data = [Dataset::default().marker(Marker::Braille).graph_type(GraphType::Line).style(ACCENT).data(&points)];
    let chart = Chart::new(data.to_vec())
        .block(panel(&title))
        .x_axis(Axis::default().style(Color::DarkGray).bounds([first.0, last.0.max(first.0 + 1.0)]).labels([short(first.0), short(last.0)]))
        .y_axis(Axis::default().style(Color::DarkGray).bounds([lo, hi]).labels([short(lo), short((lo + hi) / 2.0), short(hi)]));
    f.render_widget(chart, area);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tables_do_not_repeat_themselves() {
        let row: Row = vec![
            ("speed/steps_per_second", 200e3),
            ("speed/play_ms", 300.0),
            ("game/goals_per_minute", 0.5),
            ("game/speed", 900.0),
            ("learn/kl", 0.004),
            ("learn/clipped", 0.02),
            ("learn/learning_rate", 3e-4),
        ];
        let draw = |cfg: &Config| {
            let mut screen = ratatui::Terminal::new(ratatui::backend::TestBackend::new(120, 8)).unwrap();
            screen.draw(|f| tables(f, f.area(), &row, cfg)).unwrap();
            screen.backend().to_string()
        };
        let mut cfg = Config::default();
        let text = draw(&cfg);
        for (word, shown) in [("steps per second", false), ("clipped", false), ("learning rate", false), ("play ms", true), ("car speed", true), ("kl", true)] {
            assert_eq!(text.contains(word), shown, "{word}\n{text}");
        }
        // A learning rate that moves is worth watching.
        cfg.ppo.target_kl = 0.01;
        assert!(draw(&cfg).contains("learning rate"));
    }

    #[test]
    fn numbers_read_well() {
        let got: Vec<String> = [0.0, 1234567.0, 25600.0, 512.0, 3.25159, 0.0123, 0.00003].map(short).into();
        assert_eq!(got, ["0", "1.23M", "25.6k", "512", "3.25", "0.0123", "3.0e-5"]);
        assert_eq!((clock(3725.0), clock(90000.0)), ("1h 02m".into(), "1d 1h".into()));
    }
}
