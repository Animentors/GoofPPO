//! A propeller hat in ASCII that spins in the corner of the dashboard while the bot trains.

use std::{
    f32::consts::{PI, TAU},
    io::{Write, stdout},
    sync::{Arc, Mutex, MutexGuard, atomic::{AtomicBool, Ordering}},
    thread::JoinHandle,
    time::Duration,
};

use ratatui::crossterm::{cursor::MoveTo, queue, style::{Color, Print, ResetColor, SetForegroundColor}};

/// Columns and rows, for large and for ordinary windows.
pub const SIZES: [(usize, usize); 2] = [(34, 17), (26, 13)];
/// Frames until everything is back where it began.
pub const FRAMES: usize = 96;
const PACE: Duration = Duration::from_millis(66);

/// From dark to bright.
const INK: &[u8] = b" .,:;-=+rxjeTSqAG8NB@";
/// Rays per character, across and down.
const FINE: (usize, usize) = (3, 6);
const RED: Vec3 = [1.0, 0.16, 0.13];
const YELLOW: Vec3 = [1.0, 0.82, 0.1];
const BLUE: Vec3 = [0.2, 0.45, 1.0];
const GREEN: Vec3 = [0.15, 0.85, 0.3];

type Vec3 = [f32; 3];

/// One character and its colour. A space where there is no hat.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cell {
    pub ink: char,
    pub color: [u8; 3],
}

fn dot(a: Vec3, b: Vec3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn add(a: Vec3, b: Vec3, t: f32) -> Vec3 {
    [a[0] + b[0] * t, a[1] + b[1] * t, a[2] + b[2] * t]
}
fn unit(a: Vec3) -> Vec3 {
    let n = dot(a, a).sqrt().max(1e-9);
    [a[0] / n, a[1] / n, a[2] / n]
}
fn turned(p: Vec3, angle: f32) -> Vec3 {
    let (s, c) = angle.sin_cos();
    [p[0] * c + p[2] * s, p[1], p[2] * c - p[0] * s]
}

/// About how far `p` is from an ellipsoid around the origin.
fn ellipsoid(p: Vec3, r: Vec3) -> f32 {
    let scaled = [p[0] / r[0], p[1] / r[1], p[2] / r[2]];
    let twice = [scaled[0] / r[0], scaled[1] / r[1], scaled[2] / r[2]];
    let k = dot(scaled, scaled).sqrt();
    k * (k - 1.0) / dot(twice, twice).sqrt().max(1e-6)
}

#[derive(Clone, Copy, PartialEq)]
enum Part {
    Dome,
    Band,
    Stem,
    Blade(bool),
}

/// Distance to the hat, and what is closest. `spin` turns the propeller, up is +Y.
fn hat(p: Vec3, spin: f32) -> (f32, Part) {
    let mut best = (ellipsoid(p, [1.0, 0.92, 1.0]).max(-p[1]), Part::Dome);
    let mut add_part = |d: f32, part| {
        if d < best.0 {
            best = (d, part);
        }
    };
    // A rounded band around the head.
    let ring = (p[0].hypot(p[2]) - 0.99, p[1] - 0.02);
    add_part((ring.0.abs() - 0.03).max(0.0).hypot((ring.1.abs() - 0.09).max(0.0)) - 0.05, Part::Band);
    let around = p[0].hypot(p[2]);
    add_part((around - 0.05).max((p[1] - 1.05).abs() - 0.2), Part::Stem);
    add_part(ellipsoid([p[0], p[1] - 1.27, p[2]], [0.12, 0.1, 0.12]), Part::Stem);
    let q = turned([p[0], p[1] - 1.22, p[2]], spin);
    for right in [false, true] {
        let side = if right { 1.0 } else { -1.0 };
        let mut b = [q[0] - side * 0.58, q[1], q[2]];
        // The blades are tilted against each other, like real ones.
        let (s, c) = (side * 0.55f32).sin_cos();
        b = [b[0], b[1] * c - b[2] * s, b[2] * c + b[1] * s];
        add_part(ellipsoid(b, [0.52, 0.05, 0.2]) * 0.6, Part::Blade(right));
    }
    best
}

/// Colour of the hat along a ray, or nothing.
fn look(from: Vec3, way: Vec3, spin: f32, turn: f32) -> Option<Vec3> {
    let mut far = 0.0;
    for _ in 0..70 {
        let p = add(from, way, far);
        let (d, part) = hat(p, spin);
        if d < 0.004 {
            let e = 0.004;
            let slope = |i: usize| {
                let (mut a, mut b) = (p, p);
                a[i] += e;
                b[i] -= e;
                hat(a, spin).0 - hat(b, spin).0
            };
            let n = unit([slope(0), slope(1), slope(2)]);
            let light = unit([-0.55, 0.75, 0.6]);
            let shine = dot(unit(add(light, way, -1.0)), n).max(0.0).powi(45);
            let lit = 0.2 + 0.8 * dot(n, light).max(0.0) + 0.12 * n[2].max(0.0);
            let (color, gloss) = match part {
                Part::Dome => {
                    let q = turned(p, turn);
                    let slice = (q[0].atan2(q[2]) / TAU + 0.5) * 8.0;
                    let edge = (slice - slice.round()).abs() * q[0].hypot(q[2]);
                    let color = [RED, YELLOW, BLUE, GREEN][slice as usize % 4];
                    // Dark seams between the panels.
                    (if edge < 0.035 { color.map(|c| c * 0.3) } else { color }, 0.45)
                }
                Part::Band => (RED.map(|c| c * 0.8), 0.3),
                Part::Stem => ([0.95, 0.95, 1.0], 0.6),
                Part::Blade(true) => (YELLOW, 0.5),
                Part::Blade(false) => (RED, 0.5),
            };
            return Some(color.map(|c| (c * lit + shine * gloss).min(1.0)));
        }
        far += d;
        if far > 8.0 {
            break;
        }
    }
    None
}

/// Frame `at` of the loop, row by row.
pub fn frame(at: usize, (width, height): (usize, usize)) -> Vec<Cell> {
    let t = (at % FRAMES) as f32 / FRAMES as f32;
    // The propeller makes six turns while the hat makes half of one, after which its colours repeat.
    let (spin, turn) = (t * 6.0 * TAU, t * PI);
    // From a little above the hat.
    let (s, c) = 0.36f32.sin_cos();
    let way = [0.0, -s, -c];
    let (across, up) = ([1.0, 0.0, 0.0], [0.0, c, -s]);
    let middle = [0.0, 0.58, 0.0];
    // A character is twice as high as it is wide.
    let step = 2.5 / width as f32;
    let mut cells = Vec::with_capacity(width * height);
    for row in 0..height {
        for column in 0..width {
            let (mut sum, mut hits) = ([0.0f32; 3], 0);
            for i in 0..FINE.0 * FINE.1 {
                let x = column as f32 + ((i % FINE.0) as f32 + 0.5) / FINE.0 as f32 - width as f32 / 2.0;
                let y = height as f32 / 2.0 - row as f32 - ((i / FINE.0) as f32 + 0.5) / FINE.1 as f32;
                let from = add(add(add(middle, way, -4.0), across, x * step), up, y * 2.0 * step);
                if let Some(color) = look(from, way, spin, turn) {
                    sum = add(sum, color, 1.0);
                    hits += 1;
                }
            }
            let cover = hits as f32 / (FINE.0 * FINE.1) as f32;
            let color = sum.map(|c| c / hits.max(1) as f32);
            let bright = (0.35 * color[0] + 0.45 * color[1] + 0.2 * color[2]).max(0.75 * color.into_iter().fold(0.0, f32::max));
            let ink = INK[((bright * cover).sqrt() * (INK.len() - 1) as f32).round() as usize];
            cells.push(Cell { ink: ink as char, color: color.map(|c| (c.powf(0.7) * 255.0) as u8) });
        }
    }
    cells
}

/// Where the hat is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spot {
    pub x: u16,
    pub y: u16,
    /// Which of [`SIZES`].
    pub size: usize,
    /// The window at that time. It is cleared when this changes.
    pub window: (u16, u16),
}

type Place = Option<Spot>;

/// Keeps the hat spinning between two updates of the dashboard.
pub struct Hat {
    /// Only whoever holds this may write to the screen.
    place: Arc<Mutex<Place>>,
    spins: Arc<AtomicBool>,
    worn: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Hat {
    pub fn put_on() -> Self {
        let (place, spins, worn) = (Arc::new(Mutex::new(None)), Arc::new(AtomicBool::new(true)), Arc::new(AtomicBool::new(true)));
        let (p, s, w) = (place.clone(), spins.clone(), worn.clone());
        Self { place, spins, worn, thread: std::thread::Builder::new().name("hat".into()).spawn(move || spin(&p, &s, &w)).ok() }
    }

    /// Take the screen, and say where the hat goes. The dashboard has to leave that spot empty.
    pub fn screen(&self) -> MutexGuard<'_, Place> {
        self.place.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn pause(&self, paused: bool) {
        self.spins.store(!paused, Ordering::Relaxed);
    }
}

impl Drop for Hat {
    fn drop(&mut self) {
        self.worn.store(false, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn spin(place: &Mutex<Place>, spins: &AtomicBool, worn: &AtomicBool) {
    let mut frames = Vec::with_capacity(FRAMES);
    for at in 0..FRAMES {
        if !worn.load(Ordering::Relaxed) {
            return;
        }
        frames.push(SIZES.map(|size| frame(at, size)));
    }
    let (mut at, mut shown): (usize, Option<(Place, usize)>) = (0, None);
    while worn.load(Ordering::Relaxed) {
        {
            let place = place.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(Spot { x, y, size, .. }) = *place {
                // Only what has changed, unless the window was cleared for a new size.
                let before = shown.filter(|(p, _)| *p == *place).map(|(_, at)| &frames[at][size]);
                let mut out = Vec::with_capacity(16 << 10);
                let _ = paint(&mut out, &frames[at][size], before, x, y, SIZES[size].0);
                let mut screen = stdout().lock();
                let _ = screen.write_all(&out).and_then(|_| screen.flush());
                shown = Some((*place, at));
            } else {
                shown = None;
            }
        }
        std::thread::sleep(PACE);
        if spins.load(Ordering::Relaxed) {
            at = (at + 1) % FRAMES;
        }
    }
}

fn paint(out: &mut Vec<u8>, cells: &[Cell], before: Option<&Vec<Cell>>, x: u16, y: u16, width: usize) -> std::io::Result<()> {
    let mut last = usize::MAX - 1;
    for (i, cell) in cells.iter().enumerate() {
        if before.is_some_and(|b| b[i] == *cell) {
            continue;
        }
        if i != last + 1 || i % width == 0 {
            queue!(out, MoveTo(x + (i % width) as u16, y + (i / width) as u16))?;
        }
        let [r, g, b] = cell.color;
        queue!(out, SetForegroundColor(Color::Rgb { r, g, b }), Print(cell.ink))?;
        last = i;
    }
    if !out.is_empty() {
        // The dashboard counts on finding plain colours.
        queue!(out, ResetColor)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_hat_spins_in_a_loop() {
        for (width, height) in SIZES {
            let first = frame(0, (width, height));
            assert_eq!(first.len(), width * height);
            assert_eq!(first, frame(FRAMES, (width, height)));
            assert_ne!(first, frame(1, (width, height)));
            // It fits: nothing solid is cut off at the edge.
            for at in 0..FRAMES {
                let cells = frame(at, (width, height));
                let faint = |c: Cell| " .,:;".contains(c.ink);
                assert!((0..width).all(|x| faint(cells[x]) && faint(cells[(height - 1) * width + x])), "frame {at}");
                assert!((0..height).all(|y| faint(cells[y * width]) && faint(cells[(y + 1) * width - 1])), "frame {at}");
            }
        }
    }

    /// Drawing only the changes ends in the same picture as drawing everything, and never leaves the spot.
    #[test]
    fn changes_add_up() {
        let (width, height) = SIZES[1];
        let (x, y) = (90u16, 16u16);
        let mut screen = vec!['?'; 120 * 30];
        let mut before: Option<Vec<Cell>> = None;
        for at in 0..FRAMES {
            let cells = frame(at, SIZES[1]);
            let mut out = Vec::new();
            paint(&mut out, &cells, before.as_ref(), x, y, width).unwrap();
            let text = String::from_utf8(out).unwrap();
            let (mut to, mut chars) = (0, text.chars());
            while let Some(c) = chars.next() {
                if c != '\x1b' {
                    screen[to] = c;
                    to += 1;
                    continue;
                }
                assert_eq!(chars.next(), Some('['));
                let mut code = String::new();
                let end = loop {
                    let c = chars.next().unwrap();
                    if c.is_ascii_alphabetic() {
                        break c;
                    }
                    code.push(c);
                };
                if end == 'H' {
                    let (row, column) = code.split_once(';').unwrap();
                    to = (row.parse::<usize>().unwrap() - 1) * 120 + column.parse::<usize>().unwrap() - 1;
                }
            }
            for (i, c) in screen.iter().enumerate() {
                let (column, row) = ((i % 120).wrapping_sub(x as usize), (i / 120).wrapping_sub(y as usize));
                let want = if column < width && row < height { cells[row * width + column].ink } else { '?' };
                assert_eq!(*c, want, "frame {at}, cell {i}");
            }
            before = Some(cells);
        }
    }
}
