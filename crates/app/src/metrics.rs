//! Writes numbers to disk: `metrics.jsonl` for scripts and TensorBoard files for graphs.

use std::{
    fs::{File, OpenOptions},
    io::{BufWriter, Write},
    path::Path,
    time::{SystemTime, UNIX_EPOCH},
};

use anyhow::Result;

/// Named numbers of one update, in display order. Names are `group/name`.
pub type Row = Vec<(&'static str, f64)>;

pub struct MetricsLog {
    json: BufWriter<File>,
    board: BufWriter<File>,
}

fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

impl MetricsLog {
    pub fn open(dir: &Path) -> Result<Self> {
        let board_dir = dir.join("tensorboard");
        std::fs::create_dir_all(&board_dir)?;
        let json = OpenOptions::new().create(true).append(true).open(dir.join("metrics.jsonl"))?;
        let name = format!("events.out.tfevents.{:010}.goofppo", now() as u64);
        let mut board = BufWriter::new(File::create(board_dir.join(name))?);
        let mut hello = event(0);
        bytes(&mut hello, 3, b"brain.Event:2");
        record(&mut board, &hello)?;
        Ok(Self { json: BufWriter::new(json), board })
    }

    pub fn write(&mut self, step: u64, row: &Row) -> Result<()> {
        let mut line = serde_json::Map::new();
        line.insert("step".into(), step.into());
        let mut summary = Vec::new();
        for (name, value) in row.iter().filter(|(_, v)| v.is_finite()) {
            line.insert((*name).into(), (*value).into());
            // Summary.Value { tag = 1, simple_value = 2 }
            let mut v = Vec::new();
            bytes(&mut v, 1, name.as_bytes());
            v.push(2 << 3 | 5);
            v.extend((*value as f32).to_le_bytes());
            bytes(&mut summary, 1, &v);
        }
        serde_json::to_writer(&mut self.json, &line)?;
        self.json.write_all(b"\n")?;
        let mut e = event(step);
        bytes(&mut e, 5, &summary);
        record(&mut self.board, &e)?;
        self.json.flush()?;
        self.board.flush()?;
        Ok(())
    }
}

// TensorBoard's format is a list of protobuf messages, each framed with its length and
// checksums. The few fields needed are simple enough to write by hand.

fn varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push(v as u8 | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn bytes(out: &mut Vec<u8>, field: u8, data: &[u8]) {
    out.push(field << 3 | 2);
    varint(out, data.len() as u64);
    out.extend_from_slice(data);
}

/// Event { wall_time = 1, step = 2 }
fn event(step: u64) -> Vec<u8> {
    let mut out = vec![1 << 3 | 1];
    out.extend(now().to_le_bytes());
    out.push(2 << 3);
    varint(&mut out, step);
    out
}

fn crc(data: &[u8]) -> u32 {
    let mut c = !0u32;
    for b in data {
        c ^= *b as u32;
        for _ in 0..8 {
            c = c >> 1 ^ (0x82F6_3B78 & (c & 1).wrapping_neg());
        }
    }
    (!c).rotate_right(15).wrapping_add(0xA282_EAD8)
}

fn record(out: &mut impl Write, data: &[u8]) -> Result<()> {
    let len = (data.len() as u64).to_le_bytes();
    out.write_all(&len)?;
    out.write_all(&crc(&len).to_le_bytes())?;
    out.write_all(data)?;
    out.write_all(&crc(data).to_le_bytes())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn checksum() {
        // CRC-32C of "123456789" is 0xE3069283; TensorBoard rotates and offsets it.
        assert_eq!(super::crc(b"123456789"), 0xE306_9283u32.rotate_right(15).wrapping_add(0xA282_EAD8));
    }
}
