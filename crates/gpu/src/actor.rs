//! Chooses the moves while games are played.
//!
//! It has its own copy of the network, so games can go on while the original is learning.

use std::sync::Arc;

use anyhow::{Result, ensure};
use cubecl::client::Graph;
use goofppo_model::{Head, NetSpec};
use half::f16;

use crate::{
    gpu::{Buf, Gpu, LANES, Pending},
    kernels as k,
    net::{Net, Pass, WeightSet},
};

/// What some players see, and the actions they may take.
#[derive(Clone, Copy)]
pub struct Players<'a> {
    pub obs: &'a [f16],
    pub masks: &'a [[u32; 4]],
}

/// GPU memory for some players.
struct Seats {
    obs: Buf,
    masks: Buf,
    rows: usize,
}

/// Players that always decide together. See [`Actor::table`].
pub struct Table {
    mine: Seats,
    others: Option<(WeightSet, Seats)>,
    /// The seed, and the row to store observations at.
    turn: Buf,
    picks: Buf,
    graph: Option<Graph>,
}

impl Table {
    /// Where the choices of the others start, for `rows` learning players.
    pub fn others_at(rows: usize) -> usize {
        rows.next_multiple_of(32)
    }
}

pub struct Actor {
    gpu: Arc<Gpu>,
    net: Net,
    weights: WeightSet,
    /// Most players that can decide together.
    rows: usize,
    /// The sample store, shared with the learner.
    obs: Buf,
}

impl Actor {
    pub(crate) fn new(gpu: Arc<Gpu>, spec: &NetSpec, rows: usize, obs: Buf) -> Self {
        Self { net: Net::new(&gpu, spec, rows), weights: WeightSet::blank(&gpu, spec), rows, obs, gpu }
    }

    /// Play like `weights` from now on.
    pub(crate) fn follow(&self, weights: &WeightSet) {
        self.weights.copy_from(&self.gpu, weights);
    }

    fn put_obs(&self, buf: &Buf, row: usize, obs: &[f16]) {
        let part = buf.slice(row * self.net.spec.obs, obs.len());
        if self.gpu.is_half() {
            self.gpu.write(&part, obs);
        } else {
            let wide: Vec<f32> = obs.iter().map(|v| v.to_f32()).collect();
            self.gpu.write(&part, &wide);
        }
    }

    /// Set up a table for `rows` learning players, and for `others` players that belong to old
    /// versions. Its kernels are recorded once and replayed for every decision, since launching
    /// them one by one takes the CPU longer than running them takes the GPU.
    pub fn table(&self, rows: usize, others: Option<(&WeightSet, usize)>) -> Result<Table> {
        let gpu = &self.gpu;
        ensure!(rows <= self.rows, "{rows} players is more than the {} there is room for", self.rows);
        let seats = |rows: usize| Seats { obs: gpu.halves(rows * self.net.spec.obs), masks: gpu.words(rows * 4), rows };
        let table = Table {
            mine: seats(rows),
            others: others.map(|(who, rows)| (who.clone(), seats(rows))),
            turn: gpu.words(64),
            picks: gpu.words(2 * (Table::others_at(rows) + others.map_or(0, |o| o.1))),
            graph: None,
        };
        for s in [Some(&table.mine), table.others.as_ref().map(|o| &o.1)].into_iter().flatten() {
            gpu.zero(&s.obs);
            gpu.zero(&s.masks);
        }
        gpu.zero(&table.turn);
        // The first pass picks the fastest kernels, the second settles the memory.
        self.launch_table(&table)?;
        gpu.sync()?;
        let graph = gpu.record(|| self.launch_table(&table))?;
        Ok(Table { graph: Some(graph), ..table })
    }

    fn launch_table(&self, t: &Table) -> Result<()> {
        let gpu = &self.gpu;
        let lines = self.net.spec.obs / LANES;
        let (count, dim) = gpu.per_item(t.mine.rows * lines);
        unsafe { k::store_obs::launch_unchecked(&gpu.client, count, dim, LANES, t.mine.obs.arg(), self.obs.arg(), t.turn.arg(), lines as u32, gpu.half) };
        self.net.forward(gpu, &self.weights, &t.mine.obs, t.mine.rows, Pass::Policy)?;
        self.sample(&t.mine, &t.turn, false, &t.picks.slice(0, t.mine.rows * 2));
        if let Some((who, seats)) = &t.others {
            self.choose(who, seats, &t.turn, false, &t.picks.slice(Table::others_at(t.mine.rows) * 2, seats.rows * 2))?;
        }
        Ok(())
    }

    /// Store observations at `row`, then choose an action for each with the current policy, and
    /// one for each of `others`.
    ///
    /// Gives pairs of action and log-probability bits. Those of `others` start at
    /// [`Table::others_at`].
    pub fn act(&self, table: &Table, row: usize, mine: Players, others: Option<Players>, seed: u32) -> Result<Pending<'_, u32>> {
        self.fill(&table.mine, mine);
        if let (Some((_, seats)), Some(others)) = (&table.others, others) {
            self.fill(seats, others);
        }
        self.gpu.write(&table.turn.slice(0, 2), &[seed, row as u32]);
        self.gpu.replay(table.graph.as_ref().expect("tables are recorded when they are made"))?;
        Ok(self.gpu.read(&table.picks))
    }

    /// Choose actions for the networks in `who` only, each playing an equal share.
    pub fn act_as(&self, who: &WeightSet, players: Players, seed: u32, greedy: bool) -> Result<Pending<'_, u32>> {
        let gpu = &self.gpu;
        let rows = players.masks.len();
        let seats = Seats { obs: gpu.halves(rows * self.net.spec.obs), masks: gpu.words(rows * 4), rows };
        self.fill(&seats, players);
        let turn = gpu.words(1);
        gpu.write(&turn, &[seed]);
        let out = gpu.words(rows * 2);
        self.choose(who, &seats, &turn, greedy, &out)?;
        Ok(gpu.read(&out))
    }

    fn fill(&self, seats: &Seats, players: Players) {
        assert_eq!(players.masks.len(), seats.rows);
        if self.gpu.is_half() {
            self.gpu.write(&seats.obs, players.obs);
        } else {
            self.gpu.write(&seats.obs, &players.obs.iter().map(|v| v.to_f32()).collect::<Vec<_>>());
        }
        self.gpu.write(&seats.masks, bytemuck::cast_slice::<_, u32>(players.masks));
    }

    fn choose(&self, who: &WeightSet, seats: &Seats, turn: &Buf, greedy: bool, out: &Buf) -> Result<()> {
        ensure!(seats.rows <= self.rows, "{} players is more than the {} there is room for", seats.rows, self.rows);
        self.net.forward(&self.gpu, who, &seats.obs, seats.rows, Pass::Policy)?;
        self.sample(seats, turn, greedy, out);
        Ok(())
    }

    /// Writes one pair per row of the last forward pass to `out`. `turn` starts with the seed.
    fn sample(&self, seats: &Seats, turn: &Buf, greedy: bool, out: &Buf) {
        let gpu = &self.gpu;
        let spec = &self.net.spec;
        let rows = seats.rows;
        let logits = self.net.output(Head::Policy, rows);
        let (count, dim) = gpu.per_row(rows);
        unsafe {
            k::sample::launch_unchecked(
                &gpu.client,
                count,
                dim,
                logits.arg(),
                seats.masks.arg(),
                out.arg(),
                turn.arg(),
                rows as u32,
                spec.actions as u32,
                spec.layers[spec.output(Head::Policy)].units as u32,
                greedy,
            )
        };
    }

    /// Store observations without acting, for the critic.
    pub fn store_obs(&self, row: usize, obs: &[f16]) {
        self.put_obs(&self.obs, row, obs);
    }
}
