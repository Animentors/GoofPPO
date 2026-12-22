use anyhow::{Result, ensure};
use cubecl::{client::Graph, prelude::*};
use goofppo_model::{Head, NetSpec, Weights};
use half::f16;

use crate::{
    gpu::{Buf, Gpu, LANES, Pending},
    kernels::{self as k, LossScalarsLaunch, STATS},
    net::{Net, Pass, WeightSet},
    optim::{OptimConfig, OptimState, Optimizer},
};

/// Keeps small per-sample gradients inside the range of `f16`.
const GRAD_SCALE: f32 = 16.0;

/// How much memory to set aside.
#[derive(Clone, Copy, Debug)]
pub struct Sizes {
    /// Observations the sample store can hold, including replay and spare rows.
    pub samples: usize,
    /// Rows per minibatch, self-imitation rows included.
    pub batch: usize,
}

/// Loss weights for one update.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LossConfig {
    pub learning_rate: f32,
    pub clip: f32,
    pub entropy: f32,
    pub value: f32,
    pub sil_policy: f32,
    pub sil_value: f32,
}

/// Averages over one update.
#[derive(Clone, Copy, Debug, Default)]
pub struct TrainStats {
    pub kl: f32,
    pub clipped: f32,
    /// 1 = uniform over the allowed actions, 0 = always the same action.
    pub entropy: f32,
    pub value_error: f32,
    pub sil_gain: f32,
    pub grad_norm: f32,
}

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

/// Players that always decide together. See [`Learner::table`].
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

pub struct Learner {
    pub gpu: Gpu,
    net: Net,
    optim: Optimizer,
    live: WeightSet,
    grads: Vec<Buf>,
    sizes: Sizes,
    obs: Buf,
    ints: Buf,
    floats: Buf,
    /// The critic's prediction for each stored row.
    values: Buf,
    row_stats: Buf,
    ema: Option<Vec<Buf>>,
}

impl Learner {
    pub fn new(gpu: Gpu, spec: &NetSpec, optim: &OptimConfig, sizes: Sizes, weights: &Weights) -> Result<Self> {
        ensure!(sizes.batch.is_multiple_of(64), "the minibatch size must be a multiple of 64");
        let optim = Optimizer::new(&gpu, spec, optim, weights)?;
        let rows = sizes.batch;
        Ok(Self {
            net: Net::new(&gpu, spec, rows),
            live: optim.weight_set(),
            grads: optim.grads(),
            obs: gpu.halves(sizes.samples * spec.obs),
            ints: gpu.words(sizes.samples * 4),
            floats: gpu.floats(sizes.samples * 4),
            values: gpu.floats(sizes.samples),
            row_stats: gpu.floats(rows * STATS),
            ema: None,
            optim,
            sizes,
            gpu,
        })
    }

    pub fn spec(&self) -> &NetSpec {
        &self.net.spec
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
        ensure!(rows <= self.sizes.batch, "{rows} players is more than the {}-row minibatch", self.sizes.batch);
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
        self.net.forward(gpu, &self.live, &t.mine.obs, t.mine.rows, Pass::Both)?;
        self.keep_values(&t.turn, t.mine.rows);
        self.sample(&t.mine, &t.turn, false, &t.picks.slice(0, t.mine.rows * 2));
        if let Some((who, seats)) = &t.others {
            self.choose(who, seats, &t.turn, false, &t.picks.slice(Table::others_at(t.mine.rows) * 2, seats.rows * 2))?;
        }
        Ok(())
    }

    /// Store observations at `row`, then choose an action for each with the current policy, and
    /// one for each of `others`. The critic judges the stored observations at the same time.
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
        ensure!(seats.rows <= self.sizes.batch, "{} players is more than the {}-row minibatch", seats.rows, self.sizes.batch);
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

    /// Keep the critic's side of the last forward pass, from row `turn[1]` on.
    fn keep_values(&self, turn: &Buf, rows: usize) {
        let gpu = &self.gpu;
        let spec = &self.net.spec;
        let (count, dim) = gpu.per_row(rows);
        let cols = spec.layers[spec.output(Head::Critic)].units as u32;
        let raw = self.net.output(Head::Critic, rows);
        unsafe { k::read_value::launch_unchecked(&gpu.client, count, dim, raw.arg(), self.values.arg(), turn.arg(), rows as u32, cols) };
    }

    /// Store observations without acting, for the critic to look at later.
    pub fn store_obs(&self, row: usize, obs: &[f16]) {
        self.put_obs(&self.obs, row, obs);
    }

    /// The critic's prediction for stored rows `0..rows`, in normalized return units. The first
    /// `judged` have one from [`Learner::act`], as long as the network has not changed since.
    pub fn values(&self, judged: usize, rows: usize) -> Result<Vec<f32>> {
        let gpu = &self.gpu;
        let mut start = judged;
        while start < rows {
            // Always a full batch, so only one matrix shape has to be tuned.
            let n = self.sizes.batch;
            let first = start.min(self.sizes.samples - n);
            let input = self.obs.slice(first * self.net.spec.obs, n * self.net.spec.obs);
            self.net.forward(gpu, &self.live, &input, n, Pass::Critic)?;
            let turn = gpu.words(2);
            gpu.write(&turn, &[0u32, first as u32]);
            self.keep_values(&turn, n);
            start = first + n;
        }
        gpu.read(&self.values.slice(0, rows)).wait()
    }

    /// Store `[action, mask, mask, mask]` and `[log-prob, advantage, return, weight]` from `row` on.
    pub fn store_samples(&self, row: usize, ints: &[[u32; 4]], floats: &[[f32; 4]]) {
        self.gpu.write(&self.ints.slice(row * 4, ints.len() * 4), bytemuck::cast_slice::<_, u32>(ints));
        self.gpu.write(&self.floats.slice(row * 4, floats.len() * 4), bytemuck::cast_slice::<_, f32>(floats));
    }

    /// Copy stored rows, given as `[from, to]` pairs. Used to keep good samples for replay.
    pub fn move_rows(&self, pairs: &[[u32; 2]]) {
        if pairs.is_empty() {
            return;
        }
        let gpu = &self.gpu;
        let index = Buf { handle: gpu.client.create_from_slice(bytemuck::cast_slice(pairs)), len: pairs.len() * 2, elem: self.ints.elem };
        for (buf, cols) in [(&self.obs, self.net.spec.obs), (&self.ints, 4), (&self.floats, 4)] {
            let lines = cols / LANES;
            let (count, dim) = gpu.per_item(pairs.len() * lines);
            unsafe { k::move_rows::launch_unchecked(&gpu.client, count, dim, LANES, buf.arg(), index.arg(), pairs.len() as u32, lines as u32, buf.elem) };
        }
    }

    fn minibatch(&mut self, index: &Buf, loss: &LossConfig, average: f32, slot: u32, stats: &Buf) -> Result<()> {
        let gpu = &self.gpu;
        let spec = &self.net.spec;
        let rows = index.len;
        let lines = spec.obs / LANES;
        let (count, dim) = gpu.per_item(rows * lines);
        unsafe {
            k::gather::launch_unchecked(&gpu.client, count, dim, LANES, self.obs.arg(), index.arg(), self.net.input.arg(), rows as u32, lines as u32, gpu.half)
        };
        self.net.forward(gpu, &self.live, &self.net.input, rows, Pass::Both)?;
        let (count, dim) = gpu.per_row(rows);
        let scalars = LossScalarsLaunch::new(loss.clip, loss.entropy, loss.value, loss.sil_policy, loss.sil_value, GRAD_SCALE);
        let cols = |h| spec.layers[spec.output(h)].units as u32;
        unsafe {
            k::loss::launch_unchecked(
                &gpu.client,
                count,
                dim,
                self.net.output(Head::Policy, rows).arg(),
                self.net.output(Head::Critic, rows).arg(),
                index.arg(),
                self.ints.arg(),
                self.floats.arg(),
                self.net.d_logits.arg(),
                self.net.d_value.arg(),
                self.row_stats.arg(),
                rows as u32,
                scalars,
                spec.actions as u32,
                cols(Head::Policy),
                cols(Head::Critic),
                gpu.half,
            );
            k::sum_stats::launch_unchecked(&gpu.client, CubeCount::Static(1, 1, 1), CubeDim::new_1d(256), self.row_stats.arg(), stats.arg(), rows as u32, slot);
        }
        self.net.backward(gpu, &self.live, rows, &self.grads)?;
        self.optim.step(gpu, loss.learning_rate, average)
    }

    /// One gradient step per entry of `index` split into chunks of `batch` rows.
    /// `ppo_rows` is how many rows of each chunk are fresh samples, which sets the average.
    pub fn train(&mut self, index: &[u32], batch: usize, ppo_rows: usize, loss: &LossConfig) -> Result<TrainStats> {
        ensure!(batch <= self.sizes.batch && index.len().is_multiple_of(batch), "minibatches must be whole");
        let steps = index.len() / batch;
        if steps == 0 {
            return Ok(TrainStats::default());
        }
        let all = Buf { handle: self.gpu.client.create_from_slice(bytemuck::cast_slice(index)), len: index.len(), elem: self.ints.elem };
        let stats = self.gpu.floats(steps * STATS);
        self.gpu.zero(&self.optim.norm_log);
        let average = 1.0 / (ppo_rows as f32 * GRAD_SCALE);
        for i in 0..steps {
            self.minibatch(&all.slice(i * batch, batch), loss, average, i as u32, &stats)?;
        }
        let norm = self.gpu.read::<f32>(&self.optim.norm_log).wait()?[0];
        let rows = self.gpu.read::<f32>(&stats).wait()?;
        let mut sum = [0.0f64; STATS];
        for row in rows.chunks_exact(STATS) {
            for (s, v) in sum.iter_mut().zip(row) {
                *s += *v as f64;
            }
        }
        let ppo = sum[6].max(1.0);
        Ok(TrainStats {
            kl: (sum[0] / ppo) as f32,
            clipped: (sum[1] / ppo) as f32,
            entropy: (sum[2] / ppo) as f32,
            value_error: (sum[3] / ppo) as f32,
            sil_gain: (sum[5] / sum[7].max(1.0)) as f32,
            grad_norm: norm / steps as f32,
        })
    }

    pub fn weights(&self) -> Result<Weights> {
        self.optim.weights().iter().map(|b| self.gpu.read(b).wait()).collect()
    }
    pub fn load_weights(&self, weights: &Weights) -> Result<()> {
        self.optim.load_weights(&self.gpu, weights)
    }
    pub fn optimizer_state(&self) -> Result<OptimState> {
        self.optim.state(&self.gpu)
    }
    pub fn load_optimizer_state(&mut self, state: &OptimState) -> Result<()> {
        self.optim.load_state(&self.gpu, state)
    }

    /// Start a slow-moving average of the weights, from `start` or from the current ones.
    pub fn enable_ema(&mut self, start: &Weights) {
        let bufs: Vec<Buf> = start
            .iter()
            .map(|w| {
                let b = self.gpu.floats(w.len());
                self.gpu.write(&b, w);
                b
            })
            .collect();
        self.ema = Some(bufs);
    }
    pub fn update_ema(&self, rate: f32) {
        let Some(ema) = &self.ema else { return };
        for (avg, w) in ema.iter().zip(self.optim.weights()) {
            let (count, dim) = self.gpu.per_item(w.len / LANES);
            unsafe { k::ema::launch_unchecked(&self.gpu.client, count, dim, LANES, avg.arg(), w.arg(), rate) };
        }
    }
    pub fn ema_weights(&self) -> Result<Option<Weights>> {
        self.ema.as_ref().map(|e| e.iter().map(|b| self.gpu.read(b).wait()).collect()).transpose()
    }

    /// Summed gradients of one minibatch, without updating. For tests.
    #[doc(hidden)]
    pub fn debug_gradients(&mut self, index: &[u32], loss: &LossConfig) -> Result<Weights> {
        let n = index.len();
        let all = Buf { handle: self.gpu.client.create_from_slice(bytemuck::cast_slice(index)), len: n, elem: self.ints.elem };
        let stats = self.gpu.floats(STATS);
        let still = LossConfig { learning_rate: 0.0, ..*loss };
        self.minibatch(&all, &still, 1.0, 0, &stats)?;
        let grads: Result<Weights> = self.grads.iter().map(|g| self.gpu.read::<f32>(g).wait()).collect();
        Ok(grads?.into_iter().map(|g| g.into_iter().map(|v| v / GRAD_SCALE).collect()).collect())
    }
}
