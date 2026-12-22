use std::{
    collections::{HashMap, VecDeque},
    fmt,
    sync::Mutex,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, anyhow, bail};
use cubecl::{
    Device, bytes::Bytes, client::{Client, Graph}, device::WgpuDeviceKind, future, ir::ElemType, prelude::*, server::Handle, std::tensor::TensorHandle,
};
use cubecl_environment::stream::StreamId;
use cubek_matmul::{
    definition::{MatmulElems, MatmulGlobalElems, MatmulProblem},
    launch::launch_ref,
    multi_level::{
        self, PartitionSize, StageSize, TileSize,
        components::{stage::PartitionBuffering, tile::TileMatmulKind},
        definition::{BatchMatmulBlueprint, TilingScheme},
    },
    routine::BlueprintStrategy,
    strategy::Strategy,
};
use cubek_std::{
    InputBinding, MatrixLayout,
    cube_count::{GlobalOrder, HypercubeBlueprint},
};
use half::f16;

/// Lanes per vector in elementwise kernels.
pub const LANES: usize = 4;
/// Threads per workgroup.
const GROUP: u32 = 256;

/// While the GPU is shared, multiplications to hand over between two decisions of the games, times
/// the number of decisions. Smaller pieces make the games wait less, which counts when they decide
/// often, but leave the GPU idle for a moment more often.
const PIECES: usize = 256_000_000_000;
/// Pieces waiting behind the current one.
const AHEAD: usize = 2;

/// A block of GPU memory. Cloning copies the reference, not the data.
#[derive(Clone)]
pub struct Buf {
    pub handle: Handle,
    /// Elements, not bytes.
    pub len: usize,
    pub elem: ElemType,
}

impl Buf {
    /// Elements `start..start + len` of this buffer. Offsets must be multiples of 256 bytes.
    pub fn slice(&self, start: usize, len: usize) -> Buf {
        assert!(start + len <= self.len, "slice {start}+{len} of {}", self.len);
        let size = self.elem.size();
        assert_eq!(start * size % 256, 0, "GPU buffer slices must start on a 256-byte boundary");
        let mut handle = self.handle.clone();
        if start > 0 {
            handle = handle.offset_start((start * size) as u64);
        }
        if start + len < self.len {
            handle = handle.offset_end(((self.len - start - len) * size) as u64);
        }
        Buf { handle, len, elem: self.elem }
    }

    pub(crate) fn arg(&self) -> BufferArg {
        // SAFETY: `len` always matches the memory behind the handle.
        unsafe { BufferArg::from_raw_parts(self.handle.clone(), self.len) }
    }
}

/// One side of a matrix multiply: a row-major `[batch, rows, cols]` block, optionally transposed.
#[derive(Clone, Copy)]
pub struct Mat<'a> {
    pub buf: &'a Buf,
    pub rows: usize,
    pub cols: usize,
    pub transposed: bool,
}

impl<'a> Mat<'a> {
    pub fn new(buf: &'a Buf, rows: usize, cols: usize) -> Self {
        Self { buf, rows, cols, transposed: false }
    }
    pub fn t(self) -> Self {
        Self { transposed: !self.transposed, ..self }
    }
    fn view(&self, batch: usize) -> TensorHandle {
        let (r, c) = (self.rows, self.cols);
        let (shape, strides) = if self.transposed { ([batch, c, r], [r * c, 1, c]) } else { ([batch, r, c], [r * c, c, 1]) };
        TensorHandle::new(self.buf.handle.clone(), shape.to_vec(), strides, self.buf.elem)
    }
}

type Key = [usize; 7];

pub struct Gpu {
    pub client: Client,
    /// Type of activations and working weights.
    pub half: ElemType,
    /// SIMD group size.
    pub plane: usize,
    name: String,
    picks: Mutex<HashMap<Key, (&'static str, Strategy)>>,
    pace: Mutex<Option<Pace>>,
}

/// Work handed to the GPU while others are waiting for it too.
struct Pace {
    /// Multiplications per piece.
    piece: usize,
    /// Multiplications since the last piece.
    work: usize,
    pieces: VecDeque<SyncFuture>,
}

impl fmt::Debug for Gpu {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Gpu({})", self.name)
    }
}

impl Gpu {
    /// Open a GPU. `index` picks one of several discrete GPUs; `None` takes the best.
    pub fn open(index: Option<usize>) -> Result<Self> {
        Self::open_with(index, false)
    }

    /// Like [`Gpu::open`], but `full_precision` avoids half precision even where it is fast.
    pub fn open_with(index: Option<usize>, full_precision: bool) -> Result<Self> {
        let kind = index.map_or(WgpuDeviceKind::default(), WgpuDeviceKind::DiscreteGpu);
        let device = Device::vulkan(kind).map_err(|e| anyhow!("no usable Vulkan GPU: {e:?}. Updating the graphics driver usually fixes this."))?;
        let mut client = std::panic::catch_unwind(|| device.client()).map_err(|_| anyhow!("the graphics driver refused to start a compute device"))?;
        // One queue of work for all threads, so everything runs in the order it was asked for.
        // SAFETY: the id is this thread's own, and clients of other threads never use it.
        unsafe { client.set_stream(StreamId::current()) };
        let props = client.properties();
        let tensor_cores = !props.features.matmul.cmma.is_empty();
        let half = if tensor_cores && !full_precision { f16::elem_type_native() } else { f32::elem_type_native() };
        let hw = &props.hardware;
        let plane = hw.plane_size_max as usize;
        let name = format!("{} ({}, SIMD {plane})", client.name(), if half == f32::elem_type_native() { "f32" } else { "f16 tensor cores" });
        Ok(Self { client, half, plane, name, picks: Mutex::default(), pace: Mutex::default() })
    }

    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn is_half(&self) -> bool {
        self.half == f16::elem_type_native()
    }

    pub fn empty(&self, len: usize, elem: ElemType) -> Buf {
        Buf { handle: self.client.empty(len * elem.size()), len, elem }
    }
    pub fn floats(&self, len: usize) -> Buf {
        self.empty(len, f32::elem_type_native())
    }
    pub fn halves(&self, len: usize) -> Buf {
        self.empty(len, self.half)
    }
    pub fn words(&self, len: usize) -> Buf {
        self.empty(len, u32::elem_type_native())
    }

    /// Upload into a buffer. The element type of `data` must match.
    pub fn write<T: bytemuck::Pod>(&self, buf: &Buf, data: &[T]) {
        assert_eq!(size_of_val(data), buf.len * buf.elem.size());
        self.client.write(&buf.handle, Bytes::from_bytes_vec(bytemuck::cast_slice(data).to_vec()));
    }
    pub fn zero(&self, buf: &Buf) {
        self.client.write(&buf.handle, Bytes::from_bytes_vec(vec![0u8; buf.len * buf.elem.size()]));
    }
    /// Upload `f32` values as the working type.
    pub fn write_halves(&self, buf: &Buf, data: &[f32]) {
        if self.is_half() {
            let v: Vec<f16> = data.iter().map(|&x| f16::from_f32(x)).collect();
            self.write(buf, &v);
        } else {
            self.write(buf, data);
        }
    }

    /// Start reading a buffer. Work queued before this call finishes first.
    pub fn read<T: bytemuck::Pod>(&self, buf: &Buf) -> Pending<'_, T> {
        Pending { future: Box::pin(self.client.read_async(vec![buf.handle.clone()])), kind: std::marker::PhantomData }
    }

    /// Record what `launch` puts on the GPU, to run it again with [`Gpu::replay`].
    /// It must already have run once, so that nothing is tuned or allocated while recording.
    pub(crate) fn record(&self, launch: impl Fn() -> Result<()>) -> Result<Graph> {
        let fail = |e| anyhow!("could not record GPU work: {e:?}");
        self.client.graph_prepare().map_err(fail)?;
        launch()?;
        self.sync()?;
        self.client.start_capture().map_err(fail)?;
        let launched = launch();
        let graph = self.client.stop_capture().map_err(fail)?;
        launched.map(|()| graph)
    }

    pub(crate) fn replay(&self, graph: &Graph) -> Result<()> {
        // SAFETY: whoever holds a graph also holds its buffers, and the client never changes stream.
        unsafe { graph.replay() }.map_err(|e| anyhow!("GPU error: {e:?}"))
    }

    /// Wait for all queued work.
    pub fn sync(&self) -> Result<()> {
        future::block_on(self.client.sync()).map_err(|e| anyhow!("GPU error: {e:?}"))
    }

    /// Hand over matrix multiplies in small pieces from now on, or stop doing so. The GPU works in
    /// the order it is asked, so a long queue would keep the games waiting for their moves.
    /// `decisions` is how often the games will ask meanwhile.
    pub fn share(&self, decisions: Option<usize>) {
        *self.pace.lock().unwrap() = decisions.map(|n| Pace { piece: PIECES / n.max(1), work: 0, pieces: VecDeque::new() });
    }

    pub(crate) fn is_shared(&self) -> bool {
        self.pace.lock().unwrap().is_some()
    }

    fn keep_pace(&self, work: usize) -> Result<()> {
        let mut pace = self.pace.lock().unwrap();
        let Some(pace) = pace.as_mut() else { return Ok(()) };
        pace.work += work;
        if pace.work < pace.piece {
            return Ok(());
        }
        pace.work = 0;
        let mut done: SyncFuture = Box::pin(self.client.sync());
        // Asking once marks this place in the queue.
        if done.as_mut().poll(&mut std::task::Context::from_waker(std::task::Waker::noop())).is_pending() {
            pace.pieces.push_back(done);
        }
        if pace.pieces.len() > AHEAD
            && let Some(first) = pace.pieces.pop_front()
        {
            future::block_on(first).map_err(|e| anyhow!("GPU error: {e:?}"))?;
        }
        Ok(())
    }

    /// Workgroups for a kernel that gives each row its own SIMD group.
    pub(crate) fn per_row(&self, rows: usize) -> (CubeCount, CubeDim) {
        let planes = GROUP as usize / self.plane;
        (CubeCount::Static(rows.div_ceil(planes) as u32, 1, 1), CubeDim::new_1d(GROUP))
    }
    /// Workgroups for a kernel that visits `items` independently.
    pub(crate) fn per_item(&self, items: usize) -> (CubeCount, CubeDim) {
        (CubeCount::Static(items.div_ceil(GROUP as usize) as u32, 1, 1), CubeDim::new_1d(GROUP))
    }

    /// `out = lhs × rhs` for `batch` independent matrices.
    ///
    /// The first call for a shape times every algorithm on it and keeps the fastest.
    pub fn matmul(&self, batch: usize, lhs: Mat, rhs: Mat, out: &Buf) -> Result<()> {
        let (m, k) = if lhs.transposed { (lhs.cols, lhs.rows) } else { (lhs.rows, lhs.cols) };
        let (k2, n) = if rhs.transposed { (rhs.cols, rhs.rows) } else { (rhs.rows, rhs.cols) };
        assert_eq!(k, k2, "matrix sizes do not line up");
        let key = [batch, m, k, n, lhs.transposed as usize, rhs.transposed as usize, out.elem.size()];
        let mut picks = self.picks.lock().unwrap();
        if let Some((_, s)) = picks.get(&key) {
            self.launch(s, batch, lhs, rhs, (m, n), out)?;
            drop(picks);
            return self.keep_pace(batch * m * n * k);
        }
        let run = |strategy: &Strategy| self.launch(strategy, batch, lhs, rhs, (m, n), out);
        let mut works: Vec<_> = candidates(self.is_half())
            .into_iter()
            .chain(self.wide_candidates(batch, lhs, rhs, (m, n, k), out))
            .filter(|(_, strategy)| run(strategy).is_ok() && self.sync().is_ok())
            .map(|(name, strategy)| (Duration::MAX, name, strategy))
            .collect();
        // In turns, keeping the best time of each: the GPU may still be raising its clock, or be
        // busy with something else for a moment.
        for _ in 0..5 {
            for (best, _, strategy) in &mut works {
                self.sync()?;
                let start = Instant::now();
                for _ in 0..4 {
                    run(strategy)?;
                }
                self.sync()?;
                *best = start.elapsed().min(*best);
            }
        }
        // Several often tie. Taking the first of those keeps runs alike.
        let limit = works.iter().map(|w| w.0).min().unwrap_or_default().mul_f64(1.03);
        let (_, name, strategy) =
            works.into_iter().find(|w| w.0 <= limit).with_context(|| format!("no matrix multiply works for {m}x{k}x{n} on {}", self.name))?;
        picks.insert(key, (name, strategy));
        // `out` holds the right answer already.
        Ok(())
    }

    /// The library works on blocks of 32x32 results, chosen by rule of thumb. Larger ones read
    /// each input less often, which often makes gradients and square matrices a quarter faster.
    fn wide_candidates(&self, batch: usize, lhs: Mat, rhs: Mat, (m, n, k): (usize, usize, usize), out: &Buf) -> Vec<(&'static str, Strategy)> {
        use multi_level::Strategy as S;
        const TILE: u32 = 16;
        if !self.is_half() {
            return Vec::new();
        }
        let layout = |mat: Mat| if mat.transposed { MatrixLayout::ColMajor } else { MatrixLayout::RowMajor };
        let elems = MatmulGlobalElems { lhs: lhs.buf.elem, rhs: rhs.buf.elem, out: out.elem };
        let batches = || [batch].into();
        let size = cubecl::ir::AddressType::U32;
        let problem = MatmulProblem::from_parameters(m, n, k, batches(), batches(), layout(lhs), layout(rhs), MatrixLayout::RowMajor, None, None, elems, size);
        // Tiles per SIMD group, and SIMD groups per block, along the rows and columns.
        let blueprint = |tiles: (u32, u32), groups: (u32, u32)| {
            let (high, wide) = (TILE * tiles.0 * groups.0, TILE * tiles.1 * groups.1);
            if !m.is_multiple_of(high as usize) || !n.is_multiple_of(wide as usize) {
                return None;
            }
            let scheme = TilingScheme::builder()
                .with_tile_size(TileSize::new(TILE, TILE, TILE))
                .with_partition_size(PartitionSize::new(tiles.0, tiles.1, 2))
                .with_stage_size(StageSize::new(groups.0, groups.1, 1))
                .build()
                .ok()?;
            let builder = BatchMatmulBlueprint::builder(TileMatmulKind::Cmma, scheme, self.plane as u32, &problem)
                .partition_buffering(PartitionBuffering::Double)
                .stage_buffering(2)
                .hypercube_blueprint(HypercubeBlueprint::builder().global_order(GlobalOrder::SwizzleRow(4)).build());
            Some(BlueprintStrategy::Forced(builder.build()))
        };
        [
            blueprint((2, 2), (2, 2)).map(|b| ("hybrid 64x64", S::DoubleHybridCmma(b).into())),
            blueprint((2, 4), (4, 1)).map(|b| ("hybrid 128x64", S::DoubleHybridCmma(b).into())),
        ]
        .into_iter()
        .flatten()
        .collect()
    }

    fn launch(&self, strategy: &Strategy, batch: usize, lhs: Mat, rhs: Mat, (m, n): (usize, usize), out: &Buf) -> Result<()> {
        let mut elems = MatmulElems::from_globals(&MatmulGlobalElems { lhs: lhs.buf.elem, rhs: rhs.buf.elem, out: out.elem });
        let target = Mat::new(out, m, n).view(batch);
        let result = launch_ref(
            strategy,
            &self.client,
            InputBinding::Normal(lhs.view(batch).binding(), lhs.buf.elem),
            InputBinding::Normal(rhs.view(batch).binding(), rhs.buf.elem),
            target.binding(),
            &mut elems,
        );
        if let Err(e) = result {
            bail!("matrix multiply failed: {e:?}");
        }
        Ok(())
    }

    /// Which algorithm won for each shape, for `goofppo bench`.
    pub fn matmul_report(&self) -> Vec<String> {
        let picks = self.picks.lock().unwrap();
        let mut lines: Vec<_> = picks
            .iter()
            .map(|([b, m, k, n, lt, rt, _], (name, _))| {
                let t = |x: &usize| if *x == 1 { "ᵀ" } else { "" };
                format!("{b}×[{m}×{k}]{} · [{k}×{n}]{}: {name}", t(lt), t(rt))
            })
            .collect();
        lines.sort();
        lines
    }
}

fn candidates(tensor_cores: bool) -> Vec<(&'static str, Strategy)> {
    use multi_level::Strategy as S;
    if tensor_cores {
        vec![
            ("double hybrid", S::DoubleHybridCmma(Default::default()).into()),
            ("double cyclic", S::DoubleCyclicCmma(Default::default()).into()),
            ("double tilewise", S::DoubleTilewiseCmma(Default::default()).into()),
            ("simple cyclic", S::SimpleCyclicCmma(Default::default()).into()),
            ("simple tilewise", S::SimpleTilewiseCmma(Default::default()).into()),
        ]
    } else {
        vec![("double unit", S::DoubleUnit(Default::default()).into()), ("simple unit", S::SimpleUnit(Default::default()).into()), ("automatic", Strategy::Auto)]
    }
}

type SyncFuture = std::pin::Pin<Box<dyn Future<Output = Result<(), cubecl::server::ServerError>> + Send>>;
type ReadFuture<'a> = std::pin::Pin<Box<dyn Future<Output = Result<Vec<Bytes>, cubecl::server::ServerError>> + Send + 'a>>;

/// A read in flight. The GPU keeps working while this waits.
pub struct Pending<'a, T> {
    future: ReadFuture<'a>,
    kind: std::marker::PhantomData<T>,
}

impl<T: bytemuck::Pod> Pending<'_, T> {
    pub fn wait(self) -> Result<Vec<T>> {
        let bytes = future::block_on(self.future).map_err(|e| anyhow!("GPU error: {e:?}"))?;
        let bytes: &[u8] = &bytes[0];
        let mut out = vec![T::zeroed(); bytes.len() / size_of::<T>()];
        bytemuck::cast_slice_mut(&mut out).copy_from_slice(bytes);
        Ok(out)
    }
}
