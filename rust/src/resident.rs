//! Lesson 17: keep it on the GPU.
//!
//! Lesson 13 sent every matmul to the GPU and brought every answer straight back: copy in,
//! hand the work over, wait, copy out, and do everything else (bias, GELU, the residual add) on
//! the CPU. The waiting alone is about 0.2 ms a call, so small matmuls got slower, not faster.
//!
//! This is the other way, the way PyTorch's `.to("cuda")` / `.to("mps")` works: a
//! [`GpuTensor`] lives in GPU memory, every op on it runs on the GPU and gives another
//! GpuTensor, and numbers only come back to the CPU when you ask ([`Device::download`]).
//!
//! Then the second half of the trick. A GPU op doesn't have to be waited for: it can be put in
//! a queue (a Metal "command buffer") with the ops after it, and the CPU carries on. PyTorch on
//! CUDA does this: a launch returns at once, and the CPU only waits when it needs a number
//! (`.item()`, `.cpu()`, printing) or calls `torch.cuda.synchronize()`. That's why timing CUDA
//! code without synchronising measures nothing. [`Device::set_queued`] turns this on here: ops
//! pile up in one command buffer and run when something needs their result.
//!
//! Forward only (no autograd): enough to measure what residency and queueing are worth.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr;
use std::rc::Rc;
use std::time::Instant;

use crate::metal::*;
use crate::tensor::Tensor;

/// One thread per number. Apple GPUs allow a last threadgroup that is only partly full, but
/// every kernel still checks it is inside the array.
const ELEMENTWISE: &str = r#"
kernel void add(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
                device float* c [[buffer(2)]], constant uint2& d [[buffer(3)]],
                uint i [[thread_position_in_grid]]) {
    if (i < d.x) c[i] = a[i] + b[i];
}
// b is one row of d.y numbers, added to every row of a.
kernel void add_rows(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
                     device float* c [[buffer(2)]], constant uint2& d [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
    if (i < d.x) c[i] = a[i] + b[i % d.y];
}
kernel void relu(device const float* a [[buffer(0)]], device const float* unused [[buffer(1)]],
                 device float* c [[buffer(2)]], constant uint2& d [[buffer(3)]],
                 uint i [[thread_position_in_grid]]) {
    if (i < d.x) c[i] = max(a[i], 0.0f);
}
// GELU, tanh form, in float32 (Metal has no float64; the CPU version works in f64).
kernel void gelu_tanh(device const float* a [[buffer(0)]], device const float* unused [[buffer(1)]],
                      device float* c [[buffer(2)]], constant uint2& d [[buffer(3)]],
                      uint i [[thread_position_in_grid]]) {
    if (i < d.x) {
        float x = a[i];
        c[i] = 0.5f * x * (1.0f + precise::tanh(0.7978845608f * (x + 0.044715f * x * x * x)));
    }
}
"#;

/// Lesson 18: a faster matmul kernel. Lesson 7b's gives each thread one output number, so
/// for every multiply-add it reads two numbers from threadgroup memory. Here each thread makes
/// a 4 × 4 block of outputs: per step along k it reads 4 numbers of A and 4 of B into
/// registers and does 16 multiply-adds with them, 2 reads per 4 multiply-adds instead of 2 per
/// 1. A group of 16 × 16 threads covers a 64 × 64 tile of C.
///
/// Each output still adds its k products one at a time, in order, with the same zero padding
/// past the edges as lesson 7b's kernel. Same sums in the same order: the same bits.
const BLOCKED: &str = r#"
constant uint BT = 64;
constant uint BK = 16;
kernel void bmm4(device const float* a [[buffer(0)]],
                 device const float* b [[buffer(1)]],
                 device float* c       [[buffer(2)]],
                 constant uint4& dims  [[buffer(3)]],
                 uint3 group [[threadgroup_position_in_grid]],
                 uint3 lid [[thread_position_in_threadgroup]]) {
    uint m = dims.x, k = dims.y, n = dims.z;
    a += (ulong)group.z * m * k;
    b += (ulong)group.z * k * n;
    c += (ulong)group.z * m * n;
    uint row0 = group.y * BT, col0 = group.x * BT;
    uint tid = lid.y * 16 + lid.x;
    threadgroup float ta[BT][BK];
    threadgroup float tb[BK][BT];
    float acc[4][4];
    for (uint r = 0; r < 4; r++) for (uint q = 0; q < 4; q++) acc[r][q] = 0.0;
    for (uint t = 0; t < k; t += BK) {
        // 256 threads fill 1,024 numbers of each tile, 4 each (0 past the edges).
        for (uint e = tid; e < BT * BK; e += 256) {
            uint r = e / BK, ka = t + e % BK, gr = row0 + r;
            ta[r][e % BK] = (gr < m && ka < k) ? ((dims.w & 1) ? a[ka * m + gr] : a[gr * k + ka]) : 0.0;
            uint kb = t + e / BT, gc = col0 + e % BT;
            tb[e / BT][e % BT] = (gc < n && kb < k) ? ((dims.w & 2) ? b[gc * k + kb] : b[kb * n + gc]) : 0.0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < BK; i++) {
            float av[4], bv[4];
            // Rows lid.y, lid.y + 16, ... and columns lid.x, lid.x + 16, ...: neighbouring
            // threads read neighbouring numbers.
            for (uint r = 0; r < 4; r++) av[r] = ta[lid.y + 16 * r][i];
            for (uint q = 0; q < 4; q++) bv[q] = tb[i][lid.x + 16 * q];
            for (uint r = 0; r < 4; r++) for (uint q = 0; q < 4; q++) acc[r][q] += av[r] * bv[q];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint r = 0; r < 4; r++) for (uint q = 0; q < 4; q++) {
        uint row = row0 + lid.y + 16 * r, col = col0 + lid.x + 16 * q;
        if (row < m && col < n) c[row * n + col] = acc[r][q];
    }
}
"#;

/// Lesson 19: what backward and the optimizer need. d.y carries a float's bits where a
/// kernel needs a number (as_type<float> reads them back).
const BACKWARD: &str = r#"
// g · GELU'(x), the tanh form's slope, in float32.
kernel void gelu_tanh_back(device const float* x [[buffer(0)]], device const float* g [[buffer(1)]],
                           device float* c [[buffer(2)]], constant uint2& d [[buffer(3)]],
                           uint i [[thread_position_in_grid]]) {
    if (i < d.x) {
        float v = x[i], k = 0.7978845608f;
        float th = precise::tanh(k * (v + 0.044715f * v * v * v));
        c[i] = g[i] * (0.5f * (1.0f + th) + 0.5f * v * (1.0f - th * th) * k * (1.0f + 3.0f * 0.044715f * v * v));
    }
}
// Column totals of a [rows, cols] matrix (a bias's gradient): one thread per column, adding
// down the rows in order.
kernel void sum_rows(device const float* a [[buffer(0)]], device const float* unused [[buffer(1)]],
                     device float* c [[buffer(2)]], constant uint2& d [[buffer(3)]],
                     uint j [[thread_position_in_grid]]) {
    uint cols = d.y, rows = d.x / cols;
    if (j < cols) {
        float acc = 0.0f;
        for (uint r = 0; r < rows; r++) acc += a[r * cols + j];
        c[j] = acc;
    }
}
// (a - b) · s: the gradient of a mean squared error, with s = 2 / count.
kernel void sub_scale(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
                      device float* c [[buffer(2)]], constant uint2& d [[buffer(3)]],
                      uint i [[thread_position_in_grid]]) {
    if (i < d.x) c[i] = (a[i] - b[i]) * as_type<float>(d.y);
}
// p - lr · g, written back into p (an SGD step, in place).
kernel void sgd(device const float* p [[buffer(0)]], device const float* g [[buffer(1)]],
                device float* c [[buffer(2)]], constant uint2& d [[buffer(3)]],
                uint i [[thread_position_in_grid]]) {
    if (i < d.x) c[i] = p[i] - as_type<float>(d.y) * g[i];
}
"#;

/// Lesson 20: AdamW, one thread per number, updating p, m and v in place. The same formula as
/// burst's CPU AdamW (`src/optim.rs`); fix1 and fix2 are the bias corrections 1 - beta^t,
/// worked out once per step on the CPU.
const ADAMW: &str = r#"
struct AdamP { uint n; float lr, b1, b2, eps, wd, fix1, fix2; };
kernel void adamw(device float* p [[buffer(0)]], device const float* g [[buffer(1)]],
                  device float* m [[buffer(2)]], device float* v [[buffer(3)]],
                  constant AdamP& a [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= a.n) return;
    float decayed = p[i] * (1.0f - a.lr * a.wd);
    float mi = a.b1 * m[i] + (1.0f - a.b1) * g[i];
    float vi = a.b2 * v[i] + (1.0f - a.b2) * g[i] * g[i];
    m[i] = mi;
    v[i] = vi;
    p[i] = decayed - a.lr * (mi / a.fix1) / (sqrt(vi / a.fix2) + a.eps);
}
"#;

/// What the device has done, added up since the last [`Device::take_counts`].
#[derive(Clone, Copy, Default, Debug)]
pub struct Counts {
    /// Kernels dispatched.
    pub ops: u64,
    /// Command buffers handed to the GPU. Eager: one per op. Queued: one per flush.
    pub command_buffers: u64,
    pub uploads: u64,
    pub downloads: u64,
    /// Seconds the CPU spent waiting for the GPU to finish.
    pub waiting: f64,
}

struct Inner {
    device: Id,
    queue: Id,
    pipelines: HashMap<&'static str, Id>,
    /// The command buffer and encoder still being filled, if any (both retained).
    open: RefCell<Option<(Id, Id)>>,
    queued: Cell<bool>,
    /// Lesson 18: use the 4 × 4-per-thread matmul kernel.
    blocked: Cell<bool>,
    counts: Cell<Counts>,
}

impl Inner {
    fn count(&self, f: impl FnOnce(&mut Counts)) {
        let mut c = self.counts.get();
        f(&mut c);
        self.counts.set(c);
    }
}

/// A Metal GPU with every kernel compiled. Cheap to clone (all clones are the same device).
#[derive(Clone)]
pub struct Device(Rc<Inner>);

/// Numbers that live in GPU memory. Made by [`Device::upload`] or by an op; read back with
/// [`Device::download`]. Dropping it frees the GPU memory (a queued op that still needs it
/// keeps it alive: Metal command buffers hold on to the buffers they use).
pub struct GpuTensor {
    /// Which device it lives on; also keeps that device alive as long as the tensor is.
    dev: Rc<Inner>,
    buf: Id,
    shape: Vec<usize>,
}

impl GpuTensor {
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

impl Drop for GpuTensor {
    fn drop(&mut self) {
        unsafe { send0::<()>(self.buf, "release") };
    }
}

impl Drop for Inner {
    fn drop(&mut self) {
        unsafe {
            if let Some((cmd, enc)) = self.open.borrow_mut().take() {
                send0::<()>(enc, "endEncoding");
                send0::<()>(cmd, "commit");
                send0::<()>(cmd, "waitUntilCompleted");
                send0::<()>(enc, "release");
                send0::<()>(cmd, "release");
            }
            for (_, p) in self.pipelines.drain() {
                send0::<()>(p, "release");
            }
            send0::<()>(self.queue, "release");
            send0::<()>(self.device, "release");
        }
    }
}

impl Device {
    /// Err if there's no Metal GPU, or a kernel won't compile (with the reason).
    pub fn new() -> Result<Device, String> {
        unsafe {
            let pool = objc_autoreleasePoolPush();
            let result = (|| {
                let device = MTLCreateSystemDefaultDevice();
                if device.is_null() {
                    return Err("no Metal device".to_string());
                }
                let queue: Id = send0(device, "newCommandQueue");
                let source = format!("{KERNEL}\n{ELEMENTWISE}\n{BLOCKED}\n{BACKWARD}\n{ADAMW}");
                let mut err: Id = ptr::null_mut();
                let library: Id = send3(
                    device,
                    "newLibraryWithSource:options:error:",
                    ns_string(&source),
                    ptr::null_mut::<c_void>(),
                    &mut err as *mut Id,
                );
                if library.is_null() {
                    return Err(format!("kernels didn't compile: {}", error_text(err)));
                }
                let mut pipelines = HashMap::new();
                for name in [
                    "bmm",
                    "bmm4",
                    "add",
                    "add_rows",
                    "relu",
                    "gelu_tanh",
                    "gelu_tanh_back",
                    "sum_rows",
                    "sub_scale",
                    "sgd",
                    "adamw",
                ] {
                    let function: Id = send1(library, "newFunctionWithName:", ns_string(name));
                    let p: Id = send2(
                        device,
                        "newComputePipelineStateWithFunction:error:",
                        function,
                        &mut err as *mut Id,
                    );
                    send0::<()>(function, "release");
                    if p.is_null() {
                        return Err(format!("pipeline {name} failed: {}", error_text(err)));
                    }
                    pipelines.insert(name, p);
                }
                send0::<()>(library, "release");
                let inner = Inner {
                    device,
                    queue,
                    pipelines,
                    open: RefCell::new(None),
                    queued: Cell::new(false),
                    blocked: Cell::new(false),
                    counts: Cell::new(Counts::default()),
                };
                Ok(Device(Rc::new(inner)))
            })();
            objc_autoreleasePoolPop(pool);
            // Same single decision as metal::Gpu::new: this is the other of the two callers of
            // MTLCreateSystemDefaultDevice, and lessons 17-20 reach the GPU through this one.
            result.map_err(|why| crate::device::gpu_unavailable(&why))
        }
    }

    /// Queue ops instead of waiting for each one (off by default). Turning it off runs
    /// anything already queued first.
    pub fn set_queued(&self, on: bool) {
        if !on {
            self.flush();
        }
        self.0.queued.set(on);
    }

    /// Lesson 18: matmuls use the 4 × 4-per-thread kernel (true) or lesson 7b's (false, the
    /// default).
    pub fn set_blocked_matmul(&self, on: bool) {
        self.0.blocked.set(on);
    }

    /// Ops queued and not yet handed to the GPU? (Always false when not queueing.)
    pub fn has_pending(&self) -> bool {
        self.0.open.borrow().is_some()
    }

    pub fn take_counts(&self) -> Counts {
        self.0.counts.replace(Counts::default())
    }

    /// Copy a CPU tensor into GPU memory.
    pub fn upload(&self, t: &Tensor) -> GpuTensor {
        let data = t.to_vec();
        let bytes = (data.len().max(1) * 4) as u64;
        let buf: Id = unsafe {
            send3(
                self.0.device,
                "newBufferWithBytes:length:options:",
                data.as_ptr() as *const c_void,
                bytes,
                0u64,
            )
        };
        self.0.count(|c| c.uploads += 1);
        GpuTensor {
            dev: self.0.clone(),
            buf,
            shape: t.shape().to_vec(),
        }
    }

    /// Copy it back to the CPU. Runs and waits for anything still queued first: this is the
    /// moment the CPU needs the numbers.
    pub fn download(&self, g: &GpuTensor) -> Tensor {
        self.mine(&[g]);
        self.flush();
        let mut out = vec![0.0f32; g.numel()];
        unsafe {
            let src: *const f32 = send0(g.buf, "contents");
            ptr::copy_nonoverlapping(src, out.as_mut_ptr(), out.len());
        }
        self.0.count(|c| c.downloads += 1);
        Tensor::from_vec(out, &g.shape)
    }

    /// Lesson 20: overwrite a GpuTensor's numbers from the CPU (waits for queued work first,
    /// which might still be reading them).
    pub fn write(&self, g: &GpuTensor, t: &Tensor) {
        self.mine(&[g]);
        assert_eq!(g.shape(), t.shape(), "write: shapes differ");
        self.flush();
        let data = t.to_vec();
        unsafe {
            let dst: *mut f32 = send0(g.buf, "contents");
            ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len());
        }
        self.0.count(|c| c.uploads += 1);
    }

    /// Hand the queued ops to the GPU and wait until they're done (PyTorch's
    /// `torch.cuda.synchronize()`). Does nothing if nothing is queued.
    pub fn flush(&self) {
        let Some((cmd, enc)) = self.0.open.borrow_mut().take() else {
            return;
        };
        let clock = Instant::now();
        unsafe {
            send0::<()>(enc, "endEncoding");
            send0::<()>(cmd, "commit");
            send0::<()>(cmd, "waitUntilCompleted");
            send0::<()>(enc, "release");
            send0::<()>(cmd, "release");
        }
        let waited = clock.elapsed().as_secs_f64();
        self.0.count(|c| {
            c.command_buffers += 1;
            c.waiting += waited;
        });
    }

    /// Like PyTorch's "Expected all tensors to be on the same device".
    fn mine(&self, ts: &[&GpuTensor]) {
        assert!(
            ts.iter().all(|t| Rc::ptr_eq(&t.dev, &self.0)),
            "a GpuTensor from a different Device"
        );
    }

    fn empty(&self, shape: &[usize]) -> GpuTensor {
        let n: usize = shape.iter().product();
        let buf: Id = unsafe {
            send2(
                self.0.device,
                "newBufferWithLength:options:",
                (n.max(1) * 4) as u64,
                0u64,
            )
        };
        GpuTensor {
            dev: self.0.clone(),
            buf,
            shape: shape.to_vec(),
        }
    }

    /// Put one kernel into the open command buffer (opening one if needed); unless queueing,
    /// run it and wait right away.
    fn dispatch(&self, kernel: &str, bufs: &[Id], params: &[u32], groups: MtlSize, threads: MtlSize, per_thread: bool) {
        unsafe {
            let pool = objc_autoreleasePoolPush();
            let enc = {
                let mut open = self.0.open.borrow_mut();
                if open.is_none() {
                    // Both come back "autoreleased"; retain them so they outlive this pool.
                    let cmd: Id = send0(self.0.queue, "commandBuffer");
                    let enc: Id = send0(cmd, "computeCommandEncoder");
                    send0::<Id>(cmd, "retain");
                    send0::<Id>(enc, "retain");
                    *open = Some((cmd, enc));
                }
                open.unwrap().1
            };
            send1::<Id, ()>(enc, "setComputePipelineState:", self.0.pipelines[kernel]);
            for (i, &buf) in bufs.iter().enumerate() {
                send3::<Id, u64, u64, ()>(enc, "setBuffer:offset:atIndex:", buf, 0, i as u64);
            }
            send3::<*const c_void, u64, u64, ()>(
                enc,
                "setBytes:length:atIndex:",
                params.as_ptr() as *const c_void,
                (params.len() * 4) as u64,
                bufs.len() as u64,
            );
            // A compute encoder runs its dispatches one after another, and Metal tracks that a
            // later one reads what an earlier one wrote, so queued ops see each other's results.
            let call = if per_thread {
                "dispatchThreads:threadsPerThreadgroup:"
            } else {
                "dispatchThreadgroups:threadsPerThreadgroup:"
            };
            send2::<MtlSize, MtlSize, ()>(enc, call, groups, threads);
            objc_autoreleasePoolPop(pool);
        }
        self.0.count(|c| c.ops += 1);
        if !self.0.queued.get() {
            self.flush();
        }
    }

    fn elementwise(&self, kernel: &str, a: &GpuTensor, b: Option<&GpuTensor>, cols: usize) -> GpuTensor {
        self.mine(&[a]);
        if let Some(b) = b {
            self.mine(&[b]);
        }
        let out = self.empty(&a.shape);
        let n = a.numel();
        let grid = MtlSize {
            width: n.max(1) as u64,
            height: 1,
            depth: 1,
        };
        let threads = MtlSize {
            width: 256,
            height: 1,
            depth: 1,
        };
        self.dispatch(
            kernel,
            &[a.buf, b.map_or(a.buf, |b| b.buf), out.buf],
            &[n as u32, cols as u32],
            grid,
            threads,
            true,
        );
        out
    }

    /// a + b, the same shape (a residual connection).
    pub fn add(&self, a: &GpuTensor, b: &GpuTensor) -> GpuTensor {
        assert_eq!(a.shape, b.shape, "add: shapes differ");
        self.elementwise("add", a, Some(b), 1)
    }

    /// a [rows, cols] + bias [cols], the bias added to every row.
    pub fn add_rows(&self, a: &GpuTensor, bias: &GpuTensor) -> GpuTensor {
        let cols = *a.shape.last().expect("add_rows needs a matrix");
        assert_eq!(bias.shape, vec![cols], "add_rows: bias must be [{cols}]");
        self.elementwise("add_rows", a, Some(bias), cols)
    }

    pub fn relu(&self, a: &GpuTensor) -> GpuTensor {
        self.elementwise("relu", a, None, 1)
    }

    pub fn gelu_tanh(&self, a: &GpuTensor) -> GpuTensor {
        self.elementwise("gelu_tanh", a, None, 1)
    }

    /// x [rows, in] · wᵀ, with w stored [out, in] like nn.Linear's weight. Lesson 13's kernel
    /// reads w that way directly, so nothing is transposed or copied.
    pub fn matmul_t(&self, x: &GpuTensor, w: &GpuTensor) -> GpuTensor {
        self.matmul(x, false, w, true)
    }

    /// Lesson 19: op(a) · op(b), where op transposes when the flag says so. The kernel reads
    /// a transposed input in place, so backward's aᵀ · g and g · w cost no copies.
    pub fn matmul(&self, a: &GpuTensor, a_t: bool, b: &GpuTensor, b_t: bool) -> GpuTensor {
        self.mine(&[a, b]);
        assert!(a.shape.len() == 2 && b.shape.len() == 2, "matmul wants two matrices");
        let (m, k) = if a_t {
            (a.shape[1], a.shape[0])
        } else {
            (a.shape[0], a.shape[1])
        };
        let (kb, n) = if b_t {
            (b.shape[1], b.shape[0])
        } else {
            (b.shape[0], b.shape[1])
        };
        assert_eq!(
            k,
            kb,
            "matmul: {:?}{} x {:?}{}, inner sizes differ",
            a.shape,
            if a_t { "ᵀ" } else { "" },
            b.shape,
            if b_t { "ᵀ" } else { "" }
        );
        let flags = a_t as u32 | (b_t as u32) << 1;
        let (x, w) = (a, b);
        let out = self.empty(&[m, n]);
        // Each group of 16 × 16 threads makes a 16 × 16 tile of C, or 64 × 64 when blocked.
        let (kernel, tile) = if self.0.blocked.get() {
            ("bmm4", 64)
        } else {
            ("bmm", 16)
        };
        let groups = MtlSize {
            width: n.div_ceil(tile) as u64,
            height: m.div_ceil(tile) as u64,
            depth: 1,
        };
        let threads = MtlSize {
            width: 16,
            height: 16,
            depth: 1,
        };
        self.dispatch(
            kernel,
            &[x.buf, w.buf, out.buf],
            &[m as u32, k as u32, n as u32, flags],
            groups,
            threads,
            false,
        );
        out
    }

    /// Lesson 19: g · GELU'(x), for backward through `gelu_tanh`.
    pub fn gelu_tanh_back(&self, x: &GpuTensor, g: &GpuTensor) -> GpuTensor {
        assert_eq!(x.shape, g.shape, "gelu_tanh_back: shapes differ");
        self.elementwise("gelu_tanh_back", x, Some(g), 1)
    }

    /// Lesson 19: the totals of each column of a [rows, cols] matrix, as [cols].
    pub fn sum_rows(&self, a: &GpuTensor) -> GpuTensor {
        self.mine(&[a]);
        assert_eq!(a.shape.len(), 2, "sum_rows wants a matrix");
        let cols = a.shape[1];
        let out = self.empty(&[cols]);
        let grid = MtlSize {
            width: cols.max(1) as u64,
            height: 1,
            depth: 1,
        };
        let threads = MtlSize {
            width: 64,
            height: 1,
            depth: 1,
        };
        self.dispatch(
            "sum_rows",
            &[a.buf, a.buf, out.buf],
            &[a.numel() as u32, cols as u32],
            grid,
            threads,
            true,
        );
        out
    }

    /// Lesson 19: (a - b) · s.
    pub fn sub_scale(&self, a: &GpuTensor, b: &GpuTensor, s: f32) -> GpuTensor {
        self.mine(&[a, b]);
        assert_eq!(a.shape, b.shape, "sub_scale: shapes differ");
        let out = self.empty(&a.shape);
        self.run_elementwise("sub_scale", [a.buf, b.buf, out.buf], a.numel(), s.to_bits());
        out
    }

    /// Lesson 19: an SGD step in place, p = p - lr · g. Nothing leaves the GPU.
    pub fn sgd_step(&self, p: &GpuTensor, g: &GpuTensor, lr: f32) {
        self.mine(&[p, g]);
        assert_eq!(p.shape, g.shape, "sgd_step: shapes differ");
        self.run_elementwise("sgd", [p.buf, g.buf, p.buf], p.numel(), lr.to_bits());
    }

    /// Lesson 20: one AdamW step on p in place, with its running averages m and v (also on
    /// the GPU, updated in place). `fix` is (1 - beta1^t, 1 - beta2^t).
    #[allow(clippy::too_many_arguments)]
    pub fn adamw_step(
        &self,
        p: &GpuTensor,
        g: &GpuTensor,
        m: &GpuTensor,
        v: &GpuTensor,
        lr: f32,
        betas: (f32, f32),
        eps: f32,
        wd: f32,
        fix: (f32, f32),
    ) {
        self.mine(&[p, g, m, v]);
        assert!(
            p.shape == g.shape && p.shape == m.shape && p.shape == v.shape,
            "adamw_step: shapes differ"
        );
        let n = p.numel();
        let params = [
            n as u32,
            lr.to_bits(),
            betas.0.to_bits(),
            betas.1.to_bits(),
            eps.to_bits(),
            wd.to_bits(),
            fix.0.to_bits(),
            fix.1.to_bits(),
        ];
        let grid = MtlSize {
            width: n.max(1) as u64,
            height: 1,
            depth: 1,
        };
        let threads = MtlSize {
            width: 256,
            height: 1,
            depth: 1,
        };
        self.dispatch("adamw", &[p.buf, g.buf, m.buf, v.buf], &params, grid, threads, true);
    }

    fn run_elementwise(&self, kernel: &str, bufs: [Id; 3], n: usize, extra: u32) {
        let grid = MtlSize {
            width: n.max(1) as u64,
            height: 1,
            depth: 1,
        };
        let threads = MtlSize {
            width: 256,
            height: 1,
            depth: 1,
        };
        self.dispatch(kernel, &bufs, &[n as u32, extra], grid, threads, true);
    }

    /// nn.Linear: x wᵀ + b.
    pub fn linear(&self, x: &GpuTensor, w: &GpuTensor, b: &GpuTensor) -> GpuTensor {
        self.add_rows(&self.matmul_t(x, w), b)
    }
}

// ---------- the model the lesson measures ----------

/// A stack of residual MLP blocks, the feed-forward half of a transformer:
/// x = x + (GELU(x W1ᵀ + b1)) W2ᵀ + b2, with W1 [4w, w] and W2 [w, 4w].
pub struct MlpStack {
    /// Per block: w1, b1, w2, b2.
    pub blocks: Vec<[Tensor; 4]>,
}

impl MlpStack {
    pub fn new(width: usize, layers: usize, rng: &mut crate::rng::Rng) -> MlpStack {
        let (b1, b2) = (1.0 / (width as f32).sqrt(), 1.0 / (4.0 * width as f32).sqrt());
        let blocks = (0..layers)
            .map(|_| {
                [
                    Tensor::rand(&[4 * width, width], -b1, b1, rng),
                    Tensor::rand(&[4 * width], -b1, b1, rng),
                    Tensor::rand(&[width, 4 * width], -b2, b2, rng),
                    Tensor::rand(&[width], -b2, b2, rng),
                ]
            })
            .collect();
        MlpStack { blocks }
    }

    /// On the CPU, with burst's ordinary tensors (inside a lesson 13 `use_gpu` scope, the
    /// matmuls go to the GPU one at a time and everything else stays here).
    pub fn forward_cpu(&self, x: &Tensor) -> Tensor {
        let mut x = x.clone();
        for [w1, b1, w2, b2] in &self.blocks {
            let h = x.matmul(&w1.t()).add(b1).map(crate::gpt::gelu_tanh);
            x = x.add(&h.matmul(&w2.t()).add(b2));
        }
        x
    }

    /// The weights, uploaded once.
    pub fn upload(&self, dev: &Device) -> Vec<[GpuTensor; 4]> {
        self.blocks
            .iter()
            .map(|b| {
                [
                    dev.upload(&b[0]),
                    dev.upload(&b[1]),
                    dev.upload(&b[2]),
                    dev.upload(&b[3]),
                ]
            })
            .collect()
    }
}

/// The same forward pass with every number staying on the GPU.
pub fn forward_resident(dev: &Device, weights: &[[GpuTensor; 4]], x: &GpuTensor) -> GpuTensor {
    let mut out: Option<GpuTensor> = None;
    for [w1, b1, w2, b2] in weights {
        let x = out.as_ref().unwrap_or(x);
        let h = dev.gelu_tanh(&dev.linear(x, w1, b1));
        out = Some(dev.add(x, &dev.linear(&h, w2, b2)));
    }
    out.expect("forward_resident: no blocks")
}
