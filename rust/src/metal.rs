//! Lesson 7b: matrix multiply on the Mac's GPU, through Metal, with no libraries.
//!
//! Metal is an Objective-C API. Under the hood every Objective-C call `[obj doThing:x]` is a C
//! function call, `objc_msgSend(obj, "doThing:", x)`, so Rust can talk to it directly through
//! the C interface. That's all the `unsafe` code below is.
//!
//! How a GPU matmul works (the kernel source is `KERNEL` below):
//! - Thousands of threads run at once, each computing one number of the output.
//! - Threads are grouped 16 × 16. Each group copies a 16 × 16 tile of A and of B into fast
//!   on-chip memory ("threadgroup memory"), waits for everyone (a barrier), multiplies the
//!   tiles, and moves to the next tile. Each number fetched from slow memory is reused 16 times.
//! - Each thread still adds its sum in a fixed order, so the GPU gives the same answer every
//!   run. It isn't bit-identical to the CPU, though: the GPU uses fused multiply-add (one rounding
//!   instead of two), so the last digits differ. Comparing CPU and GPU results needs a tolerance.
//!
//! Lesson 13 added three things for training: the kernel is batched (one dispatch does a whole
//! bmm), it can read either input stored transposed (so `w.t()` needn't be copied into order),
//! and buffers can be kept and reused between calls instead of made fresh each time
//! ([`Gpu::set_pool`]). It also keeps count of where each call's time goes ([`GpuTimes`]).

#![allow(non_upper_case_globals)]

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::{c_char, c_void, CString};
use std::ptr;
use std::time::Instant;

pub(crate) type Id = *mut c_void;
type Sel = *const c_void;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct MtlSize {
    pub(crate) width: u64,
    pub(crate) height: u64,
    pub(crate) depth: u64,
}

#[link(name = "objc")]
extern "C" {
    pub(crate) fn objc_getClass(name: *const c_char) -> Id;
    fn sel_registerName(name: *const c_char) -> Sel;
    fn objc_msgSend();
    pub(crate) fn objc_autoreleasePoolPush() -> *mut c_void;
    pub(crate) fn objc_autoreleasePoolPop(pool: *mut c_void);
}

#[link(name = "Metal", kind = "framework")]
extern "C" {
    pub(crate) fn MTLCreateSystemDefaultDevice() -> Id;
}

#[link(name = "Foundation", kind = "framework")]
extern "C" {}

fn sel(name: &str) -> Sel {
    let c = CString::new(name).unwrap();
    unsafe { sel_registerName(c.as_ptr()) }
}

// objc_msgSend has to be called with the exact argument types of each method, so it's cast to
// the right function type at each call. One helper per argument count.
pub(crate) unsafe fn send0<R>(obj: Id, s: &str) -> R {
    let f: extern "C" fn(Id, Sel) -> R = std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, sel(s))
}
pub(crate) unsafe fn send1<A, R>(obj: Id, s: &str, a: A) -> R {
    let f: extern "C" fn(Id, Sel, A) -> R = std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, sel(s), a)
}
pub(crate) unsafe fn send2<A, B, R>(obj: Id, s: &str, a: A, b: B) -> R {
    let f: extern "C" fn(Id, Sel, A, B) -> R = std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, sel(s), a, b)
}
pub(crate) unsafe fn send3<A, B, C, R>(obj: Id, s: &str, a: A, b: B, c: C) -> R {
    let f: extern "C" fn(Id, Sel, A, B, C) -> R = std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, sel(s), a, b, c)
}

pub(crate) unsafe fn ns_string(text: &str) -> Id {
    let c = CString::new(text).unwrap();
    send1(objc_getClass(c"NSString".as_ptr()), "stringWithUTF8String:", c.as_ptr())
}

pub(crate) unsafe fn error_text(err: Id) -> String {
    if err.is_null() {
        return "unknown error".into();
    }
    let desc: Id = send0(err, "localizedDescription");
    let utf8: *const c_char = send0(desc, "UTF8String");
    std::ffi::CStr::from_ptr(utf8).to_string_lossy().into_owned()
}

pub(crate) const KERNEL: &str = r#"
#include <metal_stdlib>
using namespace metal;
constant uint T = 16;

// Batched: the third grid dimension picks which matrix of the batch. A plain matmul is a
// batch of 1. Each thread still makes one output number, adding in a fixed order.
kernel void bmm(device const float* a [[buffer(0)]],
                device const float* b [[buffer(1)]],
                device float* c       [[buffer(2)]],
                constant uint4& dims  [[buffer(3)]],
                uint3 gid [[thread_position_in_grid]],
                uint3 lid [[thread_position_in_threadgroup]]) {
    uint m = dims.x, k = dims.y, n = dims.z;
    uint row = gid.y, col = gid.x;
    a += (ulong)gid.z * m * k;
    b += (ulong)gid.z * k * n;
    c += (ulong)gid.z * m * n;
    threadgroup float ta[T][T];
    threadgroup float tb[T][T];
    float acc = 0.0;
    for (uint t = 0; t < k; t += T) {
        // Each thread fetches one number of each tile (0 past the edges).
        // dims.w bit 0: a is stored transposed, [k, m]; bit 1: b is stored [n, k] (lesson 13).
        uint ka = t + lid.x, kb = t + lid.y;
        ta[lid.y][lid.x] = (row < m && ka < k) ? ((dims.w & 1) ? a[ka * m + row] : a[row * k + ka]) : 0.0;
        tb[lid.y][lid.x] = (col < n && kb < k) ? ((dims.w & 2) ? b[col * k + kb] : b[kb * n + col]) : 0.0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < T; i++) {
            acc += ta[lid.y][i] * tb[i][lid.x];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < m && col < n) {
        c[row * n + col] = acc;
    }
}
"#;

/// Where a GPU matmul's time went, added up over calls (lesson 13). Seconds.
#[derive(Clone, Copy, Default, Debug)]
pub struct GpuTimes {
    pub calls: u64,
    /// Getting the inputs into GPU-visible memory: a fresh buffer each call (allocate + copy),
    /// or, with the pool on, a memcpy into a buffer kept from an earlier call.
    pub copy_in: f64,
    /// From handing the work to the GPU until it says it's done (launch + run + wake-up).
    pub run: f64,
    /// The part of `run` the GPU itself spent on the kernel (Metal's own timestamps).
    pub kernel: f64,
    /// Copying the result back into a Rust Vec, and returning or freeing the buffers.
    pub copy_out: f64,
}

/// A Metal device with the matmul kernel compiled and ready.
pub struct Gpu {
    device: Id,
    queue: Id,
    pipeline: Id,
    /// Lesson 13: spare buffers from earlier calls, by size in bytes, when `pool` is on.
    spare: RefCell<HashMap<u64, Vec<Id>>>,
    pool: Cell<bool>,
    times: Cell<GpuTimes>,
}

impl Gpu {
    /// None if there's no Metal GPU (or the kernel won't compile, with the reason).
    pub fn new() -> Result<Gpu, String> {
        unsafe {
            let pool = objc_autoreleasePoolPush();
            let result = (|| {
                let device = MTLCreateSystemDefaultDevice();
                if device.is_null() {
                    return Err("no Metal device".to_string());
                }
                let queue: Id = send0(device, "newCommandQueue");
                let mut err: Id = ptr::null_mut();
                let library: Id = send3(
                    device,
                    "newLibraryWithSource:options:error:",
                    ns_string(KERNEL),
                    ptr::null_mut::<c_void>(),
                    &mut err as *mut Id,
                );
                if library.is_null() {
                    return Err(format!("kernel didn't compile: {}", error_text(err)));
                }
                let function: Id = send1(library, "newFunctionWithName:", ns_string("bmm"));
                let pipeline: Id = send2(
                    device,
                    "newComputePipelineStateWithFunction:error:",
                    function,
                    &mut err as *mut Id,
                );
                send0::<()>(function, "release");
                send0::<()>(library, "release");
                if pipeline.is_null() {
                    return Err(format!("pipeline failed: {}", error_text(err)));
                }
                Ok(Gpu {
                    device,
                    queue,
                    pipeline,
                    spare: RefCell::new(HashMap::new()),
                    pool: Cell::new(false),
                    times: Cell::new(GpuTimes::default()),
                })
            })();
            objc_autoreleasePoolPop(pool);
            // EVERY error path, not just the null device: a GPU that cannot compile the kernel
            // means the Metal tests did not run either, which is the thing being policed.
            result.map_err(|why| crate::device::gpu_unavailable(&why))
        }
    }

    /// The GPU's name, e.g. "Apple M6".
    pub fn name(&self) -> String {
        unsafe {
            let pool = objc_autoreleasePoolPush();
            let s: Id = send0(self.device, "name");
            let utf8: *const c_char = send0(s, "UTF8String");
            let out = std::ffi::CStr::from_ptr(utf8).to_string_lossy().into_owned();
            objc_autoreleasePoolPop(pool);
            out
        }
    }

    /// c[m, n] = a[m, k] · b[k, n], row-major slices, computed on the GPU.
    /// Includes copying the inputs to the GPU and the result back.
    pub fn matmul(&self, a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
        self.bmm(a, b, 1, m, k, n)
    }

    /// Lesson 13: keep buffers between calls instead of making new ones (off by default).
    pub fn set_pool(&self, on: bool) {
        self.pool.set(on);
        if !on {
            for (_, bufs) in self.spare.borrow_mut().drain() {
                for buf in bufs {
                    unsafe { send0::<()>(buf, "release") };
                }
            }
        }
    }

    /// Time spent so far, then start counting again from 0.
    pub fn take_times(&self) -> GpuTimes {
        self.times.replace(GpuTimes::default())
    }

    /// A buffer of `bytes` bytes: a spare one if the pool has it, else a new one.
    /// Shared storage (option 0): on Apple chips the CPU and GPU use the same memory.
    unsafe fn buffer(&self, bytes: u64) -> Id {
        if self.pool.get() {
            if let Some(buf) = self.spare.borrow_mut().get_mut(&bytes).and_then(Vec::pop) {
                return buf;
            }
        }
        send2(self.device, "newBufferWithLength:options:", bytes, 0u64)
    }

    unsafe fn give_back(&self, buf: Id, bytes: u64) {
        if self.pool.get() {
            self.spare.borrow_mut().entry(bytes).or_default().push(buf);
        } else {
            send0::<()>(buf, "release");
        }
    }

    /// c[batch, m, n] = a[batch, m, k] · b[batch, k, n], one dispatch for the whole batch.
    pub fn bmm(&self, a: &[f32], b: &[f32], batch: usize, m: usize, k: usize, n: usize) -> Vec<f32> {
        self.bmm_t(a, false, b, false, batch, m, k, n)
    }

    /// The same, but `a_t` says a is stored as [batch, k, m] (each matrix transposed) and `b_t`
    /// says b is stored as [batch, n, k]. The kernel reads them that way, so a transposed view
    /// never has to be copied into order first. Same sums in the same order: same bits.
    #[allow(clippy::too_many_arguments)]
    pub fn bmm_t(
        &self,
        a: &[f32],
        a_t: bool,
        b: &[f32],
        b_t: bool,
        batch: usize,
        m: usize,
        k: usize,
        n: usize,
    ) -> Vec<f32> {
        assert_eq!(a.len(), batch * m * k);
        assert_eq!(b.len(), batch * k * n);
        let mut out = vec![0.0f32; batch * m * n];
        if out.is_empty() {
            return out;
        }
        let mut t = self.times.get();
        unsafe {
            let pool = objc_autoreleasePoolPush();
            let clock = Instant::now();
            let fill = |data: &[f32]| -> (Id, u64) {
                let bytes = (data.len().max(1) * 4) as u64;
                if self.pool.get() {
                    let buf = self.buffer(bytes);
                    let dst: *mut f32 = send0(buf, "contents");
                    ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len());
                    (buf, bytes)
                } else {
                    let buf = send3(
                        self.device,
                        "newBufferWithBytes:length:options:",
                        data.as_ptr() as *const c_void,
                        bytes,
                        0u64,
                    );
                    (buf, bytes)
                }
            };
            let ((ba, na), (bb, nb)) = (fill(a), fill(b));
            let nc = (out.len() * 4) as u64;
            let bc = self.buffer(nc);
            let dims: [u32; 4] = [m as u32, k as u32, n as u32, a_t as u32 | (b_t as u32) << 1];
            t.copy_in += clock.elapsed().as_secs_f64();

            let clock = Instant::now();
            let commands: Id = send0(self.queue, "commandBuffer");
            let enc: Id = send0(commands, "computeCommandEncoder");
            send1::<Id, ()>(enc, "setComputePipelineState:", self.pipeline);
            for (i, buf) in [ba, bb, bc].into_iter().enumerate() {
                send3::<Id, u64, u64, ()>(enc, "setBuffer:offset:atIndex:", buf, 0, i as u64);
            }
            send3::<*const c_void, u64, u64, ()>(
                enc,
                "setBytes:length:atIndex:",
                dims.as_ptr() as *const c_void,
                16,
                3,
            );
            let groups = MtlSize {
                width: n.div_ceil(16) as u64,
                height: m.div_ceil(16) as u64,
                depth: batch as u64,
            };
            let threads = MtlSize {
                width: 16,
                height: 16,
                depth: 1,
            };
            send2::<MtlSize, MtlSize, ()>(enc, "dispatchThreadgroups:threadsPerThreadgroup:", groups, threads);
            send0::<()>(enc, "endEncoding");
            send0::<()>(commands, "commit");
            send0::<()>(commands, "waitUntilCompleted");
            t.run += clock.elapsed().as_secs_f64();
            let (gpu_start, gpu_end): (f64, f64) = (send0(commands, "GPUStartTime"), send0(commands, "GPUEndTime"));
            t.kernel += (gpu_end - gpu_start).max(0.0);

            let clock = Instant::now();
            let result: *const f32 = send0(bc, "contents");
            ptr::copy_nonoverlapping(result, out.as_mut_ptr(), out.len());
            for (buf, bytes) in [(ba, na), (bb, nb), (bc, nc)] {
                self.give_back(buf, bytes);
            }
            objc_autoreleasePoolPop(pool);
            t.copy_out += clock.elapsed().as_secs_f64();
        }
        t.calls += 1;
        self.times.set(t);
        out
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        self.set_pool(false);
        unsafe {
            send0::<()>(self.pipeline, "release");
            send0::<()>(self.queue, "release");
            send0::<()>(self.device, "release");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels;
    use crate::rng::Rng;

    #[test]
    fn gpu_matmul_matches_the_cpu() {
        let gpu = match Gpu::new() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: {e}");
                return;
            }
        };
        let mut rng = Rng::new(1);
        for &(m, k, n) in &[
            (1, 1, 1),
            (3, 5, 7),
            (16, 16, 16),
            (17, 33, 15),
            (130, 70, 90),
            (256, 512, 128),
        ] {
            let a: Vec<f32> = (0..m * k).map(|_| rng.range(-1.0, 1.0) as f32).collect();
            let b: Vec<f32> = (0..k * n).map(|_| rng.range(-1.0, 1.0) as f32).collect();
            let (g, c) = (gpu.matmul(&a, &b, m, k, n), kernels::matmul(&a, &b, m, k, n));
            for (x, y) in g.iter().zip(&c) {
                assert!(
                    (x - y).abs() < 1e-4 * (1.0 + y.abs()),
                    "{m}x{k}x{n}: gpu {x} vs cpu {y}"
                );
            }
        }
    }

    #[test]
    fn gpu_bmm_matches_the_cpu_with_and_without_the_pool() {
        let Ok(gpu) = Gpu::new() else { return };
        let mut rng = Rng::new(3);
        for pool in [false, true] {
            gpu.set_pool(pool);
            for &(batch, m, k, n) in &[(1, 3, 5, 7), (7, 2, 32, 2), (5, 17, 33, 15), (3, 40, 20, 50)] {
                let a: Vec<f32> = (0..batch * m * k).map(|_| rng.range(-1.0, 1.0) as f32).collect();
                let b: Vec<f32> = (0..batch * k * n).map(|_| rng.range(-1.0, 1.0) as f32).collect();
                for _ in 0..2 {
                    // twice, so the second call (pool on) reuses the first call's buffers
                    let (g, c) = (gpu.bmm(&a, &b, batch, m, k, n), kernels::bmm(&a, &b, batch, m, k, n));
                    for (x, y) in g.iter().zip(&c) {
                        assert!(
                            (x - y).abs() < 1e-4 * (1.0 + y.abs()),
                            "{batch}x{m}x{k}x{n}: gpu {x} vs cpu {y}"
                        );
                    }
                }
            }
        }
        assert!(gpu.take_times().calls == 16);
    }

    #[test]
    fn reading_transposed_inputs_gives_the_same_bits() {
        let Ok(gpu) = Gpu::new() else { return };
        let mut rng = Rng::new(4);
        let (batch, m, k, n) = (3, 19, 37, 23);
        let a: Vec<f32> = (0..batch * m * k).map(|_| rng.range(-1.0, 1.0) as f32).collect();
        let b: Vec<f32> = (0..batch * k * n).map(|_| rng.range(-1.0, 1.0) as f32).collect();
        let transpose = |x: &[f32], r: usize, c: usize| -> Vec<f32> {
            let mut out = vec![0.0; x.len()];
            for z in 0..batch {
                for i in 0..r {
                    for j in 0..c {
                        out[z * r * c + j * r + i] = x[z * r * c + i * c + j];
                    }
                }
            }
            out
        };
        let (at, bt) = (transpose(&a, m, k), transpose(&b, k, n));
        let plain = gpu.bmm(&a, &b, batch, m, k, n);
        for (aa, fa, bb, fb) in [(&at, true, &b, false), (&a, false, &bt, true), (&at, true, &bt, true)] {
            let got = gpu.bmm_t(aa, fa, bb, fb, batch, m, k, n);
            assert!(
                got.iter().zip(&plain).all(|(x, y)| x.to_bits() == y.to_bits()),
                "a_t {fa}, b_t {fb}"
            );
        }
    }

    #[test]
    fn gpu_gives_the_same_answer_every_run() {
        let Ok(gpu) = Gpu::new() else { return };
        let mut rng = Rng::new(2);
        let (m, k, n) = (64, 300, 48);
        let a: Vec<f32> = (0..m * k).map(|_| rng.range(-1.0, 1.0) as f32).collect();
        let b: Vec<f32> = (0..k * n).map(|_| rng.range(-1.0, 1.0) as f32).collect();
        let first = gpu.matmul(&a, &b, m, k, n);
        for _ in 0..5 {
            assert!(gpu
                .matmul(&a, &b, m, k, n)
                .iter()
                .zip(&first)
                .all(|(x, y)| x.to_bits() == y.to_bits()));
        }
    }
}
