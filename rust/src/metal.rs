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

#![allow(non_upper_case_globals)]

use std::ffi::{c_char, c_void, CString};
use std::ptr;

type Id = *mut c_void;
type Sel = *const c_void;

#[repr(C)]
#[derive(Clone, Copy)]
struct MtlSize {
    width: u64,
    height: u64,
    depth: u64,
}

#[link(name = "objc")]
extern "C" {
    fn objc_getClass(name: *const c_char) -> Id;
    fn sel_registerName(name: *const c_char) -> Sel;
    fn objc_msgSend();
    fn objc_autoreleasePoolPush() -> *mut c_void;
    fn objc_autoreleasePoolPop(pool: *mut c_void);
}

#[link(name = "Metal", kind = "framework")]
extern "C" {
    fn MTLCreateSystemDefaultDevice() -> Id;
}

#[link(name = "Foundation", kind = "framework")]
extern "C" {}

fn sel(name: &str) -> Sel {
    let c = CString::new(name).unwrap();
    unsafe { sel_registerName(c.as_ptr()) }
}

// objc_msgSend has to be called with the exact argument types of each method, so it's cast to
// the right function type at each call. One helper per argument count.
unsafe fn send0<R>(obj: Id, s: &str) -> R {
    let f: extern "C" fn(Id, Sel) -> R = std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, sel(s))
}
unsafe fn send1<A, R>(obj: Id, s: &str, a: A) -> R {
    let f: extern "C" fn(Id, Sel, A) -> R = std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, sel(s), a)
}
unsafe fn send2<A, B, R>(obj: Id, s: &str, a: A, b: B) -> R {
    let f: extern "C" fn(Id, Sel, A, B) -> R = std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, sel(s), a, b)
}
unsafe fn send3<A, B, C, R>(obj: Id, s: &str, a: A, b: B, c: C) -> R {
    let f: extern "C" fn(Id, Sel, A, B, C) -> R = std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, sel(s), a, b, c)
}

unsafe fn ns_string(text: &str) -> Id {
    let c = CString::new(text).unwrap();
    send1(objc_getClass(c"NSString".as_ptr()), "stringWithUTF8String:", c.as_ptr())
}

unsafe fn error_text(err: Id) -> String {
    if err.is_null() {
        return "unknown error".into();
    }
    let desc: Id = send0(err, "localizedDescription");
    let utf8: *const c_char = send0(desc, "UTF8String");
    std::ffi::CStr::from_ptr(utf8).to_string_lossy().into_owned()
}

const KERNEL: &str = r#"
#include <metal_stdlib>
using namespace metal;
constant uint T = 16;

kernel void matmul(device const float* a [[buffer(0)]],
                   device const float* b [[buffer(1)]],
                   device float* c       [[buffer(2)]],
                   constant uint4& dims  [[buffer(3)]],
                   uint2 gid [[thread_position_in_grid]],
                   uint2 lid [[thread_position_in_threadgroup]]) {
    uint m = dims.x, k = dims.y, n = dims.z;
    uint row = gid.y, col = gid.x;
    threadgroup float ta[T][T];
    threadgroup float tb[T][T];
    float acc = 0.0;
    for (uint t = 0; t < k; t += T) {
        // Each thread fetches one number of each tile (0 past the edges).
        ta[lid.y][lid.x] = (row < m && t + lid.x < k) ? a[row * k + t + lid.x] : 0.0;
        tb[lid.y][lid.x] = (col < n && t + lid.y < k) ? b[(t + lid.y) * n + col] : 0.0;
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

/// A Metal device with the matmul kernel compiled and ready.
pub struct Gpu {
    device: Id,
    queue: Id,
    pipeline: Id,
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
                let library: Id =
                    send3(device, "newLibraryWithSource:options:error:", ns_string(KERNEL), ptr::null_mut::<c_void>(), &mut err as *mut Id);
                if library.is_null() {
                    return Err(format!("kernel didn't compile: {}", error_text(err)));
                }
                let function: Id = send1(library, "newFunctionWithName:", ns_string("matmul"));
                let pipeline: Id = send2(device, "newComputePipelineStateWithFunction:error:", function, &mut err as *mut Id);
                send0::<()>(function, "release");
                send0::<()>(library, "release");
                if pipeline.is_null() {
                    return Err(format!("pipeline failed: {}", error_text(err)));
                }
                Ok(Gpu { device, queue, pipeline })
            })();
            objc_autoreleasePoolPop(pool);
            result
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
        assert_eq!(a.len(), m * k);
        assert_eq!(b.len(), k * n);
        let mut out = vec![0.0f32; m * n];
        if out.is_empty() {
            return out;
        }
        unsafe {
            let pool = objc_autoreleasePoolPush();
            // Shared storage (option 0): on Apple chips the CPU and GPU use the same memory.
            let buffer = |data: &[f32]| -> Id {
                send3(self.device, "newBufferWithBytes:length:options:", data.as_ptr() as *const c_void, (data.len().max(1) * 4) as u64, 0u64)
            };
            let (ba, bb) = (buffer(a), buffer(b));
            let bc: Id = send2(self.device, "newBufferWithLength:options:", (m * n * 4) as u64, 0u64);
            let dims: [u32; 4] = [m as u32, k as u32, n as u32, 0];

            let commands: Id = send0(self.queue, "commandBuffer");
            let enc: Id = send0(commands, "computeCommandEncoder");
            send1::<Id, ()>(enc, "setComputePipelineState:", self.pipeline);
            for (i, buf) in [ba, bb, bc].into_iter().enumerate() {
                send3::<Id, u64, u64, ()>(enc, "setBuffer:offset:atIndex:", buf, 0, i as u64);
            }
            send3::<*const c_void, u64, u64, ()>(enc, "setBytes:length:atIndex:", dims.as_ptr() as *const c_void, 16, 3);
            let groups = MtlSize { width: n.div_ceil(16) as u64, height: m.div_ceil(16) as u64, depth: 1 };
            let threads = MtlSize { width: 16, height: 16, depth: 1 };
            send2::<MtlSize, MtlSize, ()>(enc, "dispatchThreadgroups:threadsPerThreadgroup:", groups, threads);
            send0::<()>(enc, "endEncoding");
            send0::<()>(commands, "commit");
            send0::<()>(commands, "waitUntilCompleted");

            let result: *const f32 = send0(bc, "contents");
            ptr::copy_nonoverlapping(result, out.as_mut_ptr(), m * n);
            for buf in [ba, bb, bc] {
                send0::<()>(buf, "release");
            }
            objc_autoreleasePoolPop(pool);
        }
        out
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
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
        for &(m, k, n) in &[(1, 1, 1), (3, 5, 7), (16, 16, 16), (17, 33, 15), (130, 70, 90), (256, 512, 128)] {
            let a: Vec<f32> = (0..m * k).map(|_| rng.range(-1.0, 1.0) as f32).collect();
            let b: Vec<f32> = (0..k * n).map(|_| rng.range(-1.0, 1.0) as f32).collect();
            let (g, c) = (gpu.matmul(&a, &b, m, k, n), kernels::matmul(&a, &b, m, k, n));
            for (x, y) in g.iter().zip(&c) {
                assert!((x - y).abs() < 1e-4 * (1.0 + y.abs()), "{m}x{k}x{n}: gpu {x} vs cpu {y}");
            }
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
            assert!(gpu.matmul(&a, &b, m, k, n).iter().zip(&first).all(|(x, y)| x.to_bits() == y.to_bits()));
        }
    }
}
