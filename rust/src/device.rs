//! Lesson 13: training on the GPU.
//!
//! Every matmul and batched matmul in burst (forward and backward) goes through [`bmm`] here.
//! By default it runs the CPU kernel from lesson 7. Inside a [`use_gpu`] scope, any matmul
//! with at least `min_work` multiply-adds runs on the Metal GPU instead (lesson 7b), copying
//! its inputs in and its result out each time. Nothing else moves: element-wise ops, softmax,
//! the optimizer and autograd itself stay on the CPU.
//!
//! The choice is **per thread** (a thread-local), so a test that turns the GPU on can't change
//! the answers of a CPU test running beside it. Off macOS, or with no GPU, `use_gpu` says why
//! and the caller carries on with the CPU.
//!
//! Every call also adds to a few counters ([`take_stats`]), so a training step's matmul time
//! can be split into gathering the inputs, the arithmetic, and the copies.

use std::cell::Cell;
use std::time::Instant;

use crate::tensor::Tensor;

#[cfg(target_os = "macos")]
use crate::metal::{Gpu, GpuTimes};

/// Where matmul time went, added up since the last [`take_stats`]. Seconds.
#[derive(Clone, Copy, Default, Debug)]
pub struct Stats {
    pub calls: u64,
    pub gpu_calls: u64,
    /// Multiply-adds done, CPU and GPU together.
    pub work: u64,
    /// Everything inside matmul, start to finish.
    pub total: f64,
    /// Copying views (like a transpose) into plain row-major order first.
    pub gather: f64,
    /// The CPU kernel.
    pub cpu: f64,
    /// The GPU calls, start to finish, then split up (copies, launch and wait, kernel).
    pub gpu: f64,
    pub gpu_copy_in: f64,
    pub gpu_run: f64,
    pub gpu_kernel: f64,
    pub gpu_copy_out: f64,
}

thread_local! {
    /// None: CPU only. Some(n): matmuls with at least n multiply-adds go to the GPU.
    static MIN_WORK: Cell<Option<usize>> = const { Cell::new(None) };
    static STATS: Cell<Stats> = Cell::new(Stats::default());
}

#[cfg(target_os = "macos")]
thread_local! {
    /// One GPU per thread, made the first time it's asked for. Metal objects aren't shared
    /// between threads here, which keeps the unsafe code simple.
    static GPU: std::cell::OnceCell<Result<Gpu, String>> = const { std::cell::OnceCell::new() };
}

#[cfg(target_os = "macos")]
fn with_gpu<R>(f: impl FnOnce(&Gpu) -> R) -> Result<R, String> {
    GPU.with(|cell| match cell.get_or_init(Gpu::new) {
        Ok(gpu) => Ok(f(gpu)),
        Err(e) => Err(e.clone()),
    })
}

/// Is there a GPU this thread can use? Err says why not.
pub fn gpu_available() -> Result<(), String> {
    #[cfg(target_os = "macos")]
    return with_gpu(|_| ());
    #[cfg(not(target_os = "macos"))]
    Err("the GPU path is Metal, so macOS only".into())
}

/// While this lives, matmuls of at least `min_work` multiply-adds on this thread use the GPU.
/// Dropping it puts back whatever was chosen before.
pub struct OnGpu {
    before: Option<usize>,
}

impl Drop for OnGpu {
    fn drop(&mut self) {
        MIN_WORK.with(|c| c.set(self.before));
    }
}

/// A threshold is "all of them" (0) or "none of them" (`usize::MAX`). Anything in between makes
/// the device depend on the shape, which makes the bits depend on the shape.
///
/// `1` counts as shape-dependent even though only an empty matmul has fewer than 1 multiply-add,
/// so `use_gpu(1)` is refused where `use_gpu(0)` is allowed. Over-strict by one, and left that
/// way: "0 means all" is the documented spelling, and a rule with no edge cases is easier to
/// trust than one with a special case nobody needs.
fn shape_dependent(min_work: usize) -> bool {
    min_work != 0 && min_work != usize::MAX
}

/// Why a middling threshold is refused in deterministic mode. One message, because the check
/// happens in two places and the two must not drift apart.
fn threshold_complaint(min_work: usize) -> String {
    format!(
        "matmuls of at least {min_work} multiply-adds would go to the GPU and smaller ones would \
         stay on the CPU. The two kernels group their sums differently, so changing a batch size \
         could move a matmul across that line and silently change the answer. Use use_gpu(0) for \
         all of them or use_gpu(usize::MAX) for none"
    )
}

/// Send matmuls with at least `min_work` multiply-adds to the GPU (0 = all of them).
/// Err if there's no GPU; then nothing changes and everything stays on the CPU.
///
/// A threshold other than "all of them" or "none of them" makes the device depend on the
/// shape, which makes the bits depend on the shape, so it is refused in deterministic mode.
/// See [`crate::determinism`].
///
/// Refused here *and* at the dispatch site in [`bmm`], because the two orders are both real:
/// entering deterministic mode and then calling `use_gpu(100_000)` is caught here, and calling
/// `use_gpu(100_000)` and *then* entering deterministic mode is caught there. Only checking
/// here would leave the second order running with the hazard fully live, which is what an
/// earlier version of this did.
pub fn use_gpu(min_work: usize) -> Result<OnGpu, String> {
    gpu_available()?;
    if shape_dependent(min_work) {
        crate::determinism::refuse(&format!(
            "use_gpu({min_work}) is being called: {}",
            threshold_complaint(min_work)
        ));
    }
    let before = MIN_WORK.with(|c| c.replace(Some(min_work)));
    Ok(OnGpu { before })
}

/// Lesson 13, step 3: keep the GPU's buffers between calls instead of making new ones each time.
/// Does nothing without a GPU.
pub fn set_buffer_pool(on: bool) {
    #[cfg(target_os = "macos")]
    let _ = with_gpu(|g| g.set_pool(on));
    #[cfg(not(target_os = "macos"))]
    let _ = on;
}

/// The counters so far, then start again from 0.
pub fn take_stats() -> Stats {
    #[allow(unused_mut)]
    let mut s = STATS.with(|c| c.replace(Stats::default()));
    #[cfg(target_os = "macos")]
    {
        // Only look at a GPU that already exists; don't make one just to read zeros.
        let t: GpuTimes = GPU.with(|cell| match cell.get() {
            Some(Ok(g)) => g.take_times(),
            _ => GpuTimes::default(),
        });
        s.gpu_copy_in = t.copy_in;
        s.gpu_run = t.run;
        s.gpu_kernel = t.kernel;
        s.gpu_copy_out = t.copy_out;
    }
    s
}

/// A matmul input: borrowed straight from the tensor's buffer when it's already in the right
/// order, otherwise a copy put in order.
enum Input<'a> {
    Borrowed(std::cell::Ref<'a, [f32]>),
    Copied(Vec<f32>),
}

impl std::ops::Deref for Input<'_> {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        match self {
            Input::Borrowed(r) => r,
            Input::Copied(v) => v,
        }
    }
}

/// The input in row-major order, plus whether it's stored transposed instead (only when
/// `transposed_ok`: the GPU kernel can read that layout; the CPU kernel can't).
fn gather(t: &Tensor, transposed_ok: bool) -> (Input<'_>, bool) {
    if let Some(r) = t.in_order() {
        return (Input::Borrowed(r), false);
    }
    if transposed_ok {
        if let Some(r) = t.transposed_in_order() {
            return (Input::Borrowed(r), true);
        }
    }
    (Input::Copied(t.to_vec()), false)
}

thread_local! {
    static DIRECT_TRANSPOSES: Cell<bool> = const { Cell::new(true) };
}

/// Lesson 13: let the GPU read transposed views (like `w.t()`) as they are (the default), or
/// copy them into order on the CPU first like the CPU path does (to measure what that costs).
pub fn set_direct_transposes(on: bool) {
    DIRECT_TRANSPOSES.with(|c| c.set(on));
}

/// c[batch, m, n] = a[batch, m, k] · b[batch, k, n] for tensors of any strides (matmul is a
/// batch of 1). Picks the device, and keeps the counters.
pub(crate) fn bmm(a: &Tensor, b: &Tensor, batch: usize, m: usize, k: usize, n: usize) -> Vec<f32> {
    let start = Instant::now();
    let work = batch * m * k * n;
    let min_work = MIN_WORK.with(|c| c.get());
    // The authoritative place to catch a shape-dependent device choice: whatever order the
    // threshold and the deterministic scope were set up in, every matmul comes through here.
    // `is_on()` is one thread-local read, and the message is only built when it is true, so
    // nothing is paid for this outside deterministic mode.
    if crate::determinism::is_on() && min_work.is_some_and(shape_dependent) {
        let min = min_work.expect("just checked");
        crate::determinism::refuse(&format!(
            "a matmul of {work} multiply-adds is being dispatched while a threshold of {min} is \
             set: {}",
            threshold_complaint(min)
        ));
    }
    let on_gpu = cfg!(target_os = "macos") && min_work.is_some_and(|min| work >= min);
    let direct = on_gpu && DIRECT_TRANSPOSES.with(|c| c.get());
    let ((av, a_t), (bv, b_t)) = (gather(a, direct), gather(b, direct));
    let gathered = Instant::now();

    #[allow(unused_mut)]
    let mut out = None;
    #[allow(unused_mut)]
    let mut why_not: Option<String> = None;
    #[cfg(target_os = "macos")]
    if on_gpu {
        match with_gpu(|g| g.bmm_t(&av, a_t, &bv, b_t, batch, m, k, n)) {
            Ok(v) => out = Some(v),
            // Keep the reason: a refusal that cannot say why Metal failed sends you looking in
            // the wrong place.
            Err(e) => why_not = Some(e),
        }
    }
    let used_gpu = out.is_some();
    if on_gpu && !used_gpu {
        // The GPU was asked for and could not do it. Falling back to the CPU kernel here returns
        // CPU bits from what the caller believes was a GPU run: a silent divergence, and the
        // worst kind, because the run looks fine. Outside deterministic mode we keep the old
        // behaviour (the point of lessons 13-20 is that the CPU path always works); inside it,
        // stop.
        //
        // **This is currently unreachable, and is a guard rather than a fix.** `Gpu::bmm_t`
        // returns `Vec<f32>` and not a `Result`, so the only error `with_gpu` can produce is a
        // failed `Gpu::new()` — and that is already ruled out, because `MIN_WORK` can only be
        // set by `use_gpu`, which calls `gpu_available()` first and initialises the very same
        // thread-local GPU. So there is no test for this branch: there is no way to reach it
        // without fault injection. It is here because the day a Metal call *does* learn to
        // fail — a command buffer error, a device lost — the fallback is written and waiting,
        // and this is the difference between finding out and not.
        let reason = why_not.as_deref().unwrap_or("no reason given");
        crate::determinism::refuse(&format!(
            "a Metal call failed ({reason}) and the CPU kernel would answer instead"
        ));
    }
    let out = out.unwrap_or_else(|| {
        // (If a GPU call ever fell through to here, re-gather anything read transposed.)
        let (ac, bc) = (a_t.then(|| a.to_vec()), b_t.then(|| b.to_vec()));
        let (av, bv) = (ac.as_deref().unwrap_or(&av), bc.as_deref().unwrap_or(&bv));
        if batch == 1 {
            crate::kernels::matmul(av, bv, m, k, n)
        } else {
            crate::kernels::bmm(av, bv, batch, m, k, n)
        }
    });

    let done = Instant::now();
    STATS.with(|c| {
        let mut s = c.get();
        s.calls += 1;
        s.work += work as u64;
        s.total += (done - start).as_secs_f64();
        s.gather += (gathered - start).as_secs_f64();
        if used_gpu {
            s.gpu_calls += 1;
            s.gpu += (done - gathered).as_secs_f64();
        } else {
            s.cpu += (done - gathered).as_secs_f64();
        }
        c.set(s);
    });
    out
}
