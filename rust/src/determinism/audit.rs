//! Measuring determinism instead of claiming it.
//!
//! Every number this module produces comes from running the thing twice and comparing. Nothing
//! here is a constant anyone typed in. [`run`] does a whole sweep and hands back a [`Report`]
//! you can print; the individual checks are public so a test can assert on one of them.
//!
//! The checks, and what each one would catch:
//!
//! - [`repeats_bitwise`] — the same computation twice in the same process. Catches anything
//!   that reads the clock, the address of an allocation, or a shared mutable counter.
//!   **Must be bit-identical.** A test asserts it.
//! - [`threads_change_nothing`] — the same computation at 1 thread and at many. Catches a
//!   kernel that splits a sum across threads. **Must be bit-identical.** A test asserts it.
//! - [`batch_rows_divergence`] — the same rows, alone and inside a taller batch. Measured, and
//!   it comes back identical: how many rows are below yours does not change yours.
//! - [`zero_padding_divergence`] and [`gpu_reduction_padding_divergence`] — the same numbers with
//!   zeros appended. **Are not zero and cannot be**, because the grouping of a float sum
//!   depends on how many numbers are in it. Reported as measured numbers so a change is visible.
//! - [`device_divergence`] — the CPU kernel against the Metal kernel on identical inputs.
//!   **Is not zero and cannot be.** Reported.
//! - [`rng_repeats`] — the seeded stream. **Must be bit-identical.**

use crate::determinism::{self, Digest};
use crate::device;
use crate::gpt::{Config, Gpt};
use crate::rng::Rng;
use crate::tensor::Tensor;

/// One check's outcome. `divergence` is the largest absolute difference seen; it is `0.0`
/// exactly when the two runs were bit-identical, and `None` when the check could not run
/// (no GPU, say).
#[derive(Clone, Debug)]
pub struct Check {
    pub name: &'static str,
    /// What a failure here would mean, in one line.
    pub matters: &'static str,
    /// Was this expected to be bit-identical? If so, anything but `Some(true)` is a bug.
    pub must_be_exact: bool,
    pub bitwise_equal: Option<bool>,
    pub divergence: Option<f32>,
    /// Filled in when the check could not run.
    pub skipped: Option<String>,
}

impl Check {
    fn exact(name: &'static str, matters: &'static str, equal: bool, divergence: f32) -> Check {
        Check {
            name,
            matters,
            must_be_exact: true,
            bitwise_equal: Some(equal),
            divergence: Some(divergence),
            skipped: None,
        }
    }

    fn measured(name: &'static str, matters: &'static str, equal: bool, divergence: f32) -> Check {
        Check {
            name,
            matters,
            must_be_exact: false,
            bitwise_equal: Some(equal),
            divergence: Some(divergence),
            skipped: None,
        }
    }

    fn skipped(name: &'static str, matters: &'static str, must_be_exact: bool, why: String) -> Check {
        Check { name, matters, must_be_exact, bitwise_equal: None, divergence: None, skipped: Some(why) }
    }

    /// Did this check pass? A measured check passes as long as it ran; only the exact ones
    /// can fail.
    pub fn passed(&self) -> bool {
        match (self.must_be_exact, self.bitwise_equal) {
            (true, Some(equal)) => equal,
            (true, None) => true, // skipped: nothing to say either way
            (false, _) => true,
        }
    }
}

/// Everything [`run`] measured.
#[derive(Clone, Debug)]
pub struct Report {
    pub checks: Vec<Check>,
    pub cost: Option<Cost>,
}

impl Report {
    /// True when every check that had to be bit-identical was.
    pub fn sound(&self) -> bool {
        self.checks.iter().all(Check::passed)
    }

    pub fn get(&self, name: &str) -> Option<&Check> {
        self.checks.iter().find(|c| c.name == name)
    }

    /// The deterministic-mode overhead as a multiple of the ordinary run, if it was measured.
    pub fn cost_ratio(&self) -> Option<f64> {
        self.cost.map(|c| c.ratio())
    }

    pub fn to_markdown(&self) -> String {
        let mut s = String::from("| check | must be exact | bitwise equal | largest difference | what a failure means |\n");
        s.push_str("|---|---|---|---|---|\n");
        for c in &self.checks {
            let equal = match (&c.skipped, c.bitwise_equal) {
                (Some(why), _) => format!("skipped ({why})"),
                (None, Some(true)) => "yes".into(),
                (None, Some(false)) => "no".into(),
                (None, None) => "-".into(),
            };
            let div = match c.divergence {
                Some(d) if d == 0.0 => "0 (identical)".to_string(),
                Some(d) => format!("{d:.3e}"),
                None => "-".into(),
            };
            s.push_str(&format!(
                "| {} | {} | {} | {} | {} |\n",
                c.name,
                if c.must_be_exact { "yes" } else { "no, measured" },
                equal,
                div,
                c.matters
            ));
        }
        s
    }
}

/// Largest absolute difference between two slices, and whether every bit matched.
pub fn compare(a: &[f32], b: &[f32]) -> (bool, f32) {
    assert_eq!(a.len(), b.len(), "comparing {} numbers with {}", a.len(), b.len());
    let exact = Digest::of_f32(a) == Digest::of_f32(b);
    let worst = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    (exact, worst)
}

/// A small GPT, built from a fixed seed, with a fixed batch of tokens. The reference
/// computation for the whole audit: a real forward and backward, not a toy matmul.
fn reference(seed: u64, batch: usize, len: usize) -> (Gpt, Vec<usize>, Vec<usize>) {
    let mut rng = Rng::new(seed);
    let cfg = Config { vocab: 17, ctx: 16, width: 32, layers: 2, heads: 4, tied: true };
    let model = Gpt::new(cfg, &mut rng);
    let n = batch * len;
    let ids: Vec<usize> = (0..n).map(|_| (rng.next_u64() % 17) as usize).collect();
    let targets: Vec<usize> = (0..n).map(|_| (rng.next_u64() % 17) as usize).collect();
    (model, ids, targets)
}

/// Forward, backward, and every gradient concatenated — so the check covers the whole graph,
/// not only the loss, which could agree by luck.
fn forward_backward(model: &Gpt, ids: &[usize], targets: &[usize], batch: usize, len: usize) -> Vec<f32> {
    let params = model.parameters();
    for p in &params {
        p.zero_grad();
    }
    let loss = model.loss(ids, targets, batch, len);
    loss.backward();
    let mut out = loss.value().to_vec();
    for p in &params {
        match p.grad() {
            Some(g) => out.extend(g.to_vec()),
            None => out.push(f32::NAN),
        }
    }
    out
}

/// The same computation twice in the same process. Must be bit-identical.
pub fn repeats_bitwise() -> Check {
    let (model, ids, targets) = reference(1, 4, 8);
    let a = forward_backward(&model, &ids, &targets, 4, 8);
    let b = forward_backward(&model, &ids, &targets, 4, 8);
    let (exact, worst) = compare(&a, &b);
    Check::exact(
        "same computation twice",
        "the run cannot be repeated at all; nothing downstream works",
        exact,
        worst,
    )
}

/// A fresh model from the same seed, run from scratch. Catches state that leaks between runs
/// (a shared counter, a cached buffer that is read before it is written).
pub fn fresh_build_repeats() -> Check {
    let (m1, ids, targets) = reference(1, 4, 8);
    let a = forward_backward(&m1, &ids, &targets, 4, 8);
    let (m2, ids2, targets2) = reference(1, 4, 8);
    assert_eq!(ids, ids2, "the seeded token stream changed between two builds");
    assert_eq!(targets, targets2);
    let b = forward_backward(&m2, &ids2, &targets2, 4, 8);
    let (exact, worst) = compare(&a, &b);
    Check::exact(
        "same seed, rebuilt from scratch",
        "a seed does not determine a model, so no experiment can be set up twice",
        exact,
        worst,
    )
}

/// One thread against many. Must be bit-identical: each output row is summed by exactly one
/// thread, in index order, so the partition cannot change any row's answer.
pub fn threads_change_nothing() -> Check {
    let (model, ids, targets) = reference(2, 4, 8);
    determinism::pin_threads(Some(1));
    let one = forward_backward(&model, &ids, &targets, 4, 8);
    determinism::pin_threads(Some(16));
    let many = forward_backward(&model, &ids, &targets, 4, 8);
    determinism::pin_threads(None);
    let (exact, worst) = compare(&one, &many);
    Check::exact(
        "1 thread vs 16 threads",
        "a kernel is splitting a sum across threads, so the answer depends on the scheduler",
        exact,
        worst,
    )
}

/// The same rows, computed on their own and as the first few of a much taller batch. This is
/// the reassuring direction and it is worth measuring rather than assuming: the CPU kernel
/// takes four rows at a time and walks `k` in the same order whatever `m` is, so adding rows
/// below yours does not touch yours.
pub fn batch_rows_divergence() -> Check {
    let mut rng = Rng::new(3);
    let (k, n) = (96, 64);
    let b = Tensor::rand(&[k, n], -1.0, 1.0, &mut rng);
    let wide = Tensor::rand(&[32, k], -1.0, 1.0, &mut rng);
    let a_small = Tensor::from_vec(wide.to_vec()[..4 * k].to_vec(), &[4, k]);

    let small = crate::autograd::Var::constant(a_small).matmul(&crate::autograd::Var::constant(b.clone()));
    let big = crate::autograd::Var::constant(wide).matmul(&crate::autograd::Var::constant(b));
    let small = small.value().to_vec();
    let big_first_four: Vec<f32> = big.value().to_vec()[..4 * n].to_vec();
    let (exact, worst) = compare(&small, &big_first_four);
    Check::measured(
        "4 rows alone vs the first 4 of 32",
        "nothing, and it measured identical: how many rows are below yours does not change yours",
        exact,
        worst,
    )
}

/// The one that bites: **padding a sum with zeros changes its answer.**
///
/// [`crate::tensor::pairwise_sum`] splits a list in half, sums each half and adds the two. The
/// halves of 1,000 numbers are not the halves of 1,024, so the additions happen in a different
/// order, and float addition is not associative. The zeros add nothing and change the answer.
///
/// This is why "pin your shapes" is the actual rule, and it is not a burst quirk: PyTorch's
/// CPU sum does a version of the same blocking, for the same accuracy reason.
pub fn zero_padding_divergence() -> Check {
    let mut rng = Rng::new(11);
    // Values all the same sign and spread over a few orders of magnitude, which is where
    // grouping matters most — as a sum of activations or gradients is.
    let xs: Vec<f32> = (0..1000).map(|_| rng.range(1e-4, 1.0) as f32).collect();
    let plain = crate::tensor::pairwise_sum(&xs);
    let mut padded = xs.clone();
    padded.resize(1024, 0.0);
    let with_zeros = crate::tensor::pairwise_sum(&padded);
    let (exact, worst) = compare(&[plain], &[with_zeros]);
    Check::measured(
        "1,000 numbers vs the same 1,000 padded to 1,024 with zeros",
        "nothing; the zeros change the grouping, not the arithmetic. Pin your shapes if you need the bits",
        exact,
        worst,
    )
}

/// A matmul and the same matmul with its reduction dimension padded with zeros, as two
/// tensors ready to hand to a kernel.
fn padded_reduction_pair() -> ((Vec<f32>, Vec<f32>), (Vec<f32>, Vec<f32>), (usize, usize, usize, usize)) {
    let mut rng = Rng::new(12);
    let (m, k, n, k_pad) = (64, 100, 64, 128);
    let a = Tensor::rand(&[m, k], -1.0, 1.0, &mut rng).to_vec();
    let b = Tensor::rand(&[k, n], -1.0, 1.0, &mut rng).to_vec();

    let mut a_pad = vec![0.0f32; m * k_pad];
    for (row, chunk) in a.chunks(k).enumerate() {
        a_pad[row * k_pad..row * k_pad + k].copy_from_slice(chunk);
    }
    let mut b_pad = b.clone();
    b_pad.resize(k_pad * n, 0.0);
    ((a, b), (a_pad, b_pad), (m, k, n, k_pad))
}

/// The CPU matmul with its reduction dimension padded with zeros. Measured, and it comes back
/// identical: the CPU kernel walks `p` from 0 to `k` in strict index order, so appending zeros
/// appends zero-valued additions at the end and the first `k` of them happen in the same order.
pub fn cpu_reduction_padding_divergence() -> Check {
    let ((a, b), (a_pad, b_pad), (m, k, n, k_pad)) = padded_reduction_pair();
    let plain = crate::kernels::matmul(&a, &b, m, k, n);
    let padded = crate::kernels::matmul(&a_pad, &b_pad, m, k_pad, n);
    let (exact, worst) = compare(&plain, &padded);
    Check::measured(
        "CPU matmul at k=100 vs padded to k=128",
        "nothing, and it measured identical: the CPU kernel sums k in index order",
        exact,
        worst,
    )
}

/// The same thing on the GPU. The Metal kernel walks `k` in tiles, which looks like it should
/// regroup the sum — but it accumulates the tiles one after another, and each tile in index
/// order, so the first `k` additions happen in the same order either way and the padding only
/// adds zeros at the end. Measured, and it comes back identical.
///
/// It is worth having the measurement rather than the argument: the argument is the kind that
/// is right until someone writes a kernel that splits `k` across threads to go faster, and then
/// this check is the thing that notices.
pub fn gpu_reduction_padding_divergence() -> Check {
    const NAME: &str = "GPU matmul at k=100 vs padded to k=128";
    const MATTERS: &str = "nothing, and it measured identical: the Metal kernel accumulates its k-tiles in order too";
    if let Err(why) = device::gpu_available() {
        return Check::skipped(NAME, MATTERS, false, why);
    }
    let ((a, b), (a_pad, b_pad), (m, k, n, k_pad)) = padded_reduction_pair();
    let _on = device::use_gpu(0).expect("the GPU said it was available");
    let var = |v: Vec<f32>, shape: [usize; 2]| crate::autograd::Var::constant(Tensor::from_vec(v, &shape));
    let plain = var(a, [m, k]).matmul(&var(b, [k, n])).value().to_vec();
    let padded = var(a_pad, [m, k_pad]).matmul(&var(b_pad, [k_pad, n])).value().to_vec();
    let (exact, worst) = compare(&plain, &padded);
    Check::measured(NAME, MATTERS, exact, worst)
}

/// The CPU kernel against the Metal kernel, same inputs. **Not expected to be zero**: the GPU
/// accumulates over tiles and the CPU walks `k` in order, so they group the sum differently.
pub fn device_divergence() -> Check {
    const NAME: &str = "CPU kernel vs Metal kernel";
    const MATTERS: &str = "nothing; different grouping. Do not compare a CPU run to a GPU run bit for bit";
    if let Err(why) = device::gpu_available() {
        return Check::skipped(NAME, MATTERS, false, why);
    }
    let (model, ids, targets) = reference(5, 4, 8);
    let cpu = forward_backward(&model, &ids, &targets, 4, 8);
    let gpu = {
        let _on = device::use_gpu(0).expect("the GPU said it was available");
        forward_backward(&model, &ids, &targets, 4, 8)
    };
    let (exact, worst) = compare(&cpu, &gpu);
    Check::measured(NAME, MATTERS, exact, worst)
}

/// The same computation twice on the GPU. Must be bit-identical: the Metal kernels accumulate
/// each output in one thread over tiles in a fixed order, with no atomics.
pub fn gpu_repeats_bitwise() -> Check {
    const NAME: &str = "the same computation twice on the GPU";
    const MATTERS: &str = "the Metal kernels depend on the scheduler, so GPU runs cannot be reproduced";
    if let Err(why) = device::gpu_available() {
        return Check::skipped(NAME, MATTERS, true, why);
    }
    let (model, ids, targets) = reference(6, 4, 8);
    let _on = device::use_gpu(0).expect("the GPU said it was available");
    let a = forward_backward(&model, &ids, &targets, 4, 8);
    let b = forward_backward(&model, &ids, &targets, 4, 8);
    let (exact, worst) = compare(&a, &b);
    Check::exact(NAME, MATTERS, exact, worst)
}

/// The seeded random stream. Must be bit-identical.
pub fn rng_repeats() -> Check {
    let (mut a, mut b) = (Rng::new(99), Rng::new(99));
    let xs: Vec<f32> = (0..4096).map(|_| a.normal() as f32).collect();
    let ys: Vec<f32> = (0..4096).map(|_| b.normal() as f32).collect();
    let (exact, worst) = compare(&xs, &ys);
    Check::exact(
        "the same seed twice",
        "starting weights and dropout masks are not reproducible, so no run is",
        exact,
        worst,
    )
}

/// What one timing measurement cost, in seconds: best of `reps`, which is the run least
/// interfered with by other work on the machine.
#[derive(Clone, Copy, Debug)]
pub struct Cost {
    /// Ordinary mode.
    pub off: f64,
    /// Deterministic mode.
    pub on: f64,
    /// Ordinary mode again, measured a second time. Its ratio to `off` is the **noise floor**:
    /// the spread you get from changing nothing at all. A claim that deterministic mode costs
    /// nothing is only worth anything next to this number.
    pub off_again: f64,
}

impl Cost {
    /// Deterministic mode as a multiple of ordinary mode.
    pub fn ratio(&self) -> f64 {
        self.on / self.off
    }

    /// Ordinary mode as a multiple of itself, measured twice: the noise floor.
    pub fn noise_ratio(&self) -> f64 {
        self.off_again / self.off
    }

    /// Is the deterministic-mode difference smaller than the run-to-run noise? If so the honest
    /// statement is "no cost was measurable", not "no cost".
    pub fn within_noise(&self) -> bool {
        (self.ratio() - 1.0).abs() <= (self.noise_ratio() - 1.0).abs().max(0.01)
    }
}

/// Time the reference computation in ordinary mode, in deterministic mode, and in ordinary mode
/// again. The third one is the control.
pub fn measure_cost(reps: usize) -> Cost {
    let (model, ids, targets) = reference(7, 8, 16);
    let once = || {
        let start = std::time::Instant::now();
        std::hint::black_box(forward_backward(&model, &ids, &targets, 8, 16));
        start.elapsed().as_secs_f64()
    };
    let best = |reps: usize| (0..reps).map(|_| once()).fold(f64::INFINITY, f64::min);
    // Warm up, so the first timed run is not paying for cold caches.
    once();
    let off = best(reps);
    let on = {
        let _d = determinism::enter();
        determinism::pin_threads(Some(std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)));
        let t = best(reps);
        determinism::pin_threads(None);
        t
    };
    let off_again = best(reps);
    Cost { off, on, off_again }
}

/// Every check, plus the measured cost of deterministic mode.
pub fn run(cost_reps: usize) -> Report {
    let checks = vec![
        rng_repeats(),
        repeats_bitwise(),
        fresh_build_repeats(),
        threads_change_nothing(),
        gpu_repeats_bitwise(),
        batch_rows_divergence(),
        zero_padding_divergence(),
        cpu_reduction_padding_divergence(),
        gpu_reduction_padding_divergence(),
        device_divergence(),
    ];
    let cost = (cost_reps > 0).then(|| measure_cost(cost_reps));
    Report { checks, cost }
}

#[cfg(test)]
mod tests {
    use super::*;

    // These are the regression tests. Each one would fail if someone wrote a kernel that
    // accumulates in a scheduler-dependent order, which is the mistake this whole module exists
    // to catch. They do not check a tolerance; they check bits.

    #[test]
    fn the_same_computation_twice_is_bit_identical() {
        let c = repeats_bitwise();
        assert_eq!(c.bitwise_equal, Some(true), "largest difference {:?}", c.divergence);
    }

    #[test]
    fn the_same_seed_rebuilds_the_same_model() {
        let c = fresh_build_repeats();
        assert_eq!(c.bitwise_equal, Some(true), "largest difference {:?}", c.divergence);
    }

    #[test]
    fn thread_count_does_not_change_a_single_bit() {
        let c = threads_change_nothing();
        assert_eq!(c.bitwise_equal, Some(true), "largest difference {:?}", c.divergence);
    }

    #[test]
    fn the_seeded_stream_repeats() {
        assert_eq!(rng_repeats().bitwise_equal, Some(true));
    }

    #[test]
    fn the_gpu_repeats_itself_bitwise_when_there_is_one() {
        let c = gpu_repeats_bitwise();
        if let Some(why) = &c.skipped {
            eprintln!("no GPU here, skipping: {why}");
            return;
        }
        assert_eq!(c.bitwise_equal, Some(true), "largest difference {:?}", c.divergence);
    }

    #[test]
    fn shape_divergence_is_reported_not_asserted() {
        // The point of this test is that the check runs and produces a number. If it ever came
        // back bit-identical that would be a pleasant surprise, not a requirement, and the
        // report says so rather than the test.
        let c = batch_rows_divergence();
        assert!(!c.must_be_exact);
        assert!(c.divergence.is_some());
        assert!(c.passed(), "a measured check passes as long as it ran");
    }

    #[test]
    fn a_full_audit_is_sound() {
        let report = run(0);
        assert!(report.sound(), "{}", report.to_markdown());
        assert!(report.get("the same seed twice").is_some());
    }
}
