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

use crate::determinism;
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
        Check {
            name,
            matters,
            must_be_exact,
            bitwise_equal: None,
            divergence: None,
            skipped: Some(why),
        }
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
    ///
    /// A *skipped* exact check does not make this false — there was nothing to find out — but it
    /// does not make it true either, so read [`Report::skipped_exact`] beside it. Saying "every
    /// check passed" on a machine where two of them never ran is how a gate stops being a gate.
    pub fn sound(&self) -> bool {
        self.checks.iter().all(Check::passed)
    }

    /// The exact checks that could not run here, and why. On a machine with no GPU this is the
    /// two GPU ones.
    pub fn skipped_exact(&self) -> Vec<(&str, &str)> {
        self.checks
            .iter()
            .filter(|c| c.must_be_exact)
            .filter_map(|c| c.skipped.as_deref().map(|why| (c.name, why)))
            .collect()
    }

    /// How many checks that had to be bit-identical actually ran.
    pub fn exact_that_ran(&self) -> usize {
        self.checks
            .iter()
            .filter(|c| c.must_be_exact && c.skipped.is_none())
            .count()
    }

    pub fn get(&self, name: &str) -> Option<&Check> {
        self.checks.iter().find(|c| c.name == name)
    }

    /// The deterministic-mode overhead as a multiple of the ordinary run, if it was measured.
    pub fn cost_ratio(&self) -> Option<f64> {
        self.cost.map(|c| c.ratio())
    }

    pub fn to_markdown(&self) -> String {
        let mut s =
            String::from("| check | must be exact | bitwise equal | largest difference | what a failure means |\n");
        s.push_str("|---|---|---|---|---|\n");
        for c in &self.checks {
            let equal = match (&c.skipped, c.bitwise_equal) {
                (Some(why), _) => format!("skipped ({why})"),
                (None, Some(true)) => "yes".into(),
                (None, Some(false)) => "no".into(),
                (None, None) => "-".into(),
            };
            // Label from `bitwise_equal`, not from the size of the difference: a difference of
            // 0.0 between two different bit patterns is not "identical".
            let div = match (c.divergence, c.bitwise_equal) {
                (Some(_), Some(true)) => "0 (identical)".to_string(),
                (Some(d), _) if d.is_nan() => "differs, but not by an amount (NaN or signed zero)".into(),
                (Some(d), _) => format!("{d:.3e}"),
                (None, _) => "-".into(),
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
///
/// The difference is **NaN** when the two disagree in a way a subtraction cannot measure: one
/// side NaN and the other not, or two bit-patterns that subtract to zero but are not the same
/// bits (+0.0 against -0.0). Reporting 0.0 for those would say "identical" about a run that
/// was not, which is the one thing this function must not do.
pub fn compare(a: &[f32], b: &[f32]) -> (bool, f32) {
    assert_eq!(a.len(), b.len(), "comparing {} numbers with {}", a.len(), b.len());
    // `exact` comes from the loop below rather than from comparing two digests. A digest is 64
    // bits, so two different runs could in principle collide and be called identical — and
    // "called identical when it was not" is the one answer this function must never give. The
    // loop already visits every pair, so the digest would buy nothing but that risk.
    let mut exact = true;
    let mut worst = 0.0f32;
    let mut unmeasurable = false;
    for (x, y) in a.iter().zip(b) {
        if x.to_bits() == y.to_bits() {
            continue;
        }
        exact = false;
        let d = (x - y).abs();
        if d.is_nan() || d == 0.0 {
            // Different bits, no difference a subtraction can see.
            unmeasurable = true;
        } else {
            worst = worst.max(d);
        }
    }
    if unmeasurable {
        // Even when some other pair differed by a measurable amount, reporting only that amount
        // hides that a pair was incomparable. The largest difference is then not a number.
        return (exact, f32::NAN);
    }
    (exact, worst)
}

/// A small GPT, built from a fixed seed, with a fixed batch of tokens. The reference
/// computation for the whole audit: a real forward and backward, not a toy matmul.
fn reference(seed: u64, batch: usize, len: usize) -> (Gpt, Vec<usize>, Vec<usize>) {
    let mut rng = Rng::new(seed);
    let cfg = Config {
        vocab: 17,
        ctx: 16,
        width: 32,
        layers: 2,
        heads: 4,
        tied: true,
    };
    let model = Gpt::new(cfg, &mut rng);
    let n = batch * len;
    let ids: Vec<usize> = (0..n).map(|_| (rng.next_u64() % 17) as usize).collect();
    let targets: Vec<usize> = (0..n).map(|_| (rng.next_u64() % 17) as usize).collect();
    (model, ids, targets)
}

/// A model big enough that its matmuls clear `kernels::PARALLEL_WORK` and the CPU kernels
/// really do split work between threads. 16 x 32 tokens at width 128.
fn big_reference(seed: u64) -> (Gpt, Vec<usize>, Vec<usize>) {
    let mut rng = Rng::new(seed);
    let cfg = Config {
        vocab: 17,
        ctx: 32,
        width: 128,
        layers: 2,
        heads: 4,
        tied: true,
    };
    let model = Gpt::new(cfg, &mut rng);
    let n = 16 * 32;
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
///
/// This check has to be **big enough to actually use threads.** The CPU kernels run
/// single-threaded below `kernels::PARALLEL_WORK` (2^18 multiply-adds), so a small model
/// compares single-threaded against single-threaded and cannot fail however broken the kernels
/// are. So it uses a model whose matmuls clear that threshold, and then checks with
/// [`crate::kernels::take_widest_split`] that work really was split — if it was not, the check
/// reports itself as skipped rather than quietly passing.
pub fn threads_change_nothing() -> Check {
    const NAME: &str = "1 thread vs 16 threads";
    const MATTERS: &str = "a kernel is splitting a sum across threads, so the answer depends on the scheduler";
    // Width 128 and 16 x 32 tokens: the qkv matmul alone is 512 x 128 x 384 = 25M multiply-adds,
    // comfortably past the threshold.
    let (model, ids, targets) = big_reference(2);

    // Distinct names on purpose: two `let _pin` would both live to the end of the function and
    // drop in reverse, which is correct but reads like a bug — and a later `let _` instead of
    // `let _pin` would drop immediately and silently unpin, which is the mistake waiting to be
    // made here.
    let pinned_to_one = determinism::pin_threads_scoped(Some(1));
    crate::kernels::take_widest_split();
    let one = forward_backward(&model, &ids, &targets, 16, 32);
    let split_at_one = crate::kernels::take_widest_split();
    drop(pinned_to_one);

    let pinned_to_many = determinism::pin_threads_scoped(Some(16));
    let many = forward_backward(&model, &ids, &targets, 16, 32);
    let split_at_many = crate::kernels::take_widest_split();
    drop(pinned_to_many);

    if split_at_many <= 1 {
        return Check::skipped(
            NAME,
            MATTERS,
            true,
            format!(
                "nothing ran multithreaded (widest split was {split_at_many} at 16 threads, \
                 {split_at_one} at 1), so this check would compare single-threaded against \
                 single-threaded and could not fail"
            ),
        );
    }
    let (exact, worst) = compare(&one, &many);
    Check::exact(NAME, MATTERS, exact, worst)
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

/// `(a, b)` for a matmul, ready to hand to a kernel.
type Operands = (Vec<f32>, Vec<f32>);
/// `(m, k, n, k_pad)`.
type PaddedShape = (usize, usize, usize, usize);

/// A matmul and the same matmul with its reduction dimension padded with zeros, as two
/// tensors ready to hand to a kernel.
fn padded_reduction_pair() -> (Operands, Operands, PaddedShape) {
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

/// Does `device::set_direct_transposes` change the bits?
///
/// It decides whether the Metal kernel reads a transposed view (like `w.t()`) as it is, or
/// whether the CPU copies it into row-major order first. Those are two different routes to the
/// same arithmetic, so it is exactly the kind of switch that could change the accumulation
/// order — and the determinism table claims to name *every* such thing in burst, which means
/// this one has to be measured rather than left out.
///
/// It is a sticky thread-local with no guard, so this check puts it back itself.
pub fn transpose_route_divergence() -> Check {
    const NAME: &str = "Metal reading a transposed view vs a CPU-made copy";
    const MATTERS: &str = "set_direct_transposes would change the bits, and it is a sticky global with no guard";
    if let Err(why) = device::gpu_available() {
        return Check::skipped(NAME, MATTERS, false, why);
    }
    let mut rng = Rng::new(21);
    let (m, k, n) = (64, 96, 64);
    let a = Tensor::rand(&[m, k], -1.0, 1.0, &mut rng);
    // Built transposed, so `.t()` gives the view the two routes disagree about.
    let w = Tensor::rand(&[n, k], -1.0, 1.0, &mut rng);

    let _on = device::use_gpu(0).expect("the GPU said it was available");
    let run = || {
        let (va, vw) = (
            crate::autograd::Var::constant(a.clone()),
            crate::autograd::Var::constant(w.clone()),
        );
        va.matmul(&vw.t()).value().to_vec()
    };
    device::set_direct_transposes(true);
    let direct = run();
    device::set_direct_transposes(false);
    let copied = run();
    device::set_direct_transposes(true); // the default; put it back

    let (exact, worst) = compare(&direct, &copied);
    Check::measured(NAME, MATTERS, exact, worst)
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

/// What one timing measurement cost, in seconds.
///
/// `off`, `on` and `off_again` are each the **best** of `reps` runs — the run least interfered
/// with by other work on the machine. `off_spread` is what the noise actually is, and it is a
/// separate number because best-of-N minima cluster tightly: comparing two minima
/// systematically *understates* the spread, so an ordinary fluctuation looks like a result.
/// That is not hypothetical — it is the mistake the first version of this made, which reported
/// deterministic mode as "costing -2.1%, and that wants explaining".
#[derive(Clone, Copy, Debug)]
pub struct Cost {
    /// Ordinary mode, best of `reps`.
    pub off: f64,
    /// Deterministic mode, best of `reps`.
    pub on: f64,
    /// Ordinary mode again, best of `reps`. The control: nothing was changed.
    pub off_again: f64,
    /// `(slowest - fastest) / fastest` over every ordinary-mode run. **This is the noise floor**:
    /// what the machine does when nothing at all is different.
    pub off_spread: f64,
}

impl Cost {
    /// Deterministic mode as a multiple of ordinary mode.
    pub fn ratio(&self) -> f64 {
        self.on / self.off
    }

    /// Ordinary mode as a multiple of itself, measured twice.
    pub fn control_ratio(&self) -> f64 {
        self.off_again / self.off
    }

    /// How wide a difference has to be before it means anything: the measured spread of
    /// ordinary mode, never treated as narrower than 1%.
    pub fn noise_band(&self) -> f64 {
        self.off_spread.max(0.01)
    }

    /// Did deterministic mode measure *slower* by more than the noise? Only this counts as a
    /// cost. A ratio at or below 1.0 is not a negative cost — it is a mode that did not measure
    /// slower, and "it went faster" is not a thing this change can do.
    pub fn measured_a_cost(&self) -> bool {
        self.ratio() - 1.0 > self.noise_band()
    }

    /// The honest one-line reading of the numbers.
    pub fn verdict(&self) -> String {
        let band = self.noise_band() * 100.0;
        if self.measured_a_cost() {
            format!(
                "deterministic mode measured {:.1}% slower, which is outside the {band:.1}% noise band. \
                 That is a real cost and wants explaining.",
                (self.ratio() - 1.0) * 100.0
            )
        } else if self.ratio() <= 1.0 {
            format!(
                "deterministic mode measured no slower than ordinary ({:.3}x). Ordinary mode varies by \
                 {band:.1}% run to run on its own, so the honest reading is: no cost, to the precision \
                 this measurement has.",
                self.ratio()
            )
        } else {
            format!(
                "deterministic mode measured {:.1}% slower, inside the {band:.1}% noise band. The honest \
                 reading is: no cost, to the precision this measurement has — not 'no cost' full stop.",
                (self.ratio() - 1.0) * 100.0
            )
        }
    }
}

/// Time the reference computation in ordinary mode, in deterministic mode, and in ordinary mode
/// again, keeping every ordinary-mode time so the noise can be measured rather than guessed.
pub fn measure_cost(reps: usize) -> Cost {
    // Best-of-zero is positive infinity, and every ratio off it is NaN. `run` guards this, but
    // this is public, so it guards itself.
    let reps = reps.max(1);
    let (model, ids, targets) = reference(7, 8, 16);
    let once = || {
        let start = std::time::Instant::now();
        std::hint::black_box(forward_backward(&model, &ids, &targets, 8, 16));
        start.elapsed().as_secs_f64()
    };
    let all = |reps: usize| (0..reps).map(|_| once()).collect::<Vec<f64>>();
    let best = |xs: &[f64]| xs.iter().copied().fold(f64::INFINITY, f64::min);
    let worst = |xs: &[f64]| xs.iter().copied().fold(0.0f64, f64::max);

    // Warm up, so the first timed run is not paying for cold caches.
    once();
    let first = all(reps);
    let on = {
        let _d = determinism::enter(); // this pins the threads too
        best(&all(reps))
    };
    let second = all(reps);

    let ordinary: Vec<f64> = first.iter().chain(&second).copied().collect();
    let off = best(&first);
    Cost {
        off,
        on,
        off_again: best(&second),
        off_spread: (worst(&ordinary) - best(&ordinary)) / best(&ordinary),
    }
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
        transpose_route_divergence(),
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
        assert!(
            c.skipped.is_none(),
            "the thread check skipped itself, so it proved nothing: {:?}",
            c.skipped
        );
        assert_eq!(c.bitwise_equal, Some(true), "largest difference {:?}", c.divergence);
    }

    #[test]
    fn the_thread_check_is_big_enough_to_actually_use_threads() {
        // Without this, `threads_change_nothing` silently compares single-threaded against
        // single-threaded: every matmul in a small model is under kernels::PARALLEL_WORK, so
        // threads_for returns 1 on both legs and the check cannot fail however broken a kernel
        // is. That is exactly what the first version of it did.
        let (model, ids, targets) = big_reference(2);
        let _pin = determinism::pin_threads_scoped(Some(8));
        crate::kernels::take_widest_split();
        forward_backward(&model, &ids, &targets, 16, 32);
        let widest = crate::kernels::take_widest_split();
        assert!(widest > 1, "nothing was split between threads (widest split {widest})");
    }

    #[test]
    fn a_small_model_would_not_have_been_big_enough() {
        // The control for the test above: proof that the size matters and was not chosen
        // arbitrarily. The old reference model never parallelises at all.
        let (model, ids, targets) = reference(2, 4, 8);
        let _pin = determinism::pin_threads_scoped(Some(8));
        crate::kernels::take_widest_split();
        forward_backward(&model, &ids, &targets, 4, 8);
        assert_eq!(
            crate::kernels::take_widest_split(),
            1,
            "the small model now parallelises, so the big one is no longer needed"
        );
    }

    #[test]
    fn compare_does_not_call_different_bits_identical() {
        // +0.0 and -0.0 subtract to 0.0 and are not the same bits. Reporting "0 (identical)"
        // for that pair would say a run matched when it did not.
        let (exact, worst) = compare(&[0.0], &[-0.0]);
        assert!(!exact);
        assert!(
            worst.is_nan(),
            "a difference a subtraction cannot see must not read as 0.0"
        );

        let (exact, worst) = compare(&[f32::NAN], &[1.0]);
        assert!(!exact);
        assert!(worst.is_nan());

        // And a plain numeric difference still reports its size.
        let (exact, worst) = compare(&[1.0, 2.0], &[1.0, 2.5]);
        assert!(!exact);
        assert!((worst - 0.5).abs() < 1e-7);
    }

    #[test]
    fn a_negative_measured_cost_is_never_called_a_cost() {
        // The bug this replaced: a ratio under 1.0 was declared "outside the noise" and printed
        // as "costing -2.1%, and that wants explaining".
        let faster = Cost {
            off: 1.0,
            on: 0.9,
            off_again: 1.0,
            off_spread: 0.001,
        };
        assert!(!faster.measured_a_cost());
        assert!(faster.verdict().contains("no slower"), "{}", faster.verdict());
        assert!(
            !faster.verdict().contains('-'),
            "a negative percentage: {}",
            faster.verdict()
        );

        // A real cost, well outside a small noise band, is still reported as one.
        let slower = Cost {
            off: 1.0,
            on: 1.5,
            off_again: 1.0,
            off_spread: 0.01,
        };
        assert!(slower.measured_a_cost());
        assert!(slower.verdict().contains("real cost"), "{}", slower.verdict());

        // Inside the measured noise band: not a cost.
        let noisy = Cost {
            off: 1.0,
            on: 1.05,
            off_again: 1.0,
            off_spread: 0.20,
        };
        assert!(!noisy.measured_a_cost());
        assert!(
            noisy.verdict().contains("no cost, to the precision"),
            "{}",
            noisy.verdict()
        );
    }

    #[test]
    fn a_skipped_exact_check_is_reported_as_unknown_not_as_a_pass() {
        let report = run(0);
        // On a machine with a GPU nothing is skipped; without one, two are. Either way every
        // exact check is accounted for as one or the other, rather than quietly counting as a
        // pass. Derived rather than hardcoded, so adding a sixth exact check does not silently
        // weaken this.
        let exact_checks = report.checks.iter().filter(|c| c.must_be_exact).count();
        assert!(exact_checks >= 5, "only {exact_checks} exact checks exist");
        assert_eq!(report.exact_that_ran() + report.skipped_exact().len(), exact_checks);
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
