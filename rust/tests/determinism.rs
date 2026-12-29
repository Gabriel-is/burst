//! Determinism, from outside the crate: the guards, and the two bitwise promises.
//!
//! The promises are checked inside `src/determinism/audit.rs` as well, because that is where
//! the machinery lives. These are the ones a user of burst would write.

use burst::autograd::Var;
use burst::determinism::{self, audit, Digest};
use burst::device;
use burst::gpt::{Config, Gpt};
use burst::nn::Mlp;
use burst::optim::{AdamW, Optimizer};
use burst::rng::Rng;
use burst::tensor::Tensor;

/// A short training run, returning a digest of every parameter at the end. This is the shape of
/// thing the whole repo exists to make repeatable, so it is what the promise is tested on.
fn train_and_digest(steps: usize, rows: usize) -> Digest {
    let mut rng = Rng::new(1234);
    let (x, y) = burst::data::spiral(rows, 3, &mut rng);
    let net = Mlp::new(&[2, 32, 32, 3], &mut rng);
    let mut opt = AdamW::new(net.parameters(), 0.01);
    let x = Var::constant(x);
    for _ in 0..steps {
        let loss = net.forward(&x).cross_entropy(&y);
        opt.zero_grad();
        loss.backward();
        opt.step();
    }
    net.parameters().iter().fold(Digest::of_bytes(b"mlp"), |d, p| {
        d.chain(Digest::of_f32(&p.value().to_vec()))
    })
}

#[test]
fn a_whole_training_run_repeats_bit_for_bit() {
    let _d = determinism::enter();
    assert_eq!(train_and_digest(40, 60), train_and_digest(40, 60));
}

#[test]
fn a_training_run_repeats_without_the_guard_too() {
    // Deterministic mode does not *create* repeatability here; it refuses the things that would
    // take it away. Worth pinning down, so nobody later thinks the guard is doing the work.
    assert_eq!(train_and_digest(40, 60), train_and_digest(40, 60));
}

#[test]
fn a_different_shape_is_a_different_run_and_that_is_expected() {
    // Not a bug and not a promise: more rows is a different computation. The test exists so
    // that "same seed" is never mistaken for "same answer at any shape".
    assert_ne!(train_and_digest(40, 60), train_and_digest(40, 61));
}

#[test]
fn thread_count_changes_nothing_across_a_real_model() {
    let mut rng = Rng::new(7);
    let cfg = Config {
        vocab: 24,
        ctx: 32,
        width: 64,
        layers: 2,
        heads: 4,
        tied: false,
    };
    let model = Gpt::new(cfg, &mut rng);
    let ids: Vec<usize> = (0..8 * 32).map(|_| (rng.next_u64() % 24) as usize).collect();
    let targets: Vec<usize> = (0..8 * 32).map(|_| (rng.next_u64() % 24) as usize).collect();

    let run = || {
        for p in model.parameters() {
            p.zero_grad();
        }
        let loss = model.loss(&ids, &targets, 8, 32);
        loss.backward();
        model
            .parameters()
            .iter()
            .fold(Digest::of_f32(&loss.value().to_vec()), |d, p| {
                d.chain(Digest::of_f32(
                    &p.grad().expect("every parameter has a gradient").to_vec(),
                ))
            })
    };

    let mut digests = Vec::new();
    for threads in [1usize, 2, 3, 7, 12, 64] {
        determinism::pin_threads(Some(threads));
        digests.push((threads, run()));
    }
    determinism::pin_threads(None);
    let (_, first) = digests[0];
    for (threads, d) in &digests {
        assert_eq!(*d, first, "{threads} threads gave {d}, 1 thread gave {first}");
    }
}

#[test]
fn deterministic_mode_refuses_a_size_dependent_device_choice() {
    if device::gpu_available().is_err() {
        eprintln!("no GPU here; the refusal is about use_gpu, which needs one");
        return;
    }
    // Allowed: all of them, or none of them.
    {
        let _d = determinism::enter();
        assert!(device::use_gpu(0).is_ok());
        assert!(device::use_gpu(usize::MAX).is_ok());
    }
    // Refused: a threshold, because a matmul could cross it when a batch size changes.
    let caught = std::panic::catch_unwind(|| {
        let _d = determinism::enter();
        let _on = device::use_gpu(100_000);
    });
    assert!(
        caught.is_err(),
        "use_gpu(100000) should have been refused in deterministic mode"
    );
}

#[test]
fn a_threshold_set_before_entering_deterministic_mode_is_refused_too() {
    // The order that got missed: set the threshold first, *then* enter deterministic mode. The
    // check in use_gpu has already happened by then, so if that were the only check the hazard
    // the whole mode exists to refuse would be fully live inside a deterministic scope.
    if device::gpu_available().is_err() {
        eprintln!("no GPU here; the refusal is about use_gpu, which needs one");
        return;
    }
    let caught = std::panic::catch_unwind(|| {
        let _on = device::use_gpu(100_000).expect("allowed outside deterministic mode");
        let _d = determinism::enter();
        // The matmul is the thing that would be answered by the wrong device, so it is the
        // thing that has to be stopped.
        let a = Var::constant(Tensor::zeros(&[64, 64]));
        let _ = a.matmul(&a);
    });
    assert!(
        caught.is_err(),
        "a threshold set before entering the mode escaped the refusal"
    );
}

#[test]
fn an_all_or_nothing_threshold_dispatches_fine_inside_deterministic_mode() {
    // The control: the refusal must not fire on the thresholds that are allowed, or it would
    // make deterministic mode unusable rather than safe.
    let _d = determinism::enter();
    let a = Var::constant(Tensor::zeros(&[64, 64]));
    let _ = a.matmul(&a); // no threshold set at all
    if device::gpu_available().is_ok() {
        let _on = device::use_gpu(0).expect("all of them is allowed");
        let _ = a.matmul(&a);
    }
}

#[test]
fn a_size_dependent_device_choice_is_still_allowed_outside_deterministic_mode() {
    // Lessons 13 and 17 measure with exactly this, so it must keep working.
    if device::gpu_available().is_err() {
        return;
    }
    assert!(device::use_gpu(100_000).is_ok());
}

#[test]
fn the_audit_passes_every_check_it_has_to() {
    let report = audit::run(0);
    assert!(report.sound(), "\n{}", report.to_markdown());
    // Every exact check that could run, did. Derived from how many exist rather than hardcoded,
    // so adding another exact check cannot silently weaken this.
    let exact_checks = report.checks.iter().filter(|c| c.must_be_exact).count();
    let skipped = report.skipped_exact().len();
    assert!(exact_checks >= 5, "only {exact_checks} exact checks exist");
    assert_eq!(
        report.exact_that_ran(),
        exact_checks - skipped,
        "an exact check neither ran nor reported why:\n{}",
        report.to_markdown()
    );
}

#[test]
fn a_digest_of_a_tensor_sees_a_single_changed_number() {
    let mut rng = Rng::new(3);
    let t = Tensor::rand(&[16, 16], -1.0, 1.0, &mut rng);
    let before = Digest::of_f32(&t.to_vec());
    let mut v = t.to_vec();
    // The smallest change there is: one bit of one number.
    v[137] = f32::from_bits(v[137].to_bits() ^ 1);
    assert_ne!(before, Digest::of_f32(&v));
}
