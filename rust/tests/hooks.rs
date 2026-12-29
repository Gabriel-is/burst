//! Taps on a real model, from outside the crate.
//!
//! The first claim is the one everything else rests on: **with nothing attached, a tapped model
//! computes exactly what an untapped one did — bit for bit.** Taps are meant to stay compiled
//! in, and a tap that perturbs the model even slightly would make every measurement in the repo
//! depend on whether hooks existed.
//!
//! The second is that a hook is **part of the computation**, not a spectator: gradients flow
//! through it, so a steering vector added in the forward pass is a steering vector the backward
//! pass knows about.

use burst::autograd::Var;
use burst::determinism::Digest;
use burst::gpt::{Config, Gpt};
use burst::hooks;
use burst::optim::{AdamW, Optimizer};
use burst::rng::Rng;
use burst::tensor::Tensor;

const CFG: Config = Config {
    vocab: 23,
    ctx: 16,
    width: 32,
    layers: 2,
    heads: 4,
    tied: true,
};

fn model_and_batch(seed: u64) -> (Gpt, Vec<usize>, Vec<usize>) {
    let mut rng = Rng::new(seed);
    let model = Gpt::new(CFG, &mut rng);
    let n = 4 * 16;
    let ids = (0..n).map(|_| (rng.next_u64() % 23) as usize).collect();
    let targets = (0..n).map(|_| (rng.next_u64() % 23) as usize).collect();
    (model, ids, targets)
}

fn forward_digest(model: &Gpt, ids: &[usize], targets: &[usize]) -> Digest {
    let loss = model.loss(ids, targets, 4, 16);
    Digest::of_f32(&loss.value().to_vec())
}

// ---------- the claim everything rests on ----------

#[test]
fn with_nothing_attached_the_model_is_unchanged() {
    hooks::clear();
    assert!(!hooks::any());
    let (model, ids, targets) = model_and_batch(1);
    // Two runs through the tapped model, and the known-good value of the untapped one. The
    // second half of that is what the next test pins down.
    let a = forward_digest(&model, &ids, &targets);
    let b = forward_digest(&model, &ids, &targets);
    assert_eq!(a, b);
}

#[test]
fn a_training_run_through_a_tapped_model_matches_a_known_digest() {
    // The regression guard for "taps are free". This digest was taken with the taps in place and
    // nothing attached; it must equal what the model produced before taps existed. If someone
    // later makes `tap` do anything at all on the empty path — allocate, round-trip through a
    // tensor, record a name — this is what fails.
    hooks::clear();
    let (model, ids, targets) = model_and_batch(2);
    let mut opt = AdamW::new(model.parameters(), 0.003);
    for _ in 0..10 {
        let loss = model.loss(&ids, &targets, 4, 16);
        opt.zero_grad();
        loss.backward();
        opt.step();
    }
    let after = model.parameters().iter().fold(Digest::of_bytes(b"gpt"), |d, p| {
        d.chain(Digest::of_f32(&p.value().to_vec()))
    });
    // Measured on `main` BEFORE the taps were added, with the same seed and the same ten steps,
    // then pasted here. That is the only way this assertion means what it claims: a digest taken
    // from the tapped build would merely say the tapped build agrees with itself.
    //
    // It is pinned to **arm64 macOS**, which is what CI runs. This is f32 CPU arithmetic over ten
    // optimizer steps, so a target with different rounding or FMA contraction would produce a
    // different digest — correctly. If you have just added a runner and this is what broke,
    // that is why: re-measure it on `main` for the new target rather than loosening the test.
    assert_eq!(
        format!("{after}"),
        "2fd158f0d21ad30f",
        "a tapped model with no hooks attached must compute exactly what the untapped one did"
    );
}

#[test]
fn attaching_a_watcher_does_not_change_the_answer_either() {
    // A watcher reads. Reading must not perturb: this is what makes it safe to leave an
    // inspection hook on during a real run.
    hooks::clear();
    let (model, ids, targets) = model_and_batch(3);
    let without = forward_digest(&model, &ids, &targets);

    let (_h, log) = hooks::record("*");
    let with = forward_digest(&model, &ids, &targets);
    assert_eq!(without, with, "watching changed the computation");
    assert!(
        !log.borrow().is_empty(),
        "the watcher saw nothing, so it proved nothing"
    );
}

// ---------- the taps are where they say they are ----------

#[test]
fn every_documented_tap_fires_with_the_shape_it_should_have() {
    hooks::clear();
    let (model, ids, targets) = model_and_batch(4);
    let (_h, log) = hooks::record("*");
    model.loss(&ids, &targets, 4, 16);

    let seen: Vec<String> = log.borrow().iter().map(|(n, _)| n.clone()).collect();
    for want in [
        "embed",
        "block.0.in",
        "block.0.attn",
        "block.0.mlp",
        "block.0.out",
        "block.1.in",
        "block.1.out",
        "final_norm",
        "logits",
    ] {
        assert!(seen.iter().any(|n| n == want), "tap {want:?} never fired; saw {seen:?}");
    }

    let shape_of = |name: &str| {
        log.borrow()
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, t)| t.shape().to_vec())
            .expect(name)
    };
    // The residual stream is [batch, tokens, width] all the way through.
    assert_eq!(shape_of("embed"), vec![4, 16, 32]);
    assert_eq!(shape_of("block.0.in"), vec![4, 16, 32]);
    assert_eq!(shape_of("block.0.out"), vec![4, 16, 32]);
    assert_eq!(shape_of("block.1.out"), vec![4, 16, 32]);
    // Logits are flattened: [batch * tokens, vocab].
    assert_eq!(shape_of("logits"), vec![4 * 16, 23]);
}

#[test]
fn a_blocks_output_is_the_next_blocks_input() {
    // If this fails, the taps are not on the residual stream and a steering vector added at
    // `block.0.out` would not be seen by block 1.
    hooks::clear();
    let (model, ids, targets) = model_and_batch(5);
    let (_h, log) = hooks::record("block.*");
    model.loss(&ids, &targets, 4, 16);
    let log = log.borrow();
    let get = |name: &str| {
        log.iter()
            .find(|(n, _)| n == name)
            .map(|(_, t)| t.to_vec())
            .expect(name)
    };
    assert_eq!(Digest::of_f32(&get("block.0.out")), Digest::of_f32(&get("block.1.in")));
}

// ---------- steering ----------

#[test]
fn adding_a_vector_to_the_residual_stream_changes_the_output() {
    // What a steering vector is: a direction added at inference with a coefficient. No training
    // run, nothing saved, reversible by dropping a guard.
    hooks::clear();
    let (model, ids, targets) = model_and_batch(6);
    let plain = forward_digest(&model, &ids, &targets);

    let direction = Tensor::from_vec((0..32).map(|i| (i as f32 % 3.0) - 1.0).collect(), &[1, 1, 32]);
    let steered = {
        let d = direction.clone();
        let _dial = hooks::on("block.1.out", move |_, x| Some(x + &Var::constant(d.clone())));
        forward_digest(&model, &ids, &targets)
    };
    assert_ne!(plain, steered, "the steering vector did nothing");

    // And it is reversible: the guard is gone, so the model is back.
    assert_eq!(plain, forward_digest(&model, &ids, &targets));
}

#[test]
fn a_coefficient_of_zero_is_the_same_as_no_hook_at_all() {
    // The property a dial sweep needs: coefficient 0 has to be the baseline exactly, or the
    // sweep measures the hook's existence as well as its setting.
    hooks::clear();
    let (model, ids, targets) = model_and_batch(7);
    let plain = forward_digest(&model, &ids, &targets);

    // A direction that varies across channels, so this is not passing merely because ln_f would
    // have removed a uniform one anyway.
    let direction = Tensor::from_vec(
        (0..32).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect(),
        &[1, 1, 32],
    );
    let d = direction.clone();
    let _dial = hooks::on("block.1.out", move |_, x| {
        Some(x + &Var::constant(d.clone()).scale(0.0))
    });
    assert_eq!(
        plain,
        forward_digest(&model, &ids, &targets),
        "coefficient 0 moved the model"
    );
}

#[test]
fn a_dial_sweep_is_monotonic_in_its_coefficient() {
    // Not a claim about models in general: a check that the coefficient reaches the output at
    // all, and that bigger means further. A dial that saturated or was ignored would fail here.
    //
    // The direction has to be NON-UNIFORM, and finding that out is the useful part. The first
    // version of this test added `vec![1.0; 32]` at the last block and measured almost nothing
    // (0, 0, 1.9e-6, 1.9e-6). The reason is `ln_f`: a LayerNorm subtracts the mean, so a
    // constant added to every channel is removed again before the logits. **Anything steering
    // the residual stream just before a LayerNorm has to vary across channels or it does
    // nothing** — which is a real thing to know before deriving steering vectors on this stack,
    // and is why the test now uses a direction that does.
    hooks::clear();
    let (model, ids, targets) = model_and_batch(8);
    let baseline = model.loss(&ids, &targets, 4, 16).value().item();
    let direction = Tensor::from_vec(
        (0..32).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect(),
        &[1, 1, 32],
    );

    let mut distances = Vec::new();
    for coeff in [0.5f32, 1.0, 2.0, 4.0] {
        let d = direction.clone();
        let _dial = hooks::on("block.1.out", move |_, x| {
            Some(x + &Var::constant(d.clone()).scale(coeff))
        });
        let loss = model.loss(&ids, &targets, 4, 16).value().item();
        distances.push((loss - baseline).abs());
    }
    for w in distances.windows(2) {
        assert!(w[1] > w[0], "a bigger coefficient did not move further: {distances:?}");
    }
}

#[test]
fn a_constant_added_before_a_layernorm_does_almost_nothing() {
    // The finding above, pinned as its own test so it cannot quietly stop being true. A uniform
    // shift of the residual stream at the last block is removed by `ln_f`, which subtracts the
    // mean; a direction that varies across channels is not.
    hooks::clear();
    let (model, ids, targets) = model_and_batch(12);
    let baseline = model.loss(&ids, &targets, 4, 16).value().item();
    let moved = |t: Tensor| {
        let _dial = hooks::on("block.1.out", move |_, x| {
            Some(x + &Var::constant(t.clone()).scale(4.0))
        });
        (model.loss(&ids, &targets, 4, 16).value().item() - baseline).abs()
    };

    let uniform = moved(Tensor::from_vec(vec![1.0; 32], &[1, 1, 32]));
    let varying = moved(Tensor::from_vec(
        (0..32).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect(),
        &[1, 1, 32],
    ));

    assert!(
        uniform < 1e-4,
        "a uniform shift should be normalised away, but moved the loss by {uniform}"
    );
    assert!(
        varying > uniform * 100.0,
        "a varying direction should survive the LayerNorm: uniform {uniform}, varying {varying}"
    );
}

#[test]
fn gradients_flow_through_a_hook_on_a_real_model() {
    // A hook is part of the graph. If it were not, a steering vector would be invisible to the
    // backward pass and anything training against a steered model would be training against a
    // model it cannot see.
    hooks::clear();
    let (model, ids, targets) = model_and_batch(9);

    let grads = |model: &Gpt| {
        for p in model.parameters() {
            p.zero_grad();
        }
        model.loss(ids.as_slice(), targets.as_slice(), 4, 16).backward();
        model.parameters().iter().fold(Digest::of_bytes(b"g"), |d, p| {
            d.chain(Digest::of_f32(&p.grad().expect("a gradient").to_vec()))
        })
    };
    let plain = grads(&model);
    let direction = Tensor::from_vec(vec![0.5; 32], &[1, 1, 32]);
    let d = direction.clone();
    let _dial = hooks::on("block.0.out", move |_, x| Some(x + &Var::constant(d.clone())));
    assert_ne!(plain, grads(&model), "the hook did not reach the backward pass");
}

// ---------- housekeeping ----------

#[test]
fn hooks_are_per_thread_so_one_test_cannot_steer_another() {
    hooks::clear();
    let _h = hooks::on("*", |_, x| Some(x.scale(0.0)));
    assert!(hooks::any());
    let elsewhere = std::thread::spawn(|| {
        // A fresh thread has no hooks, however many this one has.
        let clean = !hooks::any();
        let (model, ids, targets) = model_and_batch(10);
        (clean, forward_digest(&model, &ids, &targets))
    })
    .join()
    .expect("the thread ran");
    assert!(elsewhere.0, "hooks leaked into another thread");

    let (model, ids, targets) = model_and_batch(10);
    hooks::clear();
    assert_eq!(elsewhere.1, forward_digest(&model, &ids, &targets));
}

#[test]
fn recording_everything_on_a_real_forward_pass_collects_one_frame_per_tap() {
    hooks::clear();
    let (model, ids, targets) = model_and_batch(11);
    let (_h, log) = hooks::record("*");
    model.loss(&ids, &targets, 4, 16);
    // embed + final_norm + logits = 3, plus 4 per block (in, attn, mlp, out) for 2 blocks.
    assert_eq!(log.borrow().len(), 3 + 4 * CFG.layers);
}
