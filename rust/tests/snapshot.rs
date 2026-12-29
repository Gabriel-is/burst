//! Snapshot, restore and branch, from outside the crate.
//!
//! The claim under test is narrow and strong: **a run stopped at step N and resumed from a
//! snapshot ends up with the same bits as a run that never stopped.** Everything else here
//! either supports that claim or checks that a wrong snapshot is refused rather than
//! half-believed.
//!
//! The load-bearing test is the *negative control*
//! (`restoring_the_parameters_alone_is_not_enough_which_is_why_this_module_exists`): resume from
//! a lesson-15 `Checkpoint` instead, which saves the parameters and nothing else, and assert the
//! result is **not** the same. Without it, every other test here could be passing because the
//! restore does nothing at all.

use burst::autograd::Var;
use burst::determinism::Digest;
use burst::gpt::{Config, Gpt};
use burst::optim::{AdamW, Optimizer, Sgd};
use burst::rng::Rng;
use burst::snapshot::{Error, Snapshot, Snapshotable, Value};
use burst::tensor::Tensor;

const CFG: Config = Config {
    vocab: 19,
    ctx: 16,
    width: 32,
    layers: 2,
    heads: 4,
    tied: true,
};

/// A model, an optimizer and a fixed batch: the smallest thing that is a real training run.
struct Run {
    model: Gpt,
    opt: AdamW,
    ids: Vec<usize>,
    targets: Vec<usize>,
}

impl Run {
    fn new(seed: u64, dropout: f32) -> Run {
        let mut rng = Rng::new(seed);
        let mut model = Gpt::new(CFG, &mut rng);
        if dropout > 0.0 {
            model.set_dropout(dropout, seed ^ 0xabc);
        }
        let opt = AdamW::new(model.parameters(), 0.003);
        let n = 4 * 16;
        let ids = (0..n).map(|_| (rng.next_u64() % 19) as usize).collect();
        let targets = (0..n).map(|_| (rng.next_u64() % 19) as usize).collect();
        Run {
            model,
            opt,
            ids,
            targets,
        }
    }

    fn step(&mut self) -> f32 {
        let loss = self.model.loss(&self.ids, &self.targets, 4, 16);
        self.opt.zero_grad();
        loss.backward();
        self.opt.step();
        loss.value().item()
    }

    fn steps(&mut self, n: usize) -> f32 {
        (0..n).map(|_| self.step()).last().unwrap_or(f32::NAN)
    }

    /// A fingerprint of everything that decides what the next step does.
    fn digest(&self) -> Digest {
        self.snapshot().digest()
    }
}

/// A whole run is two snapshotable things under their own prefixes, which is how the trait is
/// meant to be used: `Gpt` and `AdamW` do not know about each other, and neither needs to.
impl Snapshotable for Run {
    fn snapshot_into(&self, into: &mut Snapshot, prefix: &str) {
        let under = |n: &str| {
            if prefix.is_empty() {
                n.to_string()
            } else {
                format!("{prefix}.{n}")
            }
        };
        into.meta("what", "a burst test run")
            .meta("step", self.opt.t().to_string());
        self.model.snapshot_into(into, &under("model"));
        self.opt.snapshot_into(into, &under("opt"));
    }

    fn restore_from(&mut self, from: &Snapshot, prefix: &str) -> Result<(), Error> {
        let under = |n: &str| {
            if prefix.is_empty() {
                n.to_string()
            } else {
                format!("{prefix}.{n}")
            }
        };
        // The model before the optimizer: the optimizer checks that the weights it is being put
        // back beside are the ones it was saved beside.
        self.model.restore_from(from, &under("model"))?;
        self.opt.restore_from(from, &under("opt"))
    }
}

// ---------- the main claim ----------

#[test]
fn stopping_and_resuming_lands_on_the_same_bits_as_never_stopping() {
    let straight_through = {
        let mut r = Run::new(11, 0.0);
        r.steps(20);
        r.digest()
    };

    let stopped_and_resumed = {
        let mut r = Run::new(11, 0.0);
        r.steps(10);
        let saved = r.snapshot();
        // Carry on past the snapshot and then come back, so the restore has something real to
        // undo. A restore that quietly did nothing would pass a weaker version of this test.
        r.steps(5);
        r.restore(&saved).expect("restores");
        r.steps(10);
        r.digest()
    };

    assert_eq!(straight_through, stopped_and_resumed);
}

#[test]
fn it_survives_a_round_trip_through_a_file() {
    let dir = std::env::temp_dir().join(format!("burst-snapshot-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let path = dir.join("run.burst");

    let straight_through = {
        let mut r = Run::new(12, 0.0);
        r.steps(16);
        r.digest()
    };

    let mut r = Run::new(12, 0.0);
    r.steps(8);
    r.snapshot().save(&path).expect("writes");

    let mut fresh = Run::new(12, 0.0);
    fresh.steps(3); // somewhere else entirely
    let loaded = Snapshot::load(&path)
        .expect("reads the file")
        .expect("is a valid snapshot");
    fresh.restore(&loaded).expect("restores");
    fresh.steps(8);

    assert_eq!(straight_through, fresh.digest());
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn restoring_the_parameters_alone_is_not_enough_which_is_why_this_module_exists() {
    // The negative control, and the test that gives the rest of this file its teeth. `Checkpoint`
    // copies the parameters and nothing else, which is all early stopping needs. Resume from one
    // and the run does NOT come back: the optimizer's m, v and t are wherever the extra steps
    // left them. If this ever starts coming out equal, the other tests prove nothing.
    use burst::regularise::Checkpoint;

    let straight_through = {
        let mut r = Run::new(26, 0.0);
        r.steps(12);
        r.digest()
    };

    let mut r = Run::new(26, 0.0);
    r.steps(6);
    let params_only = Checkpoint::save(&r.model.parameters());
    let full = r.snapshot();
    r.steps(4);

    params_only.restore(&r.model.parameters());
    r.steps(6);
    assert_ne!(
        straight_through,
        r.digest(),
        "parameters alone should not be enough to resume; if they are, every other test here \
         could be passing because the restore does nothing"
    );

    // And the full snapshot, from the same place, is enough.
    let mut r2 = Run::new(26, 0.0);
    r2.steps(6);
    r2.steps(4);
    r2.restore(&full).expect("restores");
    r2.steps(6);
    assert_eq!(straight_through, r2.digest());
}

#[test]
fn dropouts_stream_is_part_of_the_state() {
    // The piece most likely to be forgotten: restore the weights but not the mask stream and the
    // run carries on along a different path, with no error and plausible numbers.
    let straight_through = {
        let mut r = Run::new(13, 0.2);
        r.steps(12);
        r.digest()
    };
    let mut r = Run::new(13, 0.2);
    r.steps(6);
    let saved = r.snapshot();
    r.steps(4);
    r.restore(&saved).expect("restores");
    r.steps(6);
    assert_eq!(straight_through, r.digest(), "the dropout mask stream was not restored");
}

#[test]
fn dropouts_rate_is_part_of_the_state_too() {
    // The bug a review caught: `dropout.p` was written into the snapshot and never read back, so
    // restoring into a model with a different rate succeeded and the run carried on at the wrong
    // one — silently, with no shape or count mismatch to notice. Every other test in this file
    // used the same p on both sides of the restore, which is why none of them saw it.
    let mut quiet = Run::new(31, 0.1);
    quiet.steps(2);
    let saved = quiet.snapshot();
    assert_eq!(saved.f32("model.dropout.p").expect("p is in there"), 0.1);

    let mut loud = Run::new(31, 0.9);
    assert_eq!(loud.model.drop.p, 0.9);
    loud.model.restore_from(&saved, "model").expect("restores");
    assert_eq!(loud.model.drop.p, 0.1, "the dropout rate was not restored");
}

#[test]
fn a_resume_at_a_different_rate_still_lands_on_the_same_bits() {
    // The consequence of the fix, end to end: the rate is state, so putting the state back puts
    // the rate back, and the resumed run matches the one that never stopped even when the model
    // it was restored into had a different rate.
    let straight_through = {
        let mut r = Run::new(32, 0.15);
        r.steps(12);
        r.digest()
    };
    let mut r = Run::new(32, 0.15);
    r.steps(6);
    let saved = r.snapshot();

    let mut other = Run::new(32, 0.75); // same weights from the same seed, different rate
    other.restore(&saved).expect("restores");
    other.steps(6);
    assert_eq!(straight_through, other.digest());
}

#[test]
fn adamws_step_count_is_part_of_the_state() {
    // Restore m and v but not t, and AdamW takes a bias-corrected step 1 — a kick the size of the
    // learning rate whatever the gradient is, right where you resumed.
    let mut r = Run::new(14, 0.0);
    r.steps(7);
    let saved = r.snapshot();
    assert_eq!(saved.i64("opt.t").expect("t is in there"), 7);
    r.steps(5);
    assert_eq!(r.opt.t(), 12);
    r.restore(&saved).expect("restores");
    assert_eq!(r.opt.t(), 7, "the step count came back wrong");
}

#[test]
fn a_run_drawing_real_batches_resumes_bit_identically() {
    // The gap a review found: the docs listed "the data order" as one of the three things a
    // parameters-only checkpoint misses and said "a snapshot here is all of it", while providing
    // no way to snapshot an Rng. Anyone following the documented pattern with a real batch
    // sampler would have got a resume that was quietly NOT bit-identical — the exact failure the
    // module exists to prevent. This is that pattern, end to end.
    let data: Vec<usize> = (0..2000).map(|i| (i * 7 + 3) % 19).collect();

    struct Sampler {
        model: Gpt,
        opt: AdamW,
        rng: Rng,
    }

    impl Sampler {
        fn new(seed: u64) -> Sampler {
            let mut rng = Rng::new(seed);
            let model = Gpt::new(CFG, &mut rng);
            let opt = AdamW::new(model.parameters(), 0.003);
            Sampler {
                model,
                opt,
                rng: Rng::new(seed ^ 0xba7c4),
            }
        }

        fn steps(&mut self, data: &[usize], n: usize) {
            for _ in 0..n {
                // The batch itself comes out of the RNG, so the data order is part of the state.
                let (ids, targets) = burst::gpt::random_windows(data, 16, 4, &mut self.rng);
                let loss = self.model.loss(&ids, &targets, 4, 16);
                self.opt.zero_grad();
                loss.backward();
                self.opt.step();
            }
        }
    }

    impl Snapshotable for Sampler {
        fn snapshot_into(&self, into: &mut Snapshot, prefix: &str) {
            let under = |n: &str| {
                if prefix.is_empty() {
                    n.to_string()
                } else {
                    format!("{prefix}.{n}")
                }
            };
            self.model.snapshot_into(into, &under("model"));
            self.opt.snapshot_into(into, &under("opt"));
            self.rng.snapshot_into(into, &under("data"));
        }

        fn restore_from(&mut self, from: &Snapshot, prefix: &str) -> Result<(), Error> {
            let under = |n: &str| {
                if prefix.is_empty() {
                    n.to_string()
                } else {
                    format!("{prefix}.{n}")
                }
            };
            self.model.restore_from(from, &under("model"))?;
            self.opt.restore_from(from, &under("opt"))?;
            self.rng.restore_from(from, &under("data"))
        }
    }

    let straight_through = {
        let mut s = Sampler::new(41);
        s.steps(&data, 14);
        s.snapshot().digest()
    };

    let mut s = Sampler::new(41);
    s.steps(&data, 7);
    let saved = s.snapshot();
    s.steps(&data, 4); // wander off, drawing different batches as it goes
    s.restore(&saved).expect("restores");
    s.steps(&data, 7);
    assert_eq!(straight_through, s.snapshot().digest());
}

#[test]
fn the_sampler_is_what_makes_the_resume_exact() {
    // This replaces two earlier attempts at a "negative control", both of which could not fail.
    //
    // The first asserted only that an Rng advances when you draw from it. The second compared
    // whole-state digests that included the un-restored sampler, so the two runs differed
    // whatever the module did. I then "fixed" it to compare only the model and optimizer — and
    // it STILL could not fail, because the assertion is `assert_ne!`: breaking the restore makes
    // the two runs differ *more*, never less. An `assert_ne!` on its own cannot be a control.
    //
    // What carries the claim is the CONTRAST, so the contrast is the test. Same origin, same
    // extra steps, same continuation — restored two ways:
    //
    //   with the sampler    -> must reproduce the straight-through run exactly
    //   without the sampler -> must not
    //
    // Break `Rng::restore_from` and the first half fails. That is the property worth guarding,
    // and it is why this is one test and not two.
    let data: Vec<usize> = (0..2000).map(|i| (i * 7 + 3) % 19).collect();

    struct Partial {
        model: Gpt,
        opt: AdamW,
        rng: Rng,
    }

    impl Partial {
        fn new(seed: u64) -> Partial {
            let mut rng = Rng::new(seed);
            let model = Gpt::new(CFG, &mut rng);
            let opt = AdamW::new(model.parameters(), 0.003);
            Partial {
                model,
                opt,
                rng: Rng::new(seed ^ 0xba7c4),
            }
        }

        fn steps(&mut self, data: &[usize], n: usize) {
            for _ in 0..n {
                let (ids, targets) = burst::gpt::random_windows(data, 16, 4, &mut self.rng);
                let loss = self.model.loss(&ids, &targets, 4, 16);
                self.opt.zero_grad();
                loss.backward();
                self.opt.step();
            }
        }

        /// Model, optimizer and the sampler's stream: everything that decides the next step.
        fn everything(&self) -> Snapshot {
            let mut s = Snapshot::new();
            self.model.snapshot_into(&mut s, "model");
            self.opt.snapshot_into(&mut s, "opt");
            self.rng.snapshot_into(&mut s, "data");
            s
        }

        /// The weights and the optimizer, which is what both restores below put back.
        fn weights_and_optimizer(&self) -> Digest {
            let mut s = Snapshot::new();
            self.model.snapshot_into(&mut s, "model");
            self.opt.snapshot_into(&mut s, "opt");
            s.digest()
        }

        fn restore(&mut self, from: &Snapshot, sampler_too: bool) -> Result<(), Error> {
            self.model.restore_from(from, "model")?;
            self.opt.restore_from(from, "opt")?;
            if sampler_too {
                self.rng.restore_from(from, "data")?;
            }
            Ok(())
        }
    }

    let straight_through = {
        let mut p = Partial::new(61);
        p.steps(&data, 12);
        p.weights_and_optimizer()
    };

    // One origin, taken at step 6, with the sampler's stream in it.
    let origin = {
        let mut p = Partial::new(61);
        p.steps(&data, 6);
        p.everything()
    };

    let resume = |sampler_too: bool| {
        let mut p = Partial::new(61);
        p.steps(&data, 6);
        p.steps(&data, 4); // wander off, drawing four batches as it goes
        p.restore(&origin, sampler_too).expect("restores");
        p.steps(&data, 6);
        p.weights_and_optimizer()
    };

    assert_eq!(
        straight_through,
        resume(true),
        "restoring the sampler too should reproduce the straight-through run exactly"
    );
    assert_ne!(
        straight_through,
        resume(false),
        "leaving the sampler out should NOT reproduce it — if it does, the batches it draws make \
         no difference and nothing here is testing the Rng impl"
    );
}

// ---------- branching ----------

#[test]
fn n_branches_all_start_from_the_same_origin() {
    let mut r = Run::new(15, 0.0);
    r.steps(10);
    let origin = r.snapshot();
    let origin_digest = origin.digest();

    // Each branch takes a different number of steps, so they genuinely diverge — and each one
    // records what it saw at the very start, before doing anything.
    let starts = origin
        .branches(&mut r, 4, |i, run| {
            let at_start = run.digest();
            run.steps(i + 1);
            at_start
        })
        .expect("every branch restores");

    assert_eq!(starts.len(), 4);
    for (i, d) in starts.iter().enumerate() {
        assert_eq!(*d, origin_digest, "branch {i} did not start from the origin");
    }
}

#[test]
fn a_branch_rerun_reproduces_itself_exactly() {
    // The property a dial experiment needs: run branch i, run it again, get the same thing.
    let mut r = Run::new(16, 0.0);
    r.steps(8);
    let origin = r.snapshot();

    let first = origin.branches(&mut r, 3, |i, run| {
        run.steps(2 * i + 1);
        run.digest()
    });
    let again = origin.branches(&mut r, 3, |i, run| {
        run.steps(2 * i + 1);
        run.digest()
    });
    assert_eq!(first.expect("runs"), again.expect("runs"));
}

#[test]
fn branches_that_do_different_things_end_up_different() {
    // The control for the test above: if every branch came out identical whatever it did, the
    // "same origin" tests would pass for the wrong reason.
    let mut r = Run::new(17, 0.0);
    r.steps(5);
    let origin = r.snapshot();
    let ends = origin
        .branches(&mut r, 3, |i, run| {
            run.opt.lr = 0.001 * (i + 1) as f32; // one dial, three settings
            run.steps(4);
            run.digest()
        })
        .expect("runs");
    assert_ne!(ends[0], ends[1]);
    assert_ne!(ends[1], ends[2]);
}

#[test]
fn branching_restores_before_the_first_branch_too() {
    // So it does not matter what state the subject was left in beforehand.
    let mut r = Run::new(18, 0.0);
    r.steps(6);
    let origin = r.snapshot();
    r.steps(20); // wander a long way off
    let starts = origin.branches(&mut r, 2, |_, run| run.digest()).expect("runs");
    assert_eq!(starts[0], origin.digest());
    assert_eq!(starts[1], origin.digest());
}

// ---------- refusing the wrong snapshot ----------

#[test]
fn a_snapshot_of_a_different_sized_model_is_refused_by_name() {
    let mut small = Run::new(19, 0.0);
    small.steps(1);
    let saved = small.snapshot();

    let mut rng = Rng::new(19);
    let mut other = Gpt::new(Config { width: 64, ..CFG }, &mut rng);
    let err = other.restore_from(&saved, "model").unwrap_err();
    assert_eq!(
        err,
        Error::WrongCount {
            what: "width",
            wanted: 64,
            found: 32
        }
    );
    assert!(err.to_string().contains("a different model"), "{err}");
}

#[test]
fn a_snapshot_of_a_different_vocab_is_refused_before_any_shape_check() {
    let mut r = Run::new(20, 0.0);
    r.steps(1);
    let saved = r.snapshot();
    let mut rng = Rng::new(20);
    let mut other = Gpt::new(Config { vocab: 40, ..CFG }, &mut rng);
    let err = other.restore_from(&saved, "model").unwrap_err();
    assert!(
        err.to_string().contains("tokens in the vocabulary"),
        "want the config name, got: {err}"
    );
}

#[test]
fn a_failed_restore_leaves_the_model_alone() {
    // Half-restored is worse than not restored, because it still runs.
    let mut r = Run::new(21, 0.0);
    r.steps(3);
    let saved = r.snapshot();

    let mut rng = Rng::new(21);
    let mut other = Gpt::new(Config { width: 64, ..CFG }, &mut rng);
    let before: Vec<Digest> = other
        .parameters()
        .iter()
        .map(|p| Digest::of_f32(&p.value().to_vec()))
        .collect();
    assert!(other.restore_from(&saved, "model").is_err());
    let after: Vec<Digest> = other
        .parameters()
        .iter()
        .map(|p| Digest::of_f32(&p.value().to_vec()))
        .collect();
    assert_eq!(before, after, "a refused restore changed the model anyway");
}

#[test]
fn a_restore_that_fails_partway_through_leaves_the_model_alone() {
    // The all-or-nothing guarantee, on the path that actually broke it. The existing
    // `a_failed_restore_leaves_the_model_alone` only exercises a config mismatch, which fails
    // before any parameter is touched, so it never saw this: a snapshot with correct config and
    // correct parameters but a MISSING dropout entry used to overwrite all 28 parameters and
    // then return an error, leaving the model in a mixed state that still runs.
    let mut source = Run::new(33, 0.1);
    source.steps(2);
    let full = source.snapshot();

    // Rebuild the snapshot without the dropout entries, keeping everything else.
    let mut maimed = Snapshot::new();
    for name in full.names() {
        if name.starts_with("model.dropout.") {
            continue;
        }
        maimed.put(name, full.get(name).expect("it is there").clone());
    }

    let mut target = Run::new(34, 0.1); // different weights
    let before: Vec<Digest> = target
        .model
        .parameters()
        .iter()
        .map(|p| Digest::of_f32(&p.value().to_vec()))
        .collect();
    let err = target.model.restore_from(&maimed, "model").unwrap_err();
    assert_eq!(
        err,
        Error::MissingEntry {
            name: "model.dropout.p".into()
        }
    );
    let after: Vec<Digest> = target
        .model
        .parameters()
        .iter()
        .map(|p| Digest::of_f32(&p.value().to_vec()))
        .collect();
    assert_eq!(
        before, after,
        "a restore that failed partway through changed the parameters anyway"
    );
}

#[test]
fn a_non_canonical_varint_is_refused_so_the_bytes_stay_canonical() {
    // Two spellings of the same number would mean a file could be re-serialised into different
    // bytes than it arrived as, which quietly weakens the "same state, same bytes" property the
    // whole digest rests on. 0x80 0x00 is a long spelling of 0.
    let good = tiny_snapshot().to_bytes();
    let mut body = good[..good.len() - 8].to_vec();
    body.splice(16..17, [0x80u8, 0x00]); // the meta count, spelled the long way
    let digest = burst::trace::fnv64(&body);
    body.extend_from_slice(&digest.to_le_bytes());
    assert!(
        matches!(Snapshot::from_bytes(&body).unwrap_err(), Error::BadVarint { .. }),
        "a long spelling of 0 was accepted"
    );
}

#[test]
fn a_duplicated_metadata_key_is_refused_like_a_duplicated_entry() {
    // Entry names were a named error while metadata keys were silently collapsed by
    // BTreeMap::insert. Two ways of handling the same shape of corruption is one too many.
    let mut s = Snapshot::new();
    s.meta("aaaa", "1").meta("bbbb", "2");
    let good = s.to_bytes();
    let mut body = good[..good.len() - 8].to_vec();
    let at = body.windows(4).position(|w| w == b"bbbb").expect("the key is in there");
    body[at..at + 4].copy_from_slice(b"aaaa");
    let digest = burst::trace::fnv64(&body);
    body.extend_from_slice(&digest.to_le_bytes());
    match Snapshot::from_bytes(&body).unwrap_err() {
        Error::DuplicateEntry { name } => assert!(name.contains("metadata key"), "{name}"),
        other => panic!("expected DuplicateEntry, got {other}"),
    }
}

#[test]
fn an_optimizer_with_a_short_v_says_so_rather_than_naming_an_entry() {
    // v and decay used to have their counts inferred from m's, so a hand-edited file with a short
    // v produced MissingEntry { "opt.v.3" } instead of a WrongCount naming the problem.
    let p = Var::param(Tensor::from_vec(vec![1.0, 2.0], &[2]));
    let mut opt = AdamW::new(vec![p.clone()], 0.01);
    p.powf(2.0).sum().backward();
    opt.step();
    let mut saved = opt.snapshot();
    // Claim two v slots where there is one.
    saved = Snapshot::from_bytes(&saved.to_bytes()).expect("reads");
    let mut rebuilt = Snapshot::new();
    for name in saved.names() {
        let value = if name == "v.count" {
            Value::U64(2)
        } else {
            saved.get(name).expect("there").clone()
        };
        rebuilt.put(name, value);
    }
    let mut fresh = AdamW::new(vec![p.clone()], 0.01);
    assert_eq!(
        fresh.restore(&rebuilt).unwrap_err(),
        Error::WrongCount {
            what: "optimizer v slots",
            wanted: 1,
            found: 2
        }
    );
}

#[test]
fn an_impossible_dropout_rate_is_refused() {
    // Dropout::new asserts 0..=1; restore_from bypassed it. Above 1 the 1/(1 - p) scale goes
    // negative; NaN makes the `p == 0.0` fast path false so every mask scales to NaN. Either way
    // the model trains, wrongly and quietly — the same failure class as ImpossibleStepCount.
    let mut r = Run::new(71, 0.1);
    r.steps(1);
    let saved = r.snapshot();

    for bad in [1.5f32, -0.1, f32::NAN, f32::INFINITY] {
        let mut forged = Snapshot::new();
        for name in saved.names() {
            let value = if name == "model.dropout.p" {
                Value::F32(bad)
            } else {
                saved.get(name).expect("there").clone()
            };
            forged.put(name, value);
        }
        let mut target = Run::new(71, 0.1);
        match target.model.restore_from(&forged, "model") {
            Err(Error::ImpossibleDropoutRate { found_bits }) => {
                assert_eq!(found_bits, bad.to_bits(), "reported {found_bits:#x} for {bad}")
            }
            other => panic!("a dropout rate of {bad} gave {other:?}"),
        }
        // And the model is untouched, since the check runs before anything is written.
        assert_eq!(target.model.drop.p, 0.1);
    }

    // The ends of the range are still allowed: 0 is "off" and 1 is "drop everything", which
    // Dropout::new accepts too.
    for ok in [0.0f32, 1.0] {
        let mut forged = Snapshot::new();
        for name in saved.names() {
            let value = if name == "model.dropout.p" {
                Value::F32(ok)
            } else {
                saved.get(name).expect("there").clone()
            };
            forged.put(name, value);
        }
        let mut target = Run::new(71, 0.1);
        target
            .model
            .restore_from(&forged, "model")
            .expect("a rate of 0 or 1 is a probability");
        assert_eq!(target.model.drop.p, ok);
    }
}

#[test]
fn an_impossible_step_count_is_refused_rather_than_truncated() {
    // `as i32` silently truncated, so a corrupt-but-correctly-digested t of 2^32 restored as 0 —
    // and a negative t makes AdamW's 1 - beta^t negative, which flips the sign of every step.
    // Unreachable from burst's own writer, which is exactly why it needs checking: the contract
    // is "the right answer or say it cannot".
    let p = Var::param(Tensor::from_vec(vec![1.0, 2.0], &[2]));
    let mut opt = AdamW::new(vec![p.clone()], 0.01);
    p.powf(2.0).sum().backward();
    opt.step();
    let saved = opt.snapshot();

    for bad in [1i64 << 32, -1, i64::MIN] {
        let mut forged = Snapshot::new();
        for name in saved.names() {
            let value = if name == "t" {
                Value::I64(bad)
            } else {
                saved.get(name).expect("there").clone()
            };
            forged.put(name, value);
        }
        let mut fresh = AdamW::new(vec![p.clone()], 0.01);
        assert_eq!(
            fresh.restore(&forged).unwrap_err(),
            Error::ImpossibleStepCount { found: bad },
            "t = {bad} was accepted"
        );
    }
}

#[test]
fn saving_over_an_existing_snapshot_does_not_destroy_it_until_the_new_one_is_whole() {
    // fs::write truncates in place, so a crash partway through saving over a checkpoint loses
    // both the new snapshot and the old one. save() writes beside the target and renames, so
    // this checks the obvious consequence: the temporary file is not left behind, and the
    // target is a complete snapshot afterwards.
    let dir = std::env::temp_dir().join(format!("burst-snapshot-atomic-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let path = dir.join("ckpt.burst");

    let mut first = Run::new(51, 0.0);
    first.steps(1);
    first.snapshot().save(&path).expect("writes");
    let before = std::fs::read(&path).expect("reads");

    let mut second = Run::new(51, 0.0);
    second.steps(5);
    second.snapshot().save(&path).expect("overwrites");
    let after = std::fs::read(&path).expect("reads");

    assert_ne!(before, after, "the second save did not take effect");
    assert_eq!(
        Snapshot::from_bytes(&after).expect("valid").digest(),
        second.snapshot().digest()
    );
    let leftovers: Vec<_> = std::fs::read_dir(&dir)
        .expect("lists")
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().to_string())
        .filter(|n| n.ends_with(".tmp"))
        .collect();
    assert!(leftovers.is_empty(), "save left temporary files behind: {leftovers:?}");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_varint_that_cannot_fit_gets_its_own_error_not_truncateds() {
    // Distinct failures get distinct codes: "this number does not fit" and "the file ends early"
    // are different problems, and reporting the first as the second (with invented byte counts)
    // sends you looking in the wrong place.
    let mut s = Snapshot::new();
    s.put_u64("x", 1);
    let good = s.to_bytes();
    // Replace the meta count varint (a single 0x00 right after magic+version+flags) with eleven
    // continuation bytes: more than a u64 can hold.
    let mut body = good[..good.len() - 8].to_vec();
    body.splice(16..17, std::iter::repeat_n(0x80u8, 11));
    let digest = burst::trace::fnv64(&body);
    body.extend_from_slice(&digest.to_le_bytes());
    assert!(matches!(
        Snapshot::from_bytes(&body).unwrap_err(),
        Error::BadVarint { .. }
    ));
}

#[test]
fn a_snapshot_written_back_out_keeps_the_version_it_was_read_with() {
    // Unreachable while 1 is the only version, and a trap the day it is not: a v1 file read and
    // re-serialised must still be a v1 file, not silently relabelled to the build's version.
    let original = tiny_snapshot().to_bytes();
    let round_tripped = Snapshot::from_bytes(&original).expect("reads").to_bytes();
    assert_eq!(original, round_tripped, "a round trip changed the bytes");
}

#[test]
fn a_composite_restore_is_not_all_or_nothing_and_the_docs_say_so() {
    // Pins the limitation the module doc and the README now state, so that if someone later makes
    // composite restores transactional, THIS fails and the docs get updated with the code instead
    // of going quietly stale. Which is the failure mode this whole PR kept hitting.
    //
    // Each Snapshotable reads-and-checks before writing, so a refused Gpt restore leaves its model
    // untouched (a_restore_that_fails_partway_through_leaves_the_model_alone covers that). A
    // composite does not inherit it: Run::restore_from does the model, then the optimizer, so a
    // snapshot with good model.* and a bad opt.* writes the weights and then errors.
    let mut source = Run::new(81, 0.0);
    source.steps(3);
    let full = source.snapshot();

    // Good model entries, optimizer entries missing.
    let mut maimed = Snapshot::new();
    for name in full.names() {
        if name.starts_with("opt.") {
            continue;
        }
        maimed.put(name, full.get(name).expect("it is there").clone());
    }

    let mut target = Run::new(82, 0.0); // different weights
    let before: Vec<Digest> = target
        .model
        .parameters()
        .iter()
        .map(|p| Digest::of_f32(&p.value().to_vec()))
        .collect();
    assert!(
        target.restore(&maimed).is_err(),
        "a snapshot with no optimizer entries should fail"
    );
    let after: Vec<Digest> = target
        .model
        .parameters()
        .iter()
        .map(|p| Digest::of_f32(&p.value().to_vec()))
        .collect();

    assert_ne!(
        before, after,
        "the documented limitation is that a composite restore DOES write the model before the \
         optimizer fails. If this now passes untouched, composite restores have become \
         transactional — which is an improvement, so update the module doc and the README and \
         delete this test rather than loosening it"
    );
}

#[test]
fn an_optimizer_restored_onto_the_wrong_weights_is_refused() {
    // The failure this guard exists for: restore AdamW's m and v onto weights it never saw, and
    // training carries on looking perfectly healthy while stepping on averages of someone else's
    // gradients. There is no shape mismatch to catch it, because the shapes are right.
    let mut a = Run::new(27, 0.0);
    a.steps(5);
    let saved = a.snapshot();

    let mut b = Run::new(28, 0.0); // same architecture, different starting weights
    let err = b.opt.restore_from(&saved, "opt").unwrap_err();
    assert!(matches!(err, Error::ParamsMoved { .. }), "{err}");
    assert!(err.to_string().contains("different runs"), "{err}");

    // Restore the model first and it is accepted, which is the documented order.
    b.model.restore_from(&saved, "model").expect("the model restores");
    b.opt.restore_from(&saved, "opt").expect("then the optimizer does");
}

#[test]
fn restoring_a_whole_run_does_the_model_before_the_optimizer() {
    // Run::restore_from relies on that order. If anyone swaps it this fails loudly, rather than
    // the ordering quietly becoming accidental.
    let mut a = Run::new(29, 0.0);
    a.steps(4);
    let saved = a.snapshot();
    let mut b = Run::new(30, 0.0);
    b.restore(&saved).expect("a whole run restores in one call");
    assert_eq!(b.digest(), saved.digest());
}

#[test]
fn a_corrupt_file_is_refused_rather_than_misread() {
    let mut r = Run::new(22, 0.0);
    r.steps(2);
    let mut bytes = r.snapshot().to_bytes();
    let mid = bytes.len() / 2;
    bytes[mid] ^= 0x40;
    assert!(matches!(Snapshot::from_bytes(&bytes), Err(Error::BadDigest { .. })));
}

// ---------- the errors the table promises ----------

/// Rewrite some bytes and fix the digest, so the thing being tested is the check under test and
/// not the corruption check in front of it. This is how `a_future_version_is_refused_by_name`
/// reaches the version check, and the same trick reaches the rest.
fn forge(mut bytes: Vec<u8>, edit: impl FnOnce(&mut Vec<u8>)) -> Vec<u8> {
    let body_len = bytes.len() - 8;
    let mut body = bytes[..body_len].to_vec();
    edit(&mut body);
    // The real function the format uses, not a copy of it. Three hand-rolled copies of FNV in
    // one test file is three chances to mistype a constant, which is the mistake #5 already made
    // once in the library.
    let digest = burst::trace::fnv64(&body);
    bytes = body;
    bytes.extend_from_slice(&digest.to_le_bytes());
    bytes
}

fn tiny_snapshot() -> Snapshot {
    let mut s = Snapshot::new();
    s.put_u64("only", 7);
    s
}

#[test]
fn unknown_flags_are_refused() {
    // Flags exist so a future format can say "you cannot read this". The check has to work now,
    // or the escape hatch is not there when it is needed.
    let bytes = forge(tiny_snapshot().to_bytes(), |b| {
        b[12..16].copy_from_slice(&1u32.to_le_bytes())
    });
    assert_eq!(
        Snapshot::from_bytes(&bytes).unwrap_err(),
        Error::UnknownFlags { found: 1 }
    );
}

#[test]
fn an_unknown_entry_kind_is_refused() {
    let good = tiny_snapshot().to_bytes();
    // The kind byte follows the magic(8) + version(4) + flags(4) + meta count(1) + entry
    // count(1) + name length(1) + "only"(4).
    let at = 8 + 4 + 4 + 1 + 1 + 1 + 4;
    assert_eq!(good[at], 1, "expected the u64 kind byte at {at}");
    let bytes = forge(good, |b| b[at] = 99);
    match Snapshot::from_bytes(&bytes).unwrap_err() {
        Error::UnknownKind { kind: 99, name } => assert_eq!(name, "only"),
        other => panic!("expected UnknownKind, got {other}"),
    }
}

#[test]
fn a_duplicated_entry_name_is_refused() {
    // Two entries of the same name: the writer cannot produce one (it panics), so this forges it
    // to check the reader does not quietly take the first or the last.
    let mut s = Snapshot::new();
    s.put_u64("same", 1);
    s.put_u64("other", 2);
    let good = s.to_bytes();
    // Rename "other" to "same " -> same length, so no varint changes. Then make it exactly equal.
    let bytes = forge(good, |b| {
        let at = b.windows(5).position(|w| w == b"other").expect("the name is in there");
        b[at..at + 5].copy_from_slice(b"same\0");
    });
    // Not equal yet (trailing NUL), so this one reads fine; the point is the forge works.
    assert!(Snapshot::from_bytes(&bytes).is_ok());

    // Now a genuine duplicate: two 4-byte names, both "same".
    let mut s2 = Snapshot::new();
    s2.put_u64("same", 1);
    s2.put_u64("alsk", 2); // same length as "same"
    let bytes = forge(s2.to_bytes(), |b| {
        let at = b.windows(4).position(|w| w == b"alsk").expect("the name is in there");
        b[at..at + 4].copy_from_slice(b"same");
    });
    assert_eq!(
        Snapshot::from_bytes(&bytes).unwrap_err(),
        Error::DuplicateEntry { name: "same".into() }
    );
}

#[test]
fn a_name_that_is_not_utf8_is_refused() {
    let bytes = forge(tiny_snapshot().to_bytes(), |b| {
        let at = b.windows(4).position(|w| w == b"only").expect("the name is in there");
        b[at] = 0xff; // never valid UTF-8
    });
    assert!(matches!(
        Snapshot::from_bytes(&bytes).unwrap_err(),
        Error::BadUtf8 { .. }
    ));
}

#[test]
fn a_shape_that_cannot_exist_is_refused_rather_than_overflowing() {
    // Dimensions come out of the file. Multiplying them unchecked panics on overflow in a debug
    // build and wraps to 0 in release, which would accept an empty tensor carrying a nonsense
    // shape. The digest does not help here: FNV is a checksum, not a signature, so a crafted file
    // can carry a correct one.
    let mut s = Snapshot::new();
    s.put_tensor("t", &Tensor::zeros(&[1, 1]));
    let good = s.to_bytes();
    // Both dimensions are single-byte varints of 1; make them both 0xFFFFFFFF-ish by widening is
    // awkward, so instead rewrite them to large single-byte-encodable values is not possible —
    // use the varint continuation form by replacing the two 0x01 bytes with a big varint.
    // Target the dimensions precisely: kind 0 (tensor), rank 2, then the two 1s. Searching for
    // the first [0x01, 0x01] found the entry count and the name length instead, which is why the
    // old version of this test needed to accept Truncated as well — it was corrupting the wrong
    // bytes and never reached the shape check at all.
    let at = good
        .windows(4)
        .position(|w| w == [0x00, 0x02, 0x01, 0x01])
        .expect("kind, rank and the two dimensions")
        + 2;
    let mut body = good[..good.len() - 8].to_vec();
    // usize::MAX as a varint, twice: 10 bytes each.
    let big: Vec<u8> = {
        let mut v = Vec::new();
        let mut x = u64::MAX;
        loop {
            let byte = (x & 0x7f) as u8;
            x >>= 7;
            if x == 0 {
                v.push(byte);
                break;
            }
            v.push(byte | 0x80);
        }
        v
    };
    body.splice(at..at + 2, big.iter().chain(big.iter()).copied());
    let digest = burst::trace::fnv64(&body);
    body.extend_from_slice(&digest.to_le_bytes());

    // ImpossibleShape specifically, not "either of two errors". Only this one can fire here, and
    // accepting Truncated as well would let the test pass if the checked_mul guard were removed:
    // the wrapped product of [u64::MAX, u64::MAX] is 1, so in release the reader would return Ok
    // with a nonsense shape rather than any error at all.
    match Snapshot::from_bytes(&body) {
        Err(Error::ImpossibleShape { .. }) => {}
        other => panic!("a shape of [u64::MAX, u64::MAX] gave {other:?}"),
    }
}

#[test]
fn describe_reports_the_files_version_not_the_builds() {
    // The one line of the self-describing story that used to come from the build's constant
    // instead of from the thing being described.
    let s = Snapshot::from_bytes(&tiny_snapshot().to_bytes()).expect("reads");
    assert_eq!(s.version(), 1);
    assert!(s.describe().contains("format version 1"));
}

// ---------- the optimizers on their own ----------

#[test]
fn sgd_momentum_survives_a_round_trip_including_the_slots_it_has_not_filled() {
    let p = Var::param(Tensor::from_vec(vec![1.0, -2.0], &[2]));
    let untouched = Var::param(Tensor::from_vec(vec![5.0], &[1]));
    let mut opt = Sgd::new(vec![p.clone(), untouched.clone()], 0.1, 0.9);
    // Only p gets a gradient, so `untouched`'s momentum slot stays None. None is not zeros: the
    // first real step uses v = g, not v = momentum * 0 + g.
    p.powf(2.0).sum().backward();
    opt.step();
    assert!(opt.velocity()[0].is_some() && opt.velocity()[1].is_none());

    let saved = opt.snapshot();
    let mut fresh = Sgd::new(vec![p.clone(), untouched.clone()], 0.5, 0.0);
    fresh.restore(&saved).expect("restores");
    assert!(fresh.velocity()[0].is_some(), "a filled slot came back empty");
    assert!(fresh.velocity()[1].is_none(), "an empty slot came back filled");
    assert_eq!(fresh.lr, 0.1);
    assert_eq!(fresh.momentum, 0.9);
}

#[test]
fn adamw_settings_come_back_too() {
    let p = Var::param(Tensor::from_vec(vec![1.0, 2.0, 3.0], &[3]));
    let q = Var::param(Tensor::zeros(&[2, 2]));
    let mut opt = AdamW::new(vec![p.clone(), q.clone()], 0.007).decay_matrices_only();
    opt.eps = 1e-6;
    opt.weight_decay = 0.03;
    opt.betas = (0.8, 0.95);
    p.powf(2.0).sum().backward();
    opt.step();
    let saved = opt.snapshot();

    let mut fresh = AdamW::new(vec![p.clone(), q.clone()], 0.1);
    fresh.restore(&saved).expect("restores");
    assert_eq!(fresh.lr, 0.007);
    assert_eq!(fresh.eps, 1e-6);
    assert_eq!(fresh.weight_decay, 0.03);
    assert_eq!(fresh.betas, (0.8, 0.95));
    assert_eq!(fresh.t(), 1);
    // decay_matrices_only: the 1-D parameter is not decayed, the 2-D one is.
    assert_eq!(fresh.decay(), [false, true]);
}

// ---------- the self-describing part ----------

#[test]
fn a_snapshot_says_what_is_in_it_without_being_told_what_it_is() {
    let mut r = Run::new(23, 0.1);
    r.steps(4);
    let text = r.snapshot().describe();
    for want in [
        "format version 1",
        "model.cfg.width: u64 32",
        "opt.t: i64 4",
        "model.dropout.rng",
    ] {
        assert!(text.contains(want), "describe() is missing {want:?}:\n{text}");
    }
}

#[test]
fn the_metadata_is_there_for_whoever_opens_it_later() {
    let mut r = Run::new(24, 0.0);
    r.steps(2);
    let s = r.snapshot();
    assert_eq!(s.meta_get("step"), Some("2"));
    assert_eq!(s.meta_get("what"), Some("a burst test run"));
}

#[test]
fn a_snapshot_of_a_real_model_is_the_size_its_parameters_are() {
    // Not a compression claim, a sanity one: nothing enormous is being stored alongside.
    let r = Run::new(25, 0.0);
    let s = r.snapshot();
    let bytes = s.to_bytes().len();
    // Three copies of every number: the parameters once, plus AdamW's m and v. The optimizer
    // does NOT store the parameters again — it stores a digest of them — so this is 3, not 4.
    let floor = r.model.parameter_count() * 3 * 4;
    assert!(bytes >= floor, "{bytes} bytes for {floor} bytes of numbers");
    assert!(
        bytes < floor + floor / 10 + 4096,
        "{bytes} bytes is more than 10% overhead on {floor}"
    );
}
