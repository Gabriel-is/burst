//! Trajectory recording on a real model, from outside the crate.
//!
//! Two claims:
//!
//! 1. **Recording is nearly free to collect**, which is why it goes in early — and the cost is
//!    split so you can see which part is the tap and the copy and which part is the disk.
//! 2. **A run killed halfway leaves every finished frame readable.** This is the property that
//!    makes it reasonable to switch recording on and forget about it, and it is why frames carry
//!    their own digests rather than the file carrying one.

use burst::determinism::Digest;
use burst::gpt::{Config, Gpt};
use burst::hooks;
use burst::rng::Rng;
use burst::trajectory::{self, Recorder};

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

/// Wire the taps to a recorder: this is the pattern the module is for.
///
/// `pattern` goes to `hooks::watch`, whose matching language is a literal name or a **trailing**
/// `*`. `"block.*.out"` is not a wildcard — the `*` in the middle is a literal character — so
/// selecting only the block outputs means watching `"block.*"` and filtering inside the hook.
/// (The first version of this file used `"block.*.out"` and recorded nothing at all, which is
/// exactly the silent-no-op the hooks docs warn about.)
fn record_a_run(steps: usize, pattern: &str, suffix: &str, dir: &std::path::Path) -> std::path::PathBuf {
    let (model, ids, targets) = model_and_batch(1);
    let path = dir.join("run.bbtraj");
    let rec = std::rc::Rc::new(std::cell::RefCell::new(
        Recorder::to_file(&path, &[("what", "a burst test run")]).expect("opens"),
    ));
    let step = std::rc::Rc::new(std::cell::Cell::new(0u64));

    let sink = std::rc::Rc::clone(&rec);
    let at = std::rc::Rc::clone(&step);
    let want = suffix.to_string();
    let _watch = hooks::watch(pattern, move |name, x| {
        if !name.ends_with(&want) {
            return;
        }
        sink.borrow_mut().push(at.get(), name, &x.value()).expect("writes");
    });

    for i in 0..steps {
        step.set(i as u64);
        model.loss(&ids, &targets, 4, 16);
    }
    drop(_watch);
    std::rc::Rc::try_unwrap(rec)
        .ok()
        .expect("one owner")
        .into_inner()
        .finish()
        .expect("flushes");
    path
}

fn temp_dir(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("burst-traj-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    dir
}

#[test]
fn a_recorded_run_reads_back_with_every_frame_in_order() {
    hooks::clear();
    let dir = temp_dir("order");
    let path = record_a_run(3, "block.*", ".out", &dir);

    let got = trajectory::read_file(&path)
        .expect("reads the file")
        .expect("is a trajectory");
    assert!(got.problem.is_none(), "{:?}", got.problem);
    assert_eq!(got.meta_get("what"), Some("a burst test run"));
    // Two blocks, three steps.
    assert_eq!(got.frames.len(), 2 * 3);
    assert_eq!(got.taps(), vec!["block.0.out", "block.1.out"]);
    let steps: Vec<u64> = got.from_tap("block.0.out").map(|f| f.step).collect();
    assert_eq!(steps, vec![0, 1, 2]);
    // Shapes survive: the residual stream is [batch, tokens, width].
    assert_eq!(got.frames[0].values.shape(), &[4, 16, 32]);
    std::fs::remove_dir_all(&dir).ok();
    hooks::clear();
}

#[test]
fn what_was_recorded_is_what_the_model_computed() {
    // A recording nobody checked against the model is a file, not a measurement.
    hooks::clear();
    let dir = temp_dir("fidelity");
    let (model, ids, targets) = model_and_batch(1);
    let (_h, live) = hooks::record("block.1.out");
    model.loss(&ids, &targets, 4, 16);
    let live_digest = Digest::of_f32(&live.borrow()[0].1.to_vec());
    drop(_h);
    hooks::clear();

    let path = record_a_run(1, "block.1.out", ".out", &dir);
    let got = trajectory::read_file(&path).expect("reads").expect("valid");
    assert_eq!(Digest::of_f32(&got.frames[0].values.to_vec()), live_digest);
    std::fs::remove_dir_all(&dir).ok();
    hooks::clear();
}

#[test]
fn a_run_killed_halfway_keeps_every_frame_it_finished() {
    // The property that makes it reasonable to switch recording on and forget about it. Simulated
    // by truncating the file, which is what a killed writer leaves behind.
    hooks::clear();
    let dir = temp_dir("killed");
    let path = record_a_run(3, "block.*", ".out", &dir);
    let whole = std::fs::read(&path).expect("reads");

    // Cut at several points in the last third, so the cut lands inside a frame rather than
    // tidily between two.
    let mut saw_truncation = false;
    for cut in [whole.len() - 1, whole.len() - 1000, whole.len() - 5000] {
        let got = trajectory::read(&whole[..cut]).expect("the header is still fine");
        if matches!(got.problem, Some(trajectory::Error::TruncatedTail { .. })) {
            saw_truncation = true;
        }
        assert!(!got.frames.is_empty(), "a cut at {cut} lost every frame");
        // Whatever survived is correct, not merely present.
        assert_eq!(got.frames[0].values.shape(), &[4, 16, 32]);
    }
    assert!(
        saw_truncation,
        "none of the cuts landed inside a frame, so this proved nothing"
    );
    std::fs::remove_dir_all(&dir).ok();
    hooks::clear();
}

#[test]
fn recording_nowhere_costs_the_same_bytes_as_recording_somewhere() {
    // The null sink exists so the cost can be split into "the tap and the copy" and "the disk".
    // It is only useful if it accounts for the same bytes a file would have held.
    hooks::clear();
    let dir = temp_dir("null");
    let path = record_a_run(2, "block.*", ".out", &dir);
    let on_disk = std::fs::metadata(&path).expect("stat").len();

    let (model, ids, targets) = model_and_batch(1);
    let rec = std::rc::Rc::new(std::cell::RefCell::new(Recorder::to_null(&[(
        "what",
        "a burst test run",
    )])));
    let step = std::rc::Rc::new(std::cell::Cell::new(0u64));
    let sink = std::rc::Rc::clone(&rec);
    let at = std::rc::Rc::clone(&step);
    let _watch = hooks::watch("block.*", move |name, x| {
        if !name.ends_with(".out") {
            return;
        }
        sink.borrow_mut().push(at.get(), name, &x.value()).expect("null");
    });
    for i in 0..2 {
        step.set(i);
        model.loss(&ids, &targets, 4, 16);
    }
    drop(_watch);
    let counted = rec.borrow().bytes();
    assert_eq!(
        counted, on_disk,
        "the null sink counted {counted} where the file held {on_disk}"
    );
    std::fs::remove_dir_all(&dir).ok();
    hooks::clear();
}

#[test]
fn recording_does_not_change_what_the_model_computes() {
    // Same requirement as the taps themselves: a recorder is a watcher, and watching must not
    // perturb, or every measurement in the repo depends on whether recording was on.
    hooks::clear();
    let dir = temp_dir("inert");
    let (model, ids, targets) = model_and_batch(7);
    let plain = Digest::of_f32(&model.loss(&ids, &targets, 4, 16).value().to_vec());

    let path = dir.join("r.bbtraj");
    let rec = std::rc::Rc::new(std::cell::RefCell::new(Recorder::to_file(&path, &[]).expect("opens")));
    let sink = std::rc::Rc::clone(&rec);
    let _watch = hooks::watch("*", move |name, x| {
        sink.borrow_mut().push(0, name, &x.value()).expect("writes");
    });
    let while_recording = Digest::of_f32(&model.loss(&ids, &targets, 4, 16).value().to_vec());
    drop(_watch);
    assert_eq!(plain, while_recording, "recording changed the computation");
    std::fs::remove_dir_all(&dir).ok();
    hooks::clear();
}

#[test]
fn a_trajectory_of_a_different_file_type_is_refused() {
    let e = trajectory::read(b"\x89PNG\r\n\x1a\n and then some").unwrap_err();
    assert!(matches!(e, trajectory::Error::NotATrajectory { .. }), "{e}");
}
