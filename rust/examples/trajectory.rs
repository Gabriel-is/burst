//! Trajectory recording: what it costs, and what you get.
//!
//! ```text
//! cargo run --release --example trajectory
//! cargo run --release --example trajectory -- 40 15   # 40 steps, 15 timing reps
//! ```
//!
//! 1. **What recording costs**, split into the tap and the copy versus the disk, because those
//!    are two different decisions.
//! 2. **What it records** — the residual stream's size at every block, every step.
//! 3. **That a killed run keeps what it finished**, demonstrated by truncating the file.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use burst::gpt::{Config, Gpt};
use burst::hooks;
use burst::optim::{AdamW, Optimizer};
use burst::rng::Rng;
use burst::trajectory::{self, Recorder};

const CFG: Config = Config {
    vocab: 23,
    ctx: 32,
    width: 64,
    layers: 3,
    heads: 4,
    tied: true,
};

fn measure(reps: usize, mut f: impl FnMut()) -> (f64, f64) {
    f();
    let (mut best, mut worst) = (f64::INFINITY, 0.0f64);
    for _ in 0..reps {
        let start = std::time::Instant::now();
        f();
        let t = start.elapsed().as_secs_f64();
        best = best.min(t);
        worst = worst.max(t);
    }
    (best, (worst - best) / best)
}

fn main() {
    let mut args = std::env::args().skip(1);
    // At least one step: with none, the file is only its header, and section 3's cuts slice into
    // the metadata rather than into a frame, so `read` correctly returns a header error into an
    // expect(). `-- 0 1` used to panic.
    let steps: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(20).max(1);
    let reps: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(10);

    let mut rng = Rng::new(1);
    let model = Gpt::new(CFG, &mut rng);
    let (batch, len) = (8, 32);
    let n = batch * len;
    let ids: Vec<usize> = (0..n).map(|_| (rng.next_u64() % 23) as usize).collect();
    let targets: Vec<usize> = (0..n).map(|_| (rng.next_u64() % 23) as usize).collect();

    // Cleaned up on the way out however this ends: several `expect`s below would otherwise leave
    // a few MB behind on a panic.
    struct Scratch(std::path::PathBuf);
    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let dir = std::env::temp_dir().join(format!("burst-trajectory-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let _scratch = Scratch(dir.clone());
    let path = dir.join("run.bbtraj");

    println!(
        "A {}-layer {}-wide GPT, {} parameters, on {batch} x {len} tokens.\n",
        CFG.layers,
        CFG.width,
        model.parameter_count()
    );

    // ---------- 1. what it costs ----------
    println!("1. What recording costs");
    println!("   Split three ways, because the tap, the copy and the disk are three decisions.\n");
    hooks::clear();

    let mut forward = || {
        std::hint::black_box(model.loss(&ids, &targets, batch, len).value().item());
    };
    let (plain, plain_spread) = measure(reps, &mut forward);

    let to_null = {
        let rec = Rc::new(RefCell::new(Recorder::to_null(&[])));
        let sink = Rc::clone(&rec);
        let _w = hooks::watch("block.*", move |name, x| {
            if name.ends_with(".out") {
                sink.borrow_mut().push(0, name, &x.value()).expect("null");
            }
        });
        let m = measure(reps, &mut forward);
        let bytes = rec.borrow().bytes();
        (m, bytes)
    };

    let to_disk = {
        let rec = Rc::new(RefCell::new(
            Recorder::to_file(dir.join("cost.bbtraj"), &[]).expect("opens"),
        ));
        let sink = Rc::clone(&rec);
        let _w = hooks::watch("block.*", move |name, x| {
            if name.ends_with(".out") {
                sink.borrow_mut().push(0, name, &x.value()).expect("writes");
            }
        });
        measure(reps, &mut forward)
    };
    hooks::clear();

    println!("   | | ms a forward pass | x plain | spread |");
    println!("   |---|---|---|---|");
    println!(
        "   | not recording | {:.3} | 1.000 | {:.1}% |",
        plain * 1000.0,
        plain_spread * 100.0
    );
    println!(
        "   | recording to nowhere (tap + copy + encode) | {:.3} | {:.3} | {:.1}% |",
        to_null.0 .0 * 1000.0,
        to_null.0 .0 / plain,
        to_null.0 .1 * 100.0
    );
    println!(
        "   | recording to a file (the above, plus the disk) | {:.3} | {:.3} | {:.1}% |",
        to_disk.0 * 1000.0,
        to_disk.0 / plain,
        to_disk.1 * 100.0
    );
    println!();
    let band = plain_spread.max(to_disk.1).max(0.01);
    println!(
        "   {} bytes a pass ({} blocks x {} numbers). Noise band {:.1}%.",
        to_null.1,
        CFG.layers,
        batch * len * CFG.width,
        band * 100.0
    );
    // The same rule as the determinism audit: a measurement at or below the baseline is not a
    // negative cost, it is a measurement that did not resolve one. Recording cannot make a
    // forward pass faster.
    let share = |ms: f64| {
        let pct = (ms / plain - 1.0) * 100.0;
        if pct <= 0.0 {
            "not resolved (measured at or below the baseline)".to_string()
        } else {
            format!("{pct:.1}% of a forward pass")
        }
    };
    println!("   The tap, copy and encode: {}", share(to_null.0 .0));
    println!("   Adding the disk on top:   {}", share(to_disk.0));
    if (to_disk.0 / plain - 1.0) <= band {
        println!();
        println!(
            "   Both are inside the {:.1}% noise band, so what was measured is: nearly free, to",
            band * 100.0
        );
        println!("   the precision this measurement has. Which is the argument for switching it on");
        println!("   early — the cost is small and the data is impossible to backfill.");
        if band > 0.25 {
            println!();
            println!("   That band is wide, though. This machine was busy. Re-run it on a quiet one");
            println!("   before quoting any of these numbers.");
        }
    } else {
        println!();
        println!(
            "   That is outside the {:.1}% noise band, so it is a real cost worth weighing.",
            band * 100.0
        );
    }
    println!();

    // ---------- 2. what it records ----------
    println!("2. What it records: the residual stream's size at every block, every step");
    let commit = burst::trace::git_commit();
    let rec = Rc::new(RefCell::new(
        Recorder::to_file(&path, &[("app", "burst examples/trajectory"), ("git", &commit)]).expect("opens"),
    ));
    let step = Rc::new(Cell::new(0u64));
    let sink = Rc::clone(&rec);
    let at = Rc::clone(&step);
    let watcher = hooks::watch("block.*", move |name, x| {
        if name.ends_with(".out") {
            sink.borrow_mut().push(at.get(), name, &x.value()).expect("writes");
        }
    });

    let mut opt = AdamW::new(model.parameters(), 0.003);
    for i in 0..steps {
        step.set(i as u64);
        let loss = model.loss(&ids, &targets, batch, len);
        opt.zero_grad();
        loss.backward();
        opt.step();
    }
    drop(watcher);
    let frames = Rc::try_unwrap(rec)
        .ok()
        .expect("one owner")
        .into_inner()
        .finish()
        .expect("flushes");
    let size = std::fs::metadata(&path).expect("stat").len();
    println!("   {frames} frames, {size} bytes, over {steps} steps\n");

    let got = trajectory::read_file(&path).expect("reads").expect("is a trajectory");
    assert!(got.problem.is_none(), "{:?}", got.problem);
    println!("   | tap | rms at each step |");
    println!("   |---|---|");
    for tap in got.taps() {
        let rms: Vec<f32> = got
            .from_tap(tap)
            .map(|f| {
                let v = f.values.to_vec();
                let n = v.len() as f64;
                ((v.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>() / n).sqrt()) as f32
            })
            .collect();
        println!("   | {tap} | {} |", burst_sparkline(&rms));
    }
    println!();
    println!("   Each line is one tap over {steps} steps. The point is not the picture: it is that");
    println!("   the intermediate states are a file, which they are not on a closed API.\n");

    // ---------- 3. a killed run ----------
    println!("3. A run killed halfway");
    let whole = std::fs::read(&path).expect("reads");
    println!("   | bytes kept | frames readable | what it says |");
    println!("   |---|---|---|");
    for cut in [whole.len(), whole.len() - 1, whole.len() * 3 / 4, whole.len() / 2] {
        let part = trajectory::read(&whole[..cut]).expect("the header is fine");
        let says = match &part.problem {
            None => "complete".to_string(),
            Some(trajectory::Error::TruncatedTail { .. }) => "ends inside a frame".to_string(),
            Some(e) => format!("{e}"),
        };
        println!("   | {cut} | {} | {says} |", part.frames.len());
    }
    println!();
    println!("   Every frame that was finished is still readable, and the one that was not is");
    println!("   reported rather than guessed at. That is why each frame carries its own digest");
    println!("   instead of the file carrying one: a whole-file digest would make a killed run");
    println!("   lose everything, which for a recording meant to be switched on and forgotten is");
    println!("   the wrong trade.");
}

/// A tiny sparkline, so the table is readable without a plotting library.
fn burst_sparkline(xs: &[f32]) -> String {
    const BLOCKS: [char; 8] = [
        '\u{2581}', '\u{2582}', '\u{2583}', '\u{2584}', '\u{2585}', '\u{2586}', '\u{2587}', '\u{2588}',
    ];
    let finite: Vec<f32> = xs.iter().copied().filter(|x| x.is_finite()).collect();
    if finite.is_empty() {
        return "(nothing finite)".into();
    }
    let lo = finite.iter().copied().fold(f32::INFINITY, f32::min);
    let hi = finite.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let span = hi - lo;
    let line: String = xs
        .iter()
        .map(|&x| {
            if !x.is_finite() {
                return '?';
            }
            if span <= 0.0 {
                return BLOCKS[0];
            }
            BLOCKS[(((x - lo) / span * 7.0).round() as usize).min(7)]
        })
        .collect();
    format!("{line}  {lo:.3} to {hi:.3}")
}
