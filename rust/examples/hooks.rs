//! Taps: what they cost, and what they let you do.
//!
//! ```text
//! cargo run --release --example hooks
//! cargo run --release --example hooks -- 40    # 40 timing reps instead of 20
//! ```
//!
//! Four things:
//! 1. **What a tap costs** when nothing is attached, against the run-to-run noise, because that
//!    is the number that decides whether taps can stay compiled in.
//! 2. **Reading** the residual stream mid-pass, with stats per tap.
//! 3. **Steering**: a direction added at one tap with a coefficient, swept.
//! 4. **The LayerNorm trap** — why a uniform direction does nothing.

use burst::autograd::Var;
use burst::determinism::Digest;
use burst::gpt::{Config, Gpt};
use burst::hooks;
use burst::rng::Rng;
use burst::tensor::Tensor;

const CFG: Config = Config {
    vocab: 23,
    ctx: 32,
    width: 64,
    layers: 3,
    heads: 4,
    tied: true,
};

fn model_and_batch(seed: u64) -> (Gpt, Vec<usize>, Vec<usize>, usize, usize) {
    let mut rng = Rng::new(seed);
    let model = Gpt::new(CFG, &mut rng);
    let (batch, len) = (8, 32);
    let n = batch * len;
    let ids = (0..n).map(|_| (rng.next_u64() % 23) as usize).collect();
    let targets = (0..n).map(|_| (rng.next_u64() % 23) as usize).collect();
    (model, ids, targets, batch, len)
}

/// Best of `reps`, and the spread, which is what says whether a difference means anything.
fn measure(reps: usize, mut f: impl FnMut()) -> (f64, f64) {
    f(); // warm up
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
    let reps: usize = std::env::args().nth(1).and_then(|a| a.parse().ok()).unwrap_or(20);
    let (model, ids, targets, batch, len) = model_and_batch(1);
    hooks::clear();

    println!(
        "A {}-layer {}-wide GPT, {} parameters, on {batch} x {len} tokens.\n",
        CFG.layers,
        CFG.width,
        model.parameter_count()
    );

    // ---------- 1. what a tap costs ----------
    println!("1. What a tap costs when nothing is attached");
    println!("   The taps are compiled in. Whether that is acceptable is a measurement, so:\n");

    let x = Var::constant(Tensor::zeros(&[8, 32, 64]));
    const CALLS: usize = 1_000_000;
    let (tapped, tap_spread) = measure(reps, || {
        for _ in 0..CALLS {
            std::hint::black_box(hooks::tap("block.0.out", std::hint::black_box(&x)));
        }
    });
    let (cloned, clone_spread) = measure(reps, || {
        for _ in 0..CALLS {
            std::hint::black_box(std::hint::black_box(&x).clone());
        }
    });

    println!("   | {CALLS} calls | ns each | spread |");
    println!("   |---|---|---|");
    println!(
        "   | hooks::tap, nothing attached | {:.2} | {:.1}% |",
        tapped / CALLS as f64 * 1e9,
        tap_spread * 100.0
    );
    println!(
        "   | Var::clone, for comparison   | {:.2} | {:.1}% |",
        cloned / CALLS as f64 * 1e9,
        clone_spread * 100.0
    );
    println!();
    let overhead = (tapped - cloned) / CALLS as f64 * 1e9;
    let band = tap_spread.max(clone_spread).max(0.01) * tapped / CALLS as f64 * 1e9;
    println!("   A tap is a Var::clone plus a thread-local bool read. The difference measured");
    println!("   {overhead:+.2} ns against a noise band of {band:.2} ns, so what was measured is:");
    if overhead.abs() <= band {
        println!("   the read is below this measurement's resolution.");
    } else {
        println!("   about {overhead:.2} ns per tap.");
    }
    println!();

    // The honest framing, and the part that is not a timing claim at all.
    let (a, b) = {
        let d = |m: &Gpt| Digest::of_f32(&m.loss(&ids, &targets, batch, len).value().to_vec());
        (d(&model), d(&model))
    };
    println!("   That taps change *nothing* is not a timing claim and is not measured here: it is");
    println!("   `tests/hooks.rs`, which checks a ten-step training run against a digest taken on");
    println!("   main before the taps existed. Both runs here: {a} {b}\n");

    // Per forward pass, which is the number that actually matters.
    let (plain, plain_spread) = measure(reps, || {
        std::hint::black_box(model.loss(&ids, &targets, batch, len).value().item());
    });
    let watched = {
        let _h = hooks::watch("*", |_, _| {});
        measure(reps, || {
            std::hint::black_box(model.loss(&ids, &targets, batch, len).value().item());
        })
    };
    let recorded = {
        let (_h, _log) = hooks::record("*");
        measure(reps, || {
            std::hint::black_box(model.loss(&ids, &targets, batch, len).value().item());
        })
    };
    println!("   Per forward pass ({} taps fire):\n", 3 + 4 * CFG.layers);
    println!("   | | ms | x plain | spread |");
    println!("   |---|---|---|---|");
    println!(
        "   | nothing attached | {:.3} | 1.000 | {:.1}% |",
        plain * 1000.0,
        plain_spread * 100.0
    );
    println!(
        "   | a watcher on every tap | {:.3} | {:.3} | {:.1}% |",
        watched.0 * 1000.0,
        watched.0 / plain,
        watched.1 * 100.0
    );
    println!(
        "   | recording every tap | {:.3} | {:.3} | {:.1}% |",
        recorded.0 * 1000.0,
        recorded.0 / plain,
        recorded.1 * 100.0
    );
    println!();
    // The same rule as everywhere else in this repo: a difference smaller than the spread is not
    // a result. Said here rather than left for the reader to work out, because the spread on the
    // baseline is usually wider than the overhead being reported.
    let band = plain_spread.max(watched.1).max(0.01);
    let diff = watched.0 / plain - 1.0;
    println!(
        "   The baseline's own spread is {:.1}% and the watcher overhead is {:.1}%, so on a",
        plain_spread * 100.0,
        diff * 100.0
    );
    if diff > band {
        println!("   single run that overhead is outside the noise and is a real cost.");
    } else {
        println!("   single run it is INSIDE the noise. What makes it believable is that it comes");
        println!("   out at about the same multiple every time: the figures in the README are from");
        println!("   a separate run and agree to within a few thousandths. One run of this table is");
        println!("   not evidence on its own.");
    }
    println!();

    // ---------- 2. reading ----------
    hooks::clear();
    println!("2. Reading the residual stream");
    let (_h, log) = hooks::record("*");
    model.loss(&ids, &targets, batch, len);
    println!("\n   | tap | shape | min | max | rms |");
    println!("   |---|---|---|---|---|");
    for (name, t) in log.borrow().iter() {
        let v = t.to_vec();
        let n = v.len() as f64;
        let min = v.iter().copied().fold(f32::INFINITY, f32::min);
        let max = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let rms = (v.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>() / n).sqrt();
        println!("   | {name} | {:?} | {min:.4} | {max:.4} | {rms:.4} |", t.shape());
    }
    drop(log);
    hooks::clear();
    println!();

    // ---------- 3. steering ----------
    println!("3. Steering: one direction, one coefficient, at block.1.out");
    println!("   (a direction that alternates +1/-1 across the width)\n");
    let direction = Tensor::from_vec(
        (0..CFG.width).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect(),
        &[1, 1, CFG.width],
    );
    let baseline = model.loss(&ids, &targets, batch, len).value().item();
    println!("   | coefficient | loss | moved by |");
    println!("   |---|---|---|");
    println!("   | 0 (no hook) | {baseline:.6} | - |");
    for coeff in [0.25f32, 0.5, 1.0, 2.0, 4.0] {
        let d = direction.clone();
        let _dial = hooks::on("block.1.out", move |_, x| {
            Some(x + &Var::constant(d.clone()).scale(coeff))
        });
        let loss = model.loss(&ids, &targets, batch, len).value().item();
        println!("   | {coeff} | {loss:.6} | {:+.6} |", loss - baseline);
    }
    println!("\n   The guard is dropped each time, so the model is back to baseline in between.");
    println!("   Nothing was trained, nothing was saved, and nothing has to be undone.\n");

    // ---------- 4. the LayerNorm trap ----------
    println!("4. The trap: a uniform direction does almost nothing");
    println!("   `ln_f` subtracts the mean, so a constant added to every channel is removed");
    println!("   again before the logits. Anything steering just before a LayerNorm has to vary");
    println!("   across channels. Measured at coefficient 4:\n");
    let moved = |t: Tensor| {
        let _dial = hooks::on("block.1.out", move |_, x| {
            Some(x + &Var::constant(t.clone()).scale(4.0))
        });
        (model.loss(&ids, &targets, batch, len).value().item() - baseline).abs()
    };
    let uniform = moved(Tensor::from_vec(vec![1.0; CFG.width], &[1, 1, CFG.width]));
    let varying = moved(direction.clone());
    println!("   | direction | moved the loss by |");
    println!("   |---|---|");
    println!("   | uniform (all +1) | {uniform:.8} |");
    println!("   | alternating +1/-1 | {varying:.8} |");
    println!();
    if uniform > 0.0 {
        println!("   The varying one moves it {:.0}x further.", varying / uniform);
    } else {
        println!("   The uniform one does not move it at all.");
    }
    println!("   Worth knowing before deriving steering vectors on this stack.");
}
