//! The benchmark suite: so "efficiency and speed" is measured rather than asserted.
//!
//! ```text
//! cargo run --release --example benchmarks            # print the tables
//! cargo run --release --example benchmarks -- --write # and update BENCHMARKS.md
//! cargo run --release --example benchmarks -- --quick # fewer reps, for a sanity check
//! ```
//!
//! Every table says what machine and commit produced it, and every row carries the **spread**
//! beside the time: how much the machine moved while measuring the same thing twice. A
//! difference smaller than the spread is not a result. That rule is here because the
//! determinism work broke it once — a 2.6% difference reported as meaningful on a machine whose
//! run-to-run spread was 13.7%.
//!
//! The numbers in `BENCHMARKS.md` came from this file. If a figure anywhere in the repo cannot
//! be traced to a command, it should not be there.

use burst::autograd::Var;
use burst::bench::{measure, Measured, Provenance};
use burst::determinism;
use burst::device;
use burst::gpt::{Config, Gpt};
use burst::optim::{AdamW, Optimizer};
use burst::rng::Rng;
use burst::snapshot::{Snapshot, Snapshotable};
use burst::tensor::Tensor;

fn row(name: &str, m: &Measured) -> String {
    format!("| {name} | {:.3} | {:.1}% |", m.ms(), m.spread() * 100.0)
}

/// Matmul, the operation everything else is built on.
fn matmul_table(reps: usize) -> String {
    let mut s = String::from("### Matrix multiply\n\n");
    s.push_str(
        "`c = a · b`, both n x n, f32. GFLOP/s is 2n³ over the best time, ± the spread across the \
         reps.\n\n",
    );
    // A spread per column, not one for the row. An earlier version printed only the CPU kernel's
    // spread beside all three numbers, which in a file whose whole argument is "the spread decides
    // whether a difference means anything" tells the reader almost nothing about two of them.
    s.push_str("| n | lesson 1 triple loop | CPU kernel (lesson 7) | Metal (lesson 18) |\n");
    s.push_str("|---|---|---|---|\n");

    let mut rng = Rng::new(1);
    for n in [256usize, 512, 1024, 2048] {
        let flops = 2 * (n as u64).pow(3);
        let a = Tensor::rand(&[n, n], -1.0, 1.0, &mut rng);
        let b = Tensor::rand(&[n, n], -1.0, 1.0, &mut rng);
        let (av, bv) = (a.to_vec(), b.to_vec());

        // The naive loop is O(minutes) past 512, so it is only run where it is bearable.
        let naive = (n <= 512).then(|| {
            let r = if n <= 256 { reps.min(3) } else { 1 };
            measure(r, || {
                std::hint::black_box(burst::kernels::matmul_naive(&av, &bv, n, n, n));
            })
        });
        let cpu = measure(reps, || {
            std::hint::black_box(burst::kernels::matmul(&av, &bv, n, n, n));
        });
        let gpu = device::gpu_available().ok().map(|()| {
            let _on = device::use_gpu(0).expect("GPU");
            let (va, vb) = (Var::constant(a.clone()), Var::constant(b.clone()));
            measure(reps, || {
                std::hint::black_box(va.matmul(&vb).value().to_vec());
            })
        });

        let cell = |m: &Option<Measured>| match m {
            Some(m) => format!("{:.1} GF/s ±{:.0}%", m.gflops(flops), m.spread() * 100.0),
            None => "-".into(),
        };
        s.push_str(&format!(
            "| {n}² | {} | {:.1} GF/s ±{:.0}% | {} |\n",
            cell(&naive),
            cpu.gflops(flops),
            cpu.spread() * 100.0,
            cell(&gpu),
        ));
    }
    s
}

fn gpt_of(width: usize, layers: usize) -> (Gpt, Vec<usize>, Vec<usize>, usize, usize) {
    let (batch, len) = (8, 64);
    let mut rng = Rng::new(7);
    let cfg = Config {
        vocab: 96,
        ctx: len,
        width,
        layers,
        heads: 4,
        tied: true,
    };
    let model = Gpt::new(cfg, &mut rng);
    let n = batch * len;
    let ids = (0..n).map(|_| (rng.next_u64() % 96) as usize).collect();
    let targets = (0..n).map(|_| (rng.next_u64() % 96) as usize).collect();
    (model, ids, targets, batch, len)
}

/// A whole training step: forward, backward, optimizer. What a run actually spends its time on.
fn training_table(reps: usize) -> String {
    let mut s = String::from("### One training step\n\n");
    s.push_str("Forward, backward and an AdamW step, on 8 x 64 tokens, vocab 96, 4 heads, tied head.\n");
    s.push_str("Milliseconds, best of the reps, with the spread.\n\n");
    s.push_str("| model | parameters | CPU | CPU spread | GPU matmuls | GPU spread |\n");
    s.push_str("|---|---|---|---|---|---|\n");

    for (width, layers) in [(64usize, 2usize), (128, 2), (256, 4)] {
        let (model, ids, targets, batch, len) = gpt_of(width, layers);
        let params = model.parameter_count();
        let mut opt = AdamW::new(model.parameters(), 0.001);
        let mut step = || {
            let loss = model.loss(&ids, &targets, batch, len);
            opt.zero_grad();
            loss.backward();
            opt.step();
            std::hint::black_box(loss.value().item());
        };
        let cpu = measure(reps, &mut step);
        let gpu = device::gpu_available().ok().map(|()| {
            let _on = device::use_gpu(0).expect("GPU");
            measure(reps, &mut step)
        });

        s.push_str(&format!(
            "| {width} wide, {layers} layers | {params} | {:.2} | {:.1}% | {} | {} |\n",
            cpu.ms(),
            cpu.spread() * 100.0,
            gpu.map(|g| format!("{:.2}", g.ms())).unwrap_or_else(|| "-".into()),
            gpu.map(|g| format!("{:.1}%", g.spread() * 100.0))
                .unwrap_or_else(|| "-".into()),
        ));
    }
    s
}

/// Snapshot and restore: the instrument's own overhead.
fn snapshot_table(reps: usize) -> String {
    let mut s = String::from("### Snapshot and restore\n\n");
    s.push_str("Writing a model's whole state to bytes and reading it back, in memory (no disk).\n");
    s.push_str("MB/s is the snapshot's size over the best time.\n\n");
    s.push_str("| model | snapshot | to bytes | MB/s | from bytes | MB/s | restore |\n");
    s.push_str("|---|---|---|---|---|---|---|\n");

    for (width, layers) in [(64usize, 2usize), (256, 4)] {
        let (model, _, _, _, _) = gpt_of(width, layers);
        let opt = AdamW::new(model.parameters(), 0.001);
        let mut snap = Snapshot::new();
        model.snapshot_into(&mut snap, "model");
        opt.snapshot_into(&mut snap, "opt");
        let bytes = snap.to_bytes();
        let mb = bytes.len() as f64 / 1e6;

        let write = measure(reps, || {
            std::hint::black_box(snap.to_bytes());
        });
        let read = measure(reps, || {
            std::hint::black_box(Snapshot::from_bytes(&bytes).expect("valid"));
        });
        let mut m2 = model;
        let restore = measure(reps, || {
            m2.restore_from(&snap, "model").expect("restores");
        });

        s.push_str(&format!(
            "| {width} wide, {layers} layers | {:.2} MB | {:.2} ms | {:.0} | {:.2} ms | {:.0} | {:.2} ms |\n",
            mb,
            write.ms(),
            mb / write.best,
            read.ms(),
            mb / read.best,
            restore.ms(),
        ));
    }
    s
}

/// Deterministic mode, measured against its own noise floor. The point of the row is the
/// comparison, not the number.
fn determinism_table(reps: usize) -> String {
    let (model, ids, targets, batch, len) = gpt_of(128, 2);
    let mut step = || {
        let loss = model.loss(&ids, &targets, batch, len);
        loss.backward();
        std::hint::black_box(loss.value().item());
    };
    let off = measure(reps, &mut step);
    let on = {
        let _d = determinism::enter();
        measure(reps, &mut step)
    };
    let off_again = measure(reps, &mut step);

    let band = off.spread().max(off_again.spread()).max(0.01);
    let diff = (on.best - off.best) / off.best;
    let mut s = String::from("### Deterministic mode\n\n");
    s.push_str("Forward and backward of the 128-wide model, with and without `determinism::enter()`.\n\n");
    s.push_str("| mode | ms | spread |\n|---|---|---|\n");
    s.push_str(&row("ordinary", &off));
    s.push('\n');
    s.push_str(&row("deterministic", &on));
    s.push('\n');
    s.push_str(&row("ordinary again (the control)", &off_again));
    s.push_str("\n\n");
    s.push_str(&format!(
        "Deterministic mode measured {:+.1}% against a noise band of {:.1}%. {}\n",
        diff * 100.0,
        band * 100.0,
        if diff > band {
            "That is outside the band, so it is a real cost and wants explaining."
        } else {
            "That is inside the band, so no cost was measurable. burst's kernels already \
             accumulate in a fixed order, so the mode adds no arithmetic."
        }
    ));
    s
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let quick = args.iter().any(|a| a == "--quick");
    let write = args.iter().any(|a| a == "--write");
    let reps = if quick { 3 } else { 15 };

    // The provenance goes FIRST, before any number. A table of one machine's results invites
    // being quoted as what burst is, so the file has to say what it is in the first thing a
    // reader sees, not in a closing paragraph they may never reach.
    let mut out = String::from("# burst benchmarks\n\n");
    out.push_str(&Provenance::here().to_markdown());
    out.push_str("\nReproduce:\n\n```\ncargo run --release --example benchmarks -- --write\n```\n\n");
    out.push_str(&format!(
        "Best of {reps} runs each, after an adaptive warm-up — runs are discarded until two \
         consecutive timings agree within 10%, because the GPU path pays for shader compilation \
         across its first two runs and a fixed single warm-up leaves that inside the timed set.\n\n"
    ));

    for table in [
        matmul_table(reps),
        training_table(reps),
        snapshot_table(reps),
        determinism_table(reps),
    ] {
        out.push_str(&table);
        out.push('\n');
    }

    out.push_str(
        "## Reading these\n\n\
         **Best of N, not the mean.** The best run is the one least interfered with by other work\n\
         on the machine; a mean on a shared machine measures the machine's other jobs. The spread\n\
         beside it is what says whether a difference between two bests means anything at all — and\n\
         on this repo's own history, it usually says no. The determinism work reported a 2.6%\n\
         difference as meaningful on a machine whose run-to-run spread was 13.7%, which is why the\n\
         spread is in every row rather than in a note.\n\n\
         **What would make a number here wrong:** a busy machine (check the spread), a debug build\n\
         (the header says which), or comparing across commits without re-running. The header\n\
         carries the machine, the date, the toolchain and the commit precisely so that a reader a\n\
         year from now can tell whether any of that still applies.\n",
    );

    print!("{out}");

    if write {
        let path = std::path::Path::new("BENCHMARKS.md");
        std::fs::write(path, &out).expect("writes BENCHMARKS.md");
        eprintln!("\nwrote {}", path.display());
    }
}
