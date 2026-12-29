//! Lesson 14: a small GPT trained on characters of text that ships in this repo.
//! Run: cargo run --release --example gpt -- [steps] [cpu|gpu] [tied|untied] [width] [layers]
//! Defaults: 1500 steps on the CPU, untied head (like ../gpt.py), width 128, 4 layers, 4 heads,
//! 64 characters of context, 32 windows per step, AdamW lr 1e-3 (PyTorch's defaults otherwise).
//!
//! The text: this README as it stood at lesson 13 (`text/burst_readme_lesson13.md`, a frozen
//! copy, so the numbers don't move when the README does) followed by `LICENSE` (the AGPL).
//! Every 10th block of 1,000 characters is held out; the model never trains on it.
//! Add `--trace <dir>` (or set BURST_TRACE) to record the run in blackbox's format (see src/trace.rs).

use burst::device;
use burst::gpt::*;
use burst::optim::{AdamW, Optimizer};
use burst::profile;
use burst::rng::Rng;
use burst::trace::{self, Value};
use std::time::Instant;

const TEXT: &str = concat!(
    include_str!("../text/burst_readme_lesson13.md"),
    "\n\n",
    include_str!("../LICENSE")
);

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut trace = trace::from_args(&mut args);
    let steps: usize = args.first().and_then(|s| s.parse().ok()).unwrap_or(1500);
    let gpu = args.get(1).is_some_and(|s| s == "gpu");
    let tied = args.get(2).is_some_and(|s| s == "tied");
    let width: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(128);
    let layers: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(4);
    let (ctx, batch, heads, eval_every) = (64, 32, 4, 100);

    let chars = Chars::new(TEXT);
    let ids = chars.encode(TEXT);
    let v = chars.chars.len();
    let (train, held) = split_blocks(&ids, 1000, 10);
    println!(
        "{} characters, {v} distinct; train {}, held out {}",
        ids.len(),
        train.len(),
        held.len()
    );
    println!("pure guessing: log2({v}) = {:.3} bits per character", (v as f64).log2());

    // Baselines by counting. On the training text with plain counts: the best any unigram or
    // bigram model can do there. On held-out text, add-k smoothing (else one unseen pair is
    // infinitely surprising), with k picked as the best of a few on the held-out text itself,
    // which flatters the baselines.
    let ks = [1.0, 0.5, 0.1, 0.05, 0.01];
    let best = |f: &dyn Fn(f64) -> f64| {
        ks.iter()
            .map(|&k| (f(k), k))
            .fold((f64::INFINITY, 0.0), |a, b| if b.0 < a.0 { b } else { a })
    };
    let (uh, uk) = best(&|k| unigram_bits(&train, &held, v, k));
    let (bh, bk) = best(&|k| bigram_bits(&train, &held, v, k));
    println!(
        "unigram: train {:.3}, held out {uh:.3} (k = {uk})",
        unigram_bits(&train, &train, v, 0.0)
    );
    println!(
        "bigram:  train {:.3}, held out {bh:.3} (k = {bk})",
        bigram_bits(&train, &train, v, 0.0)
    );

    let cfg = Config {
        vocab: v,
        ctx,
        width,
        layers,
        heads,
        tied,
    };
    let new_model = || Gpt::new(cfg, &mut Rng::new(0));

    // A quick look at the step time each way, from the same start, in turns.
    if device::gpu_available().is_ok() {
        let (mut cpu, mut gpu_t) = (Vec::new(), Vec::new());
        let (mc, mg) = (new_model(), new_model());
        let (mut oc, mut og) = (AdamW::new(mc.parameters(), 1e-3), AdamW::new(mg.parameters(), 1e-3));
        let mut rng = Rng::new(99);
        for round in 0..12 {
            let (x, y) = random_windows(&train, ctx, batch, &mut rng);
            for on_gpu in [false, true] {
                let (m, o) = if on_gpu { (&mg, &mut og) } else { (&mc, &mut oc) };
                let _g = if on_gpu {
                    device::set_buffer_pool(true);
                    Some(device::use_gpu(0).unwrap())
                } else {
                    None
                };
                let t = Instant::now();
                let loss = m.loss(&x, &y, batch, ctx);
                o.zero_grad();
                loss.backward();
                o.step();
                if round >= 2 {
                    (if on_gpu { &mut gpu_t } else { &mut cpu }).push(t.elapsed().as_secs_f64());
                }
            }
        }
        let (c, g) = (median(cpu), median(gpu_t));
        println!(
            "step time (median of 10, in turns): CPU {:.0} ms, GPU matmuls {:.0} ms ({:.2}x)",
            c * 1e3,
            g * 1e3,
            c / g
        );
    }

    let model = new_model();
    println!(
        "{} parameters; {layers} blocks, width {width}, {heads} heads, context {ctx}, {} head; training on the {}",
        model.parameter_count(),
        if tied { "tied" } else { "untied" },
        if gpu { "GPU (matmuls)" } else { "CPU" }
    );
    let _g = if gpu {
        device::set_buffer_pool(true);
        Some(device::use_gpu(0).expect("no GPU"))
    } else {
        None
    };

    let mut opt = AdamW::new(model.parameters(), 1e-3);
    let mut rng = Rng::new(1);
    let held_starts = tiling_starts(held.len(), ctx);
    let mut srng = Rng::new(2);
    let train_starts: Vec<usize> = (0..held_starts.len())
        .map(|_| (srng.next_u64() % (train.len() - ctx) as u64) as usize)
        .collect();
    let eval = |m: &Gpt| {
        (
            bits_per_token(m, &train, &train_starts, ctx, batch),
            bits_per_token(m, &held, &held_starts, ctx, batch),
        )
    };
    // Tracing (off unless asked): a run span with what it takes to repeat it, and the profiler on.
    let run = trace.as_mut().map(|t| {
        let config = format!(
            r#"{{"example":"gpt","steps":{steps},"device":"{}","head":"{}","width":{width},"layers":{layers},"heads":{heads},"ctx":{ctx},"batch":{batch},"lr":0.001,"seeds":{{"model":0,"windows":1,"train_eval":2}}}}"#,
            if gpu { "gpu" } else { "cpu" },
            if tied { "tied" } else { "untied" }
        );
        let code = t.span_start("gpt", None, &[("seed", 0.into()), ("commit", trace::git_commit().into()), ("config", Value::Text(config))]);
        println!("trace: run {code}");
        profile::start();
        code
    });
    let start = Instant::now();
    let mut eval_time = 0.0;
    let mut best_held = (f64::INFINITY, 0);
    println!("\n  step   seconds   train bits/char   held-out bits/char");
    for step in 0..=steps {
        if step % eval_every == 0 {
            if run.is_some() {
                profile::mark(); // charge the optimizer's time to no op
            }
            let t = Instant::now();
            let (tr, he) = eval(&model);
            eval_time += t.elapsed().as_secs_f64();
            if he < best_held.0 {
                best_held = (he, step);
            }
            println!("{step:6} {:9.1} {tr:15.3} {he:18.3}", start.elapsed().as_secs_f64());
            if let (Some(t), Some(run)) = (trace.as_mut(), &run) {
                t.metric(
                    "train.eval",
                    run,
                    step as u64,
                    &[
                        ("train_bits", tr),
                        ("held_bits", he),
                        ("seconds", start.elapsed().as_secs_f64()),
                    ],
                );
            }
        }
        if step == steps {
            break;
        }
        let (x, y) = random_windows(&train, ctx, batch, &mut rng);
        if run.is_some() {
            profile::mark();
        }
        let loss = model.loss(&x, &y, batch, ctx);
        opt.zero_grad();
        loss.backward();
        opt.step();
    }
    let total = start.elapsed().as_secs_f64();
    println!(
        "\n{steps} steps in {total:.0} s ({:.0} ms per training step, evaluation excluded); best held-out {:.3} at step {}",
        (total - eval_time) / steps as f64 * 1e3,
        best_held.0,
        best_held.1
    );
    if let (Some(t), Some(run)) = (trace.as_mut(), &run) {
        t.profile(run, &profile::stop());
        t.claim(Some(run), "best held-out bits per character", best_held.0.into());
        let ms = (total - eval_time) / steps as f64 * 1e3;
        t.span_end(
            run,
            &[
                ("best_held_bits", best_held.0.into()),
                ("best_step", best_held.1.into()),
                ("ms_per_step", ms.into()),
            ],
        );
    }

    for (t, n) in [(0.8f32, 400), (0.0, 120)] {
        let out = sample(&model, &chars.encode("The "), n, t, &mut Rng::new(0));
        println!("\n--- sample, temperature {t}, seed 0 ---\n{}", chars.decode(&out));
    }
}
