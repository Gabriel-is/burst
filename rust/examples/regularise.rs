//! Lesson 15: what stops lesson 14's GPT from memorising its training text?
//! Run: cargo run --release --example regularise -- [steps] [cpu|gpu] [jobs] [width] [layers] [only]
//! Defaults: 1500 steps, CPU, 3 settings trained at once (one thread each), lesson 14's model
//! (width 128, 4 layers, 4 heads, context 64, 32 windows per step, AdamW lr 1e-3).
//! `only` picks settings by letter, e.g. `ABF`.
//!
//! Same text, split, model and data order as `examples/gpt.rs`: every setting starts from the
//! same seeds and sees the same training windows, so only the setting differs.

use burst::device;
use burst::gpt::*;
use burst::optim::{AdamW, Optimizer};
use burst::regularise::{gpt2_init, Checkpoint};
use burst::rng::Rng;
use std::time::Instant;

const TEXT: &str = concat!(
    include_str!("../text/burst_readme_lesson13.md"),
    "\n\n",
    include_str!("../LICENSE")
);

#[derive(Clone, Copy)]
struct Setting {
    letter: char,
    name: &'static str,
    dropout: f32,
    weight_decay: f32,
    matrices_only: bool,
    gpt2: bool,
    tied: bool,
}

const fn s(
    letter: char,
    name: &'static str,
    dropout: f32,
    weight_decay: f32,
    matrices_only: bool,
    gpt2: bool,
    tied: bool,
) -> Setting {
    Setting {
        letter,
        name,
        dropout,
        weight_decay,
        matrices_only,
        gpt2,
        tied,
    }
}

const GRID: [Setting; 10] = [
    s(
        'A',
        "lesson 14 as it was (decay 0.01 on everything)",
        0.0,
        0.01,
        false,
        false,
        false,
    ),
    s('B', "dropout 0.1", 0.1, 0.01, false, false, false),
    s('C', "dropout 0.2", 0.2, 0.01, false, false, false),
    s('D', "dropout 0.3", 0.3, 0.01, false, false, false),
    s('E', "no weight decay", 0.0, 0.0, false, false, false),
    s('F', "decay 0.1, matrices only", 0.0, 0.1, true, false, false),
    s('G', "decay 1.0, matrices only", 0.0, 1.0, true, false, false),
    s('H', "GPT-2 init", 0.0, 0.01, false, true, false),
    s('I', "GPT-2 init, tied head", 0.0, 0.01, false, true, true),
    s(
        'J',
        "GPT-2 init, dropout 0.2, decay 0.1 matrices",
        0.2,
        0.1,
        true,
        true,
        false,
    ),
];

struct Outcome {
    setting: Setting,
    curve: Vec<(usize, f64, f64)>,
    best: (f64, usize),
    restored: f64,
    patience_stop: Option<usize>,
    seconds: f64,
}

fn run(st: Setting, steps: usize, gpu: bool, width: usize, layers: usize) -> Outcome {
    let (ctx, batch, heads, eval_every, patience) = (64, 32, 4, 100, 3);
    let chars = Chars::new(TEXT);
    let ids = chars.encode(TEXT);
    let (train, held) = split_blocks(&ids, 1000, 10);
    let cfg = Config {
        vocab: chars.chars.len(),
        ctx,
        width,
        layers,
        heads,
        tied: st.tied,
    };
    let mut model = Gpt::new(cfg, &mut Rng::new(0));
    if st.gpt2 {
        gpt2_init(&model, &mut Rng::new(0));
    }
    model.set_dropout(st.dropout, 3);
    let _g = if gpu {
        device::set_buffer_pool(true);
        Some(device::use_gpu(0).expect("no GPU"))
    } else {
        None
    };
    let mut opt = AdamW::new(model.parameters(), 1e-3);
    opt.weight_decay = st.weight_decay;
    if st.matrices_only {
        opt = opt.decay_matrices_only();
    }
    let mut rng = Rng::new(1);
    let held_starts = tiling_starts(held.len(), ctx);
    let mut srng = Rng::new(2);
    let train_starts: Vec<usize> = (0..held_starts.len())
        .map(|_| (srng.next_u64() % (train.len() - ctx) as u64) as usize)
        .collect();
    let start = Instant::now();
    let (mut curve, mut best, mut since_best, mut patience_stop) = (Vec::new(), (f64::INFINITY, 0), 0, None);
    let mut keep = Checkpoint::save(&model.parameters());
    for step in 0..=steps {
        if step % eval_every == 0 {
            let tr = bits_per_token(&model, &train, &train_starts, ctx, batch);
            let he = bits_per_token(&model, &held, &held_starts, ctx, batch);
            curve.push((step, tr, he));
            if he < best.0 {
                best = (he, step);
                keep = Checkpoint::save(&model.parameters());
                since_best = 0;
            } else {
                since_best += 1;
                if since_best == patience && patience_stop.is_none() {
                    patience_stop = Some(step); // where a patient early stop would have quit
                }
            }
        }
        if step == steps {
            break;
        }
        let (x, y) = random_windows(&train, ctx, batch, &mut rng);
        let loss = model.loss(&x, &y, batch, ctx);
        opt.zero_grad();
        loss.backward();
        opt.step();
    }
    // Early stopping: put the best checkpoint back and check it really scores what it did.
    keep.restore(&model.parameters());
    let restored = bits_per_token(&model, &held, &held_starts, ctx, batch);
    Outcome {
        setting: st,
        curve,
        best,
        restored,
        patience_stop,
        seconds: start.elapsed().as_secs_f64(),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let steps: usize = args.first().and_then(|s| s.parse().ok()).unwrap_or(1500);
    let gpu = args.get(1).is_some_and(|s| s == "gpu");
    let jobs: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(3).max(1);
    let width: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(128);
    let layers: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(4);
    let only = args
        .get(5)
        .cloned()
        .unwrap_or_else(|| GRID.iter().map(|s| s.letter).collect());
    let grid: Vec<Setting> = GRID.iter().copied().filter(|s| only.contains(s.letter)).collect();
    println!(
        "{} settings, {steps} steps each, width {width}, {layers} layers, {} matmuls, {jobs} at a time",
        grid.len(),
        if gpu { "GPU" } else { "CPU" }
    );

    let start = Instant::now();
    let mut outcomes = Vec::new();
    for group in grid.chunks(jobs) {
        let handles: Vec<_> = group
            .iter()
            .map(|&st| std::thread::spawn(move || run(st, steps, gpu, width, layers)))
            .collect();
        for h in handles {
            let o = h.join().expect("a training thread panicked");
            println!(
                "  {} {:46} best {:.3} at step {:5}, final {:.3} ({:.0} s)",
                o.setting.letter,
                o.setting.name,
                o.best.0,
                o.best.1,
                o.curve.last().unwrap().2,
                o.seconds
            );
            outcomes.push(o);
        }
    }
    println!("\nall done in {:.0} s", start.elapsed().as_secs_f64());

    println!("\n| | setting | first held-out | best held-out (step) | final held-out | final train | gap at the end | early stop at |");
    println!("|---|---|---|---|---|---|---|---|");
    for o in &outcomes {
        let (first, last) = (o.curve[0], *o.curve.last().unwrap());
        println!(
            "| {} | {} | {:.3} | {:.3} ({}) | {:.3} | {:.3} | {:.3} | {} |",
            o.setting.letter,
            o.setting.name,
            first.2,
            o.best.0,
            o.best.1,
            last.2,
            last.1,
            last.2 - last.1,
            o.patience_stop.map_or("never".into(), |s| format!("step {s}"))
        );
        assert!(
            (o.restored - o.best.0).abs() < 1e-9,
            "{}: restored checkpoint scores {} not {}",
            o.setting.letter,
            o.restored,
            o.best.0
        );
    }
    println!("\n(every restored checkpoint re-scored exactly its best held-out number)");

    println!("\nheld-out bits/char by step:");
    print!("step ");
    for o in &outcomes {
        print!("{:>7}", o.setting.letter);
    }
    println!();
    for i in 0..outcomes[0].curve.len() {
        print!("{:5}", outcomes[0].curve[i].0);
        for o in &outcomes {
            print!("{:7.3}", o.curve[i].2);
        }
        println!();
    }
}
