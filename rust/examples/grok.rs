//! Lesson 6: the grokking experiment from ../grok.py, on burst.
//! Run: cargo run --release --example grok -- [P] [frac] [steps] [weight_decay] [lawful|random]
//! Defaults match from-scratch lesson 3: P 97, frac 0.5, 40000 steps, weight decay 1.0, lawful.
//! Add `--trace <dir>` (or set BURST_TRACE) to record the run in blackbox's format (see src/trace.rs).

use burst::data::accuracy;
use burst::grok::{fourier_energy, top_share, world, Tiny};
use burst::optim::{AdamW, Optimizer};
use burst::profile;
use burst::rng::Rng;
use burst::trace::{self, Value};
use std::time::Instant;

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut trace = trace::from_args(&mut args);
    let arg = |i: usize, default: &str| args.get(i).cloned().unwrap_or_else(|| default.to_string());
    let p: usize = arg(0, "97").parse().unwrap();
    let frac: f64 = arg(1, "0.5").parse().unwrap();
    let steps: usize = arg(2, "40000").parse().unwrap();
    let wd: f32 = arg(3, "1.0").parse().unwrap();
    let lawful = arg(4, "lawful") == "lawful";

    let w = world(p, lawful, frac, 0);
    let model = Tiny::new(p, 128, 4, &mut Rng::new(0));
    let mut opt = AdamW::new(model.parameters(), 1e-3);
    opt.weight_decay = wd;
    opt.betas = (0.9, 0.98);
    let kind = if lawful { "lawful (2a+3b mod P)" } else { "random" };
    println!(
        "=== {kind} world, P {p}: {} facts shown, {} hidden, chance {:.1}% ===",
        w.train.1.len(),
        w.test.1.len(),
        100.0 / p as f64
    );

    // Tracing (off unless asked): a run span with what it takes to repeat it, and the profiler on.
    let run = trace.as_mut().map(|t| {
        let world = if lawful { "lawful" } else { "random" };
        let config = format!(r#"{{"example":"grok","p":{p},"frac":{frac},"steps":{steps},"weight_decay":{wd},"world":"{world}","width":128,"heads":4,"lr":0.001,"betas":[0.9,0.98]}}"#);
        let code = t.span_start("grok", None, &[("seed", 0.into()), ("commit", trace::git_commit().into()), ("config", Value::Text(config))]);
        println!("trace: run {code}");
        profile::start();
        code
    });

    let start = Instant::now();
    let (mut memorised, mut grokked) = (None, None);
    let every = if steps <= 2000 { 100 } else { 500 };
    for step in 0..=steps {
        if run.is_some() {
            profile::mark(); // charge the optimizer's time to no op
        }
        let loss = model.forward(&w.train.0).cross_entropy(&w.train.1);
        opt.zero_grad();
        loss.backward();
        opt.step();
        if step % every == 0 {
            if run.is_some() {
                profile::mark();
            }
            let tr = accuracy(&model.forward(&w.train.0).value(), &w.train.1);
            let te = accuracy(&model.forward(&w.test.0).value(), &w.test.1);
            if memorised.is_none() && tr > 0.99 {
                memorised = Some(step);
            }
            if grokked.is_none() && te > 0.95 {
                grokked = Some(step);
            }
            let energy = fourier_energy(&model.emb.weight.value(), &w.perm, p);
            if let (Some(t), Some(run)) = (trace.as_mut(), &run) {
                let numbers = [
                    ("loss", loss.value().item() as f64),
                    ("shown", tr as f64),
                    ("hidden", te as f64),
                    ("top5_energy", top_share(&energy, 5)),
                    ("seconds", start.elapsed().as_secs_f64()),
                ];
                t.metric("train.eval", run, step as u64, &numbers);
            }
            println!(
                "step {step:6}  loss {:.4}  shown {:5.1}%  HIDDEN {:5.1}%  top-5 freq energy {:4.0}%  {:6.0}s  {}",
                loss.value().item(),
                tr * 100.0,
                te * 100.0,
                top_share(&energy, 5) * 100.0,
                start.elapsed().as_secs_f64(),
                "#".repeat((te * 40.0) as usize)
            );
        }
    }
    println!("memorised the shown facts at step {memorised:?}; generalised at step {grokked:?}");
    if let (Some(t), Some(run)) = (trace.as_mut(), &run) {
        t.profile(run, &profile::stop());
        if let Some(g) = grokked {
            t.claim(Some(run), "generalised: over 95% of the hidden facts right", g.into());
        }
        let secs = start.elapsed().as_secs_f64();
        t.span_end(
            run,
            &[
                ("memorised", memorised.into()),
                ("grokked", grokked.into()),
                ("seconds", secs.into()),
            ],
        );
    }

    let energy = fourier_energy(&model.emb.weight.value(), &w.perm, p);
    let mut order: Vec<usize> = (1..energy.len()).collect();
    order.sort_by(|&a, &b| energy[b].partial_cmp(&energy[a]).unwrap());
    println!(
        "share of embedding energy in the top 5 of {} frequencies: {:.0}%  (spread evenly: {:.0}%)",
        energy.len() - 1,
        top_share(&energy, 5) * 100.0,
        500.0 / (energy.len() - 1) as f64
    );
    for &k in order.iter().take(6) {
        println!("  frequency k={k:2}  {:5.1}%", energy[k] * 100.0);
    }
}
