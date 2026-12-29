//! Lesson 9: evolve XOR without gradients, then time the per-operation overhead edge:
//! 4,096 tiny nets run one at a time vs all at once.
//! Run: cargo run --release --example evolve

use burst::evolve::{evolve, xor_task, Evolution, Population};
use burst::rng::Rng;
use std::time::Instant;

/// Median of several timed runs of f, in milliseconds.
fn time_ms(repeats: usize, mut f: impl FnMut()) -> f64 {
    let mut t: Vec<f64> = (0..repeats)
        .map(|_| {
            let start = Instant::now();
            f();
            start.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    t.sort_by(|a, b| a.total_cmp(b));
    t[repeats / 2]
}

fn main() {
    // ---- 1. evolve XOR ----
    let (x, y) = xor_task();
    let cfg = Evolution {
        tournament: 4,
        elites: 4,
        sigma: 0.1,
    };
    let mut rng = Rng::new(7);
    let pop = Population::new(200, 2, 4, 1, &mut rng);
    let start = Instant::now();
    let run = evolve(pop, &x, &y, cfg, 2000, -0.001, &mut rng);
    let secs = start.elapsed().as_secs_f64();
    println!("XOR: population 200, 2-4-1 tanh nets, tournament 4, 4 elites, sigma 0.1");
    for (g, b) in run.best.iter().enumerate() {
        if g % 20 == 0 || g == run.best.len() - 1 {
            println!("  generation {g:3}  best MSE {:.5}", -b);
        }
    }
    let best = burst::evolve::ranking(&run.fitness)[0];
    let out = run.population.member(best).forward(&x).to_vec();
    println!(
        "  solved in {} generations ({secs:.3} s). Best net's outputs: {out:.3?} (targets {y:?})\n",
        run.best.len() - 1
    );

    // ---- 2. per-op overhead: one at a time vs one batch ----
    let (p, hidden, repeats) = (4096, 8, 31);
    let pop = Population::new(p, 2, hidden, 1, &mut Rng::new(1));
    let nets = pop.members(); // 4,096 separate small networks, made before the clock starts
    let loop_ms = time_ms(repeats, || {
        for n in &nets {
            std::hint::black_box(n.forward(&x));
        }
    });
    let batch_ms = time_ms(repeats, || {
        std::hint::black_box(pop.forward(&x));
    });
    let fused_ms = time_ms(repeats, || {
        std::hint::black_box(pop.forward_fused(&x));
    });
    // `hidden * 1` rather than `hidden`: the two terms mirror the two layers being counted,
    // 2 inputs -> hidden and hidden -> 1 output, so the arithmetic reads as the network does.
    #[allow(clippy::identity_op)]
    let flops = (p * 4 * (2 * hidden + hidden * 1) * 2) as f64; // multiply-adds × 2
    println!("Forward pass of {p} nets (2-{hidden}-1) on the 4 XOR inputs, median of {repeats} runs:");
    println!(
        "  one net at a time ({} tensor ops): {loop_ms:8.3} ms  ({:.2} us per net)",
        5 * p,
        loop_ms * 1e3 / p as f64
    );
    println!(
        "  one batched call (5 tensor ops):    {batch_ms:8.3} ms  ({:.1}x faster)",
        loop_ms / batch_ms
    );
    println!(
        "  plain loops, no tensors at all:     {fused_ms:8.3} ms  ({:.1}x faster)",
        loop_ms / fused_ms
    );
    println!("  (the math itself is only {:.2} MFLOP)", flops / 1e6);
    let per_op_us = (loop_ms - batch_ms) * 1e3 / (5 * p - 5) as f64;
    println!("  so each extra tensor op costs about {per_op_us:.2} us here, before any math");
}
