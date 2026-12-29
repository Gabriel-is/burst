//! Lesson 11: top-k routing and expert capacity on lesson 8's clustered task.
//! For k in {1, 2} and capacity factor in {0.5, 1.0, 1.25, 2.0} (plus no limit), train the same
//! mixture and report the final loss and how many assignments the capacity dropped.
//! Run: cargo run --release --example moe_capacity

use burst::moe::{clustered_task, Gate, Moe};
use burst::nn::Mlp;
use burst::optim::{AdamW, Optimizer};
use burst::rng::Rng;
use burst::Var;

fn main() {
    let (width, hidden, experts, clusters, n, steps) = (8, 16, 4, 4, 512, 600);
    let mut rng = Rng::new(7);
    let (x, y, group) = clustered_task(n, width, clusters, &mut rng);
    let sizes: Vec<usize> = (0..clusters)
        .map(|c| group.iter().filter(|&&g| g == c).count())
        .collect();
    println!("{n} tokens, {experts} experts, cluster sizes {sizes:?}, {steps} steps, balance weight 1.0");
    let (x, y) = (Var::constant(x), Var::constant(y));

    let dense = Mlp::new(&[width, hidden, width], &mut Rng::new(8));
    let mut od = AdamW::new(dense.parameters(), 1e-2);
    for _ in 0..steps {
        let l = (&dense.forward(&x) - &y).powf(2.0).mean();
        od.zero_grad();
        l.backward();
        od.step();
    }
    let dl = (&dense.forward(&x) - &y).powf(2.0).mean().value().item();
    println!("dense MLP (hidden {hidden}), same work per token as k = 1: loss {dl:.4}\n");

    // Each setting is trained from 5 different starting weights; the table gives the mean (and the
    // range of the capped loss), because one run's differences of 0.005 are mostly luck.
    let seeds = 9..14u64;
    println!("| k | capacity factor | capacity | loss with the cap: mean (range) | loss, cap removed | dropped at step 0 | dropped, all steps | dropped at the end | tokens fully dropped at the end |");
    println!("|---|---|---|---|---|---|---|---|---|");
    for k in [1, 2] {
        for cf in [0.5f32, 1.0, 1.25, 2.0, f32::INFINITY] {
            let clock = std::time::Instant::now();
            let (mut capped, mut free, mut first, mut all, mut end, mut gone) = (vec![], 0.0, 0.0, 0.0, 0.0, 0.0);
            let mut cap = 0;
            for seed in seeds.clone() {
                let moe = Moe::new(width, hidden, experts, Gate::Switch, &mut Rng::new(seed));
                let mut opt = AdamW::new(moe.parameters(), 1e-2);
                for step in 0..steps {
                    let r = moe.forward_topk(&x, k, cf);
                    if step == 0 {
                        first += r.drop_rate();
                    }
                    all += r.drop_rate() / steps as f32;
                    let fit = (&r.output - &y).powf(2.0).mean();
                    opt.zero_grad();
                    (&fit + &r.balance_loss).backward();
                    opt.step();
                }
                let r = moe.forward_topk(&x, k, cf);
                capped.push((&r.output - &y).powf(2.0).mean().value().item());
                free += (&moe.forward_topk(&x, k, f32::INFINITY).output - &y)
                    .powf(2.0)
                    .mean()
                    .value()
                    .item();
                end += r.drop_rate();
                gone += r.fully_dropped().len() as f32;
                cap = r.capacity;
            }
            let s = seeds.clone().count() as f32;
            let mean = capped.iter().sum::<f32>() / s;
            let (lo, hi) = capped
                .iter()
                .fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
            let cap = if cf.is_finite() { cap.to_string() } else { "none".into() };
            let cfs = if cf.is_finite() {
                format!("{cf}")
            } else {
                "no limit".into()
            };
            println!(
                "| {k} | {cfs} | {cap} | {mean:.4} ({lo:.4} to {hi:.4}) | {:.4} | {:.1}% | {:.1}% | {:.1}% | {:.1} |   ({:.1?})",
                free / s,
                100.0 * first / s,
                100.0 * all / s,
                100.0 * end / s,
                gone / s,
                clock.elapsed()
            );
        }
    }
}
