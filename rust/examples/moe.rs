//! Lesson 8: a tiny mixture of experts against a dense MLP that costs the same per token.
//! Run: cargo run --release --example moe -- [switch|straight] [balance_weight, default 0.01]

use burst::moe::{clustered_task, Gate, Moe};
use burst::nn::Mlp;
use burst::optim::{AdamW, Optimizer};
use burst::rng::Rng;
use burst::Var;

fn main() {
    let gate = if std::env::args().nth(1).as_deref() == Some("straight") {
        Gate::StraightThrough
    } else {
        Gate::Switch
    };
    let balance: f32 = std::env::args().nth(2).map(|s| s.parse().unwrap()).unwrap_or(0.01);
    let (width, hidden, experts, clusters, n, steps) = (8, 16, 4, 4, 512, 600);
    let mut rng = Rng::new(7);
    let (x, y, group) = clustered_task(n, width, clusters, &mut rng);
    let (x, y) = (Var::constant(x), Var::constant(y));

    let dense = Mlp::new(&[width, hidden, width], &mut rng);
    let moe = Moe::new(width, hidden, experts, gate, &mut rng);
    let (mut od, mut om) = (AdamW::new(dense.parameters(), 1e-2), AdamW::new(moe.parameters(), 1e-2));
    println!("{gate:?} gating, {experts} experts of hidden {hidden} vs one dense MLP of hidden {hidden} (same work per token)");
    for step in 0..=steps {
        let ld = (&dense.forward(&x) - &y).powf(2.0).mean();
        od.zero_grad();
        ld.backward();
        od.step();

        let r = moe.forward(&x);
        let fit = (&r.output - &y).powf(2.0).mean();
        let lm = &fit + &r.balance_loss.scale(balance);
        om.zero_grad();
        lm.backward();
        om.step();
        if step % 100 == 0 {
            println!(
                "step {step:3}  dense loss {:7.4}   moe loss {:7.4}   tokens per expert {:?}",
                ld.value().item(),
                fit.value().item(),
                r.counts
            );
        }
    }
    // Purity: for each cluster, the share of its tokens that went to its most-used expert.
    let routes = moe.forward(&x).routes;
    let mut table = vec![vec![0usize; experts]; clusters];
    for (c, r) in group.iter().zip(&routes) {
        table[*c][*r] += 1;
    }
    for (c, row) in table.iter().enumerate() {
        println!("cluster {c}: tokens per expert {row:?}");
    }
    let pure: usize = table.iter().map(|row| *row.iter().max().unwrap()).sum();
    println!("routing purity {:.1}%", 100.0 * pure as f64 / n as f64);
}
