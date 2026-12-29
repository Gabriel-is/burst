//! Lesson 4: a real training loop on tensors. Three interleaved spiral arms, which no straight
//! line can separate, learned by a 2-32-32-3 network with AdamW and cross-entropy.
//! Run: cargo run --release --example spiral

use burst::data::{accuracy, spiral};
use burst::nn::Mlp;
use burst::optim::{AdamW, Optimizer};
use burst::rng::Rng;
use burst::Var;

fn main() {
    let mut rng = Rng::new(42);
    let (x, y) = spiral(100, 3, &mut rng);
    let net = Mlp::new(&[2, 32, 32, 3], &mut rng);
    let count: usize = net.parameters().iter().map(|p| p.value().numel()).sum();
    println!("{} points, {count} parameters", y.len());

    let mut opt = AdamW::new(net.parameters(), 0.01);
    let x = Var::constant(x);
    let start = std::time::Instant::now();
    for step in 0..=500 {
        let logits = net.forward(&x); // forward: build the graph
        let loss = logits.cross_entropy(&y);
        opt.zero_grad();
        loss.backward(); // backward: fill in every parameter's .grad
        opt.step(); // step: move the parameters
        if step % 50 == 0 {
            let acc = accuracy(&logits.value(), &y);
            println!(
                "step {step:>3}  loss {:.4}  accuracy {:>5.1}%",
                loss.value().item(),
                acc * 100.0
            );
        }
    }
    println!("{:.2?} for 501 steps", start.elapsed());
}
