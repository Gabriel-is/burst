//! Lesson 20: AdamW training of lesson 17's stack, with the optimizer in three places.
//! `cargo run --release --example resident_adam -- [width] [rows] [layers] [steps]`
//! (defaults 512 256 4 20).

use std::time::Instant;

use burst::gpu_backprop::{cpu_loss, loss_grads, GpuAdamW};
use burst::optim::{AdamW, Optimizer};
use burst::resident::{Device, MlpStack};
use burst::rng::Rng;
use burst::{Tensor, Var};

fn mse(out: &Tensor, y: &Tensor) -> f64 {
    out.to_vec()
        .iter()
        .zip(y.to_vec())
        .map(|(o, t)| ((o - t) as f64).powi(2))
        .sum::<f64>()
        / out.numel() as f64
}

fn main() {
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .map(|a| a.parse().expect("numbers only"))
        .collect();
    let arg = |i: usize, d: usize| args.get(i).copied().unwrap_or(d);
    let (width, rows, layers, steps) = (arg(0, 512), arg(1, 256), arg(2, 4), arg(3, 20));
    let dev = match Device::new() {
        Ok(d) => d,
        Err(e) => return println!("no GPU: {e}"),
    };
    dev.set_blocked_matmul(width >= 128); // lesson 18: the big-tile kernel only pays on big matrices
    let lr = 1e-3;
    let mut rng = Rng::new(20);
    let model = MlpStack::new(width, layers, &mut rng);
    let teacher = MlpStack::new(width, 1, &mut rng);
    let x = Tensor::rand(&[rows, width], -1.0, 1.0, &mut rng);
    let y = teacher.forward_cpu(&x);
    let numbers: usize = model.blocks.iter().flatten().map(|t| t.numel()).sum();
    println!("width {width}, rows {rows}, {layers} blocks ({numbers} weights), {steps} AdamW steps (lr {lr})");

    // 1. Everything on the CPU.
    let ps: Vec<[Var; 4]> = model
        .blocks
        .iter()
        .map(|b| [0, 1, 2, 3].map(|i| Var::param(b[i].clone())))
        .collect();
    let mut opt = AdamW::new(ps.iter().flatten().cloned().collect(), lr);
    let t = Instant::now();
    for _ in 0..steps {
        opt.zero_grad();
        cpu_loss(&ps, &x, &y).1.backward();
        opt.step();
    }
    let cpu_ms = t.elapsed().as_secs_f64() * 1e3 / steps as f64;
    let cpu_end = cpu_loss(&ps, &x, &y).1.value().item() as f64;

    // 2. Forward and backward on the GPU; gradients down, AdamW on the CPU, weights back up.
    dev.set_queued(true);
    let weights = model.upload(&dev);
    let (gx, gy) = (dev.upload(&x), dev.upload(&y));
    let ps: Vec<[Var; 4]> = model
        .blocks
        .iter()
        .map(|b| [0, 1, 2, 3].map(|i| Var::param(b[i].clone())))
        .collect();
    let mut opt = AdamW::new(ps.iter().flatten().cloned().collect(), lr);
    let (mut down, mut adam, mut up) = (0.0, 0.0, 0.0);
    let t = Instant::now();
    for _ in 0..steps {
        let (_, grads) = loss_grads(&dev, &weights, &gx, &gy);
        let c = Instant::now();
        for (p, g) in ps.iter().zip(&grads) {
            for i in 0..4 {
                p[i].set_grad(Some(dev.download(&g[i]))); // the first download runs the step
            }
        }
        down += c.elapsed().as_secs_f64();
        let c = Instant::now();
        opt.step();
        adam += c.elapsed().as_secs_f64();
        let c = Instant::now();
        for (p, w) in ps.iter().zip(&weights) {
            for i in 0..4 {
                dev.write(&w[i], &p[i].value());
            }
        }
        up += c.elapsed().as_secs_f64();
    }
    let split_ms = t.elapsed().as_secs_f64() * 1e3 / steps as f64;
    let split_end = mse(
        &MlpStack {
            blocks: ps.iter().map(|p| [0, 1, 2, 3].map(|i| p[i].value())).collect(),
        }
        .forward_cpu(&x),
        &y,
    );
    let per = |s: f64| s * 1e3 / steps as f64;

    // 3. Everything on the GPU, AdamW's m and v too.
    let weights = model.upload(&dev);
    let mut gopt = GpuAdamW::new(&dev, &weights, lr);
    let t = Instant::now();
    for _ in 0..steps {
        let (_, grads) = loss_grads(&dev, &weights, &gx, &gy);
        gopt.step(&dev, &weights, &grads);
        dev.flush();
    }
    let gpu_ms = t.elapsed().as_secs_f64() * 1e3 / steps as f64;
    let gpu_end = mse(
        &MlpStack {
            blocks: weights
                .iter()
                .map(|w| [0, 1, 2, 3].map(|i| dev.download(&w[i])))
                .collect(),
        }
        .forward_cpu(&x),
        &y,
    );

    println!();
    println!("| how | ms a step | vs CPU | loss after {steps} steps |");
    println!("|---|---|---|---|");
    println!("| all on the CPU | {cpu_ms:.2} | 1.00x | {cpu_end:.6} |");
    println!(
        "| GPU forward and backward, AdamW on the CPU | {split_ms:.2} | {:.2}x | {split_end:.6} |",
        cpu_ms / split_ms
    );
    println!(
        "| all on the GPU | {gpu_ms:.2} | {:.2}x | {gpu_end:.6} |",
        cpu_ms / gpu_ms
    );
    println!(
        "\nThe split step's time: GPU work + gradients down {:.2} ms, CPU AdamW {:.2} ms, weights up {:.2} ms",
        per(down),
        per(adam),
        per(up)
    );
}
