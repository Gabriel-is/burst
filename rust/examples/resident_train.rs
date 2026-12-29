//! Lesson 19: SGD training of lesson 17's residual MLP stack, three ways.
//! `cargo run --release --example resident_train -- [width] [rows] [layers] [steps]`
//! (defaults 128 256 4 100).

use std::time::Instant;

use burst::device;
use burst::gpu_backprop::{cpu_loss, sgd_step};
use burst::optim::{Optimizer, Sgd};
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

/// Train on the CPU with lesson 4's autograd. Returns (ms a step, final loss).
fn cpu(model: &MlpStack, x: &Tensor, y: &Tensor, steps: usize, lr: f32) -> (f64, f64) {
    let ps: Vec<[Var; 4]> = model
        .blocks
        .iter()
        .map(|b| [0, 1, 2, 3].map(|i| Var::param(b[i].clone())))
        .collect();
    let mut opt = Sgd::new(ps.iter().flatten().cloned().collect(), lr, 0.0);
    let t = Instant::now();
    for _ in 0..steps {
        opt.zero_grad();
        cpu_loss(&ps, x, y).1.backward();
        opt.step();
    }
    let ms = t.elapsed().as_secs_f64() * 1e3 / steps as f64;
    (ms, cpu_loss(&ps, x, y).1.value().item() as f64)
}

fn main() {
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .map(|a| a.parse().expect("numbers only"))
        .collect();
    let arg = |i: usize, d: usize| args.get(i).copied().unwrap_or(d);
    let (width, rows, layers, steps) = (arg(0, 128), arg(1, 256), arg(2, 4), arg(3, 100));
    let dev = match Device::new() {
        Ok(d) => d,
        Err(e) => return println!("no GPU: {e}"),
    };
    let lr = 0.2;
    let mut rng = Rng::new(19);
    let model = MlpStack::new(width, layers, &mut rng);
    let teacher = MlpStack::new(width, 1, &mut rng);
    let x = Tensor::rand(&[rows, width], -1.0, 1.0, &mut rng);
    let y = teacher.forward_cpu(&x);
    println!(
        "width {width}, rows {rows}, {layers} blocks, {steps} SGD steps (lr {lr}); starting loss {:.6}",
        mse(&model.forward_cpu(&x), &y)
    );

    let (cpu_ms, cpu_loss_end) = cpu(&model, &x, &y, steps, lr);
    let (l13_ms, l13_loss) = {
        let _gpu = device::use_gpu(0).expect("GPU");
        device::set_buffer_pool(true);
        cpu(&model, &x, &y, steps, lr)
    };

    let gpu = |blocked: bool| {
        dev.set_blocked_matmul(blocked);
        dev.set_queued(true);
        let weights = model.upload(&dev);
        let (gx, gy) = (dev.upload(&x), dev.upload(&y));
        let _ = dev.take_counts();
        let t = Instant::now();
        for _ in 0..steps {
            let _ = sgd_step(&dev, &weights, &gx, &gy, lr);
            dev.flush(); // one wait a step, like reading the loss each step would cost
        }
        let ms = t.elapsed().as_secs_f64() * 1e3 / steps as f64;
        let c = dev.take_counts();
        // The final loss, from the trained weights brought back to the CPU.
        let trained = MlpStack {
            blocks: weights
                .iter()
                .map(|w| [0, 1, 2, 3].map(|i| dev.download(&w[i])))
                .collect(),
        };
        (ms, mse(&trained.forward_cpu(&x), &y), c.ops / steps as u64)
    };
    let (g_ms, g_loss, ops) = gpu(false);
    let (b_ms, b_loss, _) = gpu(true);

    println!();
    println!("| how | ms a step | vs CPU | loss after {steps} steps |");
    println!("|---|---|---|---|");
    println!("| CPU autograd (lesson 4) | {cpu_ms:.2} | 1.00x | {cpu_loss_end:.6} |");
    println!(
        "| lesson 13: CPU autograd, matmuls on the GPU | {l13_ms:.2} | {:.2}x | {l13_loss:.6} |",
        cpu_ms / l13_ms
    );
    println!(
        "| all on the GPU, one command buffer a step | {g_ms:.2} | {:.2}x | {g_loss:.6} |",
        cpu_ms / g_ms
    );
    println!(
        "| the same, lesson 18's matmul kernel | {b_ms:.2} | {:.2}x | {b_loss:.6} |",
        cpu_ms / b_ms
    );
    println!("\n{ops} kernels a step");
}
