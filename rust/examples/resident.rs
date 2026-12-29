//! Lesson 17: one forward pass of a residual MLP stack, four ways.
//! `cargo run --release --example resident -- [width] [rows] [layers] [reps]`
//! (defaults 128 256 4 50).

use std::time::Instant;

use burst::compare::rel_error;
use burst::device;
use burst::resident::{forward_resident, Device, MlpStack};
use burst::rng::Rng;
use burst::Tensor;

fn ms(f: &mut dyn FnMut(), reps: usize) -> f64 {
    for _ in 0..3 {
        f(); // warm up: first calls compile pipelines, page memory in, wake the GPU
    }
    let t = Instant::now();
    for _ in 0..reps {
        f();
    }
    t.elapsed().as_secs_f64() * 1e3 / reps as f64
}

fn main() {
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .map(|a| a.parse().expect("numbers only"))
        .collect();
    let arg = |i: usize, d: usize| args.get(i).copied().unwrap_or(d);
    let (width, rows, layers, reps) = (arg(0, 128), arg(1, 256), arg(2, 4), arg(3, 50));
    let dev = match Device::new() {
        Ok(d) => d,
        Err(e) => return println!("no GPU: {e}"),
    };
    let mut rng = Rng::new(17);
    let model = MlpStack::new(width, layers, &mut rng);
    let x = Tensor::rand(&[rows, width], -1.0, 1.0, &mut rng);
    let flops = 2.0 * 2.0 * (rows * width * 4 * width * layers) as f64; // 2 matmuls a block, 2 flops a multiply-add
    println!(
        "width {width}, rows {rows}, {layers} blocks: {:.1} million multiply-adds a pass, {reps} passes each",
        flops / 2e6
    );

    let want = model.forward_cpu(&x);
    let mut cpu_out = Tensor::zeros(&[1]);
    let cpu = ms(&mut || cpu_out = model.forward_cpu(&x), reps);

    let mut l13_out = Tensor::zeros(&[1]);
    let l13 = {
        let _gpu = device::use_gpu(0).expect("GPU");
        device::set_buffer_pool(true);
        ms(&mut || l13_out = model.forward_cpu(&x), reps)
    };

    let weights = model.upload(&dev);
    let run = |queued: bool| {
        dev.set_queued(queued);
        let mut out = Tensor::zeros(&[1]);
        let t = ms(
            &mut || out = dev.download(&forward_resident(&dev, &weights, &dev.upload(&x))),
            reps,
        );
        let _ = dev.take_counts();
        dev.download(&forward_resident(&dev, &weights, &dev.upload(&x)));
        (t, out, dev.take_counts())
    };
    let (eager, eager_out, ec) = run(false);
    let (queued, queued_out, qc) = run(true);
    dev.set_blocked_matmul(true); // lesson 18's faster kernel
    let (blocked, blocked_out, bc) = run(true);
    let want = want.to_vec();
    let truth: Vec<f64> = want.iter().map(|&v| v as f64).collect();

    println!();
    println!(
        "| how | ms a pass | vs CPU | GFLOP/s | command buffers a pass | CPU waiting, ms a pass | gap to CPU answer |"
    );
    println!("|---|---|---|---|---|---|---|");
    let row = |name: &str, t: f64, out: &Tensor, cb: String, wait: String| {
        println!(
            "| {name} | {t:.3} | {:.2}x | {:.1} | {cb} | {wait} | {:.1e} |",
            cpu / t,
            flops / t / 1e6,
            rel_error(&out.to_vec(), &truth)
        );
    };
    row("CPU (lesson 7 kernel)", cpu, &cpu_out, "-".into(), "-".into());
    row(
        "lesson 13: matmuls to the GPU and back",
        l13,
        &l13_out,
        format!("{}", 2 * layers),
        "-".into(),
    );
    row(
        "resident, wait after every op",
        eager,
        &eager_out,
        format!("{}", ec.command_buffers),
        format!("{:.3}", ec.waiting * 1e3),
    );
    row(
        "resident, queued",
        queued,
        &queued_out,
        format!("{}", qc.command_buffers),
        format!("{:.3}", qc.waiting * 1e3),
    );
    row(
        "resident, queued, lesson 18 kernel",
        blocked,
        &blocked_out,
        format!("{}", bc.command_buffers),
        format!("{:.3}", bc.waiting * 1e3),
    );
    println!(
        "\nops a pass: {} kernels; uploads {} and downloads {} a pass",
        qc.ops, qc.uploads, qc.downloads
    );
}
