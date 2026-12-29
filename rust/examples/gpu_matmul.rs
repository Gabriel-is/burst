//! Lesson 18: lesson 7b's GPU matmul kernel against the 4 × 4-per-thread one, square sizes.
//! `cargo run --release --example gpu_matmul`

use std::time::Instant;

use burst::resident::Device;
use burst::rng::Rng;
use burst::Tensor;

fn main() {
    let dev = match Device::new() {
        Ok(d) => d,
        Err(e) => return println!("no GPU: {e}"),
    };
    dev.set_queued(true);
    println!(
        "| size | CPU (lesson 7), GFLOP/s | GPU, lesson 7b kernel | GPU, 4 × 4 per thread | speed-up | same bits |"
    );
    println!("|---|---|---|---|---|---|");
    let mut rng = Rng::new(18);
    for n in [256usize, 512, 1024, 2048, 4096] {
        let (x, w) = (
            Tensor::rand(&[n, n], -1.0, 1.0, &mut rng),
            Tensor::rand(&[n, n], -1.0, 1.0, &mut rng),
        );
        let flop = 2.0 * (n * n * n) as f64;
        // Enough calls for about 0.3 s of GPU work at 1 TFLOP/s.
        let reps = ((3e11 / flop) as usize).clamp(3, 200);
        let cpu = if n <= 2048 {
            let t = Instant::now();
            let cpu_reps = (reps / 10).max(1);
            for _ in 0..cpu_reps {
                std::hint::black_box(x.matmul(&w.t()));
            }
            format!("{:.0}", flop * cpu_reps as f64 / t.elapsed().as_secs_f64() / 1e9)
        } else {
            "-".into()
        };
        let (gx, gw) = (dev.upload(&x), dev.upload(&w));
        let rate = |blocked: bool| {
            dev.set_blocked_matmul(blocked);
            dev.download(&dev.matmul_t(&gx, &gw)); // warm up
            let t = Instant::now();
            let outs: Vec<_> = (0..reps).map(|_| dev.matmul_t(&gx, &gw)).collect();
            let last = dev.download(outs.last().unwrap()); // runs them all, then waits once
            (flop * reps as f64 / t.elapsed().as_secs_f64() / 1e9, last)
        };
        let (simple, a) = rate(false);
        let (blocked, b) = rate(true);
        let same = a
            .to_vec()
            .iter()
            .zip(b.to_vec())
            .all(|(p, q)| p.to_bits() == q.to_bits());
        println!(
            "| {n} | {cpu} | {simple:.0} | {blocked:.0} | {:.2}x | {} |",
            blocked / simple,
            if same { "yes" } else { "NO" }
        );
    }
}
