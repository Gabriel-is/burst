//! Lesson 7: how much each speed idea buys. Run: cargo run --release --example bench

use burst::kernels::{matmul, matmul_naive};
use burst::rng::Rng;
use std::time::Instant;

fn gflops(s: usize, secs: f64) -> f64 {
    2.0 * (s * s * s) as f64 / secs / 1e9 // one multiply + one add per step
}

fn time(f: impl Fn() -> Vec<f32>, reps: usize) -> (f64, Vec<f32>) {
    let out = f(); // warm up (and keep one result to compare)
    let start = Instant::now();
    for _ in 0..reps {
        std::hint::black_box(f());
    }
    (start.elapsed().as_secs_f64() / reps as f64, out)
}

fn main() {
    #[cfg(target_os = "macos")]
    let gpu = burst::metal::Gpu::new()
        .map_err(|e| println!("no GPU column: {e}"))
        .ok();
    #[cfg(target_os = "macos")]
    if let Some(g) = &gpu {
        println!("GPU: {}", g.name());
    }
    let mut rng = Rng::new(0);
    println!(
        "{:>6}  {:>12}  {:>12}  {:>12}",
        "size", "lesson 1", "CPU kernel", "GPU (Metal)"
    );
    for &s in &[128usize, 512, 1024, 2048] {
        let a: Vec<f32> = (0..s * s).map(|_| rng.range(-1.0, 1.0) as f32).collect();
        let b: Vec<f32> = (0..s * s).map(|_| rng.range(-1.0, 1.0) as f32).collect();
        let reps = if s >= 1024 { 2 } else { 5 };
        let naive = if s <= 1024 {
            format!("{:7.1} GF/s", gflops(s, time(|| matmul_naive(&a, &b, s, s, s), reps).0))
        } else {
            "(too slow)".into()
        };
        let (t_cpu, cpu_out) = time(|| matmul(&a, &b, s, s, s), reps);
        #[allow(unused_mut)]
        let mut gpu_col = String::from("-");
        #[cfg(target_os = "macos")]
        if let Some(g) = &gpu {
            let (t, out) = time(|| g.matmul(&a, &b, s, s, s), reps * 2);
            let worst = out
                .iter()
                .zip(&cpu_out)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            gpu_col = format!("{:7.1} GF/s  (largest difference from CPU {worst:.0e})", gflops(s, t));
        }
        println!("{:>5}²  {naive:>12}  {:7.1} GF/s  {gpu_col}", s, gflops(s, t_cpu));
    }
}
