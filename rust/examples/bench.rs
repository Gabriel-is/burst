//! Lesson 7: how much each speed idea buys. Run: cargo run --release --example bench

use burst::kernels::{matmul, matmul_naive};
use burst::rng::Rng;
use std::time::Instant;

fn gflops(m: usize, k: usize, n: usize, secs: f64) -> f64 {
    2.0 * (m * k * n) as f64 / secs / 1e9 // one multiply + one add per step
}

fn time(f: impl Fn() -> Vec<f32>, reps: usize) -> (f64, Vec<f32>) {
    let out = f();
    let start = Instant::now();
    for _ in 0..reps {
        std::hint::black_box(f());
    }
    (start.elapsed().as_secs_f64() / reps as f64, out)
}

fn main() {
    let mut rng = Rng::new(0);
    for &s in &[128usize, 512, 1024] {
        let a: Vec<f32> = (0..s * s).map(|_| rng.range(-1.0, 1.0) as f32).collect();
        let b: Vec<f32> = (0..s * s).map(|_| rng.range(-1.0, 1.0) as f32).collect();
        let reps = if s >= 1024 { 2 } else { 5 };
        let (t_naive, c1) = time(|| matmul_naive(&a, &b, s, s, s), reps);
        let (t_fast, c2) = time(|| matmul(&a, &b, s, s, s), reps);
        let worst = c1.iter().zip(&c2).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        println!(
            "{s:>5}³  naive {:7.2} GFLOP/s   fast {:7.2} GFLOP/s   {:5.1}x faster   (largest difference {worst:.1e})",
            gflops(s, s, s, t_naive),
            gflops(s, s, s, t_fast),
            t_naive / t_fast
        );
    }
}
