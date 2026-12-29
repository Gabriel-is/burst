//! Lesson 13: the grokking model's training step, CPU vs GPU, and where the time goes.
//! Run: cargo run --release --example gpu_train -- [width] [steps] [repeats]
//! Defaults: width 128 (the lesson 6 model), 8 timed steps per run, 3 runs of each mode,
//! taken in turns (CPU, GPU, GPU + pool, ..., CPU, ...) so a busy spell on the machine hits
//! every mode. Each step is forward + backward + AdamW, timed alone; the median is reported.

use burst::device::{self, take_stats, use_gpu, Stats};
use burst::grok::{world, Tiny};
use burst::optim::{AdamW, Optimizer};
use burst::profile;
use burst::rng::Rng;
use std::time::Instant;

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Cpu,
    Gpu,
    GpuPool,
    GpuPoolDirect,
}

impl Mode {
    fn label(self) -> &'static str {
        match self {
            Mode::Cpu => "CPU",
            Mode::Gpu => "GPU, new buffers each matmul",
            Mode::GpuPool => "GPU, buffers reused (pool)",
            Mode::GpuPoolDirect => "GPU, pool + reads transposes",
        }
    }
}

#[derive(Default)]
struct Totals {
    step_times: Vec<f64>,
    steps: usize,
    groups: Vec<(&'static str, f64)>,
    ops: Vec<(&'static str, f64, f64)>,
    optimizer: f64,
    stats: Stats,
    last_loss: f32,
}

fn group(name: &str) -> &'static str {
    match name {
        "matmul" | "bmm" => "matmul + bmm",
        "softmax" | "cross_entropy" => "softmax + cross-entropy",
        "add" | "sub" | "mul" | "div" | "scale" | "relu" | "tanh" | "exp" | "log" | "powf" => {
            "element-wise (add, mul, relu...)"
        }
        "reshape" | "transpose" | "permute" | "narrow" => "reshape, permute, narrow",
        "index_rows" | "scatter_rows" => "embedding lookup",
        "sum" | "sum_dim" => "sums",
        "(adding gradients)" => "adding gradients (backward)",
        _ => "graph walk and the rest (backward)",
    }
}

fn add_stats(t: &mut Stats, s: &Stats) {
    t.calls += s.calls;
    t.gpu_calls += s.gpu_calls;
    t.work += s.work;
    t.total += s.total;
    t.gather += s.gather;
    t.cpu += s.cpu;
    t.gpu += s.gpu;
    t.gpu_copy_in += s.gpu_copy_in;
    t.gpu_run += s.gpu_run;
    t.gpu_kernel += s.gpu_kernel;
    t.gpu_copy_out += s.gpu_copy_out;
}

fn run(mode: Mode, width: usize, steps: usize, out: &mut Totals) {
    let p = 97;
    let w = world(p, true, 0.5, 0);
    let model = Tiny::new(p, width, 4, &mut Rng::new(0));
    let mut opt = AdamW::new(model.parameters(), 1e-3);
    opt.weight_decay = 1.0;
    opt.betas = (0.9, 0.98);
    let _on = match mode {
        Mode::Cpu => None,
        _ => Some(use_gpu(0).expect("GPU")),
    };
    device::set_buffer_pool(matches!(mode, Mode::GpuPool | Mode::GpuPoolDirect));
    device::set_direct_transposes(mode == Mode::GpuPoolDirect);

    let mut step = |timed: bool, out: &mut Totals| {
        let start = Instant::now();
        if timed {
            profile::start();
            take_stats();
        }
        let loss = model.forward(&w.train.0).cross_entropy(&w.train.1);
        opt.zero_grad();
        loss.backward();
        let rows = if timed { profile::stop() } else { vec![] };
        let clock = Instant::now();
        opt.step();
        let opt_time = clock.elapsed().as_secs_f64();
        let total = start.elapsed().as_secs_f64();
        if timed {
            out.step_times.push(total);
            out.steps += 1;
            out.optimizer += opt_time;
            for r in rows {
                match out.ops.iter_mut().find(|(n, _, _)| *n == r.name) {
                    Some(slot) => {
                        slot.1 += r.forward;
                        slot.2 += r.backward;
                    }
                    None => out.ops.push((r.name, r.forward, r.backward)),
                }
                let g = group(r.name);
                match out.groups.iter_mut().find(|(n, _)| *n == g) {
                    Some(slot) => slot.1 += r.forward + r.backward,
                    None => out.groups.push((g, r.forward + r.backward)),
                }
            }
            add_stats(&mut out.stats, &take_stats());
        }
        out.last_loss = loss.value().item();
    };
    for _ in 0..2 {
        step(false, out); // warm up: first calls make the GPU, the pool's buffers, caches
    }
    for _ in 0..steps {
        step(true, out);
    }
    device::set_buffer_pool(false);
    device::set_direct_transposes(true);
}

fn median(xs: &[f64]) -> f64 {
    let mut v = xs.to_vec();
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg = |i: usize, d: usize| args.get(i).and_then(|s| s.parse().ok()).unwrap_or(d);
    let (width, steps, repeats) = (arg(0, 128), arg(1, 8), arg(2, 3));

    let mut modes = vec![Mode::Cpu];
    match device::gpu_available() {
        Ok(()) => modes.extend([Mode::Gpu, Mode::GpuPool, Mode::GpuPoolDirect]),
        Err(e) => println!("CPU only: {e}"),
    }
    println!("grokking model, P 97, width {width}, 4 heads, 4,704 examples per step; {repeats} runs x {steps} timed steps per mode");
    let mut totals: Vec<Totals> = modes.iter().map(|_| Totals::default()).collect();
    for r in 0..repeats {
        for (m, t) in modes.iter().zip(totals.iter_mut()) {
            run(*m, width, steps, t);
            println!(
                "  run {} {:<30} median step {:7.1} ms so far",
                r + 1,
                m.label(),
                median(&t.step_times) * 1e3
            );
        }
    }

    let cpu_median = median(&totals[0].step_times);
    for (m, t) in modes.iter().zip(&totals) {
        let n = t.steps as f64;
        let ms = |x: f64| x / n * 1e3;
        let med = median(&t.step_times);
        let min = t.step_times.iter().cloned().fold(f64::INFINITY, f64::min);
        let max = t.step_times.iter().cloned().fold(0.0, f64::max);
        println!("\n== {} ==  step: median {:.1} ms (fastest {:.1}, slowest {:.1}), {:.2}x the CPU; loss after the last step {:.6}",
            m.label(), med * 1e3, min * 1e3, max * 1e3, cpu_median / med, t.last_loss);
        let mean_step: f64 = t.step_times.iter().sum::<f64>() / n;
        println!("  average step {:.1} ms, split up (ms per step):", mean_step * 1e3);
        let mut groups = t.groups.clone();
        groups.push(("optimizer (AdamW)", t.optimizer));
        groups.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut counted = 0.0;
        for (g, secs) in &groups {
            counted += secs;
            println!("    {:<36} {:7.1}  {:4.0}%", g, ms(*secs), secs / n / mean_step * 100.0);
            if *g == "matmul + bmm" {
                let s = &t.stats;
                println!(
                    "      {:<34} {:7.1}",
                    format!(
                        "{} calls, {:.1} GFLOP of arithmetic",
                        s.calls / t.steps as u64,
                        2.0 * s.work as f64 / n / 1e9
                    ),
                    ms(s.total)
                );
                println!("      {:<34} {:7.1}", "gather views into order", ms(s.gather));
                if s.cpu > 0.0 {
                    println!(
                        "      {:<34} {:7.1}  ({:.0} GFLOP/s)",
                        "CPU kernel",
                        ms(s.cpu),
                        2.0 * s.work as f64 / s.cpu / 1e9
                    );
                }
                if s.gpu > 0.0 {
                    println!("      {:<34} {:7.1}", "GPU: buffers + copy in", ms(s.gpu_copy_in));
                    println!("      {:<34} {:7.1}", "GPU: launch, run, wait", ms(s.gpu_run));
                    println!(
                        "      {:<34} {:7.1}  ({:.0} GFLOP/s while running)",
                        "   of which the kernel itself",
                        ms(s.gpu_kernel),
                        2.0 * s.work as f64 / s.gpu_kernel / 1e9
                    );
                    println!("      {:<34} {:7.1}", "GPU: copy out + free/return", ms(s.gpu_copy_out));
                }
            }
        }
        println!(
            "    {:<36} {:7.1}",
            "not inside any op (loss.item, setup)",
            ms(mean_step * n - counted)
        );
        let mut ops = t.ops.clone();
        ops.sort_by(|a, b| (b.1 + b.2).total_cmp(&(a.1 + a.2)));
        let top: Vec<String> = ops
            .iter()
            .take(8)
            .map(|(name, f, b)| format!("{name} {:.1}+{:.1}", ms(*f), ms(*b)))
            .collect();
        println!("  slowest ops, forward+backward ms: {}", top.join(", "));
    }
}
