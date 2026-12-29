//! The determinism audit: run every check and print what was measured.
//!
//! ```text
//! cargo run --release --example determinism
//! cargo run --release --example determinism -- 30   # 30 timing reps instead of 10
//! ```
//!
//! Exits non-zero if any check that had to be bit-identical was not, so CI can run it.

use burst::determinism::audit;

fn main() {
    let reps: usize = std::env::args().nth(1).and_then(|a| a.parse().ok()).unwrap_or(10);

    println!("burst determinism audit");
    println!("cores available: {}", std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1));
    match burst::device::gpu_available() {
        Ok(()) => println!("GPU: Metal, available"),
        Err(why) => println!("GPU: none ({why})"),
    }
    println!();

    let report = audit::run(reps);
    print!("{}", report.to_markdown());
    println!();

    if let Some(cost) = report.cost {
        println!("Cost of deterministic mode, best of {reps} runs of one forward+backward");
        println!("of a 2-layer 32-wide GPT on 8 x 16 tokens:");
        println!();
        println!("| mode | seconds | x ordinary |");
        println!("|---|---|---|");
        println!("| ordinary | {:.6} | 1.000 |", cost.off);
        println!("| deterministic | {:.6} | {:.3} |", cost.on, cost.ratio());
        println!("| ordinary, measured again (the control) | {:.6} | {:.3} |", cost.off_again, cost.noise_ratio());
        println!();
        println!(
            "Deterministic mode measured {:.3}x the ordinary time. Changing nothing at all and\n\
             measuring again gave {:.3}x, so the run-to-run noise on this machine is about {:.1}%.",
            cost.ratio(),
            cost.noise_ratio(),
            (cost.noise_ratio() - 1.0).abs() * 100.0
        );
        if cost.within_noise() {
            println!("The difference is inside that noise, so what was measured is: no cost, to the");
            println!("precision this measurement has. Not 'no cost' full stop.");
        } else {
            println!("The difference is OUTSIDE that noise: deterministic mode really is costing");
            println!("{:.1}% here, and that wants explaining.", (cost.ratio() - 1.0) * 100.0);
        }
        println!(
            "The reason there is nothing to pay: burst's kernels already accumulate in a fixed\n\
             order, so the mode adds no arithmetic. It only pins the thread count and refuses the\n\
             two things that would diverge silently (a size-dependent device choice, and a failed\n\
             GPU call answered by the CPU)."
        );
    }

    println!();
    if report.sound() {
        println!("Every check that had to be bit-identical was.");
    } else {
        println!("FAILED: a check that had to be bit-identical was not.");
        for c in report.checks.iter().filter(|c| !c.passed()) {
            println!("  - {}: largest difference {:?}", c.name, c.divergence);
        }
        std::process::exit(1);
    }
}
