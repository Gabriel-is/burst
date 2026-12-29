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
    println!(
        "cores available: {}",
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
    );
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
        println!(
            "| ordinary, measured again (the control) | {:.6} | {:.3} |",
            cost.off_again,
            cost.control_ratio()
        );
        println!();
        println!(
            "Noise floor: the slowest and fastest of the {} ordinary-mode runs differ by {:.1}%.",
            reps * 2,
            cost.off_spread * 100.0
        );
        println!("{}", cost.verdict());
        if !cost.measured_a_cost() {
            println!(
                "There is nothing to pay because burst's kernels already accumulate in a fixed\n\
                 order, so the mode adds no arithmetic: it pins the thread count and refuses the\n\
                 two things that would diverge silently (a size-dependent device choice, and a\n\
                 failed GPU call answered by the CPU)."
            );
        }
    }

    println!();
    let skipped = report.skipped_exact();
    if !skipped.is_empty() {
        println!("{} check(s) that must be exact could not run here:", skipped.len());
        for (name, why) in &skipped {
            println!("  - {name}: {why}");
        }
        println!(
            "Those are unknown, not passed. {} of them did run.",
            report.exact_that_ran()
        );
        println!();
    }
    if report.sound() {
        if skipped.is_empty() {
            println!("Every check that had to be bit-identical was.");
        } else {
            println!("Every check that could run and had to be bit-identical was.");
        }
    } else {
        println!("FAILED: a check that had to be bit-identical was not.");
        for c in report.checks.iter().filter(|c| !c.passed()) {
            println!("  - {}: largest difference {:?}", c.name, c.divergence);
        }
        std::process::exit(1);
    }
}
