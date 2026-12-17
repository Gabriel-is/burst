//! Lesson 12: low precision. Weights stored in bf16 vs an f32 master copy, and fp16 gradient
//! underflow vs loss scaling, both on lesson 4's spiral.
//! Run: cargo run --release --example precision

use burst::precision::{spiral_amp_run, spiral_storage_run, Scaling, Storage};

fn main() {
    println!("(a) where the weights are stored: 2-32-32-3 spiral net, AdamW, 300 points");
    println!("| learning rate | steps | storage | final loss | accuracy | updates that vanished |");
    println!("|---|---|---|---|---|---|");
    for (lr, steps) in [(1e-2f32, 500), (1e-3, 3000), (1e-4, 3000)] {
        for storage in [Storage::F32, Storage::Bf16, Storage::Bf16Master] {
            let t = std::time::Instant::now();
            let r = spiral_storage_run(storage, lr, steps, 42);
            println!(
                "| {lr} | {steps} | {storage:?} | {:.4} | {:.1}% | {:.1}% |   ({:.1?})",
                r.loss,
                100.0 * r.accuracy,
                100.0 * r.vanished,
                t.elapsed()
            );
        }
    }

    println!("\n(b) fp16 gradients: same net, AdamW lr 1e-2, f32 master weights, forward and backward in fp16");
    println!("| loss weight (as if a batch of) | run | final loss | accuracy | gradient numbers flushed to 0 | skipped steps | final scale |");
    println!("|---|---|---|---|---|---|---|");
    for weight in [1.0f32, 3e-4, 3e-5, 3e-6] {
        let runs: [(&str, bool, Scaling); 4] = [
            ("f32", false, Scaling::None),
            ("fp16, no scaling", true, Scaling::None),
            ("fp16, loss x 1024", true, Scaling::Static(1024.0)),
            ("fp16, dynamic scaling", true, Scaling::Dynamic { growth_interval: 200 }),
        ];
        for (name, fp16, scaling) in runs {
            let t = std::time::Instant::now();
            let r = spiral_amp_run(fp16, scaling, weight, 1e-2, 1000, 42);
            println!(
                "| {weight:e} (as if {:.0} points) | {name} | {:.4} | {:.1}% | {:.1}% | {} | {} |   ({:.1?})",
                300.0 / weight,
                r.loss,
                100.0 * r.accuracy,
                100.0 * r.flushed,
                r.skipped,
                r.final_scale,
                t.elapsed()
            );
        }
    }
}
