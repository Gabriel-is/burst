//! Snapshot, restore and branch, end to end.
//!
//! ```text
//! cargo run --release --example snapshot
//! cargo run --release --example snapshot -- 30 6   # 30 steps, 6 branches
//! ```
//!
//! Three things, in order:
//! 1. **Resume.** Train, snapshot halfway, carry on, go back, carry on again — and show the
//!    result is bit-identical to never having stopped.
//! 2. **Branch.** From one origin, run several continuations that differ in exactly one dial,
//!    and show each one started from the same place.
//! 3. **Read it back.** Write the snapshot to a file and have it describe itself.

use burst::determinism::Digest;
use burst::gpt::{Config, Gpt};
use burst::optim::{AdamW, Optimizer};
use burst::rng::Rng;
use burst::snapshot::{Snapshot, Snapshotable};

const CFG: Config = Config {
    vocab: 23,
    ctx: 32,
    width: 64,
    layers: 2,
    heads: 4,
    tied: true,
};

struct Run {
    model: Gpt,
    opt: AdamW,
    ids: Vec<usize>,
    targets: Vec<usize>,
    batch: usize,
    len: usize,
}

impl Run {
    fn new(seed: u64) -> Run {
        let mut rng = Rng::new(seed);
        let mut model = Gpt::new(CFG, &mut rng);
        model.set_dropout(0.1, seed ^ 0x5eed);
        let opt = AdamW::new(model.parameters(), 0.003);
        let (batch, len) = (8, 32);
        let n = batch * len;
        let ids = (0..n).map(|_| (rng.next_u64() % 23) as usize).collect();
        let targets = (0..n).map(|_| (rng.next_u64() % 23) as usize).collect();
        Run {
            model,
            opt,
            ids,
            targets,
            batch,
            len,
        }
    }

    fn steps(&mut self, n: usize) -> f32 {
        let mut last = f32::NAN;
        for _ in 0..n {
            let loss = self.model.loss(&self.ids, &self.targets, self.batch, self.len);
            self.opt.zero_grad();
            loss.backward();
            self.opt.step();
            last = loss.value().item();
        }
        last
    }

    fn digest(&self) -> Digest {
        self.snapshot().digest()
    }
}

impl Snapshotable for Run {
    fn snapshot_into(&self, into: &mut Snapshot, prefix: &str) {
        let under = |n: &str| {
            if prefix.is_empty() {
                n.to_string()
            } else {
                format!("{prefix}.{n}")
            }
        };
        into.meta("app", "burst examples/snapshot")
            .meta("step", self.opt.t().to_string())
            .meta("git", burst::trace::git_commit());
        self.model.snapshot_into(into, &under("model"));
        self.opt.snapshot_into(into, &under("opt"));
    }

    fn restore_from(&mut self, from: &Snapshot, prefix: &str) -> Result<(), burst::snapshot::Error> {
        let under = |n: &str| {
            if prefix.is_empty() {
                n.to_string()
            } else {
                format!("{prefix}.{n}")
            }
        };
        self.model.restore_from(from, &under("model"))?;
        self.opt.restore_from(from, &under("opt"))
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let steps: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(20);
    let branches: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(4);
    let half = steps / 2;

    println!(
        "A 2-layer 64-wide GPT, {} parameters, {steps} steps.\n",
        Run::new(1).model.parameter_count()
    );

    // ---------- 1. resume ----------
    println!("1. Stopping and resuming");
    let straight = {
        let mut r = Run::new(1);
        let loss = r.steps(steps);
        println!(
            "   {steps} steps straight through:        loss {loss:.6}, state {}",
            r.digest()
        );
        r.digest()
    };

    let mut r = Run::new(1);
    r.steps(half);
    let origin = r.snapshot();
    println!("   snapshot taken at step {half}:            state {}", origin.digest());
    r.steps(half);
    println!("   wandered on {half} more steps:            state {}", r.digest());
    r.restore(&origin).expect("restores");
    println!("   restored:                             state {}", r.digest());
    let loss = r.steps(steps - half);
    println!(
        "   then {} more steps:                   loss {loss:.6}, state {}",
        steps - half,
        r.digest()
    );
    println!();
    if r.digest() == straight {
        println!("   Identical, bit for bit. Stopping cost nothing.\n");
    } else {
        println!("   DIFFERENT. Something in the state is not being saved.\n");
        std::process::exit(1);
    }

    // ---------- 2. branch ----------
    println!("2. {branches} branches from one origin, one dial changed");
    println!("   (the learning rate, which is the easiest dial to see move)\n");
    println!(
        "   | branch | learning rate | state at the start | loss after {} steps |",
        steps - half
    );
    println!("   |---|---|---|---|");
    let results = origin
        .branches(&mut r, branches, |i, run| {
            let at_start = run.digest();
            let lr = 0.001 * (i + 1) as f32;
            run.opt.lr = lr;
            let loss = run.steps(steps - half);
            (lr, at_start, loss)
        })
        .expect("every branch restores");

    for (i, (lr, at_start, loss)) in results.iter().enumerate() {
        println!("   | {i} | {lr:.4} | {at_start} | {loss:.6} |");
    }
    println!();
    let all_same_origin = results.iter().all(|(_, d, _)| *d == origin.digest());
    println!(
        "   Every branch started from {}: {}",
        origin.digest(),
        if all_same_origin { "yes" } else { "NO" }
    );
    // Count distinct values, not adjacent changes: [a, b, a] is two outcomes, not three.
    let mut losses: Vec<u32> = results.iter().map(|(_, _, l)| l.to_bits()).collect();
    losses.sort_unstable();
    losses.dedup();
    let distinct = losses.len();
    println!("   Distinct outcomes: {distinct} of {branches}. The dial did something.");
    if !all_same_origin {
        std::process::exit(1);
    }
    println!();

    // ---------- 3. read it back ----------
    println!("3. On disk");
    // The PID in the name, as tests/snapshot.rs does, so two runs at once do not clash. That is
    // all it is for: a PID is a small guessable space and create_dir_all will follow a planted
    // symlink, so this is not protection against anything on a shared machine.
    let dir = std::env::temp_dir().join(format!("burst-snapshot-example-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let path = dir.join("origin.burst");
    origin.save(&path).expect("writes");
    let bytes = std::fs::metadata(&path).expect("stat").len();
    println!("   wrote {} ({bytes} bytes)\n", path.display());

    let loaded = Snapshot::load(&path).expect("reads").expect("is a snapshot");
    let text = loaded.describe();
    // The whole thing is long (one entry per parameter, four times over); show the shape of it.
    let lines: Vec<&str> = text.lines().collect();
    for line in lines.iter().take(14) {
        println!("   {line}");
    }
    println!("   ... and {} more entries", lines.len().saturating_sub(14));
    println!();
    println!("   Digest after the round trip: {}", loaded.digest());
    if loaded.digest() == origin.digest() {
        println!("   Same as before it was written.");
    } else {
        println!("   DIFFERENT after a round trip through the disk.");
        std::process::exit(1);
    }
    std::fs::remove_dir_all(&dir).ok();
}
