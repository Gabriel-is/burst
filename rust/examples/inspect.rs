//! Looking at a model: stats, histograms, a snapshot diff and a chart.
//!
//! ```text
//! cargo run --release --example inspect
//! cargo run --release --example inspect -- 30    # 30 training steps instead of 15
//! ```
//!
//! Everything here is text except the last section, which writes an SVG. The order is deliberate:
//! a number you can paste into a commit message or an assertion is worth more than a picture you
//! have to be looking at, so the picture comes last and is the only part that needs a viewer.
//!
//! Five things:
//! 1. **Stats per tap** — the first thing to look at, and the one that says whether anything has
//!    stopped being a number.
//! 2. **A histogram** of one tap, because a distribution going flat or bimodal is invisible in a
//!    mean.
//! 3. **A snapshot diff** between two branches of the same origin: which parameters a
//!    continuation actually touched, and by how much.
//! 4. **A sparkline** of the loss, which is the smallest useful chart there is.
//! 5. **An SVG**, written to a file, for the cases where a shape matters more than a number.

use burst::gpt::{Config, Gpt};
use burst::hooks;
use burst::inspect::{self, Stats};
use burst::optim::{AdamW, Optimizer};
use burst::rng::Rng;
use burst::snapshot::{Snapshot, Snapshotable};
use burst::tensor::Tensor;

const CFG: Config = Config {
    vocab: 23,
    ctx: 32,
    width: 64,
    layers: 3,
    heads: 4,
    tied: true,
};

struct Run {
    model: Gpt,
    opt: AdamW,
    ids: Vec<usize>,
    targets: Vec<usize>,
}

impl Run {
    fn new(seed: u64) -> Run {
        let mut rng = Rng::new(seed);
        let model = Gpt::new(CFG, &mut rng);
        let opt = AdamW::new(model.parameters(), 0.003);
        let n = 8 * 32;
        let ids = (0..n).map(|_| (rng.next_u64() % 23) as usize).collect();
        let targets = (0..n).map(|_| (rng.next_u64() % 23) as usize).collect();
        Run {
            model,
            opt,
            ids,
            targets,
        }
    }

    fn step(&mut self) -> f32 {
        let loss = self.model.loss(&self.ids, &self.targets, 8, 32);
        self.opt.zero_grad();
        loss.backward();
        self.opt.step();
        loss.value().item()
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
    let steps: usize = std::env::args()
        .nth(1)
        .and_then(|a| a.parse().ok())
        .unwrap_or(15)
        .max(2);
    hooks::clear();
    let mut run = Run::new(1);
    println!(
        "A {}-layer {}-wide GPT, {} parameters.\n",
        CFG.layers,
        CFG.width,
        run.model.parameter_count()
    );

    // ---------- 1. stats per tap ----------
    println!("1. Every tap, after {steps} training steps");
    println!("   The NaN and infinity counts come first on a line when they are not zero, because");
    println!("   a NaN in a gradient is the commonest way a run quietly stops meaning anything.\n");
    let losses: Vec<f32> = (0..steps).map(|_| run.step()).collect();

    let (_h, log) = hooks::record("*");
    run.model.loss(&run.ids, &run.targets, 8, 32);
    let frames: Vec<(String, Tensor)> = log.borrow().clone();
    drop(_h);
    hooks::clear();

    println!("   | tap | shape | summary |");
    println!("   |---|---|---|");
    for (name, t) in &frames {
        let st = Stats::of_tensor(t);
        let flag = if st.suspicious() { "  <-- SUSPICIOUS" } else { "" };
        println!("   | {name} | {:?} | {}{flag} |", t.shape(), st.line());
    }
    println!();

    // ---------- 2. a histogram ----------
    let (name, resid) = frames
        .iter()
        .find(|(n, _)| n == "block.2.out")
        .map(|(n, t)| (n.clone(), t.clone()))
        .expect("block.2.out is a tap");
    println!("2. The distribution at {name}, 12 buckets");
    println!("   A mean cannot tell you whether this is one hump or two.\n");
    let h = inspect::histogram(&resid.to_vec(), 12, None);
    for line in h.to_text(48).lines() {
        println!("   {line}");
    }
    println!();

    // ---------- 3. a snapshot diff between two branches ----------
    println!("3. Two branches from one origin: what each continuation actually moved");
    let origin = run.snapshot();
    let branch = |lr: f32, run: &mut Run| {
        run.restore(&origin).expect("restores");
        run.opt.lr = lr;
        for _ in 0..5 {
            run.step();
        }
        run.snapshot()
    };
    let gentle = branch(0.0005, &mut run);
    let brisk = branch(0.005, &mut run);

    // `.only("model.param")`, because the unfiltered diff is dominated by optimizer state: AdamW
    // keeps two tensors per parameter, so `opt.m.*` and `opt.v.*` both outnumber the weights and
    // move further than they do, and the question you actually asked gets buried. Writing this
    // example is what made that obvious.
    println!("\n   Origin against the gentle branch (lr 0.0005), five steps, model parameters only:\n");
    for line in inspect::diff(&origin, &gentle).only("model.param").to_text(5).lines() {
        println!("   {line}");
    }
    println!("\n   The gentle branch against the brisk one (lr 0.005), same origin, same steps:\n");
    for line in inspect::diff(&gentle, &brisk).only("model.param").to_text(5).lines() {
        println!("   {line}");
    }

    println!("\n   And the whole diff, unfiltered, to show what the filter is for:\n");
    let whole = inspect::diff(&origin, &brisk);
    println!("   {}", whole.to_text(3).lines().next().unwrap_or(""));
    println!(
        "   of which {} are model parameters — the rest is AdamW's m and v.",
        whole.only("model.param").changed.len()
    );
    println!("\n   Scalars that moved are reported as changes with their before and after, not as");
    println!("   'could not be compared', which is what an earlier version of this module said:\n");
    for line in whole
        .to_text(0)
        .lines()
        .filter(|l| l.contains("| opt.") || l.contains("| scalar |"))
    {
        println!("   {line}");
    }
    println!("\n   Both branches touched the same entries — they ran the same code — but the brisk");
    println!("   one moved them further. That is the view you want after a dial experiment: not");
    println!("   'did the loss change' but 'which parameters did this actually reach'.\n");

    // ---------- 4. a sparkline ----------
    println!("4. The loss over {steps} steps, in one line");
    println!("   {}", inspect::sparkline(&losses));
    println!("   {:.4} down to {:.4}", losses[0], losses[losses.len() - 1]);
    println!();
    println!("   A non-finite point shows as `?` rather than being interpolated away, which is the");
    println!("   whole reason not to use a plotting library that tidies them up for you:");
    let with_a_hole = [1.0f32, 0.8, f32::NAN, 0.5, 0.4];
    println!("   {}  <- {:?}", inspect::sparkline(&with_a_hole), with_a_hole);
    println!();

    // ---------- 5. an SVG ----------
    println!("5. The same loss curve as a file");
    // create_dir (not create_dir_all) so this fails rather than adopting a directory that is
    // already there: the old path was temp_dir()/burst-inspect-<pid>, which is guessable, and on a
    // shared host a pre-planted symlink would have redirected these writes. The protection is
    // create_dir refusing to follow an existing path -- the counter only resolves collisions and
    // adds no unpredictability, since burst-inspect-<pid>-0 is just as derivable. An earlier
    // version of this comment claimed otherwise.
    let mut dir = std::env::temp_dir().join(format!("burst-inspect-{}", std::process::id()));
    for attempt in 0.. {
        match std::fs::create_dir(&dir) {
            Ok(()) => break,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && attempt < 64 => {
                dir = std::env::temp_dir().join(format!("burst-inspect-{}-{attempt}", std::process::id()));
            }
            Err(e) => panic!("could not make a scratch directory at {}: {e}", dir.display()),
        }
    }
    let path = dir.join("loss.svg");
    let gentle_losses: Vec<f32> = losses.iter().map(|l| l * 0.9).collect();
    let svg = inspect::line_svg(
        &[("loss", &losses), ("loss x 0.9", &gentle_losses)],
        720,
        260,
        &format!("burst: loss over {steps} steps"),
    );
    std::fs::write(&path, &svg).expect("writes");
    println!("   wrote {} ({} bytes)", path.display(), svg.len());
    println!("   No dependency: SVG is a text format, so this is format! and nothing else.");
    println!("   The path breaks at a non-finite point, so a gap in the data is a gap in the line");
    println!("   rather than a straight segment across it.");

    // Leave it behind only if someone wants to look; say so either way.
    println!("\n   Removing it again. Pass a path of your own if you want to keep one.");
    // Say so rather than leaving it behind silently: `.ok()` here meant a failed cleanup looked
    // exactly like a successful one.
    if let Err(e) = std::fs::remove_dir_all(&dir) {
        eprintln!("note: could not remove {}: {e}", dir.display());
    }
}
