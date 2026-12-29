//! A small benchmark harness: best-of-N with the spread reported beside it.
//!
//! Every number burst publishes has to be reproducible by the command printed next to it, and
//! a number with no spread beside it cannot be checked against anything. The determinism work
//! learned that the hard way: a 2.6% difference was reported as meaningful on a machine whose
//! run-to-run spread was 13.7%. So this harness reports both, always, and refuses to let a
//! caller print one without the other.
//!
//! **Best of N, not the mean.** The best run is the one least interfered with by other work on
//! the machine; a mean on a shared machine measures the machine's other jobs. The spread
//! (slowest over fastest) is what says whether a difference between two bests means anything.

use std::time::Instant;

/// One measurement: how long something took, and how much that varied.
#[derive(Clone, Copy, Debug)]
pub struct Measured {
    /// Seconds for the fastest run.
    pub best: f64,
    /// Seconds for the slowest run.
    pub worst: f64,
    /// How many timed runs were actually taken — at least the caller's `reps`, and more for a
    /// fast operation (see [`measure`]).
    pub reps: usize,
    /// How many runs it took for the timings to settle before measuring began. More than two
    /// means the thing being timed has real setup cost — a GPU path, typically.
    pub warmed: usize,
}

impl Measured {
    /// `(slowest - fastest) / fastest`. How much the machine moved while measuring nothing.
    pub fn spread(&self) -> f64 {
        if self.best <= 0.0 {
            return 0.0;
        }
        (self.worst - self.best) / self.best
    }

    pub fn ms(&self) -> f64 {
        self.best * 1000.0
    }

    /// Billions of floating-point operations a second, given how many this did.
    pub fn gflops(&self, flops: u64) -> f64 {
        flops as f64 / self.best / 1e9
    }

    /// Is `other` meaningfully slower than this? Only true when the difference is bigger than
    /// the noise in either measurement — so "x is faster than y" is a claim with a threshold
    /// behind it rather than two numbers that happened to differ.
    pub fn clearly_faster_than(&self, other: &Measured) -> bool {
        let band = self.spread().max(other.spread()).max(0.01);
        (other.best - self.best) / self.best > band
    }
}

/// Warm up until the timings settle, then stop. Returns how many runs it took.
///
/// One warm-up is not enough, and that is measured rather than assumed. Timing a GPU training
/// step one rep at a time gives 140 ms, 99 ms, then a steady 66-67 ms: the device pays for shader
/// compilation and buffer allocation across the first *two* runs. With a single warm-up, the
/// second of those lands inside the timed set, pushing `worst` to ~99 against a `best` of 66 — a
/// 50% spread made entirely of setup, with no run-to-run noise in it at all.
///
/// That matters because this harness publishes the spread as the thing that decides whether a
/// difference means anything. A spread inflated by setup makes every row look like noise.
///
/// Adaptive rather than a hard-coded 3, because a different GPU may need a different number, and
/// a fixed count would silently be wrong there in exactly the same way one was wrong here.
fn warm_up(f: &mut impl FnMut()) -> usize {
    const SETTLED: f64 = 0.10; // two consecutive runs within 10% of each other
    const CAP: usize = 8;
    let once = |f: &mut dyn FnMut()| {
        let start = Instant::now();
        f();
        start.elapsed().as_secs_f64()
    };
    let mut previous = once(f);
    for n in 2..=CAP {
        let t = once(f);
        let (lo, hi) = if t < previous { (t, previous) } else { (previous, t) };
        if lo > 0.0 && (hi - lo) / lo <= SETTLED {
            return n;
        }
        previous = t;
    }
    CAP
}

/// Time `f` at least `reps` times after warming up, and keep the best and the worst.
///
/// "At least", because `reps` alone is the wrong knob. A 256x256 matmul on the GPU takes about
/// 0.17 ms, so 15 reps is 2.5 ms of measurement and one scheduler hiccup moves the answer a long
/// way — an earlier version of `BENCHMARKS.md` reported that row at ±72%, which makes the number
/// beside it worthless. A 256-wide training step is 67 ms and has the opposite problem.
///
/// So the rep count rises until the measured work covers `MIN_SAMPLE`, capped at `MAX_REPS`. The
/// caller's `reps` is a floor, not the total, and [`Measured::reps`] reports what was actually
/// taken.
pub fn measure(reps: usize, mut f: impl FnMut()) -> Measured {
    /// Enough measured work that one hiccup is a small part of it.
    const MIN_SAMPLE: f64 = 0.25;
    /// So a microsecond-scale operation does not run for ever.
    const MAX_REPS: usize = 20_000;

    let floor = reps.max(1);
    let warmed = warm_up(&mut f);
    let mut best = f64::INFINITY;
    let mut worst: f64 = 0.0;
    let mut taken = 0usize;
    let mut elapsed = 0.0f64;
    while taken < floor || (elapsed < MIN_SAMPLE && taken < MAX_REPS) {
        let start = Instant::now();
        f();
        let t = start.elapsed().as_secs_f64();
        best = best.min(t);
        worst = worst.max(t);
        elapsed += t;
        taken += 1;
    }
    Measured {
        best,
        worst,
        reps: taken,
        warmed,
    }
}

/// Everything a reader needs to know *which* run a table came from: the machine, the toolchain
/// and the commit.
///
/// A benchmark is a measurement of one machine on one day, and a table without that attached
/// invites being quoted as what the library *is*. So this is emitted at the top of
/// `BENCHMARKS.md`, before any number, rather than in a closing note nobody reaches.
#[derive(Clone, Debug)]
pub struct Provenance {
    pub os: String,
    pub arch: String,
    pub cpu: String,
    pub cores: usize,
    pub gpu: String,
    pub rustc: String,
    pub cargo: String,
    pub commit: String,
    /// UTC, to the day. The time of day is noise; the day is what lets a later run be compared.
    pub date: String,
    pub release_build: bool,
}

impl Provenance {
    pub fn here() -> Provenance {
        Provenance {
            os: os_name(),
            arch: std::env::consts::ARCH.to_string(),
            cpu: cpu_name(),
            cores: std::thread::available_parallelism().map(|n| n.get()).unwrap_or(0),
            gpu: match crate::device::gpu_available() {
                Ok(()) => "Metal".to_string(),
                Err(why) => format!("none ({why})"),
            },
            rustc: tool_version("rustc"),
            cargo: tool_version("cargo"),
            commit: crate::trace::git_commit(),
            date: utc_date(),
            release_build: !cfg!(debug_assertions),
        }
    }

    /// The header that goes above every table, as markdown.
    pub fn to_markdown(&self) -> String {
        let mut s = String::new();
        if !self.release_build {
            s.push_str("> **DEBUG BUILD. These numbers mean nothing.** Re-run with `--release`.\n\n");
        }
        s.push_str(&format!(
            "**What this file is:** one machine, on one day, at one commit. Not what `burst` is.\n\
             Every row carries the **spread** beside the time — how much the machine moved while\n\
             measuring the same thing twice. **A difference smaller than the spread is not a\n\
             result.** Compare these against the *same command* on another machine or a later\n\
             commit; do not quote them on their own.\n\n\
             | | |\n|---|---|\n\
             | measured | {} (UTC) |\n\
             | machine | {}, {} cores |\n\
             | os | {} {} |\n\
             | gpu | {} |\n\
             | rustc | {} |\n\
             | cargo | {} |\n\
             | commit | `{}` |\n\
             | profile | {} |\n",
            self.date,
            self.cpu,
            self.cores,
            self.os,
            self.arch,
            self.gpu,
            self.rustc,
            self.cargo,
            self.commit,
            if self.release_build {
                "release"
            } else {
                "debug (meaningless)"
            },
        ));
        s
    }
}

/// `rustc --version` and friends, trimmed. "unknown" if the tool cannot be run, rather than a
/// guess: a wrong toolchain in the header is worse than an absent one.
fn tool_version(tool: &str) -> String {
    std::process::Command::new(tool)
        .arg("--version")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".into())
}

fn os_name() -> String {
    if cfg!(target_os = "macos") {
        let v = std::process::Command::new("sw_vers")
            .arg("-productVersion")
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string());
        match v {
            Some(v) => format!("macOS {v}"),
            None => "macOS".into(),
        }
    } else {
        std::env::consts::OS.to_string()
    }
}

fn cpu_name() -> String {
    #[cfg(target_os = "macos")]
    {
        if let Some(name) = std::process::Command::new("sysctl")
            .args(["-n", "machdep.cpu.brand_string"])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        {
            if !name.is_empty() {
                return name;
            }
        }
    }
    std::env::consts::ARCH.to_string()
}

/// Today in UTC, as YYYY-MM-DD, without a date library.
fn utc_date() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let days = secs / 86_400;
    // Civil-from-days (Howard Hinnant's algorithm), shifted so the era starts on 0000-03-01.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}-{m:02}-{d:02}")
}

/// One line naming the machine, for a table caption. The full header is
/// [`Provenance::to_markdown`].
pub fn machine() -> String {
    let p = Provenance::here();
    format!(
        "{}, {} cores, GPU: {}, burst {}{}",
        p.cpu,
        p.cores,
        p.gpu,
        p.commit,
        if p.release_build {
            ""
        } else {
            "  **DEBUG BUILD -- numbers are meaningless**"
        }
    )
}
