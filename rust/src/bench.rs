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

    // `reps` is used as-is, with no `.max(1)`: mutation testing showed that guard could not
    // change any outcome, because the MIN_SAMPLE condition below already forces at least one
    // timed run from a cold start (elapsed begins at 0). It was a floor over a floor, and a guard
    // that cannot fail is the same defect as a test that cannot fail.
    let floor = reps;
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

#[cfg(test)]
mod tests {
    use super::*;

    fn m(best: f64, worst: f64) -> Measured {
        Measured {
            best,
            worst,
            reps: 15,
            warmed: 2,
        }
    }

    #[test]
    fn spread_is_the_gap_over_the_fastest_run() {
        assert!((m(0.100, 0.110).spread() - 0.10).abs() < 1e-12);
        assert_eq!(m(0.100, 0.100).spread(), 0.0);
    }

    #[test]
    fn spread_of_an_impossible_measurement_is_zero_not_infinity() {
        // A zero or negative best would otherwise divide by zero and report an infinite spread,
        // which `clearly_faster_than` would then read as "nothing is ever clearly faster".
        assert_eq!(m(0.0, 0.5).spread(), 0.0);
        assert_eq!(m(-1.0, 0.5).spread(), 0.0);
    }

    #[test]
    fn being_faster_is_a_claim_with_a_threshold_not_two_numbers_that_differ() {
        // The whole point of publishing the spread: a difference smaller than the noise is not a
        // result. 100ms vs 104ms is 4%, inside a 10% spread, so it is not a finding.
        let noisy = m(0.100, 0.110);
        let barely = m(0.104, 0.1144);
        assert!(
            !noisy.clearly_faster_than(&barely),
            "4% inside a 10% spread is not a result"
        );

        // 100ms vs 150ms is 50%, well outside it, so it is.
        let clearly = m(0.150, 0.165);
        assert!(noisy.clearly_faster_than(&clearly));
    }

    #[test]
    fn the_threshold_uses_the_noisier_of_the_two_measurements() {
        // Otherwise a quiet measurement could declare a win over a wildly noisy one on a
        // difference the noisy one cannot resolve.
        let quiet = m(0.100, 0.1001);
        let noisy = m(0.130, 0.260); // 100% spread
        assert!(
            !quiet.clearly_faster_than(&noisy),
            "a 30% difference is not a result against a 100% spread"
        );
    }

    #[test]
    fn two_measurements_cannot_both_be_clearly_faster_than_each_other() {
        // A comparison that can answer "yes" both ways is not a comparison.
        let cases = [
            (m(0.100, 0.110), m(0.150, 0.160)),
            (m(0.100, 0.100), m(0.100, 0.100)),
            (m(0.001, 0.002), m(0.5, 0.9)),
            (m(0.100, 0.300), m(0.101, 0.102)),
        ];
        for (a, b) in cases {
            assert!(
                !(a.clearly_faster_than(&b) && b.clearly_faster_than(&a)),
                "both directions true for {a:?} and {b:?}"
            );
        }
    }

    #[test]
    fn nothing_is_clearly_faster_than_itself() {
        for best in [0.001f64, 0.1, 10.0] {
            let x = m(best, best * 1.05);
            assert!(!x.clearly_faster_than(&x));
        }
    }

    #[test]
    fn a_perfectly_quiet_pair_still_needs_more_than_a_hair_of_difference() {
        // With both spreads zero the band would be zero, and any difference at all -- including
        // one float ulp -- would read as a result. The floor is what stops that.
        let a = m(0.100, 0.100);
        let b = m(0.1001, 0.1001); // 0.1% apart
        assert!(!a.clearly_faster_than(&b), "0.1% is below the 1% floor");
        let c = m(0.102, 0.102); // 2% apart
        assert!(a.clearly_faster_than(&c));
    }

    #[test]
    fn gflops_and_ms_are_derived_from_the_fastest_run() {
        let x = m(0.002, 0.004);
        assert!((x.ms() - 2.0).abs() < 1e-12);
        // 2 GFLOP in 2 ms is 1000 GFLOP/s.
        assert!((x.gflops(2_000_000_000) - 1000.0).abs() < 1e-9);
    }

    #[test]
    fn measure_takes_at_least_one_run_even_when_asked_for_none() {
        // Asking for zero reps must still produce a real timing rather than leaving `best` at
        // infinity. What guarantees that is the MIN_SAMPLE sampling loop, not a floor on `reps`:
        // an earlier version of this comment credited a `reps.max(1)` that mutation testing then
        // showed could not change any outcome, so the guard is gone and this pins the property
        // the loop actually provides.
        let mut calls = 0usize;
        let out = measure(0, || calls += 1);
        assert!(out.reps >= 1);
        assert!(out.best.is_finite(), "best must be a real timing, not infinity");
        assert!(calls >= out.reps + out.warmed);
    }

    #[test]
    fn a_trivial_operation_is_repped_up_and_then_capped() {
        // A no-op can never cover MIN_SAMPLE of work, so this pins the cap rather than letting the
        // loop run until it happens to finish. The floor of 5 must not be the answer.
        let out = measure(5, || {
            std::hint::black_box(0u64);
        });
        assert!(
            out.reps > 5,
            "a fast operation gets more reps than the floor, got {}",
            out.reps
        );
        assert_eq!(out.reps, 20_000, "and is capped rather than running for ever");
    }

    #[test]
    fn warming_up_runs_at_least_twice_and_at_most_the_cap() {
        // It cannot settle on a single run, because settling is defined as two consecutive
        // timings agreeing, and it must not run away on something that never settles.
        let out = measure(1, || {
            std::hint::black_box(0u64);
        });
        assert!((2..=8).contains(&out.warmed), "warmed = {}", out.warmed);
    }

    #[test]
    fn the_provenance_puts_the_spread_rule_above_every_number() {
        let md = Provenance::here().to_markdown();
        let rule = md.find("smaller than the spread").expect("the rule has to be in there");
        let first_digit = md.find(|c: char| c.is_ascii_digit()).unwrap_or(usize::MAX);
        assert!(
            rule < first_digit || first_digit == usize::MAX,
            "the rule must come before the first number, not in a closing note"
        );
    }
}
