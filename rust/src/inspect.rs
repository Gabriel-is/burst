//! Seeing what is going on: tensor stats, histograms, snapshot diffs and trajectory plots.
//!
//! Text first, a static image second, and no web app. A number you can paste into a commit
//! message or a test assertion is worth more than a chart you have to be looking at, and the
//! charts here are the kind you can `cat`.
//!
//! - [`Stats`] — the summary you want before anything else: range, mean, spread, and **how many
//!   of the numbers are not numbers**. A NaN in a gradient is the most common way a run quietly
//!   stops meaning anything, so it is on the one-line summary rather than two calls away.
//! - [`histogram`] — the shape of a distribution, as ASCII bars. Activations going flat or
//!   bimodal is visible here and invisible in a mean.
//! - [`sparkline`] — a sequence in one line, for a loss curve or a norm over a trajectory.
//! - [`diff`] — what changed between two snapshots, entry by entry, biggest mover first. The
//!   view you want after a branch: which parameters did this continuation actually touch.
//! - [`line_svg`] — a static chart, as text, with no dependency. SVG is a file format you can
//!   write with `format!`.

use std::fmt::Write as _;

use crate::snapshot::{Snapshot, Value};
use crate::tensor::Tensor;

/// The summary of a set of numbers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stats {
    pub count: usize,
    pub min: f32,
    pub max: f32,
    pub mean: f64,
    /// Population standard deviation.
    pub std: f64,
    /// Root mean square, which is what you want for a residual stream's size.
    pub rms: f64,
    pub zeros: usize,
    pub nans: usize,
    pub infs: usize,
    /// Largest absolute value, ignoring NaN and infinity.
    pub abs_max: f32,
}

impl Stats {
    pub fn of(xs: &[f32]) -> Stats {
        let count = xs.len();
        let (mut min, mut max, mut abs_max) = (f32::INFINITY, f32::NEG_INFINITY, 0.0f32);
        let (mut zeros, mut nans, mut infs, mut finite) = (0usize, 0usize, 0usize, 0usize);
        // Sum in f64 and pairwise-free: the count here is a diagnostic, not a gradient, and
        // f64 over f32 inputs has digits to spare.
        let (mut sum, mut sum_sq) = (0.0f64, 0.0f64);
        for &x in xs {
            if x.is_nan() {
                nans += 1;
                continue;
            }
            if x.is_infinite() {
                infs += 1;
                continue;
            }
            finite += 1;
            if x == 0.0 {
                zeros += 1;
            }
            min = min.min(x);
            max = max.max(x);
            abs_max = abs_max.max(x.abs());
            sum += x as f64;
            sum_sq += (x as f64) * (x as f64);
        }
        let n = finite.max(1) as f64;
        let mean = sum / n;
        let var = (sum_sq / n - mean * mean).max(0.0);
        Stats {
            count,
            min: if finite == 0 { f32::NAN } else { min },
            max: if finite == 0 { f32::NAN } else { max },
            mean: if finite == 0 { f64::NAN } else { mean },
            std: if finite == 0 { f64::NAN } else { var.sqrt() },
            rms: if finite == 0 { f64::NAN } else { (sum_sq / n).sqrt() },
            zeros,
            nans,
            infs,
            abs_max,
        }
    }

    pub fn of_tensor(t: &Tensor) -> Stats {
        Stats::of(&t.to_vec())
    }

    /// Anything here that would make a run meaningless? NaN or infinity anywhere, or every
    /// number zero (a layer that has stopped doing anything).
    pub fn suspicious(&self) -> bool {
        self.nans > 0 || self.infs > 0 || (self.count > 0 && self.zeros == self.count)
    }

    /// One line, with the alarming parts first when there are any.
    pub fn line(&self) -> String {
        let mut s = String::new();
        if self.nans > 0 {
            let _ = write!(s, "{} NaN! ", self.nans);
        }
        if self.infs > 0 {
            let _ = write!(s, "{} inf! ", self.infs);
        }
        let _ = write!(
            s,
            "n={} range [{:.4}, {:.4}] mean {:.4} std {:.4} rms {:.4}",
            self.count, self.min, self.max, self.mean, self.std, self.rms
        );
        if self.zeros > 0 {
            // Against the FINITE values, which is what `zeros` is counted over. Dividing by
            // `count` understated the share whenever NaNs or infinities were present.
            let finite = self.count - self.nans - self.infs;
            let pct = 100.0 * self.zeros as f64 / finite.max(1) as f64;
            let _ = write!(s, " zeros {pct:.0}%");
        }
        s
    }
}

/// A distribution, in buckets.
#[derive(Clone, Debug)]
pub struct Histogram {
    pub lo: f32,
    pub hi: f32,
    pub counts: Vec<usize>,
    /// Values that could not be placed: NaN and infinity.
    pub skipped: usize,
}

impl Histogram {
    /// ASCII bars, one row a bucket, scaled to `width` characters.
    pub fn to_text(&self, width: usize) -> String {
        let peak = self.counts.iter().copied().max().unwrap_or(0).max(1);
        let span = (self.hi - self.lo) / self.counts.len().max(1) as f32;
        let mut s = String::new();
        for (i, &c) in self.counts.iter().enumerate() {
            let from = self.lo + span * i as f32;
            let bar = c * width / peak;
            let _ = writeln!(s, "{from:>10.4} | {:<width$} {c}", "#".repeat(bar), width = width);
        }
        if self.skipped > 0 {
            let _ = writeln!(s, "{:>10} | {} values were NaN or infinite", "(skipped)", self.skipped);
        }
        s
    }
}

/// Bucket some numbers. The range comes from the data unless you pass one.
pub fn histogram(xs: &[f32], bins: usize, range: Option<(f32, f32)>) -> Histogram {
    let bins = bins.max(1);
    let (lo, hi) = range.unwrap_or_else(|| {
        let st = Stats::of(xs);
        // A flat distribution would otherwise be a single infinitely thin bucket.
        if st.min == st.max {
            (st.min - 0.5, st.max + 0.5)
        } else {
            (st.min, st.max)
        }
    });
    let mut counts = vec![0usize; bins];
    let mut skipped = 0;
    let span = hi - lo;
    for &x in xs {
        if !x.is_finite() {
            skipped += 1;
            continue;
        }
        let t = if span > 0.0 { (x - lo) / span } else { 0.0 };
        let i = ((t * bins as f32) as isize).clamp(0, bins as isize - 1) as usize;
        counts[i] += 1;
    }
    Histogram {
        lo,
        hi,
        counts,
        skipped,
    }
}

const BLOCKS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

/// A sequence in one line. For a loss curve, or the norm of a state along a trajectory.
pub fn sparkline(xs: &[f32]) -> String {
    let finite: Vec<f32> = xs.iter().copied().filter(|x| x.is_finite()).collect();
    if finite.is_empty() {
        return "(nothing finite to plot)".into();
    }
    let lo = finite.iter().copied().fold(f32::INFINITY, f32::min);
    let hi = finite.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let span = hi - lo;
    xs.iter()
        .map(|&x| {
            if !x.is_finite() {
                return '?'; // a NaN in a curve must be visible, not interpolated away
            }
            if span <= 0.0 {
                return BLOCKS[0];
            }
            let t = ((x - lo) / span * (BLOCKS.len() - 1) as f32).round() as usize;
            BLOCKS[t.min(BLOCKS.len() - 1)]
        })
        .collect()
}

/// How one entry changed between two snapshots.
#[derive(Clone, Debug)]
pub struct Change {
    pub name: String,
    /// Largest absolute change in any one number, over the differences that *are* a number.
    pub max_abs: f32,
    /// Root mean square of the change: how much it moved overall, not just at its worst point.
    pub rms: f64,
    /// How many of the numbers changed at all, bitwise.
    pub moved: usize,
    /// How many of them changed into something that is not a number — a NaN or an infinity.
    ///
    /// This exists because without it a tensor that blew up was reported as a change of size
    /// **zero**: a non-finite difference contributes nothing to `max_abs` or `rms`, so
    /// `[1.0, 1.0] -> [NaN, inf]` came out as `0.000e0 / 0.000e0`, sorted below a tensor that had
    /// moved by 1e-3, and vanished entirely once `to_text` truncated the list. In a module whose
    /// first claim is that a NaN is the commonest way a run quietly stops meaning anything, the
    /// diff was the one place that did not say so.
    pub nonfinite: usize,
    pub count: usize,
}

impl Change {
    pub fn fraction_moved(&self) -> f64 {
        self.moved as f64 / self.count.max(1) as f64
    }

    /// Did anything here stop being a number? Sorted first and flagged in the table.
    pub fn blew_up(&self) -> bool {
        self.nonfinite > 0
    }
}

/// What changed between two snapshots, biggest mover first.
#[derive(Clone, Debug, Default)]
pub struct Diff {
    pub changed: Vec<Change>,
    /// Entries that are bit-identical in both.
    pub identical: Vec<String>,
    /// Scalars that differ: the name, and the two values as text. These are *changes*, not
    /// failures — a learning rate that moved from 0.003 to 0.0005 is the most interesting line in
    /// a dial experiment's diff. An earlier version lumped them in with `mismatched` and reported
    /// them as "could not be compared", which is both wrong and the opposite of useful.
    pub scalars_changed: Vec<(String, String, String)>,
    /// Entries in one and not the other, or of different shapes: genuinely not comparable.
    pub mismatched: Vec<String>,
}

impl Diff {
    pub fn is_empty(&self) -> bool {
        self.changed.is_empty() && self.scalars_changed.is_empty() && self.mismatched.is_empty()
    }

    /// Only the entries whose names start with `prefix`.
    ///
    /// A diff of a whole run is dominated by optimizer state — AdamW keeps two tensors per
    /// parameter, so `opt.m.*` and `opt.v.*` outnumber and outmove the weights and bury the
    /// question you usually asked, which is *which parameters did this continuation touch*.
    /// `diff.only("model.param")` is that question.
    pub fn only(&self, prefix: &str) -> Diff {
        Diff {
            changed: self
                .changed
                .iter()
                .filter(|c| c.name.starts_with(prefix))
                .cloned()
                .collect(),
            identical: self
                .identical
                .iter()
                .filter(|n| n.starts_with(prefix))
                .cloned()
                .collect(),
            scalars_changed: self
                .scalars_changed
                .iter()
                .filter(|(n, _, _)| n.starts_with(prefix))
                .cloned()
                .collect(),
            mismatched: self
                .mismatched
                .iter()
                .filter(|n| n.starts_with(prefix))
                .cloned()
                .collect(),
        }
    }

    pub fn to_text(&self, top: usize) -> String {
        let mut s = String::new();
        if self.is_empty() {
            let _ = writeln!(s, "identical: all {} entries match bit for bit", self.identical.len());
            return s;
        }
        let _ = writeln!(
            s,
            "{} tensors changed, {} scalars changed, {} identical, {} not comparable",
            self.changed.len(),
            self.scalars_changed.len(),
            self.identical.len(),
            self.mismatched.len()
        );
        let blew_up: usize = self.changed.iter().filter(|c| c.blew_up()).count();
        if blew_up > 0 {
            let _ = writeln!(
                s,
                "\n**{blew_up} entries contain values that are no longer numbers.** They are listed \
                 first, whatever the size of their measurable change."
            );
        }
        let _ = writeln!(s, "\n| entry | largest change | rms | numbers moved | not a number |");
        let _ = writeln!(s, "|---|---|---|---|---|");
        for c in self.changed.iter().take(top) {
            let _ = writeln!(
                s,
                "| {} | {:.3e} | {:.3e} | {}/{} ({:.0}%) | {} |",
                c.name,
                c.max_abs,
                c.rms,
                c.moved,
                c.count,
                c.fraction_moved() * 100.0,
                if c.nonfinite > 0 {
                    format!("**{}**", c.nonfinite)
                } else {
                    "-".into()
                }
            );
        }
        if self.changed.len() > top {
            let _ = writeln!(s, "\n...and {} more", self.changed.len() - top);
        }
        if !self.scalars_changed.is_empty() {
            let _ = writeln!(s, "\n| scalar | from | to |\n|---|---|---|");
            for (name, from, to) in &self.scalars_changed {
                let _ = writeln!(s, "| {name} | {from} | {to} |");
            }
        }
        for name in &self.mismatched {
            let _ = writeln!(s, "\nnot comparable: {name}");
        }
        s
    }
}

/// A scalar as text, for a diff line. Tensors are never passed here.
fn scalar_text(v: &Value) -> String {
    match v {
        Value::U64(x) => x.to_string(),
        Value::I64(x) => x.to_string(),
        Value::F32(x) => format!("{x}"),
        Value::Bytes(b) => format!("{} bytes", b.len()),
        Value::Tensor(_, shape) => format!("tensor {shape:?}"),
    }
}

/// Compare two snapshots entry by entry. The view you want after a branch: which parameters did
/// this continuation actually touch, and by how much.
pub fn diff(a: &Snapshot, b: &Snapshot) -> Diff {
    let mut out = Diff::default();
    for name in a.names() {
        let (Ok(x), Ok(y)) = (a.get(name), b.get(name)) else {
            out.mismatched.push(format!("{name} (only in the first)"));
            continue;
        };
        match (x, y) {
            (Value::Tensor(xs, sx), Value::Tensor(ys, sy)) if sx == sy => {
                let mut max_abs = 0.0f32;
                let mut sum_sq = 0.0f64;
                let mut moved = 0usize;
                let mut nonfinite = 0usize;
                for (p, q) in xs.iter().zip(ys) {
                    if p.to_bits() != q.to_bits() {
                        moved += 1;
                    }
                    // A value that is not a number *after* the change is the thing worth
                    // reporting, whether or not the subtraction happens to be finite.
                    if !q.is_finite() {
                        nonfinite += 1;
                    }
                    let d = (p - q).abs();
                    if d.is_finite() {
                        max_abs = max_abs.max(d);
                        sum_sq += (d as f64) * (d as f64);
                    }
                }
                if moved == 0 {
                    out.identical.push(name.to_string());
                } else {
                    let n = xs.len().max(1) as f64;
                    out.changed.push(Change {
                        name: name.to_string(),
                        max_abs,
                        rms: (sum_sq / n).sqrt(),
                        moved,
                        nonfinite,
                        count: xs.len(),
                    });
                }
            }
            (Value::Tensor(_, sx), Value::Tensor(_, sy)) => {
                out.mismatched.push(format!("{name} ({sx:?} vs {sy:?})"));
            }
            (p, q) if p == q => out.identical.push(name.to_string()),
            (Value::Tensor(..), _) | (_, Value::Tensor(..)) => out
                .mismatched
                .push(format!("{name} (one is a tensor and the other is not)")),
            (p, q) => out
                .scalars_changed
                .push((name.to_string(), scalar_text(p), scalar_text(q))),
        }
    }
    for name in b.names() {
        if a.get(name).is_err() {
            out.mismatched.push(format!("{name} (only in the second)"));
        }
    }
    // Anything that stopped being a number comes first, however small its measurable change.
    // Sorting by rms alone put a blown-up tensor *below* one that had moved by 1e-3.
    out.changed
        .sort_by(|p, q| q.blew_up().cmp(&p.blew_up()).then(q.rms.total_cmp(&p.rms)));
    out
}

/// A line chart as an SVG string. No dependency: SVG is a text format.
///
/// One series per entry in `series`, each a label and its points. Non-finite points break the
/// line rather than being dropped, so a NaN leaves a visible gap instead of a plausible curve.
pub fn line_svg(series: &[(&str, &[f32])], width: usize, height: usize, title: &str) -> String {
    const COLOURS: [&str; 6] = ["#2b6cb0", "#c05621", "#2f855a", "#6b46c1", "#b7791f", "#9b2c2c"];
    let (pad_l, pad_r, pad_t, pad_b) = (56.0, 110.0, 28.0, 28.0);
    let (w, h) = (width as f64, height as f64);
    let (plot_w, plot_h) = (w - pad_l - pad_r, h - pad_t - pad_b);

    fn finite(xs: &[f32]) -> impl Iterator<Item = f32> + '_ {
        xs.iter().copied().filter(|v| v.is_finite())
    }
    let lo = series
        .iter()
        .flat_map(|(_, xs)| finite(xs))
        .fold(f32::INFINITY, f32::min);
    let hi = series
        .iter()
        .flat_map(|(_, xs)| finite(xs))
        .fold(f32::NEG_INFINITY, f32::max);
    let n = series.iter().map(|(_, xs)| xs.len()).max().unwrap_or(0);
    let (lo, hi) = if lo.is_finite() && hi.is_finite() && hi > lo {
        (lo, hi)
    } else if lo.is_finite() {
        (lo - 1.0, lo + 1.0)
    } else {
        (0.0, 1.0)
    };

    let xf = |i: usize| {
        pad_l
            + if n > 1 {
                plot_w * i as f64 / (n - 1) as f64
            } else {
                plot_w / 2.0
            }
    };
    let yf = |v: f32| pad_t + plot_h * (1.0 - ((v - lo) / (hi - lo)) as f64);

    let mut s = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width}\" height=\"{height}\" \
         viewBox=\"0 0 {width} {height}\" font-family=\"ui-monospace, monospace\" font-size=\"11\">\n\
         <rect width=\"100%\" height=\"100%\" fill=\"#ffffff\"/>\n\
         <text x=\"{pad_l}\" y=\"18\" font-size=\"12\" fill=\"#1a202c\">{}</text>\n",
        escape(title)
    );
    // Axes and two labelled gridlines, which is enough to read a value off.
    let _ = write!(
        s,
        "<line x1=\"{pad_l}\" y1=\"{pad_t}\" x2=\"{pad_l}\" y2=\"{:.1}\" stroke=\"#cbd5e0\"/>\n\
         <line x1=\"{pad_l}\" y1=\"{:.1}\" x2=\"{:.1}\" y2=\"{:.1}\" stroke=\"#cbd5e0\"/>\n\
         <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"end\" fill=\"#4a5568\">{:.4}</text>\n\
         <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"end\" fill=\"#4a5568\">{:.4}</text>\n",
        pad_t + plot_h,
        pad_t + plot_h,
        pad_l + plot_w,
        pad_t + plot_h,
        pad_l - 6.0,
        pad_t + 4.0,
        hi,
        pad_l - 6.0,
        pad_t + plot_h + 4.0,
        lo,
    );

    for (si, (label, xs)) in series.iter().enumerate() {
        let colour = COLOURS[si % COLOURS.len()];
        // Break the path at each non-finite point, so a gap is a gap.
        let mut path = String::new();
        let mut pen_down = false;
        for (i, &v) in xs.iter().enumerate() {
            if !v.is_finite() {
                pen_down = false;
                continue;
            }
            let _ = write!(path, "{}{:.2},{:.2} ", if pen_down { "L" } else { "M" }, xf(i), yf(v));
            pen_down = true;
        }
        let _ = write!(
            s,
            "<path d=\"{path}\" fill=\"none\" stroke=\"{colour}\" stroke-width=\"1.5\"/>\n\
             <text x=\"{:.1}\" y=\"{:.1}\" fill=\"{colour}\">{}</text>\n",
            pad_l + plot_w + 8.0,
            pad_t + 12.0 + 14.0 * si as f64,
            escape(label),
        );
    }
    s.push_str("</svg>\n");
    s
}

fn escape(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stats_of_a_known_set_are_the_hand_worked_answers() {
        let st = Stats::of(&[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(st.count, 4);
        assert_eq!((st.min, st.max), (1.0, 4.0));
        assert!((st.mean - 2.5).abs() < 1e-12);
        // Population std of 1..4 is sqrt(1.25).
        assert!((st.std - 1.25f64.sqrt()).abs() < 1e-9, "{}", st.std);
        assert!((st.rms - (30.0f64 / 4.0).sqrt()).abs() < 1e-9);
    }

    #[test]
    fn nans_and_infinities_are_counted_not_averaged_in() {
        let st = Stats::of(&[1.0, f32::NAN, 3.0, f32::INFINITY]);
        assert_eq!((st.nans, st.infs), (1, 1));
        assert_eq!(
            st.count, 4,
            "count is how many numbers there were, not how many were usable"
        );
        assert!(
            (st.mean - 2.0).abs() < 1e-12,
            "the mean is of the finite ones: {}",
            st.mean
        );
        assert!(st.suspicious());
    }

    #[test]
    fn a_nan_is_the_first_thing_the_summary_line_says() {
        let line = Stats::of(&[1.0, f32::NAN]).line();
        assert!(line.starts_with("1 NaN!"), "{line}");
    }

    #[test]
    fn all_zeros_is_suspicious_but_ordinary_numbers_are_not() {
        assert!(Stats::of(&[0.0, 0.0, 0.0]).suspicious());
        assert!(!Stats::of(&[0.0, 1.0, -1.0]).suspicious());
    }

    #[test]
    fn stats_of_nothing_does_not_divide_by_zero() {
        let st = Stats::of(&[]);
        assert_eq!(st.count, 0);
        assert!(st.mean.is_nan() && st.std.is_nan());
        assert!(!st.suspicious(), "an empty tensor is not an alarming one");
    }

    #[test]
    fn a_histogram_puts_every_finite_number_in_exactly_one_bucket() {
        let xs: Vec<f32> = (0..100).map(|i| i as f32).collect();
        let h = histogram(&xs, 10, None);
        assert_eq!(h.counts.iter().sum::<usize>(), 100);
        assert_eq!(h.skipped, 0);
        // Evenly spread input, evenly spread buckets.
        assert!(h.counts.iter().all(|&c| (9..=11).contains(&c)), "{:?}", h.counts);
    }

    #[test]
    fn a_flat_distribution_does_not_make_a_zero_width_bucket() {
        let h = histogram(&[5.0; 20], 4, None);
        assert_eq!(h.counts.iter().sum::<usize>(), 20);
        assert!(h.hi > h.lo);
    }

    #[test]
    fn histogram_counts_the_values_it_could_not_place() {
        let h = histogram(&[1.0, 2.0, f32::NAN, f32::INFINITY], 4, None);
        assert_eq!(h.skipped, 2);
        assert_eq!(h.counts.iter().sum::<usize>(), 2);
        assert!(h.to_text(10).contains("NaN or infinite"));
    }

    #[test]
    fn a_sparkline_is_one_character_per_point_and_shows_nans() {
        let line = sparkline(&[0.0, 1.0, 2.0, 3.0]);
        assert_eq!(line.chars().count(), 4);
        assert!(line.starts_with('▁') && line.ends_with('█'), "{line}");
        assert!(sparkline(&[1.0, f32::NAN, 3.0]).contains('?'), "a NaN must be visible");
    }

    #[test]
    fn an_empty_sparkline_says_so_rather_than_panicking() {
        assert!(sparkline(&[]).contains("nothing finite"));
        assert!(sparkline(&[f32::NAN]).contains("nothing finite"));
    }

    fn snap(pairs: &[(&str, Vec<f32>)]) -> Snapshot {
        let mut s = Snapshot::new();
        for (name, v) in pairs {
            let n = v.len();
            s.put_tensor(*name, &Tensor::from_vec(v.clone(), &[n]));
        }
        s
    }

    #[test]
    fn a_diff_of_a_snapshot_with_itself_is_empty() {
        let a = snap(&[("w", vec![1.0, 2.0])]);
        let d = diff(&a, &a);
        assert!(d.is_empty());
        assert_eq!(d.identical.len(), 1);
        assert!(d.to_text(5).contains("all 1 entries match"));
    }

    #[test]
    fn a_diff_names_what_moved_and_sorts_by_how_much() {
        let a = snap(&[("small", vec![1.0, 1.0]), ("big", vec![1.0, 1.0]), ("same", vec![7.0])]);
        let b = snap(&[("small", vec![1.0, 1.01]), ("big", vec![1.0, 9.0]), ("same", vec![7.0])]);
        let d = diff(&a, &b);
        assert_eq!(d.identical, vec!["same"]);
        assert_eq!(d.changed.len(), 2);
        assert_eq!(d.changed[0].name, "big", "biggest mover first");
        assert_eq!(d.changed[0].moved, 1);
        assert_eq!(d.changed[0].count, 2);
        assert!((d.changed[0].max_abs - 8.0).abs() < 1e-6);
    }

    #[test]
    fn a_tensor_that_blew_up_is_reported_and_sorted_first() {
        // Without the nonfinite count this was a change of size ZERO: a non-finite difference
        // contributes nothing to max_abs or rms, so a tensor going to NaN sorted BELOW one that
        // had moved by 1e-3 and then vanished when to_text truncated the list. In a module whose
        // first claim is that a NaN is the commonest way a run quietly stops meaning anything,
        // the diff was the one place that did not say so.
        let mut a = Snapshot::new();
        a.put_tensor("moved_a_little", &Tensor::from_vec(vec![1.0, 1.0], &[2]));
        a.put_tensor("blew_up", &Tensor::from_vec(vec![1.0, 1.0], &[2]));
        let mut b = Snapshot::new();
        b.put_tensor("moved_a_little", &Tensor::from_vec(vec![1.001, 1.001], &[2]));
        b.put_tensor("blew_up", &Tensor::from_vec(vec![f32::NAN, f32::INFINITY], &[2]));

        let d = diff(&a, &b);
        assert_eq!(d.changed.len(), 2);
        assert_eq!(d.changed[0].name, "blew_up", "the blown-up tensor must sort first");
        assert_eq!(d.changed[0].nonfinite, 2);
        assert!(d.changed[0].blew_up());
        assert_eq!(d.changed[1].nonfinite, 0);
        assert!(!d.changed[1].blew_up());

        // And it has to be visible even when the list is truncated to one row.
        let text = d.to_text(1);
        assert!(text.contains("no longer numbers"), "{text}");
        assert!(text.contains("blew_up"), "{text}");
    }

    #[test]
    fn a_tensor_still_holding_an_infinity_is_still_reported() {
        // The count is of values that are not numbers after the change, so a tensor that was
        // already infinite and stayed so is still flagged — a reader of this diff should know
        // there is a non-number in there whether or not it arrived during this diff.
        let mut a = Snapshot::new();
        a.put_tensor("x", &Tensor::from_vec(vec![f32::INFINITY, 1.0], &[2]));
        let mut b = Snapshot::new();
        b.put_tensor("x", &Tensor::from_vec(vec![f32::INFINITY, 2.0], &[2]));
        let d = diff(&a, &b);
        assert_eq!(d.changed.len(), 1);
        assert_eq!(d.changed[0].moved, 1, "only the second number moved");
        assert_eq!(d.changed[0].nonfinite, 1);
    }

    #[test]
    fn the_zeros_share_is_against_the_finite_values() {
        // Dividing by `count` understated it whenever NaNs were present: `zeros` is only ever
        // counted over the finite values, so the denominator has to match.
        let st = Stats::of(&[0.0, 0.0, f32::NAN, f32::NAN]);
        assert_eq!((st.zeros, st.nans, st.count), (2, 2, 4));
        let line = st.line();
        assert!(line.contains("zeros 100%"), "two of two finite values are zero: {line}");
    }

    #[test]
    fn a_changed_scalar_is_a_change_not_an_incomparability() {
        // A learning rate that moved from 0.003 to 0.0005 is the most interesting line in a dial
        // experiment's diff. An earlier version reported it as "could not be compared", which is
        // both wrong and the opposite of useful.
        let mut a = Snapshot::new();
        a.put_f32("lr", 0.003).put_i64("t", 15).put_u64("seed", 7);
        let mut b = Snapshot::new();
        b.put_f32("lr", 0.0005).put_i64("t", 20).put_u64("seed", 7);

        let d = diff(&a, &b);
        assert!(
            d.mismatched.is_empty(),
            "nothing here is incomparable: {:?}",
            d.mismatched
        );
        assert_eq!(d.identical, vec!["seed"]);
        assert_eq!(d.scalars_changed.len(), 2);
        let text = d.to_text(10);
        assert!(text.contains("| lr | 0.003 | 0.0005 |"), "{text}");
        assert!(text.contains("2 scalars changed"), "{text}");
    }

    #[test]
    fn a_tensor_against_a_scalar_really_is_incomparable() {
        let mut a = Snapshot::new();
        a.put_tensor("x", &Tensor::zeros(&[2]));
        let mut b = Snapshot::new();
        b.put_u64("x", 1);
        let d = diff(&a, &b);
        assert_eq!(d.mismatched.len(), 1);
        assert!(d.mismatched[0].contains("tensor"), "{:?}", d.mismatched);
    }

    #[test]
    fn only_narrows_a_diff_to_the_question_you_asked() {
        // A whole-run diff is dominated by AdamW's two tensors per parameter, which bury the
        // usual question: which model parameters did this continuation touch.
        let mut a = Snapshot::new();
        a.put_tensor("model.param.0", &Tensor::zeros(&[2]));
        a.put_tensor("opt.m.0", &Tensor::zeros(&[2]));
        a.put_f32("opt.lr", 0.1);
        let mut b = Snapshot::new();
        b.put_tensor("model.param.0", &Tensor::from_vec(vec![1.0, 1.0], &[2]));
        b.put_tensor("opt.m.0", &Tensor::from_vec(vec![9.0, 9.0], &[2]));
        b.put_f32("opt.lr", 0.2);

        let whole = diff(&a, &b);
        assert_eq!(whole.changed.len(), 2);
        assert_eq!(whole.scalars_changed.len(), 1);

        let params = whole.only("model.param");
        assert_eq!(params.changed.len(), 1);
        assert_eq!(params.changed[0].name, "model.param.0");
        assert!(params.scalars_changed.is_empty(), "opt.lr is not a model parameter");
    }

    #[test]
    fn a_diff_reports_entries_it_cannot_compare_rather_than_skipping_them() {
        let a = snap(&[("w", vec![1.0, 2.0]), ("only_a", vec![1.0])]);
        let b = snap(&[("w", vec![1.0, 2.0, 3.0]), ("only_b", vec![1.0])]);
        let d = diff(&a, &b);
        let text = d.to_text(10);
        assert!(text.contains("only_a"), "{text}");
        assert!(text.contains("only_b"), "{text}");
        assert!(text.contains("[2] vs [3]"), "{text}");
    }

    #[test]
    fn a_change_of_minus_zero_to_zero_counts_as_moved_even_though_it_is_not_a_distance() {
        let a = snap(&[("w", vec![0.0])]);
        let b = snap(&[("w", vec![-0.0])]);
        let d = diff(&a, &b);
        assert_eq!(d.changed.len(), 1, "different bits is a change");
        assert_eq!(d.changed[0].max_abs, 0.0);
    }

    #[test]
    fn an_svg_is_well_formed_and_breaks_its_line_at_a_nan() {
        let svg = line_svg(&[("loss", &[3.0, 2.0, f32::NAN, 1.0])], 400, 200, "a <test> & more");
        assert!(svg.starts_with("<svg") && svg.trim_end().ends_with("</svg>"));
        assert!(svg.contains("a &lt;test&gt; &amp; more"), "the title must be escaped");
        // Two "M" commands: the pen lifts at the NaN and starts again after it.
        assert_eq!(
            svg.matches('M').count(),
            2,
            "a NaN should leave a gap, not be joined across"
        );
    }

    #[test]
    fn an_svg_of_a_flat_series_does_not_divide_by_zero() {
        let svg = line_svg(&[("flat", &[2.0, 2.0, 2.0])], 300, 150, "flat");
        assert!(svg.contains("<path"));
        assert!(!svg.contains("NaN"), "{svg}");
    }

    #[test]
    fn an_svg_with_no_finite_points_still_produces_a_document() {
        let svg = line_svg(&[("none", &[f32::NAN])], 300, 150, "none");
        assert!(svg.starts_with("<svg"));
        assert!(!svg.contains("NaN"));
    }
}
