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
            // NaN when nothing was finite, like its siblings above. It used to stay 0.0, so the
            // "largest absolute value" of an all-infinity tensor read as zero — the most
            // reassuring number available, for a tensor with nothing left in it.
            abs_max: if finite == 0 { f32::NAN } else { abs_max },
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
/// `#[non_exhaustive]`: this is an *output* type and it has already gained public fields once --
/// `below`, `above`, `no_usable_range` and `unplaceable` all arrived in one PR. Marking it says so in the type system, so the next
/// field is not a breaking change for anyone downstream.
#[non_exhaustive]
pub struct Histogram {
    pub lo: f32,
    pub hi: f32,
    pub counts: Vec<usize>,
    /// Values that could not be placed: NaN and infinity.
    pub skipped: usize,
    /// Finite values below `lo`, when `lo` came from an explicit `range`.
    ///
    /// These are **not** in `counts`. They used to be: an out-of-range value was clamped into the
    /// nearest edge bucket and counted there, so `histogram(&[0.1, 0.5, 0.9, 1e10], 4,
    /// Some((0.0, 1.0)))` reported the 1e10 as an ordinary top-bucket value with `skipped = 0`,
    /// indistinguishable from data that was actually in the window. A module whose subject is
    /// noticing when numbers go wrong should not quietly file an off-the-chart value as a normal
    /// one.
    pub below: usize,
    /// Finite values above `hi`. See [`Histogram::below`]. Not in `counts`.
    pub above: usize,
    /// True when there are no usable bucket edges, so the row labels describe no real bucket and
    /// nothing was placed in one. `lo` and `hi` are then `0.0` and `1.0`.
    ///
    /// **Invariant, and the reason this type is safe to read:** `lo` and `hi` are always finite
    /// and `hi - lo` is always finite, whatever was passed in. Anything deriving a bucket width
    /// from them can do so without checking.
    ///
    /// Three causes: nothing in the input was finite, so no range could be derived; an explicit
    /// `range` had a non-finite endpoint; or the range was finite at both ends but *wider* than
    /// f32 can represent, so `hi - lo` overflowed to infinity (`Some((-f32::MAX, f32::MAX))`).
    /// The third was found by probing the fix for the second — the endpoints being finite is not
    /// the property that matters, the width being finite is. The second was itself an instance of the bug the
    /// `below`/`above` fields exist to fix, introduced by the same commit that fixed the first
    /// one — `Some((0.0, f32::INFINITY))` made `span` infinite, every `t` a NaN, and
    /// `(NaN as isize)` saturates to 0, so **every value landed in bucket 0 with a confident
    /// count** under row labels reading `NaN`, with no notice at all. Passing
    /// `Some((st.min, st.max))` to share one range across tensors reaches it as soon as a tensor
    /// has nothing finite in it, because `Stats::min`/`max` are NaN in that case.
    pub no_usable_range: bool,
    /// Finite values that could not be placed because there were no usable edges. Zero unless
    /// [`Histogram::no_usable_range`] is set. Kept separate so that
    /// `counts.sum() + below + above + skipped + unplaceable == xs.len()` always holds: a value
    /// nobody could bucket still has to be accounted for somewhere.
    pub unplaceable: usize,
}

impl Histogram {
    /// ASCII bars, one row a bucket, scaled to `width` characters.
    pub fn to_text(&self, width: usize) -> String {
        let peak = self.counts.iter().copied().max().unwrap_or(0).max(1);
        // Safe to derive without checking: `histogram` guarantees `lo` and `hi` are finite and
        // `hi - lo` is finite. This line recomputing the width unguarded is what let the
        // non-finite-range bug print NaN row labels after the bucketing itself had been fixed.
        let span = (self.hi - self.lo) / self.counts.len().max(1) as f32;
        debug_assert!(
            span.is_finite(),
            "Histogram must never hold edges a width cannot come from"
        );
        let mut s = String::new();
        for (i, &c) in self.counts.iter().enumerate() {
            let from = self.lo + span * i as f32;
            let bar = c * width / peak;
            let _ = writeln!(s, "{from:>10.4} | {:<width$} {c}", "#".repeat(bar), width = width);
        }
        if self.skipped > 0 {
            let _ = writeln!(s, "{:>10} | {} values were NaN or infinite", "(skipped)", self.skipped);
        }
        if self.below > 0 {
            let _ = writeln!(
                s,
                "{:>10} | {} finite values fall below {:.4}",
                "(below)", self.below, self.lo
            );
        }
        if self.above > 0 {
            let _ = writeln!(
                s,
                "{:>10} | {} finite values fall above {:.4}",
                "(above)", self.above, self.hi
            );
        }
        if self.unplaceable > 0 {
            let _ = writeln!(
                s,
                "{:>10} | {} finite values could not be placed: the range has no usable edges",
                "(no range)", self.unplaceable
            );
        }
        if self.no_usable_range {
            let _ = writeln!(
                s,
                "{:>10} | no usable bucket edges, so the labels above mean nothing",
                "(no range)"
            );
        }
        s
    }
}

/// Bucket some numbers. The range comes from the data unless you pass one.
///
/// With an explicit `range`, finite values outside it are counted in [`Histogram::below`] and
/// [`Histogram::above`] rather than squeezed into the edge buckets. A reversed range is sorted
/// into order first, because the alternative is reporting every value as out of range. A range
/// with a non-finite endpoint has no usable edges at all: nothing is bucketed, every finite value
/// is counted in [`Histogram::unplaceable`], and [`Histogram::no_usable_range`] is set.
pub fn histogram(xs: &[f32], bins: usize, range: Option<(f32, f32)>) -> Histogram {
    let bins = bins.max(1);
    // Pick candidate edges, then validate them in ONE place. Every earlier version of this
    // function validated in the arm it had just thought of -- first the clamping, then non-finite
    // endpoints, then a span too wide to represent -- and a fourth variant was still reachable
    // because `to_text` derived the bucket width from `lo`/`hi` all over again, with no guard at
    // all. Four instances of one mistake in four branches. The property is "bucket width is
    // computed once, after validation", so this function now guarantees that `lo` and `hi` are
    // finite and that `hi - lo` is finite, and everything downstream -- here and in `to_text` --
    // can derive a width from them without checking anything.
    let (mut lo, mut hi) = match range {
        // Reversed: the caller almost certainly swapped the arguments. Sorting beats filing
        // everything as out of range, which is what the comparison below would otherwise do.
        Some((a, b)) if b < a => (b, a),
        Some((a, b)) => (a, b),
        None => {
            let st = Stats::of(xs);
            // A flat distribution would otherwise be a single infinitely thin bucket. NaN edges
            // (nothing finite in the input) fall through to the validation below rather than
            // being special-cased here.
            if st.min == st.max {
                (st.min - 0.5, st.max + 0.5)
            } else {
                (st.min, st.max)
            }
        }
    };
    let mut no_usable_range = false;
    // The width alone, because testing the endpoints as well was dead code. Any non-finite
    // endpoint forces a non-finite difference -- `inf - inf` and `NaN - anything` are NaN,
    // `±inf - finite` is `±inf` -- so `!lo.is_finite() || !hi.is_finite() ||` could never be the
    // clause that fired. Checked rather than argued: no pair drawn from NaN, ±inf, ±0.0, ±1.0,
    // ±f32::MAX, ±f32::MIN_POSITIVE, ±the smallest subnormal and ±1e38 reaches it (225
    // combinations, zero hits), and deleting it left all 379 tests green.
    //
    // It was live before the arms were consolidated and nobody re-checked it afterwards, which is
    // how two mutation annotations below ended up naming it as the thing their test catches, when
    // it catches nothing. A guard that cannot fire is the same defect as a test that cannot fail.
    //
    // (Written without the literal annotation marker on purpose: the README's claim is that
    // `grep -c` for it returns the number of mutations, and prose *about* the markers would
    // inflate the count. The check caught this comment doing exactly that.)
    if classify_span(lo, hi) != Span::Usable {
        // No usable edges, for any of four reasons:
        //   1. an explicit range with a non-finite endpoint, e.g. `Some((0.0, f32::INFINITY))` --
        //      the caller named it; the data may be perfectly finite;
        //   2. nothing finite in the input to derive them from (`Stats::min`/`max` are NaN then);
        //   3. a range wider than f32 can represent, where both ends are finite but
        //      `f32::MAX - -f32::MAX` overflows to infinity;
        //   4. a range of zero width, `Some((5.0, 5.0))`. `hi - lo` is 0.0, which IS finite, so a
        //      width-only test passed it: the result was four rows all labelled `5.0000`, three of
        //      them phantoms, and every value in bucket 0 under `no_usable_range = false`. A finite
        //      width is not the same property as a usable one. Reached from the derived path too,
        //      when the flat-range expansion cannot expand: `f32::MAX - 0.5 == f32::MAX`.
        //
        // Reason 1 is NOT the clause deleted above. What was dead there was the redundant test
        // `!lo.is_finite() || !hi.is_finite()`, which `!(hi - lo).is_finite()` already subsumes --
        // the *case* is still live and still arrives here, which is what the field doc on
        // `no_usable_range` and this function's own doc comment both say. An earlier version of
        // this comment said "either of two reasons" and omitted it, which reads as though that
        // case were unhandled and invites adding back the fourth special-case arm the
        // consolidation exists to prevent. All four are pinned by
        // `four_distinct_reasons_reach_the_guard`, and the classification itself by
        // `the_span_classification_names_each_case_once` -- shared with `sparkline` and `line_svg`,
        // which each normalise against their own `hi - lo` and each got this wrong separately.
        no_usable_range = true;
        lo = 0.0;
        hi = 1.0;
    }
    let span = hi - lo;
    debug_assert!(
        span.is_finite(),
        "the validation above is what makes every width derivable"
    );
    let mut counts = vec![0usize; bins];
    let (mut skipped, mut below, mut above, mut unplaceable) = (0usize, 0usize, 0usize, 0usize);
    for &x in xs {
        if !x.is_finite() {
            skipped += 1;
            continue;
        }
        if no_usable_range {
            // Finite, but there is nowhere to put it. Counted rather than dropped into bucket 0.
            unplaceable += 1;
            continue;
        }
        if x < lo {
            below += 1;
            continue;
        }
        if x > hi {
            above += 1;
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
        below,
        above,
        no_usable_range,
        unplaceable,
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
    if classify_span(lo, hi) == Span::TooWide {
        // Both ends finite, the width between them not. Before this, every block came out as
        // BLOCKS[0]: two points divided by an infinite span and underflowed to 0, and the largest
        // float gave `inf / inf` = NaN, which `as usize` saturates to 0 as well. So
        // `sparkline(&[-f32::MAX, 0.0, f32::MAX])` drew the biggest float as the lowest bar.
        return "(range too wide to plot)".into();
    }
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

/// Does `name` sit under the dotted path `prefix`?
///
/// Segment-aware on purpose: a raw `starts_with` made `only("model.param")` also select
/// `model.parameters_backup.0`, quietly answering a question the caller had not asked. Names in a
/// snapshot are dotted paths, so `prefix` matches the whole name or a name that continues with a
/// `.`. `mismatched` entries carry trailing prose (`"w ([1] vs [2])"`), so only the leading token
/// is considered.
fn under(name: &str, prefix: &str) -> bool {
    let name = name.split(' ').next().unwrap_or(name);
    // Writing the separator is a natural way to spell a path prefix, and segment matching made
    // `only("model.param.")` match nothing at all -- a regression introduced by the fix for bare
    // prefixes. An empty prefix still means everything, as it did before.
    // Order matters here, and it is the whole fix. Stripping first and *then* testing for an
    // empty prefix meant `only(".")` became `only("")`, which means everything -- so a prefix
    // naming no path at all returned the entire diff and reported nothing unusual. Testing the
    // prefix as given first keeps "" meaning everything while "." matches nothing.
    //
    // I deleted an all-dots guard here once, because mutating it away left every test green. That
    // was wrong, and the mistake is worth keeping written down: a green mutation means dead *under
    // the tests you have*, not dead in general. The corpus simply had no name beginning with a dot.
    // Give it one -- `.hidden` -- and `only(".")` selects it without this guard. The mechanism is
    // the empty prefix, not a stripped name: `strip_suffix('.')` turns the prefix `"."` into `""`,
    // and `".hidden".strip_prefix("")` leaves `.hidden`, whose remainder starts with `'.'`, so the
    // last line matches. (An earlier version of this comment described the strip as happening to
    // the name, which is not what the code does.) So the guard was live all along and the test was
    // incomplete.
    //
    // The rule that follows: before deleting a guard a green mutation flagged, construct an input
    // that should reach it. If you cannot, it is dead. If you can and the tests still pass, the
    // tests are incomplete and the guard stays.
    if prefix.is_empty() {
        return true;
    }
    // A prefix of nothing but separators names no path.
    if prefix.chars().all(|c| c == '.') {
        return false;
    }
    let prefix = prefix.strip_suffix('.').unwrap_or(prefix);
    name == prefix || name.strip_prefix(prefix).is_some_and(|rest| rest.starts_with('.'))
}

/// How one entry changed between two snapshots.
#[derive(Clone, Debug)]
/// `#[non_exhaustive]`: this is an *output* type and it has already gained public fields once --
/// `unmeasurable` arrived after the fact. Marking it says so in the type system, so the next
/// field is not a breaking change for anyone downstream.
#[non_exhaustive]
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
    /// How many of the differences could not be measured at all, in either direction.
    ///
    /// `nonfinite` only looks at the *new* value, which left the mirror image of the bug it was
    /// added to fix: a tensor recovering from NaN (`[NaN, 1.0] -> [0.5, 1.0]`) has a difference of
    /// NaN, contributes nothing to `max_abs` or `rms`, and so reported `0.000e0` — a confident
    /// zero for a change nobody could measure, sorted below a tensor that moved by 1e-3. This
    /// counts `(p - q)` that is not finite whichever side the trouble is on, so the table can say
    /// it does not know instead of saying nothing happened.
    pub unmeasurable: usize,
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
/// `#[non_exhaustive]`: this is an *output* type and it has already gained public fields once --
/// `selected_nothing` and `identical_but_not_numbers` arrived after the fact. Marking it says so in the type system, so the next
/// field is not a breaking change for anyone downstream.
#[non_exhaustive]
pub struct Diff {
    /// Set by [`Diff::only`] when the prefix matched no entry at all. Distinct from an empty diff:
    /// one means "nothing differs", the other means "nothing was looked at". `to_text` used to
    /// print `identical: all 0 entries match bit for bit` for both, which reads as reassurance
    /// for a filter that selected nothing — a typo in the prefix came back as an all-clear.
    pub selected_nothing: Option<String>,
    pub changed: Vec<Change>,
    /// Entries that are bit-identical in both but hold a NaN or an infinity in both.
    ///
    /// The last place this module could stay silent about a dead tensor: a run that was already
    /// broken before the first of the two snapshots has nothing to *report as a change*, so it
    /// landed in `identical` and `to_text` said `all N entries match bit for bit` with no mention
    /// of the NaN. True, and useless. `diff` still reports changes rather than state -- that is
    /// `Stats`'s job -- but it can at least say which of the unchanged entries were never numbers.
    pub identical_but_not_numbers: Vec<String>,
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
    /// Nothing differs. False when [`Diff::only`] selected nothing: a filter that looked at no
    /// entries has not established that anything matches, and saying `true` there was the same
    /// all-clear-for-a-typo that `to_text` used to print.
    pub fn is_empty(&self) -> bool {
        self.selected_nothing.is_none()
            && self.changed.is_empty()
            && self.scalars_changed.is_empty()
            && self.mismatched.is_empty()
    }

    /// Did a [`Diff::only`] filter match no entries at all? Distinct from "nothing differs".
    pub fn selected_nothing(&self) -> Option<&str> {
        self.selected_nothing.as_deref()
    }

    /// Only the entries at or under the dotted path `prefix`.
    ///
    /// Matching is by whole path segment, so `only("model.param")` takes `model.param` itself and
    /// anything under `model.param.`, but not `model.parameters_backup.0`. One trailing `.` on
    /// `prefix` is ignored, so `only("model.param.")` means the same thing.
    ///
    /// A diff of a whole run is dominated by optimizer state — AdamW keeps two tensors per
    /// parameter, so `opt.m.*` and `opt.v.*` outnumber and outmove the weights and bury the
    /// question you usually asked, which is *which parameters did this continuation touch*.
    /// `diff.only("model.param")` is that question.
    pub fn only(&self, prefix: &str) -> Diff {
        let out = Diff {
            changed: self
                .changed
                .iter()
                .filter(|c| under(&c.name, prefix))
                .cloned()
                .collect(),
            identical: self.identical.iter().filter(|n| under(n, prefix)).cloned().collect(),
            scalars_changed: self
                .scalars_changed
                .iter()
                .filter(|(n, _, _)| under(n, prefix))
                .cloned()
                .collect(),
            mismatched: self.mismatched.iter().filter(|n| under(n, prefix)).cloned().collect(),
            identical_but_not_numbers: self
                .identical_but_not_numbers
                .iter()
                .filter(|n| under(n, prefix))
                .cloned()
                .collect(),
            selected_nothing: None,
        };
        if out.changed.is_empty()
            && out.identical.is_empty()
            && out.scalars_changed.is_empty()
            && out.mismatched.is_empty()
        {
            // Not the same thing as "everything matched", which is what to_text used to say.
            return Diff {
                selected_nothing: Some(prefix.to_string()),
                ..out
            };
        }
        out
    }

    pub fn to_text(&self, top: usize) -> String {
        let mut s = String::new();
        if let Some(prefix) = &self.selected_nothing {
            let _ = writeln!(
                s,
                "no entry is named `{prefix}` or starts with `{prefix}.` — nothing was compared"
            );
            return s;
        }
        if self.is_empty() {
            let _ = writeln!(s, "identical: all {} entries match bit for bit", self.identical.len());
            if !self.identical_but_not_numbers.is_empty() {
                let _ = writeln!(
                    s,
                    "...but {} of them are NaN or infinite in both, so \"unchanged\" here means \
                     the run was already broken before the first snapshot: {}",
                    self.identical_but_not_numbers.len(),
                    self.identical_but_not_numbers.join(", ")
                );
            }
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
        if !self.identical_but_not_numbers.is_empty() {
            let _ = writeln!(
                s,
                "\n**{} unchanged entries are NaN or infinite in both snapshots.** They are not \
                 changes, so they are not in the table below; they were already not numbers: {}",
                self.identical_but_not_numbers.len(),
                self.identical_but_not_numbers.join(", ")
            );
        }
        let unmeasured: usize = self
            .changed
            .iter()
            .filter(|c| c.unmeasurable > 0 && !c.blew_up())
            .count();
        if unmeasured > 0 {
            let _ = writeln!(
                s,
                "\n**{unmeasured} entries changed by an amount that could not be measured** (a \
                 difference of NaN, usually a value recovering from one). They are listed above \
                 the measurable changes, not below them."
            );
        }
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
                "| {} | {} | {} | {}/{} ({:.0}%) | {} |",
                c.name,
                // A row whose difference could not be measured must not print a size for it.
                if c.unmeasurable > 0 && c.max_abs == 0.0 {
                    "not measurable".to_string()
                } else if c.unmeasurable > 0 {
                    // Some elements were measurable and some were not, so this is a floor, not the
                    // largest change. Printing it bare claimed more than it knew.
                    format!(">={:.3e}", c.max_abs)
                } else {
                    format!("{:.3e}", c.max_abs)
                },
                if c.unmeasurable > 0 && c.rms == 0.0 {
                    "not measurable".to_string()
                } else if c.unmeasurable > 0 {
                    format!(">={:.3e}", c.rms)
                } else {
                    format!("{:.3e}", c.rms)
                },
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
                let mut unmeasurable = 0usize;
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
                    } else if p.to_bits() != q.to_bits() {
                        // The numbers differ but the difference is not a number. Counted so the
                        // row can report "not measurable" rather than a change of size zero.
                        unmeasurable += 1;
                    }
                }
                if moved == 0 {
                    if nonfinite > 0 {
                        out.identical_but_not_numbers.push(name.to_string());
                    }
                    out.identical.push(name.to_string());
                } else {
                    let n = xs.len().max(1) as f64;
                    out.changed.push(Change {
                        name: name.to_string(),
                        max_abs,
                        rms: (sum_sq / n).sqrt(),
                        moved,
                        nonfinite,
                        unmeasurable,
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
        // Blown up first, then anything whose change could not be measured, then by size. Both of
        // the first two would otherwise sort on an `rms` of zero and fall off the end of a
        // truncated table — a confident number standing in for an answer nobody has.
        .sort_by(|p, q| {
            q.blew_up()
                .cmp(&p.blew_up())
                .then((q.unmeasurable > 0).cmp(&(p.unmeasurable > 0)))
                .then(q.rms.total_cmp(&p.rms))
        });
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
    // `representable_span`, not `lo.is_finite() && hi.is_finite()`: the endpoints being finite is
    // not the property this needs. `-f32::MAX` and `f32::MAX` are both finite and their difference
    // is not, which made `(v - lo) / (hi - lo)` evaluate to `inf / inf` = NaN for the top point and
    // put a literal `NaN` into a path coordinate -- `<path d="M56.00,12.00 L-10.00,NaN ">`, which
    // is not a valid SVG document at all rather than a chart that happens to look wrong.
    //
    // When it is too wide there is nothing honest to draw: any scale that fits both ends collapses
    // every point onto one of them. The curve is dropped and a notice says so, which beats a
    // confident flat line at the bottom.
    // `drawable` is None when no scale exists that every point can be placed on. The widening of
    // a flat range is CHECKED rather than assumed: `f32::MAX + 1.0 == f32::MAX`, because 1.0 is far
    // below the ULP up there, so `(lo - 1.0, lo + 1.0)` does not widen a flat range at the limit of
    // the type at all. A single point at f32::MAX then divided 0.0 by 0.0 and wrote `M123.00,NaN`.
    // Found by the property test over nasty values, not by thinking about it.
    let drawable: Option<(f32, f32)> = match classify_span(lo, hi) {
        Span::Usable => Some((lo, hi)),
        // A flat series still gets a readable chart: one point, centred, with a unit of room --
        // but only if that unit survives being added.
        Span::Flat => {
            let widened = (lo - 1.0, hi + 1.0);
            (classify_span(widened.0, widened.1) == Span::Usable).then_some(widened)
        }
        Span::TooWide | Span::NothingFinite => None,
    };
    // Finite data that cannot be placed on any scale. All-NaN input needs no notice: there is
    // nothing to draw and the path loop skips every point anyway.
    let no_scale = drawable.is_none() && lo.is_finite() && hi.is_finite();
    let (lo, hi) = drawable.unwrap_or((0.0, 1.0));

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

    if no_scale {
        let _ = writeln!(
            s,
            "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" fill=\"#9b2c2c\">\
             no usable range to plot</text>",
            pad_l + plot_w / 2.0,
            pad_t + plot_h / 2.0,
        );
    }

    for (si, (label, xs)) in series.iter().enumerate() {
        let colour = COLOURS[si % COLOURS.len()];
        // Break the path at each non-finite point, so a gap is a gap.
        let mut path = String::new();
        let mut pen_down = false;
        for (i, &v) in xs.iter().enumerate() {
            // `no_scale` drops every point rather than emitting a coordinate derived from an
            // infinite span. Checked here as well as at the range, because this is the line that
            // actually writes the number into the document.
            if !v.is_finite() || no_scale {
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

/// What kind of range `lo .. hi` is, as one classification both plotters share.
///
/// The property is about the **width**, not the endpoints. That distinction is the whole lesson of
/// `histogram`, which cost four rounds to learn: `-f32::MAX` and `f32::MAX` are both perfectly
/// finite and their difference overflows to infinity, so a guard reading
/// `lo.is_finite() && hi.is_finite()` passes and every value derived from the span is then NaN.
///
/// This is an enum rather than a pair of predicates because the first attempt here *was* two
/// predicates, and `!representable_span(..)` immediately read a flat range as a too-wide one --
/// `sparkline(&[3.0, 3.0])` started reporting "range too wide to plot". A fix for a defect class
/// that contains a fresh instance of the same class is the thing this module keeps being caught
/// by, so the four cases are named once and matched exhaustively instead.
///
/// `histogram` does its own validation in one place and guarantees finiteness downstream;
/// `sparkline` and `line_svg` each normalise against their own `hi - lo`, so they share this.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Span {
    /// `hi > lo` and `hi - lo` is finite: everything downstream can divide by it.
    Usable,
    /// Both ends finite with no positive width (`hi <= lo`): a real range, just nothing to scale
    /// against. Callers differ on what to draw, so this is reported rather than decided here.
    /// Reversed is folded in here too -- both plotters derive `lo`/`hi` from a min/max pass so it
    /// should not arise, and classifying it as usable would mean dividing by a negative span.
    Flat,
    /// Both ends finite, their difference not. No scale fits both, so there is nothing to draw.
    TooWide,
    /// No finite ends to begin with.
    NothingFinite,
}

fn classify_span(lo: f32, hi: f32) -> Span {
    if !lo.is_finite() || !hi.is_finite() {
        Span::NothingFinite
    } else if hi <= lo {
        Span::Flat
    } else if !(hi - lo).is_finite() {
        Span::TooWide
    } else {
        Span::Usable
    }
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

    // ---- Reporting "I cannot tell you" instead of a confident number ----------------------
    //
    // Every test below pins a case where this module used to answer with a number, or with
    // reassurance, for a question it had no answer to. Each was verified by breaking its fix and
    // watching the test go red; the mutation is named in each comment.

    #[test]
    fn an_explicit_range_counts_outliers_instead_of_filing_them_in_the_edge_buckets() {
        // Mutation: restore the old `.clamp(0, bins - 1)` placement so out-of-range values fall
        // into the edge buckets -> `below`/`above` go to 0 and `counts` becomes [2, 0, 1, 2].
        let h = histogram(&[0.1, 0.5, 0.9, 1e10, -1e10], 4, Some((0.0, 1.0)));
        assert_eq!(h.below, 1, "-1e10 is below the window, not in its first bucket");
        assert_eq!(h.above, 1, "1e10 is above the window, not in its last bucket");
        assert_eq!(h.skipped, 0, "both are finite, so neither is 'skipped'");
        assert_eq!(
            h.counts.iter().sum::<usize>(),
            3,
            "only the three in-window values are bucketed"
        );
        let text = h.to_text(10);
        assert!(text.contains("below"), "the report has to say they were there: {text}");
        assert!(text.contains("above"), "the report has to say they were there: {text}");
    }

    #[test]
    fn an_explicit_range_still_includes_both_endpoints() {
        // The guard is `x < lo` / `x > hi`, so a value sitting exactly on an edge is in range.
        let h = histogram(&[0.0, 1.0], 4, Some((0.0, 1.0)));
        assert_eq!((h.below, h.above), (0, 0));
        assert_eq!(h.counts.iter().sum::<usize>(), 2);
    }

    #[test]
    fn a_reversed_range_is_sorted_rather_than_rejecting_everything() {
        // Mutation: drop the `Some((a, b)) if b < a => (b, a)` arm so the reversed pair is used as
        // given
        // -> span is negative, every value reads as below `lo`, and counts sums to 0.
        let h = histogram(&[0.25, 0.75], 4, Some((1.0, 0.0)));
        assert_eq!((h.lo, h.hi), (0.0, 1.0));
        assert_eq!(h.counts.iter().sum::<usize>(), 2);
    }

    #[test]
    fn a_histogram_of_nothing_finite_says_so_instead_of_labelling_rows_nan() {
        // Mutation: remove `!(hi - lo).is_finite()` from the validation condition -> lo and hi stay
        // NaN and every row label prints NaN. (This comment used to name an endpoint check, which
        // review showed could not fire once the arms were consolidated.)
        let h = histogram(&[f32::NAN, f32::INFINITY], 4, None);
        assert!(h.no_usable_range);
        assert_eq!(h.unplaceable, 0, "nothing finite was there to be unplaceable");
        assert_eq!(h.skipped, 2);
        assert!(
            h.lo.is_finite() && h.hi.is_finite(),
            "placeholder edges must still be printable"
        );
        assert!(h.to_text(10).contains("no usable bucket edges"));
        assert!(!h.to_text(10).contains("NaN |"), "no NaN row labels");
    }

    #[test]
    fn a_difference_that_cannot_be_measured_is_not_reported_as_zero() {
        // The mirror of the blow-up bug: a tensor RECOVERING from NaN has a difference of NaN,
        // which contributes nothing to max_abs or rms, so it used to print 0.000e0 and sort below
        // a tensor that moved by 1e-3 -- the row a truncated table drops.
        //
        // Mutation: delete the `else if p.to_bits() != q.to_bits()` arm that counts it -> the
        // recovering tensor sorts second and prints 0.000e0.
        let mut a = Snapshot::new();
        let mut b = Snapshot::new();
        a.put_tensor("recovered", &Tensor::from_vec(vec![f32::NAN, 1.0], &[2]));
        b.put_tensor("recovered", &Tensor::from_vec(vec![0.5, 1.0], &[2]));
        a.put_tensor("small_mover", &Tensor::from_vec(vec![1.0, 1.0], &[2]));
        b.put_tensor("small_mover", &Tensor::from_vec(vec![1.001, 1.0], &[2]));
        let d = diff(&a, &b);

        let rec = d.changed.iter().find(|c| c.name == "recovered").expect("present");
        assert_eq!(rec.unmeasurable, 1, "the NaN - 0.5 difference is not a number");
        assert!(!rec.blew_up(), "it recovered; nothing here is non-finite afterwards");
        assert_eq!(rec.max_abs, 0.0, "there is genuinely no measurable change to report");

        assert_eq!(
            d.changed[0].name, "recovered",
            "an unmeasurable change sorts above a measured one"
        );

        // And it survives the truncation that hid the original bug.
        let text = d.to_text(1);
        assert!(text.contains("recovered"), "must survive to_text(1): {text}");
        assert!(
            text.contains("not measurable"),
            "must not print a size it does not have: {text}"
        );
        assert!(
            !text.contains("0.000e0"),
            "0.000e0 is the lie this test exists to catch: {text}"
        );
    }

    #[test]
    fn a_blow_up_still_outranks_an_unmeasurable_change() {
        // Ordering between the two new categories: becoming a NaN is worse than recovering from
        // one, so blew_up stays the first sort key.
        let mut a = Snapshot::new();
        let mut b = Snapshot::new();
        a.put_tensor("recovered", &Tensor::from_vec(vec![f32::NAN, 1.0], &[2]));
        b.put_tensor("recovered", &Tensor::from_vec(vec![0.5, 1.0], &[2]));
        a.put_tensor("blew_up", &Tensor::from_vec(vec![1.0, 1.0], &[2]));
        b.put_tensor("blew_up", &Tensor::from_vec(vec![f32::NAN, 1.0], &[2]));
        let d = diff(&a, &b);
        assert_eq!(d.changed[0].name, "blew_up");
        assert_eq!(d.changed[1].name, "recovered");
    }

    #[test]
    fn a_filter_that_selected_nothing_does_not_report_an_all_clear() {
        // Mutation: drop the `selected_nothing` branch in to_text -> this prints
        // "identical: all 0 entries match bit for bit", which is reassurance for a typo.
        let mut a = Snapshot::new();
        let mut b = Snapshot::new();
        a.put_tensor("model.param.0", &Tensor::from_vec(vec![1.0], &[1]));
        b.put_tensor("model.param.0", &Tensor::from_vec(vec![2.0], &[1]));
        let d = diff(&a, &b);

        let typo = d.only("model.params");
        assert_eq!(typo.selected_nothing.as_deref(), Some("model.params"));
        let text = typo.to_text(5);
        assert!(text.contains("nothing was compared"), "got: {text}");
        assert!(
            !text.contains("match bit for bit"),
            "an empty selection is not an all-clear: {text}"
        );

        // A prefix that does match must not be marked as selecting nothing.
        let real = d.only("model.param");
        assert_eq!(real.selected_nothing, None);
        assert_eq!(real.changed.len(), 1);
    }

    #[test]
    fn only_matches_whole_path_segments_not_bare_prefixes() {
        // Mutation: put `starts_with` back in `under` -> model.parameters_backup.0 is selected by
        // only("model.param") and the count below becomes 2.
        let mut a = Snapshot::new();
        let mut b = Snapshot::new();
        a.put_tensor("model.param.0", &Tensor::from_vec(vec![1.0], &[1]));
        b.put_tensor("model.param.0", &Tensor::from_vec(vec![2.0], &[1]));
        a.put_tensor("model.parameters_backup.0", &Tensor::from_vec(vec![1.0], &[1]));
        b.put_tensor("model.parameters_backup.0", &Tensor::from_vec(vec![9.0], &[1]));
        let d = diff(&a, &b);

        let only = d.only("model.param");
        assert_eq!(
            only.changed.len(),
            1,
            "parameters_backup is a different path, not a longer one"
        );
        assert_eq!(only.changed[0].name, "model.param.0");
        // The exact name is still its own match.
        assert_eq!(d.only("model.param.0").changed.len(), 1);
    }

    #[test]
    fn abs_max_of_nothing_finite_is_not_zero() {
        // Mutation: return plain `abs_max` -> this reads 0.0, the most reassuring number
        // available, for a tensor with nothing left in it. Its siblings all go NaN.
        let st = Stats::of(&[f32::INFINITY, f32::NEG_INFINITY, f32::NAN]);
        assert!(
            st.abs_max.is_nan(),
            "largest absolute value of nothing finite is not 0.0"
        );
        assert!(st.mean.is_nan() && st.std.is_nan() && st.rms.is_nan(), "siblings agree");
        // A single finite value still reports normally.
        assert_eq!(Stats::of(&[f32::NAN, -3.5]).abs_max, 3.5);
    }

    #[test]
    fn a_non_finite_range_has_no_usable_edges_and_says_so() {
        // The fix for out-of-range clamping reintroduced the same bug one match arm away: with an
        // infinite or NaN edge, span is non-finite, every t is NaN, and `(NaN as isize)` saturates
        // to 0, so every value landed in bucket 0 with a confident count under NaN row labels and
        // no notice whatsoever. Measured before fixing: counts=[3,0,0,0], below=0, above=0,
        // skipped=0.
        //
        // Mutation: remove `!(hi - lo).is_finite()` from the validation condition -> counts goes
        // back to [3,0,0,0] and the NaN-label assertion fails. (This comment used to name a
        // separate endpoint arm that no longer exists; a non-finite endpoint makes the width
        // non-finite too, so one clause covers both.)
        for range in [
            (0.0f32, f32::INFINITY),
            (f32::NEG_INFINITY, f32::INFINITY),
            (f32::NAN, f32::NAN),
            (f32::NAN, 1.0),
        ] {
            let h = histogram(&[0.0, 1.0, 5.0], 4, Some(range));
            assert!(h.no_usable_range, "{range:?} has no usable edges");
            assert_eq!(h.unplaceable, 3, "{range:?}: all three finite values are unplaceable");
            assert_eq!(h.counts.iter().sum::<usize>(), 0, "{range:?}: nothing may be bucketed");
            let text = h.to_text(10);
            assert!(text.contains("no usable bucket edges"), "{range:?}: {text}");
            assert!(
                !text.contains("NaN |"),
                "{range:?} must not print NaN row labels: {text}"
            );
        }
    }

    #[test]
    fn a_shared_range_from_a_dead_tensor_does_not_silently_bucket_everything() {
        // Not contrived: `Some((st.min, st.max))` is the obvious way to pin one range across
        // several tensors, and Stats::min/max are NaN as soon as a tensor has nothing finite in
        // it — which is exactly when you are looking.
        let dead = Stats::of(&[f32::INFINITY, f32::NAN]);
        let h = histogram(&[0.0, 1.0, 5.0], 4, Some((dead.min, dead.max)));
        assert!(h.no_usable_range);
        assert_eq!(h.counts.iter().sum::<usize>(), 0);
    }

    #[test]
    fn every_input_value_is_accounted_for_exactly_once() {
        // The property that makes the counters trustworthy: nothing is double-counted and nothing
        // disappears, whichever path the range took.
        /// Input values, and the range to bucket them with.
        type Case = (&'static [f32], Option<(f32, f32)>);
        let cases: [Case; 6] = [
            (&[0.1, 0.5, 0.9, 1e10, -1e10, f32::NAN], Some((0.0, 1.0))),
            (&[1.0, 2.0, 3.0], None),
            (&[f32::NAN, f32::INFINITY], None),
            (&[], None),
            (&[0.0, 1.0, 5.0], Some((0.0, f32::INFINITY))),
            (&[7.0, 7.0], Some((7.0, 7.0))),
        ];
        for (xs, range) in cases {
            let h = histogram(xs, 4, range);
            let total = h.counts.iter().sum::<usize>() + h.below + h.above + h.skipped + h.unplaceable;
            assert_eq!(total, xs.len(), "{xs:?} with {range:?} lost or duplicated a value");
        }
    }

    #[test]
    fn a_selection_that_looked_at_nothing_is_not_empty() {
        // to_text was fixed but is_empty() was not, so a programmatic caller still got an
        // all-clear for a typo — the same bug one layer down.
        //
        // Mutation: drop `self.selected_nothing.is_none() &&` from is_empty -> this reads true.
        let mut a = Snapshot::new();
        let mut b = Snapshot::new();
        a.put_tensor("model.param.0", &Tensor::from_vec(vec![1.0], &[1]));
        b.put_tensor("model.param.0", &Tensor::from_vec(vec![1.0], &[1]));
        let d = diff(&a, &b);
        assert!(d.is_empty(), "genuinely identical, so empty");
        assert!(
            !d.only("model.params").is_empty(),
            "a filter that selected nothing has not established that anything matches"
        );
        assert_eq!(d.only("model.params").selected_nothing(), Some("model.params"));
        assert_eq!(d.only("model.param").selected_nothing(), None);
    }

    #[test]
    fn a_trailing_dot_on_a_prefix_means_the_same_thing() {
        // Segment matching made only("model.param.") match nothing — a regression introduced by
        // the fix for bare prefixes, which is the shape this whole PR is about.
        let mut a = Snapshot::new();
        let mut b = Snapshot::new();
        a.put_tensor("model.param.0", &Tensor::from_vec(vec![1.0], &[1]));
        b.put_tensor("model.param.0", &Tensor::from_vec(vec![2.0], &[1]));
        let d = diff(&a, &b);
        assert_eq!(
            d.only("model.param.").changed.len(),
            1,
            "a written separator is still a prefix"
        );
        assert_eq!(d.only("model.param").changed.len(), 1);
        assert_eq!(d.only("").changed.len(), 1, "an empty prefix still means everything");
    }

    #[test]
    fn a_partly_measurable_change_is_marked_as_a_floor() {
        // One element unmeasurable and one measurable: max_abs is a lower bound, and printing it
        // bare claimed to be the largest change when it was only the largest measurable one.
        //
        // Mutation: remove the `else if c.unmeasurable > 0` arm -> the table prints 8.000e0 with
        // no marker.
        let mut a = Snapshot::new();
        let mut b = Snapshot::new();
        a.put_tensor("partly", &Tensor::from_vec(vec![f32::NAN, 1.0], &[2]));
        b.put_tensor("partly", &Tensor::from_vec(vec![0.5, 9.0], &[2]));
        let d = diff(&a, &b);
        let c = &d.changed[0];
        assert_eq!(c.unmeasurable, 1);
        assert_eq!(c.max_abs, 8.0, "the measurable element really did move by 8");
        let text = d.to_text(5);
        assert!(text.contains(">=8.000e0"), "a floor has to be marked as one: {text}");
    }

    #[test]
    fn a_tensor_that_was_already_dead_is_not_reported_as_merely_identical() {
        // The last place this module could stay silent: a run broken before the first snapshot has
        // no change to report, so it landed in `identical` and to_text said "all N entries match
        // bit for bit" with no mention of the NaN. True, and useless.
        //
        // Mutation: drop the `if nonfinite > 0` push -> both assertions on
        // identical_but_not_numbers fail and the text says only "match bit for bit".
        let mut a = Snapshot::new();
        let mut b = Snapshot::new();
        a.put_tensor("dead", &Tensor::from_vec(vec![f32::NAN, 1.0], &[2]));
        b.put_tensor("dead", &Tensor::from_vec(vec![f32::NAN, 1.0], &[2]));
        a.put_tensor("fine", &Tensor::from_vec(vec![1.0, 2.0], &[2]));
        b.put_tensor("fine", &Tensor::from_vec(vec![1.0, 2.0], &[2]));
        let d = diff(&a, &b);

        assert_eq!(d.identical.len(), 2, "both really are bit-identical");
        assert_eq!(d.identical_but_not_numbers, vec!["dead".to_string()]);
        let text = d.to_text(5);
        assert!(text.contains("already broken before the first snapshot"), "got: {text}");
        assert!(text.contains("dead"), "it has to name which one: {text}");
    }

    #[test]
    fn a_range_wider_than_f32_has_no_usable_edges_either() {
        // Both endpoints finite, the span between them not: f32::MAX - -f32::MAX overflows to
        // infinity, so every t is NaN and `(NaN as isize)` saturates to 0. Measured before fixing:
        // counts=[3,0,0,0] with no_usable_range false and no notice -- the same bug a third time,
        // inside the fix for the second variant, because the guard checked the endpoints instead
        // of the width.
        //
        // Mutation: drop the `!span.is_finite()` guard -> counts goes back to [3,0,0,0] and
        // no_usable_range reads false.
        let h = histogram(&[-1e30, 0.0, 1e30], 4, Some((-f32::MAX, f32::MAX)));
        assert!(h.no_usable_range, "a range this wide has no usable edges");
        assert_eq!(h.unplaceable, 3);
        assert_eq!(h.counts.iter().sum::<usize>(), 0);
        let text = h.to_text(10);
        assert!(text.contains("no usable bucket edges"));
        // The assertion this test was missing, in the PR about tests that are one assertion away
        // from the bug: its sibling checks for NaN labels and this one did not, which is exactly
        // how `to_text`'s unguarded width survived three rounds.
        assert!(!text.contains("NaN |"), "no NaN row labels: {text}");
        assert!(!text.contains("inf |"), "and no infinite ones either: {text}");

        // A merely enormous but representable span still works.
        let ok = histogram(&[-1e38, 0.0, 1e38], 4, Some((-1e38, 1e38)));
        assert!(!ok.no_usable_range, "2e38 is finite, so these buckets are real");
        assert_eq!(ok.counts.iter().sum::<usize>(), 3);
    }

    #[test]
    fn the_span_classification_names_each_case_once() {
        // The four cases, including the two that a single `is_finite` test on the endpoints
        // cannot tell apart. Flat and TooWide are the pair that a negated predicate collapsed.
        assert_eq!(classify_span(0.0, 1.0), Span::Usable);
        assert_eq!(classify_span(-1e38, 1e38), Span::Usable, "2e38 is representable");
        assert_eq!(classify_span(3.0, 3.0), Span::Flat);
        assert_eq!(classify_span(5.0, 4.0), Span::Flat, "reversed has no positive width");
        assert_eq!(classify_span(-f32::MAX, f32::MAX), Span::TooWide);
        assert_eq!(classify_span(f32::NAN, 1.0), Span::NothingFinite);
        assert_eq!(classify_span(0.0, f32::INFINITY), Span::NothingFinite);
    }

    #[test]
    fn sparkline_refuses_a_range_wider_than_f32_rather_than_drawing_it_lowest() {
        // Measured before the fix: "\u{2581}\u{2581}\u{2581}" -- the largest finite float drawn as the
        // lowest bar. Two points underflowed to 0 against an infinite span and the top one gave
        // `inf / inf` = NaN, which `as usize` saturates to 0 as well, so all three agreed.
        assert_eq!(sparkline(&[-f32::MAX, 0.0, f32::MAX]), "(range too wide to plot)");

        // The controls, which are what the first version of this fix broke: a flat series is not
        // a too-wide one, and an ordinary series must be untouched.
        assert_eq!(sparkline(&[3.0, 3.0]), "\u{2581}\u{2581}", "flat is not too wide");
        assert_eq!(sparkline(&[0.0, 1.0, 2.0]), "\u{2581}\u{2585}\u{2588}");
        assert_eq!(sparkline(&[f32::NAN]), "(nothing finite to plot)");
        // A merely enormous but representable span still draws.
        assert_eq!(sparkline(&[-1e38, 0.0, 1e38]), "\u{2581}\u{2585}\u{2588}");
    }

    #[test]
    fn a_sparkline_is_always_one_character_per_point_or_an_honest_message() {
        // The same property sweep as line_svg, because sparkline normalises against its own
        // `hi - lo` and so can fail the same way. Either every point gets a glyph, or the result
        // is a parenthesised message -- never a glyph that misrepresents the value.
        let nasty = [
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            f32::MAX,
            -f32::MAX,
            f32::MIN_POSITIVE,
            1e38,
            -1e38,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        for &a in &nasty {
            for &b in &nasty {
                let xs = [a, b, a];
                let out = sparkline(&xs);
                if out.starts_with('(') {
                    assert!(out.ends_with(')'), "a message must be a whole message: {out:?}");
                } else {
                    assert_eq!(
                        out.chars().count(),
                        xs.len(),
                        "one character per point for {xs:?}, got {out:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn line_svg_never_writes_a_non_finite_coordinate() {
        // The property, not the one input that prompted it. Every coordinate in the document has
        // to be a number, because `<path d="M56.00,12.00 L-10.00,NaN">` is not a chart that looks
        // wrong -- it is not a valid SVG document, which is a different and worse failure than the
        // "blank chart" this was first described as.
        let nasty = [
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            f32::MAX,
            -f32::MAX,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            1e38,
            -1e38,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        let mut checked = 0;
        for &a in &nasty {
            for &b in &nasty {
                for series in [vec![a], vec![a, b], vec![a, b, a]] {
                    let svg = line_svg(&[("s", &series[..])], 300, 120, "t");
                    assert!(!svg.contains("NaN"), "NaN coordinate from {series:?}:\n{svg}");
                    // "inf" would also be invalid, and `escape` does not touch numbers.
                    assert!(!svg.contains("inf"), "infinite coordinate from {series:?}:\n{svg}");
                    assert!(svg.ends_with("</svg>\n"));
                    checked += 1;
                }
            }
        }
        assert_eq!(checked, nasty.len() * nasty.len() * 3);
    }

    #[test]
    fn line_svg_says_why_the_curve_is_missing_when_it_cannot_scale() {
        let wide = line_svg(&[("s", &[-f32::MAX, f32::MAX][..])], 300, 120, "t");
        assert!(wide.contains("no usable range to plot"), "{wide}");
        // The curve is dropped rather than drawn at an invented scale.
        assert!(!wide.contains("<path d=\"M"), "a path was still emitted: {wide}");

        // The other way in, which is not a wide range at all: one point at the top of the type,
        // where the flat-range widening cannot widen anything.
        let at_limit = line_svg(&[("s", &[f32::MAX][..])], 300, 120, "t");
        assert!(at_limit.contains("no usable range to plot"), "{at_limit}");
        assert!(!at_limit.contains("NaN"), "{at_limit}");

        // And the notice must not appear on a chart that is perfectly drawable, or it would be
        // noise on every ordinary plot.
        let fine = line_svg(&[("s", &[0.0, 1.0, 2.0][..])], 300, 120, "t");
        assert!(!fine.contains("no usable range"), "{fine}");
        assert!(
            fine.contains("<path d=\"M"),
            "the ordinary chart lost its curve: {fine}"
        );
    }

    #[test]
    fn four_distinct_reasons_reach_the_guard() {
        // The guard is one line with one condition, but four different situations arrive at it,
        // and a comment above it once named only two. This pins the count so the prose cannot
        // drift from the code again: if a fifth way in appears, or one of these stops arriving,
        // this test is the thing that notices.
        //
        // They are distinct in what is wrong, not just in how they are spelled: in (1) the data
        // is entirely finite and the caller supplied the bad edge, and in (3) both edges are
        // finite and only their difference is not. Neither reduces to (2).

        // 1. Explicit range, non-finite endpoint. The values are ordinary finite numbers.
        let explicit = histogram(&[1.0, 2.0], 4, Some((0.0, f32::INFINITY)));
        assert!(explicit.no_usable_range, "an infinite endpoint leaves no usable edges");
        assert_eq!(
            explicit.unplaceable, 2,
            "both values are finite and both are unplaceable"
        );
        assert_eq!(explicit.skipped, 0, "nothing in the input was non-finite");

        // 2. Derived range with nothing finite to derive it from.
        let derived = histogram(&[f32::NAN, f32::INFINITY], 4, None);
        assert!(derived.no_usable_range, "Stats::min/max are NaN here");
        assert_eq!(derived.skipped, 2, "both values are non-finite, so both are skipped");
        assert_eq!(derived.unplaceable, 0, "nothing finite was left to be unplaceable");

        // 3. Finite endpoints whose difference overflows.
        let wide = histogram(&[0.0], 4, Some((-f32::MAX, f32::MAX)));
        assert!(wide.no_usable_range, "the span overflows even though the ends do not");
        assert_eq!(wide.unplaceable, 1);

        // 4. Zero width. `hi - lo` is 0.0 and therefore finite, so a width-only test let this
        // through: measured before the fix as counts=[3,0,0,0] with four rows all labelled
        // `5.0000` and no_usable_range reading false.
        let flat = histogram(&[5.0, 5.0, 5.0], 4, Some((5.0, 5.0)));
        assert!(flat.no_usable_range, "a zero-width range has no usable edges");
        assert_eq!(flat.unplaceable, 3);
        let text = flat.to_text(10);
        assert!(
            text.lines().filter(|l| l.contains("5.0000")).count() <= 1,
            "phantom rows are back: {text}"
        );

        // In every case nothing is bucketed and the text says so rather than inventing a bucket.
        for h in [&explicit, &derived, &wide, &flat] {
            assert_eq!(h.counts.iter().sum::<usize>(), 0);
            assert!(h.to_text(10).contains("no usable bucket edges"));
        }
    }

    #[test]
    fn a_prefix_made_only_of_dots_selects_nothing_not_everything() {
        // only(".") returned the WHOLE diff with selected_nothing = None, because stripping the
        // trailing dot left an empty string and an empty prefix means everything. A prefix that
        // is empty only after stripping names no path.
        //
        // Mutation: drop the all-dots check in `under` -> only(".") returns every entry.
        let mut a = Snapshot::new();
        let mut b = Snapshot::new();
        a.put_tensor("model.param.0", &Tensor::from_vec(vec![1.0], &[1]));
        b.put_tensor("model.param.0", &Tensor::from_vec(vec![2.0], &[1]));
        // A name beginning with a dot is the input the deleted guard needed and the corpus
        // lacked: without it every mutation of that guard looked green.
        a.put_tensor(".hidden", &Tensor::from_vec(vec![1.0], &[1]));
        b.put_tensor(".hidden", &Tensor::from_vec(vec![2.0], &[1]));
        let d = diff(&a, &b);
        for p in [".", "..", "..."] {
            let sel = d.only(p);
            assert_eq!(sel.changed.len(), 0, "`{p}` names no path");
            assert_eq!(
                sel.selected_nothing(),
                Some(p),
                "`{p}` selected nothing, and must say so"
            );
        }
        // The genuinely empty prefix still means everything, including the dotted name.
        assert_eq!(d.only("").changed.len(), 2);
    }

    #[test]
    fn a_histogram_always_holds_edges_a_width_can_come_from() {
        // The invariant that makes the type safe to read, and the thing four separate patches were
        // each a local approximation of. Every path through the range logic, including the ones
        // that produced the first four bugs, must leave finite edges and a finite span -- so that
        // nothing downstream, here or in to_text, has to check.
        //
        // Mutation: remove the `lo = 0.0; hi = 1.0;` reset in the validation block -> the
        // non-finite cases below leave NaN or infinite edges and the span assertion fails.
        let ranges = [
            None,
            Some((0.0f32, 1.0f32)),
            Some((1.0, 0.0)),
            Some((0.0, f32::INFINITY)),
            Some((f32::NEG_INFINITY, f32::INFINITY)),
            Some((f32::NAN, f32::NAN)),
            Some((f32::NAN, 1.0)),
            Some((-f32::MAX, f32::MAX)),
            Some((7.0, 7.0)),
        ];
        let inputs: [&[f32]; 4] = [&[0.0, 1.0, 5.0], &[], &[f32::NAN, f32::INFINITY], &[-1e30, 0.0, 1e30]];
        for xs in inputs {
            for r in ranges {
                let h = histogram(xs, 4, r);
                assert!(h.lo.is_finite(), "{xs:?} {r:?}: lo must be finite, got {}", h.lo);
                assert!(h.hi.is_finite(), "{xs:?} {r:?}: hi must be finite, got {}", h.hi);
                assert!((h.hi - h.lo).is_finite(), "{xs:?} {r:?}: the span must be finite");
                // And the labels that come out of it are real numbers.
                let text = h.to_text(10);
                assert!(!text.contains("NaN |"), "{xs:?} {r:?}: NaN row label in {text}");
                assert!(!text.contains("inf |"), "{xs:?} {r:?}: infinite row label in {text}");
                // Accounting still balances on every one of these paths.
                let total = h.counts.iter().sum::<usize>() + h.below + h.above + h.skipped + h.unplaceable;
                assert_eq!(total, xs.len(), "{xs:?} {r:?}: lost or duplicated a value");
            }
        }
    }
}
