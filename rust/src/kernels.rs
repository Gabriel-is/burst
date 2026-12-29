//! Lesson 7: speed. The math is unchanged; only the order of the work is.
//!
//! Every function here works on plain row-major slices. The tensor code makes its inputs
//! contiguous first (a cheap copy next to the multiply itself), so the hot loops never
//! touch strides.
//!
//! Three ideas, in order of how much they buy:
//! 1. **Walk memory in order.** In c[i][j] += a[i][p] · b[p][j], loop i, then p, then j. The
//!    innermost loop then reads a row of b and writes a row of c side by side, one step at a
//!    time. The CPU fetches memory in 64-byte lines, so stepping in order uses every byte it
//!    fetched. The compiler can also turn a loop like that into SIMD instructions (NEON on the
//!    M6), doing 4 multiply-adds per instruction.
//! 2. **Reuse what's already loaded.** Each row of b is fetched once and used for 4 rows of a
//!    (register blocking), so memory traffic drops by about 4x.
//! 3. **Use every core.** Split the rows of c between threads. Each output row is computed by
//!    exactly one thread, in the same order every time, so the answer is bit-for-bit identical
//!    however many threads run. Many GPU kernels split the inner sum across threads instead,
//!    which changes the rounding from run to run: one source of "nondeterministic" PyTorch results.

use std::thread;

/// Below this many multiply-adds, starting threads costs more than it saves.
const PARALLEL_WORK: usize = 1 << 18;

thread_local! {
    /// The largest number of pieces any kernel on this thread has actually split work into
    /// since [`take_widest_split`]. A determinism check that claims to compare 1 thread against
    /// many has to be able to prove it ran multithreaded at all — otherwise it compares
    /// single-threaded against single-threaded and cannot fail.
    ///
    /// This counts the chunks that were **spawned**, not the thread count that was asked for.
    /// They differ: `rows_each` is rounded up to a multiple of 4, so a matmul with few rows and
    /// a large k·n can ask for 12 threads and get one chunk. Recording the intention would be
    /// this counter telling the same kind of lie the check exists to catch.
    static WIDEST_SPLIT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Note that `pieces` units of work ran side by side.
fn note_split(pieces: usize) {
    WIDEST_SPLIT.with(|c| c.set(c.get().max(pieces)));
}

/// The widest split actually used since the last call, then reset to 0. `1` means every kernel
/// ran on one thread; `0` means no kernel ran at all.
///
/// A measurement channel for [`crate::determinism::audit`], not something to build on: reading
/// it resets it, so two readers on one thread would take each other's answers.
#[doc(hidden)]
pub fn take_widest_split() -> usize {
    WIDEST_SPLIT.with(|c| c.replace(0))
}

fn threads_for(work: usize, max_split: usize) -> usize {
    if work < PARALLEL_WORK {
        return 1;
    }
    // A pinned count (see [`crate::determinism::pin_threads`]) wins over asking the machine, so
    // the row partition is the same on a 4-core box and a 16-core one. The *answer* does not
    // depend on this either way — each output row is summed by one thread in index order — but
    // pinning it means a divergence can never be blamed on the core count.
    let cores = crate::determinism::pinned_threads()
        .unwrap_or_else(|| thread::available_parallelism().map(|n| n.get()).unwrap_or(1));
    cores.min(max_split).max(1)
}

/// The lesson 1 triple loop, on slices, for comparison. Loop order i, j, p: the inner loop
/// jumps down a column of b, a whole row's width at each step.
pub fn matmul_naive(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0;
            for p in 0..k {
                acc += a[i * k + p] * b[p * n + j];
            }
            c[i * n + j] = acc;
        }
    }
    c
}

/// c[rows, n] += a[rows, k] · b[k, n], four rows of a at a time.
fn matmul_rows(a: &[f32], b: &[f32], c: &mut [f32], k: usize, n: usize) {
    let rows = c.len() / n;
    let mut i = 0;
    while i + 4 <= rows {
        let (c0, rest) = c[i * n..(i + 4) * n].split_at_mut(n);
        let (c1, rest) = rest.split_at_mut(n);
        let (c2, c3) = rest.split_at_mut(n);
        for p in 0..k {
            let (x0, x1, x2, x3) = (a[i * k + p], a[(i + 1) * k + p], a[(i + 2) * k + p], a[(i + 3) * k + p]);
            let brow = &b[p * n..(p + 1) * n];
            for j in 0..n {
                let bv = brow[j];
                c0[j] += x0 * bv;
                c1[j] += x1 * bv;
                c2[j] += x2 * bv;
                c3[j] += x3 * bv;
            }
        }
        i += 4;
    }
    for i in i..rows {
        let crow = &mut c[i * n..(i + 1) * n];
        for p in 0..k {
            let x = a[i * k + p];
            for (cv, &bv) in crow.iter_mut().zip(&b[p * n..(p + 1) * n]) {
                *cv += x * bv;
            }
        }
    }
}

/// c[m, n] = a[m, k] · b[k, n].
pub fn matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    if m == 0 || n == 0 {
        return c;
    }
    let threads = threads_for(m * k * n, m.div_ceil(4));
    if threads <= 1 {
        note_split(1);
        matmul_rows(a, b, &mut c, k, n);
        return c;
    }
    // Hand each thread a block of whole rows (a multiple of 4, to keep the blocking intact).
    let rows_each = m.div_ceil(threads).div_ceil(4) * 4;
    note_split(m.div_ceil(rows_each));
    thread::scope(|s| {
        for (c_part, a_part) in c.chunks_mut(rows_each * n).zip(a.chunks(rows_each * k)) {
            s.spawn(move || matmul_rows(a_part, b, c_part, k, n));
        }
    });
    c
}

/// c[batch, m, n] = a[batch, m, k] · b[batch, k, n], batches split between threads.
pub fn bmm(a: &[f32], b: &[f32], batch: usize, m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; batch * m * n];
    if c.is_empty() {
        return c;
    }
    let threads = threads_for(batch * m * k * n, batch);
    let each = batch.div_ceil(threads);
    let one = |a: &[f32], b: &[f32], c: &mut [f32]| {
        for ((ai, bi), ci) in a.chunks(m * k).zip(b.chunks(k * n)).zip(c.chunks_mut(m * n)) {
            matmul_rows(ai, bi, ci, k, n);
        }
    };
    if threads <= 1 {
        note_split(1);
        one(a, b, &mut c);
        return c;
    }
    note_split(batch.div_ceil(each));
    thread::scope(|s| {
        for ((ap, bp), cp) in a
            .chunks(each * m * k)
            .zip(b.chunks(each * k * n))
            .zip(c.chunks_mut(each * m * n))
        {
            s.spawn(move || one(ap, bp, cp));
        }
    });
    c
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    fn rand(n: usize, rng: &mut Rng) -> Vec<f32> {
        (0..n).map(|_| rng.range(-1.0, 1.0) as f32).collect()
    }

    #[test]
    fn fast_matmul_matches_naive_on_awkward_sizes() {
        let mut rng = Rng::new(1);
        for &(m, k, n) in &[
            (1, 1, 1),
            (3, 5, 7),
            (4, 4, 4),
            (9, 2, 13),
            (130, 70, 90),
            (257, 129, 65),
        ] {
            let (a, b) = (rand(m * k, &mut rng), rand(k * n, &mut rng));
            let (fast, slow) = (matmul(&a, &b, m, k, n), matmul_naive(&a, &b, m, k, n));
            for (x, y) in fast.iter().zip(&slow) {
                assert!((x - y).abs() < 1e-4, "{m}x{k}x{n}: {x} vs {y}");
            }
        }
    }

    #[test]
    fn threads_do_not_change_a_single_bit() {
        // Big enough to use threads; compare against the one-thread path directly.
        let mut rng = Rng::new(2);
        let (m, k, n) = (300, 200, 100);
        let (a, b) = (rand(m * k, &mut rng), rand(k * n, &mut rng));
        let mut single = vec![0.0f32; m * n];
        matmul_rows(&a, &b, &mut single, k, n);
        let threaded = matmul(&a, &b, m, k, n);
        assert!(single.iter().zip(&threaded).all(|(x, y)| x.to_bits() == y.to_bits()));
    }

    #[test]
    fn bmm_matches_one_matmul_per_batch() {
        let mut rng = Rng::new(3);
        let (batch, m, k, n) = (7, 3, 5, 2);
        let (a, b) = (rand(batch * m * k, &mut rng), rand(batch * k * n, &mut rng));
        let c = bmm(&a, &b, batch, m, k, n);
        for i in 0..batch {
            let one = matmul(&a[i * m * k..(i + 1) * m * k], &b[i * k * n..(i + 1) * k * n], m, k, n);
            assert_eq!(&c[i * m * n..(i + 1) * m * n], one.as_slice());
        }
    }
}
