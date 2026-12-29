//! Determinism: same state in, same bits out.
//!
//! burst is meant to be an instrument, and an instrument you cannot re-read is not an
//! instrument. Everything downstream — snapshots you can resume from, branches that share an
//! origin, dials whose effect you can attribute to the dial — needs one property:
//!
//! > The same state, the same input and the same code give the same bits. Every time.
//!
//! That is not free. Floating-point addition is not associative: `(a + b) + c` and
//! `a + (b + c)` differ in the last digits, so **the order the numbers are added in is part of
//! the answer**. Anything that changes the order changes the bits. This module names each thing
//! that can change the order in burst, pins the ones that can be pinned, and refuses the ones
//! that cannot.
//!
//! # What can change the order in burst
//!
//! | Source | Status | Why |
//! |---|---|---|
//! | RNG | **pinned already** | [`crate::rng::Rng`] is a seeded xorshift; same seed, same stream, every machine. |
//! | Thread count | **safe by construction** | The CPU kernel gives each output row to exactly one thread, which sums it in index order ([`crate::kernels`]). Splitting rows between threads cannot change any row's sum. [`pin_threads`] fixes the count anyway, so the partition itself is reproducible. |
//! | GPU reduction order | **safe by construction** | The Metal kernels accumulate each output element in one thread, over tiles in a fixed order. No atomics, no cross-thread sum splitting, so no scheduler dependence. |
//! | Shape | **cannot be pinned** | [`crate::tensor::pairwise_sum`] groups by halves, so a sum of 1,000 numbers is grouped differently from a sum of 1,024. GPU matmul walks tiles whose count depends on `k`. Padding a batch changes the bits of every row in it. Measure it (see [`audit`]); do not expect it to be zero. |
//! | CPU vs GPU | **cannot be pinned** | Different grouping, so different rounding. Pick one and stay on it for a given experiment. |
//! | `device::set_direct_transposes` | **measured, and it is fine** | Whether the Metal kernel reads a transposed view as it is, or the CPU copies it into row-major first: two routes to the same arithmetic, and a sticky thread-local with no guard. Measured bit-identical ([`audit::transpose_route_divergence`]). It is listed because a table claiming to name *every* source has to name the ones that turned out not to matter, or it is a list of the ones somebody thought of. |
//! | Device chosen by size | **refused in deterministic mode** | [`crate::device::use_gpu`] takes a `min_work` threshold, so a matmul above it lands on the GPU and one below it on the CPU — in the same model, with no signal. Change the batch size and a matmul can cross the line and quietly change device, and therefore bits. Deterministic mode rejects any threshold but "all" or "none". |
//! | Silent GPU fallback | **refused in deterministic mode** | If a Metal call fails, [`crate::device::bmm`] falls back to the CPU kernel and returns CPU bits with no warning. Deterministic mode makes that a panic instead of a silent divergence. |
//!
//! # Using it
//!
//! ```no_run
//! use burst::determinism;
//! let _d = determinism::enter();   // for this thread, until it is dropped
//! // ... anything you need to be able to re-read ...
//! ```
//!
//! [`enter`] is a scope guard in the same style as [`crate::device::use_gpu`], and it is
//! **per thread** for the same reason: a deterministic run beside a fast one must not have its
//! settings changed out from under it.
//!
//! The sharp edge in that, worth knowing before you hit it: **the mode does not follow your work
//! onto another thread.** Enter it here and then hand the computation to a `std::thread::spawn`ed
//! thread and the mode is simply not on over there — no refusals, no pin, and nothing to say so.
//! Enter it on the thread that does the work. (burst's own kernels are fine: their worker threads
//! only run the inner loop and never consult any of this.)
//!
//! # The cost
//!
//! Deterministic mode as defined here costs **nothing in arithmetic**: it does not add a slower
//! kernel or a serialising barrier, because burst's kernels were already written to accumulate
//! in a fixed order. It costs **options**: you cannot mix devices by size, and you cannot let a
//! failed GPU call quietly become a CPU one. The measured figure is in `rust/README.md`, beside the command
//! that produced it: run `cargo run --release --example determinism` to reproduce it on your
//! own machine.
//!
//! The honest caveat is that this is a guarantee about *burst*. It is not a guarantee that two
//! different shapes agree, or that the CPU and the GPU agree. Those two are measured rather
//! than claimed, and the measurement is [`audit`].

use std::cell::Cell;

/// A 64-bit fingerprint of some bits (FNV-1a). Equal digests mean equal bits; different
/// digests mean different bits. That is the whole contract — it is not a security hash.
///
/// Comparing digests rather than numbers is the point: `0.1 + 0.2 == 0.3` is a question about
/// tolerance, and "is this the same run" is a question about bits.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Digest(pub u64);

impl Digest {
    /// FNV-1a's offset basis and prime. These are **the** constants, not constants that happen
    /// to work: [`crate::trace::fnv64`] already had them, so a test pins these two against that
    /// function rather than trusting that they were typed correctly. (They were not, the first
    /// time — `PRIME` had an extra zero nibble, which still mixes but is not FNV.)
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x100_0000_01b3;

    /// The same function as [`crate::trace::fnv64`], and this one delegates to it outright.
    ///
    /// [`Digest::feed`] still has its own copy of the loop, because streaming a big tensor
    /// through `fnv64` would mean building a byte buffer for it. That is two copies of four
    /// lines, so a test pins the constants against `fnv64` and another checks that streaming
    /// floats agrees with digesting the same bytes — which is the protection that actually
    /// matters, since a mistyped constant is exactly what went wrong the first time.
    pub fn of_bytes(bytes: &[u8]) -> Digest {
        Digest(crate::trace::fnv64(bytes))
    }

    /// Add more bytes to a digest already in progress. FNV-1a is a rolling hash, so digesting
    /// a stream in pieces gives the same answer as digesting it whole — which is what lets a
    /// big tensor be folded in without building a byte buffer for it.
    fn feed(self, bytes: impl IntoIterator<Item = u8>) -> Digest {
        let mut h = self.0;
        for b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(Digest::PRIME);
        }
        Digest(h)
    }

    /// The exact bits of every number, in order. Two f32 slices with the same digest are the
    /// same slice. NaN hashes as whatever NaN it is, which is the behaviour we want here:
    /// a run that produced a different NaN produced a different run.
    pub fn of_f32(xs: &[f32]) -> Digest {
        Digest(Digest::OFFSET).feed(xs.iter().flat_map(|x| x.to_bits().to_le_bytes()))
    }

    /// Fold another digest in, so a model's digest is its parameters' digests in order.
    pub fn chain(self, other: Digest) -> Digest {
        self.feed(other.0.to_le_bytes())
    }
}

impl std::fmt::Debug for Digest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:016x}", self.0)
    }
}

impl std::fmt::Display for Digest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:016x}", self.0)
    }
}

thread_local! {
    static ON: Cell<bool> = const { Cell::new(false) };
    static THREADS: Cell<Option<usize>> = const { Cell::new(None) };
}

/// Is this thread in deterministic mode?
pub fn is_on() -> bool {
    ON.with(|c| c.get())
}

/// While this lives, this thread is in deterministic mode. Dropping it puts back whatever was
/// set before — both the mode and the thread pin — so scopes nest.
pub struct Deterministic {
    before: bool,
    before_threads: Option<usize>,
}

impl Drop for Deterministic {
    fn drop(&mut self) {
        ON.with(|c| c.set(self.before));
        THREADS.with(|c| c.set(self.before_threads));
    }
}

/// Turn deterministic mode on for this thread until the guard is dropped.
///
/// This **also pins the thread count**, to however many cores the machine reports now. Pinning
/// is part of what the mode means, so it should not be a second call that can be forgotten; and
/// pinning to the current machine's count rather than to 1 means entering the mode does not
/// quietly make everything single-threaded. Pass your own count to [`pin_threads`] afterwards if
/// you want a specific one — the guard restores whatever was set before it, not what it set.
pub fn enter() -> Deterministic {
    let before = ON.with(|c| c.replace(true));
    let before_threads =
        THREADS.with(|c| c.replace(Some(std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1))));
    Deterministic { before, before_threads }
}

/// Pin the thread count for as long as the returned guard lives, then put back whatever was
/// set before. Prefer this to a bare [`pin_threads`] pair: resetting to `None` by hand throws
/// away a caller's pin, which is how a nested measurement silently stops measuring what it
/// meant to.
pub fn pin_threads_scoped(n: Option<usize>) -> PinnedThreads {
    PinnedThreads {
        before: THREADS.with(|c| c.replace(n.map(|n| n.max(1)))),
    }
}

/// The guard from [`pin_threads_scoped`].
pub struct PinnedThreads {
    before: Option<usize>,
}

impl Drop for PinnedThreads {
    fn drop(&mut self) {
        THREADS.with(|c| c.set(self.before));
    }
}

/// Fix how many threads the CPU kernels split work between, instead of asking the machine how
/// many cores it has. The answer does not depend on the count — each output row is summed by
/// one thread in index order — but pinning it means the *partition* is the same on a 4-core
/// machine and a 16-core one, so a divergence can never be blamed on it.
///
/// `None` goes back to asking the machine.
pub fn pin_threads(n: Option<usize>) {
    THREADS.with(|c| c.set(n.map(|n| n.max(1))));
}

/// The pinned thread count, if one is set.
pub fn pinned_threads() -> Option<usize> {
    THREADS.with(|c| c.get())
}

/// Called from the places that could silently change the bits. In deterministic mode this
/// panics rather than carrying on: a run that cannot be re-read is worse than a run that stops.
pub(crate) fn refuse(what: &str) {
    if is_on() {
        panic!(
            "burst is in deterministic mode and {what}. \
             This would change the bits without saying so. \
             Either fix the call, or drop the determinism::enter() guard and accept that \
             the run cannot be reproduced bit for bit."
        );
    }
}

pub mod audit;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_same_bits_give_the_same_digest() {
        // The two slices hold the same four numbers at different addresses. If `of_f32` ever
        // mixed the address into the hash, this is what notices — verified by making it do so,
        // which turns this test red.
        //
        // That is the whole of what this test checks, and the limit is worth stating, because an
        // earlier version of this comment claimed more. A `&[f32]` is a pointer and a length and
        // nothing else, so a capacity or a backing length is not reachable from here and cannot
        // be checked; and both slices are length 4, so a length-derived seed would pass unnoticed
        // (also verified, by feeding the length in and watching this stay green).
        //
        // It took three goes to get a version that can fail at all. `of_f32(&xs)` against
        // `of_f32(&xs.to_vec())` erases the container at the `&[f32]` boundary, so the array and
        // the Vec arrive as equal slices and the comparison is a tautology; obeying clippy and
        // writing `xs.as_ref()` made that literally the same slice; and the comment I then wrote
        // claiming it "checks the digest depends on the contents and not on the container"
        // asserted something the signature cannot express.
        let xs = [1.0f32, -2.5, 0.0, 1e-30];
        let padded = [9.0f32, 9.0, 1.0, -2.5, 0.0, 1e-30, 9.0];
        assert_eq!(Digest::of_f32(&xs), Digest::of_f32(&padded[2..6]));
        // And the window really is a different slice, not the same one by accident.
        assert_ne!(xs.as_ptr(), padded[2..6].as_ptr());
    }

    #[test]
    fn one_bit_apart_digests_differently() {
        let a = [1.0f32, 2.0];
        let b = [1.0f32, f32::from_bits(2.0f32.to_bits() + 1)];
        assert_ne!(Digest::of_f32(&a), Digest::of_f32(&b));
    }

    #[test]
    fn plus_and_minus_zero_are_different_bits() {
        // They compare equal as numbers and differ as bits. A digest must say so, or it would
        // hide a real change of state.
        assert_ne!(Digest::of_f32(&[0.0f32]), Digest::of_f32(&[-0.0f32]));
    }

    #[test]
    fn order_matters() {
        assert_ne!(Digest::of_f32(&[1.0, 2.0]), Digest::of_f32(&[2.0, 1.0]));
    }

    #[test]
    fn chaining_is_order_sensitive_too() {
        // A model's digest is its parameters' digests chained in order, so if chain were
        // commutative then swapping two parameters would read as the same model.
        let (a, b) = (Digest::of_f32(&[1.0]), Digest::of_f32(&[2.0]));
        assert_ne!(a.chain(b), b.chain(a));
        // And chaining is not the same as digesting the concatenation, which is the other way
        // two different states could collide.
        assert_ne!(a.chain(b), Digest::of_f32(&[1.0, 2.0]));
    }

    #[test]
    fn scopes_nest_and_restore() {
        assert!(!is_on());
        {
            let _a = enter();
            assert!(is_on());
            {
                let _b = enter();
                assert!(is_on());
            }
            assert!(is_on(), "the inner guard dropping must not turn the outer one off");
        }
        assert!(!is_on());
    }

    #[test]
    fn the_digest_is_the_same_fnv_the_tracer_uses() {
        // The constants are not "constants that work", they are FNV-1a's. trace::fnv64 has its
        // own by-hand test against known vectors, so pinning to it pins both. This test exists
        // because the first version of PRIME had an extra zero nibble: it still mixed, so
        // nothing failed, and the doc comment claiming FNV-1a was quietly wrong.
        for case in [b"".as_slice(), b"a", b"burst", b"the quick brown fox"] {
            assert_eq!(Digest::of_bytes(case).0, crate::trace::fnv64(case), "{case:?}");
        }
        assert_eq!(Digest::PRIME, 0x100_0000_01b3, "FNV-1a 64-bit prime");
        assert_eq!(Digest::OFFSET, 0xcbf2_9ce4_8422_2325, "FNV-1a 64-bit offset basis");
    }

    #[test]
    fn digesting_floats_is_digesting_their_bytes() {
        let xs = [1.0f32, -2.5, 0.0, -0.0, f32::INFINITY];
        let bytes: Vec<u8> = xs.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect();
        assert_eq!(Digest::of_f32(&xs), Digest::of_bytes(&bytes));
    }

    #[test]
    fn entering_deterministic_mode_pins_the_threads_as_advertised() {
        assert_eq!(pinned_threads(), None);
        {
            let _d = enter();
            assert!(
                pinned_threads().is_some(),
                "enter() is documented as pinning the thread count"
            );
        }
        assert_eq!(pinned_threads(), None, "and it must put back what it found");
    }

    #[test]
    fn a_scoped_pin_restores_the_one_it_replaced() {
        // The bare pin_threads(Some(n)) / pin_threads(None) pair throws away a caller's pin,
        // which is how a nested measurement silently stops measuring what it meant to.
        let _outer = pin_threads_scoped(Some(4));
        assert_eq!(pinned_threads(), Some(4));
        {
            let _inner = pin_threads_scoped(Some(9));
            assert_eq!(pinned_threads(), Some(9));
        }
        assert_eq!(pinned_threads(), Some(4), "the inner scope clobbered the outer pin");
    }

    #[test]
    fn pinning_threads_round_trips() {
        assert_eq!(pinned_threads(), None);
        pin_threads(Some(3));
        assert_eq!(pinned_threads(), Some(3));
        pin_threads(Some(0));
        assert_eq!(pinned_threads(), Some(1), "0 threads is not a thing; it clamps to 1");
        pin_threads(None);
        assert_eq!(pinned_threads(), None);
    }

    #[test]
    #[should_panic(expected = "deterministic mode")]
    fn refuse_panics_only_in_deterministic_mode() {
        refuse("something would change the bits"); // not on: returns
        let _d = enter();
        refuse("something would change the bits"); // on: panics
    }
}
