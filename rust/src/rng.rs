//! A tiny seeded random number generator (xorshift64*).
//!
//! Same seed, same numbers, on every machine. PyTorch's `torch.manual_seed` aims for this but
//! doesn't promise it across devices or versions; here it's guaranteed because it's 10 lines.

pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        // Mix the seed so that small seeds (0, 1, 2...) still give very different streams.
        // The state must never be 0, or xorshift gets stuck at 0 forever.
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// A number in [0, 1).
    pub fn uniform(&mut self) -> f64 {
        // Use the top 53 bits: exactly the precision of an f64.
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// A normally distributed number (mean 0, spread 1), by the Box-Muller method: two uniform
    /// numbers become a point at a random angle and a log-distributed distance.
    pub fn normal(&mut self) -> f64 {
        let u1 = 1.0 - self.uniform(); // in (0, 1], so ln is finite
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    /// A random reordering of 0..n (Fisher-Yates shuffle).
    pub fn permutation(&mut self, n: usize) -> Vec<usize> {
        let mut p: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = (self.next_u64() % (i as u64 + 1)) as usize;
            p.swap(i, j);
        }
        p
    }

    /// A number in [lo, hi).
    pub fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.uniform()
    }

    /// Where the stream is now: the whole state, which is one number.
    ///
    /// A seed says where a stream *started*. To carry on a run from the middle you need where
    /// it got to, which is this. Saving the seed and replaying from it would work too, and
    /// would cost as much time as the run did.
    pub fn state(&self) -> u64 {
        self.0
    }

    /// Put a stream back exactly where [`Rng::state`] found it. Not the same as `new`: `new`
    /// mixes its argument, this does not.
    pub fn from_state(state: u64) -> Rng {
        // The state must never be 0, or xorshift is stuck at 0 forever. A saved state can
        // never be 0 (new() ors in 1 and the step preserves non-zero), so this only guards
        // against a hand-written or corrupted value.
        Rng(if state == 0 { 1 } else { state })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_seed_same_numbers() {
        let (mut a, mut b) = (Rng::new(7), Rng::new(7));
        for _ in 0..100 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }

    #[test]
    fn a_stream_carries_on_from_its_saved_state() {
        let mut a = Rng::new(7);
        for _ in 0..50 {
            a.next_u64();
        }
        let mut b = Rng::from_state(a.state());
        for _ in 0..50 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }

    #[test]
    fn a_zero_state_does_not_wedge_the_stream() {
        let mut r = Rng::from_state(0);
        assert_ne!(r.next_u64(), 0);
    }

    #[test]
    fn uniform_stays_in_range() {
        let mut r = Rng::new(1);
        for _ in 0..10_000 {
            let u = r.uniform();
            assert!((0.0..1.0).contains(&u));
        }
    }
}
