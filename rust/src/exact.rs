//! Lesson 10: exact arithmetic (for Mathlab).
//!
//! Floats round. An f32 holds 24 bits of digits, so past 2^24 = 16,777,216 it can't store every
//! whole number (lesson 5), and a big enough sum quietly drifts. For questions with exact
//! answers, like "is this operation table associative?", rounding is not acceptable.
//!
//! The fix here is **modular arithmetic**: do everything "mod p", keeping only the remainder
//! after dividing by a prime p. Like a clock with p hours: on a 7-hour clock, 5 + 4 = 2. Every
//! number stays in 0..p, so nothing overflows and nothing rounds. Because p is **prime** (only 1
//! and p divide it), every number except 0 has a **multiplicative inverse**: a number you can
//! multiply by to get 1. So you can divide, and solve linear equations, exactly.
//!
//! The second half checks laws on **operation tables**. A **magma** is a set {0, ..., n-1} with a
//! table saying what a ⊛ b is for every pair. Each law check looks at every case and, if the
//! law fails, returns one case where it fails (a **counterexample**).
//!
//! **The PyTorch edge this lesson shows:** PyTorch has integer tensors, but its matmul, solve and
//! inverse are built for floats, and it has no modular arithmetic. So exact answers mean
//! leaving PyTorch, or rounding and hoping.

use std::fmt;

/// True if n is prime, by trying every divisor up to √n.
pub fn is_prime(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    let mut d = 2;
    while d * d <= n {
        if n.is_multiple_of(d) {
            return false;
        }
        d += 1;
    }
    true
}

/// base^exp mod p, by repeated squaring: base^13 = base^8 · base^4 · base^1 (13 = 1101 in binary).
/// About log2(exp) multiplications instead of exp.
pub fn pow_mod(mut base: u64, mut exp: u64, p: u64) -> u64 {
    let mut out = 1 % p;
    base %= p;
    while exp > 0 {
        if exp & 1 == 1 {
            out = out * base % p;
        }
        base = base * base % p;
        exp >>= 1;
    }
    out
}

/// The inverse of a mod p: the number x with a·x ≡ 1 (mod p). None for a ≡ 0.
///
/// **Fermat's little theorem**: for prime p and a not a multiple of p, a^(p-1) ≡ 1 (mod p).
/// Split off one a: a · a^(p-2) ≡ 1, so a^(p-2) is the inverse.
pub fn inv_mod(a: u64, p: u64) -> Option<u64> {
    // `a % p == 0` used to divide by zero here, which stopped a nonsense modulus at the first
    // line. `is_multiple_of(0)` is defined as `self == 0`, so the guard stopped being total.
    // This is the one place the clippy cleanup is NOT semantics-preserving, so spell out all of
    // it rather than just the common path (an earlier version of this comment covered only
    // `a != 0`, and review was right to call that incomplete):
    //
    //   inv_mod(a, 0), a != 0 — `false`, so it falls through and underflows at `p - 2`. Not
    //       silent in release: it still panics, one frame later inside pow_mod's `1 % p`.
    //   inv_mod(0, 0)         — `0.is_multiple_of(0)` is TRUE, so this now returns None where
    //       the old `0 % 0` panicked. A behaviour change on a pub fn, in release, verified by
    //       running it. Returning None is defensible (0 has no inverse mod anything), but it is
    //       a change, not a no-op.
    //   inv_mod(a, 1)         — returned None before and still does in release; the debug_assert
    //       below now aborts debug builds on it. 1 was a defined, non-panicking input.
    //
    // A modulus of 0 has no residues and 1 has only 0, so neither has an inverse to find, and no
    // in-tree caller can reach either: ModTensor::from_vec asserts is_prime(p), which is false
    // for 0 and 1. The assertion is a guard on an unreachable input, not a fix for a live bug.
    debug_assert!(p > 1, "inv_mod needs a modulus greater than 1, got {p}");
    if a.is_multiple_of(p) {
        None
    } else {
        Some(pow_mod(a, p - 2, p))
    }
}

/// A tensor of whole numbers mod a prime p. Just a shape and a flat list, row by row. No
/// strides and no autograd: this is for exact answers, not training.
///
/// Values are stored as u64 and kept in 0..p with p below 2^32, so the product of two values
/// is below 2^64 and never overflows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModTensor {
    shape: Vec<usize>,
    data: Vec<u64>,
    p: u64,
}

impl ModTensor {
    /// From whole numbers, each reduced mod p. p must be a prime below 2^32.
    pub fn from_vec(data: Vec<u64>, shape: &[usize], p: u64) -> ModTensor {
        assert!(is_prime(p), "{p} is not prime");
        assert!(p < 1 << 32, "p must be below 2^32 so products fit in 64 bits");
        assert_eq!(
            data.len(),
            shape.iter().product::<usize>(),
            "{} numbers can't fill shape {shape:?}",
            data.len()
        );
        ModTensor {
            shape: shape.to_vec(),
            data: data.into_iter().map(|v| v % p).collect(),
            p,
        }
    }

    /// From signed whole numbers: -1 becomes p - 1, the way -1 o'clock is p - 1 o'clock.
    pub fn from_i64(data: &[i64], shape: &[usize], p: u64) -> ModTensor {
        let v = data.iter().map(|&x| x.rem_euclid(p as i64) as u64).collect();
        ModTensor::from_vec(v, shape, p)
    }

    pub fn zeros(shape: &[usize], p: u64) -> ModTensor {
        ModTensor::from_vec(vec![0; shape.iter().product()], shape, p)
    }

    /// The n × n identity matrix: 1 on the diagonal, 0 elsewhere.
    pub fn eye(n: usize, p: u64) -> ModTensor {
        let mut t = ModTensor::zeros(&[n, n], p);
        for i in 0..n {
            t.data[i * n + i] = 1;
        }
        t
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn modulus(&self) -> u64 {
        self.p
    }

    pub fn to_vec(&self) -> Vec<u64> {
        self.data.clone()
    }

    /// Element [i, j] of a 2-D tensor.
    pub fn get(&self, i: usize, j: usize) -> u64 {
        self.data[i * self.shape[1] + j]
    }

    fn zip(&self, other: &ModTensor, f: impl Fn(u64, u64) -> u64) -> ModTensor {
        assert_eq!(self.p, other.p, "different moduli");
        assert_eq!(self.shape, other.shape, "shapes differ (no broadcasting here)");
        let data = self.data.iter().zip(&other.data).map(|(&a, &b)| f(a, b)).collect();
        ModTensor {
            shape: self.shape.clone(),
            data,
            p: self.p,
        }
    }

    /// Element-wise a + b mod p.
    pub fn add(&self, other: &ModTensor) -> ModTensor {
        let p = self.p;
        self.zip(other, |a, b| (a + b) % p)
    }

    /// Element-wise a - b mod p (adding p first so it never goes below 0).
    pub fn sub(&self, other: &ModTensor) -> ModTensor {
        let p = self.p;
        self.zip(other, |a, b| (a + p - b) % p)
    }

    /// Element-wise a · b mod p.
    pub fn mul(&self, other: &ModTensor) -> ModTensor {
        let p = self.p;
        self.zip(other, |a, b| a * b % p)
    }

    /// Every element's inverse mod p. None if any element is 0.
    pub fn inv(&self) -> Option<ModTensor> {
        let data = self
            .data
            .iter()
            .map(|&a| inv_mod(a, self.p))
            .collect::<Option<Vec<_>>>()?;
        Some(ModTensor {
            shape: self.shape.clone(),
            data,
            p: self.p,
        })
    }

    /// Matrix multiply mod p, [m, k] × [k, n] = [m, n]. Each entry's sum is kept in a u128
    /// (each product is below 2^64, so up to 2^64 of them fit) and reduced mod p once at the end.
    pub fn matmul(&self, other: &ModTensor) -> ModTensor {
        assert_eq!(self.p, other.p, "different moduli");
        assert!(self.shape.len() == 2 && other.shape.len() == 2, "matmul is 2-D only");
        let (m, k, n) = (self.shape[0], self.shape[1], other.shape[1]);
        assert_eq!(
            k, other.shape[0],
            "matmul: {:?} x {:?}, inner sizes differ",
            self.shape, other.shape
        );
        let mut data = vec![0u64; m * n];
        for i in 0..m {
            for j in 0..n {
                let acc: u128 = (0..k)
                    .map(|q| (self.data[i * k + q] * other.data[q * n + j]) as u128)
                    .sum();
                data[i * n + j] = (acc % self.p as u128) as u64;
            }
        }
        ModTensor {
            shape: vec![m, n],
            data,
            p: self.p,
        }
    }

    /// Solve A x = b mod p for x, by Gaussian elimination: use each row to clear one unknown
    /// from all the other rows, until each row says "x_i = something".
    ///
    /// A is [n, n], b has n numbers. Returns None if A is **singular** (some unknown can't be
    /// pinned down, because the rows aren't independent mod p).
    /// With floats, elimination has to pick large pivots to limit rounding. Mod p any nonzero
    /// pivot is fine: there's no rounding to limit.
    pub fn solve(&self, b: &[u64]) -> Option<Vec<u64>> {
        let n = self.shape[0];
        assert_eq!(self.shape, vec![n, n], "solve wants a square matrix");
        assert_eq!(b.len(), n, "solve: b needs {n} numbers");
        let p = self.p;
        // Each row is [A's row | b's entry] (an "augmented" matrix).
        let mut rows: Vec<Vec<u64>> = (0..n)
            .map(|i| {
                let mut r = self.data[i * n..(i + 1) * n].to_vec();
                r.push(b[i] % p);
                r
            })
            .collect();
        for col in 0..n {
            let pivot = (col..n).find(|&r| rows[r][col] != 0)?;
            rows.swap(col, pivot);
            // Scale the pivot row so its leading number is 1.
            let s = inv_mod(rows[col][col], p).unwrap();
            for v in &mut rows[col] {
                *v = *v * s % p;
            }
            // Subtract it from every other row to clear this column.
            let prow = rows[col].clone();
            for (r, row) in rows.iter_mut().enumerate() {
                let f = row[col];
                if r != col && f != 0 {
                    for (v, &pv) in row.iter_mut().zip(&prow) {
                        *v = (*v + p - f * pv % p) % p;
                    }
                }
            }
        }
        Some(rows.into_iter().map(|r| r[n]).collect())
    }
}

/// An operation table on {0, ..., n-1}: `cell(a, b)` is a ⊛ b.
#[derive(Clone, Debug)]
pub struct Table {
    n: usize,
    cells: Vec<usize>,
}

/// Why a law fails, with the case that shows it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Counterexample {
    /// (a ⊛ b) ⊛ c ≠ a ⊛ (b ⊛ c).
    NotAssociative {
        a: usize,
        b: usize,
        c: usize,
        left: usize,
        right: usize,
    },
    /// a ⊛ b ≠ b ⊛ a.
    NotCommutative { a: usize, b: usize, ab: usize, ba: usize },
    /// No element e works as an identity. For each candidate e, one x with e ⊛ x ≠ x or x ⊛ e ≠ x.
    NoIdentity { breaks: Vec<(usize, usize)> },
    /// Nothing combines with `a` to give the identity `e` on both sides.
    NoInverse { a: usize, e: usize },
}

impl fmt::Display for Counterexample {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Counterexample::NotAssociative { a, b, c, left, right } => {
                write!(f, "({a}⊛{b})⊛{c} = {left} but {a}⊛({b}⊛{c}) = {right}")
            }
            Counterexample::NotCommutative { a, b, ab, ba } => write!(f, "{a}⊛{b} = {ab} but {b}⊛{a} = {ba}"),
            Counterexample::NoIdentity { breaks } => {
                let shown: Vec<String> = breaks
                    .iter()
                    .take(3)
                    .map(|(e, x)| format!("e={e} fails at x={x}"))
                    .collect();
                write!(
                    f,
                    "no identity ({}{})",
                    shown.join(", "),
                    if breaks.len() > 3 { ", ..." } else { "" }
                )
            }
            Counterexample::NoInverse { a, e } => {
                write!(f, "{a} has no inverse (nothing ⊛ {a} gives the identity {e})")
            }
        }
    }
}

impl Table {
    /// Build a table from a rule: cell (a, b) = f(a, b). Each answer must be in 0..n.
    pub fn from_fn(n: usize, f: impl Fn(usize, usize) -> usize) -> Table {
        let cells: Vec<usize> = (0..n * n).map(|i| f(i / n, i % n)).collect();
        assert!(cells.iter().all(|&c| c < n), "every answer must be in 0..{n}");
        Table { n, cells }
    }

    /// From a written-out table, row a holding a ⊛ 0, a ⊛ 1, ...
    pub fn from_rows(rows: &[Vec<usize>]) -> Table {
        let n = rows.len();
        assert!(rows.iter().all(|r| r.len() == n), "the table must be square");
        Table::from_fn(n, |a, b| rows[a][b])
    }

    pub fn size(&self) -> usize {
        self.n
    }

    /// a ⊛ b.
    pub fn op(&self, a: usize, b: usize) -> usize {
        self.cells[a * self.n + b]
    }

    /// Associativity: (a ⊛ b) ⊛ c = a ⊛ (b ⊛ c) for every a, b, c. That's n³ cases.
    pub fn check_associative(&self) -> Result<(), Counterexample> {
        for a in 0..self.n {
            for b in 0..self.n {
                let ab = self.op(a, b);
                for c in 0..self.n {
                    let (left, right) = (self.op(ab, c), self.op(a, self.op(b, c)));
                    if left != right {
                        return Err(Counterexample::NotAssociative { a, b, c, left, right });
                    }
                }
            }
        }
        Ok(())
    }

    /// Commutativity: a ⊛ b = b ⊛ a for every a, b (the table is symmetric across its diagonal).
    pub fn check_commutative(&self) -> Result<(), Counterexample> {
        for a in 0..self.n {
            for b in a + 1..self.n {
                let (ab, ba) = (self.op(a, b), self.op(b, a));
                if ab != ba {
                    return Err(Counterexample::NotCommutative { a, b, ab, ba });
                }
            }
        }
        Ok(())
    }

    /// An identity element: an e with e ⊛ x = x and x ⊛ e = x for every x (like 0 for +, 1 for ×).
    /// Returns the identity if there is one. A table can have at most one.
    pub fn identity(&self) -> Result<usize, Counterexample> {
        let mut breaks = vec![];
        for e in 0..self.n {
            match (0..self.n).find(|&x| self.op(e, x) != x || self.op(x, e) != x) {
                None => return Ok(e),
                Some(x) => breaks.push((e, x)),
            }
        }
        Err(Counterexample::NoIdentity { breaks })
    }

    /// Inverses: every a has some b with a ⊛ b = e and b ⊛ a = e, where e is the identity.
    /// Returns each element's inverse (the smallest one, if there are several).
    pub fn inverses(&self) -> Result<Vec<usize>, Counterexample> {
        let e = self.identity()?;
        (0..self.n)
            .map(|a| {
                (0..self.n)
                    .find(|&b| self.op(a, b) == e && self.op(b, a) == e)
                    .ok_or(Counterexample::NoInverse { a, e })
            })
            .collect()
    }

    /// A **group** is a table that is associative, has an identity, and gives everything an inverse.
    pub fn is_group(&self) -> bool {
        self.check_associative().is_ok() && self.inverses().is_ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn primes() {
        let small: Vec<u64> = (0..30).filter(|&n| is_prime(n)).collect();
        assert_eq!(small, vec![2, 3, 5, 7, 11, 13, 17, 19, 23, 29]);
        assert!(is_prime(4_294_967_291)); // the largest prime below 2^32
    }

    #[test]
    fn pow_mod_matches_repeated_multiplication() {
        for (b, e) in [(3u64, 0u64), (3, 1), (3, 13), (96, 50), (2, 96)] {
            let slow = (0..e).fold(1u64, |acc, _| acc * b % 97);
            assert_eq!(pow_mod(b, e, 97), slow, "{b}^{e}");
        }
    }

    #[test]
    fn negative_numbers_wrap_around() {
        assert_eq!(ModTensor::from_i64(&[-1, -7, 8], &[3], 7).to_vec(), vec![6, 0, 1]);
    }

    #[test]
    fn subtraction_never_goes_below_zero() {
        let a = ModTensor::from_vec(vec![1, 0], &[2], 5);
        let b = ModTensor::from_vec(vec![3, 4], &[2], 5);
        assert_eq!(a.sub(&b).to_vec(), vec![3, 1]); // 1 - 3 = -2 ≡ 3, 0 - 4 ≡ 1
        assert_eq!(a.sub(&b).add(&b), a);
    }

    #[test]
    fn identity_matrix_changes_nothing() {
        let a = ModTensor::from_vec((0..12).collect(), &[3, 4], 13);
        assert_eq!(ModTensor::eye(3, 13).matmul(&a), a);
        assert_eq!(a.matmul(&ModTensor::eye(4, 13)), a);
    }
}
