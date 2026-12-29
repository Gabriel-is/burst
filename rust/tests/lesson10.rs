//! Lesson 10: exact arithmetic (for Mathlab).

use burst::exact::{inv_mod, Counterexample, ModTensor, Table};
use burst::rng::Rng;
use burst::Tensor;

const P: u64 = 97;

/// The grokking world's law: a ⊛ b = (2a + 3b) mod n.
fn grok_law(n: usize) -> Table {
    Table::from_fn(n, |a, b| (2 * a + 3 * b) % n)
}

// ---------- arithmetic mod p ----------

#[test]
fn every_nonzero_number_has_an_inverse_mod_a_prime() {
    for a in 1..P {
        let x = inv_mod(a, P).unwrap();
        assert_eq!(a * x % P, 1, "{a} · {x}");
    }
    assert_eq!(inv_mod(0, P), None);
    assert_eq!(inv_mod(3, 7), Some(5)); // 3 · 5 = 15 = 2·7 + 1
    let t = ModTensor::from_vec(vec![1, 2, 3, 4, 5, 6], &[2, 3], 7);
    assert_eq!(t.mul(&t.inv().unwrap()).to_vec(), vec![1; 6]);
    assert!(ModTensor::from_vec(vec![1, 0], &[2], 7).inv().is_none());
}

#[test]
fn solve_by_hand() {
    // x + y = 3, x - y = 1 (mod 7)  →  x = 2, y = 1.
    let a = ModTensor::from_i64(&[1, 1, 1, -1], &[2, 2], 7);
    assert_eq!(a.solve(&[3, 1]), Some(vec![2, 1]));
    // 2x = 1 (mod 7) → x = 4, because 2 · 4 = 8 ≡ 1. No fractions needed.
    assert_eq!(ModTensor::from_vec(vec![2], &[1, 1], 7).solve(&[1]), Some(vec![4]));
}

#[test]
fn solve_recovers_a_planted_answer() {
    let mut rng = Rng::new(1);
    let n = 12;
    let mut solved = 0;
    for _ in 0..20 {
        let a = ModTensor::from_vec((0..n * n).map(|_| rng.next_u64() % P).collect(), &[n, n], P);
        let x: Vec<u64> = (0..n).map(|_| rng.next_u64() % P).collect();
        let b = a.matmul(&ModTensor::from_vec(x.clone(), &[n, 1], P)).to_vec();
        // A random matrix mod 97 is singular about 1% of the time; then there is no unique
        // answer and solve returns None, which the count below allows for.
        if let Some(got) = a.solve(&b) {
            assert_eq!(got, x);
            solved += 1;
        }
    }
    assert!(solved >= 18, "only {solved} of 20 random systems were solvable");
}

#[test]
fn a_singular_matrix_has_no_unique_solution() {
    // Row 2 = 2 × row 1 (mod 5), so the rows aren't independent.
    let a = ModTensor::from_vec(vec![1, 2, 3, 2, 4, 6, 0, 1, 1], &[3, 3], 5);
    assert_eq!(a.solve(&[1, 2, 3]), None);
    // Singular mod 5 but not mod 7: 3·[1, 2] = [3, 6] ≡ [3, 1] mod 5.
    let rows = vec![1, 2, 3, 1]; // determinant 1·1 - 2·3 = -5
    assert_eq!(ModTensor::from_vec(rows.clone(), &[2, 2], 5).solve(&[1, 1]), None);
    assert!(ModTensor::from_vec(rows, &[2, 2], 7).solve(&[1, 1]).is_some());
}

// ---------- why exact matters ----------

/// The exact product of two integer matrices, in 128-bit integers. Big enough for any input here.
fn matmul_u128(a: &[u64], b: &[u64], m: usize, k: usize, n: usize) -> Vec<u128> {
    let mut c = vec![0u128; m * n];
    for i in 0..m {
        for j in 0..n {
            c[i * n + j] = (0..k).map(|q| a[i * k + q] as u128 * b[q * n + j] as u128).sum();
        }
    }
    c
}

#[test]
fn f32_matmul_gets_big_integers_wrong_but_mod_p_is_exact() {
    // Every input is below 2^20, so f32 stores each one exactly (it's exact up to 2^24).
    // But the products reach 2^40 and the sums 2^46: far past 2^24, so f32 must round.
    let (m, k, n) = (16, 64, 16);
    let mut rng = Rng::new(2);
    let a: Vec<u64> = (0..m * k).map(|_| rng.next_u64() % (1 << 20)).collect();
    let b: Vec<u64> = (0..k * n).map(|_| rng.next_u64() % (1 << 20)).collect();
    let exact = matmul_u128(&a, &b, m, k, n);

    let to_f32 = |v: &[u64], s: &[usize]| Tensor::from_vec(v.iter().map(|&x| x as f32).collect(), s);
    let fa = to_f32(&a, &[m, k]);
    assert!(
        fa.to_vec().iter().zip(&a).all(|(&f, &x)| f as u64 == x),
        "inputs fit in f32 exactly"
    );
    let float = fa.matmul(&to_f32(&b, &[k, n])).to_vec();
    let wrong = float.iter().zip(&exact).filter(|(&f, &e)| f as u128 != e).count();
    let worst = float
        .iter()
        .zip(&exact)
        .map(|(&f, &e)| (f as i128 - e as i128).abs())
        .max()
        .unwrap();
    assert!(wrong > m * n / 2, "only {wrong} of {} f32 entries were wrong", m * n);
    assert!(worst > 1000, "worst f32 error was only {worst}");

    // Mod a large prime, the answer is exactly the true answer mod p, every entry.
    let p = 4_294_967_291; // the largest prime below 2^32
    let ma = ModTensor::from_vec(a.clone(), &[m, k], p);
    let mb = ModTensor::from_vec(b.clone(), &[k, n], p);
    let modp = ma.matmul(&mb).to_vec();
    assert!(modp.iter().zip(&exact).all(|(&x, &e)| x as u128 == e % p as u128));
    // And the f32 answer, reduced mod p, mostly doesn't match: the rounding error survives.
    let float_mod_wrong = float
        .iter()
        .zip(&exact)
        .filter(|(&f, &e)| (f as u128) % p as u128 != e % p as u128)
        .count();
    assert!(float_mod_wrong > 0);
    println!(
        "f32: {wrong}/{} entries wrong, worst off by {worst}; mod p: 0 wrong",
        m * n
    );
}

// ---------- laws on operation tables ----------

/// Each counterexample must really break its law (don't trust the checker, check it).
fn confirm(t: &Table, c: &Counterexample) {
    match *c {
        Counterexample::NotAssociative { a, b, c, left, right } => {
            assert_eq!(left, t.op(t.op(a, b), c));
            assert_eq!(right, t.op(a, t.op(b, c)));
            assert_ne!(left, right);
        }
        Counterexample::NotCommutative { a, b, ab, ba } => {
            assert_eq!((ab, ba), (t.op(a, b), t.op(b, a)));
            assert_ne!(ab, ba);
        }
        Counterexample::NoIdentity { ref breaks } => {
            assert_eq!(breaks.len(), t.size(), "one broken case per candidate");
            for &(e, x) in breaks {
                assert!(t.op(e, x) != x || t.op(x, e) != x);
            }
        }
        Counterexample::NoInverse { a, e } => {
            assert!((0..t.size()).all(|b| t.op(a, b) != e || t.op(b, a) != e));
        }
    }
}

#[test]
fn grok_law_is_commutative_only_when_2_equals_3() {
    // a⊛b - b⊛a = (2a + 3b) - (2b + 3a) = b - a. That's 0 for every a, b only if n = 1,
    // which is the same as 2 ≡ 3 (mod n). So it's never commutative on more than one element.
    for n in 1..=40 {
        let t = grok_law(n);
        let r = t.check_commutative();
        assert_eq!(r.is_ok(), 2 % n == 3 % n, "n = {n}");
        if let Err(c) = r {
            confirm(&t, &c);
        }
    }
    assert_eq!(
        grok_law(97).check_commutative(),
        Err(Counterexample::NotCommutative {
            a: 0,
            b: 1,
            ab: 3,
            ba: 2
        })
    );
}

#[test]
fn grok_law_is_not_associative_except_mod_1_and_2() {
    // (a⊛b)⊛c = 4a + 6b + 3c and a⊛(b⊛c) = 2a + 6b + 9c. Equal for all a, c only if 2 ≡ 0 and
    // 6 ≡ 0 (mod n), i.e. n divides 2. So mod 2 it IS associative: 2a + 3b ≡ b, which just
    // returns its right input, and (a⊛b)⊛c = c = a⊛(b⊛c).
    for n in 1..=40 {
        let t = grok_law(n);
        let r = t.check_associative();
        assert_eq!(r.is_ok(), n <= 2, "n = {n}");
        if let Err(c) = r {
            confirm(&t, &c);
        }
    }
    // Mod 97 the first failure: (0⊛0)⊛1 = 0⊛1 = 3, but 0⊛(0⊛1) = 0⊛3 = 9.
    assert_eq!(
        grok_law(97).check_associative(),
        Err(Counterexample::NotAssociative {
            a: 0,
            b: 0,
            c: 1,
            left: 3,
            right: 9
        })
    );
    let no_id = grok_law(97).identity().unwrap_err();
    confirm(&grok_law(97), &no_id);
}

#[test]
fn addition_mod_n_is_a_commutative_group() {
    let t = Table::from_fn(7, |a, b| (a + b) % 7);
    assert!(t.check_associative().is_ok() && t.check_commutative().is_ok());
    assert_eq!(t.identity(), Ok(0));
    assert_eq!(t.inverses(), Ok(vec![0, 6, 5, 4, 3, 2, 1]));
    assert!(t.is_group());
}

#[test]
fn multiplication_mod_7_fails_only_at_zero() {
    let t = Table::from_fn(7, |a, b| a * b % 7);
    assert!(t.check_associative().is_ok() && t.check_commutative().is_ok());
    assert_eq!(t.identity(), Ok(1));
    let c = t.inverses().unwrap_err();
    assert_eq!(c, Counterexample::NoInverse { a: 0, e: 1 });
    confirm(&t, &c);
    // Leave 0 out: {1, ..., 6} under × mod 7 is a group (stored as 0..6 by subtracting 1).
    let nonzero = Table::from_fn(6, |a, b| (a + 1) * (b + 1) % 7 - 1);
    assert!(nonzero.is_group());
    // Its inverses match Fermat's little theorem.
    let inv = nonzero.inverses().unwrap();
    // take(6) alone would pass vacuously on a short vector; the old `for a in 0..6` would at
    // least have panicked. Assert the length so the loop still has something to prove.
    assert_eq!(inv.len(), 6, "Z/7 without zero has six invertible elements");
    for (a, &got) in inv.iter().enumerate().take(6) {
        assert_eq!(got as u64 + 1, inv_mod(a as u64 + 1, 7).unwrap());
    }
}

#[test]
fn subtraction_breaks_almost_everything() {
    let t = Table::from_fn(5, |a, b| (a + 5 - b) % 5);
    for r in [t.check_associative(), t.check_commutative(), t.identity().map(|_| ())] {
        confirm(&t, &r.unwrap_err());
    }
}

#[test]
fn shuffling_three_things_is_a_group_that_does_not_commute() {
    // The 6 ways to order 3 things; a ⊛ b = "do b, then a". The smallest non-commutative group.
    let perms: Vec<[usize; 3]> = vec![[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
    let find = |q: [usize; 3]| perms.iter().position(|&x| x == q).unwrap();
    let t = Table::from_fn(6, |a, b| find([0, 1, 2].map(|i| perms[a][perms[b][i]])));
    assert!(t.is_group());
    assert_eq!(t.identity(), Ok(0));
    let c = t.check_commutative().unwrap_err();
    confirm(&t, &c);
}
