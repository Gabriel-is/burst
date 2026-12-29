//! Lesson 10: check the laws of a few operation tables exactly, and show f32 vs mod-p arithmetic.
//! Run: cargo run --release --example exact

use burst::exact::{ModTensor, Table};
use burst::Tensor;

fn report(name: &str, t: &Table) {
    let show = |r: Result<String, burst::exact::Counterexample>| match r {
        Ok(s) => format!("yes{s}"),
        Err(c) => format!("no: {c}"),
    };
    println!("{name}  (n = {})", t.size());
    println!("  associative:  {}", show(t.check_associative().map(|_| String::new())));
    println!("  commutative:  {}", show(t.check_commutative().map(|_| String::new())));
    println!("  identity:     {}", show(t.identity().map(|e| format!(", e = {e}"))));
    println!("  inverses:     {}", show(t.inverses().map(|_| String::new())));
    println!("  group:        {}\n", if t.is_group() { "yes" } else { "no" });
}

fn main() {
    report(
        "(2a + 3b) mod 97, the grokking world's law",
        &Table::from_fn(97, |a, b| (2 * a + 3 * b) % 97),
    );
    report(
        "(2a + 3b) mod 2 (it just returns b)",
        &Table::from_fn(2, |a, b| (2 * a + 3 * b) % 2),
    );
    report("(a + b) mod 97", &Table::from_fn(97, |a, b| (a + b) % 97));
    report("a · b mod 7", &Table::from_fn(7, |a, b| a * b % 7));
    report("(a - b) mod 5", &Table::from_fn(5, |a, b| (a + 5 - b) % 5));
    let perms = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
    let find = |q: [usize; 3]| perms.iter().position(|&x| x == q).unwrap();
    report(
        "shuffles of 3 things, a ⊛ b = do b then a",
        &Table::from_fn(6, |a, b| find([0, 1, 2].map(|i| perms[a][perms[b][i]]))),
    );

    // Solve a linear system mod 97 exactly: 3x + 5y = 1, 2x + 7y = 4.
    let a = ModTensor::from_vec(vec![3, 5, 2, 7], &[2, 2], 97);
    let x = a.solve(&[1, 4]).unwrap();
    println!("3x + 5y = 1, 2x + 7y = 4 (mod 97): x = {}, y = {}", x[0], x[1]);
    println!(
        "  check: 3·{0} + 5·{1} = {2} ≡ {3}, 2·{0} + 7·{1} = {4} ≡ {5}\n",
        x[0],
        x[1],
        3 * x[0] + 5 * x[1],
        (3 * x[0] + 5 * x[1]) % 97,
        2 * x[0] + 7 * x[1],
        (2 * x[0] + 7 * x[1]) % 97
    );

    // f32 vs exact on one dot product of big integers.
    let u: Vec<u64> = (0..64).map(|i| 1_000_003 + 7919 * i).collect();
    let v: Vec<u64> = (0..64).map(|i| 999_983 + 104_729 * i).collect();
    let exact: u128 = u.iter().zip(&v).map(|(&a, &b)| a as u128 * b as u128).sum();
    let fu = Tensor::from_vec(u.iter().map(|&a| a as f32).collect(), &[1, 64]);
    let fv = Tensor::from_vec(v.iter().map(|&a| a as f32).collect(), &[64, 1]);
    let float = fu.matmul(&fv).item();
    let p = 4_294_967_291;
    let modp = ModTensor::from_vec(u, &[1, 64], p)
        .matmul(&ModTensor::from_vec(v, &[64, 1], p))
        .get(0, 0);
    println!("A dot product of 64 pairs of numbers near a million (each one exact in f32):");
    println!("  exact (u128):   {exact}");
    println!(
        "  f32 matmul:     {} (off by {})",
        float as u128,
        (float as i128 - exact as i128).abs()
    );
    println!(
        "  mod p:          {modp}, and exact mod p = {} ({})",
        exact % p as u128,
        if modp as u128 == exact % p as u128 {
            "match"
        } else {
            "MISMATCH"
        }
    );
}
