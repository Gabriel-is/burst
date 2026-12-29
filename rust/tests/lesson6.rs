//! Lesson 6: attention, and the grokking model.

use burst::autograd::gradcheck;
use burst::data::accuracy;
use burst::grok::{fourier_energy, top_share, world, Tiny};
use burst::nn::Attention;
use burst::optim::{AdamW, Optimizer};
use burst::rng::Rng;
use burst::{Tensor, Var};

/// A named operation to gradcheck, the closure that builds it, and its inputs.
type GradcheckCase = (&'static str, Box<dyn Fn(&[Var]) -> Var>, Vec<Tensor>);

fn rand(shape: &[usize], seed: u64) -> Tensor {
    Tensor::rand(shape, -1.0, 1.0, &mut Rng::new(seed))
}

const TOL: f32 = 5e-4;

#[test]
fn new_ops_pass_gradcheck() {
    let w = Var::constant(rand(&[2, 3, 4], 99)); // fixed weights so every output element matters
    let cases: Vec<GradcheckCase> = vec![
        (
            "permute",
            Box::new(move |v: &[Var]| (&v[0].permute(&[1, 2, 0]).permute(&[2, 0, 1]) * &w).sum()),
            vec![rand(&[2, 3, 4], 1)],
        ),
        (
            "bmm",
            Box::new(|v: &[Var]| v[0].bmm(&v[1]).tanh().sum()),
            vec![rand(&[2, 3, 4], 2), rand(&[2, 4, 5], 3)],
        ),
        (
            "bmm of transposes",
            Box::new(|v: &[Var]| v[0].transpose(1, 2).bmm(&v[1]).tanh().sum()),
            vec![rand(&[2, 4, 3], 4), rand(&[2, 4, 2], 5)],
        ),
        (
            "narrow",
            Box::new(|v: &[Var]| v[0].narrow(1, 1, 2).powf(2.0).sum()),
            vec![rand(&[2, 4], 6)],
        ),
        (
            "softmax",
            Box::new(|v: &[Var]| (&v[0].softmax() * &v[1]).sum()),
            vec![rand(&[3, 5], 7), rand(&[3, 5], 8)],
        ),
        (
            "index_rows (row 2 used twice)",
            Box::new(|v: &[Var]| v[0].index_rows(&[2, 0, 2]).tanh().sum()),
            vec![rand(&[4, 3], 9)],
        ),
    ];
    for (name, f, inputs) in cases {
        let err = gradcheck(f, &inputs);
        assert!(err < TOL, "{name}: error {err}");
    }
}

#[test]
fn attention_passes_gradcheck() {
    let mut rng = Rng::new(11);
    let att = Attention::new(4, 2, &mut rng);
    let weights = Var::constant(rand(&[2, 3, 4], 12));
    let f = move |v: &[Var]| (&att.forward(&v[0]) * &weights).sum();
    let err = gradcheck(f, &[rand(&[2, 3, 4], 13)]);
    assert!(err < TOL, "attention: error {err}");
}

#[test]
fn softmax_rows_add_to_one_even_for_huge_inputs() {
    let x = Var::constant(Tensor::from_vec(vec![1000.0, 999.0, -5.0, 0.0, 0.0, 0.0], &[2, 3]));
    let y = x.softmax().value();
    for r in 0..2 {
        let total: f32 = (0..3).map(|c| y.get(&[r, c])).sum();
        assert!((total - 1.0).abs() < 1e-6);
    }
    assert!((y.get(&[1, 0]) - 1.0 / 3.0).abs() < 1e-6);
}

#[test]
fn attention_with_matching_keys_averages_the_values() {
    // If every token is the same, every query matches every key equally, so each output is the
    // plain average of the values, which is just the (shared) value itself.
    let att = Attention::new(4, 2, &mut Rng::new(3));
    let token = rand(&[1, 1, 4], 4).to_vec();
    let x = Var::constant(Tensor::from_vec(
        [token.clone(), token.clone(), token].concat(),
        &[1, 3, 4],
    ));
    let y = att.forward(&x).value();
    for t in 1..3 {
        for j in 0..4 {
            assert!((y.get(&[0, t, j]) - y.get(&[0, 0, j])).abs() < 1e-6);
        }
    }
}

#[test]
fn fourier_energy_finds_a_planted_circle() {
    // An embedding that is exactly a circle turning 3 times: all energy at k = 3.
    let p = 13;
    let perm = Rng::new(1).permutation(p);
    let mut table = vec![0.0f32; p * 2];
    for v in 0..p {
        let angle = std::f64::consts::TAU * 3.0 * v as f64 / p as f64;
        table[perm[v] * 2] = angle.cos() as f32;
        table[perm[v] * 2 + 1] = angle.sin() as f32;
    }
    let e = fourier_energy(&Tensor::from_vec(table, &[p, 2]), &perm, p);
    assert!(e[3] > 0.9999, "energy at k=3 is only {}", e[3]);
    assert!((top_share(&e, 1) - e[3]).abs() < 1e-12);
}

#[test]
fn worlds_split_and_follow_the_law() {
    let w = world(11, true, 0.5, 0);
    assert_eq!(w.train.1.len() + w.test.1.len(), 121);
    assert_eq!(w.train.1.len(), 60);
    // Undo the scrambling and check c = (2a + 3b) mod p on a few cells.
    let mut number_of = [0; 11];
    for (n, &t) in w.perm.iter().enumerate() {
        number_of[t] = n;
    }
    for i in 0..10 {
        let (a, b, c) = (
            number_of[w.test.0[2 * i]],
            number_of[w.test.0[2 * i + 1]],
            number_of[w.test.1[i]],
        );
        assert_eq!(c, (2 * a + 3 * b) % 11);
    }
}

#[test]
fn tiny_transformer_memorises_a_small_table() {
    let p = 7;
    let w = world(p, false, 1.0, 1); // random world, every cell shown: pure memorising
    let mut rng = Rng::new(2);
    let model = Tiny::new(p, 16, 2, &mut rng);
    let mut opt = AdamW::new(model.parameters(), 0.01);
    opt.weight_decay = 0.0;
    for _ in 0..300 {
        let loss = model.forward(&w.train.0).cross_entropy(&w.train.1);
        opt.zero_grad();
        loss.backward();
        opt.step();
    }
    let acc = accuracy(&model.forward(&w.train.0).value(), &w.train.1);
    assert_eq!(acc, 1.0, "memorised only {acc}");
}
