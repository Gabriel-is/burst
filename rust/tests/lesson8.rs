//! Lesson 8: a tiny mixture of experts (for Starlab / Cone).

use burst::autograd::gradcheck;
use burst::moe::{clustered_task, Gate, Moe};
use burst::nn::Mlp;
use burst::optim::{AdamW, Optimizer};
use burst::rng::Rng;
use burst::{Tensor, Var};

fn inputs(n: usize, w: usize, seed: u64) -> Var {
    Var::constant(Tensor::rand(&[n, w], -2.0, 2.0, &mut Rng::new(seed)))
}

#[test]
fn scatter_rows_passes_gradcheck() {
    let f = |v: &[Var]| v[0].scatter_rows(&[3, 0, 3], 5).tanh().sum(); // row 3 receives two rows
    let err = gradcheck(f, &[Tensor::rand(&[3, 2], -1.0, 1.0, &mut Rng::new(1))]);
    assert!(err < 5e-4, "scatter_rows: error {err}");
}

#[test]
fn straight_through_output_is_exactly_the_chosen_expert() {
    let moe = Moe::new(4, 8, 3, Gate::StraightThrough, &mut Rng::new(2));
    let x = inputs(10, 4, 3);
    let r = moe.forward(&x);
    let out = r.output.value();
    for (i, &e) in r.routes.iter().enumerate() {
        let alone = moe.experts[e]
            .forward(&Var::constant(x.value().index_rows(&[i])))
            .value();
        for j in 0..4 {
            assert_eq!(out.get(&[i, j]), alone.get(&[0, j]), "token {i}");
        }
    }
}

#[test]
fn switch_output_is_scaled_by_the_router_probability() {
    let moe = Moe::new(4, 8, 3, Gate::Switch, &mut Rng::new(4));
    let x = inputs(6, 4, 5);
    let r = moe.forward(&x);
    let probs = moe.router.forward(&x).softmax().value();
    for (i, &e) in r.routes.iter().enumerate() {
        let alone = moe.experts[e]
            .forward(&Var::constant(x.value().index_rows(&[i])))
            .value();
        let p = probs.get(&[i, e]);
        for j in 0..4 {
            assert!((r.output.value().get(&[i, j]) - p * alone.get(&[0, j])).abs() < 1e-6);
        }
    }
}

#[test]
fn both_gates_give_the_router_the_same_gradient_for_a_linear_loss() {
    // For loss = Σ y·c with c fixed, dL/dp = <c, expert output> in both modes, so the router's
    // gradient must match exactly, even though the forward outputs differ.
    let c = Var::constant(Tensor::rand(&[8, 4], -1.0, 1.0, &mut Rng::new(6)));
    let x = inputs(8, 4, 7);
    let mut grads = vec![];
    for gate in [Gate::Switch, Gate::StraightThrough] {
        let moe = Moe::new(4, 8, 3, gate, &mut Rng::new(8)); // same seed: same weights
        (&moe.forward(&x).output * &c).sum().backward();
        let g = moe.router.weight.grad().expect("router got no gradient").to_vec();
        assert!(
            g.iter().any(|v| v.abs() > 1e-6),
            "{gate:?}: router gradient is all zero"
        );
        grads.push(g);
    }
    for (a, b) in grads[0].iter().zip(&grads[1]) {
        assert!((a - b).abs() < 1e-5, "{a} vs {b}");
    }
}

#[test]
fn balance_loss_matches_its_formula() {
    let moe = Moe::new(4, 8, 3, Gate::Switch, &mut Rng::new(9));
    let x = inputs(12, 4, 10);
    let r = moe.forward(&x);
    let probs = moe.router.forward(&x).softmax().value();
    let n = 12.0;
    let want: f32 = (0..3)
        .map(|e| {
            let f = r.counts[e] as f32 / n;
            let p: f32 = (0..12).map(|i| probs.get(&[i, e])).sum::<f32>() / n;
            f * p
        })
        .sum::<f32>()
        * 3.0;
    assert!((r.balance_loss.value().item() - want).abs() < 1e-5);
}

#[test]
fn experts_specialise_and_beat_a_dense_mlp_of_the_same_cost() {
    let (width, hidden, k, n) = (8, 16, 4, 512);
    let mut rng = Rng::new(7);
    let (x, y, group) = clustered_task(n, width, k, &mut rng);
    let (x, y) = (Var::constant(x), Var::constant(y));
    let dense = Mlp::new(&[width, hidden, width], &mut rng);
    let moe = Moe::new(width, hidden, k, Gate::Switch, &mut rng);
    let (mut od, mut om) = (AdamW::new(dense.parameters(), 1e-2), AdamW::new(moe.parameters(), 1e-2));
    let (mut dl, mut ml) = (0.0, 0.0);
    for _ in 0..600 {
        let l = (&dense.forward(&x) - &y).powf(2.0).mean();
        od.zero_grad();
        l.backward();
        od.step();
        dl = l.value().item();

        let r = moe.forward(&x);
        let fit = (&r.output - &y).powf(2.0).mean();
        om.zero_grad();
        (&fit + &r.balance_loss).backward(); // balance weight 1.0: keeps every expert alive
        om.step();
        ml = fit.value().item();
    }
    let r = moe.forward(&x);
    assert!(r.counts.iter().all(|&c| c > 0), "an expert died: {:?}", r.counts);
    let mut table = vec![vec![0usize; k]; k];
    for (c, e) in group.iter().zip(&r.routes) {
        table[*c][*e] += 1;
    }
    let pure: usize = table.iter().map(|row| *row.iter().max().unwrap()).sum();
    assert!(
        pure as f32 / n as f32 > 0.95,
        "routing purity only {pure}/{n}: {table:?}"
    );
    assert!(ml < dl, "MoE loss {ml} not below dense loss {dl}");
}
