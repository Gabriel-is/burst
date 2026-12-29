//! Lesson 11: MoE at scale's edges. Top-k routing, expert capacity, dropped tokens.

use burst::autograd::gradcheck;
use burst::moe::{capacity, Gate, Moe};
use burst::rng::Rng;
use burst::{Tensor, Var};

fn inputs(n: usize, w: usize, seed: u64) -> Var {
    Var::constant(Tensor::rand(&[n, w], -2.0, 2.0, &mut Rng::new(seed)))
}

/// Two experts on 2-number tokens, with a router that sends [1, 0] to expert 0 and [0, 1] to
/// expert 1 (logits 10 apart, so the choice is never in doubt). Four tokens want expert 0, one wants 1.
fn rigged() -> (Moe, Var) {
    let mut moe = Moe::new(2, 4, 2, Gate::Switch, &mut Rng::new(1));
    moe.router.weight = Var::param(Tensor::from_vec(vec![10.0, 0.0, 0.0, 10.0], &[2, 2]));
    moe.router.bias = Var::param(Tensor::zeros(&[2]));
    let x = Var::constant(Tensor::from_vec(
        vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0],
        &[5, 2],
    ));
    (moe, x)
}

#[test]
fn capacity_formula_by_hand() {
    assert_eq!(capacity(512, 2, 4, 1.25), 320); // 1.25 · 512 · 2 / 4 = 320 exactly
    assert_eq!(capacity(512, 1, 4, 0.5), 64);
    assert_eq!(capacity(5, 2, 4, 1.0), 3); // 2.5 rounds up
    assert_eq!(capacity(6, 1, 4, 1.0), 2); // 1.5 rounds up
    assert_eq!(capacity(5, 1, 2, f32::INFINITY), usize::MAX);
}

#[test]
fn top1_capacity_drops_the_overflow_by_hand() {
    // C = ceil(1.0 · 5 · 1 / 2) = 3. Expert 0 wants 4 tokens: tokens 0, 1, 2 fit, token 3 is dropped.
    let (moe, x) = rigged();
    let r = moe.forward_topk(&x, 1, 1.0);
    assert_eq!(r.capacity, 3);
    assert_eq!(r.wanted, vec![4, 1]);
    assert_eq!(r.counts, vec![3, 1]);
    assert_eq!(
        r.kept,
        vec![vec![true], vec![true], vec![true], vec![false], vec![true]]
    );
    assert_eq!(r.dropped, 1);
    assert_eq!(r.drop_rate(), 0.2);
    assert_eq!(r.fully_dropped(), vec![3]);
    let out = r.output.value();
    assert!((0..2).all(|j| out.get(&[3, j]) == 0.0), "a dropped token outputs zero");
    assert!((0..2).any(|j| out.get(&[2, j]) != 0.0), "token 2 was kept"); // same input as token 3
}

#[test]
fn top2_capacity_drops_by_hand() {
    // C = ceil(0.5 · 5 · 2 / 2) = 3. First choices go first: expert 0 takes tokens 0, 1, 2 and
    // drops 3; expert 1 takes token 4. Second choices: expert 1 takes tokens 0 and 1 (now full)
    // and drops 2 and 3; token 4's second choice, expert 0, is already full. 4 of 10 dropped.
    let (moe, x) = rigged();
    let r = moe.forward_topk(&x, 2, 0.5);
    assert_eq!(r.capacity, 3);
    assert_eq!(
        r.choices,
        vec![vec![0, 1], vec![0, 1], vec![0, 1], vec![0, 1], vec![1, 0]]
    );
    let t = true;
    let f = false;
    assert_eq!(r.kept, vec![vec![t, t], vec![t, t], vec![t, f], vec![f, f], vec![t, f]]);
    assert_eq!(r.counts, vec![3, 3]);
    assert_eq!(r.dropped, 4);
    assert_eq!(r.drop_rate(), 0.4);
    assert_eq!(r.fully_dropped(), vec![3]);

    // Token 2 kept only its first slot: its output is gate 0 times expert 0, not renormalised.
    let probs = moe.router.forward(&x).softmax().value();
    let (p0, p1) = (probs.get(&[2, 0]), probs.get(&[2, 1]));
    let alone = moe.experts[0]
        .forward(&Var::constant(x.value().index_rows(&[2])))
        .value();
    for j in 0..2 {
        let want = p0 / (p0 + p1) * alone.get(&[0, j]);
        assert!((r.output.value().get(&[2, j]) - want).abs() < 1e-6);
    }
}

#[test]
fn top2_output_is_the_renormalised_mix_of_two_experts() {
    let moe = Moe::new(4, 8, 4, Gate::Switch, &mut Rng::new(2));
    let x = inputs(10, 4, 3);
    let r = moe.forward_topk(&x, 2, f32::INFINITY);
    assert_eq!(r.dropped, 0);
    let probs = moe.router.forward(&x).softmax().value();
    for (i, c) in r.choices.iter().enumerate() {
        let (pa, pb) = (probs.get(&[i, c[0]]), probs.get(&[i, c[1]]));
        assert!(pa >= pb && (0..4).all(|e| e == c[0] || e == c[1] || probs.get(&[i, e]) <= pb));
        let xi = Var::constant(x.value().index_rows(&[i]));
        let (ya, yb) = (
            moe.experts[c[0]].forward(&xi).value(),
            moe.experts[c[1]].forward(&xi).value(),
        );
        for j in 0..4 {
            let want = (pa * ya.get(&[0, j]) + pb * yb.get(&[0, j])) / (pa + pb);
            assert!((r.output.value().get(&[i, j]) - want).abs() < 1e-5, "token {i}");
        }
    }
}

/// The top-2 routes and kept slots for router weights `w` on inputs `x`, capacity factor 0.75.
fn routing(x: &Tensor, w: &Tensor) -> (Vec<Vec<usize>>, Vec<Vec<bool>>) {
    let mut moe = Moe::new(4, 6, 4, Gate::Switch, &mut Rng::new(12));
    moe.router.weight = Var::constant(w.clone());
    let r = moe.forward_topk(&Var::constant(x.clone()), 2, 0.75);
    (r.choices, r.kept)
}

#[test]
fn top2_combine_passes_gradcheck() {
    // Gradients to the inputs and to the router, through the renormalised gates, with a capacity
    // tight enough that some slots are dropped. Routing is a step function: where a nudge flips
    // a choice, the slope doesn't exist. (Seeds 11 and 21 have such near-ties and fail with
    // errors of 0.97 and 0.02.) So first check that no nudge of 0.01 changes any routing here.
    let x0 = Tensor::rand(&[8, 4], -2.0, 2.0, &mut Rng::new(31));
    let w0 = Moe::new(4, 6, 4, Gate::Switch, &mut Rng::new(12)).router.weight.value();
    let base = routing(&x0, &w0);
    assert!(base.1.iter().flatten().any(|&k| !k), "want some dropped slots");
    for (t, other) in [(&x0, false), (&w0, true)] {
        for i in 0..t.numel() {
            for d in [-0.01f32, 0.01] {
                let mut v = t.to_vec();
                v[i] += d;
                let nudged = Tensor::from_vec(v, t.shape());
                let r = if other {
                    routing(&x0, &nudged)
                } else {
                    routing(&nudged, &w0)
                };
                assert_eq!(r, base, "a nudge changed the routing");
            }
        }
    }
    let c = Var::constant(Tensor::rand(&[8, 4], -1.0, 1.0, &mut Rng::new(13)));
    let f = |v: &[Var]| {
        let mut moe = Moe::new(4, 6, 4, Gate::Switch, &mut Rng::new(12));
        moe.router.weight = v[1].clone();
        let r = moe.forward_topk(&v[0], 2, 0.75);
        (&r.output.tanh() * &c).sum()
    };
    let err = gradcheck(f, &[x0, w0]);
    assert!(err < 5e-4, "top-2 combine: error {err}");
}

#[test]
fn dropped_tokens_get_exactly_zero_expert_gradient() {
    let moe = Moe::new(4, 8, 4, Gate::Switch, &mut Rng::new(4));
    let x = inputs(32, 4, 5);
    let r = moe.forward_topk(&x, 2, 0.5);
    let gone = r.fully_dropped();
    assert!(!gone.is_empty(), "this seed should drop some tokens entirely");
    // A loss that only looks at the fully dropped tokens' outputs.
    let mut c = vec![0.0f32; 32 * 4];
    for &i in &gone {
        for j in 0..4 {
            c[i * 4 + j] = 1.0 + j as f32;
        }
    }
    (&r.output * &Var::constant(Tensor::from_vec(c, &[32, 4])))
        .sum()
        .backward();
    for p in moe.parameters() {
        if let Some(g) = p.grad() {
            assert!(
                g.to_vec().iter().all(|&v| v == 0.0),
                "a dropped token leaked gradient: {g:?}"
            );
        }
    }
}

#[test]
fn top1_with_no_capacity_limit_is_exactly_lesson_8_switch() {
    let moe = Moe::new(4, 8, 4, Gate::Switch, &mut Rng::new(6));
    let x = inputs(40, 4, 7);
    let a = moe.forward(&x);
    let b = moe.forward_topk(&x, 1, 1e6);
    assert_eq!(b.dropped, 0);
    assert_eq!(a.routes, b.choices.iter().map(|c| c[0]).collect::<Vec<_>>());
    assert_eq!(a.counts, b.counts);
    assert_eq!(a.output.value().to_vec(), b.output.value().to_vec(), "outputs differ");
    assert_eq!(
        a.balance_loss.value().item().to_bits(),
        b.balance_loss.value().item().to_bits()
    );

    // And the router learns the same thing from both.
    let c = Var::constant(Tensor::rand(&[40, 4], -1.0, 1.0, &mut Rng::new(8)));
    (&a.output * &c).sum().backward();
    let ga = moe.router.weight.grad().unwrap().to_vec();
    moe.router.weight.zero_grad();
    (&b.output * &c).sum().backward();
    let gb = moe.router.weight.grad().unwrap().to_vec();
    for (p, q) in ga.iter().zip(&gb) {
        assert!((p - q).abs() < 1e-6, "{p} vs {q}");
    }
}
