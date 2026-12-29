//! Lesson 5: is it actually right? Checking gradients without PyTorch.
//!
//! Four independent kinds of check, because each one can miss things the others catch:
//! 1. **Hand-worked answers**: small cases worked out on paper.
//! 2. **Two engines agree**: the lesson 3 engine (one number at a time, f64, itself checked
//!    against finite differences) and the lesson 4 engine (tensors, f32) compute the same
//!    network's gradients. Separate code, same answers.
//! 3. **Fuzzing**: hundreds of random shapes, broadcasts and transposed views, each checked
//!    against finite differences. Shape bugs hide in the cases nobody writes by hand.
//! 4. **Numerics**: where f32 itself goes wrong, and how sums are kept accurate.

use burst::autograd::gradcheck;
use burst::nn::Mlp;
use burst::optim::{AdamW, Optimizer};
use burst::rng::Rng;
use burst::tensor::pairwise_sum;
use burst::{Tensor, Value, Var};

/// Per layer, the scalar engine's weights and biases.
type ScalarLayers = Vec<(Vec<Value>, Vec<Value>)>;

fn close(a: f32, b: f32, tol: f32) -> bool {
    (a - b).abs() <= tol * (1.0 + b.abs())
}

fn assert_all_close(got: &[f32], want: &[f32], tol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: lengths differ");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(close(*g, *w, tol), "{what}[{i}]: got {g}, want {w}");
    }
}

// ---------- 1. hand-worked answers ----------

#[test]
fn cross_entropy_of_a_blank_guess() {
    // All logits 0 = a uniform guess over 3 classes: loss ln 3.
    // Gradient = softmax - one_hot = [1/3 - 1, 1/3, 1/3].
    let logits = Var::param(Tensor::zeros(&[1, 3]));
    let loss = logits.cross_entropy(&[0]);
    assert!(close(loss.value().item(), 3f32.ln(), 1e-6));
    loss.backward();
    assert_all_close(
        &logits.grad().unwrap().to_vec(),
        &[-2.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        1e-6,
        "dlogits",
    );
}

#[test]
fn matmul_gradient_by_hand() {
    // L = sum(A B). dL/dA = ones · Bᵀ (each row = B's row sums); dL/dB = Aᵀ · ones (A's column sums).
    let a = Var::param(Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]));
    let b = Var::param(Tensor::from_vec(vec![5.0, 6.0, 7.0, 8.0], &[2, 2]));
    a.matmul(&b).sum().backward();
    assert_eq!(a.grad().unwrap().to_vec(), vec![11.0, 15.0, 11.0, 15.0]);
    assert_eq!(b.grad().unwrap().to_vec(), vec![4.0, 4.0, 6.0, 6.0]);
}

#[test]
fn adamw_two_steps_by_hand() {
    // Loss = p, so the gradient is always 1. lr 0.1, weight decay 0.01.
    // Step 1: m = 0.1, v = 0.001; corrected m/√v = 1. p = 1·(1 - 0.001) - 0.1 = 0.899.
    // Step 2: m = 0.19, v = 0.001999; corrected still 1.  p = 0.899·0.999 - 0.1 = 0.798101.
    let p = Var::param(Tensor::from_vec(vec![1.0], &[1]));
    let mut opt = AdamW::new(vec![p.clone()], 0.1);
    let mut seen = vec![];
    for _ in 0..2 {
        opt.zero_grad();
        p.sum().backward();
        opt.step();
        seen.push(p.value().item());
    }
    assert_all_close(&seen, &[0.899, 0.798101], 1e-6, "AdamW trajectory");
}

#[test]
fn broadcast_scale_gradient_by_hand() {
    // y = x * s with x [2, 3] and s a single number: dL/ds = sum of x.
    let x = Var::constant(Tensor::arange(6).view(&[2, 3]));
    let s = Var::param(Tensor::scalar(2.0));
    (&x * &s).sum().backward();
    assert_eq!(s.grad().unwrap().shape(), &[] as &[usize]);
    assert_eq!(s.grad().unwrap().item(), 15.0);
}

// ---------- 2. two engines agree ----------

/// The same network and loss, written one number at a time with lesson 3's Values.
fn scalar_mlp_loss(
    weights: &[(Vec<f64>, Vec<f64>, usize, usize)],
    x: &[Vec<f64>],
    y: &[usize],
) -> (Value, ScalarLayers) {
    let params: Vec<(Vec<Value>, Vec<Value>)> = weights
        .iter()
        .map(|(w, b, _, _)| {
            (
                w.iter().map(|&v| Value::new(v)).collect(),
                b.iter().map(|&v| Value::new(v)).collect(),
            )
        })
        .collect();
    let mut total = Value::new(0.0);
    for (row, &target) in x.iter().zip(y) {
        let mut h: Vec<Value> = row.iter().map(|&v| Value::new(v)).collect();
        for (layer, ((w, b), &(_, _, inp, out))) in params.iter().zip(weights).enumerate() {
            h = (0..out)
                .map(|j| {
                    let z = (0..inp).fold(b[j].clone(), |acc, i| acc + &w[j * inp + i] * &h[i]);
                    if layer + 1 < weights.len() {
                        z.relu()
                    } else {
                        z
                    }
                })
                .collect();
        }
        let log_total = h.iter().fold(Value::new(0.0), |acc, z| acc + z.exp()).ln();
        total = total + (log_total - &h[target]);
    }
    (total / y.len() as f64, params)
}

#[test]
fn tensor_engine_matches_scalar_engine() {
    let mut rng = Rng::new(5);
    let net = Mlp::new(&[3, 5, 4], &mut rng);
    let x = Tensor::rand(&[6, 3], -1.0, 1.0, &mut rng);
    let y = vec![0, 3, 1, 2, 2, 0];

    let loss = net.forward(&Var::constant(x.clone())).cross_entropy(&y);
    loss.backward();

    let weights: Vec<_> = net
        .layers
        .iter()
        .map(|l| {
            let s = l.weight.shape();
            let w = l.weight.value().to_vec().iter().map(|&v| v as f64).collect();
            let b = l.bias.value().to_vec().iter().map(|&v| v as f64).collect();
            (w, b, s[1], s[0])
        })
        .collect();
    let xs: Vec<Vec<f64>> = x
        .to_vec()
        .chunks(3)
        .map(|r| r.iter().map(|&v| v as f64).collect())
        .collect();
    let (sloss, sparams) = scalar_mlp_loss(&weights, &xs, &y);
    sloss.backward();

    assert!(close(loss.value().item(), sloss.data() as f32, 1e-5), "losses differ");
    for (layer, (w, b)) in net.layers.iter().zip(&sparams) {
        let want_w: Vec<f32> = w.iter().map(|v| v.grad() as f32).collect();
        let want_b: Vec<f32> = b.iter().map(|v| v.grad() as f32).collect();
        assert_all_close(&layer.weight.grad().unwrap().to_vec(), &want_w, 1e-4, "weight grad");
        assert_all_close(&layer.bias.grad().unwrap().to_vec(), &want_b, 1e-4, "bias grad");
    }
}

// ---------- 3. fuzzing ----------

fn random_shape(rng: &mut Rng) -> Vec<usize> {
    let dims = 1 + (rng.next_u64() % 3) as usize;
    (0..dims).map(|_| 1 + (rng.next_u64() % 4) as usize).collect()
}

/// A shape that broadcasts to `full`: drop some leading dims, set some sizes to 1.
fn broadcastable_to(full: &[usize], rng: &mut Rng) -> Vec<usize> {
    let drop = (rng.next_u64() % full.len() as u64) as usize;
    full[drop..]
        .iter()
        .map(|&n| if rng.next_u64().is_multiple_of(3) { 1 } else { n })
        .collect()
}

#[test]
fn fuzz_broadcasting_and_views() {
    let mut rng = Rng::new(2026);
    for case in 0..300 {
        let full = random_shape(&mut rng);
        let b_shape = broadcastable_to(&full, &mut rng);
        let op = rng.next_u64() % 4;
        // Half the time the first input arrives transposed: stored with its last two dims
        // swapped and viewed back with transpose, so the ops see a non-contiguous tensor.
        let transposed = full.len() >= 2 && rng.next_u64().is_multiple_of(2);
        let n = full.len();
        let mut a_stored = full.clone();
        if transposed {
            a_stored.swap(n - 2, n - 1);
        }
        let a = Tensor::rand(&a_stored, -1.0, 1.0, &mut rng);
        let b = if op == 3 {
            Tensor::rand(&b_shape, 0.5, 2.0, &mut rng)
        } else {
            Tensor::rand(&b_shape, -1.0, 1.0, &mut rng)
        };
        // Random fixed weights, so each output element matters differently.
        let weights = Var::constant(Tensor::rand(&full, -1.0, 1.0, &mut rng));

        let f = move |v: &[Var]| {
            let a = if transposed {
                v[0].transpose(n - 2, n - 1)
            } else {
                v[0].clone()
            };
            let y = match op {
                0 => &a + &v[1],
                1 => &a - &v[1],
                2 => &a * &v[1],
                _ => &a / &v[1],
            };
            (&y * &weights).sum()
        };
        let err = gradcheck(f, &[a, b]);
        assert!(
            err < 5e-4,
            "case {case}: op {op}, shapes {full:?} and {b_shape:?}, transposed {transposed}: error {err}"
        );
    }
}

// ---------- 4. numerics ----------

#[test]
fn pairwise_sum_stays_accurate_where_left_to_right_fails() {
    let xs = vec![0.1f32; 1 << 24]; // 16,777,216 copies
    let truth = 0.1f64 * (1u64 << 24) as f64; // 1,677,721.6
    let left_to_right: f32 = xs.iter().fold(0.0, |acc, x| acc + x);
    let pairs = pairwise_sum(&xs);
    let err = |v: f32| ((v as f64 - truth) / truth).abs();
    assert!(
        err(left_to_right) > 0.1,
        "left to right was unexpectedly fine: {left_to_right}"
    );
    assert!(err(pairs) < 1e-6, "pairwise sum off by {}", err(pairs));

    // The exact values, not just the inequalities. `src/tensor.rs` and the README both quote
    // these, and a figure in a teaching repo is the product: the only way to keep a documented
    // number true is to make a test fail when it stops being true.
    //
    // This doubles as a canary for accidental re-association. Every value below came out
    // bit-identical across `rustc -C opt-level=0` and `-C opt-level=3`, both cargo profiles, and
    // the same loop in C built with `cc -O2 -ffp-contract=off`. If a compiler flag, a fast-math
    // setting or a vectorised rewrite ever reorders this sum, these are the assertions that
    // notice.
    //
    // The baseline matters when quoting a percentage, so: `truth` here is 0.1f64 * 2^24 =
    // 1,677,721.6, the decimal intent. The exact f32 total is 1,677,721.625, because 0.1 is not
    // 0.1 in f32 either — and being the larger of the two, it gives the SMALLER overshoot. See
    // `the_two_baselines_give_the_percentages_the_docs_quote` below, which pins both pairs; an
    // earlier version of this comment had them the wrong way round, and they were the only
    // figures here that no test checked.
    assert_eq!(left_to_right, 1_935_089.0, "the documented left-to-right total changed");
    assert_eq!(pairs, 1_677_721.8, "the documented pairwise total changed");
    assert!(
        left_to_right as f64 > truth,
        "left to right should come out HIGH, not low: 0.1 is more than half the gap between \
         neighbouring floats up there, so it rounds up more often than down"
    );
    let overshoot = (left_to_right as f64 - truth) / truth * 100.0;
    assert!(
        (overshoot - 15.34).abs() < 0.01,
        "the documented 15.3% is now {overshoot:.2}%"
    );
}

#[test]
fn the_left_to_right_sum_has_not_reached_where_it_would_stall() {
    // Why `src/tensor.rs` does not quote 2,097,152: that is where the accumulator stalls for
    // good, when the gap between floats reaches 0.25 and adding 0.1 rounds to nothing. It is a
    // real number about a different computation — reaching it takes 18,073,720 additions, and
    // the sum above only has 16,777,216. Quoting it there overstated the error by 10 points.
    //
    let stall = 2_097_152.0f32; // 2^21
    assert_eq!(
        stall + 0.1,
        stall,
        "2^21 should be where adding 0.1 stops doing anything"
    );
    // The documented reason, not just the effect: the gap between neighbouring floats reaches
    // 0.25 here, and 0.1 is less than half of that, so it rounds to nothing. This was the last
    // figure in the comment that nothing checked.
    assert_eq!(
        f32::from_bits(stall.to_bits() + 1) - stall,
        0.25,
        "the documented gap at 2^21"
    );
    // And just below, where the gap is 0.125 and 0.1 is more than half of it, so it rounds up.
    let below = 1_048_576.0f32; // 2^20
    assert_eq!(
        f32::from_bits(below.to_bits() + 1) - below,
        0.125,
        "the documented gap at 2^20"
    );
    // One float below the stall, 0.1 still moves it: the stall is exactly at 2^21, not before.
    let just_under = f32::from_bits(stall.to_bits() - 1);
    assert_ne!(just_under + 0.1, just_under);

    // And count all the way, rather than asserting 18,073,720 in prose. It is 18 million float
    // adds, which is a fraction of a second — the comment used to guess "a few hundred million"
    // and use that as a reason not to check, which in a fix for an unchecked number was poor.
    let mut acc = 0.0f32;
    let mut additions = 0u64;
    loop {
        let next = acc + 0.1;
        if next == acc {
            break;
        }
        acc = next;
        additions += 1;
    }
    assert_eq!(acc, stall, "the accumulator should come to rest exactly at 2^21");
    assert_eq!(
        additions, 18_073_720,
        "the documented number of additions to reach the stall"
    );
    assert!(
        additions > (1 << 24),
        "the whole point: reaching the stall takes more additions ({additions}) than the \
         documented sum has ({}), so the stalling value is not that sum's answer",
        1u64 << 24
    );
}

#[test]
fn the_two_baselines_give_the_percentages_the_docs_quote() {
    // Which baseline a percentage is against changes its last two digits, and `src/tensor.rs`
    // quotes all four numbers. The exact f32 total is larger than the decimal intent, so the
    // overshoot against it is smaller — stated here as an assertion rather than as prose,
    // because stated as prose it came out backwards.
    let left_to_right = 1_935_089.0f64;
    let pairwise = 1_677_721.75f64; // the f32 the documented "1,677,721.8" actually is
    let decimal = 0.1f64 * (1u64 << 24) as f64; // 1,677,721.6
    let exact = (0.1f32 as f64) * (1u64 << 24) as f64; // 1,677,721.625
    assert!(exact > decimal, "the exact f32 total should be the larger baseline");

    let pct = |value: f64, base: f64| (value - base) / base * 100.0;
    // 1e-6, not 5e-7: the two baselines differ by about 1.7e-6, so this still tells them apart,
    // and the tightest of these four gaps was using 90% of a 5e-7 budget.
    let close = |a: f64, b: f64| (a - b).abs() < 1e-6;

    assert!(
        close(pct(left_to_right, decimal), 15.340292),
        "{}",
        pct(left_to_right, decimal)
    );
    assert!(
        close(pct(left_to_right, exact), 15.340291),
        "{}",
        pct(left_to_right, exact)
    );
    assert!(close(pct(pairwise, decimal), 0.0000089), "{}", pct(pairwise, decimal));
    assert!(close(pct(pairwise, exact), 0.0000075), "{}", pct(pairwise, exact));
    // And the direction, which is the bit that was written down wrong:
    assert!(
        pct(left_to_right, exact) < pct(left_to_right, decimal),
        "the larger baseline must give the smaller overshoot"
    );
}

#[test]
fn the_other_numbers_the_docs_quote_are_pinned_too() {
    // `src/tensor.rs` claims "every figure here is checked by a test", and the README quotes two
    // more: that ten 0.1s come to 1.0000001192, and that the gap between neighbouring floats at
    // 2^24 is 2. A claim about pinning figures has to pin all of them.
    let mut ten = 0.0f32;
    for _ in 0..10 {
        ten += 0.1;
    }
    assert_eq!(ten, 1.000_000_1, "the documented value of ten 0.1s added up");
    assert_ne!(ten, 1.0);

    let big = 16_777_216.0f32; // 2^24
    assert_eq!(
        f32::from_bits(big.to_bits() + 1) - big,
        2.0,
        "the documented gap at 2^24"
    );

    // And the exact f32 total the comment gives as the other baseline.
    assert_eq!((0.1f32 as f64) * (1u64 << 24) as f64, 1_677_721.625);
}

#[test]
fn f32_runs_out_of_digits() {
    // f32 keeps about 7 significant digits. Past 2^24, adding 1 does nothing at all.
    let big = 16_777_216f32; // 2^24
    assert_eq!(big + 1.0, big);
    // And 0.1 isn't stored exactly, so ten of them don't make exactly 1.
    let ten: f32 = (0..10).map(|_| 0.1f32).fold(0.0, |a, b| a + b);
    assert_ne!(ten, 1.0);
}
