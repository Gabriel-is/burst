//! Lesson 14: the pieces of a small GPT, each checked by hand values, by nudging, or exactly.

use burst::autograd::gradcheck;
use burst::gpt::*;
use burst::nn::Attention;
use burst::optim::{AdamW, Optimizer};
use burst::rng::Rng;
use burst::{Tensor, Var};

/// A named operation to gradcheck, the closure that builds it, and its inputs.
type GradcheckCase = (&'static str, Box<dyn Fn(&[Var]) -> Var>, Vec<Tensor>);

fn rand(shape: &[usize], lo: f32, hi: f32, seed: u64) -> Tensor {
    Tensor::rand(shape, lo, hi, &mut Rng::new(seed))
}

const TOL: f32 = 5e-4;

fn tiny_config(vocab: usize, tied: bool) -> Config {
    Config {
        vocab,
        ctx: 8,
        width: 8,
        layers: 2,
        heads: 2,
        tied,
    }
}

// ---------- erf and GELU ----------

#[test]
fn erf_reference_matches_published_values() {
    // Values from Python's math.erf / math.erfc (C's libm).
    for (x, want) in [
        (0.5, 0.5204998778130465),
        (1.0, 0.8427007929497148),
        (2.0, 0.9953222650189527),
        (3.0, 0.9999779095030015),
        (4.0, 0.9999999845827421),
    ] {
        assert!(
            (erf_reference(x) - want).abs() < 1e-15,
            "erf({x}) = {} not {want}",
            erf_reference(x)
        );
        assert!((erf_reference(-x) + want).abs() < 1e-15, "erf is odd");
    }
    // The tail, where only relative accuracy means anything.
    for (x, want) in [(4.0, 1.541725790028002e-08), (5.0, 1.537459794428035e-12)] {
        assert!(
            (erfc_reference(x) / want - 1.0).abs() < 1e-12,
            "erfc({x}) = {} not {want}",
            erfc_reference(x)
        );
    }
    // Either side of the switch from series to continued fraction at 2, both agree with libm.
    for (x, want) in [(1.9999999, 0.9953222629522538), (2.0000001, 0.9953222670856509)] {
        assert!(
            (erf_reference(x) - want).abs() < 1e-15,
            "erf({x}) = {}",
            erf_reference(x)
        );
    }
}

#[test]
fn fast_erfc_is_within_its_stated_error() {
    // Numerical Recipes' erfcc promises relative error under 1.2e-7 everywhere.
    let mut worst = 0.0f64;
    for i in -6000..=6000 {
        let x = i as f64 / 1000.0;
        let rel = (erfc(x) / erfc_reference(x) - 1.0).abs();
        worst = worst.max(rel);
    }
    assert!(worst < 1.2e-7, "worst relative error {worst}");
}

#[test]
// The reference values below are f64 literals copied from PyTorch and assigned to f32. clippy
// calls that excessive precision and suggests the shortest decimal that round-trips to the same
// f32 — `0.841_344_8_f32` for the first one.
//
// To be exact about why that is declined, because an earlier version of this comment was not:
// clippy's rewrite does NOT change a single bit. All 14 flagged literals across both attributes
// were checked, by removing the attributes, reading clippy's own suggested replacement out of its
// JSON output and comparing to_bits() of each pair: 14 of 14 identical. (An earlier version of
// this comment said "I checked all four" — four was what had actually been checked at the time,
// and the sentence before it generalised to every literal. It holds, but it was not measured
// when it was written.) It is kept verbatim for
// PROVENANCE, not precision — `0.8413447460685429` is recognisably what PyTorch printed, and
// `0.841_344_8` is recognisably something a tool decided. In a teaching repo a fixture should
// look like a fixture, so the reader can see where the number came from.
#[allow(clippy::excessive_precision)]
fn gelu_is_the_exact_erf_form_not_the_tanh_one() {
    // x · Φ(x), from Python: PyTorch's F.gelu with approximate='none'.
    for (x, want) in [
        (1.0f32, 0.8413447460685429f32),
        (-1.0, -0.15865525393145705),
        (3.0, 2.99595030590511),
        (-3.0, -0.004049694094890287),
        (0.0, 0.0),
    ] {
        assert!(
            (gelu_exact(x) - want).abs() < 2e-7,
            "gelu({x}) = {} not {want}",
            gelu_exact(x)
        );
    }
    // The tanh form (approximate='tanh') is close but measurably different: 1.5e-4 at x = 1.
    for (x, want) in [
        (1.0f32, 0.8411919906082768f32),
        (-1.0, -0.1588080093917233),
        (3.0, 2.996362607918227),
        (-3.0, -0.0036373920817729943),
    ] {
        assert!(
            (gelu_tanh(x) - want).abs() < 2e-7,
            "gelu_tanh({x}) = {} not {want}",
            gelu_tanh(x)
        );
    }
    assert!((gelu_exact(1.0) - gelu_tanh(1.0)).abs() > 1e-4);
    // Far left, GELU is a tiny negative number, not 0 or noise: -10 · Φ(-10) ≈ -7.6e-23.
    let far = gelu_exact(-10.0);
    assert!(
        far < 0.0 && (far / -7.619853e-23 - 1.0).abs() < 1e-5,
        "gelu(-10) = {far}"
    );
}

// ---------- LayerNorm ----------

#[test]
// Reference values again, kept verbatim for the same reason as the block above: provenance, not
// precision. (The earlier wording claimed truncating them would collapse the differences the
// assertions below measure. That was wrong — clippy's rewrite is bit-identical and the tests pass
// either way. The digits are kept because they are visibly hand-worked, not tool-rounded.)
#[allow(clippy::excessive_precision)]
fn layer_norm_matches_hand_computed_values() {
    // x = [1, 2, 3, 4]: mean 2.5, biased variance (2.25 + 0.25 + 0.25 + 2.25) / 4 = 1.25.
    // x̂ = (x - 2.5) / √(1.25 + 1e-5) = [-1.3416354, -0.4472118, 0.4472118, 1.3416354].
    // Then y = x̂ · [1, 2, 0.5, -1] + [0, 1, 0, 0.5].
    let x = Var::constant(Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[1, 4]));
    let w = Var::constant(Tensor::from_vec(vec![1.0, 2.0, 0.5, -1.0], &[4]));
    let b = Var::constant(Tensor::from_vec(vec![0.0, 1.0, 0.0, 0.5], &[4]));
    let y = x.layer_norm(&w, &b, 1e-5).value().to_vec();
    let want = [
        -1.3416354199689269f32,
        0.105576386687382,
        0.2236059033281545,
        -0.8416354199689269,
    ];
    for (got, want) in y.iter().zip(want) {
        assert!((got - want).abs() < 2e-7, "{y:?}");
    }
    // eps is really inside: without it the first value would be -1.3416408, 5.4e-6 away
    // (45 steps of f32 at this size).
    assert!((y[0] - -1.3416407864998738f32).abs() > 4e-6);
    // And the variance is the biased one: dividing by n - 1 = 3 would give -1.1618915.
    assert!((y[0] - -1.1618915181928988f32).abs() > 0.1);
}

#[test]
fn layer_norm_gradients_by_hand() {
    // With weight 1 and bias 0, Σ x̂ over a row is always 0, so the gradient of Σ y wrt x is 0.
    // d(Σ y)/db = the number of rows, and d(Σ y)/dw = Σ over rows of x̂.
    let x = Var::param(rand(&[3, 5], -2.0, 2.0, 1));
    let ln = LayerNorm::new(5);
    let y = ln.forward(&x);
    y.sum().backward();
    assert!(x.grad().unwrap().to_vec().iter().all(|g| g.abs() < 1e-6));
    assert_eq!(ln.bias.grad().unwrap().to_vec(), vec![3.0; 5]);
    let yv = y.value().to_vec();
    let col_sums: Vec<f32> = (0..5).map(|j| (0..3).map(|r| yv[r * 5 + j]).sum()).collect();
    for (g, s) in ln.weight.grad().unwrap().to_vec().iter().zip(col_sums) {
        assert!((g - s).abs() < 1e-6);
    }
}

#[test]
fn fused_layer_norm_matches_one_built_from_small_ops() {
    // The same LayerNorm written as mean, subtract, square, mean, divide: forward and every
    // gradient must agree.
    let x0 = rand(&[4, 6], -3.0, 3.0, 2);
    let (w0, b0) = (rand(&[6], 0.5, 1.5, 3), rand(&[6], -0.5, 0.5, 4));
    let run = |fused: bool| {
        let (x, w, b) = (Var::param(x0.clone()), Var::param(w0.clone()), Var::param(b0.clone()));
        let y = if fused {
            x.layer_norm(&w, &b, 1e-5)
        } else {
            let mean = x.sum_dim(1).scale(1.0 / 6.0);
            let centred = &x - &mean;
            let var = centred.powf(2.0).sum_dim(1).scale(1.0 / 6.0);
            let std = (&var + &Var::constant(Tensor::full(&[1], 1e-5))).powf(0.5);
            &(&(&centred / &std) * &w) + &b
        };
        let weights = Var::constant(rand(&[4, 6], -1.0, 1.0, 5));
        (&y * &weights).sum().backward();
        [
            y.value().to_vec(),
            x.grad().unwrap().to_vec(),
            w.grad().unwrap().to_vec(),
            b.grad().unwrap().to_vec(),
        ]
    };
    let (f, u) = (run(true), run(false));
    for (a, b) in f.iter().zip(&u) {
        for (p, q) in a.iter().zip(b) {
            assert!((p - q).abs() < 2e-5, "fused {p} vs small ops {q}");
        }
    }
}

// ---------- gradient checks ----------

#[test]
fn new_ops_pass_gradcheck() {
    let mix = Var::constant(rand(&[2, 3, 3], -1.0, 1.0, 99));
    let cases: Vec<GradcheckCase> = vec![
        (
            "layer_norm (x, weight and bias)",
            Box::new(|v: &[Var]| v[0].layer_norm(&v[1], &v[2], 1e-5).tanh().sum()),
            vec![
                rand(&[3, 5], -2.0, 2.0, 1),
                rand(&[5], 0.5, 1.5, 2),
                rand(&[5], -0.5, 0.5, 3),
            ],
        ),
        (
            "gelu (exact)",
            Box::new(|v: &[Var]| v[0].gelu().powf(2.0).sum()),
            vec![rand(&[4, 5], -3.0, 3.0, 4)],
        ),
        (
            "gelu (tanh)",
            Box::new(|v: &[Var]| v[0].gelu_tanh().powf(2.0).sum()),
            vec![rand(&[4, 5], -3.0, 3.0, 5)],
        ),
        (
            "causal_mask + softmax",
            Box::new(move |v: &[Var]| (&v[0].causal_mask().softmax() * &mix).sum()),
            vec![rand(&[2, 3, 3], -1.0, 1.0, 6)],
        ),
    ];
    for (name, f, inputs) in cases {
        let err = gradcheck(f, &inputs);
        assert!(err < TOL, "{name}: error {err}");
    }
}

#[test]
fn causal_attention_and_a_block_pass_gradcheck() {
    let mut rng = Rng::new(11);
    let att = Attention::new(4, 2, &mut rng);
    let weights = Var::constant(rand(&[2, 3, 4], -1.0, 1.0, 12));
    let w2 = weights.clone();
    let err = gradcheck(
        move |v: &[Var]| (&att.forward_causal(&v[0]) * &w2).sum(),
        &[rand(&[2, 3, 4], -1.0, 1.0, 13)],
    );
    assert!(err < TOL, "causal attention: error {err}");

    let block = Block::new(4, 2, &mut rng);
    let err = gradcheck(
        move |v: &[Var]| (&block.forward(&v[0]) * &weights).sum(),
        &[rand(&[2, 3, 4], -1.0, 1.0, 14)],
    );
    assert!(err < TOL, "block: error {err}");
}

#[test]
fn whole_model_gradients_match_nudging_for_every_parameter() {
    // gradcheck nudges inputs, so here the parameters are nudged by hand: pick a few numbers in
    // every parameter tensor, nudge each by ±h, and compare with backward.
    for tied in [false, true] {
        let model = Gpt::new(tiny_config(5, tied), &mut Rng::new(3));
        let (x, y) = (vec![0, 1, 2, 3, 4, 0, 2, 4, 1, 3], vec![1, 2, 3, 4, 0, 2, 4, 1, 3, 0]);
        let loss = model.loss(&x, &y, 2, 5);
        loss.backward();
        let h = 1e-2f32;
        let mut worst = 0.0f32;
        for p in model.parameters() {
            let base = p.value().to_vec();
            let analytic = p.grad().map(|g| g.to_vec()).unwrap_or(vec![0.0; base.len()]);
            for i in (0..base.len()).step_by(base.len() / 4 + 1) {
                let at = |d: f32| {
                    let mut v = base.clone();
                    v[i] += d;
                    p.set_value(Tensor::from_vec(v, &p.shape()));
                    model.loss(&x, &y, 2, 5).value().item()
                };
                let numeric = (at(h) - at(-h)) / (2.0 * h);
                p.set_value(Tensor::from_vec(base.clone(), &p.shape()));
                worst = worst.max((analytic[i] - numeric).abs() / (1.0 + numeric.abs()));
            }
        }
        assert!(worst < 2e-3, "tied {tied}: worst error {worst}");
    }
}

// ---------- the causal mask, exactly ----------

#[test]
fn changing_a_later_token_never_changes_an_earlier_output() {
    let model = Gpt::new(tiny_config(6, false), &mut Rng::new(5));
    let a = vec![0, 1, 2, 3, 4, 5, 0, 1];
    for k in 0..8 {
        let mut b = a.clone();
        b[k] = (b[k] + 3) % 6;
        let (la, lb) = (
            model.forward(&a, 1, 8).value().to_vec(),
            model.forward(&b, 1, 8).value().to_vec(),
        );
        for pos in 0..8 {
            let same = (0..6).all(|j| la[pos * 6 + j].to_bits() == lb[pos * 6 + j].to_bits());
            assert_eq!(
                same,
                pos < k,
                "changed token {k}: position {pos} {}",
                if same { "didn't change" } else { "changed" }
            );
        }
    }
}

#[test]
fn without_the_mask_earlier_outputs_do_change() {
    // The check above has teeth: plain attention lets token 0 see token 7.
    let att = Attention::new(4, 2, &mut Rng::new(6));
    let x = rand(&[1, 8, 4], -1.0, 1.0, 7);
    let mut v = x.to_vec();
    v[7 * 4] += 1.0;
    let y = Tensor::from_vec(v, &[1, 8, 4]);
    let first = |t: &Tensor, causal: bool| {
        let x = Var::constant(t.clone());
        let out = if causal {
            att.forward_causal(&x)
        } else {
            att.forward(&x)
        };
        out.value().to_vec()[..4].to_vec()
    };
    assert_ne!(first(&x, false), first(&y, false));
    assert_eq!(first(&x, true), first(&y, true));
}

// ---------- text, baselines, sampling ----------

#[test]
fn chars_round_trip_in_code_point_order() {
    let c = Chars::new("hello, wörld");
    assert_eq!(c.chars, vec![' ', ',', 'd', 'e', 'h', 'l', 'o', 'r', 'w', 'ö']);
    assert_eq!(c.decode(&c.encode("wörld, hello")), "wörld, hello");
}

#[test]
fn split_holds_back_every_tenth_block() {
    let ids: Vec<usize> = (0..1000).collect();
    let (train, held) = split_blocks(&ids, 10, 10);
    assert_eq!((train.len(), held.len()), (900, 100));
    assert_eq!(&held[..12], &[90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 190, 191]);
}

#[test]
fn baselines_by_hand() {
    // "aabb": each of 2 letters half the time, so 1 bit each.
    assert!((unigram_bits(&[0, 0, 1, 1], &[0, 1], 2, 0.0) - 1.0).abs() < 1e-12);
    // "abab...": after a always b and after b always a, so 0 bits; the unigram still needs 1.
    let alt: Vec<usize> = (0..100).map(|i| i % 2).collect();
    assert_eq!(bigram_bits(&alt, &alt, 2, 0.0), 0.0);
    assert!((unigram_bits(&alt, &alt, 2, 0.0) - 1.0).abs() < 1e-12);
    // Add-one smoothing with 3 letters, one never seen: P(c) = (0 + 1) / (4 + 3).
    assert!((unigram_bits(&[0, 0, 1, 1], &[2], 3, 1.0) - (7.0f64).log2()).abs() < 1e-12);
}

#[test]
fn sampling_is_reproducible_and_greedy_at_temperature_zero() {
    let model = Gpt::new(tiny_config(6, false), &mut Rng::new(8));
    let run = |seed: u64, t: f32| sample(&model, &[0, 1], 20, t, &mut Rng::new(seed));
    assert_eq!(run(1, 1.0), run(1, 1.0));
    assert_ne!(run(1, 1.0), run(2, 1.0));
    // Temperature 0 takes the top score every time, so the seed doesn't matter...
    let greedy = run(1, 0.0);
    assert_eq!(greedy, run(2, 0.0));
    // ...and each step really is the top score given the text so far.
    for i in 2..greedy.len() {
        let ctx = &greedy[i.saturating_sub(8)..i];
        let logits = model.forward(ctx, 1, ctx.len()).value().to_vec();
        let last = &logits[(ctx.len() - 1) * 6..];
        let best = (0..6).fold(0, |b, j| if last[j] > last[b] { j } else { b });
        assert_eq!(greedy[i], best);
    }
    assert_eq!(&greedy[..2], &[0, 1]); // the prompt comes back first
}

// ---------- training ----------

fn train_on(text: &str, tied: bool, steps: usize) -> (Vec<f32>, Gpt, Chars) {
    let chars = Chars::new(text);
    let ids = chars.encode(text);
    let model = Gpt::new(
        Config {
            vocab: chars.chars.len(),
            ctx: 16,
            width: 32,
            layers: 2,
            heads: 4,
            tied,
        },
        &mut Rng::new(1),
    );
    let mut opt = AdamW::new(model.parameters(), 3e-3);
    let mut rng = Rng::new(2);
    let mut losses = Vec::new();
    for _ in 0..steps {
        let (x, y) = random_windows(&ids, 16, 8, &mut rng);
        let loss = model.loss(&x, &y, 8, 16);
        opt.zero_grad();
        loss.backward();
        opt.step();
        losses.push(loss.value().item());
    }
    (losses, model, chars)
}

#[test]
fn a_small_gpt_learns_a_repeated_sentence() {
    let text = "the cat sat on the mat. ".repeat(20);
    let (losses, model, chars) = train_on(&text, false, 150);
    // Starts near pure guessing among 11 characters (ln 11 = 2.40 nats)...
    assert!(losses[0] > 2.0, "first loss {}", losses[0]);
    // ...and learns it. Only the start of a window is uncertain: which letter comes first.
    let last = losses[losses.len() - 1];
    assert!(last < 0.3, "last loss {last}");
    let out = chars.decode(&sample(&model, &chars.encode("the c"), 19, 0.0, &mut Rng::new(0)));
    assert_eq!(out, "the cat sat on the mat. ");
}

#[test]
fn training_is_bit_for_bit_repeatable_tied_or_not() {
    let text = "abracadabra, said the cat. ".repeat(4);
    for tied in [false, true] {
        let (a, ..) = train_on(&text, tied, 5);
        let (b, ..) = train_on(&text, tied, 5);
        assert_eq!(
            a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            b.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
    }
}

#[test]
fn tying_drops_the_head_and_its_parameters() {
    let (v, w) = (7, 8);
    let untied = Gpt::new(tiny_config(v, false), &mut Rng::new(0));
    let tied = Gpt::new(tiny_config(v, true), &mut Rng::new(0));
    assert!(tied.head.is_none());
    assert_eq!(untied.parameter_count() - tied.parameter_count(), v * w + v);
}
