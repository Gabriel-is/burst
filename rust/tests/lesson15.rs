//! Lesson 15: dropout, early stopping, weight decay groups and GPT-2's starting values.

use burst::autograd::gradcheck;
use burst::gpt::*;
use burst::optim::{AdamW, Optimizer};
use burst::regularise::{dropout_mask, gpt2_init, Checkpoint, Dropout};
use burst::rng::Rng;
use burst::{Tensor, Var};

fn rand(shape: &[usize], lo: f32, hi: f32, seed: u64) -> Tensor {
    Tensor::rand(shape, lo, hi, &mut Rng::new(seed))
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn tiny(vocab: usize, tied: bool) -> Config {
    Config {
        vocab,
        ctx: 8,
        width: 8,
        layers: 2,
        heads: 2,
        tied,
    }
}

// ---------- dropout itself ----------

#[test]
fn dropout_keeps_the_expected_value() {
    // Each output is x/(1 - p) with chance 1 - p and 0 otherwise, so its mean is x and its
    // variance is x² p/(1 - p). For n independent numbers the sum of the outputs then has mean
    // Σx and spread √(Σx² · p/(1 - p)); the share zeroed has mean p and spread √(p(1 - p)/n).
    // The tolerance is 5 spreads: a correct dropout fails that by chance about once in 1.7
    // million draws, while a wrong scale (say forgetting the 1/(1 - p), off by a factor 1 - p)
    // is hundreds of spreads away. The seed is fixed, so the test is deterministic anyway.
    let n = 200_000;
    let x = rand(&[n], -1.0, 2.0, 1);
    let xv = x.to_vec();
    for (i, p) in [0.1f32, 0.3, 0.5, 0.9].into_iter().enumerate() {
        let y = Var::constant(x.clone())
            .dropout(p, &mut Rng::new(10 + i as u64))
            .value()
            .to_vec();
        let (sx, sy): (f64, f64) = (xv.iter().map(|&v| v as f64).sum(), y.iter().map(|&v| v as f64).sum());
        let pd = p as f64;
        let spread = (xv.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() * pd / (1.0 - pd)).sqrt();
        assert!(
            (sy - sx).abs() < 5.0 * spread,
            "p {p}: sum {sy} vs {sx}, spread {spread}"
        );
        let zeroed = y.iter().filter(|&&v| v == 0.0).count() as f64 / n as f64;
        assert!(
            (zeroed - pd).abs() < 5.0 * (pd * (1.0 - pd) / n as f64).sqrt(),
            "p {p}: zeroed {zeroed}"
        );
        // Survivors are scaled by exactly 1/(1 - p), in one f32 multiplication.
        let keep = 1.0 / (1.0 - p);
        assert!(xv.iter().zip(&y).all(|(&a, &b)| b == 0.0 || b == a * keep));
    }
}

#[test]
fn dropout_of_one_is_all_zeros_and_of_zero_changes_nothing() {
    let x = Var::constant(rand(&[50], -1.0, 1.0, 2));
    assert!(x
        .dropout(1.0, &mut Rng::new(0))
        .value()
        .to_vec()
        .iter()
        .all(|&v| v == 0.0));
    assert_eq!(
        bits(&x.dropout(0.0, &mut Rng::new(0)).value().to_vec()),
        bits(&x.value().to_vec())
    );
}

#[test]
fn eval_mode_is_exactly_the_identity() {
    let x = Var::param(rand(&[4, 6], -3.0, 3.0, 3));
    let d = Dropout::new(0.5, 7);
    d.set_training(false);
    let y = d.apply(&x);
    assert_eq!(bits(&y.value().to_vec()), bits(&x.value().to_vec()));
    assert!(
        y.is_leaf(),
        "in eval mode no op is recorded: the input itself comes back"
    );
    d.set_training(true);
    assert_ne!(bits(&d.apply(&x).value().to_vec()), bits(&x.value().to_vec()));

    // A whole model: dropout 0.5 in eval mode gives the same logits, to the bit, as no dropout.
    let ids = [0, 1, 2, 3, 4, 0, 2, 4];
    let plain = Gpt::new(tiny(5, false), &mut Rng::new(4));
    let mut dropped = Gpt::new(tiny(5, false), &mut Rng::new(4));
    dropped.set_dropout(0.5, 9);
    let want = bits(&plain.forward(&ids, 1, 8).value().to_vec());
    assert_ne!(
        bits(&dropped.forward(&ids, 1, 8).value().to_vec()),
        want,
        "training mode drops"
    );
    dropped.set_training(false);
    assert_eq!(bits(&dropped.forward(&ids, 1, 8).value().to_vec()), want);
}

#[test]
fn same_seed_same_mask() {
    let a = dropout_mask(&[1000], 0.3, &mut Rng::new(5));
    assert_eq!(
        bits(&a.to_vec()),
        bits(&dropout_mask(&[1000], 0.3, &mut Rng::new(5)).to_vec())
    );
    assert_ne!(
        bits(&a.to_vec()),
        bits(&dropout_mask(&[1000], 0.3, &mut Rng::new(6)).to_vec())
    );
    // And reseeding a Dropout layer replays its masks.
    let (d, x) = (Dropout::new(0.3, 5), Var::constant(Tensor::ones(&[1000])));
    let first = d.apply(&x).value().to_vec();
    assert_ne!(bits(&d.apply(&x).value().to_vec()), bits(&first), "the stream moves on");
    d.reseed(5);
    assert_eq!(bits(&d.apply(&x).value().to_vec()), bits(&first));
    assert_eq!(
        bits(&first),
        bits(&a.to_vec()),
        "Dropout draws the same mask dropout_mask does"
    );
}

#[test]
fn gradient_through_dropout_is_mask_times_scale_exactly() {
    let p = 0.4f32;
    let x = Var::param(rand(&[300], -1.0, 1.0, 6));
    let w = rand(&[300], -2.0, 2.0, 7);
    let y = x.dropout(p, &mut Rng::new(8));
    (&y * &Var::constant(w.clone())).sum().backward();
    let mask = dropout_mask(&[300], p, &mut Rng::new(8)).to_vec();
    let keep = 1.0 / (1.0 - p);
    assert!(
        mask.iter().all(|&m| m == 0.0 || m == keep),
        "mask entries are 0 or 1/(1 - p)"
    );
    assert!(mask.contains(&0.0) && mask.contains(&keep));
    let want: Vec<f32> = w.to_vec().iter().zip(&mask).map(|(w, m)| w * m).collect();
    assert_eq!(bits(&x.grad().unwrap().to_vec()), bits(&want));
}

#[test]
fn dropout_passes_gradcheck_with_its_mask_fixed() {
    // A fixed mask makes dropout an ordinary function, so nudging can check it.
    let mask = dropout_mask(&[3, 5], 0.3, &mut Rng::new(9));
    let err = gradcheck(
        move |v: &[Var]| v[0].dropout_with_mask(&mask).tanh().powf(2.0).sum(),
        &[rand(&[3, 5], -1.0, 1.0, 10)],
    );
    assert!(err < 5e-4, "dropout: error {err}");

    // A whole block with dropout in all three places: reseeding before every call gives every
    // nudged run the same masks.
    let block = Block::new(4, 2, &mut Rng::new(11));
    let d = Dropout::new(0.3, 12);
    let weights = Var::constant(rand(&[2, 3, 4], -1.0, 1.0, 13));
    let err = gradcheck(
        move |v: &[Var]| {
            d.reseed(12);
            (&block.forward_dropout(&v[0], &d) * &weights).sum()
        },
        &[rand(&[2, 3, 4], -1.0, 1.0, 14)],
    );
    assert!(err < 5e-4, "block with dropout: error {err}");
}

#[test]
fn dropout_training_repeats_bit_for_bit_and_eval_puts_the_mode_back() {
    let text = "abracadabra, said the cat. ".repeat(4);
    let chars = Chars::new(&text);
    let ids = chars.encode(&text);
    let run = || {
        let mut m = Gpt::new(
            Config {
                vocab: chars.chars.len(),
                ctx: 16,
                width: 16,
                layers: 2,
                heads: 2,
                tied: false,
            },
            &mut Rng::new(1),
        );
        m.set_dropout(0.2, 3);
        let mut opt = AdamW::new(m.parameters(), 3e-3);
        let mut rng = Rng::new(2);
        let mut losses = Vec::new();
        for _ in 0..5 {
            let (x, y) = random_windows(&ids, 16, 4, &mut rng);
            let loss = m.loss(&x, &y, 4, 16);
            opt.zero_grad();
            loss.backward();
            opt.step();
            losses.push(loss.value().item());
            // Evaluating in between must not use up dropout's random numbers or leave eval on.
            bits_per_token(&m, &ids, &[0, 16], 16, 2);
            assert!(m.drop.training());
        }
        losses
    };
    assert_eq!(bits(&run()), bits(&run()));
}

// ---------- early stopping ----------

#[test]
fn a_checkpoint_brings_back_exactly_the_saved_model() {
    let text = "the cat sat on the mat. ".repeat(10);
    let chars = Chars::new(&text);
    let ids = chars.encode(&text);
    let m = Gpt::new(
        Config {
            vocab: chars.chars.len(),
            ctx: 16,
            width: 16,
            layers: 1,
            heads: 2,
            tied: false,
        },
        &mut Rng::new(1),
    );
    let mut opt = AdamW::new(m.parameters(), 3e-3);
    let mut rng = Rng::new(2);
    let mut step = |opt: &mut AdamW| {
        let (x, y) = random_windows(&ids, 16, 4, &mut rng);
        let loss = m.loss(&x, &y, 4, 16);
        opt.zero_grad();
        loss.backward();
        opt.step();
    };
    step(&mut opt);
    let saved = Checkpoint::save(&m.parameters());
    let score = bits_per_token(&m, &ids, &[0, 16, 32], 16, 3);
    for _ in 0..5 {
        step(&mut opt);
    }
    assert_ne!(bits_per_token(&m, &ids, &[0, 16, 32], 16, 3), score);
    saved.restore(&m.parameters());
    assert_eq!(bits_per_token(&m, &ids, &[0, 16, 32], 16, 3).to_bits(), score.to_bits());
}

// ---------- weight decay groups ----------

#[test]
fn decay_matrices_only_leaves_biases_and_layernorm_alone() {
    let m = Gpt::new(tiny(5, false), &mut Rng::new(2));
    let before: Vec<Vec<f32>> = m.parameters().iter().map(|p| p.value().to_vec()).collect();
    let mut opt = AdamW::new(m.parameters(), 0.1).decay_matrices_only();
    opt.weight_decay = 0.5;
    opt.step(); // no gradients: only the decay acts
    for (p, b) in m.parameters().iter().zip(&before) {
        let now = p.value().to_vec();
        if p.shape().len() >= 2 {
            let want: Vec<f32> = b.iter().map(|x| x * (1.0 - 0.1 * 0.5)).collect();
            assert_eq!(bits(&now), bits(&want), "a matrix {:?} is decayed", p.shape());
        } else {
            assert_eq!(bits(&now), bits(b), "a vector {:?} is left alone", p.shape());
        }
    }
}

// ---------- GPT-2's starting values ----------

fn spread(v: &[f32]) -> f64 {
    let mean = v.iter().map(|&x| x as f64).sum::<f64>() / v.len() as f64;
    (v.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / v.len() as f64).sqrt()
}

#[test]
fn gpt2_init_has_the_right_spreads() {
    let layers = 8;
    let m = Gpt::new(
        Config {
            vocab: 50,
            ctx: 32,
            width: 64,
            layers,
            heads: 4,
            tied: false,
        },
        &mut Rng::new(3),
    );
    gpt2_init(&m, &mut Rng::new(4));
    // Each spread is measured on 2,000 to 16,000 numbers, so it is within about 2% of the
    // true one (the spread of a sample spread is about σ/√(2n)); 6% is 3 or more of those.
    let close =
        |got: f64, want: f64, what: &str| assert!((got / want - 1.0).abs() < 0.06, "{what}: spread {got}, want {want}");
    close(spread(&m.tok.weight.value().to_vec()), 0.02, "token table");
    close(spread(&m.pos.value().to_vec()), 0.02, "positions");
    let resid = 0.02 / (2.0 * layers as f64).sqrt(); // 0.005 here
    for b in &m.blocks {
        close(spread(&b.att.in_proj.weight.value().to_vec()), 0.02, "attention in");
        close(spread(&b.fc.weight.value().to_vec()), 0.02, "MLP in");
        close(
            spread(&b.att.out_proj.weight.value().to_vec()),
            resid,
            "attention out (residual)",
        );
        close(spread(&b.proj.weight.value().to_vec()), resid, "MLP out (residual)");
        for bias in [&b.att.in_proj.bias, &b.att.out_proj.bias, &b.fc.bias, &b.proj.bias] {
            assert!(bias.value().to_vec().iter().all(|&x| x == 0.0));
        }
        assert!(
            b.ln1.weight.value().to_vec().iter().all(|&x| x == 1.0),
            "LayerNorm is left at 1 and 0"
        );
    }
}

#[test]
fn gpt2_init_fixes_the_tied_heads_huge_first_loss() {
    // Lesson 14: tied head + PyTorch's start began at 120 bits per character. With spread 0.02
    // the first scores are small, so the first loss is close to pure guessing, ln(vocab). Not
    // exactly: tied, each position's own input token scores about 1 (its vector, normalised by
    // LayerNorm, is dotted with itself), which costs a few hundredths of a nat here (0.06).
    let v = 40;
    let ids: Vec<usize> = (0..64).map(|i| (i * 7) % v).collect();
    let (x, y) = (&ids[..32], &ids[1..33]);
    let cfg = Config {
        vocab: v,
        ctx: 32,
        width: 64,
        layers: 2,
        heads: 4,
        tied: true,
    };
    let default = Gpt::new(cfg, &mut Rng::new(5));
    let gpt2 = Gpt::new(cfg, &mut Rng::new(5));
    gpt2_init(&gpt2, &mut Rng::new(6));
    let (ld, lg) = (
        default.loss(x, y, 1, 32).value().item(),
        gpt2.loss(x, y, 1, 32).value().item(),
    );
    let guess = (v as f32).ln();
    assert!(
        (lg - guess).abs() < 0.1,
        "GPT-2 start: {lg} nats, pure guessing is {guess}"
    );
    assert!(ld > 5.0 * guess, "PyTorch's start, tied: {ld} nats");
}
