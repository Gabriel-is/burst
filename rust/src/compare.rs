//! Lesson 16: side by side with PyTorch.
//!
//! burst can't call PyTorch (no dependencies), so `pytorch/reference.py` ran the same
//! computations once, in PyTorch float32 and float64, and wrote every input, output and
//! gradient to `tests/fixtures/pytorch.txt`. This module reads that file, rebuilds each case in
//! burst from the same inputs, and measures how far each answer is from the truth.
//!
//! "The truth" is PyTorch in float64: about 16 digits, against float32's 7, so its own rounding
//! is a billion times smaller than anything being measured. Comparing burst with PyTorch
//! float32 directly would only say whether they agree, not which one is closer when they don't.

use crate::autograd::Var;
use crate::gpt::{Config, Gpt};
use crate::rng::Rng;
use crate::tensor::Tensor;
use std::collections::HashMap;

/// The fixture file: one array per line, `name shape values...`, shape like `3x4`.
pub struct Fixture {
    arrays: HashMap<String, (Vec<usize>, Vec<f64>)>,
    /// The same numbers read straight into float32. Not the f64 values cast down: going
    /// decimal → f64 → f32 rounds twice, and twice can land on a different float32 than once.
    f32s: HashMap<String, Vec<f32>>,
}

impl Fixture {
    pub fn parse(text: &str) -> Fixture {
        let (mut arrays, mut f32s) = (HashMap::new(), HashMap::new());
        for line in text.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty()) {
            let mut parts = line.split_whitespace();
            let name = parts.next().unwrap().to_string();
            let shape: Vec<usize> = parts
                .next()
                .expect("no shape")
                .split('x')
                .map(|s| s.parse().unwrap())
                .collect();
            let words: Vec<&str> = parts.collect();
            let values: Vec<f64> = words
                .iter()
                .map(|v| v.parse().unwrap_or_else(|_| panic!("{name}: bad number {v}")))
                .collect();
            f32s.insert(name.clone(), words.iter().map(|v| v.parse::<f32>().unwrap()).collect());
            assert_eq!(
                values.len(),
                shape.iter().product::<usize>(),
                "{name}: count doesn't match shape {shape:?}"
            );
            arrays.insert(name, (shape, values));
        }
        Fixture { arrays, f32s }
    }

    /// The fixture that ships with the crate.
    pub fn bundled() -> Fixture {
        Fixture::parse(include_str!("../tests/fixtures/pytorch.txt"))
    }

    pub fn shape(&self, name: &str) -> &[usize] {
        &self.entry(name).0
    }

    pub fn values(&self, name: &str) -> &[f64] {
        &self.entry(name).1
    }

    /// As a float32 tensor. The float32 arrays were written in the fewest digits that read back
    /// to the same float32, so this is the exact number PyTorch used, bit for bit.
    pub fn tensor(&self, name: &str) -> Tensor {
        Tensor::from_vec(self.floats(name).to_vec(), self.shape(name))
    }

    /// The values read straight into float32.
    pub fn floats(&self, name: &str) -> &[f32] {
        &self.f32s[name]
    }

    pub fn ids(&self, name: &str) -> Vec<usize> {
        self.values(name).iter().map(|&x| x as usize).collect()
    }

    pub fn has(&self, name: &str) -> bool {
        self.arrays.contains_key(name)
    }

    fn entry(&self, name: &str) -> &(Vec<usize>, Vec<f64>) {
        self.arrays
            .get(name)
            .unwrap_or_else(|| panic!("fixture has no array {name}"))
    }
}

/// Worst error relative to the array's size: max |got - truth| / max |truth|. Dividing by the
/// largest value (not each value's own size) stops a gradient that is nearly 0 from counting
/// as a huge relative error over a difference nobody could see.
pub fn rel_error(got: &[f32], truth: &[f64]) -> f64 {
    rel_error64(&got.iter().map(|&x| x as f64).collect::<Vec<_>>(), truth)
}

pub fn rel_error64(got: &[f64], truth: &[f64]) -> f64 {
    assert_eq!(got.len(), truth.len(), "rel_error: lengths differ");
    let scale = truth.iter().fold(0.0f64, |m, &t| m.max(t.abs())).max(1e-30);
    got.iter().zip(truth).fold(0.0f64, |m, (&g, &t)| m.max((g - t).abs())) / scale
}

// ---------- the cases, written the same way as in reference.py ----------

/// Case 1: element-wise ops with broadcasting, softmax, log, cross-entropy, ReLU, sums.
/// x is [3, 4], y is [4] (broadcast over x's rows).
pub fn ops_case(x: &Var, y: &Var, targets: &[usize]) -> Var {
    let b = x.mul(y).tanh();
    let yy = y.mul(y);
    let c = x.exp().div(&yy.exp());
    let d = b.add(&c).softmax();
    let logits = b.mul(&c).add(&d.log()).sub(&x.powf(3.0).scale(0.1));
    let ones = Var::constant(Tensor::ones(&y.shape()));
    logits
        .cross_entropy(targets)
        .add(&x.relu().sum_dim(0).mean())
        .add(&x.div(&yy.add(&ones)).sum())
}

/// Case 2: LayerNorm, then exact GELU and tanh GELU, each weighted by fixed random numbers r so
/// every output gets a different gradient.
pub fn norm_case(x: &Var, w: &Var, b: &Var, r: &Tensor) -> Var {
    let h = x.layer_norm(w, b, 1e-5);
    let rows = r.shape()[0];
    let cols = r.shape()[1];
    let rv = r.to_vec();
    let flipped: Vec<f32> = (0..rows)
        .rev()
        .flat_map(|i| rv[i * cols..(i + 1) * cols].to_vec())
        .collect();
    let (r, rf) = (
        Var::constant(r.clone()),
        Var::constant(Tensor::from_vec(flipped, r.shape())),
    );
    h.gelu().mul(&r).sum().add(&h.scale(2.0).gelu_tanh().mul(&rf).sum())
}

/// Case 3's model: vocab 7, ctx 6, width 8, 2 layers of 2 heads.
pub fn gpt_config(tied: bool) -> Config {
    Config {
        vocab: 7,
        ctx: 6,
        width: 8,
        layers: 2,
        heads: 2,
        tied,
    }
}

/// A burst GPT holding the fixture's starting values `<prefix>p00`, `<prefix>p01`, ... in
/// `Gpt::parameters()` order.
pub fn load_gpt(fix: &Fixture, prefix: &str, tied: bool) -> Gpt {
    let gpt = Gpt::new(gpt_config(tied), &mut Rng::new(0));
    for (j, p) in gpt.parameters().iter().enumerate() {
        p.set_value(fix.tensor(&format!("{prefix}p{j:02}")));
    }
    gpt
}

/// Where the key biases sit in `Gpt::parameters()`: parameter j's entries in the returned
/// range, or None if parameter j holds none. Each block's attention bias is [3w] = query,
/// key, value biases, so the key part is entries w..2w of that block's 4th parameter.
///
/// Why they matter: adding a bias to every key adds the same number q · b to all of one
/// query's scores, and softmax ignores a shift shared by a whole row. So their true gradient
/// is exactly 0, and whatever float32 computes for it is pure rounding noise (lesson 13).
pub fn key_bias_range(cfg: Config, j: usize) -> Option<std::ops::Range<usize>> {
    let w = cfg.width;
    (j >= 2 && (j - 2) / 12 < cfg.layers && (j - 2) % 12 == 3).then(|| w..2 * w)
}

/// The values with any key-bias entries of parameter j taken out.
pub fn without_key_bias<T: Copy>(cfg: Config, j: usize, v: &[T]) -> Vec<T> {
    match key_bias_range(cfg, j) {
        Some(r) => v
            .iter()
            .enumerate()
            .filter(|(i, _)| !r.contains(i))
            .map(|(_, &x)| x)
            .collect(),
        None => v.to_vec(),
    }
}
