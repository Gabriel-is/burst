//! Lesson 14: a small GPT (a decoder-only language model), trained on characters.
//!
//! Lesson 6 had a two-token transformer. A real language model needs four more pieces, each
//! built here as one fused op with its own backward rule:
//!
//! - **LayerNorm**: make each token's vector have mean 0 and spread 1, then scale and shift it
//!   by learned numbers. PyTorch's `nn.LayerNorm`: eps 1e-5 inside the square root, and the
//!   *biased* variance (divide by n, not n - 1).
//! - **GELU**: the smooth ReLU that GPTs use, x · Φ(x), with Φ the normal distribution's
//!   cumulative probability. This is the **exact** form (PyTorch's `approximate='none'`, the
//!   default). Φ needs erf, which Rust's standard library doesn't have, so it's written here.
//!   The tanh form (`approximate='tanh'`, what GPT-2 used) is here too, to compare.
//! - **The causal mask**: a token may only look at itself and earlier tokens. Scores for later
//!   positions become -inf before softmax, and e^-inf is exactly 0.
//! - **Pre-norm blocks**: x + attention(LayerNorm(x)), then x + MLP(LayerNorm(x)). The "+ x"
//!   (residual) gives every layer a straight path back for its gradient.
//!
//! The model mirrors `../gpt.py` (the PyTorch lesson 1): learned position vectors, N blocks,
//! a final LayerNorm, and an **untied** output head (its own Linear layer, not the token table
//! reused; `tied: true` reuses it, like GPT-2). PyTorch's default starting values throughout.

use crate::autograd::Var;
use crate::nn::{Attention, Embedding, Linear};
use crate::regularise::Dropout;
use crate::rng::Rng;
use crate::tensor::Tensor;

// ---------- erf, written out ----------

/// erf from its definition, slowly, in f64: the reference the fast version is tested against.
///
/// For |x| < 2 the Taylor series 2/√π · Σ (-1)^n x^(2n+1) / (n! (2n+1)), summed until the terms
/// stop mattering. Past 2 the terms get big before they shrink and cancel badly, so there it
/// uses the continued fraction for erfc(x) = 1 - erf(x) =
/// e^(-x²)/√π · 1/(x + (1/2)/(x + 1/(x + (3/2)/(x + 2/(x + ...))))), evaluated from the far end.
pub fn erf_reference(x: f64) -> f64 {
    if x < 0.0 {
        return -erf_reference(-x);
    }
    if x < 2.0 {
        let (mut term, mut total, mut n) = (x, x, 0.0f64); // term = (-1)^n x^(2n+1) / n!
        while term.abs() > 1e-17 * total.abs() {
            n += 1.0;
            term *= -x * x / n;
            total += term / (2.0 * n + 1.0);
        }
        return total * 2.0 / std::f64::consts::PI.sqrt();
    }
    1.0 - erfc_reference(x)
}

/// erfc(x) = 1 - erf(x), slowly, keeping its relative accuracy far out where it is tiny
/// (erfc(5) is about 1.5e-12): the continued fraction for x ≥ 2, 1 - erf below that.
pub fn erfc_reference(x: f64) -> f64 {
    if x < 2.0 {
        return 1.0 - erf_reference(x);
    }
    let mut k = x;
    for n in (1..=200).rev() {
        k = x + (n as f64 / 2.0) / k;
    }
    (-x * x).exp() / std::f64::consts::PI.sqrt() / k
}

/// erfc(x) = 1 - erf(x), fast: one exp and a degree-9 polynomial (the Chebyshev fit from
/// Numerical Recipes, `erfcc`), relative error under 1.2e-7 for every x. Relative error matters:
/// far out on the left, GELU is x times a tiny erfc, and an absolute-error formula would turn
/// those tiny numbers into noise.
pub fn erfc(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let poly = -z * z - 1.265_512_23
        + t * (1.000_023_68
            + t * (0.374_091_96
                + t * (0.096_784_18
                    + t * (-0.186_288_06
                        + t * (0.278_868_07
                            + t * (-1.135_203_98 + t * (1.488_515_87 + t * (-0.822_152_23 + t * 0.170_872_77))))))));
    let r = t * poly.exp();
    if x >= 0.0 {
        r
    } else {
        2.0 - r
    }
}

pub fn erf(x: f64) -> f64 {
    1.0 - erfc(x)
}

/// Φ(x): the chance a standard normal number is below x. Φ(x) = erfc(-x/√2) / 2.
pub fn normal_cdf(x: f64) -> f64 {
    0.5 * erfc(-x / std::f64::consts::SQRT_2)
}

/// GELU, exact form: x · Φ(x). PyTorch's `F.gelu(x)` (approximate='none').
pub fn gelu_exact(x: f32) -> f32 {
    let x = x as f64;
    (x * normal_cdf(x)) as f32
}

/// GELU, tanh form: 0.5 x (1 + tanh(√(2/π) (x + 0.044715 x³))). PyTorch's
/// `F.gelu(x, approximate='tanh')`, and GPT-2's original.
pub fn gelu_tanh(x: f32) -> f32 {
    let x = x as f64;
    let c = (2.0 / std::f64::consts::PI).sqrt();
    (0.5 * x * (1.0 + (c * (x + 0.044715 * x * x * x)).tanh())) as f32
}

// ---------- the new ops ----------

impl Var {
    /// LayerNorm over the last dimension, PyTorch's way: y = (x - mean) / √(var + eps) · w + b,
    /// with var the biased variance (the average squared distance from the mean, divided by
    /// n). `weight` and `bias` are [width].
    ///
    /// Backward is fused, from x̂ = (x - mean) / σ and the gradient g of the output:
    /// - dw = Σ over rows of g · x̂, db = Σ over rows of g.
    /// - with d = g · w per element, dx = (d - mean(d) - x̂ · mean(d · x̂)) / σ, per row.
    ///   The two means are what the mean and the variance took out: moving every input up by the
    ///   same amount, or stretching them all, changes nothing after the normalisation.
    pub fn layer_norm(&self, weight: &Var, bias: &Var, eps: f32) -> Var {
        let x = self.value();
        let shape = x.shape().to_vec();
        let w = *shape.last().expect("layer_norm needs at least one dimension");
        assert_eq!(weight.shape(), vec![w], "layer_norm: weight must be [{w}]");
        assert_eq!(bias.shape(), vec![w], "layer_norm: bias must be [{w}]");
        let xs = x.to_vec();
        let (gamma, beta) = (weight.value().to_vec(), bias.value().to_vec());
        let rows = xs.len() / w;
        let (mut xhat, mut y, mut inv_std) = (vec![0.0f32; xs.len()], vec![0.0f32; xs.len()], vec![0.0f32; rows]);
        for r in 0..rows {
            let row = &xs[r * w..(r + 1) * w];
            // Statistics in f64: a row of large, close numbers would lose digits in f32.
            let mean = row.iter().map(|&v| v as f64).sum::<f64>() / w as f64;
            let var = row.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / w as f64;
            let rs = 1.0 / (var + eps as f64).sqrt();
            inv_std[r] = rs as f32;
            for j in 0..w {
                let h = ((row[j] as f64 - mean) * rs) as f32;
                xhat[r * w + j] = h;
                y[r * w + j] = h * gamma[j] + beta[j];
            }
        }
        let out = Tensor::from_vec(y, &shape);
        Var::from_op(out, vec![self.clone(), weight.clone(), bias.clone()], move |g| {
            let g = g.to_vec();
            let (mut dx, mut dw, mut db) = (vec![0.0f32; g.len()], vec![0.0f64; w], vec![0.0f64; w]);
            let mut d = vec![0.0f32; w];
            for r in 0..rows {
                let (gr, hr) = (&g[r * w..(r + 1) * w], &xhat[r * w..(r + 1) * w]);
                let (mut m1, mut m2) = (0.0f64, 0.0f64);
                for j in 0..w {
                    dw[j] += (gr[j] * hr[j]) as f64;
                    db[j] += gr[j] as f64;
                    d[j] = gr[j] * gamma[j];
                    m1 += d[j] as f64;
                    m2 += (d[j] * hr[j]) as f64;
                }
                let (m1, m2) = ((m1 / w as f64) as f32, (m2 / w as f64) as f32);
                for j in 0..w {
                    dx[r * w + j] = (d[j] - m1 - hr[j] * m2) * inv_std[r];
                }
            }
            let to32 = |v: Vec<f64>| v.into_iter().map(|x| x as f32).collect::<Vec<_>>();
            vec![
                Tensor::from_vec(dx, &shape),
                Tensor::from_vec(to32(dw), &[w]),
                Tensor::from_vec(to32(db), &[w]),
            ]
        })
    }

    /// GELU, exact form (PyTorch's default, `approximate='none'`): x · Φ(x).
    /// Its slope is Φ(x) + x · φ(x), with φ(x) = e^(-x²/2) / √(2π) the normal curve itself.
    pub fn gelu(&self) -> Var {
        let x = Tensor::from_vec(self.value().to_vec(), self.value().shape()); // a copy, for backward
        let out = x.map(gelu_exact);
        Var::from_op(out, vec![self.clone()], move |g| {
            vec![g.zip_with(&x, |g, x| {
                let x = x as f64;
                let pdf = (-0.5 * x * x).exp() / (std::f64::consts::TAU).sqrt();
                (g as f64 * (normal_cdf(x) + x * pdf)) as f32
            })]
        })
    }

    /// GELU, tanh form (`approximate='tanh'`). With u = √(2/π)(x + 0.044715 x³) its slope is
    /// 0.5 (1 + tanh u) + 0.5 x (1 - tanh² u) √(2/π) (1 + 3 · 0.044715 x²).
    pub fn gelu_tanh(&self) -> Var {
        let x = Tensor::from_vec(self.value().to_vec(), self.value().shape());
        let out = x.map(gelu_tanh);
        Var::from_op(out, vec![self.clone()], move |g| {
            vec![g.zip_with(&x, |g, x| {
                let x = x as f64;
                let c = (2.0 / std::f64::consts::PI).sqrt();
                let th = (c * (x + 0.044715 * x * x * x)).tanh();
                let slope = 0.5 * (1.0 + th) + 0.5 * x * (1.0 - th * th) * c * (1.0 + 3.0 * 0.044715 * x * x);
                (g as f64 * slope) as f32
            })]
        })
    }

    /// The causal mask, on attention scores shaped [..., t, t] (row = the query's position,
    /// column = the key's): every column after the row becomes -inf, like PyTorch's
    /// `scores.masked_fill(future, float('-inf'))`. After softmax those weights are exactly 0.
    /// Backward passes the gradient through where the scores were kept and gives 0 elsewhere.
    pub fn causal_mask(&self) -> Var {
        let x = self.value();
        let shape = x.shape().to_vec();
        let n = shape.len();
        assert!(
            n >= 2 && shape[n - 1] == shape[n - 2],
            "causal_mask wants [..., t, t], got {shape:?}"
        );
        let t = shape[n - 1];
        let mut v = x.to_vec();
        for (r, row) in v.chunks_mut(t).enumerate() {
            row[r % t + 1..].fill(f32::NEG_INFINITY);
        }
        Var::from_op(Tensor::from_vec(v, &shape), vec![self.clone()], move |g| {
            let mut d = g.to_vec();
            for (r, row) in d.chunks_mut(t).enumerate() {
                row[r % t + 1..].fill(0.0);
            }
            vec![Tensor::from_vec(d, &shape)]
        })
    }
}

// ---------- layers ----------

/// PyTorch's nn.LayerNorm(width): weight starts at 1, bias at 0, eps 1e-5.
pub struct LayerNorm {
    pub weight: Var,
    pub bias: Var,
    pub eps: f32,
}

impl LayerNorm {
    pub fn new(width: usize) -> LayerNorm {
        LayerNorm {
            weight: Var::param(Tensor::ones(&[width])),
            bias: Var::param(Tensor::zeros(&[width])),
            eps: 1e-5,
        }
    }

    pub fn forward(&self, x: &Var) -> Var {
        x.layer_norm(&self.weight, &self.bias, self.eps)
    }

    pub fn parameters(&self) -> Vec<Var> {
        vec![self.weight.clone(), self.bias.clone()]
    }
}

/// One pre-norm block, as in `../gpt.py`: x + attention(LN(x)), then x + MLP(LN(x)), where the
/// MLP is Linear(w → 4w), GELU, Linear(4w → w).
pub struct Block {
    pub ln1: LayerNorm,
    pub att: Attention,
    pub ln2: LayerNorm,
    pub fc: Linear,
    pub proj: Linear,
}

impl Block {
    pub fn new(width: usize, heads: usize, rng: &mut Rng) -> Block {
        assert_eq!(width % heads, 0, "width {width} doesn't split into {heads} heads");
        // gpt.py builds attention from two plain nn.Linear layers, so it gets nn.Linear's start
        // (uniform in ±1/√in, biases too), not nn.MultiheadAttention's (lesson 6).
        let att = Attention {
            in_proj: Linear::new(width, 3 * width, rng),
            out_proj: Linear::new(width, width, rng),
            heads,
        };
        Block {
            ln1: LayerNorm::new(width),
            att,
            ln2: LayerNorm::new(width),
            fc: Linear::new(width, 4 * width, rng),
            proj: Linear::new(4 * width, width, rng),
        }
    }

    /// x is [batch, tokens, width]; so is the result.
    pub fn forward(&self, x: &Var) -> Var {
        let x = x + &self.att.forward_causal(&self.ln1.forward(x));
        let h = self.fc.forward(&self.ln2.forward(&x)).gelu();
        &x + &self.proj.forward(&h)
    }

    /// Lesson 15: the same block with dropout where nanoGPT puts it: on the attention weights,
    /// on attention's output just before it is added back (`resid_dropout`), and on the MLP's
    /// output just before it is added back. The residual path itself is never dropped.
    pub fn forward_dropout(&self, x: &Var, drop: &Dropout) -> Var {
        self.forward_tapped(x, drop, crate::hooks::BlockTaps::bare())
    }

    /// The same, with [`crate::hooks`] taps at `attn`, `mlp` and `out` under the given names.
    ///
    /// The names come in already built ([`crate::hooks::BlockTaps`]) rather than being formatted
    /// here: `format!` costs about 17 ns and an allocation against a tap's 0.7, so building them
    /// per pass would be 25 times the cost of the thing it labels.
    ///
    /// With no hooks attached every tap is one thread-local `bool` read and a refcount bump, so
    /// this is the only body: having an untapped copy beside it would be two things to keep in
    /// step for no measurable gain. `tests/hooks.rs` checks the output is bit-identical to the
    /// pre-taps model.
    pub fn forward_tapped(&self, x: &Var, drop: &Dropout, taps: &crate::hooks::BlockTaps) -> Var {
        // `taps.input` is fired HERE rather than by the caller, so that a block driven on its own
        // still reports where its input was — and so that it is fired exactly once, since a
        // modifying hook on a tap fired twice would apply itself twice. (The comment here used to
        // say the opposite of the line below it, which a review caught.)
        let x = &crate::hooks::tap(&taps.input, x);
        let a = self.att.forward_causal_dropout(&self.ln1.forward(x), drop);
        let a = crate::hooks::tap(&taps.attn, &a);
        let x = x + &drop.apply(&a);
        let h = self.fc.forward(&self.ln2.forward(&x)).gelu();
        let m = self.proj.forward(&h);
        let m = crate::hooks::tap(&taps.mlp, &m);
        crate::hooks::tap(&taps.out, &(&x + &drop.apply(&m)))
    }

    pub fn parameters(&self) -> Vec<Var> {
        [
            self.ln1.parameters(),
            self.att.parameters(),
            self.ln2.parameters(),
            self.fc.parameters(),
            self.proj.parameters(),
        ]
        .concat()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// How many distinct tokens (here, characters).
    pub vocab: usize,
    /// The longest stretch of text the model can look back over.
    pub ctx: usize,
    pub width: usize,
    pub layers: usize,
    pub heads: usize,
    /// Reuse the token table as the output head (GPT-2) instead of a separate Linear (gpt.py).
    pub tied: bool,
}

pub struct Gpt {
    pub cfg: Config,
    pub tok: Embedding,
    /// One learned vector per position, [ctx, width] (gpt.py's nn.Embedding(ctx, width)).
    pub pos: Var,
    pub blocks: Vec<Block>,
    pub ln_f: LayerNorm,
    /// None when tied: the logits are then h · tokᵀ.
    pub head: Option<Linear>,
    /// Lesson 15: dropout (p = 0, off, unless set with [`Gpt::set_dropout`]).
    pub drop: Dropout,
    /// One per block, built here so the forward pass never formats a string
    /// ([`crate::hooks::BlockTaps`]).
    taps: Vec<crate::hooks::BlockTaps>,
}

impl Gpt {
    pub fn new(cfg: Config, rng: &mut Rng) -> Gpt {
        let tok = Embedding::new(cfg.vocab, cfg.width, rng);
        let pos = Embedding::new(cfg.ctx, cfg.width, rng).weight;
        let blocks = (0..cfg.layers).map(|_| Block::new(cfg.width, cfg.heads, rng)).collect();
        let head = (!cfg.tied).then(|| Linear::new(cfg.width, cfg.vocab, rng));
        let taps = (0..cfg.layers).map(crate::hooks::BlockTaps::numbered).collect();
        Gpt {
            cfg,
            tok,
            pos,
            blocks,
            ln_f: LayerNorm::new(cfg.width),
            head,
            drop: Dropout::off(),
            taps,
        }
    }

    /// Lesson 15: turn on dropout with probability p, its masks drawn from a stream seeded
    /// with `seed`. p = 0 turns it off.
    pub fn set_dropout(&mut self, p: f32, seed: u64) {
        self.drop = Dropout::new(p, seed);
    }

    /// PyTorch's `model.train()` (true) and `model.eval()` (false). Only dropout cares.
    pub fn set_training(&self, on: bool) {
        self.drop.set_training(on);
    }

    /// ids: a [batch, len] grid of tokens, row by row (len ≤ ctx). Returns logits
    /// [batch * len, vocab]: at every position, a score for each possible next token.
    pub fn forward(&self, ids: &[usize], batch: usize, len: usize) -> Var {
        assert!(
            len <= self.cfg.ctx,
            "{len} tokens, but the model only has {} positions",
            self.cfg.ctx
        );
        let w = self.cfg.width;
        // Dropout (lesson 15) also goes on the token + position vectors, as nanoGPT's
        // `transformer.drop`. With dropout off, every apply hands back its input unchanged.
        let mut x = self
            .drop
            .apply(&(&self.tok.forward(ids, batch, len) + &self.pos.narrow(0, 0, len)));
        x = crate::hooks::tap("embed", &x);
        // zip would silently truncate if these ever had different lengths, and a forward pass
        // that quietly skipped blocks is worse than one that stops.
        assert_eq!(self.blocks.len(), self.taps.len(), "a block has no tap names");
        for (b, taps) in self.blocks.iter().zip(&self.taps) {
            // `forward_tapped` fires `taps.input` itself, so it is not fired here as well:
            // block.<i>.in would otherwise appear twice, and a modifying hook on it would apply
            // itself twice.
            x = b.forward_tapped(&x, &self.drop, taps);
        }
        let h = crate::hooks::tap("final_norm", &self.ln_f.forward(&x)).reshape(&[batch * len, w]);
        let logits = match &self.head {
            Some(head) => head.forward(&h),
            None => h.matmul(&self.tok.weight.t()),
        };
        crate::hooks::tap("logits", &logits)
    }

    /// Mean cross-entropy (in nats) of predicting `targets` (the same grid shifted by one).
    pub fn loss(&self, ids: &[usize], targets: &[usize], batch: usize, len: usize) -> Var {
        self.forward(ids, batch, len).cross_entropy(targets)
    }

    pub fn parameters(&self) -> Vec<Var> {
        let mut ps = vec![self.tok.weight.clone(), self.pos.clone()];
        for b in &self.blocks {
            ps.extend(b.parameters());
        }
        ps.extend(self.ln_f.parameters());
        if let Some(h) = &self.head {
            ps.extend(h.parameters());
        }
        ps
    }

    pub fn parameter_count(&self) -> usize {
        self.parameters().iter().map(|p| p.value().numel()).sum()
    }
}

// ---------- text ----------

/// The simplest tokenizer: every distinct character gets a number, in code point order (what
/// Python's `sorted(set(text))` gives, as in gpt.py).
pub struct Chars {
    pub chars: Vec<char>,
}

impl Chars {
    pub fn new(text: &str) -> Chars {
        let mut chars: Vec<char> = text.chars().collect();
        chars.sort_unstable();
        chars.dedup();
        Chars { chars }
    }

    pub fn encode(&self, text: &str) -> Vec<usize> {
        text.chars()
            .map(|c| {
                self.chars
                    .binary_search(&c)
                    .expect("a character the tokenizer hasn't seen")
            })
            .collect()
    }

    pub fn decode(&self, ids: &[usize]) -> String {
        ids.iter().map(|&i| self.chars[i]).collect()
    }
}

/// Cut the text into blocks of `block` tokens and hold back every `every`-th one (blocks
/// every - 1, 2 every - 1, ..., counting from 0), so the held-out text is spread through the
/// whole file instead of being only its last part. Returns (train, held-out).
pub fn split_blocks(ids: &[usize], block: usize, every: usize) -> (Vec<usize>, Vec<usize>) {
    let (mut train, mut held) = (Vec::new(), Vec::new());
    for (i, chunk) in ids.chunks(block).enumerate() {
        if i % every == every - 1 {
            held.extend_from_slice(chunk);
        } else {
            train.extend_from_slice(chunk);
        }
    }
    (train, held)
}

/// `batch` random windows of `len + 1` tokens: inputs are the first len, targets the last len
/// (the same text shifted one to the left). Both flattened row by row.
pub fn random_windows(data: &[usize], len: usize, batch: usize, rng: &mut Rng) -> (Vec<usize>, Vec<usize>) {
    assert!(data.len() > len, "need more than {len} tokens");
    let (mut x, mut y) = (Vec::with_capacity(batch * len), Vec::with_capacity(batch * len));
    for _ in 0..batch {
        let s = (rng.next_u64() % (data.len() - len) as u64) as usize;
        x.extend_from_slice(&data[s..s + len]);
        y.extend_from_slice(&data[s + 1..s + len + 1]);
    }
    (x, y)
}

/// Average bits per token over the given window starts (each window: `len` inputs, `len`
/// targets), run `chunk` windows at a time. Bits = nats / ln 2. Runs in eval mode (no
/// dropout) and puts the mode back afterwards.
pub fn bits_per_token(model: &Gpt, data: &[usize], starts: &[usize], len: usize, chunk: usize) -> f64 {
    let was = model.drop.training();
    model.set_training(false);
    let mut total = 0.0f64;
    for group in starts.chunks(chunk) {
        let (mut x, mut y) = (Vec::new(), Vec::new());
        for &s in group {
            x.extend_from_slice(&data[s..s + len]);
            y.extend_from_slice(&data[s + 1..s + len + 1]);
        }
        let loss = model.loss(&x, &y, group.len(), len).value().item() as f64;
        total += loss * (group.len() * len) as f64;
    }
    model.set_training(was);
    total / (starts.len() * len) as f64 / std::f64::consts::LN_2
}

/// Window starts that tile the data without overlapping: 0, len, 2 len, ...
pub fn tiling_starts(data_len: usize, len: usize) -> Vec<usize> {
    (0..(data_len - 1) / len).map(|i| i * len).collect()
}

// ---------- baselines, by counting ----------

/// Bits per token of `eval` when each token is guessed from how often it appeared in `train`
/// (a unigram model). Add-k smoothing: every count gets k added, so a token never seen in train
/// still gets a little probability (k = 0 means plain counts, infinite bits for an unseen token).
pub fn unigram_bits(train: &[usize], eval: &[usize], vocab: usize, k: f64) -> f64 {
    let mut count = vec![0u64; vocab];
    for &t in train {
        count[t] += 1;
    }
    let total = train.len() as f64 + k * vocab as f64;
    let bits: f64 = eval.iter().map(|&t| -((count[t] as f64 + k) / total).log2()).sum();
    bits / eval.len() as f64
}

/// Bits per token of `eval` (every token after the first) when each token is guessed from the
/// one before it, using how often each pair appeared in `train` (a bigram model), add-k smoothed.
pub fn bigram_bits(train: &[usize], eval: &[usize], vocab: usize, k: f64) -> f64 {
    let mut pair = vec![0u64; vocab * vocab];
    let mut first = vec![0u64; vocab];
    for w in train.windows(2) {
        pair[w[0] * vocab + w[1]] += 1;
        first[w[0]] += 1;
    }
    let bits: f64 = eval
        .windows(2)
        .map(|w| -((pair[w[0] * vocab + w[1]] as f64 + k) / (first[w[0]] as f64 + k * vocab as f64)).log2())
        .sum();
    bits / (eval.len() - 1) as f64
}

// ---------- sampling ----------

/// Continue `prompt` by `n` tokens. At each step: run the model on the last ctx tokens, take the
/// scores for the next token, divide them by `temperature`, softmax, and draw one with `rng`.
/// Low temperature sharpens the choice towards the top token (0 means always take it: greedy);
/// high flattens it. Same seed, same text. Returns prompt + the new tokens.
pub fn sample(model: &Gpt, prompt: &[usize], n: usize, temperature: f32, rng: &mut Rng) -> Vec<usize> {
    assert!(!prompt.is_empty(), "sampling needs at least one token to start from");
    let was = model.drop.training();
    model.set_training(false); // sampling is always in eval mode
    let mut ids = prompt.to_vec();
    let v = model.cfg.vocab;
    for _ in 0..n {
        let window = &ids[ids.len().saturating_sub(model.cfg.ctx)..];
        let logits = model.forward(window, 1, window.len()).value().to_vec();
        let last = &logits[(window.len() - 1) * v..];
        let next = if temperature == 0.0 {
            (0..v).fold(0, |b, j| if last[j] > last[b] { j } else { b })
        } else {
            let max = last.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
            let weights: Vec<f64> = last
                .iter()
                .map(|&l| ((l as f64 - max) / temperature as f64).exp())
                .collect();
            let mut u = rng.uniform() * weights.iter().sum::<f64>();
            let mut pick = v - 1;
            for (j, &wt) in weights.iter().enumerate() {
                if u < wt {
                    pick = j;
                    break;
                }
                u -= wt;
            }
            pick
        };
        ids.push(next);
    }
    model.set_training(was);
    ids
}
