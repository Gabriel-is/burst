//! Lesson 6: the grokking experiment from `../grok.py`, rebuilt on burst.
//!
//! A world is a table a ⊛ b = c over P symbols. The model sees part of the table and must
//! predict the rest. In a lawful world, c = (2a + 3b) mod P, so the hidden cells follow a rule.
//! In a random world they don't. Token ids are scrambled, so the numbers carry no hint.
//!
//! "Grokking" (Power et al. 2022): the model first memorises the shown cells, then much later
//! suddenly gets the hidden ones right. `../interpret.py` found the PyTorch model had built
//! clock arithmetic: its embedding put most of its energy into a few Fourier frequencies.
//! [`fourier_energy`] repeats that measurement.

use crate::autograd::Var;
use crate::nn::{Attention, Embedding, Linear, Mlp};
use crate::rng::Rng;
use crate::tensor::Tensor;

pub struct World {
    pub p: usize,
    /// Token-id pairs [a0, b0, a1, b1, ...] and the answer token for each pair.
    pub train: (Vec<usize>, Vec<usize>),
    pub test: (Vec<usize>, Vec<usize>),
    /// perm[number] = the token id that stands for that number.
    pub perm: Vec<usize>,
}

pub fn world(p: usize, lawful: bool, frac: f64, seed: u64) -> World {
    let mut rng = Rng::new(seed);
    let perm = rng.permutation(p);
    let mut cells: Vec<(usize, usize, usize)> = Vec::with_capacity(p * p);
    for a in 0..p {
        for b in 0..p {
            let c = if lawful {
                (2 * a + 3 * b) % p
            } else {
                (rng.next_u64() % p as u64) as usize
            };
            cells.push((perm[a], perm[b], perm[c]));
        }
    }
    let order = rng.permutation(p * p);
    let k = (frac * (p * p) as f64) as usize;
    let split = |idx: &[usize]| {
        let x = idx.iter().flat_map(|&i| [cells[i].0, cells[i].1]).collect();
        let y = idx.iter().map(|&i| cells[i].2).collect();
        (x, y)
    };
    World {
        p,
        train: split(&order[..k]),
        test: split(&order[k..]),
        perm,
    }
}

/// The model from grok.py: embed a and b, add a position vector, one attention layer and one
/// MLP (each added back onto its input, a "residual"), then predict c from the last position.
///
/// One shortcut, which gives exactly the same outputs: only the last position's result is used,
/// so the MLP runs on that position alone. grok.py runs it on both and throws one away.
pub struct Tiny {
    pub emb: Embedding,
    pub pos: Var,
    pub att: Attention,
    pub mlp: Mlp,
    pub out: Linear,
}

impl Tiny {
    pub fn new(p: usize, width: usize, heads: usize, rng: &mut Rng) -> Tiny {
        let emb = Embedding::new(p, width, rng);
        let pos = Var::param(Tensor::from_vec(
            (0..2 * width).map(|_| rng.normal() as f32 * 0.02).collect(),
            &[2, width],
        ));
        let att = Attention::new(width, heads, rng);
        let mlp = Mlp::new(&[width, 4 * width, width], rng);
        let out = Linear::new(width, p, rng);
        Tiny {
            emb,
            pos,
            att,
            mlp,
            out,
        }
    }

    /// pairs = [a0, b0, a1, b1, ...]; returns logits [pairs.len() / 2, p].
    pub fn forward(&self, pairs: &[usize]) -> Var {
        let n = pairs.len() / 2;
        let width = self.pos.shape()[1];
        let h = &self.emb.forward(pairs, n, 2) + &self.pos;
        let h = &h + &self.att.forward(&h);
        let last = h.narrow(1, 1, 1).reshape(&[n, width]);
        let last = &last + &self.mlp.forward(&last);
        self.out.forward(&last)
    }

    pub fn parameters(&self) -> Vec<Var> {
        let mut ps = vec![self.emb.weight.clone(), self.pos.clone()];
        ps.extend(self.att.parameters());
        ps.extend(self.mlp.parameters());
        ps.extend(self.out.parameters());
        ps
    }
}

/// Share of the embedding's energy at each frequency k = 0..=P/2 along the number line,
/// with k = 0 (the average) set to 0, as in interpret.py.
///
/// Row v of the table is put in number order (the embedding of the number v), then for each
/// frequency k: energy = Σ over the width of |Σ_v E[v] · e^(-2πi k v / P)|². A model doing clock
/// arithmetic represents v by points on circles, cos(2πkv/P) and sin(2πkv/P), for a few k,
/// so its energy piles up at those k.
pub fn fourier_energy(table: &Tensor, perm: &[usize], p: usize) -> Vec<f64> {
    let w = table.shape()[1];
    let rows: Vec<Vec<f32>> = (0..p).map(|v| table.index_rows(&[perm[v]]).to_vec()).collect();
    let mut power = vec![0.0f64; p / 2 + 1];
    for (k, slot) in power.iter_mut().enumerate().skip(1) {
        for j in 0..w {
            let (mut re, mut im) = (0.0f64, 0.0f64);
            for (v, row) in rows.iter().enumerate() {
                let angle = std::f64::consts::TAU * (k * v) as f64 / p as f64;
                re += row[j] as f64 * angle.cos();
                im -= row[j] as f64 * angle.sin();
            }
            *slot += re * re + im * im;
        }
    }
    let total: f64 = power.iter().sum();
    power.iter().map(|e| e / total).collect()
}

/// Share of energy in the `n` strongest frequencies.
pub fn top_share(energy: &[f64], n: usize) -> f64 {
    let mut e = energy.to_vec();
    e.sort_by(|a, b| b.partial_cmp(a).unwrap());
    e.iter().take(n).sum()
}
