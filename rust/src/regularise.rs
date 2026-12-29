//! Lesson 15: fighting overfitting.
//!
//! Lesson 14's GPT learned its 72,000 training characters too well: held-out loss was best at
//! step 900 and then rose. Three standard fixes, each written out here:
//!
//! - **Dropout**, as PyTorch's `nn.Dropout` does it: in training, each number is zeroed with
//!   chance p and the survivors are multiplied by 1/(1 - p) ("inverted" dropout), so the
//!   expected value of every number is unchanged. In eval mode it does nothing at all. The
//!   masks come from a seeded [`Rng`], so a run with dropout repeats bit for bit.
//! - **Early stopping**: keep a copy of the parameters from the best held-out evaluation
//!   ([`Checkpoint`]) and put it back at the end.
//! - **GPT-2's starting values** ([`gpt2_init`]): every weight normal with spread 0.02, biases
//!   0, and the two layers that write into the residual stream (attention's output projection
//!   and the MLP's second Linear) scaled down by √(2 · layers). Weight decay settings live on
//!   [`crate::optim::AdamW`].

use std::cell::{Cell, RefCell};

use crate::autograd::Var;
use crate::gpt::Gpt;
use crate::rng::Rng;
use crate::tensor::Tensor;

/// A dropout mask for `shape`: each entry 0 with chance p, else 1/(1 - p). PyTorch draws
/// `bernoulli(1 - p)` and scales the survivors the same way. p = 1 gives all zeros (PyTorch
/// does the same, rather than dividing by 0).
pub fn dropout_mask(shape: &[usize], p: f32, rng: &mut Rng) -> Tensor {
    assert!((0.0..=1.0).contains(&p), "dropout probability {p} isn't between 0 and 1");
    let n: usize = shape.iter().product();
    let keep = if p < 1.0 { 1.0 / (1.0 - p) } else { 0.0 };
    let p = p as f64;
    let v = (0..n).map(|_| if rng.uniform() < p { 0.0 } else { keep }).collect();
    Tensor::from_vec(v, shape)
}

impl Var {
    /// Multiply by a fixed mask (what dropout does once the mask is drawn). The gradient is
    /// the incoming gradient times the same mask, so a dropped number gets exactly 0 and a kept
    /// one gets exactly 1/(1 - p) times the gradient.
    pub fn dropout_with_mask(&self, mask: &Tensor) -> Var {
        assert_eq!(self.shape(), mask.shape(), "dropout mask has the wrong shape");
        let m = mask.clone();
        Var::from_op(self.value().mul(mask), vec![self.clone()], move |g| vec![g.mul(&m)])
    }

    /// Inverted dropout with probability p, drawing the mask from `rng`. Always on: use
    /// [`Dropout`] for a layer with a train/eval switch.
    pub fn dropout(&self, p: f32, rng: &mut Rng) -> Var {
        self.dropout_with_mask(&dropout_mask(&self.shape(), p, rng))
    }
}

/// A model's dropout: one probability, one seeded random stream shared by every place it's
/// applied, and the train/eval switch (PyTorch's `model.train()` / `model.eval()`).
/// It does nothing when p is 0 or in eval mode: the input comes back untouched, no op is
/// recorded and no random numbers are drawn, so p = 0 trains exactly like lesson 14.
pub struct Dropout {
    pub p: f32,
    rng: RefCell<Rng>,
    training: Cell<bool>,
}

impl Dropout {
    pub fn new(p: f32, seed: u64) -> Dropout {
        assert!((0.0..=1.0).contains(&p), "dropout probability {p} isn't between 0 and 1");
        Dropout { p, rng: RefCell::new(Rng::new(seed)), training: Cell::new(true) }
    }

    pub fn off() -> Dropout {
        Dropout::new(0.0, 0)
    }

    pub fn set_training(&self, on: bool) {
        self.training.set(on);
    }

    pub fn training(&self) -> bool {
        self.training.get()
    }

    /// Start the random stream again from `seed` (so two runs can be given the same masks).
    pub fn reseed(&self, seed: u64) {
        *self.rng.borrow_mut() = Rng::new(seed);
    }

    /// Where the mask stream has got to. Part of a model's state, and easy to forget: restore
    /// the weights without this and the next masks are different ones, so training carries on
    /// along a different path. How many numbers it has drawn depends on the shapes it was
    /// applied to, so it cannot be worked out from a step count either.
    pub fn rng_state(&self) -> u64 {
        self.rng.borrow().state()
    }

    /// Put the mask stream back where [`Dropout::rng_state`] found it.
    pub fn set_rng_state(&self, state: u64) {
        *self.rng.borrow_mut() = Rng::from_state(state);
    }

    pub fn apply(&self, x: &Var) -> Var {
        if !self.training.get() || self.p == 0.0 {
            return x.clone();
        }
        x.dropout(self.p, &mut self.rng.borrow_mut())
    }
}

/// A copy of every parameter's numbers, for early stopping: save at the best held-out score,
/// restore at the end.
pub struct Checkpoint {
    values: Vec<Tensor>,
}

impl Checkpoint {
    pub fn save(params: &[Var]) -> Checkpoint {
        // to_vec copies: the optimizer replaces parameter tensors, but a real copy is cheap
        // insurance against anything writing in place.
        Checkpoint { values: params.iter().map(|p| Tensor::from_vec(p.value().to_vec(), &p.shape())).collect() }
    }

    pub fn restore(&self, params: &[Var]) {
        assert_eq!(params.len(), self.values.len(), "checkpoint is for a different model");
        for (p, v) in params.iter().zip(&self.values) {
            p.set_value(Tensor::from_vec(v.to_vec(), v.shape()));
        }
    }
}

/// Normal random numbers with the given spread.
fn normal(shape: &[usize], std: f32, rng: &mut Rng) -> Tensor {
    let n: usize = shape.iter().product();
    Tensor::from_vec((0..n).map(|_| rng.normal() as f32 * std).collect(), shape)
}

/// GPT-2's starting values, as nanoGPT writes them: every Linear weight and both embedding
/// tables normal with spread 0.02, every Linear bias 0, LayerNorm left at 1 and 0. The two
/// projections that add into the residual stream in each block (attention's output and the
/// MLP's second Linear) get spread 0.02 / √(2 · layers): each block adds two things to the
/// stream, so with 2 · layers additions of independent numbers the stream's spread would grow
/// like √(2 · layers), and this cancels it. With a tied head the token table is the head, so
/// its spread 0.02 is what keeps the first scores small.
pub fn gpt2_init(model: &Gpt, rng: &mut Rng) {
    let resid = 0.02 / (2.0 * model.cfg.layers as f32).sqrt();
    let set = |v: &Var, t: Tensor| v.set_value(t);
    set(&model.tok.weight, normal(&model.tok.weight.shape(), 0.02, rng));
    set(&model.pos, normal(&model.pos.shape(), 0.02, rng));
    for b in &model.blocks {
        for (lin, std) in [(&b.att.in_proj, 0.02), (&b.att.out_proj, resid), (&b.fc, 0.02), (&b.proj, resid)] {
            set(&lin.weight, normal(&lin.weight.shape(), std, rng));
            set(&lin.bias, Tensor::zeros(&lin.bias.shape()));
        }
    }
    if let Some(h) = &model.head {
        set(&h.weight, normal(&h.weight.shape(), 0.02, rng));
        set(&h.bias, Tensor::zeros(&h.bias.shape()));
    }
}
