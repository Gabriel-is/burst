//! Lessons 19 and 20: training on the GPU, start to finish (SGD, then AdamW).
//!
//! Lesson 17 kept the forward pass on the GPU. Training also needs backward and the optimizer
//! step, and if those run on the CPU every gradient has to come back each step. So here they
//! run on the GPU too, and a whole training step (forward, backward, update) is one command
//! buffer with one wait. Nothing comes back to the CPU unless you ask.
//!
//! There's no general autograd here: lesson 4's tape works on CPU tensors. Instead the
//! backward pass of lesson 17's residual MLP stack is written out by hand, the way a fused
//! kernel library would. For one block, x' = x + h with u = x W1ᵀ + b1, g = GELU(u),
//! h = g W2ᵀ + b2, and d the gradient arriving at x':
//! - dW2 = dᵀ g,  db2 = column totals of d,  dg = d W2
//! - du = dg · GELU'(u)
//! - dW1 = duᵀ x,  db1 = column totals of du
//! - dx = d + du W1   (the d is the residual path: x reaches x' directly too)
//!
//! Every transpose there is read in place by the matmul kernel ([`Device::matmul`]'s flags).
//! The CPU's autograd (lesson 4) is the check: same model, same numbers, gradients compared
//! in `tests/lesson19.rs`.

use crate::resident::{Device, GpuTensor};

/// What backward needs from forward, per block: its input x, u (before GELU) and g (after).
pub struct Saved<'a> {
    input: &'a GpuTensor,
    /// The inputs of blocks 1, 2, ... (block 0's is `input`).
    later: Vec<GpuTensor>,
    us: Vec<GpuTensor>,
    gs: Vec<GpuTensor>,
}

impl Saved<'_> {
    fn x(&self, block: usize) -> &GpuTensor {
        if block == 0 {
            self.input
        } else {
            &self.later[block - 1]
        }
    }
}

/// The forward pass of lesson 17's stack, keeping what backward needs.
pub fn forward_saving<'a>(dev: &Device, weights: &[[GpuTensor; 4]], x: &'a GpuTensor) -> (GpuTensor, Saved<'a>) {
    let mut saved = Saved {
        input: x,
        later: vec![],
        us: vec![],
        gs: vec![],
    };
    for (l, [w1, b1, w2, b2]) in weights.iter().enumerate() {
        let x = saved.x(l);
        let u = dev.linear(x, w1, b1);
        let g = dev.gelu_tanh(&u);
        let next = dev.add(x, &dev.linear(&g, w2, b2));
        saved.us.push(u);
        saved.gs.push(g);
        saved.later.push(next);
    }
    let out = saved.later.pop().expect("no blocks");
    (out, saved)
}

/// Backward from `d`, the gradient of the loss with respect to the output. Returns
/// [dW1, db1, dW2, db2] per block, in the weights' order.
pub fn backward(dev: &Device, weights: &[[GpuTensor; 4]], saved: &Saved, d: GpuTensor) -> Vec<[GpuTensor; 4]> {
    let mut grads = Vec::with_capacity(weights.len());
    let mut d = d;
    for l in (0..weights.len()).rev() {
        let [w1, _, w2, _] = &weights[l];
        let (x, u, g) = (saved.x(l), &saved.us[l], &saved.gs[l]);
        let dw2 = dev.matmul(&d, true, g, false); // dᵀ g: [w, 4w]
        let db2 = dev.sum_rows(&d);
        let dg = dev.matmul(&d, false, w2, false); // d W2: [rows, 4w]
        let du = dev.gelu_tanh_back(u, &dg);
        let dw1 = dev.matmul(&du, true, x, false); // duᵀ x: [4w, w]
        let db1 = dev.sum_rows(&du);
        let dx = dev.add(&d, &dev.matmul(&du, false, w1, false));
        grads.push([dw1, db1, dw2, db2]);
        d = dx;
    }
    grads.reverse();
    grads
}

/// One SGD step on mean squared error against `y`, all on the GPU. Returns the output of the
/// forward pass (before the update), still on the GPU. Nothing waits: call `dev.flush()` (or
/// download something) to run it.
pub fn sgd_step(dev: &Device, weights: &[[GpuTensor; 4]], x: &GpuTensor, y: &GpuTensor, lr: f32) -> GpuTensor {
    let (out, grads) = loss_grads(dev, weights, x, y);
    for (ws, gs) in weights.iter().zip(&grads) {
        for (w, g) in ws.iter().zip(gs) {
            dev.sgd_step(w, g, lr);
        }
    }
    out
}

/// Forward and backward for mean squared error against y: (the output, every gradient).
pub fn loss_grads(
    dev: &Device,
    weights: &[[GpuTensor; 4]],
    x: &GpuTensor,
    y: &GpuTensor,
) -> (GpuTensor, Vec<[GpuTensor; 4]>) {
    let (out, saved) = forward_saving(dev, weights, x);
    let d = dev.sub_scale(&out, y, 2.0 / out.numel() as f32);
    let grads = backward(dev, weights, &saved, d);
    (out, grads)
}

/// Lesson 20: AdamW with its running averages kept on the GPU, next to the weights.
/// PyTorch's defaults, like burst's CPU AdamW: betas (0.9, 0.999), eps 1e-8, decay 0.01.
pub struct GpuAdamW {
    pub lr: f32,
    pub betas: (f32, f32),
    pub eps: f32,
    pub weight_decay: f32,
    m: Vec<[GpuTensor; 4]>,
    v: Vec<[GpuTensor; 4]>,
    t: i32,
}

impl GpuAdamW {
    pub fn new(dev: &Device, weights: &[[GpuTensor; 4]], lr: f32) -> GpuAdamW {
        let zeros = || {
            weights
                .iter()
                .map(|ws| [0, 1, 2, 3].map(|i| dev.upload(&crate::Tensor::zeros(ws[i].shape()))))
                .collect::<Vec<_>>()
        };
        GpuAdamW {
            lr,
            betas: (0.9, 0.999),
            eps: 1e-8,
            weight_decay: 0.01,
            m: zeros(),
            v: zeros(),
            t: 0,
        }
    }

    /// One step: every weight updated in place from its gradient.
    pub fn step(&mut self, dev: &Device, weights: &[[GpuTensor; 4]], grads: &[[GpuTensor; 4]]) {
        self.t += 1;
        // The same f32 arithmetic as src/optim.rs, so both start each step from the same fix.
        let fix = (1.0 - self.betas.0.powi(self.t), 1.0 - self.betas.1.powi(self.t));
        for l in 0..weights.len() {
            for i in 0..4 {
                dev.adamw_step(
                    &weights[l][i],
                    &grads[l][i],
                    &self.m[l][i],
                    &self.v[l][i],
                    self.lr,
                    self.betas,
                    self.eps,
                    self.weight_decay,
                    fix,
                );
            }
        }
    }
}

/// The same model and loss on the CPU with lesson 4's autograd, as the reference: each block's
/// [w1, b1, w2, b2] as parameters. Returns (output, mean squared error).
pub fn cpu_loss(params: &[[crate::Var; 4]], x: &crate::Tensor, y: &crate::Tensor) -> (crate::Var, crate::Var) {
    use crate::Var;
    let mut h = Var::constant(x.clone());
    for [w1, b1, w2, b2] in params {
        let g = h.matmul(&w1.t()).add(b1).gelu_tanh();
        h = h.add(&g.matmul(&w2.t()).add(b2));
    }
    let loss = h.sub(&Var::constant(y.clone())).powf(2.0).mean();
    (h, loss)
}
