//! Lesson 4: optimizers. They turn gradients into parameter changes.
//!
//! - **SGD**: step downhill, `p -= lr * grad`. Momentum keeps a running average of past
//!   gradients ("velocity") so steps don't zig-zag.
//! - **AdamW**: gives every number its own step size. It keeps a running average of the
//!   gradient (m) and of the squared gradient (v), and steps by m / √v. A number whose gradient
//!   is always tiny still moves at a sensible speed. The "W" is weight decay done separately:
//!   shrink every weight a little each step, apart from the gradient.

use crate::autograd::Var;
use crate::tensor::Tensor;

pub trait Optimizer {
    fn step(&mut self);
    fn zero_grad(&mut self);
}

fn clear(params: &[Var]) {
    for p in params {
        p.zero_grad();
    }
}

pub struct Sgd {
    params: Vec<Var>,
    pub lr: f32,
    pub momentum: f32,
    velocity: Vec<Option<Tensor>>,
}

impl Sgd {
    pub fn new(params: Vec<Var>, lr: f32, momentum: f32) -> Sgd {
        let velocity = vec![None; params.len()];
        Sgd {
            params,
            lr,
            momentum,
            velocity,
        }
    }

    pub fn params(&self) -> &[Var] {
        &self.params
    }

    /// The momentum buffers. A slot is `None` until the first step that gave its parameter a
    /// gradient, and that is not the same as zeros: the first step uses `v = g`, not
    /// `v = momentum * 0 + g`. Anything saving this state has to keep the difference.
    pub fn velocity(&self) -> &[Option<Tensor>] {
        &self.velocity
    }

    /// Put the momentum buffers back ([`crate::snapshot`]). One slot per parameter.
    pub fn set_velocity(&mut self, velocity: Vec<Option<Tensor>>) {
        assert_eq!(
            velocity.len(),
            self.params.len(),
            "{} momentum slots for {} parameters",
            velocity.len(),
            self.params.len()
        );
        self.velocity = velocity;
    }
}

impl Optimizer for Sgd {
    fn step(&mut self) {
        for (p, vel) in self.params.iter().zip(&mut self.velocity) {
            let Some(g) = p.grad() else { continue }; // no gradient this step: leave it alone
                                                      // PyTorch's form: v = momentum * v + g (the first step uses v = g).
            let v = match vel.take() {
                Some(old) => old.zip_with(&g, |v, g| self.momentum * v + g),
                None => g,
            };
            let lr = self.lr;
            p.set_value(p.value().zip_with(&v, |p, v| p - lr * v));
            *vel = Some(v);
        }
    }

    fn zero_grad(&mut self) {
        clear(&self.params);
    }
}

pub struct AdamW {
    params: Vec<Var>,
    pub lr: f32,
    pub betas: (f32, f32),
    pub eps: f32,
    pub weight_decay: f32,
    /// Which parameters weight decay touches (all of them unless [`AdamW::decay_matrices_only`]).
    decay: Vec<bool>,
    m: Vec<Tensor>,
    v: Vec<Tensor>,
    t: i32,
}

impl AdamW {
    /// PyTorch's defaults are lr 1e-3, betas (0.9, 0.999), eps 1e-8, weight_decay 0.01.
    pub fn new(params: Vec<Var>, lr: f32) -> AdamW {
        let m = params.iter().map(|p| Tensor::zeros(&p.shape())).collect::<Vec<_>>();
        let v = m.clone();
        let decay = vec![true; params.len()];
        AdamW {
            params,
            lr,
            betas: (0.9, 0.999),
            eps: 1e-8,
            weight_decay: 0.01,
            decay,
            m,
            v,
            t: 0,
        }
    }

    /// Lesson 15: decay only the parameters with 2 or more dimensions (matmul weights and
    /// embedding tables), not biases or LayerNorm's scale and shift. nanoGPT and most GPT
    /// training does this with two PyTorch parameter groups. PyTorch's plain
    /// `AdamW(model.parameters())` decays everything, which is what lesson 14 did.
    pub fn decay_matrices_only(mut self) -> AdamW {
        self.decay = self.params.iter().map(|p| p.shape().len() >= 2).collect();
        self
    }

    pub fn params(&self) -> &[Var] {
        &self.params
    }

    /// The running average of the gradient, one tensor per parameter.
    pub fn m(&self) -> &[Tensor] {
        &self.m
    }

    /// The running average of the squared gradient.
    pub fn v(&self) -> &[Tensor] {
        &self.v
    }

    /// How many steps this optimizer has taken. The piece most often left out of a saved
    /// state, and the loudest when it is: the step is divided by `1 - beta^t`, so a run resumed
    /// at `t = 0` takes a bias-corrected first step — the size of the learning rate in the
    /// gradient's direction, however small the gradient — which shows up as a kick in the loss
    /// curve at exactly the point you resumed, and looks like a bug in the model.
    pub fn t(&self) -> i32 {
        self.t
    }

    /// Which parameters weight decay touches.
    pub fn decay(&self) -> &[bool] {
        &self.decay
    }

    /// Put `m`, `v` and the step count back ([`crate::snapshot`]).
    pub fn set_state(&mut self, m: Vec<Tensor>, v: Vec<Tensor>, t: i32) {
        assert_eq!(
            m.len(),
            self.params.len(),
            "{} m tensors for {} parameters",
            m.len(),
            self.params.len()
        );
        assert_eq!(
            v.len(),
            self.params.len(),
            "{} v tensors for {} parameters",
            v.len(),
            self.params.len()
        );
        self.m = m;
        self.v = v;
        self.t = t;
    }

    /// Put the weight-decay mask back ([`crate::snapshot`]).
    pub fn set_decay(&mut self, decay: Vec<bool>) {
        assert_eq!(
            decay.len(),
            self.params.len(),
            "{} decay flags for {} parameters",
            decay.len(),
            self.params.len()
        );
        self.decay = decay;
    }
}

impl Optimizer for AdamW {
    fn step(&mut self) {
        self.t += 1;
        let (b1, b2, lr, eps, wd) = (self.betas.0, self.betas.1, self.lr, self.eps, self.weight_decay);
        // m and v start at 0, so early on they're too small. Dividing by (1 - beta^t) corrects that.
        let (fix1, fix2) = (1.0 - b1.powi(self.t), 1.0 - b2.powi(self.t));
        for (i, p) in self.params.iter().enumerate() {
            // Decoupled weight decay: applies even when this step has no gradient for p.
            let wd = if self.decay[i] { wd } else { 0.0 };
            let decayed = p.value().map(|x| x * (1.0 - lr * wd));
            let Some(g) = p.grad() else {
                p.set_value(decayed);
                continue;
            };
            self.m[i] = self.m[i].zip_with(&g, |m, g| b1 * m + (1.0 - b1) * g);
            self.v[i] = self.v[i].zip_with(&g, |v, g| b2 * v + (1.0 - b2) * g * g);
            let step = self.m[i].zip_with(&self.v[i], |m, v| lr * (m / fix1) / ((v / fix2).sqrt() + eps));
            p.set_value(decayed.sub(&step));
        }
    }

    fn zero_grad(&mut self) {
        clear(&self.params);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sgd_steps_downhill() {
        let p = Var::param(Tensor::from_vec(vec![1.0, -2.0], &[2]));
        let mut opt = Sgd::new(vec![p.clone()], 0.1, 0.0);
        p.powf(2.0).sum().backward(); // grad = 2p = [2, -4]
        opt.step();
        let v = p.value().to_vec();
        assert!((v[0] - 0.8).abs() < 1e-6 && (v[1] + 1.6).abs() < 1e-6);
    }

    #[test]
    fn adam_first_step_is_lr_in_the_gradient_direction() {
        // After bias correction, step 1 is m/√v = g/|g|: lr times the sign, however big g is.
        let p = Var::param(Tensor::from_vec(vec![0.0, 0.0], &[2]));
        let mut opt = AdamW::new(vec![p.clone()], 0.01);
        opt.weight_decay = 0.0;
        let target = Var::constant(Tensor::from_vec(vec![1000.0, -0.001], &[2]));
        (&p - &target).powf(2.0).sum().backward();
        opt.step();
        let v = p.value().to_vec();
        assert!((v[0] - 0.01).abs() < 1e-5 && (v[1] + 0.01).abs() < 1e-5, "{v:?}");
    }

    #[test]
    fn adamw_decay_shrinks_weights_without_a_gradient() {
        let p = Var::param(Tensor::full(&[3], 2.0));
        let mut opt = AdamW::new(vec![p.clone()], 0.1);
        opt.step(); // no backward: only the decay acts
        assert_eq!(p.value().to_vec(), vec![2.0 * (1.0 - 0.1 * 0.01); 3]);
    }
}
