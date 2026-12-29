//! Lesson 12: low precision, emulated in software.
//!
//! A float is three fields of bits: a sign, an **exponent** (which power of 2) and a **mantissa**
//! (the digits after the leading 1). Fewer mantissa bits = coarser steps between neighbours;
//! fewer exponent bits = a smaller range before numbers overflow to infinity or underflow to 0.
//!
//! | format | bits | exponent bits | mantissa bits | largest | smallest normal | step just above 1 |
//! |---|---|---|---|---|---|---|
//! | f32  | 32 | 8 | 23 | 3.4e38 | 1.2e-38 | 2^-23 |
//! | bf16 | 16 | 8 | 7  | 3.4e38 | 1.2e-38 | 2^-7 = 0.0078 |
//! | fp16 | 16 | 5 | 10 | 65504  | 6.1e-5  | 2^-10 = 0.00098 |
//!
//! bf16 is f32 with the bottom 16 bits cut off: same range, little precision. fp16 has more
//! precision but a tiny range, so small numbers (gradients!) fall off the bottom.
//! Below fp16's smallest normal number come **subnormals**: the exponent is stuck at its
//! minimum and the leading 1 becomes a 0, so precision fades out gradually down to 2^-24.
//!
//! Rounding is **round to nearest, ties to even**: pick the closer neighbour, and on an exact
//! tie pick the one whose last mantissa bit is 0. (Always rounding ties up would bias sums upward.)
//!
//! burst has no bf16 or fp16 tensors. Instead, numbers stay f32 but are rounded to what the
//! format could hold ([`round_to`], [`Var::cast`]), at the points where a real low-precision run
//! would store them. Every value then is exactly a bf16 or fp16 value. What this does NOT
//! emulate: the arithmetic inside an op is still f32 (like tensor cores, which multiply in fp16
//! but add up in f32), and nothing runs faster.

use std::cell::Cell;

use crate::autograd::Var;
use crate::nn::Mlp;
use crate::tensor::Tensor;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Format {
    Bf16,
    Fp16,
}

/// f32 → bf16 bits: keep the top 16 bits, rounding the bottom 16 to nearest, ties to even.
pub fn f32_to_bf16(x: f32) -> u16 {
    let b = x.to_bits();
    if x.is_nan() {
        return ((b >> 16) as u16) | 0x0040; // stay NaN (rounding could turn it into infinity)
    }
    // Adding 0x7FFF rounds up exactly when the bottom half is past halfway; the extra +1 when the
    // kept part is odd turns an exact tie into a round-up to even. Overflow carries into the
    // exponent, which is right: the largest numbers round up to infinity.
    let odd = (b >> 16) & 1;
    ((b + 0x7FFF + odd) >> 16) as u16
}

pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

/// f32 → fp16 bits, round to nearest, ties to even, with subnormals and overflow to infinity.
pub fn f32_to_fp16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xFF) as i32;
    let man = b & 0x7F_FFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if man != 0 { 0x200 } else { 0 }; // infinity, or NaN
    }
    let e = exp - 127 + 15; // fp16's exponent field for this number
    if e >= 31 {
        return sign | 0x7C00; // too big: infinity
    }
    if e <= 0 {
        // Subnormal (or zero) in fp16: count in units of 2^-24. The value is m · 2^(exp-150)
        // with m the 24-bit mantissa including its leading 1, so units = m >> (126 - exp).
        let shift = 126 - exp; // at least 14
        if shift > 24 {
            return sign; // under half of 2^-24 (f32 subnormals land here too): rounds to 0
        }
        let m = 0x80_0000 | man;
        let (q, rem, half) = (m >> shift, m & ((1 << shift) - 1), 1u32 << (shift - 1));
        let q = if rem > half || (rem == half && q & 1 == 1) {
            q + 1
        } else {
            q
        };
        return sign | q as u16; // q = 0x400 means it rounded up to the smallest normal: still right
    }
    // Normal: keep 10 of the 23 mantissa bits. A carry out of the mantissa bumps the exponent,
    // and out of the largest exponent gives 0x7C00, infinity.
    let kept = ((e as u32) << 10) | (man >> 13);
    let (rem, half) = (man & 0x1FFF, 0x1000);
    let kept = if rem > half || (rem == half && kept & 1 == 1) {
        kept + 1
    } else {
        kept
    };
    sign | kept as u16
}

pub fn fp16_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let (exp, man) = ((h >> 10) & 0x1F, (h & 0x3FF) as u32);
    match exp {
        0 => sign * man as f32 * 2f32.powi(-24), // subnormal: exact in f32
        31 if man == 0 => sign * f32::INFINITY,
        31 => f32::NAN,
        _ => f32::from_bits(((h as u32 & 0x8000) << 16) | ((exp as u32 + 127 - 15) << 23) | (man << 13)),
    }
}

impl Format {
    /// The nearest number this format can hold (as an f32).
    pub fn round(self, x: f32) -> f32 {
        match self {
            Format::Bf16 => bf16_to_f32(f32_to_bf16(x)),
            Format::Fp16 => fp16_to_f32(f32_to_fp16(x)),
        }
    }
}

/// Round every number of a tensor to what `format` can hold. The cheap way to emulate storing a
/// tensor in that format: apply it after each optimizer step, or to gradients.
pub fn round_to(t: &Tensor, format: Format) -> Tensor {
    t.map(|x| format.round(x))
}

thread_local! {
    /// (gradient numbers that reached a cast nonzero, how many of those became exactly 0).
    static UNDERFLOW: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
}

/// Take (and reset) this thread's underflow count from [`Var::cast`]'s backward passes.
pub fn take_underflow() -> (u64, u64) {
    UNDERFLOW.with(|c| c.replace((0, 0)))
}

impl Var {
    /// Pretend this tensor is stored in `format`, like `.half()` in PyTorch. Forward: round the
    /// values. Backward: the gradient of a low-precision tensor is low precision too, so round
    /// the incoming gradient. That is where fp16 gradients underflow to 0.
    pub fn cast(&self, format: Format) -> Var {
        Var::from_op(round_to(&self.value(), format), vec![self.clone()], move |g| {
            let gv = g.to_vec();
            let (mut nonzero, mut flushed) = (0u64, 0u64);
            let out: Vec<f32> = gv
                .iter()
                .map(|&x| {
                    let r = format.round(x);
                    if x != 0.0 {
                        nonzero += 1;
                        if r == 0.0 {
                            flushed += 1;
                        }
                    }
                    r
                })
                .collect();
            UNDERFLOW.with(|c| {
                let (a, b) = c.get();
                c.set((a + nonzero, b + flushed));
            });
            vec![Tensor::from_vec(out, g.shape())]
        })
    }
}

/// An MLP forward pass in "mixed precision", like PyTorch's autocast: each layer's input,
/// weight and bias are cast to `format` before the matmul, and its output is stored in
/// `format`. `None` runs it all in f32 (the same as `Mlp::forward`).
pub fn mlp_forward_cast(mlp: &Mlp, x: &Var, format: Option<Format>) -> Var {
    let c = |v: &Var| match format {
        Some(f) => v.cast(f),
        None => v.clone(),
    };
    let last = mlp.layers.len() - 1;
    mlp.layers.iter().enumerate().fold(x.clone(), |h, (i, layer)| {
        let y = c(&(&c(&h).matmul(&c(&layer.weight).t()) + &c(&layer.bias)));
        if i == last {
            y
        } else {
            y.relu()
        }
    })
}

// ---------- the edges, on the lesson 4 spiral ----------

/// Where the weights live during training.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Storage {
    /// Everything f32.
    F32,
    /// Weights stored only in bf16: after each step they're rounded back to bf16.
    Bf16,
    /// The network runs on bf16 copies, but the optimizer updates an f32 **master copy** and
    /// the bf16 weights are re-made from it each step (what PyTorch's AMP and most bf16
    /// training setups do).
    Bf16Master,
}

pub struct StorageRun {
    pub loss: f32,
    pub accuracy: f32,
    /// Of all weight updates the optimizer asked for, the share that changed nothing because
    /// they were smaller than half a step of the stored format (0 for f32 and for the master copy,
    /// whose f32 numbers keep every update).
    pub vanished: f64,
}

/// Train lesson 4's 2-32-32-3 spiral net with AdamW, weights stored as `storage` says.
pub fn spiral_storage_run(storage: Storage, lr: f32, steps: usize, seed: u64) -> StorageRun {
    use crate::data::{accuracy, spiral};
    use crate::optim::{AdamW, Optimizer};
    let mut rng = crate::rng::Rng::new(seed);
    let (x, y) = spiral(100, 3, &mut rng);
    let x = Var::constant(x);
    let net = Mlp::new(&[2, 32, 32, 3], &mut rng);
    let params = net.parameters();
    let mut master: Vec<Tensor> = params.iter().map(|p| p.value()).collect();
    if storage != Storage::F32 {
        for p in &params {
            p.set_value(round_to(&p.value(), Format::Bf16));
        }
    }
    let mut opt = AdamW::new(params.clone(), lr);
    let (mut asked, mut lost) = (0u64, 0u64);
    for _ in 0..steps {
        let loss = net.forward(&x).cross_entropy(&y);
        opt.zero_grad();
        loss.backward();
        match storage {
            Storage::F32 => opt.step(),
            Storage::Bf16 => {
                let before: Vec<Tensor> = params.iter().map(|p| p.value()).collect();
                opt.step();
                for (p, old) in params.iter().zip(&before) {
                    let wanted = p.value();
                    let stored = round_to(&wanted, Format::Bf16);
                    for ((o, w), s) in old.to_vec().iter().zip(wanted.to_vec()).zip(stored.to_vec()) {
                        if w != *o {
                            asked += 1;
                            if s == *o {
                                lost += 1;
                            }
                        }
                    }
                    p.set_value(stored);
                }
            }
            Storage::Bf16Master => {
                for (p, m) in params.iter().zip(&master) {
                    p.set_value(m.clone()); // the optimizer works on the f32 copy...
                }
                opt.step();
                for (p, m) in params.iter().zip(master.iter_mut()) {
                    *m = p.value();
                    p.set_value(round_to(m, Format::Bf16)); // ...and the net runs on bf16 copies
                }
            }
        }
    }
    let logits = net.forward(&x);
    let vanished = if asked == 0 { 0.0 } else { lost as f64 / asked as f64 };
    StorageRun {
        loss: logits.cross_entropy(&y).value().item(),
        accuracy: accuracy(&logits.value(), &y),
        vanished,
    }
}

/// How the loss is scaled before backward in an fp16 run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Scaling {
    None,
    /// Multiply the loss by this, divide the gradients by it before the step.
    Static(f32),
    /// PyTorch's GradScaler: start at 65,536; on any inf or NaN gradient skip the step and halve
    /// the scale; after `growth_interval` good steps in a row, double it.
    Dynamic {
        growth_interval: usize,
    },
}

pub struct AmpRun {
    pub loss: f32,
    pub accuracy: f32,
    /// Of the nonzero gradient numbers that passed through an fp16 cast, the share that became
    /// exactly 0 (underflow), over the whole run.
    pub flushed: f64,
    /// Steps skipped because a gradient overflowed to infinity.
    pub skipped: usize,
    pub final_scale: f32,
}

/// Train a spiral net (100 points per class) with an f32 master copy of the weights, the forward
/// and backward in fp16 (`fp16 = false` runs the same thing in f32), and the given loss scaling.
///
/// `loss_weight` multiplies the loss before anything else. It stands in for a big batch: a loss
/// averaged over a million tokens gives each token 1/1,000,000 of the gradient, so these 300
/// points with weight 300 / 1,000,000 get the gradients they would have as part of such a batch.
pub fn spiral_amp_run(fp16: bool, scaling: Scaling, loss_weight: f32, lr: f32, steps: usize, seed: u64) -> AmpRun {
    use crate::data::{accuracy, spiral};
    use crate::optim::{AdamW, Optimizer};
    let mut rng = crate::rng::Rng::new(seed);
    let (x, y) = spiral(100, 3, &mut rng);
    let x = Var::constant(x);
    let net = Mlp::new(&[2, 32, 32, 3], &mut rng);
    let params = net.parameters();
    let mut opt = AdamW::new(params.clone(), lr);
    let format = if fp16 { Some(Format::Fp16) } else { None };
    let mut scale = match scaling {
        Scaling::None => 1.0,
        Scaling::Static(s) => s,
        Scaling::Dynamic { .. } => 65536.0,
    };
    let (mut skipped, mut good) = (0, 0);
    take_underflow();
    let (mut nonzero, mut flushed) = (0u64, 0u64);
    for _ in 0..steps {
        let loss = mlp_forward_cast(&net, &x, format).cross_entropy(&y); // the loss itself in f32
        opt.zero_grad();
        loss.scale(loss_weight * scale).backward();
        let (a, b) = take_underflow();
        nonzero += a;
        flushed += b;
        let finite = params
            .iter()
            .all(|p| p.grad().is_none_or(|g| g.to_vec().iter().all(|v| v.is_finite())));
        if !finite {
            skipped += 1;
            good = 0;
            scale /= 2.0;
            continue;
        }
        for p in &params {
            if let Some(g) = p.grad() {
                p.set_grad(Some(g.map(|v| v / scale))); // unscale, in f32
            }
        }
        opt.step();
        if let Scaling::Dynamic { growth_interval } = scaling {
            good += 1;
            if good == growth_interval {
                scale *= 2.0;
                good = 0;
            }
        }
    }
    let logits = mlp_forward_cast(&net, &x, format);
    take_underflow();
    AmpRun {
        loss: logits.cross_entropy(&y).value().item(),
        accuracy: accuracy(&logits.value(), &y),
        flushed: if nonzero == 0 {
            0.0
        } else {
            flushed as f64 / nonzero as f64
        },
        skipped,
        final_scale: scale,
    }
}
