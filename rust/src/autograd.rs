//! Lesson 4: autograd on whole tensors.
//!
//! Same idea as lesson 3 (record the graph, run the chain rule backwards), with three new
//! things that are exactly where PyTorch's autograd gets subtle:
//!
//! 1. **Broadcasting has to be undone.** If a [3] bias was stretched over a [2, 3] batch, its
//!    gradient arrives as [2, 3] and must be summed back down to [3] (`Tensor::sum_to`).
//! 2. **Each op stores a backward function**, a closure holding whatever it needs (PyTorch calls
//!    it `grad_fn`). Matmul's gradient is two more matmuls: dA = dC Bᵀ, dB = Aᵀ dC.
//! 3. **Saved tensors can be changed behind autograd's back.** Mul saves its inputs to use in
//!    backward. If you write into one before calling backward, the gradient is silently wrong.
//!    PyTorch catches this with a version counter on every buffer; so does burst ([`Saved`]).
//!
//! Plus `requires_grad`: constants (data, targets) never get gradients, and an op only records
//! itself if some input needs a gradient. That's how PyTorch avoids building graphs for data.

use std::cell::RefCell;
use std::collections::HashSet;
use std::fmt;
use std::rc::Rc;

use crate::profile;
use crate::tensor::Tensor;

type BackwardFn = Box<dyn Fn(&Tensor) -> Vec<Tensor>>;

struct Node {
    value: Tensor,
    grad: Option<Tensor>,
    requires_grad: bool,
    /// None for leaves (inputs and parameters) and for anything that doesn't need a gradient.
    backward: Option<BackwardFn>,
    inputs: Vec<Var>,
    /// The op that made this, for the lesson 13 profiler ("" for leaves).
    name: &'static str,
}

/// A tensor plus its place in the graph: the equivalent of a PyTorch tensor with autograd.
/// Cloning gives another handle to the same node.
#[derive(Clone)]
pub struct Var(Rc<RefCell<Node>>);

/// A tensor saved for the backward pass, with the version it had when saved.
/// Using it after someone wrote into it is an error, not a silently wrong gradient.
struct Saved {
    tensor: Tensor,
    version: u64,
}

impl Saved {
    fn new(t: &Tensor) -> Saved {
        Saved {
            tensor: t.clone(),
            version: t.version(),
        }
    }

    fn get(&self) -> &Tensor {
        assert_eq!(
            self.tensor.version(),
            self.version,
            "a tensor saved for the backward pass was changed in place after it was used (version \
             {} -> {}), so the gradient would be wrong. PyTorch raises the same error: \"one of the \
             variables needed for gradient computation has been modified by an inplace operation\".",
            self.version,
            self.tensor.version()
        );
        &self.tensor
    }
}

impl Var {
    fn leaf(value: Tensor, requires_grad: bool) -> Var {
        Var(Rc::new(RefCell::new(Node {
            value,
            grad: None,
            requires_grad,
            backward: None,
            inputs: vec![],
            name: "",
        })))
    }

    /// A constant: data, targets, masks. Never gets a gradient.
    pub fn constant(value: Tensor) -> Var {
        Var::leaf(value, false)
    }

    /// A parameter: something training will adjust, so it collects gradients.
    pub fn param(value: Tensor) -> Var {
        Var::leaf(value, true)
    }

    /// The result of an op. Records the backward function only if an input needs a gradient.
    pub(crate) fn from_op<F: Fn(&Tensor) -> Vec<Tensor> + 'static>(
        value: Tensor,
        inputs: Vec<Var>,
        backward: F,
    ) -> Var {
        let requires_grad = inputs.iter().any(Var::requires_grad);
        let name = std::any::type_name::<F>(); // a fixed string, free unless the profiler is on
        let node = if requires_grad {
            Node {
                value,
                grad: None,
                requires_grad,
                backward: Some(Box::new(backward)),
                inputs,
                name,
            }
        } else {
            Node {
                value,
                grad: None,
                requires_grad,
                backward: None,
                inputs: vec![],
                name,
            }
        };
        if profile::on() {
            profile::op_recorded(name);
        }
        Var(Rc::new(RefCell::new(node)))
    }

    pub fn value(&self) -> Tensor {
        self.0.borrow().value.clone()
    }

    pub fn shape(&self) -> Vec<usize> {
        self.0.borrow().value.shape().to_vec()
    }

    pub fn grad(&self) -> Option<Tensor> {
        self.0.borrow().grad.clone()
    }

    pub fn requires_grad(&self) -> bool {
        self.0.borrow().requires_grad
    }

    pub fn is_leaf(&self) -> bool {
        self.0.borrow().backward.is_none()
    }

    /// Replace the numbers (what an optimizer step does). Not recorded in any graph.
    pub fn set_value(&self, value: Tensor) {
        let mut n = self.0.borrow_mut();
        assert_eq!(n.value.shape(), value.shape(), "set_value can't change the shape");
        n.value = value;
    }

    /// Forget the gradient. Like PyTorch 2's zero_grad(set_to_none=True): None, not zeros.
    pub fn zero_grad(&self) {
        self.0.borrow_mut().grad = None;
    }

    /// Overwrite the gradient (PyTorch lets you assign `p.grad` too). Lesson 12 uses it to undo
    /// loss scaling before the optimizer step.
    pub fn set_grad(&self, grad: Option<Tensor>) {
        if let Some(g) = &grad {
            assert_eq!(g.shape(), self.shape().as_slice(), "set_grad can't change the shape");
        }
        self.0.borrow_mut().grad = grad;
    }

    /// The same numbers, cut off from the graph: gradients stop here (PyTorch's .detach()).
    pub fn detach(&self) -> Var {
        Var::constant(self.value())
    }

    fn accumulate(&self, g: Tensor) {
        let mut n = self.0.borrow_mut();
        n.grad = Some(match n.grad.take() {
            Some(old) => old.add(&g),
            None => g,
        });
    }

    // ---------- operations ----------

    pub fn add(&self, other: &Var) -> Var {
        let (sa, sb) = (self.shape(), other.shape());
        Var::from_op(
            self.value().add(&other.value()),
            vec![self.clone(), other.clone()],
            move |g| vec![g.sum_to(&sa), g.sum_to(&sb)],
        )
    }

    pub fn sub(&self, other: &Var) -> Var {
        let (sa, sb) = (self.shape(), other.shape());
        Var::from_op(
            self.value().sub(&other.value()),
            vec![self.clone(), other.clone()],
            move |g| vec![g.sum_to(&sa), g.map(|x| -x).sum_to(&sb)],
        )
    }

    pub fn mul(&self, other: &Var) -> Var {
        let (a, b) = (Saved::new(&self.value()), Saved::new(&other.value()));
        let out = a.tensor.mul(&b.tensor);
        Var::from_op(out, vec![self.clone(), other.clone()], move |g| {
            let (a, b) = (a.get(), b.get());
            vec![g.mul(b).sum_to(a.shape()), g.mul(a).sum_to(b.shape())]
        })
    }

    pub fn div(&self, other: &Var) -> Var {
        let (a, b) = (Saved::new(&self.value()), Saved::new(&other.value()));
        let out = a.tensor.div(&b.tensor);
        Var::from_op(out, vec![self.clone(), other.clone()], move |g| {
            let (a, b) = (a.get(), b.get());
            // d(a/b)/da = 1/b,  d(a/b)/db = -a/b²
            let db = g.mul(a).div(&b.mul(b)).map(|x| -x);
            vec![g.div(b).sum_to(a.shape()), db.sum_to(b.shape())]
        })
    }

    /// Multiply every element by a fixed number.
    pub fn scale(&self, k: f32) -> Var {
        Var::from_op(self.value().map(|x| x * k), vec![self.clone()], move |g| {
            vec![g.map(|x| x * k)]
        })
    }

    /// [m, k] x [k, n]. Backward: dA = dC Bᵀ and dB = Aᵀ dC, read through transposed views.
    pub fn matmul(&self, other: &Var) -> Var {
        let (a, b) = (Saved::new(&self.value()), Saved::new(&other.value()));
        let out = a.tensor.matmul(&b.tensor);
        Var::from_op(out, vec![self.clone(), other.clone()], move |g| {
            let (a, b) = (a.get(), b.get());
            vec![g.matmul(&b.t()), a.t().matmul(g)]
        })
    }

    pub fn relu(&self) -> Var {
        let a = Saved::new(&self.value());
        let out = a.tensor.map(|x| x.max(0.0));
        Var::from_op(out, vec![self.clone()], move |g| {
            vec![g.zip_with(a.get(), |g, x| if x > 0.0 { g } else { 0.0 })]
        })
    }

    pub fn tanh(&self) -> Var {
        let out = self.value().map(f32::tanh);
        let saved = Saved::new(&out);
        Var::from_op(out, vec![self.clone()], move |g| {
            vec![g.zip_with(saved.get(), |g, y| g * (1.0 - y * y))]
        })
    }

    pub fn exp(&self) -> Var {
        let out = self.value().map(f32::exp);
        let saved = Saved::new(&out);
        Var::from_op(out, vec![self.clone()], move |g| vec![g.mul(saved.get())])
    }

    pub fn log(&self) -> Var {
        let a = Saved::new(&self.value());
        let out = a.tensor.map(f32::ln);
        Var::from_op(out, vec![self.clone()], move |g| vec![g.div(a.get())])
    }

    pub fn powf(&self, p: f32) -> Var {
        let a = Saved::new(&self.value());
        let out = a.tensor.map(|x| x.powf(p));
        Var::from_op(out, vec![self.clone()], move |g| {
            vec![g.zip_with(a.get(), |g, x| g * p * x.powf(p - 1.0))]
        })
    }

    /// Total of every element, as a 0-D tensor.
    pub fn sum(&self) -> Var {
        let shape = self.shape();
        Var::from_op(Tensor::scalar(self.value().sum()), vec![self.clone()], move |g| {
            vec![g.expand(&shape).contiguous()]
        })
    }

    pub fn mean(&self) -> Var {
        let n = self.value().numel() as f32;
        self.sum().scale(1.0 / n)
    }

    /// Add up along one dimension, keeping it as size 1.
    pub fn sum_dim(&self, dim: usize) -> Var {
        let shape = self.shape();
        Var::from_op(self.value().sum_dim(dim), vec![self.clone()], move |g| {
            vec![g.expand(&shape).contiguous()]
        })
    }

    pub fn reshape(&self, shape: &[usize]) -> Var {
        let old = self.shape();
        Var::from_op(self.value().reshape(shape), vec![self.clone()], move |g| {
            vec![g.reshape(&old)]
        })
    }

    pub fn transpose(&self, d0: usize, d1: usize) -> Var {
        Var::from_op(self.value().transpose(d0, d1), vec![self.clone()], move |g| {
            vec![g.transpose(d0, d1)]
        })
    }

    pub fn t(&self) -> Var {
        self.transpose(0, 1)
    }

    /// Mean cross-entropy loss for logits [n, classes] and the right class of each row.
    ///
    /// Done as ONE op with its own backward, like PyTorch, for two reasons:
    /// - **Stability:** softmax needs e^x, which overflows for x ≈ 89 in f32. Subtracting each
    ///   row's max first (the log-sum-exp trick) makes it safe for any logits.
    /// - **A simple gradient:** d(loss)/d(logits) = (softmax - one_hot) / n. Building it from
    ///   exp, sum and log instead makes a longer graph that rounds worse.
    pub fn cross_entropy(&self, targets: &[usize]) -> Var {
        let x = self.value();
        assert_eq!(x.ndim(), 2, "cross_entropy wants logits shaped [n, classes]");
        let (n, c) = (x.shape()[0], x.shape()[1]);
        assert_eq!(targets.len(), n, "one target per row");
        let data = x.to_vec();
        let mut probs = vec![0.0f32; n * c];
        let mut loss = 0.0f32;
        for (i, &t) in targets.iter().enumerate() {
            assert!(t < c, "target {t} isn't one of the {c} classes");
            let row = &data[i * c..(i + 1) * c];
            let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let total: f32 = row.iter().map(|v| (v - max).exp()).sum();
            loss += max + total.ln() - row[t];
            for j in 0..c {
                probs[i * c + j] = (row[j] - max).exp() / total;
            }
        }
        let targets = targets.to_vec();
        Var::from_op(Tensor::scalar(loss / n as f32), vec![self.clone()], move |g| {
            let k = g.item() / n as f32;
            let mut d = probs.clone();
            for (i, &t) in targets.iter().enumerate() {
                d[i * c + t] -= 1.0;
            }
            vec![Tensor::from_vec(d.into_iter().map(|v| v * k).collect(), &[n, c])]
        })
    }

    // ---------- lesson 6: what attention needs ----------

    /// Reorder dimensions. Backward applies the reverse reordering.
    pub fn permute(&self, dims: &[usize]) -> Var {
        let mut inverse = vec![0; dims.len()];
        for (i, &d) in dims.iter().enumerate() {
            inverse[d] = i;
        }
        Var::from_op(self.value().permute(dims), vec![self.clone()], move |g| {
            vec![g.permute(&inverse)]
        })
    }

    /// Batched matmul [b, m, k] x [b, k, n]. Same rule as matmul, once per batch entry.
    pub fn bmm(&self, other: &Var) -> Var {
        let (a, b) = (Saved::new(&self.value()), Saved::new(&other.value()));
        let out = a.tensor.bmm(&b.tensor);
        Var::from_op(out, vec![self.clone(), other.clone()], move |g| {
            let (a, b) = (a.get(), b.get());
            vec![g.bmm(&b.transpose(1, 2)), a.transpose(1, 2).bmm(g)]
        })
    }

    /// Keep `len` entries of `dim` from `start`. Backward puts the gradient back in its place,
    /// with zeros for the entries that were cut off (they didn't affect the output).
    pub fn narrow(&self, dim: usize, start: usize, len: usize) -> Var {
        let full = self.shape();
        Var::from_op(self.value().narrow(dim, start, len), vec![self.clone()], move |g| {
            vec![g.pad_narrow(&full, dim, start)]
        })
    }

    /// Softmax over the last dimension: each row becomes positive numbers adding to 1.
    /// Fused like cross-entropy: subtract the row max first (so e^x can't overflow), and
    /// backward is dx = y * (g - sum(g * y)) per row, with y the softmax output.
    pub fn softmax(&self) -> Var {
        let x = self.value();
        let shape = x.shape().to_vec();
        let c = *shape.last().expect("softmax needs at least one dimension");
        let mut y = x.to_vec();
        for row in y.chunks_mut(c) {
            let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut total = 0.0;
            for v in row.iter_mut() {
                *v = (*v - max).exp();
                total += *v;
            }
            for v in row.iter_mut() {
                *v /= total;
            }
        }
        let out = Tensor::from_vec(y, &shape);
        let saved = Saved::new(&out);
        Var::from_op(out, vec![self.clone()], move |g| {
            let (y, g) = (saved.get().to_vec(), g.to_vec());
            let mut dx = vec![0.0f32; y.len()];
            for ((dxr, yr), gr) in dx.chunks_mut(c).zip(y.chunks(c)).zip(g.chunks(c)) {
                let dot: f32 = yr.iter().zip(gr).map(|(a, b)| a * b).sum();
                for j in 0..c {
                    dxr[j] = yr[j] * (gr[j] - dot);
                }
            }
            vec![Tensor::from_vec(dx, &shape)]
        })
    }

    /// Look up rows of a [rows, width] table (an embedding). Backward adds each gradient row
    /// back into the row it came from.
    pub fn index_rows(&self, ids: &[usize]) -> Var {
        let rows = self.shape()[0];
        let ids = ids.to_vec();
        Var::from_op(self.value().index_rows(&ids), vec![self.clone()], move |g| {
            vec![g.index_add_rows(&ids, rows)]
        })
    }

    /// The reverse of index_rows: add row i of self into row ids[i] of a [rows, width] grid of
    /// zeros. Mixture-of-experts uses it to put each expert's outputs back in token order.
    pub fn scatter_rows(&self, ids: &[usize], rows: usize) -> Var {
        let ids = ids.to_vec();
        Var::from_op(self.value().index_add_rows(&ids, rows), vec![self.clone()], move |g| {
            vec![g.index_rows(&ids)]
        })
    }

    // ---------- backward ----------

    fn topo_order(&self) -> Vec<Var> {
        fn visit(v: &Var, seen: &mut HashSet<*const RefCell<Node>>, order: &mut Vec<Var>) {
            if seen.insert(Rc::as_ptr(&v.0)) {
                for input in &v.0.borrow().inputs {
                    visit(input, seen, order);
                }
                order.push(v.clone());
            }
        }
        let mut order = Vec::new();
        visit(self, &mut HashSet::new(), &mut order);
        order
    }

    /// Fill in the gradient of this (one-number) result for every parameter it came from.
    /// Leaves accumulate across calls, as in PyTorch; intermediate results start fresh.
    pub fn backward(&self) {
        assert!(
            self.requires_grad(),
            "backward: nothing here needs a gradient (no parameters went into it)"
        );
        assert_eq!(
            self.value().numel(),
            1,
            "backward needs a one-number result such as a loss (PyTorch: \"grad can be implicitly \
             created only for scalar outputs\")"
        );
        let timing = profile::on();
        let start = std::time::Instant::now();
        let (mut rules, mut adding) = (0.0f64, 0.0f64);
        let order = self.topo_order();
        for v in &order {
            if !v.is_leaf() {
                v.zero_grad();
            }
        }
        self.accumulate(Tensor::ones(&self.shape()));

        for v in order.iter().rev() {
            let node = v.0.borrow();
            let (Some(backward), Some(g)) = (&node.backward, &node.grad) else {
                continue;
            };
            let clock = timing.then(std::time::Instant::now);
            let grads = backward(g);
            if let Some(c) = clock {
                let secs = c.elapsed().as_secs_f64();
                profile::backward_took(node.name, secs);
                rules += secs;
            }
            let clock = timing.then(std::time::Instant::now);
            for (input, gi) in node.inputs.iter().zip(grads) {
                if input.requires_grad() {
                    debug_assert_eq!(
                        gi.shape(),
                        input.shape().as_slice(),
                        "a backward rule returned the wrong shape"
                    );
                    input.accumulate(gi);
                }
            }
            if let Some(c) = clock {
                adding += c.elapsed().as_secs_f64();
            }
        }
        if timing {
            profile::backward_took("(adding gradients)", adding);
            profile::backward_took(
                "(graph walk and the rest)",
                start.elapsed().as_secs_f64() - rules - adding,
            );
        }
    }
}

macro_rules! operator {
    ($trait:ident, $method:ident) => {
        impl std::ops::$trait<&Var> for &Var {
            type Output = Var;
            fn $method(self, rhs: &Var) -> Var {
                Var::$method(self, rhs)
            }
        }
        impl std::ops::$trait<Var> for Var {
            type Output = Var;
            fn $method(self, rhs: Var) -> Var {
                Var::$method(&self, &rhs)
            }
        }
        impl std::ops::$trait<&Var> for Var {
            type Output = Var;
            fn $method(self, rhs: &Var) -> Var {
                Var::$method(&self, rhs)
            }
        }
        impl std::ops::$trait<Var> for &Var {
            type Output = Var;
            fn $method(self, rhs: Var) -> Var {
                Var::$method(self, &rhs)
            }
        }
    };
}

operator!(Add, add);
operator!(Sub, sub);
operator!(Mul, mul);
operator!(Div, div);

impl fmt::Debug for Var {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Var(value={:?}, requires_grad={})",
            self.value(),
            self.requires_grad()
        )
    }
}

/// Check backward against nudging each input number and watching the output move.
/// Returns the worst mismatch, scaled by the gradient's size (relative error).
///
/// **Edge:** in f32 this is only good to about 1e-5. Rounding (≈1e-7 per number) gets divided by
/// the tiny nudge. PyTorch's gradcheck insists on float64 for this reason. Lesson 5 does the exact
/// comparison against PyTorch itself.
pub fn gradcheck(f: impl Fn(&[Var]) -> Var, inputs: &[Tensor]) -> f32 {
    let vars: Vec<Var> = inputs
        .iter()
        .map(|t| Var::param(Tensor::from_vec(t.to_vec(), t.shape())))
        .collect();
    f(&vars).backward();
    let h = 1e-2f32;
    let mut worst = 0.0f32;
    for (k, input) in inputs.iter().enumerate() {
        let analytic = vars[k].grad().expect("input got no gradient").to_vec();
        let base = input.to_vec();
        for i in 0..base.len() {
            let at = |delta: f32| {
                let mut v = base.clone();
                v[i] += delta;
                let mut args: Vec<Var> = inputs.iter().map(|t| Var::constant(t.clone())).collect();
                args[k] = Var::constant(Tensor::from_vec(v, input.shape()));
                f(&args).value().item() as f64
            };
            let numeric = ((at(h) - at(-h)) / (2.0 * h as f64)) as f32;
            let err = (analytic[i] - numeric).abs() / (1.0 + numeric.abs());
            worst = worst.max(err);
        }
    }
    worst
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    fn rand(shape: &[usize], seed: u64) -> Tensor {
        Tensor::rand(shape, -1.0, 1.0, &mut Rng::new(seed))
    }

    fn positive(shape: &[usize], seed: u64) -> Tensor {
        Tensor::rand(shape, 0.5, 2.0, &mut Rng::new(seed))
    }

    const TOL: f32 = 5e-4; // the real errors here are 1e-6 to 3e-5

    /// A named operation to gradcheck, the closure that builds it, and its inputs.
    type GradcheckCase = (&'static str, Box<dyn Fn(&[Var]) -> Var>, Vec<Tensor>);

    #[test]
    fn every_op_passes_gradcheck() {
        let cases: Vec<GradcheckCase> = vec![
            (
                "add+broadcast",
                Box::new(|v: &[Var]| (&v[0] + &v[1]).powf(2.0).sum()),
                vec![rand(&[2, 3], 1), rand(&[3], 2)],
            ),
            (
                "sub+broadcast",
                Box::new(|v: &[Var]| (&v[0] - &v[1]).powf(2.0).sum()),
                vec![rand(&[2, 3], 3), rand(&[2, 1], 4)],
            ),
            (
                "mul",
                Box::new(|v: &[Var]| (&v[0] * &v[1]).sum()),
                vec![rand(&[2, 3], 5), rand(&[1, 3], 6)],
            ),
            (
                "div",
                Box::new(|v: &[Var]| (&v[0] / &v[1]).sum()),
                vec![rand(&[2, 3], 7), positive(&[3], 8)],
            ),
            (
                "matmul",
                Box::new(|v: &[Var]| v[0].matmul(&v[1]).tanh().sum()),
                vec![rand(&[3, 4], 9), rand(&[4, 2], 10)],
            ),
            (
                "matmul of a transpose",
                Box::new(|v: &[Var]| v[0].t().matmul(&v[1]).sum()),
                vec![rand(&[4, 3], 11), rand(&[4, 2], 12)],
            ),
            (
                "relu",
                Box::new(|v: &[Var]| v[0].relu().powf(2.0).sum()),
                vec![rand(&[3, 3], 13)],
            ),
            (
                "exp+log",
                Box::new(|v: &[Var]| v[0].exp().log().powf(3.0).sum()),
                vec![rand(&[4], 14)],
            ),
            (
                "mean",
                Box::new(|v: &[Var]| v[0].powf(2.0).mean()),
                vec![rand(&[2, 5], 15)],
            ),
            (
                "sum_dim",
                Box::new(|v: &[Var]| v[0].sum_dim(1).powf(2.0).sum()),
                vec![rand(&[3, 4], 16)],
            ),
            (
                "reshape+transpose",
                Box::new(|v: &[Var]| v[0].reshape(&[3, 2]).t().matmul(&v[1]).sum()),
                vec![rand(&[6], 17), rand(&[3, 2], 18)],
            ),
            (
                "cross_entropy",
                Box::new(|v: &[Var]| v[0].cross_entropy(&[2, 0, 1])),
                vec![rand(&[3, 4], 19)],
            ),
        ];
        for (name, f, inputs) in cases {
            let err = gradcheck(f, &inputs);
            assert!(err < TOL, "{name}: backward and numeric gradients differ by {err}");
        }
    }

    #[test]
    fn bias_gradient_is_summed_over_the_batch() {
        // y = x + b, b broadcast over 2 rows. dL/db must add both rows' gradients.
        let x = Var::constant(Tensor::zeros(&[2, 3]));
        let b = Var::param(Tensor::zeros(&[3]));
        (&x + &b).sum().backward();
        assert_eq!(b.grad().unwrap().shape(), &[3]);
        assert_eq!(b.grad().unwrap().to_vec(), vec![2.0, 2.0, 2.0]);
    }

    #[test]
    fn constants_get_no_gradient_and_build_no_graph() {
        let data = Var::constant(Tensor::ones(&[2]));
        let w = Var::param(Tensor::ones(&[2]));
        let only_data = data.scale(3.0);
        assert!(!only_data.requires_grad() && only_data.is_leaf()); // nothing recorded
        (&data * &w).sum().backward();
        assert!(data.grad().is_none());
        assert!(w.grad().is_some());
    }

    #[test]
    fn detach_stops_the_gradient() {
        let w = Var::param(Tensor::full(&[1], 3.0));
        let y = &w.detach() * &w; // only the second w is "seen"
        y.sum().backward();
        assert_eq!(w.grad().unwrap().to_vec(), vec![3.0]); // not 2w = 6
    }

    #[test]
    #[should_panic(expected = "modified by an inplace operation")]
    fn writing_into_a_saved_tensor_is_caught() {
        let x = Tensor::from_vec(vec![1.0, 2.0], &[2]);
        let w = Var::param(Tensor::ones(&[2]));
        let y = (&Var::constant(x.clone()) * &w).sum(); // mul saves x for the backward pass
        x.set(&[0], 100.0); // ...then x changes before backward runs
        y.backward();
    }

    #[test]
    fn cross_entropy_survives_huge_logits() {
        // A naive softmax would compute e^1000 = inf and return NaN.
        let logits = Var::param(Tensor::from_vec(vec![1000.0, 0.0, 999.0, 1000.0], &[2, 2]));
        let loss = logits.cross_entropy(&[0, 1]);
        assert!(loss.value().item().is_finite());
        loss.backward();
        assert!(logits.grad().unwrap().to_vec().iter().all(|g| g.is_finite()));

        // And it matches the slow, written-out version on ordinary logits.
        let x = rand(&[3, 4], 20);
        let fused = Var::param(x.clone()).cross_entropy(&[1, 3, 0]).value().item();
        let xv = Var::constant(x);
        let log_probs = &xv - &xv.exp().sum_dim(1).log();
        let picked: f32 = [(0, 1), (1, 3), (2, 0)]
            .iter()
            .map(|&(i, t)| log_probs.value().get(&[i, t]))
            .sum();
        assert!((fused - (-picked / 3.0)).abs() < 1e-5);
    }

    #[test]
    fn leaf_gradients_accumulate() {
        let w = Var::param(Tensor::ones(&[2]));
        let loss = w.scale(2.0).sum();
        loss.backward();
        loss.backward();
        assert_eq!(w.grad().unwrap().to_vec(), vec![4.0, 4.0]);
    }
}
