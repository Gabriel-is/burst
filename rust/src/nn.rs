//! Lesson 4: layers.
//!
//! A layer is just parameters plus a forward function. There's no magic in `nn.Module` beyond
//! keeping a list of parameters so the optimizer can find them.

use crate::autograd::Var;
use crate::rng::Rng;
use crate::tensor::Tensor;

/// y = x Wᵀ + b, the same layout as PyTorch's nn.Linear: weight is [out, in], bias is [out].
///
/// PyTorch's default start: weight and bias uniform in ±1/√in. (Its weight init is written
/// as kaiming_uniform with a = √5, which works out to the same bound.) Starting small keeps
/// each layer's outputs about the size of its inputs.
pub struct Linear {
    pub weight: Var,
    pub bias: Var,
}

impl Linear {
    pub fn new(inputs: usize, outputs: usize, rng: &mut Rng) -> Linear {
        let bound = 1.0 / (inputs as f32).sqrt();
        Linear {
            weight: Var::param(Tensor::rand(&[outputs, inputs], -bound, bound, rng)),
            bias: Var::param(Tensor::rand(&[outputs], -bound, bound, rng)),
        }
    }

    /// x is [..., in]; the result is [..., out]. The bias is broadcast over the batch,
    /// so its gradient is summed over the batch (see `Tensor::sum_to`).
    /// Extra leading dims (like [batch, tokens, in]) are flattened into one batch and back.
    pub fn forward(&self, x: &Var) -> Var {
        let shape = x.shape();
        if shape.len() == 2 {
            return &x.matmul(&self.weight.t()) + &self.bias;
        }
        let (inp, out) = (shape[shape.len() - 1], self.weight.shape()[0]);
        let rows: usize = shape[..shape.len() - 1].iter().product();
        let y = &x.reshape(&[rows, inp]).matmul(&self.weight.t()) + &self.bias;
        let mut out_shape = shape.clone();
        *out_shape.last_mut().unwrap() = out;
        y.reshape(&out_shape)
    }

    pub fn parameters(&self) -> Vec<Var> {
        vec![self.weight.clone(), self.bias.clone()]
    }
}

/// A lookup table: token id → a learned vector of `width` numbers (PyTorch's nn.Embedding,
/// which starts them as normal random numbers with spread 1).
pub struct Embedding {
    pub weight: Var,
}

impl Embedding {
    pub fn new(tokens: usize, width: usize, rng: &mut Rng) -> Embedding {
        let w = (0..tokens * width).map(|_| rng.normal() as f32).collect();
        Embedding {
            weight: Var::param(Tensor::from_vec(w, &[tokens, width])),
        }
    }

    /// ids for a [batch, length] grid of tokens, flattened row by row. Returns [batch, length, width].
    pub fn forward(&self, ids: &[usize], batch: usize, length: usize) -> Var {
        assert_eq!(
            ids.len(),
            batch * length,
            "embedding: {} ids for a {batch} x {length} grid",
            ids.len()
        );
        let width = self.weight.shape()[1];
        self.weight.index_rows(ids).reshape(&[batch, length, width])
    }
}

/// Multi-head self-attention, laid out like PyTorch's nn.MultiheadAttention (no mask, or the
/// causal mask with `forward_causal`).
///
/// Each token makes a query ("what am I looking for"), a key ("what I have") and a value
/// ("what I'll pass on"). Each token's output is an average of all the values, weighted by how
/// well its query matches each key: softmax(Q Kᵀ / √d) V. "Multi-head" = split the width into
/// `heads` slices that each do this separately, so different heads can look for different things.
pub struct Attention {
    pub in_proj: Linear,
    pub out_proj: Linear,
    pub heads: usize,
}

impl Attention {
    pub fn new(width: usize, heads: usize, rng: &mut Rng) -> Attention {
        assert_eq!(width % heads, 0, "width {width} doesn't split into {heads} heads");
        // PyTorch's starting values: in_proj Xavier-uniform with zero bias, out_proj bias zero.
        let bound = (6.0 / (width + 3 * width) as f32).sqrt();
        let in_proj = Linear {
            weight: Var::param(Tensor::rand(&[3 * width, width], -bound, bound, rng)),
            bias: Var::param(Tensor::zeros(&[3 * width])),
        };
        let mut out_proj = Linear::new(width, width, rng);
        out_proj.bias = Var::param(Tensor::zeros(&[width]));
        Attention {
            in_proj,
            out_proj,
            heads,
        }
    }

    /// x is [batch, tokens, width]; so is the result. Every token sees every token.
    pub fn forward(&self, x: &Var) -> Var {
        self.forward_masked(x, false, None)
    }

    /// Lesson 14: the same, but each token only sees itself and the tokens before it (the
    /// causal mask, [`Var::causal_mask`]). What a language model needs, so it can't peek at the
    /// token it's being asked to predict.
    pub fn forward_causal(&self, x: &Var) -> Var {
        self.forward_masked(x, true, None)
    }

    /// Lesson 15: causal attention with dropout on the attention weights (after softmax, before
    /// they mix the values), where nanoGPT puts `attn_dropout`. Each token then sees a random
    /// subset of the earlier tokens, scaled up to make up for the missing ones.
    pub fn forward_causal_dropout(&self, x: &Var, drop: &crate::regularise::Dropout) -> Var {
        self.forward_masked(x, true, Some(drop))
    }

    fn forward_masked(&self, x: &Var, causal: bool, drop: Option<&crate::regularise::Dropout>) -> Var {
        let s = x.shape();
        let (b, t, w) = (s[0], s[1], s[2]);
        let (h, d) = (self.heads, w / self.heads);
        let qkv = self.in_proj.forward(x); // [b, t, 3w]
                                           // Split into q, k, v, then into heads: [b, t, h, d] -> [b, h, t, d] -> [b*h, t, d].
        let split = |i: usize| {
            qkv.narrow(2, i * w, w)
                .reshape(&[b, t, h, d])
                .permute(&[0, 2, 1, 3])
                .reshape(&[b * h, t, d])
        };
        let (q, k, v) = (split(0), split(1), split(2));
        let scores = q.bmm(&k.transpose(1, 2)).scale(1.0 / (d as f32).sqrt()); // [b*h, t, t]
        let scores = if causal { scores.causal_mask() } else { scores };
        let weights = scores.softmax();
        let weights = match drop {
            Some(dr) => dr.apply(&weights),
            None => weights,
        };
        let mixed = weights.bmm(&v); // [b*h, t, d]
        let joined = mixed.reshape(&[b, h, t, d]).permute(&[0, 2, 1, 3]).reshape(&[b, t, w]);
        self.out_proj.forward(&joined)
    }

    pub fn parameters(&self) -> Vec<Var> {
        [self.in_proj.parameters(), self.out_proj.parameters()].concat()
    }
}

/// Linear layers with ReLU between them (not after the last one).
pub struct Mlp {
    pub layers: Vec<Linear>,
}

impl Mlp {
    /// `Mlp::new(&[2, 32, 3], ..)` = 2 inputs, 32 hidden, 3 outputs.
    pub fn new(sizes: &[usize], rng: &mut Rng) -> Mlp {
        Mlp {
            layers: sizes.windows(2).map(|w| Linear::new(w[0], w[1], rng)).collect(),
        }
    }

    pub fn forward(&self, x: &Var) -> Var {
        let last = self.layers.len() - 1;
        self.layers.iter().enumerate().fold(x.clone(), |h, (i, layer)| {
            let y = layer.forward(&h);
            if i == last {
                y
            } else {
                y.relu()
            }
        })
    }

    pub fn parameters(&self) -> Vec<Var> {
        self.layers.iter().flat_map(Linear::parameters).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{accuracy, spiral};
    use crate::optim::{AdamW, Optimizer, Sgd};

    fn train(opt_name: &str, steps: usize) -> (f32, f32) {
        let mut rng = Rng::new(42);
        let (x, y) = spiral(60, 3, &mut rng);
        let net = Mlp::new(&[2, 32, 32, 3], &mut rng);
        let mut opt: Box<dyn Optimizer> = match opt_name {
            "adamw" => Box::new(AdamW::new(net.parameters(), 0.01)),
            _ => Box::new(Sgd::new(net.parameters(), 0.1, 0.9)),
        };
        let x = Var::constant(x);
        let mut loss = 0.0;
        for _ in 0..steps {
            let l = net.forward(&x).cross_entropy(&y);
            opt.zero_grad();
            l.backward();
            opt.step();
            loss = l.value().item();
        }
        (loss, accuracy(&net.forward(&x).value(), &y))
    }

    #[test]
    fn linear_has_pytorch_shapes() {
        let l = Linear::new(4, 3, &mut Rng::new(0));
        assert_eq!(l.weight.shape(), vec![3, 4]);
        assert_eq!(l.forward(&Var::constant(Tensor::zeros(&[5, 4]))).shape(), vec![5, 3]);
        assert!(l.weight.value().to_vec().iter().all(|w| w.abs() <= 0.5));
    }

    #[test]
    fn mlp_learns_the_spiral_with_adamw() {
        let (loss, acc) = train("adamw", 300);
        assert!(acc > 0.95, "AdamW: accuracy {acc}, loss {loss}");
    }

    #[test]
    fn mlp_learns_the_spiral_with_sgd() {
        let (loss, acc) = train("sgd", 300);
        assert!(acc > 0.9, "SGD: accuracy {acc}, loss {loss}");
    }

    #[test]
    fn training_is_bit_for_bit_repeatable() {
        assert_eq!(train("adamw", 20).0.to_bits(), train("adamw", 20).0.to_bits());
    }
}
