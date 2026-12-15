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

    /// x is [batch, in]; the result is [batch, out]. The bias is broadcast over the batch,
    /// so its gradient is summed over the batch (see `Tensor::sum_to`).
    pub fn forward(&self, x: &Var) -> Var {
        &x.matmul(&self.weight.t()) + &self.bias
    }

    pub fn parameters(&self) -> Vec<Var> {
        vec![self.weight.clone(), self.bias.clone()]
    }
}

/// Linear layers with ReLU between them (not after the last one).
pub struct Mlp {
    pub layers: Vec<Linear>,
}

impl Mlp {
    /// `Mlp::new(&[2, 32, 3], ..)` = 2 inputs, 32 hidden, 3 outputs.
    pub fn new(sizes: &[usize], rng: &mut Rng) -> Mlp {
        Mlp { layers: sizes.windows(2).map(|w| Linear::new(w[0], w[1], rng)).collect() }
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
