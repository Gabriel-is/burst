//! Lesson 8 (for Starlab / Cone): a tiny mixture of experts you can step through by hand.
//!
//! Instead of one big MLP, keep several small ones ("experts") and a router that sends each
//! token to just one of them. Every token pays for one expert, but the model holds all of them.
//! Cone's question, which expert weights must be loaded per token, starts here.
//!
//! The hard part: picking the top expert (argmax) has no slope. Nudge the router a little and
//! the choice usually doesn't change, so the gradient is 0 almost everywhere. Two standard fixes:
//! - **Switch gating** (Switch Transformer, Fedus et al. 2021): multiply the chosen expert's output
//!   by its router probability p. The output depends smoothly on p, so the router learns.
//!   Cost: the output is scaled by p, not exactly the expert's output.
//! - **Straight-through**: multiply by (p - stop_gradient(p) + 1). Forward, that's exactly 1, so
//!   the output IS the chosen expert's output. Backward, it acts as if it were p. The gradient is
//!   a deliberate white lie (biased), which is why gradcheck can't be used on it.
//!
//! Plus the **load-balancing loss** from the Switch paper: E · Σ_e f_e · P_e, where f_e is the
//! share of tokens sent to expert e and P_e the router's average probability for e. It's
//! smallest when tokens are spread evenly, which stops one expert from taking everything.

use crate::autograd::Var;
use crate::nn::{Linear, Mlp};
use crate::rng::Rng;
use crate::tensor::Tensor;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Gate {
    Switch,
    StraightThrough,
}

pub struct Moe {
    pub router: Linear,
    pub experts: Vec<Mlp>,
    pub gate: Gate,
}

/// What one forward pass did, for inspection (and for routing traces like Cone's).
pub struct Routed {
    pub output: Var,
    /// The load-balancing loss; add a small multiple of it to the training loss.
    pub balance_loss: Var,
    /// routes[i] = the expert token i went to.
    pub routes: Vec<usize>,
    /// How many tokens each expert got.
    pub counts: Vec<usize>,
}

impl Moe {
    pub fn new(width: usize, hidden: usize, experts: usize, gate: Gate, rng: &mut Rng) -> Moe {
        Moe {
            router: Linear::new(width, experts, rng),
            experts: (0..experts).map(|_| Mlp::new(&[width, hidden, width], rng)).collect(),
            gate,
        }
    }

    /// x is [tokens, width].
    pub fn forward(&self, x: &Var) -> Routed {
        let (n, w) = (x.shape()[0], x.shape()[1]);
        let e = self.experts.len();
        let probs = self.router.forward(x).softmax(); // [n, e]

        // Hard choice: each token's most likely expert. (Ties go to the lower number.)
        let pv = probs.value().to_vec();
        let routes: Vec<usize> =
            pv.chunks(e).map(|row| (0..e).fold(0, |best, j| if row[j] > row[best] { j } else { best })).collect();
        let mut counts = vec![0; e];
        for &r in &routes {
            counts[r] += 1;
        }

        // The chosen expert's probability for each token, [n, 1]: mask with a one-hot, add up the row.
        let mut onehot = vec![0.0f32; n * e];
        for (i, &r) in routes.iter().enumerate() {
            onehot[i * e + r] = 1.0;
        }
        let picked = (&probs * &Var::constant(Tensor::from_vec(onehot, &[n, e]))).sum_dim(1);
        let gate = match self.gate {
            Gate::Switch => picked,
            Gate::StraightThrough => &(&picked - &picked.detach()) + &Var::constant(Tensor::ones(&[n, 1])),
        };

        // Dispatch: gather each expert's tokens, run that expert once on the group (one matmul
        // per layer for the whole group, Cone's "grouped expert matmul"), put results back in place.
        let mut combined: Option<Var> = None;
        for (j, expert) in self.experts.iter().enumerate() {
            let ids: Vec<usize> = (0..n).filter(|&i| routes[i] == j).collect();
            if ids.is_empty() {
                continue; // an expert with no tokens does no work and gets no gradient this step
            }
            let part = expert.forward(&x.index_rows(&ids)).scatter_rows(&ids, n);
            combined = Some(match combined {
                Some(c) => &c + &part,
                None => part,
            });
        }
        let output = &combined.unwrap_or_else(|| Var::constant(Tensor::zeros(&[n, w]))) * &gate;

        // Load balancing: f (counted, no gradient) times P (from the router, has a gradient).
        let f = Tensor::from_vec(counts.iter().map(|&c| c as f32 / n as f32).collect(), &[1, e]);
        let mean_p = probs.sum_dim(0).scale(1.0 / n as f32); // [1, e]
        let balance_loss = (&mean_p * &Var::constant(f)).sum().scale(e as f32);

        Routed { output, balance_loss, routes, counts }
    }

    pub fn parameters(&self) -> Vec<Var> {
        let mut ps = self.router.parameters();
        for ex in &self.experts {
            ps.extend(ex.parameters());
        }
        ps
    }
}

/// A toy task where experts should help: tokens come from `clusters` groups, and each group
/// needs its own linear map. Returns inputs [n, width], targets [n, width] and each token's group.
pub fn clustered_task(n: usize, width: usize, clusters: usize, rng: &mut Rng) -> (Tensor, Tensor, Vec<usize>) {
    let centres: Vec<Vec<f32>> = (0..clusters).map(|_| (0..width).map(|_| 3.0 * rng.normal() as f32).collect()).collect();
    let maps: Vec<Vec<f32>> =
        (0..clusters).map(|_| (0..width * width).map(|_| rng.normal() as f32 / (width as f32).sqrt()).collect()).collect();
    let (mut xs, mut ys, mut group) = (vec![], vec![], vec![]);
    for _ in 0..n {
        let c = (rng.next_u64() % clusters as u64) as usize;
        let x: Vec<f32> = centres[c].iter().map(|&m| m + 0.3 * rng.normal() as f32).collect();
        for r in 0..width {
            ys.push((0..width).map(|k| maps[c][r * width + k] * x[k]).sum::<f32>());
        }
        xs.extend(x);
        group.push(c);
    }
    (Tensor::from_vec(xs, &[n, width]), Tensor::from_vec(ys, &[n, width]), group)
}
