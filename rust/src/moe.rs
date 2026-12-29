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
//!
//! Lesson 11 adds what real MoE layers (GShard, Switch, Mixtral) do at scale, in
//! [`Moe::forward_topk`]:
//! - **Top-k routing**: each token goes to its k best experts. With k ≥ 2 their gates are the
//!   router probabilities renormalised over the chosen k (they add to 1). With k = 1 the gate
//!   is the raw probability, as in Switch: renormalising one number always gives exactly 1,
//!   which would leave the router with no gradient at all (lesson 8's problem again).
//! - **Expert capacity**: every expert takes at most C = ceil(capacity_factor · tokens · k /
//!   experts) assignments per batch, so all experts can run as fixed-size blocks. First choices
//!   are placed before second choices, each in token order (GShard's order). An assignment that
//!   doesn't fit is **dropped**: that slot contributes zero to the token's output, and the gates
//!   are not renormalised over the slots that survived. In a transformer the MoE block sits
//!   inside a residual connection (x + moe(x)), so a fully dropped token still passes through
//!   unchanged; this toy has no residual, so a fully dropped token outputs zero and pays for it
//!   in the loss. Zero rather than a pass-through keeps the dropped token out of every expert's
//!   gradient exactly (tested).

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
        let routes: Vec<usize> = pv
            .chunks(e)
            .map(|row| (0..e).fold(0, |best, j| if row[j] > row[best] { j } else { best }))
            .collect();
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

        Routed {
            output,
            balance_loss,
            routes,
            counts,
        }
    }

    pub fn parameters(&self) -> Vec<Var> {
        let mut ps = self.router.parameters();
        for ex in &self.experts {
            ps.extend(ex.parameters());
        }
        ps
    }
}

/// What one top-k forward pass did (lesson 11).
pub struct RoutedTopK {
    pub output: Var,
    /// Load balancing as in lesson 8, with f_e = the share of all n·k choices that asked for e
    /// (counted before the capacity cut).
    pub balance_loss: Var,
    /// choices[i] = the k experts token i asked for, best first.
    pub choices: Vec<Vec<usize>>,
    /// kept[i][j] = whether choice j of token i fit under the capacity.
    pub kept: Vec<Vec<bool>>,
    /// Accepted assignments per expert (each at most `capacity`).
    pub counts: Vec<usize>,
    /// Assignments asked for per expert, before the capacity cut.
    pub wanted: Vec<usize>,
    pub capacity: usize,
    /// How many of the n·k assignments were dropped.
    pub dropped: usize,
}

impl RoutedTopK {
    /// Dropped assignments as a share of all n·k.
    pub fn drop_rate(&self) -> f32 {
        let total: usize = self.kept.iter().map(Vec::len).sum();
        self.dropped as f32 / total as f32
    }

    /// Tokens that lost every one of their k slots (their output is all zero).
    pub fn fully_dropped(&self) -> Vec<usize> {
        (0..self.kept.len())
            .filter(|&i| self.kept[i].iter().all(|&k| !k))
            .collect()
    }
}

/// C = ceil(capacity_factor · tokens · k / experts). An infinite factor means no limit.
pub fn capacity(tokens: usize, k: usize, experts: usize, capacity_factor: f32) -> usize {
    let c = (capacity_factor as f64 * (tokens * k) as f64 / experts as f64).ceil();
    if c.is_finite() {
        c as usize
    } else {
        usize::MAX
    }
}

impl Moe {
    /// Lesson 11: top-k routing with an expert capacity (see the module notes).
    /// `self.gate` is ignored here: the gates are probabilities (Switch-style for k = 1).
    /// With k = 1 and an infinite capacity factor this gives exactly lesson 8's Switch output.
    pub fn forward_topk(&self, x: &Var, k: usize, capacity_factor: f32) -> RoutedTopK {
        let (n, w) = (x.shape()[0], x.shape()[1]);
        let e = self.experts.len();
        assert!(k >= 1 && k <= e, "top-{k} routing needs 1 to {e} experts per token");
        let probs = self.router.forward(x).softmax(); // [n, e]

        // Each token's k most likely experts, best first. Ties go to the lower number, as in lesson 8.
        let pv = probs.value().to_vec();
        let choices: Vec<Vec<usize>> = pv
            .chunks(e)
            .map(|row| {
                let mut idx: Vec<usize> = (0..e).collect();
                idx.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
                idx.truncate(k);
                idx
            })
            .collect();
        let mut wanted = vec![0; e];
        for c in &choices {
            for &ex in c {
                wanted[ex] += 1;
            }
        }

        // Fill each expert up to its capacity: all first choices (in token order), then all
        // second choices, and so on. Whatever doesn't fit is dropped.
        let cap = capacity(n, k, e, capacity_factor);
        let mut counts = vec![0; e];
        let mut kept = vec![vec![false; k]; n];
        for j in 0..k {
            for i in 0..n {
                let ex = choices[i][j];
                if counts[ex] < cap {
                    counts[ex] += 1;
                    kept[i][j] = true;
                }
            }
        }
        let dropped = n * k - counts.iter().sum::<usize>();

        // Gates [n, 1] per slot: the chosen expert's probability, picked out with a one-hot mask.
        let one_hot = |j: usize| {
            let mut m = vec![0.0f32; n * e];
            for i in 0..n {
                m[i * e + choices[i][j]] = 1.0;
            }
            Var::constant(Tensor::from_vec(m, &[n, e]))
        };
        let picked: Vec<Var> = (0..k).map(|j| (&probs * &one_hot(j)).sum_dim(1)).collect();
        let gates: Vec<Var> = if k == 1 {
            picked
        } else {
            let total = picked[1..].iter().fold(picked[0].clone(), |t, p| &t + p);
            picked.iter().map(|p| p / &total).collect()
        };

        // Per expert, the weight of each token: its gate for the slot that chose this expert and
        // was kept, 0 otherwise (a dropped slot multiplies by 0, so no gradient flows through it).
        let mut combined: Option<Var> = None;
        for (ex, expert) in self.experts.iter().enumerate() {
            let ids: Vec<usize> = (0..n)
                .filter(|&i| (0..k).any(|j| kept[i][j] && choices[i][j] == ex))
                .collect();
            if ids.is_empty() {
                continue;
            }
            let mut weight: Option<Var> = None;
            for (j, g) in gates.iter().enumerate() {
                let m: Vec<f32> = (0..n)
                    .map(|i| if kept[i][j] && choices[i][j] == ex { 1.0 } else { 0.0 })
                    .collect();
                if m.iter().all(|&v| v == 0.0) {
                    continue;
                }
                let part = g * &Var::constant(Tensor::from_vec(m, &[n, 1]));
                weight = Some(match weight {
                    Some(wt) => &wt + &part,
                    None => part,
                });
            }
            let weight = weight.expect("an expert with tokens has a kept slot").index_rows(&ids); // [m, 1]
            let part = (&expert.forward(&x.index_rows(&ids)) * &weight).scatter_rows(&ids, n);
            combined = Some(match combined {
                Some(c) => &c + &part,
                None => part,
            });
        }
        let output = combined.unwrap_or_else(|| Var::constant(Tensor::zeros(&[n, w])));

        let f = Tensor::from_vec(wanted.iter().map(|&c| c as f32 / (n * k) as f32).collect(), &[1, e]);
        let mean_p = probs.sum_dim(0).scale(1.0 / n as f32);
        let balance_loss = (&mean_p * &Var::constant(f)).sum().scale(e as f32);

        RoutedTopK {
            output,
            balance_loss,
            choices,
            kept,
            counts,
            wanted,
            capacity: cap,
            dropped,
        }
    }
}

/// A toy task where experts should help: tokens come from `clusters` groups, and each group
/// needs its own linear map. Returns inputs [n, width], targets [n, width] and each token's group.
pub fn clustered_task(n: usize, width: usize, clusters: usize, rng: &mut Rng) -> (Tensor, Tensor, Vec<usize>) {
    let centres: Vec<Vec<f32>> = (0..clusters)
        .map(|_| (0..width).map(|_| 3.0 * rng.normal() as f32).collect())
        .collect();
    let maps: Vec<Vec<f32>> = (0..clusters)
        .map(|_| {
            (0..width * width)
                .map(|_| rng.normal() as f32 / (width as f32).sqrt())
                .collect()
        })
        .collect();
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
    (
        Tensor::from_vec(xs, &[n, width]),
        Tensor::from_vec(ys, &[n, width]),
        group,
    )
}
