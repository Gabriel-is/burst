//! Lesson 9: evolution without gradients (for Lifelab / Genesis).
//!
//! No backward pass at all. Instead:
//! 1. Make a **population**: many small networks with random weights.
//! 2. Score each one on a task. The score is its **fitness** (higher is better).
//! 3. **Select** parents: better networks get more children.
//! 4. Children are copies of a parent with a little random noise added to every weight
//!    (**Gaussian mutation**: the noise is a normal random number times a small spread `sigma`).
//! 5. Repeat. Over many **generations**, the population drifts toward networks that score well.
//!
//! The networks here are tiny MLPs (multi-layer perceptrons): input → tanh hidden layer → output.
//!
//! **The PyTorch edge this lesson shows: every operation has a fixed cost.** PyTorch spends a few
//! microseconds per op (checking shapes, picking a kernel, making the output tensor) before it
//! does any math. A 2-input net with 8 hidden units does about 50 multiply-adds per example, far
//! less than that overhead. So running 4,096 tiny nets one at a time is mostly overhead. The fix
//! is to **stack** the whole population into one tensor per layer, so weight layer 1 is
//! [P, in, hidden] instead of P separate [in, hidden] tensors. Then one batched matmul
//! (`Tensor::bmm`) runs every network at once, and the fixed cost is paid a handful of times
//! instead of a handful of times per network. burst pays the same kind of cost (each op
//! allocates a new tensor), so the same fix works here. See `examples/evolve.rs` for timings.

use crate::rng::Rng;
use crate::tensor::Tensor;

/// One small network on its own: x [N, in] → tanh(x·w1 + b1) [N, hidden] → ·w2 + b2 [N, out].
/// Used to check the batched version, and to time the slow way.
#[derive(Clone)]
pub struct Net {
    pub w1: Tensor, // [in, hidden]
    pub b1: Tensor, // [1, hidden]
    pub w2: Tensor, // [hidden, out]
    pub b2: Tensor, // [1, out]
}

impl Net {
    /// Run one network on a batch of examples x [N, in]. Gives [N, out].
    /// Five separate tensor ops: matmul, add, tanh, matmul, add.
    pub fn forward(&self, x: &Tensor) -> Tensor {
        let h = x.matmul(&self.w1).add(&self.b1).map(f32::tanh);
        h.matmul(&self.w2).add(&self.b2)
    }
}

/// P networks of the same shape, with each layer's weights stacked along a first "member"
/// dimension. Member p's first weight matrix is w1[p], a [in, hidden] slice.
#[derive(Clone)]
pub struct Population {
    pub w1: Tensor, // [P, in, hidden]
    pub b1: Tensor, // [P, 1, hidden]
    pub w2: Tensor, // [P, hidden, out]
    pub b2: Tensor, // [P, 1, out]
}

/// Normal random numbers times `scale`, as a tensor.
fn normal_tensor(shape: &[usize], scale: f32, rng: &mut Rng) -> Tensor {
    let n = shape.iter().product();
    Tensor::from_vec((0..n).map(|_| rng.normal() as f32 * scale).collect(), shape)
}

impl Population {
    /// P random networks. Weights start as normal random numbers (spread 1), which is a
    /// common start for evolution: there's no gradient to keep small, and it gives variety.
    pub fn new(size: usize, inputs: usize, hidden: usize, outputs: usize, rng: &mut Rng) -> Population {
        Population {
            w1: normal_tensor(&[size, inputs, hidden], 1.0, rng),
            b1: normal_tensor(&[size, 1, hidden], 1.0, rng),
            w2: normal_tensor(&[size, hidden, outputs], 1.0, rng),
            b2: normal_tensor(&[size, 1, outputs], 1.0, rng),
        }
    }

    /// How many networks.
    pub fn size(&self) -> usize {
        self.w1.shape()[0]
    }

    /// (inputs, hidden, outputs).
    pub fn sizes(&self) -> (usize, usize, usize) {
        (self.w1.shape()[1], self.w1.shape()[2], self.w2.shape()[2])
    }

    /// Every network at once. x is [N, in], the same examples for everyone. Gives [P, N, out].
    ///
    /// x is broadcast to [P, N, in] (a stride-0 view, lesson 2), then: one bmm, one add (the
    /// bias [P, 1, hidden] broadcasts over the N examples), one tanh, one bmm, one add.
    /// Five ops for the whole population, however big it is.
    pub fn forward(&self, x: &Tensor) -> Tensor {
        let (p, n) = (self.size(), x.shape()[0]);
        let xs = x.expand(&[p, n, x.shape()[1]]);
        let h = xs.bmm(&self.w1).add(&self.b1).map(f32::tanh);
        h.bmm(&self.w2).add(&self.b2)
    }

    /// Member p as its own separate network (a copy of its slices).
    pub fn member(&self, p: usize) -> Net {
        let (i, h, o) = self.sizes();
        let slice = |t: &Tensor, rows: usize, cols: usize| t.narrow(0, p, 1).contiguous().reshape(&[rows, cols]);
        Net {
            w1: slice(&self.w1, i, h),
            b1: slice(&self.b1, 1, h),
            w2: slice(&self.w2, h, o),
            b2: slice(&self.b2, 1, o),
        }
    }

    /// Every member as its own separate network: the "many tiny models" way to hold them.
    pub fn members(&self) -> Vec<Net> {
        (0..self.size()).map(|p| self.member(p)).collect()
    }

    /// Plain loops over raw numbers, no tensor ops at all: what you'd write by hand in Rust.
    /// It adds in the same order as the matmul kernel, so it matches `forward` to the bit.
    pub fn forward_fused(&self, x: &Tensor) -> Tensor {
        let (inp, hid, out) = self.sizes();
        let (p, n) = (self.size(), x.shape()[0]);
        let xv = x.contiguous().to_vec();
        let (w1, b1, w2, b2) = (self.w1.to_vec(), self.b1.to_vec(), self.w2.to_vec(), self.b2.to_vec());
        let mut y = vec![0.0f32; p * n * out];
        let mut h = vec![0.0f32; hid];
        for m in 0..p {
            let (w1m, b1m) = (&w1[m * inp * hid..(m + 1) * inp * hid], &b1[m * hid..(m + 1) * hid]);
            let (w2m, b2m) = (&w2[m * hid * out..(m + 1) * hid * out], &b2[m * out..(m + 1) * out]);
            for e in 0..n {
                h.iter_mut().for_each(|v| *v = 0.0);
                for i in 0..inp {
                    let xi = xv[e * inp + i];
                    for j in 0..hid {
                        h[j] += xi * w1m[i * hid + j];
                    }
                }
                for j in 0..hid {
                    h[j] = (h[j] + b1m[j]).tanh();
                }
                let ye = &mut y[(m * n + e) * out..(m * n + e + 1) * out];
                for (j, &hj) in h.iter().enumerate() {
                    for k in 0..out {
                        ye[k] += hj * w2m[j * out + k];
                    }
                }
                for k in 0..out {
                    ye[k] += b2m[k];
                }
            }
        }
        Tensor::from_vec(y, &[p, n, out])
    }

    /// A new population made of members `ids` (repeats allowed), in that order.
    pub fn pick(&self, ids: &[usize]) -> Population {
        let rows = |t: &Tensor| {
            let s = t.shape().to_vec();
            let flat = t.reshape(&[s[0], s[1] * s[2]]).index_rows(ids);
            flat.reshape(&[ids.len(), s[1], s[2]])
        };
        Population {
            w1: rows(&self.w1),
            b1: rows(&self.b1),
            w2: rows(&self.w2),
            b2: rows(&self.b2),
        }
    }

    /// Gaussian mutation: add sigma × (a normal random number) to every weight of every member
    /// from `from` onwards. Members before `from` (the elites) are left untouched.
    pub fn mutate(&mut self, sigma: f32, from: usize, rng: &mut Rng) {
        for t in [&mut self.w1, &mut self.b1, &mut self.w2, &mut self.b2] {
            let per = t.numel() / t.shape()[0];
            let mut v = t.to_vec();
            for x in &mut v[from * per..] {
                *x += sigma * rng.normal() as f32;
            }
            *t = Tensor::from_vec(v, t.shape());
        }
    }
}

/// The XOR task: 4 examples, output 1 when exactly one input is 1.
pub fn xor_task() -> (Tensor, Vec<f32>) {
    let x = Tensor::from_vec(vec![0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0], &[4, 2]);
    (x, vec![0.0, 1.0, 1.0, 0.0])
}

/// Fitness of each member = minus its mean squared error (MSE) on the targets, so higher is
/// better and a perfect network scores 0. `out` is [P, N, 1]; targets has N numbers.
pub fn neg_mse(out: &Tensor, targets: &[f32]) -> Vec<f32> {
    let n = targets.len();
    let v = out.to_vec();
    v.chunks(n)
        .map(|ys| -ys.iter().zip(targets).map(|(y, t)| (y - t) * (y - t)).sum::<f32>() / n as f32)
        .collect()
}

/// Settings for one run of evolution.
#[derive(Clone, Copy, Debug)]
pub struct Evolution {
    /// Tournament size: pick this many members at random, and the fittest of them is a parent.
    /// Bigger tournaments mean stronger selection (only the best get to breed).
    pub tournament: usize,
    /// Elitism: the best `elites` members are copied into the next generation unchanged, so the
    /// best score can never get worse.
    pub elites: usize,
    /// Spread of the mutation noise.
    pub sigma: f32,
}

/// Member ids sorted from fittest to least fit. Ties keep their original order (a stable
/// sort), so the result never depends on anything but the numbers.
pub fn ranking(fitness: &[f32]) -> Vec<usize> {
    let mut ids: Vec<usize> = (0..fitness.len()).collect();
    ids.sort_by(|&a, &b| fitness[b].total_cmp(&fitness[a]));
    ids
}

/// Tournament selection: the fittest of `k` members chosen at random (with repeats).
pub fn tournament(fitness: &[f32], k: usize, rng: &mut Rng) -> usize {
    let mut best = (rng.next_u64() % fitness.len() as u64) as usize;
    for _ in 1..k {
        let c = (rng.next_u64() % fitness.len() as u64) as usize;
        if fitness[c] > fitness[best] {
            best = c;
        }
    }
    best
}

impl Evolution {
    /// One generation: keep the elites, fill the rest with mutated tournament winners.
    pub fn next(&self, pop: &Population, fitness: &[f32], rng: &mut Rng) -> Population {
        let mut ids: Vec<usize> = ranking(fitness)[..self.elites].to_vec();
        while ids.len() < pop.size() {
            ids.push(tournament(fitness, self.tournament, rng));
        }
        let mut children = pop.pick(&ids);
        children.mutate(self.sigma, self.elites, rng);
        children
    }
}

/// What happened in a run: the best fitness of each generation, and the final population with
/// its fitness.
pub struct Run {
    pub best: Vec<f32>,
    pub population: Population,
    pub fitness: Vec<f32>,
}

/// Evolve a population on (x, targets) until the best fitness reaches `target` or
/// `generations` run out.
pub fn evolve(
    mut pop: Population,
    x: &Tensor,
    targets: &[f32],
    cfg: Evolution,
    generations: usize,
    target: f32,
    rng: &mut Rng,
) -> Run {
    let mut best = vec![];
    let mut fitness = neg_mse(&pop.forward(x), targets);
    for g in 0..=generations {
        best.push(fitness[ranking(&fitness)[0]]);
        if *best.last().unwrap() >= target || g == generations {
            break;
        }
        pop = cfg.next(&pop, &fitness, rng);
        fitness = neg_mse(&pop.forward(x), targets);
    }
    Run {
        best,
        population: pop,
        fitness,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pick_copies_whole_members() {
        let pop = Population::new(5, 2, 3, 1, &mut Rng::new(1));
        let picked = pop.pick(&[4, 0, 4]);
        assert_eq!(picked.size(), 3);
        assert_eq!(picked.member(0).w1.to_vec(), pop.member(4).w1.to_vec());
        assert_eq!(picked.member(1).b2.to_vec(), pop.member(0).b2.to_vec());
        assert_eq!(picked.member(2).w2.to_vec(), pop.member(4).w2.to_vec());
    }

    #[test]
    fn mutation_leaves_elites_alone() {
        let pop = Population::new(4, 2, 3, 1, &mut Rng::new(2));
        let mut m = pop.clone();
        m.mutate(0.1, 2, &mut Rng::new(3));
        for p in 0..2 {
            assert_eq!(m.member(p).w1.to_vec(), pop.member(p).w1.to_vec());
        }
        assert_ne!(m.member(2).w1.to_vec(), pop.member(2).w1.to_vec());
    }

    #[test]
    fn ranking_puts_fittest_first_and_keeps_ties_in_order() {
        assert_eq!(ranking(&[-3.0, -1.0, -2.0, -1.0]), vec![1, 3, 2, 0]);
    }

    #[test]
    fn a_perfect_net_has_fitness_zero() {
        let out = Tensor::from_vec(vec![0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0], &[2, 4, 1]);
        assert_eq!(neg_mse(&out, &[0.0, 1.0, 1.0, 0.0]), vec![0.0, -0.5]);
    }
}
