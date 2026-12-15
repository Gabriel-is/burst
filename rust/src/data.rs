//! Small seeded toy datasets.

use crate::rng::Rng;
use crate::tensor::Tensor;

/// Points on `classes` interleaved spiral arms: a classic test that a straight line can't solve.
/// Returns inputs [n, 2] and each point's arm (its class).
pub fn spiral(points_per_class: usize, classes: usize, rng: &mut Rng) -> (Tensor, Vec<usize>) {
    let mut xs = Vec::with_capacity(points_per_class * classes * 2);
    let mut ys = Vec::with_capacity(points_per_class * classes);
    for c in 0..classes {
        for i in 0..points_per_class {
            let r = i as f64 / points_per_class as f64; // 0 at the centre, 1 at the edge
            let angle = c as f64 * 4.0 + r * 4.0 + rng.range(-0.2, 0.2);
            xs.push((r * angle.sin()) as f32);
            xs.push((r * angle.cos()) as f32);
            ys.push(c);
        }
    }
    (Tensor::from_vec(xs, &[points_per_class * classes, 2]), ys)
}

/// Fraction of rows whose largest logit is the right class.
pub fn accuracy(logits: &Tensor, targets: &[usize]) -> f32 {
    let c = logits.shape()[1];
    let v = logits.to_vec();
    let right = targets
        .iter()
        .enumerate()
        .filter(|&(i, &t)| {
            let row = &v[i * c..(i + 1) * c];
            let best = (0..c).fold(0, |b, j| if row[j] > row[b] { j } else { b });
            best == t
        })
        .count();
    right as f32 / targets.len() as f32
}
