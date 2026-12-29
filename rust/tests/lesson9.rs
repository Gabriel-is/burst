//! Lesson 9: evolution without gradients (for Lifelab / Genesis).

use burst::evolve::{evolve, xor_task, Evolution, Population};
use burst::rng::Rng;
use burst::Tensor;

const XOR_CFG: Evolution = Evolution {
    tournament: 4,
    elites: 4,
    sigma: 0.1,
};
/// "Solved" = mean squared error at most 0.001 (outputs within about 0.03 of their targets on average).
const XOR_TARGET: f32 = -0.001;

fn bits(t: &Tensor) -> Vec<u32> {
    t.to_vec().iter().map(|v| v.to_bits()).collect()
}

#[test]
fn batched_forward_equals_one_member_at_a_time() {
    let pop = Population::new(37, 3, 5, 2, &mut Rng::new(1));
    let x = Tensor::rand(&[6, 3], -1.0, 1.0, &mut Rng::new(2));
    let batched = pop.forward(&x);
    assert_eq!(batched.shape(), &[37, 6, 2]);
    for p in 0..pop.size() {
        let alone = pop.member(p).forward(&x);
        let row = batched.narrow(0, p, 1).reshape(&[6, 2]);
        assert_eq!(bits(&row), bits(&alone), "member {p}");
    }
    // The hand-written loop version matches to the bit too.
    assert_eq!(bits(&pop.forward_fused(&x)), bits(&batched));
}

#[test]
fn batched_forward_is_exact_even_when_threads_split_the_work() {
    // Big enough that the bmm kernel splits members between threads.
    let pop = Population::new(4096, 2, 32, 1, &mut Rng::new(3)); // 4096·4·2·32 = 2^18 multiply-adds: the thread threshold
    let (x, _) = xor_task();
    let batched = pop.forward(&x);
    for p in [0, 1, 1000, 2047, 4095] {
        assert_eq!(
            bits(&batched.narrow(0, p, 1).reshape(&[4, 1])),
            bits(&pop.member(p).forward(&x)),
            "member {p}"
        );
    }
    assert_eq!(bits(&pop.forward_fused(&x)), bits(&batched));
}

fn xor_run(seed: u64) -> burst::evolve::Run {
    let mut rng = Rng::new(seed);
    let (x, y) = xor_task();
    let pop = Population::new(200, 2, 4, 1, &mut rng);
    evolve(pop, &x, &y, XOR_CFG, 2000, XOR_TARGET, &mut rng)
}

#[test]
fn evolution_solves_xor() {
    let run = xor_run(7);
    let best = *run.best.last().unwrap();
    assert!(
        best >= XOR_TARGET,
        "best fitness {best} after {} generations",
        run.best.len() - 1
    );
    // Elitism: the best score never gets worse from one generation to the next.
    assert!(run.best.windows(2).all(|w| w[1] >= w[0]));
    // The winner really does XOR: every output within 0.1 of its target.
    let ids = burst::evolve::ranking(&run.fitness);
    let (x, y) = xor_task();
    let out = run.population.member(ids[0]).forward(&x).to_vec();
    for (o, t) in out.iter().zip(&y) {
        assert!((o - t).abs() < 0.1, "output {o} for target {t}");
    }
}

#[test]
fn same_seed_same_run() {
    let (a, b) = (xor_run(11), xor_run(11));
    assert_eq!(
        a.best.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        b.best.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(bits(&a.population.w1), bits(&b.population.w1));
    assert_eq!(bits(&a.population.b2), bits(&b.population.b2));
    // And a different seed takes a different path.
    assert_ne!(a.best, xor_run(12).best);
}
