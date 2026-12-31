//! Lesson 13: training with the matmuls on the GPU. Every test skips (passes, with a note) if
//! there's no GPU, e.g. off macOS -- unless `BURST_REQUIRE_GPU` is set, which makes the missing
//! device a failure instead. Nothing sets it yet: the CI split is what will, on the macOS leg, so
//! that a skip there cannot read as a pass.

use burst::autograd::gradcheck;
use burst::device::{self, take_stats, use_gpu};
use burst::grok::{world, Tiny};
use burst::nn::Attention;
use burst::optim::{AdamW, Optimizer};
use burst::rng::Rng;
use burst::{Tensor, Var};

/// A named operation to gradcheck, the closure that builds it, and its inputs.
type GradcheckCase = (&'static str, Box<dyn Fn(&[Var]) -> Var>, Vec<Tensor>);

fn rand(shape: &[usize], seed: u64) -> Tensor {
    Tensor::rand(shape, -1.0, 1.0, &mut Rng::new(seed))
}

fn no_gpu() -> bool {
    match device::gpu_available() {
        Ok(()) => false,
        Err(e) => {
            eprintln!("skipping: {e}");
            true
        }
    }
}

/// A small grokking model (P 13, width 16, 2 heads), trained for `steps`. Returns the loss
/// after every step and every parameter at the end.
fn train(steps: usize) -> (Vec<f32>, Vec<Vec<f32>>) {
    let w = world(13, true, 0.5, 0);
    let model = Tiny::new(13, 16, 2, &mut Rng::new(0));
    let mut opt = AdamW::new(model.parameters(), 1e-2);
    let mut losses = Vec::new();
    for _ in 0..steps {
        let loss = model.forward(&w.train.0).cross_entropy(&w.train.1);
        opt.zero_grad();
        loss.backward();
        opt.step();
        losses.push(loss.value().item());
    }
    (losses, model.parameters().iter().map(|p| p.value().to_vec()).collect())
}

fn bits(x: &(Vec<f32>, Vec<Vec<f32>>)) -> Vec<u32> {
    x.0.iter().chain(x.1.iter().flatten()).map(|v| v.to_bits()).collect()
}

#[test]
fn gpu_training_matches_cpu_within_a_tolerance() {
    if no_gpu() {
        return;
    }
    let cpu = train(40);
    let gpu = {
        let _on = use_gpu(0).unwrap(); // every matmul, however small
        take_stats();
        let out = train(40);
        let s = take_stats();
        assert!(s.gpu_calls > 0 && s.gpu_calls == s.calls, "{s:?}");
        out
    };
    // Not bit-for-bit: the GPU fuses each multiply and add into one rounding (FMA), the CPU
    // rounds twice. Those last-digit differences then grow a little with every step.
    let worst_loss = cpu
        .0
        .iter()
        .zip(&gpu.0)
        .map(|(a, b)| (a - b).abs() / (1.0 + a.abs()))
        .fold(0.0f32, f32::max);
    // One exception, found by this test: the attention's key bias (in_proj bias, entries
    // width..2*width; parameter 3). Adding the same number to every score in a softmax row
    // changes nothing, so its true gradient is exactly 0 and what it gets is rounding noise
    // (about 1e-9). AdamW divides each gradient by its own typical size, so it turns that noise
    // into full-size steps of about lr in a random direction. CPU and GPU make different noise,
    // so their key biases wander apart by about lr. It doesn't touch the outputs (see the losses).
    let width = 16;
    let mut worst_param = 0.0f32;
    let mut key_bias = 0.0f32;
    for (i, (a, b)) in cpu.1.iter().zip(&gpu.1).enumerate() {
        for (j, (x, y)) in a.iter().zip(b).enumerate() {
            let d = (x - y).abs();
            if i == 3 && (width..2 * width).contains(&j) {
                key_bias = key_bias.max(d);
            } else {
                worst_param = worst_param.max(d);
            }
        }
    }
    eprintln!("40 steps, CPU vs GPU: losses within {worst_loss:.1e}, parameters within {worst_param:.1e}, key bias within {key_bias:.1e}");
    assert!(worst_loss < 1e-4, "losses differ by {worst_loss}");
    assert!(worst_param < 1e-4, "parameters differ by {worst_param}");
    assert!(
        key_bias < 2.0 * 40.0 * 1e-2,
        "even noise steps are at most about lr each"
    );
    assert!(
        cpu.0.last().unwrap() < &(cpu.0[0] * 0.5),
        "it should actually learn: {:?}",
        cpu.0
    );
}

#[test]
fn gpu_runs_are_identical_run_to_run_with_or_without_the_shortcuts() {
    if no_gpu() {
        return;
    }
    let _on = use_gpu(0).unwrap();
    let first = bits(&train(15));
    assert_eq!(first, bits(&train(15)), "two GPU runs differ");
    device::set_buffer_pool(true);
    let pooled = bits(&train(15));
    device::set_buffer_pool(false);
    assert_eq!(first, pooled, "reusing buffers changed the answer");
    device::set_direct_transposes(false);
    let gathered = bits(&train(15));
    device::set_direct_transposes(true);
    assert_eq!(first, gathered, "reading transposes directly changed the answer");
}

#[test]
fn gpu_backed_gradcheck_passes() {
    if no_gpu() {
        return;
    }
    let _on = use_gpu(0).unwrap();
    let att = Attention::new(4, 2, &mut Rng::new(11));
    let weights = Var::constant(rand(&[2, 3, 4], 12));
    let cases: Vec<GradcheckCase> = vec![
        (
            "matmul",
            Box::new(|v: &[Var]| v[0].matmul(&v[1]).tanh().sum()),
            vec![rand(&[3, 4], 1), rand(&[4, 2], 2)],
        ),
        (
            "matmul of a transpose",
            Box::new(|v: &[Var]| v[0].t().matmul(&v[1]).sum()),
            vec![rand(&[4, 3], 3), rand(&[4, 2], 4)],
        ),
        (
            "bmm",
            Box::new(|v: &[Var]| v[0].bmm(&v[1]).tanh().sum()),
            vec![rand(&[2, 3, 4], 5), rand(&[2, 4, 5], 6)],
        ),
        (
            "bmm of transposes",
            Box::new(|v: &[Var]| v[0].transpose(1, 2).bmm(&v[1]).tanh().sum()),
            vec![rand(&[2, 4, 3], 7), rand(&[2, 4, 2], 8)],
        ),
        (
            "attention",
            Box::new(move |v: &[Var]| (&att.forward(&v[0]) * &weights).sum()),
            vec![rand(&[2, 3, 4], 13)],
        ),
    ];
    for (name, f, inputs) in cases {
        let err = gradcheck(f, &inputs);
        assert!(err < 5e-4, "{name} on the GPU: error {err}");
    }
    assert!(take_stats().gpu_calls > 0);
}

#[test]
fn the_choice_is_per_thread_and_undone_on_drop() {
    if no_gpu() {
        return;
    }
    let cpu = bits(&train(5));
    {
        // A threshold above every matmul in this model: nothing goes to the GPU, so the
        // answer is the CPU's to the bit.
        let _on = use_gpu(usize::MAX).unwrap();
        take_stats();
        assert_eq!(cpu, bits(&train(5)));
        assert_eq!(take_stats().gpu_calls, 0);
        // Another thread doesn't see this thread's choice.
        let other = std::thread::spawn(|| {
            let out = bits(&train(5));
            (out, take_stats().gpu_calls)
        })
        .join()
        .unwrap();
        assert_eq!(other, (cpu.clone(), 0));
    }
    let _on = use_gpu(0).unwrap();
    drop(_on);
    take_stats();
    assert_eq!(cpu, bits(&train(5)), "after the guard is dropped it's the CPU again");
    assert_eq!(take_stats().gpu_calls, 0);
}

#[test]
fn the_key_bias_gradient_is_only_rounding_noise() {
    // Why the key bias is the one parameter where CPU and GPU training drift apart (see above):
    // its true gradient is exactly 0, so what backward gives it is rounding error alone.
    let w = world(13, true, 0.5, 0);
    let model = Tiny::new(13, 16, 2, &mut Rng::new(0));
    model.forward(&w.train.0).cross_entropy(&w.train.1).backward();
    let g = model.att.in_proj.bias.grad().unwrap().to_vec();
    let biggest = |r: std::ops::Range<usize>| g[r].iter().fold(0.0f32, |m, x| m.max(x.abs()));
    let (query, key, value) = (biggest(0..16), biggest(16..32), biggest(32..48));
    eprintln!("largest bias gradient: query {query:.1e}, key {key:.1e}, value {value:.1e}");
    assert!(
        key < 1e-6 && key * 1e3 < query.min(value),
        "query {query}, key {key}, value {value}"
    );
}
