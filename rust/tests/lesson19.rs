//! Lesson 19: backward and SGD on the GPU. Every test skips (passes, with a note) if there's
//! no GPU; the whole file is macOS only. Under `BURST_REQUIRE_GPU` the missing device is a
//! failure instead.
#![cfg(target_os = "macos")]

use burst::compare::rel_error;
use burst::gpu_backprop::{backward, cpu_loss, forward_saving, sgd_step};
use burst::optim::{Optimizer, Sgd};
use burst::resident::{Device, MlpStack};
use burst::rng::Rng;
use burst::{Tensor, Var};

fn device() -> Option<Device> {
    match Device::new() {
        Ok(d) => Some(d),
        Err(e) => {
            eprintln!("skipping: {e}");
            None
        }
    }
}

fn truth(t: &Tensor) -> Vec<f64> {
    t.to_vec().iter().map(|&x| x as f64).collect()
}

fn rand(shape: &[usize], seed: u64) -> Tensor {
    Tensor::rand(shape, -1.0, 1.0, &mut Rng::new(seed))
}

#[test]
fn matmul_with_every_transpose_matches_the_cpu() {
    let Some(dev) = device() else { return };
    let (a, b) = (rand(&[19, 23], 1), rand(&[23, 21], 2));
    let want = truth(&a.matmul(&b));
    for (a_t, b_t) in [(false, false), (true, false), (false, true), (true, true)] {
        // Store each input transposed when its flag is set, so op(stored) is always a or b.
        let sa = if a_t { a.t().contiguous() } else { a.clone() };
        let sb = if b_t { b.t().contiguous() } else { b.clone() };
        let got = dev.download(&dev.matmul(&dev.upload(&sa), a_t, &dev.upload(&sb), b_t));
        assert_eq!(got.shape(), &[19, 21]);
        assert!(rel_error(&got.to_vec(), &want) < 1e-6, "flags {a_t} {b_t}");
    }
}

#[test]
fn column_totals_match_the_cpu_bit_for_bit() {
    // Both add down the rows in order, in float32.
    let Some(dev) = device() else { return };
    let a = rand(&[300, 7], 3);
    let got = dev.download(&dev.sum_rows(&dev.upload(&a)));
    let want = a.sum_dim(0);
    assert_eq!(
        got.to_vec().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        want.to_vec().iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
}

#[test]
fn gelu_slope_matches_the_cpu_autograd() {
    // The CPU works the slope out in f64, the GPU in float32. 1 - tanh² loses digits where
    // tanh is near ±1, so this one is looser than the forward GELU: 1.6e-6 here, against 5e-6.
    let Some(dev) = device() else { return };
    let x = Tensor::from_vec((0..801).map(|i| -8.0 + i as f32 * 0.02).collect(), &[801]);
    let g = rand(&[801], 4);
    let xv = Var::param(x.clone());
    xv.gelu_tanh().mul(&Var::constant(g.clone())).sum().backward();
    let got = dev.download(&dev.gelu_tanh_back(&dev.upload(&x), &dev.upload(&g)));
    let err = rel_error(&got.to_vec(), &truth(&xv.grad().unwrap()));
    assert!(err < 5e-6, "{err:e}");
}

fn setup(width: usize, layers: usize, rows: usize) -> (MlpStack, Tensor, Tensor) {
    let mut rng = Rng::new(19);
    let model = MlpStack::new(width, layers, &mut rng);
    let teacher = MlpStack::new(width, 1, &mut rng);
    let x = Tensor::rand(&[rows, width], -1.0, 1.0, &mut rng);
    let y = teacher.forward_cpu(&x);
    (model, x, y)
}

fn params(model: &MlpStack) -> Vec<[Var; 4]> {
    model
        .blocks
        .iter()
        .map(|b| [0, 1, 2, 3].map(|i| Var::param(b[i].clone())))
        .collect()
}

#[test]
fn every_gradient_matches_the_cpu_autograd() {
    // The hand-written backward on the GPU against lesson 4's tape on the CPU: 3 blocks, so
    // the residual path's gradient goes through two other blocks first.
    let Some(dev) = device() else { return };
    let (model, x, y) = setup(24, 3, 40);
    let ps = params(&model);
    let (_, loss) = cpu_loss(&ps, &x, &y);
    loss.backward();
    let weights = model.upload(&dev);
    let (gx, gy) = (dev.upload(&x), dev.upload(&y));
    let (out, saved) = forward_saving(&dev, &weights, &gx);
    let d = dev.sub_scale(&out, &gy, 2.0 / out.numel() as f32);
    let grads = backward(&dev, &weights, &saved, d);
    for (l, (cpu, gpu)) in ps.iter().zip(&grads).enumerate() {
        for i in 0..4 {
            let err = rel_error(&dev.download(&gpu[i]).to_vec(), &truth(&cpu[i].grad().unwrap()));
            assert!(err < 1e-5, "block {l} parameter {i}: {err:e}");
        }
    }
}

#[test]
fn sgd_on_the_gpu_follows_sgd_on_the_cpu() {
    // 30 steps each. The two drift apart only by rounding (the GPU fuses multiply-adds and
    // works GELU in float32), so the losses agree closely and both fall.
    let Some(dev) = device() else { return };
    let (model, x, y) = setup(32, 2, 64);
    let lr = 0.2;
    let ps = params(&model);
    let mut opt = Sgd::new(ps.iter().flatten().cloned().collect(), lr, 0.0);
    let mut cpu_losses = vec![];
    for _ in 0..30 {
        opt.zero_grad();
        let (_, loss) = cpu_loss(&ps, &x, &y);
        loss.backward();
        cpu_losses.push(loss.value().item());
        opt.step();
    }
    let weights = model.upload(&dev);
    dev.set_queued(true);
    let (gx, gy) = (dev.upload(&x), dev.upload(&y));
    let mut gpu_losses = vec![];
    for _ in 0..30 {
        let out = dev.download(&sgd_step(&dev, &weights, &gx, &gy, lr)); // one command buffer a step
        let mse = out
            .to_vec()
            .iter()
            .zip(y.to_vec())
            .map(|(o, t)| ((o - t) as f64).powi(2))
            .sum::<f64>()
            / out.numel() as f64;
        gpu_losses.push(mse as f32);
    }
    for (s, (c, g)) in cpu_losses.iter().zip(&gpu_losses).enumerate() {
        assert!((c - g).abs() <= 1e-4 * c, "step {s}: CPU {c}, GPU {g}");
    }
    assert!(
        gpu_losses[29] < 0.6 * gpu_losses[0],
        "{} -> {}",
        gpu_losses[0],
        gpu_losses[29]
    );
    // And the weights after 30 steps agree too.
    for (cpu, gpu) in ps.iter().zip(&weights) {
        for i in 0..4 {
            assert!(rel_error(&dev.download(&gpu[i]).to_vec(), &truth(&cpu[i].value())) < 1e-4);
        }
    }
}

#[test]
fn a_training_step_is_one_command_buffer() {
    // 2 blocks: forward 12 kernels, the loss gradient 1, backward 2 x 8 = 16 (4 matmuls, 2
    // column totals, the GELU slope, the residual add), SGD 8: 37 kernels, handed over once
    // and waited for once.
    let Some(dev) = device() else { return };
    let (model, x, y) = setup(16, 2, 8);
    let weights = model.upload(&dev);
    dev.set_queued(true);
    let (gx, gy) = (dev.upload(&x), dev.upload(&y));
    let _ = dev.take_counts();
    let _out = sgd_step(&dev, &weights, &gx, &gy, 0.1);
    dev.flush();
    let c = dev.take_counts();
    assert_eq!((c.ops, c.command_buffers), (37, 1));
}
