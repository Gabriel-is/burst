//! Lesson 20: AdamW on the GPU, its running averages kept next to the weights. Every test
//! skips (passes, with a note) if there's no GPU; the whole file is macOS only. Under
//! `BURST_REQUIRE_GPU` the missing device is a failure instead.
#![cfg(target_os = "macos")]

use burst::compare::rel_error;
use burst::gpu_backprop::{cpu_loss, loss_grads, GpuAdamW};
use burst::optim::{AdamW, Optimizer};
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

#[test]
fn one_step_matches_the_cpu_adamw() {
    // The same gradient into both: the CPU's AdamW (lesson 4) and the GPU kernel, three steps
    // so m, v and the bias corrections all matter, with weight decay on.
    let Some(dev) = device() else { return };
    let mut rng = Rng::new(20);
    let p0 = Tensor::rand(&[300], -1.0, 1.0, &mut rng);
    let grads: Vec<Tensor> = (0..3).map(|_| Tensor::rand(&[300], -0.1, 0.1, &mut rng)).collect();
    let p = Var::param(p0.clone());
    let mut cpu = AdamW::new(vec![p.clone()], 1e-2);
    cpu.weight_decay = 0.1;
    let gp = dev.upload(&p0);
    let (m, v) = (dev.upload(&Tensor::zeros(&[300])), dev.upload(&Tensor::zeros(&[300])));
    for (t, g) in grads.iter().enumerate() {
        p.set_grad(Some(g.clone()));
        cpu.step();
        let fix = (1.0 - 0.9f32.powi(t as i32 + 1), 1.0 - 0.999f32.powi(t as i32 + 1));
        dev.adamw_step(&gp, &dev.upload(g), &m, &v, 1e-2, (0.9, 0.999), 1e-8, 0.1, fix);
    }
    // The GPU fuses multiply-adds, the CPU rounds each step: a few float32 steps apart.
    let err = rel_error(&dev.download(&gp).to_vec(), &truth(&p.value()));
    assert!(err < 1e-6, "{err:e}");
}

#[test]
fn thirty_adamw_steps_on_the_gpu_follow_the_cpu() {
    let Some(dev) = device() else { return };
    let mut rng = Rng::new(21);
    let model = MlpStack::new(32, 2, &mut rng);
    let teacher = MlpStack::new(32, 1, &mut rng);
    let x = Tensor::rand(&[64, 32], -1.0, 1.0, &mut rng);
    let y = teacher.forward_cpu(&x);
    let ps: Vec<[Var; 4]> = model
        .blocks
        .iter()
        .map(|b| [0, 1, 2, 3].map(|i| Var::param(b[i].clone())))
        .collect();
    let mut cpu = AdamW::new(ps.iter().flatten().cloned().collect(), 3e-3);
    let mut cpu_losses = vec![];
    for _ in 0..30 {
        cpu.zero_grad();
        let (_, loss) = cpu_loss(&ps, &x, &y);
        loss.backward();
        cpu_losses.push(loss.value().item());
        cpu.step();
    }
    dev.set_queued(true);
    let weights = model.upload(&dev);
    let (gx, gy) = (dev.upload(&x), dev.upload(&y));
    let mut gpu = GpuAdamW::new(&dev, &weights, 3e-3);
    let mut gpu_losses = vec![];
    for _ in 0..30 {
        let (out, grads) = loss_grads(&dev, &weights, &gx, &gy);
        gpu.step(&dev, &weights, &grads);
        let out = dev.download(&out);
        gpu_losses.push(
            (out.to_vec()
                .iter()
                .zip(y.to_vec())
                .map(|(o, t)| ((o - t) as f64).powi(2))
                .sum::<f64>()
                / out.numel() as f64) as f32,
        );
    }
    for (s, (c, g)) in cpu_losses.iter().zip(&gpu_losses).enumerate() {
        assert!((c - g).abs() <= 1e-4 * c, "step {s}: CPU {c}, GPU {g}");
    }
    assert!(
        gpu_losses[29] < 0.5 * gpu_losses[0],
        "{} -> {}",
        gpu_losses[0],
        gpu_losses[29]
    );
    for (c, g) in ps.iter().zip(&weights) {
        for i in 0..4 {
            assert!(rel_error(&dev.download(&g[i]).to_vec(), &truth(&c[i].value())) < 1e-4);
        }
    }
}

#[test]
fn write_overwrites_a_gpu_tensor_after_queued_work_finishes() {
    let Some(dev) = device() else { return };
    dev.set_queued(true);
    let a = dev.upload(&Tensor::full(&[5], 1.0));
    let b = dev.add(&a, &a); // queued: still needs a = 1
    dev.write(&a, &Tensor::full(&[5], 7.0));
    assert_eq!(dev.download(&b).to_vec(), vec![2.0; 5]);
    assert_eq!(dev.download(&a).to_vec(), vec![7.0; 5]);
}
