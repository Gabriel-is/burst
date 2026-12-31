//! Lesson 17: tensors that stay on the GPU, and queued GPU work. Every test skips (passes, with
//! a note) if there's no GPU; the whole file is macOS only. Under `BURST_REQUIRE_GPU` the missing
//! device is a failure instead -- these tests reach Metal through `resident::Device::new`, which
//! refuses rather than reports when a run was promised a GPU.
#![cfg(target_os = "macos")]

use burst::compare::rel_error;
use burst::metal::Gpu;
use burst::resident::{forward_resident, Device, MlpStack};
use burst::rng::Rng;
use burst::Tensor;

fn rand(shape: &[usize], lo: f32, hi: f32, seed: u64) -> Tensor {
    Tensor::rand(shape, lo, hi, &mut Rng::new(seed))
}

fn device() -> Option<Device> {
    match Device::new() {
        Ok(d) => Some(d),
        Err(e) => {
            eprintln!("skipping: {e}");
            None
        }
    }
}

fn bits(t: &Tensor) -> Vec<u32> {
    t.to_vec().iter().map(|x| x.to_bits()).collect()
}

fn truth(t: &Tensor) -> Vec<f64> {
    t.to_vec().iter().map(|&x| x as f64).collect()
}

#[test]
fn upload_then_download_gives_the_same_bits() {
    let Some(dev) = device() else { return };
    let x = rand(&[37, 5], -3.0, 3.0, 1);
    assert_eq!(bits(&dev.download(&dev.upload(&x))), bits(&x));
    // A transposed view goes up in reading order, like PyTorch's .contiguous().to(device).
    let back = dev.download(&dev.upload(&x.t()));
    assert_eq!(back.shape(), &[5, 37]);
    assert_eq!(bits(&back), bits(&x.t().contiguous()));
}

#[test]
fn adds_and_relu_match_the_cpu_bit_for_bit() {
    // One float32 addition (or a max) per number, the same on both: nothing to round differently.
    // 1,000 numbers: not a multiple of the 256 threads in a group, so the edge check matters.
    let Some(dev) = device() else { return };
    let (a, b, bias) = (
        rand(&[40, 25], -2.0, 2.0, 2),
        rand(&[40, 25], -2.0, 2.0, 3),
        rand(&[25], -1.0, 1.0, 4),
    );
    let (ga, gb, gbias) = (dev.upload(&a), dev.upload(&b), dev.upload(&bias));
    assert_eq!(bits(&dev.download(&dev.add(&ga, &gb))), bits(&a.add(&b)));
    assert_eq!(bits(&dev.download(&dev.add_rows(&ga, &gbias))), bits(&a.add(&bias)));
    assert_eq!(bits(&dev.download(&dev.relu(&ga))), bits(&a.map(|v| v.max(0.0))));
}

#[test]
fn gelu_on_the_gpu_is_within_rounding_of_the_cpu() {
    // The CPU works in f64 and rounds once; Metal has no f64, so the GPU works in f32 and
    // rounds at every step. A few float32 steps apart, no more. Far out it saturates cleanly:
    // GELU(-10) is 0 to float32's precision, GELU(10) is exactly 10.
    let Some(dev) = device() else { return };
    let x = Tensor::from_vec((0..2001).map(|i| -10.0 + i as f32 * 0.01).collect(), &[2001]);
    let got = dev.download(&dev.gelu_tanh(&dev.upload(&x)));
    let want = x.map(burst::gpt::gelu_tanh);
    let worst = got
        .to_vec()
        .iter()
        .zip(want.to_vec())
        .map(|(g, w)| (g - w).abs() / (1.0 + w.abs()))
        .fold(0.0f32, f32::max);
    assert!(worst < 1e-6, "worst gap {worst:e}");
    let ends = got.to_vec();
    assert!(
        ends[0].abs() < 1e-20 && ends[2000] == 10.0,
        "{} {}",
        ends[0],
        ends[2000]
    );
}

#[test]
fn matmul_is_lesson_13s_kernel_bit_for_bit() {
    // Same kernel source, same sums in the same order: the same bits as lesson 13's one-shot
    // GPU call, and within rounding of the CPU (the GPU fuses multiply-adds). Odd sizes, so
    // the edge tiles are part-empty.
    let Some(dev) = device() else { return };
    let (x, w) = (rand(&[17, 33], -1.0, 1.0, 5), rand(&[29, 33], -1.0, 1.0, 6));
    let got = dev.download(&dev.matmul_t(&dev.upload(&x), &dev.upload(&w)));
    assert_eq!(got.shape(), &[17, 29]);
    let one_shot = Gpu::new()
        .unwrap()
        .bmm_t(&x.to_vec(), false, &w.to_vec(), true, 1, 17, 33, 29);
    assert_eq!(bits(&got), one_shot.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    let cpu = x.matmul(&w.t());
    assert!(rel_error(&got.to_vec(), &truth(&cpu)) < 1e-6);
}

#[test]
fn a_whole_stack_matches_the_cpu() {
    let Some(dev) = device() else { return };
    let mut rng = Rng::new(7);
    let model = MlpStack::new(48, 3, &mut rng);
    let x = Tensor::rand(&[20, 48], -1.0, 1.0, &mut rng);
    let want = model.forward_cpu(&x);
    let weights = model.upload(&dev);
    let got = dev.download(&forward_resident(&dev, &weights, &dev.upload(&x)));
    let err = rel_error(&got.to_vec(), &truth(&want));
    assert!(err < 1e-6, "GPU vs CPU {err:e}");
}

#[test]
fn queued_and_eager_give_the_same_bits() {
    // Queueing changes when the CPU waits, not what the GPU computes.
    let Some(dev) = device() else { return };
    let mut rng = Rng::new(8);
    let model = MlpStack::new(32, 2, &mut rng);
    let x = Tensor::rand(&[16, 32], -1.0, 1.0, &mut rng);
    let weights = model.upload(&dev);
    let eager = dev.download(&forward_resident(&dev, &weights, &dev.upload(&x)));
    dev.set_queued(true);
    let queued = dev.download(&forward_resident(&dev, &weights, &dev.upload(&x)));
    assert_eq!(bits(&eager), bits(&queued));
}

#[test]
fn queued_work_waits_until_a_number_is_needed() {
    // 2 blocks = 12 kernels. Eager: 12 command buffers, 12 waits. Queued: nothing runs until
    // download, then 1 command buffer, 1 wait.
    let Some(dev) = device() else { return };
    let mut rng = Rng::new(9);
    let model = MlpStack::new(16, 2, &mut rng);
    let weights = model.upload(&dev);
    let x = dev.upload(&Tensor::rand(&[4, 16], -1.0, 1.0, &mut rng));
    let _ = dev.take_counts();
    let out = forward_resident(&dev, &weights, &x);
    let c = dev.take_counts();
    assert_eq!((c.ops, c.command_buffers), (12, 12));
    assert!(!dev.has_pending());
    drop(out);

    dev.set_queued(true);
    let out = forward_resident(&dev, &weights, &x);
    let c = dev.take_counts();
    assert_eq!((c.ops, c.command_buffers), (12, 0), "nothing should have run yet");
    assert!(dev.has_pending());
    dev.download(&out);
    let c = dev.take_counts();
    assert_eq!((c.command_buffers, c.downloads), (1, 1));
    assert!(!dev.has_pending());
}

#[test]
fn dropping_an_input_before_its_queued_op_runs_is_safe() {
    // The op still needs a's memory when it finally runs. Metal's command buffer holds on to
    // every buffer it uses, so freeing our handle early is fine.
    let Some(dev) = device() else { return };
    dev.set_queued(true);
    let a = rand(&[1000], -1.0, 1.0, 10);
    let ga = dev.upload(&a);
    let r = dev.relu(&ga);
    drop(ga);
    let _churn: Vec<_> = (0..20).map(|i| dev.upload(&rand(&[1000], 0.0, 1.0, 100 + i))).collect();
    assert_eq!(bits(&dev.download(&r)), bits(&a.map(|v| v.max(0.0))));
}

#[test]
#[should_panic(expected = "different Device")]
fn tensors_from_two_devices_dont_mix() {
    let (Ok(d1), Ok(d2)) = (Device::new(), Device::new()) else {
        panic!("different Device (no GPU: skipping)")
    };
    let a = d1.upload(&Tensor::ones(&[3]));
    let b = d2.upload(&Tensor::ones(&[3]));
    d1.add(&a, &b);
}
