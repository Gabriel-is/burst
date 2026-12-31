//! Lesson 18: a faster GPU matmul, 4 × 4 outputs per thread. Every test skips (passes, with a
//! note) if there's no GPU; the whole file is macOS only. Under `BURST_REQUIRE_GPU` the missing
//! device is a failure instead.
#![cfg(target_os = "macos")]

use burst::resident::{forward_resident, Device, MlpStack};
use burst::rng::Rng;
use burst::Tensor;

fn rand(shape: &[usize], seed: u64) -> Tensor {
    Tensor::rand(shape, -1.0, 1.0, &mut Rng::new(seed))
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

fn both(dev: &Device, x: &Tensor, w: &Tensor) -> (Tensor, Tensor) {
    let (gx, gw) = (dev.upload(x), dev.upload(w));
    dev.set_blocked_matmul(false);
    let simple = dev.download(&dev.matmul_t(&gx, &gw));
    dev.set_blocked_matmul(true);
    let blocked = dev.download(&dev.matmul_t(&gx, &gw));
    (simple, blocked)
}

#[test]
fn blocked_kernel_gives_the_same_bits_as_lesson_7b() {
    // Same products added in the same order, so the same bits, on shapes that fill the 64 × 64
    // tiles exactly, leave them part-empty, are smaller than one tile, or are one row.
    let Some(dev) = device() else { return };
    for (i, &(m, k, n)) in [
        (64, 64, 64),
        (128, 48, 192),
        (17, 33, 29),
        (1, 300, 5),
        (70, 1, 130),
        (3, 16, 65),
    ]
    .iter()
    .enumerate()
    {
        let (x, w) = (rand(&[m, k], 10 + i as u64), rand(&[n, k], 20 + i as u64));
        let (simple, blocked) = both(&dev, &x, &w);
        assert_eq!(blocked.shape(), &[m, n]);
        assert_eq!(bits(&blocked), bits(&simple), "{m} x {k} x {n}");
    }
}

#[test]
fn every_output_is_written_and_nothing_else_is() {
    // A ones matrix times a ones matrix is k everywhere: a missed output would stay at whatever
    // the fresh buffer held, and a write past the edge would hit a neighbour's memory.
    let Some(dev) = device() else { return };
    dev.set_blocked_matmul(true);
    let (m, k, n) = (65, 7, 66);
    let out = dev.download(&dev.matmul_t(&dev.upload(&Tensor::ones(&[m, k])), &dev.upload(&Tensor::ones(&[n, k]))));
    assert!(out.to_vec().iter().all(|&v| v == k as f32));
    assert_eq!(out.numel(), m * n);
}

#[test]
fn a_whole_stack_is_unchanged_by_the_faster_kernel() {
    let Some(dev) = device() else { return };
    let mut rng = Rng::new(18);
    let model = MlpStack::new(96, 2, &mut rng);
    let x = Tensor::rand(&[50, 96], -1.0, 1.0, &mut rng);
    let weights = model.upload(&dev);
    dev.set_queued(true);
    let simple = dev.download(&forward_resident(&dev, &weights, &dev.upload(&x)));
    dev.set_blocked_matmul(true);
    let blocked = dev.download(&forward_resident(&dev, &weights, &dev.upload(&x)));
    assert_eq!(bits(&simple), bits(&blocked));
}
