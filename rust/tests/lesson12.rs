//! Lesson 12: low precision. bf16 and fp16 emulated in software, checked by hand and by brute
//! force, then the two places they break training.

use burst::precision::{
    bf16_to_f32, f32_to_bf16, f32_to_fp16, fp16_to_f32, round_to, spiral_amp_run, spiral_storage_run, Format, Scaling,
    Storage,
};
use burst::rng::Rng;
use burst::{Tensor, Var};

fn p2(e: i32) -> f32 {
    2f32.powi(e)
}

#[test]
fn bf16_by_hand() {
    // bf16 keeps 7 mantissa bits, so just above 1 the step is 2^-7.
    assert_eq!(f32_to_bf16(1.0), 0x3F80);
    assert_eq!(f32_to_bf16(-1.0), 0xBF80);
    assert_eq!(Format::Bf16.round(1.0 + p2(-8)), 1.0); // exact tie: 1.0 has the even last bit
    assert_eq!(Format::Bf16.round(1.0 + 3.0 * p2(-8)), 1.0 + p2(-6)); // tie between odd 1+2^-7 and even 1+2^-6
    assert_eq!(Format::Bf16.round(1.0 + p2(-8) + p2(-16)), 1.0 + p2(-7)); // just past the tie: up
    assert_eq!(Format::Bf16.round(1.0 + p2(-7)), 1.0 + p2(-7)); // representable: unchanged
    assert_eq!(f32_to_bf16(0.1), 0x3DCD); // 0x3DCC_CCCD: the dropped half 0xCCCD is past halfway
    assert_eq!(bf16_to_f32(0x7F7F), (2.0 - p2(-7)) * p2(127)); // largest bf16, about 3.39e38
    assert_eq!(Format::Bf16.round(f32::MAX), f32::INFINITY); // f32's max is past bf16's last halfway point
    assert_eq!(Format::Bf16.round(1e-38), bf16_to_f32(f32_to_bf16(1e-38))); // same range as f32: no underflow
    assert!(Format::Bf16.round(1e-38) > 0.0);
    assert!(bf16_to_f32(f32_to_bf16(f32::NAN)).is_nan());
    assert_eq!(Format::Bf16.round(f32::NEG_INFINITY), f32::NEG_INFINITY);
}

#[test]
fn fp16_by_hand() {
    assert_eq!(f32_to_fp16(1.0), 0x3C00);
    assert_eq!(f32_to_fp16(-2.0), 0xC000);
    assert_eq!(f32_to_fp16(1.0 / 3.0), 0x3555);
    assert_eq!(f32_to_fp16(0.1), 0x2E66);
    // Ties to even at 1, where the step is 2^-10.
    assert_eq!(Format::Fp16.round(1.0 + p2(-11)), 1.0);
    assert_eq!(Format::Fp16.round(1.0 + 3.0 * p2(-11)), 1.0 + p2(-9));
    // The top: 65504 is the largest; the step there is 32, so 65520 is the tie with "infinity".
    assert_eq!(f32_to_fp16(65504.0), 0x7BFF);
    assert_eq!(fp16_to_f32(0x7BFF), 65504.0);
    assert_eq!(Format::Fp16.round(65519.0), 65504.0);
    assert_eq!(Format::Fp16.round(65520.0), f32::INFINITY); // tie, and 0x7BFF is odd: up, to infinity
    assert_eq!(Format::Fp16.round(-1e6), f32::NEG_INFINITY);
    // The bottom: normals stop at 2^-14, subnormals go down in steps of 2^-24.
    assert_eq!(f32_to_fp16(p2(-14)), 0x0400);
    assert_eq!(f32_to_fp16(p2(-24)), 0x0001); // the smallest subnormal, about 6e-8
    assert_eq!(fp16_to_f32(0x0001), p2(-24));
    assert_eq!(f32_to_fp16(p2(-25)), 0x0000); // tie between 0 and 2^-24: 0 is even
    assert_eq!(f32_to_fp16(p2(-25) * (1.0 + p2(-10))), 0x0001); // just past it: up
    assert_eq!(f32_to_fp16(3.0 * p2(-25)), 0x0002); // tie between 1 (odd) and 2 (even) units
    assert_eq!(f32_to_fp16(p2(-14) - p2(-25)), 0x0400); // tie between the largest subnormal and the smallest normal
    assert_eq!(f32_to_fp16(1e-8), 0x0000); // a typical tiny gradient: gone
    assert_eq!(f32_to_fp16(-1e-8), 0x8000); // minus zero
    assert_eq!(f32_to_fp16(f32::INFINITY), 0x7C00);
    assert!(fp16_to_f32(f32_to_fp16(f32::NAN)).is_nan());
}

#[test]
fn every_16_bit_pattern_survives_the_round_trip() {
    for h in 0..=u16::MAX {
        let (b, f) = (bf16_to_f32(h), fp16_to_f32(h));
        if !b.is_nan() {
            assert_eq!(f32_to_bf16(b), h, "bf16 {h:#06x}");
        }
        if !f.is_nan() {
            assert_eq!(f32_to_fp16(f), h, "fp16 {h:#06x}");
        }
    }
}

/// The nearest of all finite values (sorted, as f64) to x, ties to the even bit pattern.
fn brute_nearest(x: f32, table: &[(f64, u16)], overflow_at: f64) -> f32 {
    let (ax, neg) = ((x as f64).abs(), x < 0.0);
    if ax >= overflow_at {
        return if neg { f32::NEG_INFINITY } else { f32::INFINITY };
    }
    let i = table.partition_point(|&(v, _)| v < ax);
    let lo = table[i.saturating_sub(1)];
    let hi = table[i.min(table.len() - 1)];
    let pick = if (ax - lo.0).abs() < (hi.0 - ax).abs() {
        lo
    } else if (ax - lo.0).abs() > (hi.0 - ax).abs() {
        hi
    } else if lo.1 & 1 == 0 {
        lo
    } else {
        hi
    };
    if neg {
        -(pick.0 as f32)
    } else {
        pick.0 as f32
    }
}

#[test]
fn rounding_matches_a_brute_force_nearest_search() {
    // All non-negative finite values of each format, then 200,000 random f32s (random bit
    // patterns, so every exponent is covered) rounded both ways.
    let fp16: Vec<(f64, u16)> = (0..0x7C00u16).map(|h| (fp16_to_f32(h) as f64, h)).collect();
    let bf16: Vec<(f64, u16)> = (0..0x7F80u16).map(|h| (bf16_to_f32(h) as f64, h)).collect();
    // Past the largest value, halfway to the next power of 2 rounds to infinity.
    let fp16_over = 65504.0 + 16.0;
    let bf16_over = bf16_to_f32(0x7F7F) as f64 + 2f64.powi(127 - 8);
    let mut rng = Rng::new(1);
    for i in 0..200_000 {
        let x = if i % 2 == 0 {
            f32::from_bits(rng.next_u64() as u32)
        } else {
            // Concentrate half on fp16's range, where its subnormals and overflow live.
            let e = (rng.next_u64() % 44) as i32 - 27;
            (rng.uniform() as f32 + 1.0) * p2(e) * if rng.next_u64().is_multiple_of(2) { 1.0 } else { -1.0 }
        };
        if x.is_nan() {
            continue;
        }
        let (want16, wantb) = (brute_nearest(x, &fp16, fp16_over), brute_nearest(x, &bf16, bf16_over));
        assert_eq!(
            Format::Fp16.round(x).to_bits() & 0x7FFF_FFFF,
            want16.to_bits() & 0x7FFF_FFFF,
            "fp16 of {x:e}"
        );
        assert_eq!(
            Format::Bf16.round(x).to_bits() & 0x7FFF_FFFF,
            wantb.to_bits() & 0x7FFF_FFFF,
            "bf16 of {x:e}"
        );
    }
}

#[test]
fn cast_rounds_forward_and_rounds_the_gradient_backward() {
    let x = Var::param(Tensor::from_vec(vec![1.0 + p2(-12), 3.0], &[2]));
    let k = Var::constant(Tensor::from_vec(vec![1e-8, 1.0 + p2(-12)], &[2]));
    let y = x.cast(Format::Fp16);
    assert_eq!(y.value().to_vec(), vec![1.0, 3.0]);
    (&y * &k).sum().backward();
    // The gradients arriving at the cast are k: 1e-8 underflows to 0, 1 + 2^-12 rounds to 1.
    assert_eq!(x.grad().unwrap().to_vec(), vec![0.0, 1.0]);
    assert_eq!(
        round_to(&Tensor::from_vec(vec![0.1], &[1]), Format::Bf16).to_vec(),
        vec![bf16_to_f32(0x3DCD)]
    );
}

#[test]
fn bf16_weights_lose_small_updates_and_a_master_copy_keeps_them() {
    let f32_run = spiral_storage_run(Storage::F32, 1e-3, 1000, 42);
    let bf16 = spiral_storage_run(Storage::Bf16, 1e-3, 1000, 42);
    let master = spiral_storage_run(Storage::Bf16Master, 1e-3, 1000, 42);
    assert!(
        bf16.vanished > 0.8,
        "only {:.1}% of updates vanished",
        100.0 * bf16.vanished
    );
    assert_eq!(master.vanished, 0.0);
    assert!(
        bf16.loss > 2.0 * master.loss,
        "bf16 {} vs master {}",
        bf16.loss,
        master.loss
    );
    assert!(
        (master.loss - f32_run.loss).abs() < 0.1 * f32_run.loss,
        "master {} vs f32 {}",
        master.loss,
        f32_run.loss
    );
}

#[test]
fn fp16_gradients_underflow_and_loss_scaling_rescues_them() {
    // A loss weight of 3e-6 gives these 300 points the per-point gradients of a 100-million-point batch.
    let plain = spiral_amp_run(true, Scaling::None, 3e-6, 1e-2, 300, 42);
    let scaled = spiral_amp_run(true, Scaling::Dynamic { growth_interval: 200 }, 3e-6, 1e-2, 300, 42);
    let f32_run = spiral_amp_run(false, Scaling::None, 3e-6, 1e-2, 300, 42);
    assert_eq!(plain.flushed, 1.0, "every gradient should have underflowed");
    assert!(plain.accuracy < 0.5, "it learned anyway: {}", plain.accuracy);
    assert!(
        scaled.flushed < 0.1 && scaled.accuracy > 0.95,
        "scaled: {:.3} flushed, {} right",
        scaled.flushed,
        scaled.accuracy
    );
    assert!(f32_run.accuracy > 0.95);
}
