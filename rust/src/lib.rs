//! burst: a small PyTorch-style library built from scratch.
//!
//! Lessons so far:
//! - [`tensor`]: lessons 1-2, the tensor (storage, shape, strides, views, broadcasting).
//! - [`scalar`]: lesson 3, autograd on single numbers, plus a tiny neural net.
//! - [`rng`]: a seeded random number generator, so every run is reproducible.

pub mod rng;
pub mod scalar;
pub mod tensor;

pub use scalar::Value;
pub use tensor::Tensor;
