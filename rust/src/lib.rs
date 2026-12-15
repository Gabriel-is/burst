//! burst: a small PyTorch-style library built from scratch.
//!
//! Lessons so far:
//! - [`tensor`]: lessons 1-2, the tensor (storage, shape, strides, views, broadcasting).
//! - [`scalar`]: lesson 3, autograd on single numbers, plus a tiny neural net.
//! - [`autograd`], [`nn`], [`optim`]: lesson 4, autograd on tensors, layers, SGD and AdamW.
//! - [`data`]: small seeded toy datasets.
//! - [`rng`]: a seeded random number generator, so every run is reproducible.

pub mod autograd;
pub mod data;
pub mod nn;
pub mod optim;
pub mod rng;
pub mod scalar;
pub mod tensor;

pub use autograd::Var;
pub use scalar::Value;
pub use tensor::Tensor;
