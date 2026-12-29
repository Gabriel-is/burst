//! burst: a small PyTorch-style library built from scratch.
//!
//! Lessons so far:
//! - [`tensor`]: lessons 1-2, the tensor (storage, shape, strides, views, broadcasting).
//! - [`scalar`]: lesson 3, autograd on single numbers, plus a tiny neural net.
//! - [`autograd`], [`nn`], [`optim`]: lesson 4, autograd on tensors, layers, SGD and AdamW.
//! - [`grok`]: lesson 6, attention and the grokking experiment from ../grok.py.
//! - [`kernels`]: lesson 7, fast matmul (cache order, register blocking, threads).
//! - [`metal`]: lesson 7b, the same matmul on the Mac GPU through Metal (macOS only).
//! - [`moe`]: lessons 8 and 11, a tiny mixture of experts with hard routing, then top-k routing
//!   and expert capacity (for Starlab / Cone).
//! - [`evolve`]: lesson 9, a population of tiny nets evolved without gradients, run as one batch (for Lifelab).
//! - [`exact`]: lesson 10, exact arithmetic mod a prime, and law checks on operation tables (for Mathlab).
//! - [`precision`]: lesson 12, bf16 and fp16 emulated in software, and where low precision breaks training.
//! - [`device`], [`profile`]: lesson 13, training on the GPU (matmuls only), and where a training
//!   step's time goes.
//! - [`gpt`]: lesson 14, a small GPT: LayerNorm, GELU, the causal mask, pre-norm blocks, and
//!   character-level training with baselines and sampling.
//! - [`regularise`]: lesson 15, dropout (with a train/eval switch), early stopping and GPT-2's
//!   starting values, against lesson 14's overfitting.
//! - [`compare`]: lesson 16, side by side with PyTorch: the same inputs, measured against float64.
//! - [`resident`]: lessons 17 and 18, tensors that stay on the GPU, queueing GPU work instead of
//!   waiting for each op, and a faster matmul kernel (macOS only).
//! - [`gpu_backprop`]: lessons 19 and 20, backward, SGD and AdamW on the GPU too: a whole
//!   training step in one command buffer (macOS only).
//! - [`hooks`]: surgical tweaking — read and change what a model is thinking, mid-forward-pass.
//!   Named taps that cost one thread-local read when nothing is attached.
//! - [`inspect`]: seeing what is going on — tensor stats, histograms, snapshot diffs and a
//!   dependency-free SVG chart. Text first, a static image second, no web app.
//! - [`determinism`]: same state in, same bits out. Names every source of non-determinism in
//!   burst, pins what can be pinned, refuses what cannot, and measures the rest
//!   ([`determinism::audit`]).
//! - [`snapshot`]: a model's whole runtime state as bytes you can put back — save, restore and
//!   branch, in a versioned self-describing format that fails loudly rather than quietly.
//! - [`trajectory`]: the sequence of intermediate states, streamed to disk as they happen.
//!   Length-prefixed frames, so a run killed halfway leaves every finished frame readable.
//! - [`trace`]: an appendix, tracing runs in blackbox's flight-recorder format, so its reader
//!   and MCP tools can read them.
//! - [`data`]: small seeded toy datasets.
//! - [`rng`]: a seeded random number generator, so every run is reproducible.

pub mod autograd;
pub mod bench;
pub mod compare;
pub mod data;
pub mod determinism;
pub mod device;
pub mod evolve;
pub mod exact;
pub mod gpt;
#[cfg(target_os = "macos")]
pub mod gpu_backprop;
pub mod grok;
pub mod hooks;
pub mod inspect;
pub mod kernels;
#[cfg(target_os = "macos")]
pub mod metal;
pub mod moe;
pub mod nn;
pub mod optim;
pub mod precision;
pub mod profile;
pub mod regularise;
#[cfg(target_os = "macos")]
pub mod resident;
pub mod rng;
pub mod scalar;
pub mod snapshot;
pub mod tensor;
pub mod trace;
pub mod trajectory;

pub use autograd::Var;
pub use scalar::Value;
pub use tensor::Tensor;
