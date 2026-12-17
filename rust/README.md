# burst

PyTorch rebuilt from scratch in Rust, one piece at a time. It has two jobs:
1. Learn what PyTorch is, how it works and where its edges are by building each part.
2. Become a research tool for Mathlab, Lifelab and Starlab where PyTorch gets in the way.

No outside libraries: the point is to write every piece yourself.

```
cargo test                    # all the checks
cargo run --example xor       # lesson 3: a tiny network learns XOR
cargo run --release --example spiral   # lesson 4: a real training loop on tensors
```

## Lessons

| # | Lesson | File | Status |
|---|---|---|---|
| 1 | The tensor: storage, shape, strides, views | `src/tensor.rs` | done |
| 2 | Broadcasting and element-wise math | `src/tensor.rs` | done |
| 3 | Autograd on single numbers, plus a tiny net that learns XOR | `src/scalar.rs` | done |
| 4 | Autograd on tensors, layers, optimizers (SGD, AdamW) | `src/autograd.rs`, `src/nn.rs`, `src/optim.rs` | done |
| 5 | Is it right? Gradient checks four ways (PyTorch comparison still to come) | `tests/lesson5.rs` | done |
| 6 | A small transformer, then the `../grok.py` experiment: does it find clock arithmetic too? | | |
| 7 | Speed: a fast matmul, then a Metal GPU kernel | | |

### Lesson 1: a tensor is a flat list plus a rule for reading it
A tensor isn't a grid of numbers. It's **one flat buffer** plus a **shape** and **strides**.
The stride for a dimension says how far to jump in the buffer to take one step along it.
A 2 × 3 grid stored row by row has strides [3, 1]: down a row is 3 places, across a column is 1.

**Transposing just swaps the strides** ([3, 1] becomes [1, 3]). No number moves, so it's instant.
That has consequences, and each one is a test in `src/tensor.rs`:
- **The transpose is a view.** Write into it and the original changes too: same buffer.
- **It's no longer "contiguous".** Reading it in order now hops around the buffer.
  `view()` refuses it, exactly like PyTorch's famous error; `reshape()` silently copies instead.
  So whether `reshape` gives you a copy or a view depends on the input. That's a real PyTorch gotcha.
- **Slicing (`narrow`) just moves the starting point** (the offset) and shrinks one size.

### Lesson 2: broadcasting is a stride of 0
Adding a row [10, 20, 30] to every row of a 2 × 3 grid copies nothing. The row is viewed with
shape [2, 3] and strides **[0, 1]**. A stride of 0 means "step down a row and stay in place",
so every row reads the same three numbers. That's all broadcasting is.
- An outer product falls out for free: [3, 1] × [1, 4] gives [3, 4].
- **Edge:** you can't write into a broadcast view, because one stored number stands for many
  elements. PyTorch refuses this too.

### Lesson 3: autograd is the chain rule, run backwards over a recorded graph
Every `Value` remembers which operation made it, and from what. `backward()` walks that record
from the answer back to the inputs. At each step it multiplies by the local slope (the chain rule).
Where a value was used twice, it adds up both contributions.
- Each slope rule is checked against the definition of a derivative: nudge the input a tiny bit,
  see how much the output moves. They agree to 6 decimal places.
- **Edge (same as PyTorch):** gradients add up across `backward()` calls. Forget `zero_grad()`
  and they keep growing.
- A 17-parameter network learns XOR in about 200 steps (`cargo run --example xor`).

### Lesson 4: autograd on tensors, layers and optimizers
The same chain rule as lesson 3, but each step now handles a whole tensor. Every operation
stores a small backward function (PyTorch calls it `grad_fn`). Matrix multiply's backward is
just two more matrix multiplies. Four edges show up, each with a test in `src/autograd.rs`:
- **Broadcasting has to be undone.** A bias of 3 numbers is added to every row of a batch, so
  its gradient arrives as a whole batch and must be added back down to 3 numbers. Forget that
  and the shapes are wrong; get the sum wrong and the bias trains at the wrong speed.
- **Saved numbers can change behind autograd's back.** Multiply keeps its inputs for the
  backward pass. Write into one before calling `backward()` and the gradient would be silently
  wrong. burst catches it the way PyTorch does: every buffer counts its writes (a "version"),
  and backward checks the count hasn't moved. It even gives PyTorch's error message.
- **Cross-entropy is one fused op, not exp + sum + log.** e^x overflows past about 89 in f32,
  so a written-out softmax returns NaN for big logits. The fused version subtracts each row's
  largest value first (the "log-sum-exp trick"), and its gradient is simply
  (predicted probabilities − the one-hot answer) / batch size.
- **Gradient checks in f32 only go so far.** Nudging an input and watching the output agrees
  with backward to about 1e-5, not 1e-12. PyTorch's `gradcheck` demands float64 for this reason.
  A planted 1% error in matmul's backward is caught, so the check has teeth.

Layers (`src/nn.rs`) are just parameters plus a forward function. `Linear` uses PyTorch's
layout ([out, in] weights) and PyTorch's default starting values.
Optimizers (`src/optim.rs`) turn gradients into changes:
- **SGD with momentum** keeps a running average of past gradients, so steps stop zig-zagging.
- **AdamW** gives each number its own step size from running averages of its gradient and
  squared gradient, so its very first step is exactly the learning rate whatever the
  gradient's size. The "W" is weight decay done separately: every weight shrinks a little each
  step, gradient or not.

The spiral example (`cargo run --release --example spiral`) shows it end to end. A 1,251-parameter
network separates three interleaved spirals, from 39% to 99.3% accuracy, in 501 steps and about
0.3 seconds. The starting loss is 1.098, which is ln 3: pure guessing among 3 classes, as it should be.
Training is bit-for-bit repeatable: same seed, same final loss to the last bit (tested).

### Lesson 5: is it actually right?
PyTorch isn't on the Mini yet, so lesson 5 checks burst four independent ways. Each can miss
things the others catch:
1. **Answers worked out on paper**: cross-entropy of a blank guess (ln 3), matmul gradients,
   two AdamW steps (1 → 0.899 → 0.798101).
2. **Two engines agree.** Lesson 3's engine (one number at a time, 64-bit, itself checked
   against nudging) and lesson 4's engine (tensors, 32-bit) compute the same network's gradients.
   Different code, same answers to 4 decimal places.
3. **Fuzzing**: 300 random shapes, broadcasts and transposed views, each checked by nudging.
   Shape bugs hide in the cases nobody writes by hand.
4. **Numerics**: where 32-bit floats themselves go wrong. Past 16,777,216, adding 1 does
   nothing, and ten 0.1s don't make exactly 1. Adding 16.7 million 0.1s left to right comes out
   **25% too high**. Adding in pairs (what `Tensor::sum` now does, like PyTorch's CPU sum) is
   within 0.0001%. The grouping is also why the same sum differs in its last digits between CPU
   and GPU.

The comparison against real PyTorch (same inputs, compare every number) is still to do, once
PyTorch is installed.

## What it should be good at that PyTorch isn't (later lessons)
- **Mathlab:** exact number types (no float rounding on small operation tables), bit-for-bit
  repeatable runs, and every step of the computation visible, not just the hooks PyTorch offers.
- **Lifelab and Genesis:** thousands of tiny networks evolved without gradients. PyTorch pays a fixed
  cost for every op, so tiny networks are slow there; plain Rust loops are fast.
- **Starlab (Cone):** a small mixture-of-experts model you can step through by hand, with hard
  routing and straight-through gradients, seeded so runs repeat exactly. It's a teaching tool for
  Cone, not a replacement for its PyTorch code.

## Words you'll see
- **storage / buffer**: the one flat list of numbers behind a tensor and all its views.
- **stride**: how many places to jump in the buffer for one step along a dimension.
- **view**: a new tensor that shares the same buffer (no copy).
- **contiguous**: the elements sit in the buffer in reading order, with no gaps.
- **leaf**: a number you made directly (an input or a weight), not computed from others.
- **gradient**: how much the output moves when you nudge this number. Training moves numbers against it.
- **constant / parameter**: constants (data, answers) never get gradients; parameters do, and
  only operations that touch a parameter get recorded in the graph.
- **logits**: a network's raw scores per class, before softmax turns them into probabilities.
- **cross-entropy**: the loss for classification: minus the log of the probability given to the right answer.

License: AGPL-3.0-or-later (see `LICENSE`).
