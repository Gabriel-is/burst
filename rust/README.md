# burst

PyTorch rebuilt from scratch in Rust, one piece at a time. It has two jobs:
1. Learn what PyTorch is, how it works and where its edges are by building each part.
2. Become a research tool for Mathlab, Lifelab and Starlab where PyTorch gets in the way.

No outside libraries: the point is to write every piece yourself.

```
cargo test                    # all the checks
cargo run --example xor       # train a tiny network and watch the loss fall
```

## Lessons

| # | Lesson | File | Status |
|---|---|---|---|
| 1 | The tensor: storage, shape, strides, views | `src/tensor.rs` | done |
| 2 | Broadcasting and element-wise math | `src/tensor.rs` | done |
| 3 | Autograd on single numbers, plus a tiny net that learns XOR | `src/scalar.rs` | done |
| 4 | Autograd on tensors, layers, optimizers (SGD, AdamW) | | next |
| 5 | Gradient checks against real PyTorch | | |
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

License: AGPL-3.0-or-later (see `LICENSE`).
