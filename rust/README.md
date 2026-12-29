# burst

PyTorch rebuilt from scratch in Rust, one piece at a time. It has two jobs:
1. Learn what PyTorch is, how it works and where its edges are by building each part.
2. Become a research tool for Mathlab, Lifelab and Starlab where PyTorch gets in the way.

No outside libraries: the point is to write every piece yourself.

```
cargo test                    # all the checks
cargo run --example xor       # lesson 3: a tiny network learns XOR
cargo run --release --example spiral   # lesson 4: a real training loop on tensors
cargo run --release --example grok     # lesson 6: the grokking experiment (about 40 minutes now; 1.5 hours at first)
cargo run --release --example bench    # lesson 7: lesson 1 loop vs CPU kernel vs Metal GPU
cargo run --release --example moe -- switch 1.0   # lesson 8: experts vs a dense MLP
cargo run --release --example evolve   # lesson 9: evolve XOR, then 4,096 nets one by one vs batched
cargo run --release --example exact    # lesson 10: exact law checks on operation tables
cargo run --release --example moe_capacity   # lesson 11: top-k routing and expert capacity (about 10 s)
cargo run --release --example precision      # lesson 12: bf16 weights and fp16 gradients (about 15 s)
cargo run --release --example gpu_train      # lesson 13: a grokking step, CPU vs GPU, and where the time goes (about 10 s)
cargo run --release --example gpu_train -- 512 4 3   # lesson 13 at width 512 (about 30 s)
cargo run --release --example gpt            # lesson 14: a small GPT on this repo's text (about 3 minutes)
cargo run --release --example gpt -- 1500 gpu   # the same with the matmuls on the GPU (about 2.5 minutes)
cargo run --release --example regularise -- 1500 gpu 10   # lesson 15: 10 ways to fight overfitting, all at once (about 5.5 minutes)
cargo run --release --example vs_pytorch     # lesson 16: burst against PyTorch, both against float64 (instant)
cargo run --release --example resident -- 128 2048   # lesson 17: CPU vs lesson 13 vs GPU-resident, waiting or queued (a few seconds)
cargo run --release --example gpu_matmul   # lesson 18: lesson 7b's GPU kernel vs 4 x 4 per thread (a few seconds)
cargo run --release --example resident_train -- 512 256 4 20   # lesson 19: SGD steps, CPU autograd vs all on the GPU (a few seconds)
cargo run --release --example resident_adam -- 512 256   # lesson 20: AdamW on the CPU vs on the GPU (a few seconds)
cargo run --release --example grok -- 23 0.5 1000 --trace runs   # appendix: the same run, traced (a few seconds)
cargo run --release --example determinism     # determinism: the audit and what the mode costs (instant)
cargo run --release --example benchmarks      # benchmarks: the suite behind BENCHMARKS.md (about a minute)
cargo run --release --example snapshot        # snapshot: resume bit-identically, then branch (a few seconds)
cargo run --release --example hooks           # taps: what they cost, reading, steering (a few seconds)
cargo run --release --example inspect         # stats, histograms, a snapshot diff, an SVG (instant)
cargo run --release --example trajectory      # trajectory: cost, what it records, a killed run
```

## Lessons

| # | Lesson | File | Status |
|---|---|---|---|
| 1 | The tensor: storage, shape, strides, views | `src/tensor.rs` | done |
| 2 | Broadcasting and element-wise math | `src/tensor.rs` | done |
| 3 | Autograd on single numbers, plus a tiny net that learns XOR | `src/scalar.rs` | done |
| 4 | Autograd on tensors, layers, optimizers (SGD, AdamW) | `src/autograd.rs`, `src/nn.rs`, `src/optim.rs` | done |
| 5 | Is it right? Gradient checks four ways (the PyTorch comparison is lesson 16) | `tests/lesson5.rs` | done |
| 6 | Attention, a small transformer, then the `../grok.py` experiment: does it find clock arithmetic too? | `src/grok.rs`, `tests/lesson6.rs` | done: grokked at step 30,000 (79% vs 13% Fourier energy) |
| 7 | Speed: a fast CPU matmul, then the same on the GPU through Metal | `src/kernels.rs`, `src/metal.rs` | done |
| 8 | A tiny mixture of experts, for Starlab / Cone | `src/moe.rs`, `tests/lesson8.rs` | done |
| 9 | Evolution without gradients: a population of tiny nets run as one batch, for Lifelab / Genesis | `src/evolve.rs`, `tests/lesson9.rs` | done |
| 10 | Exact arithmetic mod a prime, and law checks on operation tables, for Mathlab | `src/exact.rs`, `tests/lesson10.rs` | done |
| 11 | MoE at scale's edges: top-2 routing, expert capacity, dropped tokens, for Starlab / Cone | `src/moe.rs`, `tests/lesson11.rs` | done |
| 12 | Low precision: bf16 and fp16 in software, vanishing updates, gradient underflow, loss scaling | `src/precision.rs`, `tests/lesson12.rs` | done |
| 13 | Training on the GPU: every matmul on Metal, a profiler, and where a step's time really goes | `src/device.rs`, `src/profile.rs`, `src/metal.rs`, `tests/lesson13.rs` | done: 1.7x at width 128, 2.6x at width 512 |
| 14 | A small GPT: LayerNorm, GELU, the causal mask, pre-norm blocks, character-level training and sampling | `src/gpt.rs`, `tests/lesson14.rs`, `examples/gpt.rs` | done: 2.62 bits per character held out, against 3.81 for a bigram |
| 15 | Fighting overfitting: dropout with a train/eval switch, early stopping, weight decay, GPT-2's starting values | `src/regularise.rs`, `tests/lesson15.rs`, `examples/regularise.rs` | done: dropout 0.2 takes held-out from 2.62 to 2.42 bits per character |
| 16 | Side by side with PyTorch: the same inputs, every gradient of a whole GPT and 5 optimizer steps, measured against float64 | `src/compare.rs`, `tests/lesson16.rs`, `pytorch/reference.py` | done: agrees to 2e-6; AdamW turns the key biases' rounding noise into steps |
| 17 | Keep it on the GPU: tensors that live in GPU memory, and queueing GPU work instead of waiting for each op | `src/resident.rs`, `tests/lesson17.rs`, `examples/resident.rs` | done: 3x to 7x the CPU, against lesson 13's 0.6x to 1.9x on the same model |
| 18 | A faster GPU matmul: 4 × 4 outputs per thread (register blocking), the same bits as before | `src/resident.rs`, `tests/lesson18.rs`, `examples/gpu_matmul.rs` | done: 2.1x to 2.6x faster kernel from n = 512 up; lesson 17's model 11x the CPU at width 512 |
| 19 | Training on the GPU, start to finish: backward written by hand, an in-place SGD step, one command buffer a step | `src/gpu_backprop.rs`, `tests/lesson19.rs`, `examples/resident_train.rs` | done: 5x to 9x the CPU's autograd, same loss to 6 digits |
| 20 | AdamW on the GPU: the optimizer's running averages kept next to the weights, against AdamW on the CPU | `src/gpu_backprop.rs`, `tests/lesson20.rs`, `examples/resident_adam.rs` | done: CPU AdamW was 45% of a GPU step at width 512; on the GPU, about 4 ms of 17.5 |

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
   nothing (the gap between neighbouring floats is 2 by then), and ten 0.1s come to
   1.0000001192, not 1. Adding 2^24 = 16,777,216 copies of 0.1 left to right gives **1,935,089**
   against a true 1,677,721.6 — **15.3% too high**, because 0.1 is more than half the gap between
   floats up there and so rounds up more often than down. Adding in pairs (what `Tensor::sum`
   does, like PyTorch's CPU sum) gives 1,677,721.8, which is **0.0000089%** out. The grouping is
   also why the same sum differs in its last digits between CPU and GPU.

The comparison against real PyTorch (same inputs, compare every number) is still to do, once
PyTorch is installed.

### Lesson 6: attention and the grokking model
New pieces, each checked by nudging (`tests/lesson6.rs`):
- **Embedding**: a lookup table from token to vector. Its backward adds each gradient back
  into the row it came from, and a row looked up twice gets both.
- **Softmax**, fused and made safe the same way as cross-entropy.
- **Attention**: each token makes a query (what it's looking for), a key (what it has) and a
  value (what it passes on). Its output is an average of the values, weighted by how well its
  query matches each key. Multi-head splits the width so different heads can look for
  different things. It's built from batched matmul, permute, narrow and softmax, all with their
  own backward rules. Test: if every token is identical, attention must return the shared value.
- **The grok.py model**: embed a and b, add a position vector, one attention layer, one MLP,
  predict c. Same sizes, optimizer and settings as the PyTorch version: width 128, 4 heads,
  AdamW lr 1e-3 with weight decay 1.0, half the table shown.
- **Fourier check** (`fourier_energy`): the same measurement as `../interpret.py`. Test: a
  planted circle puts all its energy at the right frequency.

A full run is 40,000 steps. When this lesson was written a step took about 0.12 seconds, so a run
took roughly 1.5 hours on the M6 with the machine otherwise idle. Lesson 13 later cut the step to
about 60 ms on the CPU, so a run should now take about 40 minutes (worked out from the step time,
not timed end to end): `cargo run --release --example grok`. After 100 steps the model had memorised all 4,704 shown
facts but got 0% of the hidden ones (chance is 1%): the memorising phase, as in PyTorch.

**Result: it groks.** Two full runs of 40,000 steps, side by side, about 1.7 hours each with
other jobs on the machine (logs in `grok_lawful.log` and `grok_random.log`, not committed):

| | lawful world, c = (2a + 3b) mod 97 | random world (same table, answers shuffled) |
|---|---|---|
| memorised the shown half | step 500 | step 500 |
| hidden half, step 25,000 | 0.7% | 1.0% |
| hidden half, step 40,000 | **100%** | 1.0% (chance) |
| generalised (hidden ≥ 95%) | step 30,000 | never |
| embedding energy in the top 5 of 48 frequencies | **79%** | 13% (spread evenly: 10%) |

The lawful run sat at 100% shown and 0% hidden for about 27,000 steps, then went from 3% to
100% hidden in 2,500 steps (27,500 to 30,000). The Fourier share climbed slowly the whole time
(14% at step 3,500, 22% at 23,500, 31% at 27,500) and kept climbing after the jump (56% at
30,000, 79% by 35,000). So the circle was being built quietly underneath the memorised
answers before the hidden score moved, and weight decay is what pushed it there.

Compared with PyTorch (lesson 3 in `../`): PyTorch grokked at step 37,500 with 87% of the
energy in the top 5 frequencies, against 13% for the random world. burst grokked at step
30,000 with 79% against 13%. The two use different random numbers (different initial
weights, different split of the table), so the exact step differs, but the story is the same:
memorise early, sit there, jump suddenly, and the jump comes with clock arithmetic in the
embedding. The random world, with no law to find, never jumps. The top frequencies (k = 31, 2,
23, 44, 17) are an arbitrary handful, as in PyTorch: any frequency makes a valid clock.

### Lesson 7: speed
The first version of lesson 6 took **2.5 seconds per step**, so 40,000 steps would have taken
28 hours. Nothing about the math changed; only the order of the work (`src/kernels.rs`):
1. **Walk memory in order.** Loop so the innermost step reads a row, not a column. The CPU
   fetches memory 64 bytes at a time, and in-order loops let the compiler use SIMD (4
   multiply-adds per instruction).
2. **Reuse what's loaded.** Each row of B is used for 4 rows of A while it's in registers.
3. **Use every core**, one block of output rows per thread. Each row is always computed by the
   same code in the same order, so the answer is **bit-for-bit identical** however many threads
   run. Many GPU kernels split the inner sum across threads instead, which is one reason
   PyTorch on a GPU isn't exactly repeatable.

Also, element-wise ops now walk a tensor a row at a time instead of an element at a time, and
`sum_dim` adds whole rows.

Matrix multiply, from `cargo run --release --example bench` (measured with other jobs running):

| size | lesson 1 loop | lesson 7 kernel | speed-up |
|---|---|---|---|
| 128 × 128 | 3.7 GFLOP/s | 2.8 GFLOP/s | 0.8x (too small: starting threads costs more than it saves) |
| 512 × 512 | 1.1 GFLOP/s | 35 GFLOP/s | 31x |
| 1024 × 1024 | 1.1 GFLOP/s | 94 GFLOP/s | 87x |

Both give exactly the same numbers (largest difference 0), because both add in the same order.
The grokking step went from 2.5 s to 0.12 s (20x). (Lesson 13 later got it to about 60 ms.)

**On the GPU (lesson 7b, `src/metal.rs`).** Metal is an Objective-C API, and every Objective-C
call is really a C function call (`objc_msgSend`), so Rust can drive it with no libraries.
The kernel splits the output into 16 × 16 tiles, one group of 256 threads per tile. Each
group copies a tile of A and a tile of B into fast on-chip memory, waits for all its threads,
multiplies, and moves along. Every number fetched from main memory gets used 16 times.

| size | lesson 1 loop | CPU kernel | GPU (Metal) |
|---|---|---|---|
| 128 × 128 | 2.0 GFLOP/s | 16 GFLOP/s | 6.4 GFLOP/s (too small: the setup costs more than the work) |
| 512 × 512 | 1.2 | 74 | 89 |
| 1024 × 1024 | 1.0 | 148 | 298 |
| 2048 × 2048 | too slow | 156 | **605** (about 600x the lesson 1 loop) |

(These include copying the data to the GPU and back, and were measured with the grokking runs
going in the background.) The GPU gives the same answer every run (tested to the bit), but not
the CPU's answer: the largest difference was 0.00003. It uses fused multiply-add, which rounds
once where the CPU rounds twice. So CPU and GPU results need a tolerance to compare, which is
exactly what happens with PyTorch on CPU vs CUDA.

Not done here: tensors don't pick the GPU automatically. Lesson 13 does that for training, and
measures how much of the gain the copying back and forth eats.

### Lesson 8: a tiny mixture of experts (for Starlab / Cone)
Instead of one MLP, keep several small ones ("experts") and a router that sends each token to
just one. Every token pays for one expert, but the model holds all of them. Which expert weights
a token needs loaded is Cone's question; here you can step through it by hand (`src/moe.rs`).
- **Hard routing has no slope.** Picking the top expert is an argmax: nudge the router and the
  choice usually doesn't change, so its gradient is zero. Two fixes, both built:
  - *Switch gating*: scale the chosen expert's output by its router probability. The router
    learns, but the output is scaled, not exactly the expert's.
  - *Straight-through*: forward, the output **is** exactly the chosen expert's (tested to the
    bit). Backward, it pretends the scale was the probability. A deliberate white lie, so a
    gradient check can't be used on it. For a linear loss both fixes give the router the
    identical gradient (tested).
- **Grouped expert matmul**: each expert's tokens are gathered, run through it as one batch,
  and put back in order. An expert with no tokens does no work.
- **Dead experts.** With the usual small load-balancing weight (0.01), one of 4 experts got
  **zero tokens** by step 100 and never came back: no tokens, no gradient, no way back. With
  weight 1.0, all four survive, each takes exactly one of the four clusters (100% routing
  purity), and the mixture beats a dense MLP of the same cost per token (loss 0.035 vs 0.048).
- Every forward pass returns its routes and per-expert counts, i.e. a routing trace of the kind
  Cone feeds into its cache simulations.

### Lesson 9: evolution without gradients (for Lifelab / Genesis)
No backward pass at all (`src/evolve.rs`). Make a **population** of small networks with random
weights. Score each on a task; the score is its **fitness** (here, minus its mean squared error,
so higher is better and perfect is 0). Pick parents, copy them, add noise, repeat:
- **Tournament selection**: pick 4 networks at random; the fittest of them is a parent. Good
  networks win more tournaments, so they get more children.
- **Elitism**: the best 4 are copied into the next generation unchanged, so the best score can
  never get worse (tested).
- **Gaussian mutation**: every weight of every child gets 0.1 × a normal random number added.

A population of 200 tiny 2-4-1 networks (2 inputs, 4 hidden, 1 output) solved XOR to a mean
squared error under 0.001 in **19 generations**, in about 1 millisecond. Same seed, same run, to
the bit (tested).

**Edge: PyTorch pays a fixed cost for every operation.** Before it does any math, each op checks
shapes, picks a kernel and makes a new output tensor. A 2-8-1 network on 4 examples does about
100 multiply-adds, far less than that overhead. So thousands of tiny networks run one at a time
are mostly overhead. The fix is to **stack** the population: layer 1's weights become one
[P, in, hidden] tensor instead of P separate [in, hidden] ones. Then one batched matmul (`bmm`)
runs every network at once: 5 ops for the whole population instead of 5 per network. The
batched answer equals running each network alone **to the bit** (tested, including when the
work is split across threads), because each network's numbers are added in the same order.

From `cargo run --release --example evolve`, 4,096 networks (2-8-1) on the 4 XOR inputs, median
of 31 runs, with the grokking runs going in the background (so the times wobble between runs):

| method | time | |
|---|---|---|
| one network at a time (20,480 tensor ops) | 3.6 to 3.8 ms | 0.9 µs per network |
| one batched call (5 tensor ops) | 1.7 to 2.3 ms | 1.7x to 2.2x faster |
| plain Rust loops, no tensors | 1.2 ms | 2.9x to 3.2x faster |

The gap is smaller than you'd see in PyTorch, and that's a finding too. burst's fixed cost per
op is only about 0.07 to 0.1 µs (mostly a small memory allocation), so here the math
dominates, mostly the 131,072 tanh calls. PyTorch's cost per op is much larger (not measured here: PyTorch isn't
installed on the Mini), so batching matters even more there. Plain loops with no tensors at all
are fastest, which is the point made below about Lifelab.

### Lesson 10: exact arithmetic (for Mathlab)
Mathlab studies **operation tables**: a set {0, ..., n-1} with a table saying what a ⊛ b is.
(A set with such a table is called a **magma**.) Questions like "is it associative?" have exact
yes-or-no answers, so float rounding is not acceptable (`src/exact.rs`).

**Arithmetic mod p.** Keep only the remainder after dividing by a prime p, like a clock with p
hours. Every number stays in 0..p, so nothing rounds. `ModTensor` holds whole numbers mod p with
add, subtract, multiply and matmul. Because p is prime, every number except 0 has an
**inverse** (a number to multiply by to get 1). **Fermat's little theorem** says a^(p-1) ≡ 1
(mod p), so a^(p-2) is a's inverse. With inverses you can divide, so `solve` does Gaussian
elimination exactly: 3x + 5y = 1, 2x + 7y = 4 (mod 97) gives x = 87, y = 45. A random 12 × 12
system mod 97 comes back with exactly the planted answer (tested 20 times).

**Edge: PyTorch's matmul and solve are built for floats.** It has integer tensors but no
arithmetic mod p, and f32 can't hold every whole number past 2^24 = 16,777,216. Measured
(`tests/lesson10.rs`): a 16 × 64 times 64 × 16 matmul of integers below 2^20 (each stored
exactly in f32) got **all 256 entries wrong** in f32, the worst by 6,278,281. The mod-p version
matched a 128-bit exact answer in every entry. In the example, one dot product of 64 pairs of
numbers near a million came out 13,807,264 too high in f32 (361,877,804,679,168 instead of
361,877,790,871,904).

**Law checks.** Each check tries every case and, if the law fails, returns one case that breaks it
(a **counterexample**). The tests then confirm each counterexample really does break the law.
- **Associative**: (a ⊛ b) ⊛ c = a ⊛ (b ⊛ c) for all a, b, c (n³ cases).
- **Commutative**: a ⊛ b = b ⊛ a for all a, b.
- **Identity**: some e with e ⊛ x = x ⊛ e = x for every x (like 0 for +).
- **Inverses**: every a has a b with a ⊛ b = b ⊛ a = e.
- A table with all of these except commutativity is a **group**.

From `cargo run --release --example exact`:

| table | associative | commutative | identity | inverses |
|---|---|---|---|---|
| (2a + 3b) mod 97 (the grokking law) | no: (0⊛0)⊛1 = 3, 0⊛(0⊛1) = 9 | no: 0⊛1 = 3, 1⊛0 = 2 | no | no |
| (2a + 3b) mod 2 | **yes** | no | no | no |
| (a + b) mod 97 | yes | yes | 0 | yes (a group) |
| a · b mod 7 | yes | yes | 1 | no: 0 has none |
| (a - b) mod 5 | no | no | no | no |
| shuffles of 3 things | yes | no: 1⊛2 = 4, 2⊛1 = 3 | yes | yes (a group) |

The grokking law worked through, both checked for every n from 1 to 40:
- a ⊛ b − b ⊛ a = b − a, so it's **commutative only when 2 ≡ 3 (mod n)**, which means n = 1.
- (a ⊛ b) ⊛ c = 4a + 6b + 3c but a ⊛ (b ⊛ c) = 2a + 6b + 9c. These agree for all a, c only
  when n divides 2. So it's **not associative, except mod 1 and mod 2**. Mod 2 it is: 2a + 3b
  is just b there, and "return the right input" is associative. The test caught this; the
  first draft of the claim said "never associative".

### Lesson 11: MoE at scale's edges (for Starlab / Cone)
Lesson 8 sent each token to one expert and let an expert take any number of tokens. Real MoE
layers (GShard, Switch, Mixtral) differ in two ways, both now in `Moe::forward_topk`:
- **Top-k routing.** Each token goes to its k best experts (here k = 2), and its output is a
  weighted mix of theirs. The weights ("gates") are the two router probabilities
  **renormalised** to add up to 1. For k = 1 the gate stays the raw probability, as in Switch:
  renormalising a single number always gives exactly 1, and then the router gets no gradient
  at all (lesson 8's argmax problem again).
- **Expert capacity.** On real hardware every expert runs as a fixed-size block, so each one
  takes at most **C = ceil(capacity_factor · tokens · k / experts)** assignments per batch.
  With 512 tokens, k = 2, 4 experts and factor 1.25, that's 320. The factor is the slack: 1.0
  means "exactly a fair share", so any imbalance overflows.
- **Overflow is dropped.** First choices are placed before second choices, each in token order
  (GShard's order). A slot that doesn't fit contributes **zero**, and the surviving gate is not
  renormalised. Inside a transformer the MoE block sits in a residual connection (x + moe(x)),
  so a fully dropped token still carries x forward unchanged. This toy has no residual, so a
  fully dropped token outputs zero and its whole error shows in the loss. Either way, the
  dropped token never reaches an expert, so it gives the experts **exactly zero gradient**
  (tested to the bit). That is the real cost of dropping: those tokens teach nothing that step.

Tests (`tests/lesson11.rs`): the capacity formula by hand (2.5 rounds up to 3); two rigged
cases, where 4 tokens want expert 0 and 1 wants expert 1, checked slot by slot (top-1 with
factor 1.0 drops 1 of 5; top-2 with factor 0.5 drops 4 of 10); a gradient check through the
top-2 gates with some slots dropped; dropped tokens give exactly zero gradient; and top-1 with
no limit gives **exactly** lesson 8's Switch output, routes and balance loss, to the bit.

**Edge: a gradient check only works away from ties.** Routing is a step function. On two of
the three seeds tried, a nudge of 0.01 flipped some token's second choice, and the check
failed (errors 0.97 and 0.02). The test now first confirms no nudge changes any route.

From `cargo run --release --example moe_capacity` (lesson 8's clustered task: 512 tokens from 4
clusters of sizes 127, 124, 138 and 123, 4 experts, 600 steps, balance weight 1.0, each row the
mean of 5 starting seeds; a dense MLP with the same work per token as k = 1 reaches 0.057):

| k | capacity factor | capacity | loss with the cap: mean (range) | loss, cap removed | dropped at step 0 | dropped, all steps | dropped at the end | tokens fully dropped at the end |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.5 | 64 | 5.80 (5.79 to 5.81) | 0.042 | 65% | 50.2% | 50.0% | 256 |
| 1 | 1.0 | 128 | 0.168 (0.129 to 0.184) | 0.026 | 33% | 3.3% | 1.8% | 9.2 |
| 1 | 1.25 | 160 | 0.025 (0.018 to 0.038) | 0.025 | 24% | 1.3% | 0 | 0 |
| 1 | 2.0 | 256 | 0.030 (0.023 to 0.038) | 0.030 | 5.1% | 0.1% | 0 | 0 |
| 1 | no limit | none | 0.028 (0.023 to 0.035) | 0.028 | 0 | 0 | 0 | 0 |
| 2 | 0.5 | 128 | 1.22 (0.16 to 2.89) | 0.131 | 52% | 50.0% | 50.0% | 55.8 |
| 2 | 1.0 | 256 | 0.016 (0.011 to 0.026) | 0.016 | 13% | 2.8% | 0.9% | 0 |
| 2 | 1.25 | 320 | 0.012 (0.012 to 0.015) | 0.012 | 4.6% | 0.6% | 0 | 0 |
| 2 | 2.0 | 512 | 0.015 (0.011 to 0.026) | 0.015 | 0 | 0 | 0 | 0 |
| 2 | no limit | none | 0.015 (0.011 to 0.026) | 0.015 | 0 | 0 | 0 | 0 |

What it shows:
- **Factor 1.0 isn't enough even with perfect balance.** The clusters aren't equal (138 tokens
  in one, room for 128), so with k = 1 about 9 tokens are dropped every step however well the
  router learns. Dropping 1.8% of assignments made the loss **6 times worse** (0.168 against
  0.025), because each dropped token outputs zero. Factor 1.25 removed the drops by the end,
  which is why a little slack is the usual choice (the Switch paper tried 1.0, 1.25 and 2.0).
- **Factor 0.5 drops half by construction.** There's room for only half the assignments, so 50%
  go whatever the router does. With k = 1 the experts still learned their clusters from the
  half they saw: remove the cap afterwards and the loss is 0.042. With k = 2 the room is
  exactly one slot per token, so second choices are almost all lost. How many tokens lose
  both slots depends on where the first choices land: 10 on three seeds (loss 0.16 to 0.17),
  120 and 129 on the other two (loss 2.7 and 2.9). Hence the huge range.
- **The router starts unbalanced**: 13% to 65% of assignments dropped at step 0. The balance
  loss evens it out within the first part of training (the mean over all steps is far lower).
- **Top-2 roughly halves the loss** (0.012 to 0.016 against 0.025 to 0.030) for twice the
  expert work per token. Past factor 1.25 the loss matches "no limit" to within seed noise.
  For k = 2 with 4 experts, factor 2.0 gives a capacity of 512 = every token, so it can never
  drop: those two rows are identical.
- Runtime about 10 s for all 50 runs (shared machine, so times wobble).

### Lesson 12: low precision
A float is three fields of bits: a sign, an **exponent** (which power of 2) and a **mantissa**
(the digits after the leading 1). Fewer mantissa bits means coarser steps between neighbouring
numbers. Fewer exponent bits means a smaller range before numbers overflow to infinity or
underflow to 0. Big models train in 16-bit formats to halve memory and run faster:

| format | exponent bits | mantissa bits | largest | smallest normal | step just above 1 |
|---|---|---|---|---|---|
| f32 | 8 | 23 | 3.4e38 | 1.2e-38 | 2^-23 |
| bf16 | 8 | 7 | 3.4e38 | 1.2e-38 | 2^-7 = 0.0078 |
| fp16 | 5 | 10 | 65,504 | 6.1e-5 | 2^-10 = 0.00098 |

bf16 is f32 with the bottom 16 bits cut off: the same range, little precision. fp16 has more
precision but a tiny range. Below its smallest normal number come **subnormals**: the exponent
is stuck at its minimum, the leading 1 becomes a 0, and precision fades out in steps of 2^-24
(about 6e-8). Anything under half of that becomes 0.

Rounding is **round to nearest, ties to even**: take the closer neighbour, and on an exact tie
take the one whose last bit is 0 (always rounding ties up would bias long sums upward).

**The cheap way.** burst has no 16-bit tensors. Numbers stay f32, but get rounded to exactly
what the format can hold at the points where a real run would store them (`src/precision.rs`):
`round_to(tensor, format)` after each optimizer step, and `Var::cast(format)`, which rounds the
values going forward and the gradient coming back (the gradient of an fp16 tensor is fp16
too, like `.half()` in PyTorch). What this doesn't emulate: the arithmetic inside a matmul is
still f32 (tensor cores also add up in f32), and nothing gets faster.

Tests (`tests/lesson12.rs`), all worked out by hand:
- bf16: 1 + 2^-8 is an exact tie and rounds to 1.0 (even); 1 + 3·2^-8 rounds up to 1 + 2^-6;
  0.1 becomes 0x3DCD; f32's largest number rounds to infinity in bf16.
- fp16: the largest is 65,504; 65,519 rounds down to it, but 65,520 is a tie and rounds to
  infinity; the smallest subnormal is 2^-24; 2^-25 is a tie and rounds to 0; 3·2^-25 rounds to
  2·2^-24; a gradient of 1e-8 becomes 0.
- All 65,536 bit patterns of each format survive the trip to f32 and back.
- 200,000 random numbers rounded both ways match a brute-force search for the nearest value.
  A planted bug (rounding ties up instead of to even) fails this test.

**Edge 1: bf16 weights can't take small steps.** Between 0.25 and 0.5 the step between bf16
numbers is 2^-9 ≈ 0.002, so an update smaller than 0.001 rounds straight back to the old weight. AdamW's
steps are about the learning rate in size. From `cargo run --release --example precision`
(lesson 4's spiral net, AdamW):

| learning rate | steps | weights stored in | final loss | accuracy | updates that vanished |
|---|---|---|---|---|---|
| 0.01 | 500 | f32 | 0.015 | 99.3% | 0 |
| 0.01 | 500 | bf16 | 0.018 | 99.3% | 78.6% |
| 0.01 | 500 | bf16 + f32 master copy | 0.015 | 99.3% | 0 |
| 0.001 | 3,000 | f32 | 0.016 | 99.3% | 0 |
| 0.001 | 3,000 | bf16 | **0.225** | 95.0% | 92.5% |
| 0.001 | 3,000 | bf16 + f32 master copy | 0.016 | 99.3% | 0 |
| 0.0001 | 3,000 | f32 | 0.297 | 88.0% | 0 |
| 0.0001 | 3,000 | bf16 | **1.080** | 38.0% | 98.6% |
| 0.0001 | 3,000 | bf16 + f32 master copy | 0.297 | 88.0% | 0 |

At learning rate 0.01, bf16 threw away 79% of the updates and still trained: the ones big
enough to survive did the work. At 0.0001 it threw away 99% and barely moved from guessing
(ln 3 = 1.099). The fix is what PyTorch's mixed precision does: keep an f32 **master copy** of
the weights, apply every update to it, and make the bf16 weights from it each step. Small
updates then pile up in f32 until they're big enough to show. It matched f32 within 2% in every row.

**Edge 2: fp16 gradients underflow.** A loss averaged over a big batch gives each example a
tiny share of the gradient. The spiral has 300 points; multiplying its loss by 3e-4 gives them
the gradients they'd get as 300 of a million tokens. Forward and backward in fp16 (inputs,
weights and outputs of every layer cast), f32 master weights, AdamW at 0.01, 1,000 steps:

| loss weight (as if a batch of) | run | final loss | accuracy | gradient numbers flushed to 0 |
|---|---|---|---|---|
| 1 (300) | f32 | 0.012 | 99.3% | 0 |
| 1 (300) | fp16, no scaling | 0.012 | 99.3% | 7.5% |
| 3e-4 (1 million) | fp16, no scaling | 0.014 | 99.3% | 32.7% |
| 3e-5 (10 million) | fp16, no scaling | 0.083 | 98.0% | 48.6% |
| 3e-6 (100 million) | f32 | 0.017 | 99.3% | 0 |
| 3e-6 (100 million) | fp16, no scaling | **1.098** | 38.3% | **100%** |
| 3e-6 (100 million) | fp16, loss × 1024 | 0.018 | 99.3% | 17.8% |
| 3e-6 (100 million) | fp16, dynamic scaling | 0.017 | 99.3% | 3.5% |

At 3e-6 every gradient number was at most 2^-25 and became 0: the net never learned at all (loss
ln 3, a pure guess). **Loss scaling** fixes it: multiply the loss by a big number S before
backward, so every gradient is S times bigger and clears the bottom of fp16, then divide by S
in f32 before the step. **Dynamic scaling** (PyTorch's `GradScaler`) picks S itself: start at
65,536, halve it and skip the step whenever a gradient overflows to infinity, double it after
200 good steps (PyTorch waits 2,000). It climbed to 2^21 here and matched f32. At weight 1 it
overflowed once and settled at 2^19.

Two things this showed that weren't expected:
- **Classification shrugs off a lot of underflow.** With 33% of gradient numbers flushed, the
  loss only went from 0.012 to 0.014. The numbers that vanish belong to examples that are
  already right; the wrong ones have big gradients that survive. It only broke once nearly
  everything was gone.
- **f32 suffers at tiny gradients too**, a little (0.017 against 0.012 at weight 3e-6). That's
  AdamW's eps (1e-8), added to √v to avoid dividing by 0, becoming as big as the gradients
  themselves. Scaled fp16 ends up just as good as f32, not better.

Times: each run here is 0.2 to 1 s on a shared, loaded machine, so they wobble.

### Lesson 13: training on the GPU
Lesson 7b's GPU matmul copies its inputs in and its result out on every call. Lesson 13 puts
it into training and measures what that's worth.

**How it's wired.** Every matmul and batched matmul in burst, forward and backward, now goes
through one function (`src/device.rs`). By default it runs the CPU kernel from lesson 7.
Inside a `use_gpu` scope it runs on the GPU instead:

```rust
let _gpu = burst::device::use_gpu(0)?;   // matmuls of at least 0 multiply-adds: all of them
burst::device::set_buffer_pool(true);    // step 3 below
// ... train as usual; nothing else changes ...
```

The choice is **per thread**, so a test that turns the GPU on can't change the answer of a CPU
test running next to it. With no GPU (or off macOS), `use_gpu` returns the reason and the
caller stays on the CPU; the lesson 13 tests then skip. Only matmuls move. Element-wise ops,
softmax, the optimizer and autograd itself stay on the CPU, so every op's output is still a
plain Rust `Vec` and every result has the same shape as before. The Metal kernel became
batched (one dispatch does a whole `bmm`, the third grid dimension picks the matrix).

**A profiler** (`src/profile.rs`), so the step's time can be split up honestly:
- Forward: every op ends by recording itself in the graph. The time since the previous op
  recorded itself is charged to this one. That's "the time it took to compute my output".
- Backward: each op's backward rule is timed directly, plus adding gradients together, plus the
  rest (sorting the graph, clearing old gradients).
- Op names come free: a backward rule is a Rust closure, and its type name is something like
  `burst::autograd::Var::softmax::{{closure}}`.
- Matmul keeps its own counters: gathering views into order, the CPU kernel, and for the GPU:
  making buffers and copying in, launching and waiting, the kernel itself (Metal's own
  timestamps), and copying out.

**The numbers.** The lesson 6 grokking step (P 97, width 128, 4 heads, all 4,704 shown facts
per step, AdamW): forward, backward and optimizer, 21 matmul calls, 7.8 billion floating-point
operations (GFLOP). Then the same model at width 512 (16 times the matmul work: 120 GFLOP).
`cargo run --release --example gpu_train`. The machine is shared and was busy (load average
about 4 on 12 cores), so single steps wobble by 10-20% and one CPU step at width 512 took 1.3 s
instead of 0.6 s. The modes are run in turns and each figure is the **median** step: 40 steps
per mode at width 128 (5 runs of 8), 12 at width 512 (3 runs of 4).

| mode | width 128 step | vs CPU | width 512 step | vs CPU |
|---|---|---|---|---|
| CPU (lesson 7 kernel, all 12 cores) | 59.5 ms | 1.00x | 604 ms | 1.00x |
| GPU, a new buffer for every input and output (lesson 7b as it was) | 59.6 ms | **1.00x** | 371 ms | 1.63x |
| GPU, buffers kept and reused (a pool) | 45.2 ms | 1.32x | 293 ms | 2.06x |
| GPU, pool, and transposed inputs read in place | 34.6 ms | **1.72x** | 230 ms | **2.62x** |

All four give the same losses to 6 digits (4.464402 CPU vs 4.464404 GPU at width 128).

Where an average step's time goes (ms):

| | CPU, 128 | GPU first try, 128 | GPU best, 128 | CPU, 512 | GPU first try, 512 | GPU best, 512 |
|---|---|---|---|---|---|---|
| gather views (like `x.t()`) into order | 10.9 | 11.2 | 0 | 82.9 | 69.6 | 0 |
| the arithmetic (CPU kernel or GPU kernel) | 33.8 | 14.3 | 12.2 | 527 | 150 | 149 |
| GPU launch and wait, beyond the kernel | | 10.1 | 4.1 | | 28.4 | 8.2 |
| copies in and out (and making buffers) | | 14.2 | 3.7 | | 63.2 | 16.8 |
| **all matmul** | 44.7 | 50.3 | 20.5 | 610 | 313 | 176 |
| everything else | 15.1 | 15.8 | 14.7 | 69 | 57 | 55 |
| **step** | 59.8 | 66.1 | 35.2 | 679 | 370 | 231 |

"Everything else" at width 128 is reshape, permute and narrow 7.9 ms (copying views into
order), element-wise ops 2.8, softmax and cross-entropy 2.0, adding gradients 1.0, AdamW 0.7,
embedding 0.2. Building and walking the graph is under 0.05 ms: autograd's bookkeeping is free
next to the arithmetic.

What this shows:
- **The GPU kernel is fast; the first try still didn't help at width 128.** The kernel ran at
  550-640 GFLOP/s against the CPU's 230 (800 against 230 at width 512), saving 19.5 ms a step.
  Making fresh buffers and copying cost 14.2 ms and waiting for 21 separate launches another
  10.1, so it came out even on the median step and 10% worse on the average.
  `newBufferWithBytes` asks the operating system for fresh memory every call, and new memory has
  to be mapped and zeroed before it's used.
- **Reusing buffers (step 3)** cut the copies from 14.2 ms to 3.7, and the launch-and-wait
  overhead from 10.1 to 4.1, about 0.2 ms per matmul (probably because the GPU no longer has to
  set up new memory before it can start). What's left of the copying is a plain `memcpy` into
  memory the GPU can already see.
- **The biggest copy wasn't the CPU-GPU one.** It was gathering transposed views into order
  before every matmul: 11 ms at width 128, 70-83 ms at width 512. The weight gradient is
  xᵀ · dY, and reading x down its columns jumps a whole row's width at every step (lesson 7's
  cache problem again). The GPU kernel now takes two flags, "a is stored transposed" and "b is
  stored transposed", and just reads with the indices swapped, so the gather disappears. Same
  sums in the same order, so the same bits (tested). The CPU kernel could learn the same trick;
  it hasn't yet, so the CPU column still pays it.
- **Amdahl's law sets the ceiling.** Only the matmul moved. At width 128 the other 15 ms stay
  on the CPU, so even a GPU matmul that took no time at all would give at most 60 / 15 = 4x;
  with this kernel and no overhead, (12 + 15) ms is 2.2x. We got 1.72x. At width 512 the matmul
  is 90% of the CPU step, so the ceiling is higher: 604 / (149 + 55) = 3.0x, and we got 2.62x.
  Bigger models are where GPUs pay; tiny ones are where the fixed costs win.
- **Not done: wrapping Rust memory with `newBufferWithBytesNoCopy`.** Apple chips share one
  memory, so the GPU could read a tensor's own buffer with no copy at all. Metal needs that
  buffer to start on a page boundary (16 KB here) and be a whole number of pages long, and to
  stay alive until the GPU is done; burst's tensors are plain `Vec`s with no such promise. The
  copies it would save are now 3.7 ms of 35 (width 128) and 17 of 231 (width 512): a tenth of
  the step or less. The real next step is bigger: keep tensors on the GPU and run the element-wise ops there too,
  launching many ops per wait instead of one. That's what PyTorch's CUDA tensors do.

**The profiler found a CPU bug too.** Narrow's backward (put the gradient back into a tensor
of zeros) wrote one element at a time through lesson 1's odometer: about 9.5 ms of a 66 ms
step. It now copies a row at a time: 1.6 ms, same numbers. That (plus not copying matmul inputs
that are already in order, a saving inside the noise) is why lesson 6's step is now about 60 ms
on the CPU. Lesson 6 quoted 0.12 s on a busier machine; measured at the start of this lesson,
before either change, it was 69 ms.

**Is it right?** (`tests/lesson13.rs`, each well under a second):
- **GPU training matches CPU training within a tolerance**, not to the bit: the GPU fuses each
  multiply and add into one rounding (FMA), the CPU rounds twice. A small grokking model (P 13,
  width 16) trained 40 steps with every matmul on the GPU: losses agree to 4e-7, and every
  parameter to 1.7e-6, **except one**.
- **The exception, found by that test: the attention key bias drifted by 0.0085**, nearly the
  learning rate. Adding the same number to every score in a softmax row changes nothing, and
  the key bias does exactly that (it adds q · b to every score in a row). So its true gradient
  is exactly 0, and what it gets is rounding noise: 4e-10, against 4e-3 for the query bias and
  2e-2 for the value bias (tested). AdamW divides each gradient by its own typical size, so it
  turns that noise into full steps of about the learning rate in random directions. CPU and GPU
  make different noise, so their key biases wander apart. It changes no output. PyTorch's
  `nn.MultiheadAttention` has the same key bias, with the same exactly-zero gradient.
- **The GPU gives the same bits every run**, and with the buffer pool on or off, and with
  transposes read in place or gathered first.
- **Gradcheck passes with the GPU on**: matmul, matmul of a transpose, bmm, bmm of transposes,
  and a whole attention layer.
- **The choice stays on its thread and goes away with the guard**: another thread, and the same
  thread after `use_gpu`'s guard is dropped, get the CPU's answer to the bit.

### Lesson 14: a small GPT
Lesson 6's transformer read two tokens and gave one answer. A language model reads a stretch of
text and, at **every** position, guesses the next character. Four missing pieces make that work
(`src/gpt.rs`), each one op with its own fused backward rule:
- **LayerNorm**: shift and scale each token's vector so its numbers have mean 0 and spread 1,
  then multiply and add learned numbers (weight starts at 1, bias at 0). Same as PyTorch's
  `nn.LayerNorm`: eps = 1e-5 inside the square root, and the **biased** variance (divide by n,
  not n − 1). The backward is short: with d = gradient × weight, dx = (d − mean(d) − x̂ ·
  mean(d · x̂)) / σ. The two means undo what the normalisation took out.
- **GELU**, the smooth ReLU GPTs use: x · Φ(x), where Φ(x) is the chance a normal random number
  is below x. This is the **exact** form, PyTorch's default `approximate='none'`, as in
  `../gpt.py`. Φ needs erf, which Rust's standard library lacks, so burst has two: a slow one
  from the definition (a series below 2, a continued fraction above, matching libm to 1e-15),
  and a fast one (one exp and a polynomial, Numerical Recipes' `erfcc`) that the slow one
  checks: largest relative error 1.04e-7 (at x = 4.74) on 12,001 points from −6 to 6, inside the
  1.2e-7 it promises. The tanh form
  (`approximate='tanh'`, GPT-2's) is there too. At x = 1 they differ by 1.5e-4, which is how the
  test tells them apart.
- **The causal mask**: a position may only look at itself and earlier positions, or guessing
  the next character would just mean reading it. Scores for later positions become −inf before
  softmax, and e^−inf is exactly 0.
- **Pre-norm blocks**: x + attention(LayerNorm(x)), then x + MLP(LayerNorm(x)), with the MLP
  Linear(w → 4w), GELU, Linear(4w → w). Then a stack of N blocks, a final LayerNorm, and the
  output head. As in `../gpt.py` the head is **untied**: its own Linear layer. "Tied" (GPT-2)
  reuses the token table as the head, saving vocab × width numbers; burst has both.
  Everything starts from PyTorch's default values, like gpt.py.

Tests (`tests/lesson14.rs`, 18 of them, under half a second together):
- LayerNorm on [1, 2, 3, 4] against values worked out by hand (x̂ = ±1.3416354, ±0.4472118).
  Leaving out eps would move the first one by 5.4e-6 and dividing by n − 1 by 0.18; both are
  caught. Hand gradients: with weight 1, the gradient of Σy with respect to x is 0 (x̂ always
  sums to 0). The fused LayerNorm also matches one built from mean, subtract, square and divide,
  forward and every gradient, to 2e-5.
- Gradient checks by nudging: LayerNorm (input, weight and bias), both GELUs, mask + softmax,
  causal attention, a whole block, and every parameter tensor of a whole 2-block GPT, tied and
  untied.
- **The mask, exactly**: change the token at position k, and every output before k stays the
  same **to the bit**, while position k changes. The same check on plain attention fails, so
  it has teeth.
- Unigram and bigram counting by hand; the train/held-out split; tokenizer round trip.
- Sampling: same seed, same text; a different seed, different text; temperature 0 is greedy
  (checked step by step against the top score).
- A 2-block GPT learns "the cat sat on the mat. " in 150 steps and writes it back. Training is
  bit-for-bit repeatable, tied or not.

**The run.** `cargo run --release --example gpt`. The text is this README as it stood at lesson
13 (a frozen copy, `text/burst_readme_lesson13.md`, so the numbers don't move when the README
does) followed by `LICENSE`, the AGPL: 79,857 characters, 101 distinct. The text is cut into
blocks of 1,000 characters and every 10th is held out (7,857 characters), so held-out text
comes from all through the file, not just its end. The model: 4 blocks, width 128, 4 heads, 64
characters of context, 827,493 parameters. Each step trains on 32 random windows of 64
characters with AdamW (lr 1e-3, PyTorch's defaults otherwise). Loss is in **bits per
character**: how many yes/no questions, on average, the model still needs to pin down the next
character. Pure guessing among 101 is log2 101 = 6.66.

Baselines, by counting (exact counts; held-out uses add-k smoothing with the best k of five
tried on the held-out text itself, which flatters them):

| model | train bits/char | held-out bits/char |
|---|---|---|
| unigram (how common each character is) | 4.844 | 4.770 (k = 1) |
| bigram (each character from the one before) | 3.684 | 3.814 (k = 0.1) |
| GPT, step 900 (best held-out) | 1.771 | **2.623** |
| GPT, step 1,500 (the end) | 1.185 | 2.986 |

| step | 0 | 100 | 200 | 300 | 500 | 700 | 900 | 1,100 | 1,300 | 1,500 |
|---|---|---|---|---|---|---|---|---|---|---|
| train | 6.890 | 3.756 | 3.451 | 3.021 | 2.385 | 2.057 | 1.771 | 1.553 | 1.371 | 1.185 |
| held out | 6.893 | 3.845 | 3.605 | 3.245 | 2.829 | 2.663 | **2.623** | 2.655 | 2.787 | 2.986 |

What it shows:
- **It beats the bigram by 1.2 bits per character on held-out text**, so it uses more than the
  last character. It passed the bigram between steps 100 and 200.
- **Then it memorises.** 72,000 training characters is tiny for 827,493 parameters. From step
  900 the training loss keeps falling (1.77 to 1.19) while held-out rises (2.62 to 2.99). The
  model is learning these particular sentences, not English. There is no dropout and no early
  stopping here; either would keep the step-900 model.
- **Samples** (temperature 0.8, seed 0, prompt "The ", after step 1,500):

  > The GPU at width 512 (300).
  >
  > | the mod 2 tokens courts are about the little applicable under your violates are parthent
  > part worth.  This License mate if you hoddit in done.  This License to last the publies to
  > the preferms to infrom free software used on table the GNU Affero General Public License
  > which permants.

  Real words, both sources mixed (a GPU table, then the licence), the licence's double spaces
  after full stops, and made-up words in between. At temperature 0 (always the top choice) it
  falls into the licence's most worn groove: "The GNU Affero General Public License and any
  other provisible precision of the community."
- **Tied head, from PyTorch's default start: a bad idea.** nn.Embedding starts its numbers with
  spread 1, so the tied head's first scores are dot products of 128 such numbers: far too big
  and confident. The first loss was **120 bits per character** (untied: 6.9, near guessing).
  It recovered by step 100 but stayed behind the whole run: held-out 2.847 at step 1,500, still
  falling, against 2.623 for untied. GPT-2 ties its head and starts the table with spread 0.02,
  which avoids this.
- **The GPU helps a little.** Only matmuls move (lesson 13), and at width 128 with 2,048
  tokens per step the element-wise work (LayerNorm, GELU, mask, softmax, adding gradients)
  stays on the CPU. Full runs: 118 ms per step on the CPU, 89 ms with GPU matmuls (1.33x);
  3 minutes against 2.3. A quick 10-step comparison at the start of each run said only 1.08x
  to 1.11x, so the short measurement undersold it. The GPU run gave the same losses to the
  printed 3 decimals and the same sample text.
- Times are on a shared, loaded machine (load average 5 to 7.6 on 12 cores), so expect them to
  wobble.

### Lesson 15: fighting overfitting
Lesson 14's GPT was best on held-out text at step 900 (2.623 bits per character), then got
worse (2.986 at step 1,500) while its training loss kept falling. It was memorising its 72,000
training characters. This lesson tries the standard fixes and measures each one
(`src/regularise.rs`).

**Dropout**, as PyTorch's `nn.Dropout` does it. In training, each number is set to 0 with
chance p, and the numbers that survive are multiplied by 1/(1 − p). That second part is
"inverted" dropout: on average each number is unchanged, so nothing needs rescaling later.
In eval mode (`model.set_training(false)`, PyTorch's `model.eval()`) dropout does nothing at
all: the input comes back as it was, no op is recorded and no random numbers are drawn.
Evaluation and sampling switch to eval mode by themselves and switch back after. The masks come
from a seeded random stream owned by the model, so a run with dropout repeats bit for bit.
p = 1 gives all zeros, as in PyTorch.

Where it goes. `../gpt.py` has no dropout, so the places are nanoGPT's (Karpathy's GPT-2 in
PyTorch), all with the same p:
1. on the token + position vectors, before the first block (`transformer.drop`);
2. on the attention weights, after softmax and before they mix the values (`attn_dropout`), so
   each position sees a random subset of the earlier ones;
3. on attention's output, just before it is added back into the residual stream (`resid_dropout`);
4. on the MLP's output, just before it is added back.

The residual stream itself is never dropped: x + dropout(f(x)), not dropout(x + f(x)).

**Early stopping**: save a copy of every parameter at each new best held-out score
(`Checkpoint`), and put the best one back at the end. The example also reports where a
"patient" stop would have quit: after 3 evaluations (300 steps) without a new best.

**Weight decay**: AdamW multiplies every weight by 1 − lr · wd each step. Lesson 14 used
PyTorch's default, wd 0.01 on every parameter. GPT training usually decays only the matrices
(matmul weights and embedding tables), not biases or LayerNorm's scale and shift;
`AdamW::decay_matrices_only()` does that.

**GPT-2's starting values** (`gpt2_init`, as nanoGPT writes them): every weight and both
embedding tables normal with spread 0.02, biases 0, LayerNorm left at 1 and 0. The two layers
in each block that add into the residual stream (attention's output and the MLP's second
Linear) get 0.02 / √(2 · layers), here 0.0071. Each block adds two things to the stream; adding
2 · layers independent numbers grows the spread by √(2 · layers), and this cancels it.

**The run.** `cargo run --release --example regularise -- 1500 gpu 10`: lesson 14's model,
text, split, seeds and training windows, so the only difference is the setting. Ten settings
train at once, one thread each, every matmul on the GPU. That took 5.4 minutes, against about
2.3 for one run alone in lesson 14: ten at once is about 4x the throughput, because each run's
element-wise work is one CPU thread and ten runs keep ten cores busy. The machine is shared and
was loaded (load average 3 to 15 on 12 cores, 31 for a moment while I timed the CPU), so the
times wobble. Setting A reproduces lesson 14's numbers exactly (2.623 at step 900, 2.986 at
1,500). Held-out bits per character:

| | setting | start | best (step) | step 1,500 | train at 1,500 | gap |
|---|---|---|---|---|---|---|
| A | lesson 14 as it was (decay 0.01 on everything) | 6.893 | 2.623 (900) | 2.986 | 1.185 | 1.80 |
| B | dropout 0.1 | 6.893 | 2.495 (1,500) | 2.495 | 1.739 | 0.76 |
| C | dropout 0.2 | 6.893 | 2.584 (1,500) | 2.584 | 2.052 | 0.53 |
| D | dropout 0.3 | 6.893 | 2.734 (1,500) | 2.734 | 2.314 | 0.42 |
| E | no weight decay | 6.893 | 2.624 (900) | 2.985 | 1.179 | 1.81 |
| F | decay 0.1, matrices only | 6.893 | 2.625 (900) | 2.980 | 1.169 | 1.81 |
| G | decay 1.0, matrices only | 6.893 | 2.608 (1,100) | 2.707 | 1.449 | 1.26 |
| H | GPT-2 init | 6.678 | 2.612 (1,100) | 2.726 | 1.484 | 1.24 |
| I | GPT-2 init, tied head | 6.673 | 2.668 (1,100) | 2.817 | 1.360 | 1.46 |
| J | GPT-2 init, dropout 0.2, decay 0.1 matrices | 6.678 | 2.641 (1,500) | 2.641 | 2.190 | 0.45 |

"Gap" is held-out minus train at the end: how much the model knows about its training text
that doesn't carry over. The dropout runs were still improving at step 1,500, so they ran again
to 3,000 steps (`-- 3000 gpu 4 128 4 BCDJ`, 8.3 minutes; their first 1,500 steps matched the
first run to every printed digit):

| | setting | best (step) | step 3,000 | train at 3,000 | gap |
|---|---|---|---|---|---|
| B | dropout 0.1 | 2.448 (1,900) | 2.528 | 1.196 | 1.33 |
| C | dropout 0.2 | **2.419** (3,000) | 2.419 | 1.568 | 0.85 |
| D | dropout 0.3 | 2.489 (3,000) | 2.489 | 1.854 | 0.64 |
| J | GPT-2 init, dropout 0.2, decay 0.1 matrices | **2.416** (3,000) | 2.416 | 1.648 | 0.77 |

What it shows:
- **Dropout is the fix that works.** 0.1 beats lesson 14's best by 0.13 bits per character by
  step 1,500 and by 0.18 at its own best (2.448, step 1,900), then it too starts to overfit.
  0.2 learns slower but reaches 2.419 at step 3,000, 0.2 bits better than lesson 14, and was
  still falling. 0.3 is slower again (2.489 at 3,000). The more you drop, the slower it learns
  and the later it overfits: the gap at step 1,500 shrinks from 1.80 (none) to 0.76, 0.53 and
  0.42. The cost: about 4% more time per step (325 s against 313 for the whole run).
- **Early stopping is free and keeps lesson 14's best.** It turns A's 2.986 back into 2.623 at
  no cost, and the patient version would have stopped at step 1,200 and saved a fifth of the
  run. It doesn't make the model any better than its best moment, which dropout does. Every
  restored checkpoint re-scored exactly its best number (the example checks this).
- **Weight decay at the usual strengths does nothing here.** None, 0.01 on everything and 0.1
  on matrices only all give 2.62 at step 900 and 2.98 at 1,500, within 0.006 of each other.
  The reason is arithmetic: at lr 1e-3, decay 0.1 shrinks a weight by (1 − 1e-4)^1,500 = 0.86
  over the whole run, while AdamW moves each weight by about lr every step. Only decay 1.0
  (shrinking by 0.22 over the run) shows anything: best 2.608 a little later, and much less
  damage by the end (2.707). It slows the memorising; it doesn't stop it.
- **GPT-2's start helps a bit on its own** (best 2.612 at step 1,100, and 2.726 at the end, not
  2.986), but it is not a regulariser: it overfits too, just later.
- **The tied head is fixed from the start, but still loses.** With spread 0.02 the tied head's
  first loss is 6.673 bits per character, a hair from pure guessing (6.658), not lesson 14's
  120. But tied is still behind untied: 2.668 against 2.612 (both GPT-2 start), and lesson 14's
  tied run with PyTorch's start was 2.847 at step 1,500. One table doing two jobs, reading
  characters in and scoring them out, costs this small model more than the 13,000 numbers it
  saves.
- **The nanoGPT recipe (J) wins by a hair, eventually.** GPT-2 start + dropout 0.2 + decay 0.1
  is slowest early (2.960 at step 900, against 2.820 for C) and reaches 2.416 at step 3,000,
  level with dropout alone (2.419). Within that noise, the dropout did the work.

**Is it right?** (`tests/lesson15.rs`, 11 tests, about 0.02 s together):
- **Dropout keeps the expected value**: on 200,000 numbers for p = 0.1, 0.3, 0.5 and 0.9, the
  sum of the outputs is within 5 spreads of the sum of the inputs (the spread of the sum is
  √(Σx² · p/(1 − p)), worked out in the test), and the share zeroed is within 5 spreads of p.
  A correct dropout fails 5 spreads about once in 1.7 million; forgetting the 1/(1 − p) misses
  by hundreds. Survivors equal x · 1/(1 − p) exactly.
- **Eval mode is exactly the identity**: the same bits, and no op recorded. A whole model with
  dropout 0.5 in eval mode gives the same logits, to the bit, as one with no dropout.
- **Same seed, same mask**; a different seed, a different one; reseeding a model's dropout
  replays its masks. Training with dropout repeats bit for bit, and evaluating between steps
  doesn't use up dropout's random numbers or leave eval mode on.
- **The gradient through dropout is mask · 1/(1 − p) exactly**: 0 where dropped, the incoming
  gradient times 1/(1 − p) where kept, compared bit for bit.
- **Gradcheck with the mask fixed**: dropout itself, and a whole block with dropout in all
  three of its places (reseeded before every nudged run, so each run sees the same masks).
- p = 1 gives zeros and p = 0 changes nothing; a checkpoint brings back the model's held-out
  score to the bit; decaying matrices only leaves every bias and LayerNorm number untouched
  (bit for bit) and shrinks every matrix by exactly 1 − lr · wd; GPT-2's spreads are right
  (0.02, and 0.02/√16 = 0.005 for the residual projections of an 8-layer model, within 6%) with
  zero biases; and the tied head's first loss is within 0.1 nats of pure guessing with GPT-2's
  start (it is 0.06 above, because each position's own input token scores about 1), against
  more than 5 times that with PyTorch's.

### Lesson 16: side by side with PyTorch
Lesson 5 checked burst against itself: finite differences, a second engine, hand-worked
answers. All of that can agree and still differ from PyTorch, if burst made a different choice
somewhere. This lesson runs the same computations in both, from the same inputs, and compares.

**How, with no dependencies.** burst can't call PyTorch. So `pytorch/reference.py` (the only
Python in the crate, needed only to remake the file) ran every case once and wrote every
input, output and gradient to `tests/fixtures/pytorch.txt`, 250 KB of text. The tests read
that file and rebuild each case in burst (`src/compare.rs`). Inputs are written in the fewest
digits that read back to the same float32 and read straight into float32 (not via f64: going
through f64 rounds twice, and twice can land on a different number), so both start from the
very same bits.

**What counts as right.** Each case ran in PyTorch twice: float32, like burst, and float64,
about 16 digits. The float64 run is the truth: its own rounding is about a billion times
smaller than anything measured here. That turns "do they agree?" into the better question
"which one is closer to the truth?". The error is the worst gap in an array divided by the
array's largest value, so a gradient that is nearly 0 can't look huge over a difference
nobody could see.

The cases:
1. **ops**: multiply with broadcasting, tanh, exp, divide, softmax, log, a cube, cross-entropy,
   ReLU, sums along a dimension, a mean.
2. **norm**: LayerNorm with random scale and shift, then exact GELU and tanh GELU.
3. **gpt**: lesson 14's whole model (7 characters, 6 positions, width 8, 2 blocks of 2
   heads), every one of its 30 gradients. Not PyTorch's usual start: LayerNorm at 1 and 0 and
   zero biases would hide mistakes in their gradients, so everything gets random values.
4. **gpt_tied**: the same with the token table reused as the output layer, so its gradient is
   the sum of two paths.
5. **adamw** and **sgd**: 5 steps of `torch.optim.AdamW` (lr 1e-2, decay 0.1) and
   `torch.optim.SGD` (lr 0.1, momentum 0.9) on the gpt case, comparing the 5 losses and every
   parameter at the end.

From `cargo run --release --example vs_pytorch` (instant):

| case | arrays | numbers | burst's worst error | PyTorch float32's worst error | burst vs PyTorch float32 |
|---|---|---|---|---|---|
| ops | 3 | 17 | 2.7e-7 | 1.2e-6 | 1.5e-6 |
| norm | 4 | 57 | 1.7e-7 | 1.8e-7 | 2.2e-7 |
| gpt | 31 | 1,928 | 6.4e-7 | 1.5e-6 | 1.9e-6 |
| gpt_tied | 29 | 1,865 | 5.6e-7 | 7.9e-7 | 1.1e-6 |
| adamw, key biases left out | 31 | 1,916 | 6.9e-7 | 5.8e-7 | 6.2e-7 |
| adamw, key biases only | 2 | 16 | **1.2e-1** | **8.6e-2** | **1.9e-1** |
| sgd, key biases left out | 31 | 1,916 | 1.4e-7 | 1.7e-7 | 1.9e-7 |
| sgd, key biases only | 2 | 16 | 3.3e-8 | 2.2e-8 | 5.5e-8 |

One float32 step at 1 is 1.2e-7, so apart from the two key-bias rows for AdamW, every error
above is a few steps of rounding.

What it shows:
- **burst computes what PyTorch computes.** Every gradient of a whole GPT agrees with
  PyTorch's to within 2e-6, and both are within that of the truth. No different choice was
  hiding anywhere: not in the layout of attention's weights, the LayerNorm variance (divided by
  n, not n − 1), GELU's erf, the cross-entropy mean, AdamW's bias correction or SGD's momentum.
- **burst is a little closer to the truth than PyTorch, on these cases.** Worst errors 2.7e-7
  to 6.4e-7 against PyTorch's 1.8e-7 to 1.5e-6. Some of that is a choice made in lesson 14:
  LayerNorm's mean and variance are added up in f64. PyTorch probably trades a little accuracy
  for speed in places (vectorised float32 maths); this lesson didn't trace where. Part is luck: the
  biggest gap is ops' loss, a total of terms that nearly cancel, where 1 step either way
  counts a lot. Both are well inside float32's noise; neither is wrong.
- **The surprise: AdamW and the key biases.** Leave them out and AdamW agrees to 7e-7. Look at
  them alone and burst, PyTorch float32 and the truth all disagree, by up to 0.19 of their
  size. The reason (lesson 13 met it too): adding a bias to every key adds the same number to
  all of one query's scores, and softmax ignores a shift shared by a whole row. So the true
  gradient of the key biases is exactly 0. PyTorch float64 gets about 1e-17; float32, burst or
  PyTorch, gets about 1e-9, pure rounding noise. **AdamW divides each gradient by its own
  running size**, √v + eps. In float64 the noise is far below eps (1e-8), so the step is about
  0 and the key biases only feel the weight decay. In float32 the noise is close to eps, so
  AdamW blows it up into real steps of up to about lr, in random directions. Over 5 steps the
  key biases travel more than 5 times further in float32 than in float64, in burst and PyTorch
  alike. SGD's step is lr times the gradient, so for SGD noise stays noise (3e-8).
  Harmless here (a shift softmax ignores), but it is a real thing to know: AdamW will happily
  turn rounding noise into motion for any number the loss doesn't actually depend on.
- **One real difference, kept on purpose.** PyTorch's AdamW skips a parameter whose gradient
  is None entirely, weight decay included. burst's still decays it (lesson 4 chose "decoupled"
  decay that doesn't depend on the gradient). It only matters for a parameter the loss never
  touched in a step, like an expert no token was routed to (lesson 8). Now it's written down
  and tested both ways.

**Is it right?** (`tests/lesson16.rs`, 10 tests, about 0.01 s together): every case above
array by array, each within 2e-6 of the truth, and over each case burst's worst error at most
twice PyTorch's worst (array by array that would be too strict: one step against three is
still just rounding). Also: the fixture's float32 numbers read back to the same bits; the key
biases' gradient is below 1e-15 in float64 and 1e-7 in burst, while the query biases next to
them are above 1e-3; AdamW moves the key biases more than 5 times further in float32 (burst and
PyTorch) than in float64, and SGD doesn't move them at all; and the no-gradient difference, both
sides.

To remake the fixture (needs PyTorch; nothing in the crate does):
```
uv venv --python 3.12 /tmp/burst-torch
VIRTUAL_ENV=/tmp/burst-torch uv pip install torch numpy --index-url https://download.pytorch.org/whl/cpu
/tmp/burst-torch/bin/python pytorch/reference.py
```
This one was written with PyTorch 2.16.0 on the CPU, one thread. It is about 620 MB installed,
so delete `/tmp/burst-torch` afterwards.

### Lesson 17: keep it on the GPU
Lesson 13 sent each matmul to the GPU and brought its answer straight back, and did
everything else (bias, GELU, the residual add) on the CPU. That gave 1.7x to 2.6x, and
lesson 13 found why: each GPU call costs a hand-over and a wait, about 0.1 to 0.2 ms however
small the work, and everything left on the CPU caps the speed-up (Amdahl).

This lesson does it the way PyTorch's `.to("cuda")` or `.to("mps")` does (`src/resident.rs`):
- **A `GpuTensor` lives in GPU memory.** Every op on it (`matmul_t`, `add`, `add_rows`,
  `relu`, `gelu_tanh`) runs on the GPU and gives another GpuTensor. Numbers only come back
  when you ask (`download`), like PyTorch's `.cpu()`. Mixing tensors from two devices panics,
  like PyTorch's "Expected all tensors to be on the same device".
- **Queueing.** A GPU op doesn't have to be waited for. With `set_queued(true)` each op is
  written into one Metal "command buffer" (a list of work for the GPU) and the CPU carries on
  at once. Nothing runs until something needs a number: `download` (or `flush`) hands the
  whole list over and waits once. PyTorch on CUDA always works like this: a launch returns
  straight away, and the CPU only waits at `.item()`, `.cpu()`, a print, or
  `torch.cuda.synchronize()`. That's why timing CUDA code without synchronising measures
  only how fast the CPU can queue work.

Two details make queueing safe. A Metal compute encoder runs its kernels one after another
and tracks that a later one reads what an earlier one wrote, so each op sees the last one's
result. And a command buffer holds on to every buffer it uses, so dropping a GpuTensor whose
op hasn't run yet doesn't free memory the GPU still needs (a test does exactly that).

Forward only, no autograd: enough to measure what residency and queueing are worth. The model
is the feed-forward half of a transformer, repeated: x = x + GELU(x W1ᵀ + b1) W2ᵀ + b2, 4
blocks, W1 [4w, w], so 6 kernels a block and 24 a pass. The input is uploaded and the output
downloaded every pass; the weights are uploaded once.

From `cargo run --release --example resident -- <width> <rows>` (Apple M6, 12 cores, shared and
loaded, load average about 4, so times wobble by 10 to 20%; ms a pass, speed-up against the
CPU in brackets):

| width, rows (multiply-adds a pass) | CPU (lesson 7 kernel) | lesson 13: matmuls go and come back | resident, wait after every op | resident, queued |
|---|---|---|---|---|
| 64, 32 (4 million) | 0.78 | 1.28 (0.6x) | 2.63 (0.3x) | **0.26 (3.0x)** |
| 128, 256 (134 million) | 4.84 | 4.80 (1.0x) | 4.90 (1.0x) | **0.96 (5.1x)** |
| 128, 2,048 (1.1 billion) | 35.4 | 32.4 (1.1x) | 8.6 (4.1x) | **4.87 (7.3x)** |
| 512, 256 (2.1 billion) | 40.3 | 20.9 (1.9x) | 9.9 (4.1x) | **6.49 (6.2x)** |

Every GPU answer is within 5e-7 of the CPU's (relative to the largest output).

What it shows:
- **Keeping the numbers on the GPU is the first half.** At width 128 with 2,048 rows, lesson
  13's way is barely faster than the CPU (1.1x): the matmuls got faster, but the bias adds,
  GELU and residual adds over 2,048 × 512 numbers still run on one CPU thread, and every
  matmul's input and output go back and forth. Resident, those run on the GPU too: 4.1x.
- **Not waiting is the second half, and at small sizes it's everything.** Resident but
  waiting after every op, the tiny model is 3 times *slower* than the CPU: 24 waits of about
  0.11 ms each are 2.6 ms, for 4 million multiply-adds the CPU does in 0.8 ms. Queued, the same
  24 kernels go over in one command buffer with one wait: 0.26 ms, 10 times faster than
  waiting and 3 times faster than the CPU. At width 128 and 256 rows the same change is 4.9 ms
  to 0.96.
- **Then the GPU itself is the limit.** At width 512, queued, the CPU spends 6.1 of the 6.5 ms
  waiting for the GPU: the arithmetic is now the cost (about 660 billion floating-point
  operations a second from lesson 7b's simple tiled kernel). Making that kernel faster is
  where the next gain is, not more plumbing.
- **Copies were never the big cost here.** Apple chips share one memory between CPU and GPU,
  so an upload is a memcpy into a buffer the GPU can read, not a trip over a bus. On a PC with
  a separate graphics card the copies cost much more, and keeping tensors resident matters
  even more than it does here.

**Is it right?** (`tests/lesson17.rs`, 9 tests, about 0.06 s together; each skips with a note
if there's no GPU, and the file is macOS only):
- Upload then download gives the same bits; a transposed view goes up in reading order.
- `add`, `add_rows` and `relu` match the CPU bit for bit (one float32 operation per number on
  both), on 1,000 numbers, which isn't a multiple of the 256 threads in a group.
- `gelu_tanh` is within 1e-6 of the CPU's from −10 to 10 (the CPU works in f64, Metal has no
  f64 so the GPU works in float32), and saturates cleanly: GELU(10) is exactly 10.
- `matmul_t` gives the same bits as lesson 13's one-shot GPU call (same kernel, same order of
  sums) on sizes that leave the edge tiles part-empty, and is within 1e-6 of the CPU.
- A whole 3-block stack matches the CPU to within 1e-6; queued and eager give the same bits.
- Queued work waits: after queueing 12 kernels nothing has run (0 command buffers), and the
  download runs them as 1 command buffer with 1 wait, against 12 and 12 when eager.
- Dropping an input before its queued op runs is safe (other buffers made in between too).
- Tensors from two devices don't mix.

### Lesson 18: a faster GPU matmul
With everything resident and queued (lesson 17), the big runs spend nearly all their time
waiting for the GPU's arithmetic. So the next thing to speed up is lesson 7b's kernel itself.

**What holds it back.** Each thread there makes one output number. For every multiply-add
it reads two numbers from threadgroup memory (fast on-chip memory shared by the group), one
from A's tile and one from B's. Reading is the limit, not multiplying.

**The fix: more outputs per thread** (`bmm4` in `src/resident.rs`, `set_blocked_matmul`).
Each thread makes a 4 × 4 block of outputs instead. At each step along k it reads 4 numbers of
A and 4 of B into registers (the thread's own, fastest storage) and does all 16
multiply-adds between them: 8 reads for 16 multiply-adds, against 2 for 1. A group of 16 × 16
threads now covers a 64 × 64 tile of the output. This is "register blocking", the same idea
lesson 7 used on the CPU.

**Same bits.** Each output still adds its k products one at a time, in order, with the same
zero padding past the edges. So the answers are identical to lesson 7b's kernel, bit for bit,
on every size tried, and nothing else in burst changes.

From `cargo run --release --example gpu_matmul` (x · wᵀ, both n × n, w read stored
transposed as a Linear weight is; billion floating-point operations a second, median of
five runs, shared machine; a few seconds):

| n | CPU (lesson 7) | GPU, lesson 7b kernel | GPU, 4 × 4 per thread | speed-up | same bits |
|---|---|---|---|---|---|
| 256 | 101 | 585 | 751 | 1.3x | yes |
| 512 | 202 | 784 | 1,626 | 2.1x | yes |
| 1,024 | 242 | 838 | 2,064 | 2.5x | yes |
| 2,048 | 253 | 852 | 2,252 | 2.6x | yes |
| 4,096 | - | 840 | 2,052 | 2.4x | yes |

And lesson 17's model, queued (`--example resident`, which now has a row for this kernel;
middle of three runs, ms a pass):

| width, rows | lesson 7b kernel | 4 × 4 per thread |
|---|---|---|
| 64, 32 | **0.25** | 0.32 |
| 128, 256 | 0.77 | **0.65** |
| 128, 2,048 | 5.2 | **3.0** |
| 512, 256 | 6.5 | **3.6** |

What it shows:
- **2.1x to 2.6x from changing only who computes what** (on matrices of 512 and up). Same
  arithmetic, same order, same answer; a quarter of the reads per multiply-add. At width 512 lesson 17's model now runs 11 times faster than
  the CPU, against 6 times before.
- **Big tiles need big matrices.** The tiny model got slower (0.25 to 0.32 ms). Its matmuls
  are 32 × 64 times 64 × 256: with 64 × 64 tiles that's 4 groups of threads, too few to keep
  the GPU's cores busy, where 16 × 16 tiles made 32. The same shows at n = 256 above: 16
  groups, and only 1.3x. Libraries like cuBLAS, which PyTorch calls on NVIDIA cards, keep
  many kernels and pick one by the matrix's shape for exactly this reason. burst leaves the choice to you.
- **One thing that didn't help.** Reading B in the order that makes neighbouring threads touch
  neighbouring addresses ("coalescing", which matters a lot on NVIDIA cards) made no
  difference beyond noise here, so it was taken out again.

**Is it right?** (`tests/lesson18.rs`, 3 tests): the 4 × 4 kernel gives exactly lesson 7b's
bits on six shapes (tiles filled exactly, part-empty, smaller than one tile, one row, k = 1);
every output is written and nothing past the edge (ones times ones is k everywhere, on a
65 × 66 result); and a whole queued MLP stack gives the same bits with either kernel.

### Lesson 19: training on the GPU, start to finish
Lessons 17 and 18 made the forward pass fast on the GPU. Training needs backward and the
optimizer step as well, and if those stay on the CPU every activation and gradient has to come
back each step. So here they move too (`src/gpu_backprop.rs`): forward, backward and the SGD
update all run on the GPU, and a whole training step is one command buffer with one wait.

**No general autograd on the GPU.** Lesson 4's tape works on CPU tensors. Instead, backward
through lesson 17's residual MLP stack is written out by hand, the way a library of fused
kernels would. For one block, x' = x + h with u = x W1ᵀ + b1, g = GELU(u), h = g W2ᵀ + b2, and d
the gradient arriving at x':
- dW2 = dᵀ g, db2 = the column totals of d, and dg = d W2;
- du = dg · GELU'(u);
- dW1 = duᵀ x, db1 = the column totals of du;
- dx = d + du W1. The first d is the residual path: x also reaches x' directly.

Every transpose there (dᵀ, duᵀ) is read in place by the matmul kernel, which now takes a
transpose flag for each input (`Device::matmul`). New kernels: the GELU slope, column totals
(one thread per column, adding down the rows in order), the loss gradient 2(out − y)/n, and an
in-place SGD step. Forward keeps u and g for each block, as autograd would. Two blocks make
37 kernels a step; four make 73.

The task: fit the outputs of a random 1-block "teacher" network, mean squared error, plain
SGD at lr 0.2, the same starting weights for every method. From
`cargo run --release --example resident_train -- <width> <rows> <layers> <steps>` (4 blocks; ms a
training step, speed-up against the CPU in brackets; a second run matched within 10%):

| width, rows (steps) | CPU autograd (lesson 4) | lesson 13: CPU autograd, matmuls on the GPU | all on the GPU | all on the GPU, lesson 18 kernel |
|---|---|---|---|---|
| 64, 32 (200) | 2.43 | 3.75 (0.65x) | **0.49 (5.0x)** | 0.66 (3.7x) |
| 128, 256 (100) | 14.4 | 12.2 (1.2x) | 2.22 (6.5x) | **2.01 (7.2x)** |
| 512, 256 (20) | 110 | 68.6 (1.6x) | 21.1 (5.2x) | **12.2 (9.1x)** |

All four reach the same loss to 6 digits (0.003063, 0.031072 and 0.051959).

What it shows:
- **Training gains what inference gained.** 5x to 9x the CPU, against 0.65x to 1.6x for lesson
  13's way on the same model. The CPU's autograd does extra work too (building the tape,
  copying views into order, one thread for all the element-wise maths), which is why even the
  matmul-only GPU path barely helps it.
- **The kernel choice from lesson 18 still depends on size**: the 4 × 4 kernel wins at width
  512 (21.1 to 12.2 ms) and loses on the tiny model (0.49 to 0.66).
- **Writing backward by hand is the price.** It is about 25 lines for this one model, and every
  line was a chance to get a transpose or a sum wrong; the tests below are what make it
  trustworthy. A real library generates these from the forward ops (PyTorch's autograd records
  GPU ops just as lesson 4 records CPU ones). Putting lesson 4's tape over `GpuTensor` would
  be the next step.

**Is it right?** (`tests/lesson19.rs`, 6 tests, about 0.07 s together; each skips if there's
no GPU, and the file is macOS only):
- `matmul` with all four transpose combinations matches the CPU to within 1e-6.
- Column totals match the CPU's `sum_dim(0)` bit for bit (same order, both float32).
- The GELU slope matches lesson 4's autograd to within 5e-6 from −8 to 8. It is looser than
  the forward GELU because 1 − tanh² loses digits where tanh is near ±1, and the GPU works in
  float32 where the CPU uses f64 (1.6e-6 measured).
- **Every gradient matches the CPU autograd** to within 1e-5, on a 3-block stack, so the
  residual path's gradient has gone through two other blocks first.
- 30 SGD steps on the GPU follow 30 on the CPU: every step's loss within 1e-4 of the CPU's
  (relative), the loss falls, and the weights at the end agree to 1e-4.
- A training step (2 blocks) is 37 kernels in exactly 1 command buffer.

### Lesson 20: AdamW on the GPU
Lesson 19 trained with plain SGD. Real training uses AdamW (lesson 4), and AdamW keeps two
running averages for every weight, m and v: three times the weights' memory, read and written
every step. Where those live matters.

`GpuAdamW` (`src/gpu_backprop.rs`) keeps m and v on the GPU next to the weights, and one
kernel per parameter does the whole update in place, the same formula as `src/optim.rs`:
decay the weight, update m and v, step by lr · m̂ / (√v̂ + eps). The bias corrections
1 − beta^t are worked out once a step on the CPU, in the same float32 arithmetic as the CPU
version, and passed in. `Device::write` (new) overwrites a GpuTensor from the CPU, waiting
first for any queued work that still reads it.

The experiment puts the optimizer in three places, same model, data and starting weights
(lesson 19's task, AdamW at lr 1e-3, PyTorch's other defaults). From
`cargo run --release --example resident_adam -- <width> <rows>` (4 blocks; ms a step):

| width, rows (weights) | all on the CPU | GPU forward and backward, AdamW on the CPU | all on the GPU |
|---|---|---|---|
| 128, 256 (0.5 million) | 14.1 | 5.73 (2.5x) | **1.79 (7.9x)** |
| 512, 256 (8.4 million) | 131 | 26.3 (5.0x) | **17.5 (7.5x)** |
| 512, 2,048 (8.4 million) | 696 | 85.2 (8.2x) | **71.1 (9.8x)** |

All three reach the same loss to 6 digits. Where the middle column's time goes, per step:

| width, rows | GPU work + gradients down | AdamW on the CPU | weights back up |
|---|---|---|---|
| 128, 256 | 4.27 | 1.06 | 0.06 |
| 512, 256 | 13.2 | 11.8 | 1.04 |
| 512, 2,048 | 71.7 | 12.1 | 1.06 |

What it shows:
- **The optimizer's cost grows with the weights, not the batch.** AdamW on the CPU costs
  about 12 ms a step for 8.4 million weights whether the batch is 256 rows or 2,048. With 256
  rows that is 45% of the step; with 2,048 rows, when forward and backward are 8 times more
  work, it's 14%. Big models with small batches per step are where it hurts most.
- **On the GPU it all but disappears.** All on the GPU, AdamW is one pass over each weight
  with no copies and no waiting: about 4 ms of the 17.5 at width 512 (the step minus lesson
  19's SGD step of about 12 ms). That is the reason PyTorch keeps optimizer state on the same
  device as the parameters, and why "fused" AdamW (one kernel for every parameter at once)
  exists.
- **The copies themselves were cheap here** (weights back up: 1 ms for 34 MB). As in lesson 17,
  the CPU and GPU share memory on this machine; on a PC with a graphics card the middle column
  would also pay to send every gradient across the bus and every weight back, each step.

**Is it right?** (`tests/lesson20.rs`, 3 tests): three AdamW steps with weight decay give the
CPU's AdamW's weights to within 1e-6 (the GPU fuses multiply-adds, the CPU rounds each step);
30 AdamW training steps on the GPU follow 30 on the CPU (every loss within 1e-4 relative, the
loss more than halves, the final weights agree to 1e-4); and `write` waits for queued work
that still reads the old numbers.

## Benchmarks
So that "efficiency and speed" is measured rather than asserted, and so that `blast` (the Blood
port, scoped separately) has something to be compared against.

```
cargo run --release --example benchmarks              # print the tables
cargo run --release --example benchmarks -- --write   # and update BENCHMARKS.md
cargo run --release --example benchmarks -- --quick   # fewer reps, for a sanity check
```

`BENCHMARKS.md` is generated by that command and committed. It is **one machine, on one day, at
one commit** — and it says so in the first thing a reader sees, above any number, along with the
machine, the date, the rustc and cargo versions and the commit. That placement is deliberate: a
table of one machine's results invites being quoted as what `burst` *is*, and a caveat in a
closing paragraph is a caveat nobody reaches.

### The rule the suite is built around
**A difference smaller than the spread is not a result.** Every row carries the spread — slowest
over fastest across the reps — beside the time, because on this machine the spread is routinely
wider than the differences being reported.

That rule is here because this repo broke it. The determinism work reported a 2.6% difference as
meaningful on a machine whose run-to-run spread was 13.7%, and the fix was not a better number but
a column that makes the comparison impossible to skip.

Best of N rather than the mean, for the same reason: the best run is the one least interfered with
by other work on the machine, whereas a mean on a shared machine partly measures the machine's
other jobs.

### What it covers
| table | what it answers |
|---|---|
| matrix multiply | the lesson 1 triple loop against the lesson 7 CPU kernel against the lesson 18 Metal kernel, at four sizes |
| one training step | forward, backward and an AdamW step, CPU against GPU matmuls, at three model sizes |
| snapshot and restore | how fast a model's whole state goes to bytes and comes back |
| deterministic mode | `determinism::enter()` against its own noise floor |

Two findings worth knowing before you open the file. **Both are stated as orderings rather than
figures, on purpose:** the figures live in `BENCHMARKS.md` where they are dated and attributed, and
anything quoted twice drifts. I checked both across several runs at different machine loads and the
orderings held every time, which the individual numbers did not.

**Metal loses until about 1024².** At 256² and 512² the CPU kernel wins; by 1024² Metal is ahead
and by 2048² it is ahead by more than 2x. That crossover is launch overhead — the thing lesson 17
measured at about 0.2 ms a call — and it is why `device::use_gpu` is a scope rather than a global.

**GPU matmuls only pay at the largest model in the table.** For the 64-wide and 128-wide models the
CPU step is faster; at 256-wide and 4 layers the GPU wins. Below that size the copies in and out
cost more than the arithmetic they save.

Both of those are about *this* machine. Run the command on yours before relying on either.

## Snapshot, restore and branch
`Checkpoint` from lesson 15 copies the parameters, which is exactly what early stopping needs
and **not** enough to carry a run on from. Restore the weights alone and the next step is
different, because three other things moved:

- **the optimizer's state.** AdamW divides its step by `1 - beta^t`. Resume at `t = 0` and the
  first step is a bias-corrected step 1: the size of the learning rate in the gradient's
  direction, however small the gradient. That is a visible kick in the loss curve at exactly the
  point you resumed, and it looks like a bug in the model.
- **the dropout stream.** How many numbers it has drawn depends on the shapes it was applied to,
  so it cannot be worked out from a step count. Restore without it and the next masks are
  different ones, so training walks a different path — with no error and entirely plausible
  numbers.
- **the data order**, wherever the batches are being chosen from — `Rng` is `Snapshotable` too,
  and there is a test that a run drawing real batches with `gpt::random_windows` resumes
  bit-identically. That one was a documentation claim with nothing behind it until a review asked
  where the implementation was.

A snapshot here is all of it.

```
cargo run --release --example snapshot          # resume, branch, and read it back
cargo test --release --test snapshot            # 40 tests, including the negative control
```

### 1. Resume
The claim, and it is checked rather than hoped: **a run stopped at step N and resumed from a
snapshot ends up with the same bits as a run that never stopped.** From
`cargo run --release --example snapshot` (a 2-layer 64-wide GPT, 103,616 parameters, dropout
0.1, 20 steps):

```
20 steps straight through:        loss 3.767880, state 471c2d9444ea1185
snapshot taken at step 10:                       state 1d58516a0d1088f7
wandered on 10 more steps:                       state 471c2d9444ea1185
restored:                                        state 1d58516a0d1088f7
then 10 more steps:               loss 3.767880, state 471c2d9444ea1185
```

The run deliberately carries on *past* the snapshot before going back, so the restore has
something real to undo — a restore that quietly did nothing would pass a weaker version of this.

`tests/snapshot.rs` has the negative control that gives the rest of the file its teeth: resume
from a lesson-15 `Checkpoint` instead, which saves the parameters and nothing else, and assert
the result is **not** the same. If that ever starts coming out equal, the other tests have
stopped proving anything.

### 2. Branch
The instrument the dial experiments need: one fixed origin, N continuations, one variable
changed and everything else identical by construction rather than by care.

```rust
origin.branches(&mut run, 4, |i, run| {
    run.opt.lr = 0.001 * (i + 1) as f32;   // one dial, four settings
    run.steps(10)
})
```

`branches` does the restoring, including before the first branch, so it cannot be forgotten.
Doing it by hand is one missed restore away from a branch that started from the *previous*
branch's ending — and that mistake is invisible, because the numbers are plausible. Each branch
reports the state it actually started from, so the claim is checked rather than asserted:

| branch | learning rate | state at the start | loss after 10 steps |
|---|---|---|---|
| 0 | 0.0010 | 1d58516a0d1088f7 | 4.766165 |
| 1 | 0.0020 | 1d58516a0d1088f7 | 4.170985 |
| 2 | 0.0030 | 1d58516a0d1088f7 | 3.767880 |
| 3 | 0.0040 | 1d58516a0d1088f7 | 3.722592 |

Branch 2 is at the learning rate the straight-through run used, and it lands on 3.767880 — the
same loss, which is the whole property in one row.

The digests above will not match on your machine, and should not: `meta` holds the git commit,
and the digest covers the metadata as well as the numbers. Two snapshots of the same weights
taken at different commits really are different snapshots, and saying so is the point.

### 3. The format
Little-endian, one pass to write and one to read, no dependencies. Varints and the FNV hash are
reused from the tracing appendix rather than written twice.

```text
magic     8 bytes   "BURSTSNP"
version   u32       format version; 1 is the only one that exists
flags     u32       reserved, must be 0
meta      varint n, then n x (string key, string value)
entries   varint n, then n x: string name, u8 kind, varint rank, rank x varint dim, payload
digest    u64       FNV-1a over every byte above
```

**Self-describing**: the names, kinds and shapes are in the file, so `Snapshot::describe` can
say what is in one without knowing what wrote it.

```
burst snapshot, format version 1: 106 entries, 310876 numbers, 1245275 bytes
metadata:
  app = burst examples/snapshot
  git = ba29bfb1dd3f
  step = 10
entries:
  model.cfg.vocab: u64 23
  model.cfg.width: u64 64
  model.param.count: u64 28
  model.param.0: tensor [23, 64], 1472 numbers
  ...
```

`meta` is free-form strings — what wrote it, the git commit, the step — because a string stays
readable.

**Not compressed and not interned.** Parameters are nearly all of the bytes and they do not
compress usefully, so a compressor would be complexity and a dependency for nothing.

**Three copies of every number, not four.** The parameters once, plus AdamW's `m` and `v`. The
optimizer does *not* store the parameters again; it stores a **digest** of them and checks it on
the way back in. That saved a quarter of the file (1,660,124 bytes to 1,245,275 for the example
model) and removed a question nobody wants to answer — when the model and the optimizer each
hold a copy of the same weights, which one wins on restore? The check is "the same weights", not
"weights of the same shape", because restoring an optimizer onto weights it never saw gives an
`m` and `v` that are averages of someone else's gradients, there is no shape mismatch to catch
it, and training carries on looking perfectly healthy. Overhead above the raw numbers is 1,883
bytes, or 0.15%.

The byte total will not match exactly on your machine, and nor will the digests: `meta` holds the
git commit, whose string length differs between a clean tree and a dirty one, so both the size and
the digest move with it. The entry count and the number of numbers are the stable figures. A review
round caught two different byte totals being quoted here for exactly this reason.

### Failing loudly
A snapshot read later must either give the right answer or say it cannot. Each of these is an
error that names the problem:

| Wrong | What you get |
|---|---|
| Not a snapshot | `NotASnapshot`, with the bytes it found |
| A version this build does not know | `UnknownVersion`, with both versions, refusing to guess |
| One flipped bit anywhere | `BadDigest`, with both digests. A test flips every byte of the body in turn and checks each one is caught |
| Truncated | `Truncated`, with how much was wanted and how much was left |
| A missing or duplicated entry | `MissingEntry` / `DuplicateEntry`, with the name |
| An entry of the wrong shape or kind | `WrongShape` / `WrongKind`, with both |
| A model of a different size | `WrongCount` naming the thing that differs, e.g. "snapshot has 32 width, the model has 64" — caught by the config before any shape check, so the message is about the model and not about entry 17 |
| An optimizer put onto the wrong weights | `ParamsMoved`, with both digests |
| A shape whose dimensions cannot multiply | `ImpossibleShape`, with the shape |

The digest covers the whole file and is checked before any length prefix inside it is believed,
so an accidentally corrupt file cannot send the reader somewhere strange on the way to finding
out it is corrupt. It is a **checksum, not a signature** — FNV-1a is trivial to forge — so the
reader does not treat a correct digest as permission to trust the contents: dimensions are
multiplied with `checked_mul`, counts are not pre-allocated for, and a shape that cannot exist is
an error rather than an overflow. There is a test that feeds it a crafted file whose shape is
`[u64::MAX, u64::MAX]` with a valid digest. A failed restore also leaves the subject untouched: everything is read and checked
before anything is written, because a model half-restored is worse than one not restored — it
still runs.

**That guarantee is per `Snapshotable`, not per composite**, and it is worth being exact because an
unqualified version of this sentence is the kind of claim this repo keeps getting wrong. `Gpt`,
`AdamW` and `Sgd` each honour it. A composite subject whose `restore_from` calls two of them in
turn — as `examples/snapshot.rs` does — does not: a snapshot with good `model.*` entries and a bad
`opt.*` one restores the weights and then fails. Snapshot the subject before restoring into it if
you need the stronger property across a composite.

## Trajectory recording
The sequence of intermediate states, streamed to disk as they happen. This went in early for one
reason: it is **nearly free to collect and impossible to backfill**. A run that did not record its
intermediates cannot be asked about them later — it has to be run again, and if anything about the
machine or the code has moved, the re-run is a different run.

What it is *for* is measuring structure rather than reusing it: from one origin, where does this
input travel, where does that one, do they share territory before diverging. Those are questions
nobody can ask of a closed API, because the intermediate states never come out. Here they are a
file.

```
cargo run --release --example trajectory    # cost, what it records, and a killed run
cargo test --release --test trajectory      # 6 integration tests, 17 unit
```

```rust
let mut rec = Recorder::to_file("run.bbtraj", &[("app", "mine")])?;
let _watch = hooks::watch("block.*", move |name, x| {
    if name.ends_with(".out") { rec.push(step, name, &x.value()).unwrap(); }
});
```

### Streamable, not one giant blob
Frames are **length-prefixed and appended**, so a writer never needs to know how long the run will
be or seek back to fix a header, and **a run killed halfway leaves every finished frame readable.**
The layout also *permits* a reader to walk the file without loading it and skip frames it does not
want — but the only reader shipped here is `read(&[u8])`, which loads the lot. The format allows
streaming; this module does not do it yet, and the earlier wording of this paragraph claimed
otherwise.

That last one is why each frame carries its own digest rather than the file carrying one. A
whole-file digest would make a killed run lose everything, which for a recording meant to be
switched on and forgotten is the wrong trade. From the example, truncating a complete 60-frame
recording:

| bytes kept | frames readable | what it says |
|---|---|---|
| 3,933,910 | 60 | complete |
| 3,933,909 | 59 | ends inside a frame |
| 2,950,432 | 44 | ends inside a frame |
| 1,966,955 | 29 | ends inside a frame |

The frame that was not finished is **reported**, not guessed at, and the ones before it are
returned and correct.

**Every length in the file is bounds-checked, and all of them were not.** Two review rounds found
four places where a number read out of the file was trusted: the rank and the element count went
to `Vec::with_capacity` unchecked (a 38-byte file with `rank = u64::MAX` aborted the process with
"capacity overflow"), and the frame length prefix and the name length were added to an offset
before being compared, which overflowed in debug and **wrapped past the guard** in release, where
the next line indexed a slice at 18446744073709551612.

The frame length prefix is the one that matters most: it is read *before* its frame's digest can
be checked, so a single flipped bit in a real recording reaches it. That is ordinary bit-rot, not
only a crafted file — and the module's entire contract is that damage is *reported*. All four now
subtract rather than add, so there is nothing to overflow, and each has a test. The frame digest
is FNV-1a and unkeyed, so it tells you a file is damaged; it does not let you trust one.

```text
magic     8 bytes   "BURSTTRJ"
version   u32       format version; 1 is the only one that exists
flags     u32       reserved, must be 0
meta      varint n, then n x (string key, string value)
then, repeated to the end of the file:
  varint  how many bytes the rest of this frame is (so a reader can skip it)
  varint  step
  string  name
  varint  rank, then rank x varint dimension
  f32s    the numbers, little-endian, row-major
  u64     FNV-1a over this frame's bytes, the length prefix included
```

### What it costs
Split three ways, because the tap, the copy and the disk are three separate decisions, and a
`Sink::Null` that counts bytes without writing them is what makes the split measurable. On an
Apple M6, a 3-layer 64-wide GPT on 8 x 32 tokens, recording all three block outputs
(3.1 MB a pass):

| | ms a forward pass | x plain |
|---|---|---|
| not recording | 3.170 | 1.000 |
| recording to nowhere (tap + copy + encode) | 3.370 | 1.063 |
| recording to a file (the above, plus the disk) | 3.407 | 1.075 |

**Read the noise band before the numbers:** it was 31.5% on that run, against a 7.5% difference,
so what was measured is "nearly free, to the precision this measurement has" — and the example
says so itself, including telling you the machine was busy and to re-run it on a quiet one before
quoting anything. It also refuses to report a measurement at or below the baseline as a negative
cost, since recording cannot make a forward pass faster.

### What it records
Each `block.<i>.out` is the residual stream leaving that block. Its size over 20 training steps,
straight from the example:

```
| block.0.out | ▁▁▁▁▂▂▂▃▄▄▅▅▆▆▆▇▇▇██  1.444 to 2.568  |
| block.1.out | ▁▁▁▁▂▂▃▃▄▄▅▅▆▆▆▇▇▇██  1.478 to 7.660  |
| block.2.out | ▁▁▁▂▂▂▃▃▄▄▅▅▆▆▆▇▇▇██  1.501 to 14.245 |
```

The picture is not the point; that the intermediate states are a file is.

A test checks the recorded frames against what the live model computed, because a recording
nobody compared against the model is a file rather than a measurement — and another checks that
recording does not change what the model computes, for the same reason the taps have one.

## Seeing it: stats, histograms, diffs and a chart
Whatever makes the rest of this legible. **Text first, a static image second, and no web app** —
a number you can paste into a commit message or an assertion is worth more than a picture you have
to be looking at, so the picture is the last section of the example and the only part needing a
viewer.

```
cargo run --release --example inspect     # all five, on a real model
cargo test --release inspect              # 42 tests
```

| | |
|---|---|
| `Stats` | range, mean, std, rms — and **how many of the numbers are not numbers**. A NaN in a gradient is the commonest way a run quietly stops meaning anything, so the NaN and infinity counts come *first* on the summary line rather than two calls away, and `suspicious()` also flags an all-zero tensor. |
| `histogram` | ASCII bars. A distribution going flat or bimodal is invisible in a mean. |
| `sparkline` | a sequence in one line. A non-finite point shows as `?` rather than being interpolated away. |
| `diff` | what moved between two snapshots — anything that stopped being a number first, then biggest mover. |
| `line_svg` | a chart, as text, with no dependency — SVG is a file format you can write with `format!`. The path breaks at a non-finite point, so a gap in the data is a gap in the line. |

### What writing the example changed
Two things only showed up once it ran against a real model rather than a unit test, which is why
the example exists at all and not just the tests:

**An unfiltered diff buries the question you asked.** AdamW keeps two tensors per parameter, so
`opt.m.*` and `opt.v.*` both outnumber the weights and move further than they do. A diff of a whole
run reported 120 changed tensors, of which only 40 were model parameters — the answer to "which
parameters did this continuation touch" was there, under eighty rows of optimizer state. Hence
`Diff::only("model.param")`.

**A tensor that blew up was reported as a change of size zero.** A non-finite difference contributes nothing to `max_abs` or `rms`, so a parameter going to NaN came out as `0.000e0`, sorted *below* one that had moved by 1e-3, and vanished entirely once the list was truncated to five rows. In a module whose first claim is that a NaN is the commonest way a run quietly stops meaning anything, the diff was the one place that did not say so. `Change` now carries a non-finite count, those rows sort first, and the table says how many.

**And then review found four more of the same bug.** Fixing the blow-up case did not fix the class
it belonged to: *reporting a confident number, or an all-clear, for a question this module has no
answer to*. Review found four more, which is worth recording because `inspect` exists to catch
exactly this and produced it repeatedly anyway.

- A **histogram given an explicit range clamped out-of-range values into the edge buckets** and
  counted them there, so `histogram(&[0.1, 0.5, 0.9, 1e10], 4, Some((0.0, 1.0)))` filed the 1e10 as
  an ordinary top-bucket value with `skipped = 0`. The deeper problem was that *the explicit-range
  path had no test at all* — the bug was downstream of the missing test. Out-of-range values are
  now counted in `below`/`above`, outside `counts`, and reported.
- **`diff` printed zero for the mirror case, NaN → finite.** A tensor recovering from NaN has a
  difference of NaN, which contributes nothing to `max_abs` or `rms`, so it read `0.000e0` and
  sorted below a 1e-3 mover — the row a truncated table drops. `Change::unmeasurable` now counts
  differences that are not numbers in either direction, those rows sort above measurable ones, and
  the table prints *not measurable* rather than a size it does not have.
- **`Diff::only` with a prefix that matched nothing printed `identical: all 0 entries match bit for
  bit`** — reassurance for a typo. "Nothing differs" and "nothing was looked at" are now different
  sentences.
- **`Diff::only` matched bare prefixes**, so `only("model.param")` also selected
  `model.parameters_backup.0`. Names are dotted paths, so matching is now segment-aware.

`Stats::abs_max` also stayed `0.0` when nothing was finite, while `mean`, `std` and `rms` all went
NaN — the most reassuring number available for a tensor with nothing left in it. It goes NaN too.

**And then the fix for the histogram reintroduced the bug one match arm away.** Review caught it:
the new code accepted a non-finite endpoint, so `Some((0.0, f32::INFINITY))` made `span` infinite,
every `t` a NaN, and `(NaN as isize)` saturates to 0 — **every value landed in bucket 0 with a
confident count**, under row labels reading `NaN`, with no notice at all. It violated the invariant
asserted by the test added in the very same commit. That path is not exotic either: passing
`Some((st.min, st.max))` to share one range across tensors reaches it the moment a tensor has
nothing finite in it, because `Stats::min`/`max` are NaN exactly then. A range with a non-finite
endpoint now has no usable edges: nothing is bucketed, every finite value is counted in
`unplaceable`, and the report says so.

Review also found that `Diff::is_empty()` still returned `true` for a selection that had looked at
nothing — `to_text` had been fixed but the programmatic path had not, the same bug one layer down —
and that segment matching had broken `only("model.param.")`, where writing the separator is a
natural way to spell a path prefix. Both fixed.

The counters now satisfy one property worth stating, because it is what makes them trustworthy:
`counts.sum() + below + above + skipped + unplaceable == xs.len()`, whichever path the range took.

Review also found the last place `diff` could stay silent: a tensor that is NaN in **both**
snapshots has no change to report, so it landed in `identical` and the report said `all N entries
match bit for bit` — true, and useless, for a run that was already broken before the first
snapshot. `diff` still reports changes rather than state (that is `Stats`'s job), but it now names
which unchanged entries were never numbers.

**Then the fix for *that* had the same bug a third time, and a fourth.** Guarding the endpoints is not enough:
both can be finite while the span between them is not, because `f32::MAX - -f32::MAX` overflows to
infinity. `Some((-f32::MAX, f32::MAX))` put the whole input in bucket 0 with a confident count and
no notice, exactly as before. The property that has to be finite is the *width*, not the ends. I
found this one by probing my own fix rather than waiting for review to find it, which is the only
reason it is in this PR rather than in another follow-up.

**The fourth was the one that mattered, because it showed why the first three kept happening.**
`to_text` derived the bucket width from `lo`/`hi` all over again, with no guard at all, so fixing
the bucketing left the row labels still printing `NaN`. Four instances of one mistake in four
branches, each patched where it was found. The actual property is *bucket width is computed once,
after validation* — so `histogram` now picks candidate edges, validates them in one place, and
guarantees that `lo` and `hi` are finite and `hi - lo` is finite. Everything downstream can derive
a width without checking, and there is no longer a branch in `histogram` for a fifth variant to
hide in.

**Scoped to `histogram` deliberately, because the claim was wrong the first time it was written.**
It said *"no branch for a fifth variant to hide in"* without qualification, and review showed that
is true of `histogram` and false of the module: `sparkline` and `line_svg` carry the same
arithmetic defect, untouched here. `sparkline(&[-f32::MAX, 0.0, f32::MAX])` returns `▁▁▁` — the
largest representable float drawn as the *lowest* block, because the span overflows and
`NaN.round() as usize` saturates to 0 — and `line_svg` emits literal `NaN` path coordinates, which
is invalid SVG rather than a blank chart. Both are pre-existing and are being fixed separately
rather than widening this change again.

That is pinned by a property test rather than an example: 36 combinations of input and range,
asserting finite edges, no `NaN` or `inf` row labels, and that
`counts.sum() + below + above + skipped + unplaceable == xs.len()` on every path.

Two smaller ones from the same round. `only(".")` returned the **entire** diff, because the
trailing dot was stripped before the empty-prefix test and `only("")` means everything — a prefix
naming no path at all came back as the whole run. The fix is the ordering **plus** a guard
rejecting a prefix made only of separators. And the test for the third histogram variant was
missing the `NaN`-label assertion its sibling had: one assertion away from catching `to_text`, in
the change about being one assertion away.

Every fix is pinned by a test, and every test was checked by breaking the fix and confirming the
test goes red. Each mutation is named in a comment beside the test that catches it — fourteen of
them, countable with `grep -c 'Mutation:' src/inspect.rs`, rather than a tally you would have to
take on trust. All fourteen were applied one at a time and all fourteen red their named test.

Two of those annotations were wrong until review caught them, and the reason is worth a line: they
named an endpoint-finiteness check that had stopped being reachable when the validation arms were
consolidated. Any non-finite endpoint forces a non-finite width, so the width clause alone catches
every case and the endpoint clause could never fire. It was live before the consolidation and
nobody re-checked it after — a guard that cannot fire, described by a comment as the thing a test
catches, which is the same defect as a test that cannot fail. The clause is gone and both
annotations now name the clause that does the work.

**One of those mutations came back green, and reading it wrongly cost a round.** Deleting the
all-dots guard left every test passing, so it went out as dead code and this paragraph said the
ordering alone was the fix. It was not: the corpus had no name beginning with a dot, and `.hidden`
is selected by `only(".")` without that guard. **A green mutation means dead under the tests you
have, not dead in general.** The guard is back, `.hidden` is in the corpus, and deleting the guard
now reds the test. Before deleting a guard a green mutation flagged, construct an input that
should reach it: if you cannot, it is dead; if you can and the tests still pass, the tests are
incomplete and the guard stays.

That mattered more than it sounds: the original blow-up bug survived a suite that was one
argument away from exercising the broken path, which is the same reason the explicit-range bug
survived, and the same reason its own fix shipped with a fresh instance of the bug inside it. Three
times in one module, twice in a fix for the thing itself.

**A changed scalar is a change, not an incomparability.** The first version lumped "the learning
rate went from 0.003 to 0.005" in with "these two entries have different shapes" and reported both
as *could not be compared*. For a dial experiment the learning rate is the most interesting line in
the diff. Scalars that moved are now reported with their before and after, and `mismatched` means
only what it says.

### What it shows on a 3-layer GPT
The residual stream grows as it goes, then `ln_f` flattens it — straight from the example's first
table, rms per tap:

| embed | block.0.out | block.1.out | block.2.out | final_norm |
|---|---|---|---|---|
| 1.41 | 2.37 | 6.62 | 12.06 | **0.97** |

Each block adds to the stream, so the stream gets bigger; the final LayerNorm puts it back to
roughly unit size, which is what makes the logits comparable. That is also the quantitative version
of the finding in the taps section above — that a *uniform* direction added just before `ln_f` moves
the loss by exactly zero.

And filtered to the parameters, the gentle branch (lr 0.0005) moved `model.param.8` by 1.9e-3
from the origin, while the gentle-to-brisk diff (lr 0.0005 against 0.005) shows 1.7e-2 — about ten
times apart for a ten-times learning rate. Which is the reassuring kind of result: the tool agrees
with the arithmetic. (Those are two *different* diffs, origin-to-gentle and gentle-to-brisk, and an
earlier version of this paragraph presented them as if both were against the origin.)

## Surgical tweaking: taps and hooks
A **tap** is a named point in a computation. The model calls it at each one and carries on with
whatever comes back — by default its own input, unchanged. Attach a hook and you can **read** a
tensor mid-pass without stopping the pass, or **change** it and let the model continue with your
version: add a vector, scale it, zero a feature, replace it outright.

That second one is what a **steering vector** is: a direction added to the residual stream at
inference, with a coefficient. There is no training run in it, nothing is saved, and it is
reversible by dropping a guard.

```
cargo run --release --example hooks      # what a tap costs, then reading, steering, and the trap
cargo test --release --test hooks        # 12 tests, including the one that matters
```

```rust
// Read, without perturbing:
let (_watch, log) = hooks::record("block.*.out");

// Steer, reversibly:
let _dial = hooks::on("block.1.out", move |_, x| Some(x + &direction.scale(0.8)));
```

Names are dotted, and a pattern may end in `*`, which matches any suffix. That is the whole
matching language: no regex, no dependency, nothing to learn. The taps a GPT fires are `embed`,
`block.<i>.in`, `block.<i>.attn`, `block.<i>.mlp`, `block.<i>.out`, `final_norm` and `logits`.

**Before using a wide pattern to *modify*:** `block.<i>.out` and `block.<i+1>.in` are the same
tensor, fired back to back — which is how you can tell the taps are on the residual stream, and
there is a test asserting the two are bit-identical. For reading that is free. For modifying it
means a hook on `"*"` or `"block.*"` applies itself **twice at every block boundary**, so a dial
swept on a wide pattern moves twice as far as its coefficient says. Name the single tap you mean.

### The claim that matters: taps are free
Taps are meant to **stay compiled in** rather than being a debug build, so the first question is
whether they perturb the model. They do not, and that is not a timing argument:
`tests/hooks.rs` runs ten training steps through the tapped model and checks the result against
a digest **taken on `main` before the taps existed** — `2fd158f0d21ad30f`. A digest taken from
the tapped build would only have said the tapped build agrees with itself.

The fast path is one thread-local `bool` read and a `Var::clone`, which is a refcount bump — and
**no allocation on the path the model takes**, which took a correction to become true. The first
version formatted the tap names with `format!` inside the forward pass: about 17 ns and an
allocation each, against a tap's 0.7 ns, so the label cost 25 times the thing it labelled and the
"no allocation" claim was false of the only path that matters. The names are now built once in
`Gpt::new` (`hooks::BlockTaps`) and the pass only borrows them.

Measured (`cargo run --release --example hooks -- 20`, Apple M6):

| 1,000,000 calls | ns each | spread |
|---|---|---|
| `hooks::tap`, nothing attached | 0.72 | 28.6% |
| `Var::clone`, for comparison | 0.75 | 19.8% |

The difference came out at −0.03 ns against a noise band of 0.21 ns, so what was measured is
that **the thread-local read is below this measurement's resolution** — not that it is zero. The
example works that out and says so itself.

Using the hooks does cost something, and it is worth knowing which part:

| per forward pass, 15 taps firing | run 1, ms | x plain | run 2, ms | x plain |
|---|---|---|---|---|
| nothing attached | 2.815 | 1.000 | 2.800 | 1.000 |
| a watcher on every tap | 3.204 | 1.138 | 3.203 | 1.144 |
| recording every tap (a real copy of each tensor) | 3.230 | 1.148 | 3.226 | 1.152 |

**Two runs, because one would not have been evidence.** The baseline's own best-to-worst spread
on this machine is 15–30% depending on what else is running, which is wider than the ~14%
overhead being reported — so on a single run that overhead sits inside the noise. What makes it
believable is that two independent runs agree to within a few thousandths. The example prints
that comparison and says which of the two it measured, rather than leaving the reader to notice
that the spread column is bigger than the result.

### A dial, swept
From the example: one direction (alternating +1/−1 across the width) added at `block.1.out`, with
the guard dropped between each so the model returns to baseline.

| coefficient | loss | moved by |
|---|---|---|
| 0 (no hook) | 39.731274 | — |
| 0.25 | 39.261055 | −0.470219 |
| 0.5 | 37.742043 | −1.989231 |
| 1 | 32.997139 | −6.734135 |
| 2 | 24.074701 | −15.656572 |
| 4 | 16.833817 | −22.897457 |

Coefficient 0 is the baseline **exactly**, which a test pins down: a dial sweep whose zero is not
the baseline is measuring the hook's existence as well as its setting.

### The trap, found by a test failing
The first version of that sweep used a uniform direction — `[1.0; width]` — and measured almost
nothing: 0, 0, 1.9e-6, 1.9e-6. The reason is `ln_f`. **A LayerNorm subtracts the mean, so a
constant added to every channel is removed again before the logits.** At coefficient 4:

| direction | moved the loss by |
|---|---|
| uniform (all +1) | 0.00000000 |
| alternating +1/−1 | 22.89745712 |

Exactly zero, not approximately. So anything steering the residual stream just before a
LayerNorm has to **vary across channels** or it does nothing at all — which is worth knowing
before deriving steering vectors on this stack, and is now its own test so it cannot quietly
stop being true.

The reading table from the example shows the same thing from the other side: `final_norm` comes
out with an rms of exactly 1.0000, and each `block.<i>.out` is bit-identical to `block.<i+1>.in`,
which is how you can tell the taps really are on the residual stream.

### Hooks and determinism
A hook is **part of the computation**, not a spectator: gradients flow through it, so a steering
vector the forward pass sees is one the backward pass sees too (tested). Two runs with the same
hooks give the same bits; two runs with different hooks are different runs, and should be — that
is the point of a dial.

Hooks are per thread, like `use_gpu` and `determinism::enter`, so one experiment cannot steer
another's model. Every registration returns a guard and dropping it removes the hook, so a hook
cannot be left attached by accident.

Those two promises are enforced rather than described. The ids come from a thread-local counter,
so two threads both hand out id 0 — meaning a guard moved to another thread and dropped there
would detach *that* thread's hook and leave its own attached for ever, with nothing able to
detach it. `Attached` is therefore deliberately **not `Send`**, with a `compile_fail` doctest
holding it that way. What this module cannot do is notice a hook that reads the
clock or an unseeded random number; seed anything random in a hook, as the rest of burst does.

One footgun it does catch: a hook that runs a forward pass **re-enters its own tap**, which
without a guard recurses until the stack runs out — and "compare this activation against the same
model's baseline" is a natural thing to write. Sixteen hooks deep is a named panic that says what
to do about it, rather than a crash with no explanation. One level of nesting (a hook that taps
something else) is fine and is tested.

## Determinism: same state in, same bits out
burst is meant to be an instrument, and an instrument you cannot re-read is not an instrument.
Everything the research plan wants — snapshots you can resume from, branches that share an
origin, dials whose effect you can attribute to the dial and not to the weather — rests on one
property:

> The same state, the same input and the same code give the same bits. Every time.

That is not free, and the reason is one line of arithmetic: **float addition is not
associative.** `(a + b) + c` and `a + (b + c)` differ in the last digits. So *the order the
numbers are added in is part of the answer*, and anything that changes the order changes the
answer. On a GPU this is the usual cause of "why did the same script give a different number" —
many kernels split one sum across threads and add the pieces up in whatever order they finish.

So the work is not "add a deterministic flag". It is: name every thing in burst that could
change the order, pin the ones that can be pinned, refuse the ones that cannot, and **measure**
the rest rather than claiming anything about them.

```
cargo run --release --example determinism        # the audit, on your machine
cargo test --release --test determinism          # the same promises, as tests
```

### What can change the order, and what burst does about it

| Source | Status | Why |
|---|---|---|
| RNG | **pinned** | `src/rng.rs` is a seeded xorshift64\*: same seed, same stream, every machine and every version. PyTorch's `manual_seed` aims at this but doesn't promise it across devices or releases. |
| Thread count | **safe by construction** | The CPU kernel gives each output row to exactly one thread, which sums it in index order (lesson 7). Splitting *rows* between threads cannot change any row's sum, which is what makes the bits safe. `determinism::enter` also pins the count — but to *this machine's* core count, so it makes the partition reproducible between runs here, not between machines. For the same partition on two different machines, pass a number: `pin_threads(Some(8))`. |
| GPU reduction order | **safe by construction** | The Metal kernels accumulate each output element in one thread, over tiles taken in order. No atomics, no cross-thread sum splitting, so nothing for the scheduler to change. This is the thing most GPU stacks don't give you. |
| Device chosen by size | **refused** | `device::use_gpu(min_work)` sends matmuls of at least `min_work` multiply-adds to the GPU and leaves smaller ones on the CPU. The two kernels group their sums differently, so **changing a batch size can move a matmul across that line and silently change the answer.** In deterministic mode any threshold but "all" (`0`) or "none" (`usize::MAX`) is refused — both when the threshold is set, and again when a matmul is dispatched, because the two set-up orders are both real and checking only the first left the hazard live for the second. |
| Silent GPU fallback | **guarded, not yet reachable** | If a Metal call failed, `device::bmm` would fall back to the CPU kernel and return CPU bits from what the caller believed was a GPU run, with nothing said — the worst kind of divergence, because the run looks fine. In deterministic mode it stops instead. **Being honest about this one: the branch cannot currently be reached.** `Gpu::bmm_t` returns `Vec<f32>` rather than a `Result`, and the one error `with_gpu` can give is a failed `Gpu::new()`, which `use_gpu` has already ruled out. So it is a guard waiting for the day a Metal call learns to fail, not a bug that was found and fixed, and it has no test because there is no way to reach it without fault injection. |
| Work on another thread | **not covered; know about it** | The mode, the thread pin and the device choice are all thread-locals, in the same style as `use_gpu` and for the same reason — a deterministic run beside a fast one must keep its own settings. The consequence: enter the mode on one thread and then do the work on a `std::thread::spawn`ed one, and the mode is simply not on over there. Nothing warns. Enter it on the thread that does the work. |
| Shape | **cannot be pinned; measured** | `pairwise_sum` groups a sum by halves, so 1,000 numbers are grouped differently from the same 1,000 padded to 1,024 — the zeros contribute nothing and change the answer. Pin your shapes if you need the bits. |
| CPU vs GPU | **cannot be pinned; measured** | Different grouping, so different rounding. Pick one for a given experiment. |
| `set_direct_transposes` | **measured, and it is fine** | It decides whether the Metal kernel reads a transposed view like `w.t()` as it is, or whether the CPU copies it into row-major first — two routes to the same arithmetic, and a sticky thread-local with no guard, so exactly the kind of switch that could change an accumulation order. It measured bit-identical. It is in the table because a table claiming to name *every* source has to name the ones that turned out not to matter too, or it is a list of the ones somebody thought of. |

Turn it on for a thread, in the same style as `use_gpu`:

```rust
let _d = burst::determinism::enter();
```

### What was measured
From `cargo run --release --example determinism` on an Apple M6, 12 cores, Metal GPU. The
"must be exact" rows are promises and are also asserted by tests; the "measured" rows are
facts about float arithmetic, reported so that a change in them is visible rather than passed
or failed.

| check | must be exact | bitwise equal | largest difference | what a failure means |
|---|---|---|---|---|
| the same seed twice | yes | yes | 0 (identical) | starting weights and dropout masks are not reproducible, so no run is |
| same computation twice | yes | yes | 0 (identical) | the run cannot be repeated at all; nothing downstream works |
| same seed, rebuilt from scratch | yes | yes | 0 (identical) | a seed does not determine a model, so no experiment can be set up twice |
| 1 thread vs 16 threads | yes | yes | 0 (identical) | a kernel is splitting a sum across threads, so the answer depends on the scheduler |
| the same computation twice on the GPU | yes | yes | 0 (identical) | the Metal kernels depend on the scheduler, so GPU runs cannot be reproduced |
| 4 rows alone vs the first 4 of 32 | no, measured | yes | 0 (identical) | nothing, and it measured identical: how many rows are below yours does not change yours |
| 1,000 numbers vs the same 1,000 padded to 1,024 with zeros | no, measured | no | 6.104e-5 | nothing; the zeros change the grouping, not the arithmetic. Pin your shapes if you need the bits |
| CPU matmul at k=100 vs padded to k=128 | no, measured | yes | 0 (identical) | nothing, and it measured identical: the CPU kernel sums k in index order |
| GPU matmul at k=100 vs padded to k=128 | no, measured | yes | 0 (identical) | nothing, and it measured identical: the Metal kernel accumulates its k-tiles in order too |
| CPU kernel vs Metal kernel | no, measured | no | 1.907e-6 | nothing; different grouping. Do not compare a CPU run to a GPU run bit for bit |
| Metal reading a transposed view vs a CPU-made copy | no, measured | yes | 0 (identical) | set_direct_transposes would change the bits, and it is a sticky global with no guard |

Four of those are worth reading twice.

**The thread check has to be big enough to use threads**, and the first version of it was not.
The CPU kernels run single-threaded below `kernels::PARALLEL_WORK` (2^18 multiply-adds), so a
small model compares single-threaded against single-threaded and *cannot fail* however broken a
kernel is — a check that proves nothing while printing "must be exact: yes". It now uses a model
whose matmuls clear that threshold, and `kernels::take_widest_split` reports whether work really
was split, so the check reports itself as **skipped** rather than passed if it was not. Two tests
hold that in place: one asserts the big model does parallelise, and its control asserts the small
one does not, so the size was chosen for a measured reason rather than an arbitrary one.

**Adding rows below yours does not change yours.** The CPU kernel takes four rows at a time and
walks the reduction in the same order whatever the row count is, so the first four rows of a
batch of 32 came out bit-identical to the same four rows on their own. That is the reassuring
direction, and it is measured rather than assumed.

**Padding the reduction dimension does not change it either, on the CPU *or* the GPU.** The
argument that it would is attractive — the GPU walks `k` in tiles, and 100 doesn't tile like
128 — and it is wrong, because the tiles are accumulated one after another and each tile in
index order, so the first `k` additions happen in the same sequence either way. The measurement
is kept rather than the argument, because the argument is the kind that stays right only until
someone splits `k` across threads to go faster. Then this check is what notices.

**Padding a plain sum does change it**, by 6.1e-5 on 1,000 numbers between 1e-4 and 1. That is
where the shape sensitivity actually lives: `Tensor::sum`, `mean`, and anything built on them.

### What it costs
Nothing measurable, and the reason is structural rather than lucky: burst's kernels were already
written to accumulate in a fixed order (lesson 7, point 3), so deterministic mode adds no
arithmetic at all. It pins the thread count and refuses two API shapes. There is no slower
kernel and no barrier, because there was never a fast-but-unordered path to fall back from.

Best of 60 runs of one forward and backward of a 2-layer 32-wide GPT on 8 x 16 tokens, on an
Apple M6 with 12 cores (`cargo run --release --example determinism -- 60`):

| mode | seconds | x ordinary |
|---|---|---|
| ordinary | 0.002117 | 1.000 |
| deterministic | 0.002063 | 0.974 |
| ordinary, measured again (the control) | 0.002079 | 0.982 |

**The noise floor is the thing to read first.** Across all 120 ordinary-mode runs the slowest and
the fastest differ by **13.7%**. Deterministic mode came out at 0.974x — *faster*, which it
cannot actually be, which is the clearest possible demonstration that a difference of a few
percent on this machine means nothing at all.

So the honest statement is **"no cost, to the precision this measurement has"** — not "no cost".
The example works that out from its own numbers and prints the conclusion, with three rules it
applies rather than a sentence that was typed once: a ratio at or below 1.0 is never reported as
a negative cost (a mode that adds no arithmetic cannot make things faster); the noise band comes
from the measured spread across every ordinary run, not from comparing two best-of-N minima,
because minima cluster tightly and comparing them understates the spread badly; and only a
difference outside that band is called a cost. An earlier version of this got it wrong in exactly
that way, reporting "deterministic mode really is costing -2.1%, and that wants explaining" — a
negative cost, declared significant. There is a test for each of the three rules now.

What it costs in **options** is real, though, and is the actual price: you cannot mix devices by
size, and you cannot let a failed GPU call quietly become a CPU one.

### What this does not promise
It is a guarantee about burst, not about floating point. Two different shapes are not promised
to agree. The CPU and the GPU are not promised to agree. Those two are measured, above, and
the numbers are small but not zero. The rule that follows is short: **pin the shape and pin the
device for anything you intend to compare.**


## Appendix: tracing a run
A run prints numbers and is gone. A **trace** keeps them: a log of what the run did, written
as it happens, that a person or an agent can read later and point into. burst writes traces in
the format of **blackbox**, a flight recorder from the scrub repo (`crates/blackbox`, spec in
its `FORMAT.md`), so blackbox's reader and its MCP tools read burst's runs too.

Turn it on with `--trace <folder>` (or `BURST_TRACE=<folder>`) on `examples/grok.rs` and
`examples/gpt.rs`. Off, it costs nothing: no file, no profiler, one `if` per evaluation.

```
cargo run --release --example grok -- 23 0.5 1000 --trace runs
trace: run NMC14B-001A
```

What goes in (`src/trace.rs`):
- a **span** for the run: `span.start {name, seed, commit, config}`, with the git commit
  (`-dirty` if files changed) and every setting as JSON, so the run can be repeated;
- `train.eval {span, step, loss, ...}` at every evaluation;
- `profile.op {op, calls, forward_s, backward_s}` at the end: lesson 13's profiler, on for
  the whole run (evaluation included);
- a **claim** ("generalised at step 30,000", "best held-out 2.62 bits per character"), and
  `span.end` with the results.

`NMC14B-001A` is the run's **code**: `NMC14B` is the run's random session id, `001` the
event's number, `A` a check character. Readers ignore case and dashes and read O as 0, so a
code copied off a screen by hand still works, and one wrong character is caught rather than
pointing somewhere else.

How it's stored, in short: each event is a kind, a number counting up, the microseconds since
the run started, and named fields. Numbers are varints and the counters are stored as the change
since the last event, so a typical event is 10 to 40 bytes. Names are written once per file and
then referred to by number. Files roll over at 2 MB and each one reads on its own. Every call
writes straight to the operating system, so a crash loses nothing already recorded.

Reading a trace with blackbox, from Rust (blackbox depends on serde_json; burst stays free of
dependencies, so this goes in your own program or in scrub):

```rust
use blackbox::read;
let dir = std::path::Path::new("runs");
for e in read::subtree(dir, "NMC14B-001A") {        // the run and everything under it
    println!("{} {} {:?}", e.code(), e.kind, e.fields);
}
let unchecked = read::claims(dir, false);           // claims nobody has checked yet
let refuted = read::claims(dir, true);              // claims a check found false
let near = read::around(dir, "NMC14B-0033", 5, 5);  // what happened around one event
```

Scrub's MCP server exposes the same reads to an agent. A checker that reruns the evaluation
answers a claim with `verdict {of: <claim's code>, ok, evidence?, note?}` from its own trace;
codes work across runs and processes, so the run, its checker and whoever asked end up in one
timeline.

**Is it right?** (`tests/trace.rs`, 3 tests, plus 5 unit tests in `src/trace.rs`): blackbox's
own writer recorded a fixed sequence of events (every kind, a float32 and float64s, NaN and
infinity, a 5 KB blob, a skipped repeat snapshot, two marks, four segment rollovers and a
wall-clock anchor) into `tests/fixtures/blackbox/`; burst's writer, given the same session id
and times, writes the same files byte for byte. The unit tests check varints, zigzag, value
tags, codes and the hash by hand.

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
- **mod p**: keep only the remainder after dividing by p. 9 mod 7 = 2. "a ≡ b (mod p)" means a and b leave the same remainder.
- **fitness**: in evolution, a network's score on the task. Selection favours higher fitness.
- **logits**: a network's raw scores per class, before softmax turns them into probabilities.
- **cross-entropy**: the loss for classification: minus the log of the probability given to the right answer.
- **FMA (fused multiply-add)**: a · b + c in one instruction with one rounding at the end, instead of two. GPUs use it everywhere; it's why their last digits differ from the CPU's.
- **Amdahl's law**: speeding up one part of a job by any amount can't make the whole job faster than the time the other parts take. If 75% of a step is matmul, a perfect GPU matmul gives at most 4x.
- **profiler**: a tool that measures where a program's time goes, so you speed up the part that matters.
- **LayerNorm**: rescale each token's vector to mean 0 and spread 1, then apply a learned scale and shift.
- **GELU**: x · Φ(x), a smooth version of ReLU. "Exact" uses erf; the "tanh" form approximates it.
- **erf**: the error function, 2/√π · ∫₀ˣ e^(−t²) dt. Φ(x) = (1 + erf(x/√2)) / 2.
- **causal mask**: forbids each position from looking at later ones, so the model can't read the answer.
- **residual**: adding a layer's input back onto its output (x + f(x)), so the gradient has a straight path back.
- **bits per character**: the loss measured in bits (nats ÷ ln 2): the average number of yes/no questions still needed to guess the next character.
- **unigram / bigram**: guessing a character from counts alone, or from counts of what followed the previous character.
- **temperature**: divide the scores by T before softmax when sampling. Low T plays safe, high T takes risks, 0 always takes the top choice.
- **tied head**: using the token table again as the output layer, instead of a separate one.
- **overfitting**: getting better on the training text while getting worse on text held out; learning the examples instead of the pattern.
- **dropout**: in training, zero each number with chance p and multiply the rest by 1/(1 − p) ("inverted"), so on average nothing changes; in eval mode, do nothing.
- **train / eval mode**: PyTorch's `model.train()` and `model.eval()`. A switch that only layers like dropout look at.
- **early stopping**: keep the parameters from the best held-out evaluation and use those, whatever happened after.
- **weight decay**: shrink every weight a little each step (AdamW: multiply by 1 − lr · wd), so weights the loss doesn't need fade away.
- **checkpoint**: a saved copy of every parameter, to go back to.
- **float64 reference**: the same computation in 64-bit floats, about 16 digits, used as the true answer when checking 32-bit results.
- **eps (in Adam)**: a tiny number added to √v so the division never blows up; it also sets how small a gradient must be before Adam stops amplifying it.
- **resident**: kept in GPU memory between ops, instead of copied in and out for each one.
- **command buffer**: Metal's list of work for the GPU. Fill it with many ops, hand it over once, wait once.
- **synchronise**: make the CPU wait until the GPU has finished everything handed to it (`torch.cuda.synchronize()`).
- **register blocking**: each thread (or CPU core) computes a small block of outputs, so every number it reads is used several times.
- **coalescing**: neighbouring GPU threads reading neighbouring addresses, so one memory transaction serves many of them.
- **trace**: a record of what a run did, written while it runs, to read back later.
- **varint**: a whole number in as few bytes as it needs, 7 bits a byte; 0 to 127 take one byte.
- **zigzag**: a way to store signed numbers as varints so small negatives stay small: 0, −1, 1, −2 become 0, 1, 2, 3.
- **interning**: writing a repeated string once with a number, then using the number.
- **span / claim / verdict**: a stretch of work with a start and an end; something a run says is true; a check's answer to a claim.
- **launch / wait**: handing work to the GPU and waiting for it to say it's done. It costs time even when the work is tiny (here about 0.2 ms each).

License: AGPL-3.0-or-later (see `LICENSE`).
