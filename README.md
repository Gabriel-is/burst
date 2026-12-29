# burst

PyTorch's core, rebuilt from scratch in Rust with no outside libraries: tensors with real storage,
shapes, strides and views; broadcasting; reverse-mode autograd; layers and optimizers (SGD, AdamW);
hand-written CPU and Metal GPU kernels; mixture-of-experts routing; and a small GPT that trains on
this repo's own text. It is written as a numbered sequence of lessons, each one adding a piece,
explaining what it does, and checking it against PyTorch and against float64 arithmetic. That makes
it two things at once: a way to learn what a tensor framework actually does underneath, and a
research tool for experiments where PyTorch gets in the way.

On top of the framework sits the part that makes it usable for research rather than only for
reading: a deterministic mode that pins what can be pinned, refuses what would diverge silently, and
measures the two things it cannot pin (differing shapes, and CPU versus GPU), snapshots
that save a full run and restore it bit-identically — including branching one saved state into
several continuations — named taps for reading and modifying activations mid-forward-pass, and
trajectory recording that streams intermediate states to disk. Each has a runnable example in
[`rust/examples/`](rust/examples/).

The Rust library is in [`rust/`](rust/README.md), and that is the main body of work. The Python
files at the top level are the earlier experiments this project grew out of: a tiny GPT, a grokking
run, and the interpretability pass that found the model inventing clock arithmetic.

## The Python experiments (where this started)

### Setup (done once)
```
python -m venv .venv
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
```
GPU: RTX 3090 (24 GB), more than enough for everything here.

### Lessons
1. **`gpt.py`**: a tiny GPT trained on one text file (the knot-loners chronicles by default). Watch the loss fall
   from "pure guessing" and the samples turn from noise into words into almost-sentences.
2. **`grok.py`**: the zero-prior mind: a two-token transformer (one attention layer and an MLP, not the
   character GPT above) trained only on operation tables from an alien world (`a ⊛ b = c`).
   Hold some cells back and see whether it learns the *rule* or just memorises. This is the "grokking" setup
   (Power et al. 2022).
3. **`interpret.py`**: opening the model up. The grokked model (lawful world (2a+3b) mod 97, grokked at step
   37,500, so past `grok.py`'s 12,000-step default — it needs a longer `--steps` than that) puts **87% of its
   number-embedding energy into 5 of 48 Fourier frequencies**: it represents numbers as
   points on circles ("clock arithmetic"), invented from scratch. The control model, trained on a random table,
   spreads energy evenly (13%, against 10% for an even spread). This matches Nanda et al. 2023.
   - **Heat:** the GPU guard paused training 28–29 times at 75 °C (it cooled to about 47 °C and resumed each time).
     Runs took about 16 min instead of 7, and the GPU never went past 75 °C.

### Words you'll see
- **parameter**: one adjustable number inside the model. Training = adjusting them all.
- **loss**: how wrong the guesses were. Lower is better. Pure guessing over V characters gives ln(V).
- **train / validation**: the model learns from train; val is held back to catch memorising.
- **attention**: each position decides which earlier positions to "listen to".
- **temperature**: how adventurous sampling is (low = safe and repetitive, high = wild).

Further reading: Karpathy, "Let's build GPT: from scratch, in code, spelled out" (YouTube), and his `nanoGPT`
repo. `gpt.py` follows the same structure, written fresh with comments for this project.
