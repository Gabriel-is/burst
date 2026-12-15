# from-scratch

A small learning project: build and train language models from nothing, to see how the process actually works.
Anything useful gets carried into knot-loners' Mathlab later. (The planned "zero-prior mind" arm is a small model
that has never read human math.)

## Setup (done once)
```
python -m venv .venv
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
```
GPU: RTX 3090 (24 GB), more than enough for everything here.

## Lessons
1. **`gpt.py`**: a tiny GPT trained on one text file (the knot-loners chronicles by default). Watch the loss fall
   from "pure guessing" and the samples turn from noise into words into almost-sentences.
2. *(next)* The zero-prior mind: the same model trained only on operation tables from an alien world (`a ⊛ b = c`).
   Hold some cells back and see whether it learns the *rule* or just memorises. This is the "grokking" setup
   (Power et al. 2022).
3. **`interpret.py`**: opening the model up. The grokked model (lawful world (2a+3b) mod 97, grokked at step
   37,500) puts **87% of its number-embedding energy into 5 of 48 Fourier frequencies**: it represents numbers as
   points on circles ("clock arithmetic"), invented from scratch. The control model, trained on a random table,
   spreads energy evenly (13%, against 10% for an even spread). This matches Nanda et al. 2023.
   - **Heat:** the GPU guard paused training 28–29 times at 75 °C (it cooled to about 47 °C and resumed each time).
     Runs took about 16 min instead of 7, and the GPU never went past 75 °C.

4. **`rust/` (burst)**: rebuilding PyTorch in Rust, one piece at a time. Lessons 1-4 so far: the tensor (strides,
   views, broadcasting), autograd on single numbers, then autograd on tensors with layers, SGD and AdamW. See `rust/README.md`.

## Words you'll see
- **parameter**: one adjustable number inside the model. Training = adjusting them all.
- **loss**: how wrong the guesses were. Lower is better. Pure guessing over V characters gives ln(V).
- **train / validation**: the model learns from train; val is held back to catch memorising.
- **attention**: each position decides which earlier positions to "listen to".
- **temperature**: how adventurous sampling is (low = safe and repetitive, high = wild).

Further reading: Karpathy, "Let's build GPT: from scratch, in code, spelled out" (YouTube), and his `nanoGPT`
repo. `gpt.py` follows the same structure, written fresh with comments for this project.
