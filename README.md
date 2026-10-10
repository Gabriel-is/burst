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
3. *(later)* Opening it up: what did it learn inside? (mechanistic interpretability, e.g. Nanda et al. 2023 on
   modular addition)

## Words you'll see
- **parameter**: one adjustable number inside the model. Training = adjusting them all.
- **loss**: how wrong the guesses were. Lower is better. Pure guessing over V characters gives ln(V).
- **train / validation**: the model learns from train; val is held back to catch memorising.
- **attention**: each position decides which earlier positions to "listen to".
- **temperature**: how adventurous sampling is (low = safe and repetitive, high = wild).

Further reading: Karpathy, "Let's build GPT: from scratch, in code, spelled out" (YouTube), and his `nanoGPT`
repo. `gpt.py` follows the same structure, written fresh with comments for this project.
