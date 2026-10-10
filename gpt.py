"""Lesson 1: a tiny GPT, from scratch, on one text file.

Run:   .venv/Scripts/python gpt.py                        (trains on the knot-loners chronicles by default)
       .venv/Scripts/python gpt.py --text some.txt --steps 3000

The whole idea in one sentence: show the model a chunk of text, ask it to guess the NEXT character at every position,
measure how wrong it was (the "loss"), and nudge every number inside it slightly in the direction that would have
made it less wrong. Repeat a few thousand times. That's all training is.
"""
import argparse, glob, math, os, time
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--text", default=None, help="a .txt/.md file; default = all .md files in ../math-genesis")
p.add_argument("--steps", type=int, default=2000)
p.add_argument("--ctx", type=int, default=128)      # how many characters the model can look back at
p.add_argument("--width", type=int, default=192)    # size of each character's "meaning vector"
p.add_argument("--layers", type=int, default=4)
p.add_argument("--heads", type=int, default=6)
args = p.parse_args()
sys.stdout.reconfigure(encoding="utf-8")
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)

# ---- 1. data: text -> numbers --------------------------------------------------------------------------------
# A model only sees numbers, so give every distinct character an ID (a "tokenizer", the simplest possible one).
if args.text:
    text = open(args.text, encoding="utf-8").read()
else:
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "math-genesis")
    text = "\n\n".join(open(f, encoding="utf-8").read() for f in sorted(glob.glob(os.path.join(root, "**", "*.md"), recursive=True)))
chars = sorted(set(text)); V = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(chars[i] for i in ids)
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data)); train, val = data[:n], data[n:]   # hold 10% back to check it isn't just memorising
print(f"{len(text):,} characters, {V} distinct, device={dev}")

def batch(split, B=32):
    d = train if split == "train" else val
    ix = torch.randint(len(d) - args.ctx - 1, (B,))
    x = torch.stack([d[i:i + args.ctx] for i in ix])          # input:  characters i .. i+ctx-1
    y = torch.stack([d[i + 1:i + args.ctx + 1] for i in ix])  # target: the SAME text shifted one to the left
    return x.to(dev), y.to(dev)

# ---- 2. the model ---------------------------------------------------------------------------------------------
class Attention(nn.Module):
    """Each position asks a question (query), every earlier position offers a label (key) and some content (value).
    Positions whose label matches the question get listened to more. The 'causal mask' forbids peeking ahead."""
    def __init__(s, w, h):
        super().__init__(); s.h = h; s.qkv = nn.Linear(w, 3 * w); s.out = nn.Linear(w, w)
    def forward(s, x):
        B, T, W = x.shape
        q, k, v = s.qkv(x).split(W, dim=2)
        q, k, v = (t.view(B, T, s.h, W // s.h).transpose(1, 2) for t in (q, k, v))   # several heads look in parallel
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return s.out(y.transpose(1, 2).reshape(B, T, W))

class Block(nn.Module):
    """One layer = 'look around' (attention) then 'think about what you saw' (a small 2-layer network)."""
    def __init__(s, w, h):
        super().__init__()
        s.n1, s.att, s.n2 = nn.LayerNorm(w), Attention(w, h), nn.LayerNorm(w)
        s.mlp = nn.Sequential(nn.Linear(w, 4 * w), nn.GELU(), nn.Linear(4 * w, w))
    def forward(s, x):
        x = x + s.att(s.n1(x))      # the "+ x" (residual) lets information skip a layer: makes deep nets trainable
        return x + s.mlp(s.n2(x))

class GPT(nn.Module):
    def __init__(s):
        super().__init__()
        s.tok = nn.Embedding(V, args.width)          # character ID -> vector of numbers (learned)
        s.pos = nn.Embedding(args.ctx, args.width)   # position -> vector (so it knows WHERE each character is)
        s.blocks = nn.Sequential(*[Block(args.width, args.heads) for _ in range(args.layers)])
        s.norm = nn.LayerNorm(args.width)
        s.head = nn.Linear(args.width, V)            # vector -> a score for every possible next character
    def forward(s, idx, targets=None):
        T = idx.shape[1]
        x = s.tok(idx) + s.pos(torch.arange(T, device=idx.device))
        logits = s.head(s.norm(s.blocks(x)))
        loss = None if targets is None else F.cross_entropy(logits.view(-1, V), targets.view(-1))
        return logits, loss
    @torch.no_grad()
    def generate(s, idx, n, temp=0.8):
        for _ in range(n):
            logits, _ = s(idx[:, -args.ctx:])
            probs = F.softmax(logits[:, -1] / temp, dim=-1)       # scores -> probabilities
            idx = torch.cat([idx, torch.multinomial(probs, 1)], 1)  # roll the dice, append, repeat
        return idx

model = GPT().to(dev)
print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters (GPT-3 has 175,000M)")
# a random model guesses uniformly among V characters: its loss starts near ln(V)
print(f"loss of pure guessing = ln({V}) = {math.log(V):.2f}")

# ---- 3. training ----------------------------------------------------------------------------------------------
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
t0 = time.time()
for step in range(args.steps + 1):
    if step % 250 == 0:
        model.eval()
        with torch.no_grad():
            lv = sum(model(*batch("val"))[1].item() for _ in range(10)) / 10
        sample = decode(model.generate(torch.zeros((1, 1), dtype=torch.long, device=dev), 120)[0].tolist())
        print(f"\nstep {step:5d}  val loss {lv:.3f}  ({time.time() - t0:.0f}s)\n  sample: {sample!r}")
        model.train()
    x, y = batch("train")
    _, loss = model(x, y)
    opt.zero_grad(); loss.backward(); opt.step()   # backward() = calculus: which way should each number move?

torch.save(model.state_dict(), "gpt.pt")
print("\n--- final sample ---\n" + decode(model.generate(torch.zeros((1, 1), dtype=torch.long, device=dev), 600)[0].tolist()))
