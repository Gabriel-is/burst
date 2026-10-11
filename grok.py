"""Lesson 2: the zero-prior mind. Does a tiny model learn the RULE of an alien world, or just memorise?

World: P things (numbered 0..P-1, but the model only sees them as arbitrary tokens, so no arithmetic prior at all).
A combination rule a ⊛ b = c. The model sees some fraction of all P*P facts and must predict the rest.

Two worlds, same size, same training:
  lawful  : a ⊛ b = (2a + 3b) mod P   (obeys a hidden law, the medial law (x⊛y)⊛(z⊛w) = (x⊛z)⊛(y⊛w),
            but is neither commutative nor associative)
  random  : every cell an independent random value (no rule exists; memorising is the only option)

If the lawful world's held-out accuracy climbs to ~100% while the random world's stays at chance (1/P), the model
found structure nobody told it about. The interesting part is WHEN: often long after it has memorised the training
facts ("grokking", Power et al. 2022).

Run:   .venv/Scripts/python grok.py                   (about 2 minutes on a 3090)
       .venv/Scripts/python grok.py --frac 0.3 --steps 20000
"""
import argparse, sys, time
import torch, torch.nn as nn, torch.nn.functional as F
from gpu_guard import Guard

sys.stdout.reconfigure(encoding="utf-8")
p = argparse.ArgumentParser()
p.add_argument("--P", type=int, default=97)
p.add_argument("--frac", type=float, default=0.4, help="fraction of the table shown in training")
p.add_argument("--steps", type=int, default=12000)
p.add_argument("--worlds", default="lawful,random")
p.add_argument("--save", default="")
p.add_argument("--wd", type=float, default=1.0, help="weight decay: a pressure toward simple solutions")
args = p.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
P = args.P

def world(kind, seed=0):
    g = torch.Generator().manual_seed(seed)
    a, b = torch.meshgrid(torch.arange(P), torch.arange(P), indexing="ij")
    c = (2 * a + 3 * b) % P if kind == "lawful" else torch.randint(P, (P, P), generator=g)
    perm = torch.randperm(P, generator=g)          # scramble token ids so "numbers" carry no meaning
    X = torch.stack([perm[a.flatten()], perm[b.flatten()]], 1)
    Y = perm[c.flatten()]
    idx = torch.randperm(P * P, generator=g); k = int(args.frac * P * P)
    return (X[idx[:k]].to(dev), Y[idx[:k]].to(dev)), (X[idx[k:]].to(dev), Y[idx[k:]].to(dev)), perm

class Tiny(nn.Module):
    """Two-token transformer: embed a and b, one attention layer + MLP, predict c from the last position."""
    def __init__(s, w=128, heads=4):
        super().__init__()
        s.emb = nn.Embedding(P, w); s.pos = nn.Parameter(torch.randn(2, w) * 0.02)
        s.att = nn.MultiheadAttention(w, heads, batch_first=True)
        s.mlp = nn.Sequential(nn.Linear(w, 4 * w), nn.ReLU(), nn.Linear(4 * w, w))
        s.out = nn.Linear(w, P)
    def forward(s, X):
        h = s.emb(X) + s.pos
        h = h + s.att(h, h, h, need_weights=False)[0]
        h = h + s.mlp(h)
        return s.out(h[:, -1])

def train(kind):
    torch.manual_seed(0)
    (Xtr, Ytr), (Xte, Yte), perm = world(kind)
    guard = Guard(log=lambda m: print(m, flush=True))
    m = Tiny().to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=args.wd, betas=(0.9, 0.98))
    acc = lambda X, Y: (m(X).argmax(-1) == Y).float().mean().item()
    t0, memorised_at, grokked_at = time.time(), None, None
    print(f"\n=== {kind} world: {len(Ytr)} facts shown, {len(Yte)} hidden, chance = {1 / P:.1%} ===")
    for step in range(args.steps + 1):
        if step % 200 == 0: guard.check()             # GPU heat guard: pause >= 75C, abort >= 83C
        loss = F.cross_entropy(m(Xtr), Ytr)          # the whole training set every step (it's small)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % (500 if args.steps <= 20000 else 2500) == 0:
            with torch.no_grad(): tr, te = acc(Xtr, Ytr), acc(Xte, Yte)
            if memorised_at is None and tr > 0.99: memorised_at = step
            if grokked_at is None and te > 0.95: grokked_at = step
            bar = "#" * int(te * 40)
            print(f"step {step:6d}  shown-facts acc {tr:6.1%}  HIDDEN-facts acc {te:6.1%}  {bar}")
    print(f"memorised the shown facts at step {memorised_at}; generalised to hidden facts at step {grokked_at} "
          f"({time.time() - t0:.0f}s); hottest GPU {guard.max_seen}C, heat pauses {guard.pauses}")
    if args.save: torch.save({"model": m.state_dict(), "perm": perm, "P": P, "kind": kind}, args.save)

for kind in args.worlds.split(","):
    train(kind)
