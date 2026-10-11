"""Lesson 3: open up the grokked model. How did a mind with no math prior solve a ⊛ b = (2a + 3b) mod 97?

Hypothesis from the research (Nanda et al. 2023, "Progress measures for grokking via mechanistic interpretability"):
a small transformer that groks modular arithmetic secretly represents each number as points on circles,
cos(2πka/P) and sin(2πka/P) for a few "key frequencies" k, and combines them with trig identities. Clock arithmetic,
invented from scratch.

Test: put the token embeddings back in TRUE number order (the world scrambled token ids, so the model never saw the
order) and take a Fourier transform. If the energy concentrates in a handful of frequencies, the model built circles.

Run:   .venv/Scripts/python grok.py --worlds lawful --frac 0.5 --steps 50000 --save grok_lawful.pt
       .venv/Scripts/python grok.py --worlds random --frac 0.5 --steps 50000 --save grok_random.pt
       .venv/Scripts/python interpret.py grok_lawful.pt grok_random.pt
"""
import sys, math
import torch

sys.stdout.reconfigure(encoding="utf-8")

def spectrum(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    W = ck["model"]["emb.weight"]            # [P, width]: one learned vector per token
    P, perm = ck["P"], ck["perm"]
    # token id perm[v] stands for number v -> reorder rows so row v is the embedding of the NUMBER v
    E = W[perm]                               # [P, width] in true number order
    F = torch.fft.rfft(E, dim=0)              # Fourier transform along the number axis
    power = (F.abs() ** 2).sum(dim=1)         # energy per frequency k = 0 .. P//2
    power[0] = 0                              # ignore the constant (mean) component
    frac = power / power.sum()
    top = torch.argsort(frac, descending=True)[:8]
    return ck["kind"], frac, top

for path in sys.argv[1:]:
    kind, frac, top = spectrum(path)
    k5 = frac[top[:5]].sum().item()
    print(f"\n=== {kind} world ({path}) ===")
    print(f"share of embedding energy in the top 5 of {len(frac) - 1} frequencies: {k5:.0%}"
          f"   (if energy were spread evenly: {5 / (len(frac) - 1):.0%})")
    for k in top[:6]:
        bar = "#" * int(frac[k].item() * 100)
        print(f"  frequency k={int(k):2d}  (a circle that turns {int(k)} times around the clock)  {frac[k].item():6.1%} {bar}")
