"""Lesson 16: the PyTorch side of the side-by-side.

burst has no dependencies, so it can't call PyTorch. Instead this script runs the same
computations in PyTorch once and writes every input, output and gradient to a text file,
tests/fixtures/pytorch.txt. The Rust tests (tests/lesson16.rs) read that file, load the same
inputs into burst, and compare.

Each case is run twice in PyTorch: in float32 (what burst uses) and in float64, which serves
as the "true" answer. That way the comparison isn't just "do they agree" but "is burst as
close to the truth as PyTorch is".

Run (needs torch; nothing in the crate needs it):
    uv venv --python 3.12 /tmp/burst-torch
    VIRTUAL_ENV=/tmp/burst-torch uv pip install torch --index-url https://download.pytorch.org/whl/cpu
    /tmp/burst-torch/bin/python pytorch/reference.py
"""
import math, os
import torch
import torch.nn.functional as F

torch.manual_seed(16)
torch.set_num_threads(1)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "fixtures", "pytorch.txt")
lines = [f"# written by pytorch/reference.py with torch {torch.__version__}; do not edit"]


def put(name, t):
    """One line per array: name, shape, values. float32 values are written in the fewest
    digits that read back to the same float32; float64 ones to 10 significant digits, plenty
    for a reference that is compared at float32's 7."""
    t = t.detach()
    shape = "x".join(str(s) for s in t.shape) or "1"
    if t.dtype == torch.float64:
        vals = " ".join(f"{v:.10g}" for v in t.reshape(-1).tolist())
    else:
        vals = " ".join(str(x) for x in t.to(torch.float32).reshape(-1).numpy())
    lines.append(f"{name} {shape} {vals}")


def run_both(name, inputs, f):
    """inputs: dict of float32 tensors (all get gradients). f(dict) -> scalar loss.
    Writes inputs, then loss and every gradient in f32 and in f64."""
    for k, v in inputs.items():
        put(f"{name}.in.{k}", v)
    for tag, dt in (("f32", torch.float32), ("f64", torch.float64)):
        xs = {k: v.to(dt).clone().requires_grad_(True) for k, v in inputs.items()}
        loss = f(xs)
        loss.backward()
        put(f"{name}.{tag}.loss", loss.reshape(1))
        for k, v in xs.items():
            put(f"{name}.{tag}.grad.{k}", v.grad)


# ---------- 1. element-wise ops, broadcasting, softmax, cross-entropy ----------
targets = torch.tensor([2, 0, 3])
put("ops.targets", targets.float())
def ops(p):
    x, y = p["x"], p["y"]
    b = (x * y).tanh()                       # y [4] broadcasts over x [3, 4]
    c = x.exp() / (y * y).exp()
    d = (b + c).softmax(dim=-1)
    logits = b * c + d.log() - x.pow(3) * 0.1
    return F.cross_entropy(logits, targets) + x.relu().sum(dim=0).mean() + (x / (y * y + 1)).sum()
run_both("ops", {"x": torch.randn(3, 4), "y": torch.randn(4)}, ops)

# ---------- 2. LayerNorm and both GELUs ----------
r = torch.randn(5, 8)
put("norm.r", r)
def norm(p):
    h = F.layer_norm(p["x"], (8,), p["w"], p["b"], eps=1e-5)
    rr = r.to(h.dtype)
    return (F.gelu(h) * rr).sum() + (F.gelu(h * 2, approximate="tanh") * rr.flip(0)).sum()
run_both("norm", {"x": torch.randn(5, 8) * 3 + 1, "w": 1 + 0.3 * torch.randn(8), "b": 0.3 * torch.randn(8)}, norm)

# ---------- 3. a whole GPT, laid out exactly like burst::gpt::Gpt ----------
V, CTX, W, L, H = 7, 6, 8, 2, 2
B, T = 2, 6


def gpt_shapes(tied):
    """burst's Gpt::parameters() order. "scale" = a LayerNorm weight."""
    s = [((V, W), "matrix"), ((CTX, W), "matrix")]
    for _ in range(L):
        s += [((W,), "scale"), ((W,), "bias"), ((3 * W, W), "matrix"), ((3 * W,), "bias"), ((W, W), "matrix"), ((W,), "bias"),
              ((W,), "scale"), ((W,), "bias"), ((4 * W, W), "matrix"), ((4 * W,), "bias"), ((W, 4 * W), "matrix"), ((W,), "bias")]
    s += [((W,), "scale"), ((W,), "bias")]
    if not tied:
        s += [((V, W), "matrix"), ((V,), "bias")]
    return s


def gpt_init(tied):
    # Not PyTorch's default start: LayerNorm 1 and 0 and zero biases would hide mistakes in
    # their gradients. Everything gets random values of a sensible size instead.
    ps = []
    for shape, kind in gpt_shapes(tied):
        if kind == "scale":
            ps.append(1 + 0.2 * torch.randn(shape))
        elif kind == "bias":
            ps.append(0.2 * torch.randn(shape))
        else:
            ps.append(torch.randn(shape) / math.sqrt(shape[1]))
    return ps


def gpt_forward(ps, ids, tied):
    x = ps[0][ids] + ps[1][:T]                          # [B, T, W]
    i = 2
    for _ in range(L):
        ln1w, ln1b, qw, qb, ow, ob, ln2w, ln2b, fw, fb, pw, pb = ps[i:i + 12]
        i += 12
        h = F.layer_norm(x, (W,), ln1w, ln1b, eps=1e-5)
        q, k, v = F.linear(h, qw, qb).split(W, dim=2)
        q, k, v = (t.reshape(B, T, H, W // H).transpose(1, 2) for t in (q, k, v))
        scores = q @ k.transpose(-1, -2) / math.sqrt(W // H)
        future = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
        att = scores.masked_fill(future, float("-inf")).softmax(-1) @ v
        x = x + F.linear(att.transpose(1, 2).reshape(B, T, W), ow, ob)
        h = F.layer_norm(x, (W,), ln2w, ln2b, eps=1e-5)
        x = x + F.linear(F.gelu(F.linear(h, fw, fb)), pw, pb)
    h = F.layer_norm(x, (W,), ps[i], ps[i + 1], eps=1e-5).reshape(B * T, W)
    return F.linear(h, ps[0]) if tied else F.linear(h, ps[i + 2], ps[i + 3])


ids = torch.randint(V, (B, T))
tgt = torch.randint(V, (B * T,))
put("gpt.ids", ids.float())
put("gpt.targets", tgt.float())
for tied in (False, True):
    name = "gpt_tied" if tied else "gpt"
    init = gpt_init(tied)
    def loss_fn(p, tied=tied):
        ps = [p[f"p{j:02}"] for j in range(len(p))]
        return F.cross_entropy(gpt_forward(ps, ids, tied), tgt)
    run_both(name, {f"p{j:02}": t for j, t in enumerate(init)}, loss_fn)
    if not tied:
        gpt_params = init

# ---------- 4. optimizers: 5 steps on the untied GPT, same batch every step ----------
for opt_name in ("adamw", "sgd"):
    for tag, dt in (("f32", torch.float32), ("f64", torch.float64)):
        ps = [t.to(dt).clone().requires_grad_(True) for t in gpt_params]
        if opt_name == "adamw":
            opt = torch.optim.AdamW(ps, lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.1)
        else:
            opt = torch.optim.SGD(ps, lr=0.1, momentum=0.9)
        losses = []
        for _ in range(5):
            opt.zero_grad()
            loss = F.cross_entropy(gpt_forward(ps, ids, False), tgt)
            loss.backward()
            losses.append(loss.item())
            opt.step()
        put(f"{opt_name}.{tag}.losses", torch.tensor(losses, dtype=torch.float64))
        for j, p in enumerate(ps):
            put(f"{opt_name}.{tag}.p{j:02}", p)

# ---------- 5. a parameter with no gradient at all ----------
# PyTorch's AdamW skips a parameter whose .grad is None: no decay either.
p = torch.full((3,), 2.0, requires_grad=True)
opt = torch.optim.AdamW([p], lr=0.1, weight_decay=0.01)
opt.step()
put("nograd.after", p)

with open(OUT, "w") as fh:
    fh.write("\n".join(lines) + "\n")
print(f"wrote {len(lines)} arrays, {os.path.getsize(OUT):,} bytes to {os.path.normpath(OUT)}")
