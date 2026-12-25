"""D07 — effective dimensionality (participation ratio). Preregistered in PREREG.md.

  ~/Projects/daughter-eim1/.venv/bin/python analyze.py 2>/dev/null | tee output.txt

Every number the brief quotes is printed here.
"""
import os
import sys
import time

sys.dont_write_bytecode = True      # leave no .pyc files outside the run dir
LANE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, LANE)
from tools.common import load, poem  # noqa: E402

import torch  # noqa: E402
from daughter import rms_norm  # noqa: E402  (common.py puts the model home on sys.path)

torch.set_grad_enabled(False)
START = time.time()
m = load()
W, CFG = m.W, m.c
DEPTHS = ["input", "after layer 0", "after layer 1", "final"]
FIXED = "~今夜的月色真好，我想你。~春風吹落梨花雪，你在哪裏？"
TOL = 1e-6


# ---------- forward(), reimplemented from daughter.py so that x can be recorded ----------
def layer(x, l, swap=False):
    """One layer. swap=True is the deliberate mistake used as the gate's control."""
    h, add = rms_norm(x), 0
    for i in range(CFG["heads"]):
        n = f"layers.{l}.heads.{i}"
        a = m._scores(h, n, 1 - i if swap else i).softmax(-1)
        add = add + a @ (h @ W[n + ".v"].T) @ W[n + ".o"].T
    x = x + add
    act = (rms_norm(x) @ W[f"layers.{l}.first"].T).relu()
    return x + act @ W[f"layers.{l}.second"].T


def readout(final, ids):
    """Final normalised state -> log-probabilities (vocabulary + copying)."""
    T = ids.shape[1]
    logits = final @ m.unembed.T + W["bias"][:T]
    both = torch.cat([logits, m._scores(final, "pointer", CFG["heads"])], -1).softmax(-1)
    p, copy = both[..., : CFG["vocab"]], both[..., CFG["vocab"]:]
    copied = torch.zeros_like(p).scatter_add_(2, ids[:, None, :].expand(-1, T, -1), copy)
    return (p + copied).log()


def states(ids, swap=False):
    """ids [1, T] -> residual stream [1, T, 128] at the four depths, and the log-probs."""
    x = m.embed[ids]
    rec = {"input": x}
    for l in range(CFG["layers"]):
        x = layer(x, l, swap)
        rec[f"after layer {l}"] = x
    rec["final"] = rms_norm(x)
    return rec, readout(rec["final"], ids)


def gap(a, b):
    assert torch.isfinite(a).all() and torch.isfinite(b).all(), "non-finite log-probs"
    return float((a - b).abs().max())


# ---------- participation ratio ----------
formula_gap = 0.0


def eigen(X):
    """Covariance eigenvalues of the rows of X, largest first, plus the covariance."""
    X = X - X.mean(0)
    C = X.T @ X / (len(X) - 1)
    return torch.linalg.eigvalsh(C).clamp_min(0).flip(0), C


def pr(X):
    global formula_gap
    lam, C = eigen(X)
    value = float(lam.sum() ** 2 / lam.pow(2).sum())
    check = float(C.trace() ** 2 / C.pow(2).sum())
    formula_gap = max(formula_gap, abs(value - check) / check)
    return value


def shape_of(X):
    """Top-axis share of variance, axes needed for 50% and for 90% of the variance."""
    lam, _ = eigen(X)
    share = lam / lam.sum()
    cum = share.cumsum(0)
    return float(share[0]), int((cum < 0.5).sum()) + 1, int((cum < 0.9).sum()) + 1


def context_share(X, chars):
    """Share of variance left within a character (degrees-of-freedom corrected)."""
    n = len(X)
    uniq, inv = chars.unique(return_inverse=True)
    k = len(uniq)
    mu = torch.zeros(k, X.shape[1], dtype=X.dtype).index_add_(0, inv, X)
    mu = mu / inv.bincount(minlength=k)[:, None]
    ssw = (X - mu[inv]).pow(2).sum() / (n - k)
    sst = (X - X.mean(0)).pow(2).sum() / (n - 1)
    return float(ssw / sst)


def mean(v):
    return sum(v) / len(v)


def abort(why):
    print(f"GATE FAILED: {why} -> abort, no verdict")
    sys.exit(1)


# ---------- gate ----------
print("=" * 72)
print("D07 — effective dimensionality (participation ratio, PR)")
print("=" * 72)
print()
print("gate (rules from PREREG.md):")
fixed = torch.tensor([m.encode(FIXED)])
assert (fixed != 1).all(), "fixed text contains an unknown character"
stock = m.forward(fixed)
rec, lp = states(fixed)
d1 = gap(lp, stock)
print(f"  1. fixed input ({fixed.shape[1]} chars): max abs log-prob diff vs stock = {d1:.3e}")
if not d1 < TOL:
    abort("reimplementation differs from stock forward")

long_ids = torch.tensor([(m.encode(FIXED) * 8)[: CFG["period"]]])
d2 = gap(states(long_ids)[1], m.forward(long_ids))
print(f"  2. full context ({long_ids.shape[1]} chars): max abs diff = {d2:.3e}")
if not d2 < TOL:
    abort("reimplementation differs from stock forward at full context")

from_l0 = readout(rms_norm(layer(rec["after layer 0"], 1)), fixed)
from_l1 = readout(rms_norm(rec["after layer 1"]), fixed)
d3 = max(gap(from_l0, stock), gap(from_l1, stock))
print(f"  3. recorded states fed back in: max abs diff = {d3:.3e}")
if not d3 < TOL:
    abort("recorded states are not the ones the model uses")

d4 = gap(states(fixed, swap=True)[1], stock)
print(f"  4. control, position biases swapped between heads: max abs diff = {d4:.3e}")
if not d4 > TOL:
    abort("the gate cannot detect a wrong forward")

one = torch.tensor([m.encode(poem(m, 1))])
full = states(one)[0]
d5 = 0.0
for t in range(1, one.shape[1] + 1):
    part = states(one[:, :t])[0]
    d5 = max(d5, max(gap(part[d][0, -1], full[d][0, t - 1]) for d in DEPTHS))
print(f"  5. seed 1, prefix by prefix vs one full pass: max abs state diff = {d5:.3e}")
if not d5 < TOL:
    abort("full-pass states differ from the states she had while writing")

axes = torch.eye(128, dtype=torch.float64)
ten = torch.cat([axes[:10], -axes[:10]])
line = torch.linspace(-1, 1, 50, dtype=torch.float64)[:, None] * axes[:1]
print(f"  6. PR of a cloud with 10 equal axes = {pr(ten):.6f}; PR of a line = {pr(line):.6f}")
if abs(pr(ten) - 10) > 1e-9 or abs(pr(line) - 1) > 1e-9:
    abort("participation ratio code is wrong")

# ---------- corpus: 100 poems, seeds 1..100; block 0 (seeds 1..10) is the main corpus ----------
blocks, block_ids, texts, d_all = [], [], [], 0.0
for b in range(10):
    keep, chars = {d: [] for d in DEPTHS}, []
    for seed in range(10 * b + 1, 10 * b + 11):
        text = poem(m, seed)
        texts.append(text)
        ids = torch.tensor([m.encode(text)])
        rec, lp = states(ids)
        d_all = max(d_all, gap(lp, m.forward(ids)))
        for d in DEPTHS:
            keep[d].append(rec[d][0])
        chars.append(ids[0])
    blocks.append({d: torch.cat(v) for d, v in keep.items()})
    block_ids.append(torch.cat(chars))
print(f"  2b. all {len(texts)} poems: max abs log-prob diff vs stock = {d_all:.3e}")
if not d_all < TOL:
    abort("reimplementation differs from stock forward on a poem")

main, main_ids = blocks[0], block_ids[0]
n_main, distinct = len(main_ids), len(main_ids.unique())
counts = main_ids.bincount(minlength=384)
top = counts.argsort(descending=True)[:6].tolist()
print()
print(f"main corpus: 10 poems (seeds 1..10, temp 0.85), {n_main} states per depth, "
      f"{distinct} distinct characters of 384")
print("  most frequent: " + ", ".join(
    f"{m.vocab[i]} {100 * int(counts[i]) / n_main:.1f}%" for i in top)
    + f"; together {100 * int(counts[top].sum()) / n_main:.1f}%")

# ---------- (a) the dictionary ----------
E = m.embed
pr_table = pr(E)
centred = E - E.mean(0)
length = centred.norm(dim=1, keepdim=True)
null_table, null_poem = [], []
for s in range(1000, 1020):
    g = torch.Generator().manual_seed(s)
    R = torch.randn(384, 128, generator=g, dtype=torch.float64)
    R = R / R.norm(dim=1, keepdim=True) * length
    null_table.append(pr(R))
    null_poem.append(pr(R[main_ids]))
nt, np_ = mean(null_table), mean(null_poem)

print()
print("(a) dictionary: PR over the 384 characters (width 128)")
print(f"  embedding table:              PR {pr_table:.1f}")
print(f"  null, random directions with her row lengths (20 draws): mean {nt:.1f} "
      f"(min {min(null_table):.1f}, max {max(null_table):.1f})")
print(f"  reference, plain Gaussian table of this shape (formula): "
      f"{383 * 128 / (383 + 128):.1f}")
print(f"  table / null = {pr_table / nt:.2f}")
print(f"  row length after centring: min {float(length.min()):.2f}, "
      f"median {float(length.median()):.2f}, max {float(length.max()):.2f}")
s1, n50, n90 = shape_of(E)
print(f"  top axis {100 * s1:.1f}% of variance; 50% in {n50} axes; 90% in {n90} axes")

word, desc = W["input.word"].T, (W["input.meaning"] @ W["descriptors"]).T
var = lambda X: float((X - X.mean(0)).pow(2).sum())
print("  what it is made of (S2):")
print(f"    free vector (input.word):   PR {pr(word):.1f}, {100 * var(word) / var(E):.1f}% of variance")
print(f"    descriptor projection:      PR {pr(desc):.1f}, {100 * var(desc) / var(E):.1f}% of variance")
print(f"    overlap between the two:    {100 * (1 - (var(word) + var(desc)) / var(E)):.1f}% of variance")
print(f"    raw descriptors (fixed):    PR {pr(W['descriptors'].T):.1f}")
print(f"  output table (unembed):       PR {pr(m.unembed):.1f}")

# ---------- (b) hidden states on poems ----------
print()
print(f"(b) hidden states on the 10 poems ({n_main} states per depth)")
print("  depth          PR     PR after rms_norm   top axis   axes for 50%   axes for 90%   context share")
P = {}
for d in DEPTHS:
    X = main[d]
    P[d] = pr(X)
    s1, n50, n90 = shape_of(X)
    print(f"  {d:<13s} {P[d]:5.1f}   {pr(rms_norm(X)):10.1f}   {100 * s1:14.1f}%   "
          f"{n50:8d}   {n90:12d}   {100 * context_share(X, main_ids):12.1f}%")
print(f"  poem null at the input (random directions, same characters, 20 draws): "
      f"mean {np_:.1f} (min {min(null_poem):.1f}, max {max(null_poem):.1f})")
print(f"  input / null = {P['input'] / np_:.2f}")
print(f"  relative to the input: after layer 0 x{P['after layer 0'] / P['input']:.2f}, "
      f"after layer 1 x{P['after layer 1'] / P['input']:.2f}, "
      f"final x{P['final'] / P['input']:.2f}")

# ---------- S1: replication ----------
print()
print("(S1) ten disjoint blocks of 10 poems (seeds 1..100)")
BP = [{d: pr(b[d]) for d in DEPTHS} for b in blocks]
for d in DEPTHS:
    v = [b[d] for b in BP]
    pooled = pr(torch.cat([b[d] for b in blocks]))
    print(f"  {d:<13s} mean {mean(v):5.1f}   min {min(v):5.1f}   max {max(v):5.1f}   "
          f"all 100 poems pooled {pooled:5.1f}")
h2 = lambda b: all(b[d] <= 32 for d in DEPTHS)
h3 = lambda b: all(b[d] >= 1.10 * b["input"] for d in ("after layer 0", "after layer 1"))
print(f"  blocks meeting H2: {sum(map(h2, BP))} of 10; blocks meeting H3: {sum(map(h3, BP))} of 10")
for d in ("after layer 0", "after layer 1"):
    r = [b[d] / b["input"] for b in BP]
    print(f"  {d} / input: mean {mean(r):.2f}, min {min(r):.2f}, max {max(r):.2f}")

# ---------- verdict ----------
print()
print(f"PR formula cross-check (eigenvalues vs trace): max relative gap {formula_gap:.1e}")
if not formula_gap < 1e-9:
    abort("the two PR formulas disagree")
H1, H2, H3 = 30 <= pr_table <= 75, h2(P), h3(P)
none = abs(pr_table / nt - 1) <= 0.10 and abs(P["input"] / np_ - 1) <= 0.10
print()
print("prediction check (rules from PREREG.md):")
print(f"  H1  30 <= PR(embed) = {pr_table:.1f} <= 75 ? {H1}")
print(f"  H2  PR <= 32 at all four depths (max {max(P.values()):.1f}) ? {H2}")
print(f"  H3  after layer 0 and after layer 1 both >= 1.10 x input "
      f"({P['after layer 0'] / P['input']:.2f}, {P['after layer 1'] / P['input']:.2f}) ? {H3}")
print(f"  both within 10% of their nulls ({pr_table / nt:.2f}, {P['input'] / np_:.2f}) ? {none}")
held = sum((H1, H2, H3))
verdict = ("NO STRUCTURE" if none else "SUPPORTED" if held == 3
           else "PARTIALLY SUPPORTED" if held else "REFUTED")
print(f"  verdict: {verdict}")

# ---------- EXPLORATORY: added after the first run, see PREREG.md "Deviations" ----------
print()
print("-" * 72)
print("EXPLORATORY (post hoc, not preregistered, no effect on the verdict)")
print("-" * 72)


def row(v):
    return " -> ".join(f"{x:.1f}" for x in v)


# E1: does the rise come from context, or from re-encoding the character itself?
alone = states(torch.arange(384)[:, None])[0]       # every character run on its own, T = 1
solo = [[pr(alone[d][:, 0][c]) for d in DEPTHS] for c in block_ids]
print("PR by depth: " + " / ".join(DEPTHS))
print(f"  E1 in context (as above):               {row([P[d] for d in DEPTHS])}")
print(f"  E1 same characters, context removed:    {row(solo[0])}")
print(f"     context removed, mean of 10 blocks:  {row([mean(v) for v in zip(*solo)])}")


def split(X, chars):
    """X = mean state of its character + what context adds."""
    uniq, inv = chars.unique(return_inverse=True)
    mu = torch.zeros(len(uniq), X.shape[1], dtype=X.dtype).index_add_(0, inv, X)
    mu = mu / inv.bincount(minlength=len(uniq))[:, None]
    return mu[inv], X - mu[inv]


parts = {d: split(main[d], main_ids) for d in DEPTHS}
print(f"  E1 character-mean part of the states:   {row([pr(parts[d][0]) for d in DEPTHS])}")
print(f"  E1 context part (input has none):       {row([pr(parts[d][1]) for d in DEPTHS[1:]])}")

# E3: is the rise only the full stop's dominance fading?
stop = m.id["。"]
no_stop = [pr(main[d][main_ids != stop]) for d in DEPTHS]
print(f"  E3 without the 。 positions (n={int((main_ids != stop).sum())}):   {row(no_stop)}")
print(f"     ratios to the input: {no_stop[1] / no_stop[0]:.2f}, {no_stop[2] / no_stop[0]:.2f}, "
      f"{no_stop[3] / no_stop[0]:.2f}")
normed = [pr(rms_norm(main[d])) for d in DEPTHS]
print(f"  E3 after rms_norm at every depth:       {row(normed)}")
print(f"     ratios to the input: {normed[1] / normed[0]:.2f}, {normed[2] / normed[0]:.2f}, "
      f"{normed[3] / normed[0]:.2f}")

# E2: what is the top axis at each depth?
print("  E2 top axis: r² with 'the current / next character is c' (best c among those seen >= 20 times)")
frequent = [i for i in range(384) if int(counts[i]) >= 20]


def r2(score, flag):
    s, f = score - score.mean(), flag.double() - flag.double().mean()
    return float((s * f).sum() ** 2 / (s.pow(2).sum() * f.pow(2).sum()))


grid = main_ids.reshape(10, -1)
for d in DEPTHS:
    X = main[d] - main[d].mean(0)
    axis = torch.linalg.eigh(X.T @ X)[1][:, -1]
    score = (X @ axis).reshape(10, -1)
    now = max((r2(score.flatten(), main_ids == i), m.vocab[i]) for i in frequent)
    nxt = max((r2(score[:, :-1].flatten(), grid[:, 1:].flatten() == i), m.vocab[i]) for i in frequent)
    print(f"     {d:<13s} current {now[1]} r² {now[0]:.2f}   next {nxt[1]} r² {nxt[0]:.2f}")

# E4: how much would ANY 128x128 projection squeeze the descriptors?
D = W["descriptors"].T
rand = []
for s in range(2000, 2020):
    g = torch.Generator().manual_seed(s)
    rand.append(pr(D @ torch.randn(128, 128, generator=g, dtype=torch.float64)))
print(f"  E4 descriptors through a random projection (20 draws): PR mean {mean(rand):.1f} "
      f"(min {min(rand):.1f}, max {max(rand):.1f}); hers {pr(desc):.1f}")

# E5: what a cosine between two characters is worth, given how few directions she uses
upper = torch.triu(torch.ones(384, 384, dtype=torch.bool), 1)


def cosines(X):
    U = X / X.norm(dim=1, keepdim=True)
    v = (U @ U.T)[upper]
    return f"mean {float(v.mean()):.2f}, SD {float(v.std()):.2f}, top 1% of pairs above {float(v.quantile(0.99)):.2f}"


print(f"  E5 raw cosines over all {int(upper.sum())} character pairs:")
print(f"     embedding table   {cosines(E)}")
print(f"     output table      {cosines(m.unembed)}")
print(f"     random directions {cosines(R)}")

# E6: the null H3 lacked. Same embedding, position biases and poems, but the entries of every
# layer matrix are shuffled: scale kept, everything learned in the layers gone. In memory only.
learned, shuffled = dict(W), []
for s in range(3000, 3020):
    g = torch.Generator().manual_seed(s)
    for k, v in learned.items():
        if k.startswith("layers."):
            W[k] = v.flatten()[torch.randperm(v.numel(), generator=g)].reshape(v.shape)
    runs = [states(grid[i: i + 1])[0] for i in range(10)]
    shuffled.append([pr(torch.cat([r[d][0] for r in runs])) for d in DEPTHS])
W.update(learned)
cols = list(zip(*shuffled))
print(f"  E6 layers shuffled (20 draws), mean:    {row([mean(c) for c in cols])}")
print(f"     min:                                 {row([min(c) for c in cols])}")
print(f"     max:                                 {row([max(c) for c in cols])}")
print(f"     weights restored, fixed input again: max abs diff = {gap(states(fixed)[1], stock):.3e}")

print()
print("first poem (seed 1), for reference:")
print(texts[0])
print()
print(f"runtime {time.time() - START:.0f} s")
