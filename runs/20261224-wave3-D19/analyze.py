"""D19 — usage vs training counts (run 20261224-wave3-D19).

Preregistered in PREREG.md next to this file. Every number the brief quotes is printed here.
Deterministic: same weights and seeds give the same output.
"""
import gzip
import hashlib
import json
import os
import sys
import time
import warnings
from collections import Counter

sys.dont_write_bytecode = True  # leave no files outside this run dir
warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN))
sys.path.insert(0, LANE)
from tools.common import WDIR, load, poem  # noqa: E402

import torch  # noqa: E402

torch.set_grad_enabled(False)
sys.stdout.reconfigure(line_buffering=True)

T0 = time.time()
SEED, FIRST, N, LEN, BOOT = 20261224, 30001, 5000, 80, 2000
SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
F64 = torch.float64
# setting: temperature, pointer on, ＊ blocked
CELLS = {"BASE": (0.85, True, True), "T1": (1.0, True, True),
         "OFF": (0.85, False, True), "T1-OFF": (1.0, False, True),
         "BASE*": (0.85, True, False), "T1*": (1.0, True, False),
         "OFF*": (0.85, False, False), "T1-OFF*": (1.0, False, False)}
OVER_NAMED, UNDER_NAMED = "字名一千個歌兒記得年", "呀嗎夢花春風雨之亦與"
MARKS = "。~，\n？！ "

m = load(threads=1)
V, ID, W, VOC = m.vocab, m.id, m.W, m.c["vocab"]
HALF, ROOT = m.c["width"] // 2, m.c["width"] ** 0.5


# ---------- small helpers (no numpy in this venv) ----------
def show(s):
    return "".join({"\n": "⏎", " ": "␣"}.get(c, c) for c in s)


def hdr(s):
    print("\n" + "=" * 92 + f"\n{s}\n" + "=" * 92)


def blocked(why):
    print(f"BLOCKED: {why}")
    sys.exit(1)


def label(cell):
    t, p, b = CELLS[cell]
    return f"{t:.2f}, pointer {'on ' if p else 'off'}, ＊ {'blocked' if b else 'allowed'}"


def ranks(x):
    x = torch.as_tensor(x, dtype=F64)
    _, inv, cnt = torch.unique(x, return_inverse=True, return_counts=True)
    return (cnt.cumsum(0).double() - (cnt.double() - 1) / 2)[inv]


def pearson(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


def spearman(a, b):
    return pearson(ranks(a), ranks(b))


def band(x):
    """95% interval along the first axis."""
    q = torch.quantile(x, torch.tensor([0.025, 0.975], dtype=F64), dim=0)
    return q[0], q[1]


def gen(salt=0):
    return torch.Generator().manual_seed(SEED + salt)


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# ---------- writing poems ----------
def norm(x):
    return x / (x.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()


def write(seeds, temp=0.85, pointer=True, block=True, n=LEN):
    """generate("~", n, temp, seed) for many seeds at once, keeping keys and values. Same arithmetic
    as daughter.py, one character at a time; valid while n < 128."""
    B = len(seeds)
    gens = [torch.Generator().manual_seed(s) for s in seeds]
    ids = torch.zeros(B, n + 1, dtype=torch.long)
    heads = [f"layers.{l}.heads.{h}" for l in range(m.c["layers"]) for h in range(m.c["heads"])]
    K = {k: torch.zeros(B, n, 2 * HALF, dtype=F64) for k in heads + ["pointer"]}
    U = {k: torch.zeros(B, n, 2 * HALF, dtype=F64) for k in heads}
    prev = {k: torch.zeros(B, HALF, dtype=F64) for k in K}

    def score(h, name, i, t):
        k = h @ W[name + ".k"].T
        K[name][:, t, :HALF], K[name][:, t, HALF:] = prev[name], k[:, HALF:]
        prev[name] = k[:, :HALF]
        q = h @ W[name + ".q"].T
        return (K[name][:, :t + 1] @ q[:, :, None])[:, :, 0] / ROOT + W[f"position.{i}"][t, :t + 1]

    for t in range(n):
        x = m.embed[ids[:, t]]
        for l in range(m.c["layers"]):
            h, add = norm(x), 0
            for i in range(m.c["heads"]):
                k = f"layers.{l}.heads.{i}"
                a = score(h, k, i, t).softmax(-1)
                U[k][:, t] = h @ W[k + ".v"].T
                add = add + (a[:, None] @ U[k][:, :t + 1])[:, 0] @ W[k + ".o"].T
            x = x + add
            x = x + (norm(x) @ W[f"layers.{l}.first"].T).relu() @ W[f"layers.{l}.second"].T
        x = norm(x)
        logits = x @ m.unembed.T + W["bias"][t]
        if pointer:
            both = torch.cat([logits, score(x, "pointer", m.c["heads"], t)], -1).softmax(-1)
            p = both[:, :VOC].scatter_add(1, ids[:, :t + 1], both[:, VOC:])
        else:
            p = logits.softmax(-1)
        lp = p.log()
        if block:
            lp[:, 1] = -torch.inf
        q = (lp / temp).softmax(-1)
        for b in range(B):
            ids[b, t + 1] = torch.multinomial(q[b], 1, generator=gens[b])
    return ids


def slow(seed, temp, pointer, block, n=LEN):
    """The same poem by a loop around stock forward(), as generate() does it. Pointer off: take the
    copied part out of the stock odds and rescale the rest."""
    g = torch.Generator().manual_seed(seed)
    window, nxt, out = [], 0, [0]
    for _ in range(n):
        window = m._push(window, nxt)
        cache = {}
        lp = m.forward(torch.tensor([window]), cache)[0, -1]
        if not pointer:
            rest = lp.exp() - torch.zeros(VOC, dtype=F64).scatter_add_(0, torch.tensor(window), cache["copy"][0, -1])
            lp = (rest / rest.sum()).clamp_min(0).log()
        if block:
            lp[1] = -torch.inf
        nxt = int(torch.multinomial((lp / temp).softmax(-1), 1, generator=g))
        out.append(nxt)
    return out


def corpus(cell):
    path = os.path.join(RUN, f"corpus-{cell.replace('*', '-star')}.txt.gz")
    seeds = list(range(FIRST, FIRST + N))
    if not os.path.exists(path):
        ids = torch.cat([write(seeds[i:i + 250], *CELLS[cell]) for i in range(0, N, 250)])
        with open(path, "wb") as raw_, gzip.GzipFile(filename="", fileobj=raw_, mode="wb", mtime=0) as f:
            for r in ids.tolist():
                f.write((m.decode(r).replace("\n", "⏎") + "\n").encode("utf8"))
    with gzip.open(path, "rt", encoding="utf8") as f:
        ids = torch.tensor([[ID[c] for c in ln.rstrip("\n").replace("⏎", "\n")] for ln in f])
    if ids.shape != (N, LEN + 1) or not bool((ids[:, 0] == 0).all()):
        blocked(f"{path} has the wrong shape")
    probe = [0, 1717, N - 1]
    if not torch.equal(write([seeds[i] for i in probe], *CELLS[cell]), ids[probe]):
        blocked(f"{path} is stale")
    return ids


# ======================================================================================
hdr("GATES")
# ======================================================================================
print("D19 — usage vs training counts (run 20261224-wave3-D19)")
if sha256(os.path.join(WDIR, "model.safetensors")) != SHA:
    blocked("weights sha256 mismatch")
print(f"weights sha256 {SHA[:12]}...{SHA[-5:]} OK")

rows = [ln.rstrip("\n").split("\t") for ln in
        open(os.path.join(LANE, "runs", "20261224-wave2-D15", "sheet.tsv"), encoding="utf8") if not ln.startswith("# ")]
if [{"⏎": "\n", "␣": " "}.get(r[0], r[0]) for r in rows] != V:
    blocked("sheet.tsv does not list the vocabulary in order")
SHEET = torch.tensor([float(r[1]) for r in rows], dtype=F64)
TAGS = [set(map(int, r[2].split(","))) if r[2] else set() for r in rows]
from_bias = W["bias"][0].exp() * SHEET.sum() / VOC
gap = float((from_bias - SHEET).abs().max())
if gap > 0.01 or not bool((W["bias"] == W["bias"][:1]).all()):
    blocked(f"sheet.tsv is not what the bias says (off by {gap})")
print(f"sheet.tsv equals the counts in the bias for all 384 characters (largest gap {gap:.4f}); total {int(SHEET.sum()):,}")

for cell, setting in CELLS.items():
    fast = write(list(range(FIRST, FIRST + 5)), *setting).tolist()
    same = sum(slow(FIRST + k, *setting) == fast[k] for k in range(5))
    if same != 5:
        blocked(f"fast generator, {label(cell)}: {same} of 5 poems equal the stock loop")
stock = sum(poem(m, s) == m.decode(r) for s, r in zip(range(FIRST, FIRST + 5), write(list(range(FIRST, FIRST + 5))).tolist()))
if stock != 5:
    blocked("fast generator differs from common.poem")
print("fast generator = loop around stock forward(), 5 of 5 poems in each of the 8 settings; BASE = common.poem() too")


def anchor(what, got, want):
    if got != want:
        blocked(f"{what}: got {got}, earlier brief has {want}")
    print(f"earlier number comes out again: {what} {got}")


def text(ids):
    return [m.decode(r) for r in ids.tolist()]


mean = lambda v: sum(v) / len(v)  # noqa: E731
on200, off200 = text(write(list(range(1, 201)))), text(write(list(range(1, 201)), pointer=False))
distinct = lambda s: len({s[i:i + 2] for i in range(len(s) - 1)}) / (len(s) - 1)  # noqa: E731
anchor("D06 distinct bigrams, seeds 1..20, pointer on / off", f"{mean([distinct(s) for s in on200[:20]]):.3f} / "
       f"{mean([distinct(s) for s in off200[:20]]):.3f}", "0.693 / 0.832")
anchor("D06 愛你 per poem, seeds 21..200, pointer on / off", f"{mean([s.count('愛你') for s in on200[20:]]):.3f} / "
       f"{mean([s.count('愛你') for s in off200[20:]]):.3f}", "1.483 / 1.911")
cache = {}
m.forward(torch.tensor([m.encode(s)[:-1] for s in on200[:24]]), cache)
anchor("D01 copy budget, seeds 1..24", f"{float(cache['copy'].sum(-1).mean()):.3f}", "0.261")
hot200 = text(write(list(range(1, 201)), temp=1.0))
anchor("D11 `~` and 愛你 per poem at 1.0, seeds 1..200", f"{mean([s[1:].count('~') for s in hot200]):.3f} and "
       f"{mean([s.count('愛你') for s in hot200]):.3f}", "2.735 and 1.145")
anchor("D12 ＊ written when allowed, seeds 1..24", f"{int((write(list(range(1, 25)), block=False)[:, 1:] == 1).sum())} of 1920",
       "145 of 1920")

# ---------- census, corpora, counts ----------
CENSUS = SHEET - 1                                            # D12's reading; the other one in S9
STAR = 1
REAL = torch.ones(VOC, dtype=F64)
REAL[STAR] = 0
CH = [i for i, c in enumerate(V) if c not in MARKS and i != STAR]
MK = [ID[c] for c in MARKS]
assert len(CH) == 376 and len(MK) == 7
COMMON = [i for i in CH if CENSUS[i] >= 50]
assert len(COMMON) == 127


def share(n):
    """Shares without ＊, from counts [..., 384]."""
    n = n * REAL
    return n / n.sum(-1, keepdim=True)


def census_share(k):
    t = share(k)
    t[t == 0] = torch.nan                                     # ＊, 貓, 幸: no ratio
    return t


T = census_share(CENSUS)
FLOOR = 0.5 / (N * LEN)                                       # half a use, so that a log never meets zero
IDS = {cell: corpus(cell) for cell in CELLS}


def counts(ids):
    return torch.zeros(len(ids), VOC, dtype=F64).scatter_add_(1, ids, torch.ones(ids.shape, dtype=F64))


C = {cell: counts(x[:, 1:]) for cell, x in IDS.items()}
g = gen(1)
WT = torch.zeros(BOOT, N, dtype=F64).scatter_add_(1, torch.randint(N, (BOOT, N), generator=g), torch.ones(BOOT, N, dtype=F64))
R = {cell: share(c.sum(0)) / T for cell, c in C.items()}
BU = {cell: share(WT @ c) for cell, c in C.items()}
LO, HI = {}, {}
for cell in CELLS:
    LO[cell], HI[cell] = band(BU[cell] / T)

print(f"\ncensus: {int(CENSUS.sum()):,} characters, ＊ {int(CENSUS[1]):,} of them, {int((CENSUS * REAL).sum()):,} without ＊; "
      f"common characters (count 50 or more) {len(COMMON)}")
print(f"poems: {N:,} per setting, seeds {FIRST}..{FIRST + N - 1}, {N * LEN:,} written characters each")
if int((C["BASE"][:, STAR]).sum()) or int(C["T1"][:, STAR].sum()):
    blocked("＊ written although blocked")


def status(i, cell="BASE", r=None, lo=None, hi=None):
    r, lo, hi = (float(x[i]) for x in ((R[cell], LO[cell], HI[cell]) if r is None else (r, lo, hi)))
    return "over" if r >= 1.25 and lo > 1 else "under" if r <= 0.80 and hi < 1 else "in line"


PER100 = 100 * LEN
U = {cell: share(c.sum(0)) for cell, c in C.items()}


def row(i, extra=""):
    return (f"  {show(V[i])}  census {int(CENSUS[i]):5,d}   per 100 poems: expected {float(T[i]) * PER100:7.1f}, written "
            f"{float(U['BASE'][i]) * PER100:7.1f}   ratio {float(R['BASE'][i]):5.2f} [{float(LO['BASE'][i]):.2f}, "
            f"{float(HI['BASE'][i]):.2f}]   at 1.0 {float(R['T1'][i]):5.2f}   pointer off {float(R['OFF'][i]):5.2f}   "
            f"{status(i)}{extra}")


# ======================================================================================
hdr("P1 — THE NAMED CHARACTERS")
# ======================================================================================
LR = {cell: (u.clamp_min(FLOOR) / T).log2() for cell, u in U.items()}
hits = {}
for lab, names, want in (("expected over-used", OVER_NAMED, "over"), ("expected under-used", UNDER_NAMED, "under")):
    print(f"{lab}:")
    hits[want] = [c for c in names if status(ID[c]) == want]
    for c in names:
        print(row(ID[c], "  <- as named" if c in hits[want] else ""))
stat = {c: status(c) for c in COMMON}
base_rate = Counter(stat.values())
print(f"as named: {len(hits['over'])} of 10 over ({''.join(hits['over'])}), {len(hits['under'])} of 10 under "
      f"({''.join(hits['under'])}); together {len(hits['over']) + len(hits['under'])} of 20 (needs 12)")
print(f"all 127 common characters: {base_rate['over']} over-used, {base_rate['under']} under-used, {base_rate['in line']} in line; "
      f"random names would score {10 * base_rate['over'] / 127 + 10 * base_rate['under'] / 127:.1f} of 20")
cm = torch.tensor(COMMON)
lr = LR["BASE"][cm]
named = [torch.tensor([ID[c] for c in s]) for s in (OVER_NAMED, UNDER_NAMED)]
assert all(ID[c] in COMMON for c in OVER_NAMED + UNDER_NAMED)
gap_named = float(LR["BASE"][named[0]].mean() - LR["BASE"][named[1]].mean())
g = gen(2)
perm = torch.rand(10000, len(COMMON), generator=g, dtype=F64).argsort(1)
gap_rand = lr[perm[:, :10]].mean(1) - lr[perm[:, 10:20]].mean(1)
beats = float((gap_rand < gap_named).double().mean())
print(f"gap between the lists, mean log2 ratio: {gap_named:+.2f}; random picks: 99th percentile "
      f"{float(torch.quantile(gap_rand, 0.99)):+.2f}, largest {float(gap_rand.max()):+.2f}; beats {100 * beats:.2f}% of them")
order = sorted(COMMON, key=lambda i: -float(R["BASE"][i]))
top10, low10 = order[:10], order[::-1][:10]
print(f"in the actual top ten: over {''.join(V[i] for i in top10 if V[i] in OVER_NAMED) or 'none'}, "
      f"under {''.join(V[i] for i in low10 if V[i] in UNDER_NAMED) or 'none'}")
P1 = len(hits["over"]) + len(hits["under"]) >= 12 and beats > 0.99
print(f"P1 -> {'HOLDS' if P1 else 'FAILS'}")

print("\nthe 15 most over-used common characters:")
for i in order[:15]:
    print(row(i))
print("the 15 most under-used common characters:")
for i in order[::-1][:15]:
    print(row(i))
print("ranking of all 127, most over-used first: " + "".join(V[i] for i in order))
print("over-used: " + "".join(V[i] for i in order if stat[i] == "over"))
print("under-used, lowest first: " + "".join(V[i] for i in order[::-1] if stat[i] == "under"))

# ======================================================================================
hdr("P2 — 愛")
# ======================================================================================
A = ID["愛"]
print(row(A))
for cell in CELLS:
    print(f"  {label(cell)}: 愛 ratio {float(R[cell][A]):.2f} [{float(LO[cell][A]):.2f}, {float(HI[cell][A]):.2f}], "
          f"{float(C[cell][:, A].mean()):.2f} per poem; 愛你 {mean([s.count('愛你') for s in text(IDS[cell])]):.2f} per poem")
print(f"  rank of 愛 among the 127, most over-used first: {order.index(A) + 1}")
P2 = status(A) != "over"
print(f"P2 -> {'HOLDS' if P2 else 'FAILS'}")

# ======================================================================================
hdr("P3 — IS IT THE POINTER?")
# ======================================================================================
odd = {cell: c[0::2] for cell, c in C.items()}                # row 0 is seed 30001
even = {cell: c[1::2] for cell, c in C.items()}
r_odd = share(odd["BASE"].sum(0)) / T
by_odd = sorted(COMMON, key=lambda i: -float(r_odd[i]))
OVER20, UNDER20 = by_odd[:20], by_odd[::-1][:20]
g = gen(3)
half = N // 2
W2 = torch.zeros(BOOT, half, dtype=F64).scatter_add_(1, torch.randint(half, (BOOT, half), generator=g), torch.ones(BOOT, half, dtype=F64))
EB = {cell: (share(W2 @ c) / T).log2() for cell, c in even.items()}
EP = {cell: (share(c.sum(0)) / T).log2() for cell, c in even.items()}


def kept(cell, who):
    s = torch.tensor(who)
    a, b = float(EP[cell][s].mean()), float(EP["BASE"][s].mean())
    lo, hi = band(EB[cell][:, s].mean(1) / EB["BASE"][:, s].mean(1))
    return a / b, float(lo), float(hi), a, b


print(f"over-users picked on odd seeds:  {''.join(V[i] for i in OVER20)}")
print(f"under-users picked on odd seeds: {''.join(V[i] for i in UNDER20)}")
KEPT = {}
for who, name in ((OVER20, "over-users"), (UNDER20, "under-users")):
    s = torch.tensor(who)
    print(f"{name} on even seeds: mean log2 ratio {float(EP['BASE'][s].mean()):+.3f} (a typical ratio of "
          f"{2 ** float(EP['BASE'][s].mean()):.2f})")
    for cell, what in (("OFF", "pointer off"), ("T1", "temperature 1.0"), ("T1-OFF", "both")):
        k, lo, hi, a, _ = KEPT[(name, cell)] = kept(cell, who)
        print(f"   {what:16s} mean log2 ratio {a:+.3f} (typical ratio {2 ** a:.2f}); kept share {k:.2f} [{lo:.2f}, {hi:.2f}]")
k, lo, hi, _, _ = KEPT[("over-users", "OFF")]
P3 = lo >= 0.5
print(f"P3 -> {'HOLDS' if P3 else 'FAILS' if hi < 0.5 else 'UNDECIDED (counts as not held)'}")

# ======================================================================================
hdr("P4 — THE MARKS")
# ======================================================================================
for c in MARKS:
    print(row(ID[c]))
gain = {c: float(LO["BASE"][ID[c]]) > 1 for c in "。~"}
lose = {c: float(HI["BASE"][ID[c]]) < 1 for c in "？！，\n "}
print(f"gain: {show(''.join(c for c in gain if gain[c])) or 'none'} of 。~; lose: "
      f"{show(''.join(c for c in lose if lose[c])) or 'none'} of ？！，⏎␣ (needs both, and 4 of 5)")
P4 = all(gain.values()) and sum(lose.values()) >= 4
print(f"P4 -> {'HOLDS' if P4 else 'FAILS'}")
mk = torch.tensor(MK)
print(f"all seven marks together: census share {float(T[mk].sum()):.4f}, her share {float(U['BASE'][mk].sum()):.4f}; at 1.0 "
      f"{float(U['T1'][mk].sum()):.4f}, pointer off {float(U['OFF'][mk].sum()):.4f}")
for cell in CELLS:
    print(f"  {label(cell)}: " + "  ".join(f"{show(c)} {float(R[cell][ID[c]]):.2f}" for c in MARKS))

# ======================================================================================
hdr("VERDICT (rules from PREREG.md)")
# ======================================================================================
held = [P1, P2, P3, P4]
verdict = "SUPPORTED" if all(held) else "REFUTED" if held in ([False] * 4, [False, True, False, False]) else "PARTIALLY SUPPORTED"
for name, h in zip(("P1 names", "P2 愛 is not over-used", "P3 the pointer is not the reason", "P4 the marks"), held):
    print(f"{name}: {'holds' if h else 'does not hold'}")
print(f"verdict: {verdict} ({sum(held)} of 4 predictions hold)")

# ======================================================================================
hdr("S1 — NARROWING")
# ======================================================================================
lk = CENSUS.clamp_min(0.5).log2()


def slope(lu, who):
    """Least squares of log2 usage share on log2 census count; lu [..., 384]."""
    s = torch.tensor(who)
    x = lk[s] - lk[s].mean()
    return (lu[..., s] * x).sum(-1) / x.pow(2).sum()


TEN = [i for i in CH if CENSUS[i] >= 10]
for who, name in ((COMMON, "127 common characters"), (TEN, f"{len(TEN)} characters with a count of 10 or more")):
    for cell in ("BASE", "T1", "OFF", "T1*"):
        s_ = float(slope(U[cell].clamp_min(FLOOR).log2(), who))
        lo, hi = band(slope(BU[cell].clamp_min(FLOOR).log2(), who))
        print(f"  {name}, {label(cell)}: slope {s_:.3f} [{float(lo):.3f}, {float(hi):.3f}]")
print("  for scale: the census sharpened at 0.85 by itself has slope 1.18")
BANDS = [("the 7 marks", MK)] + [
    (f"count {a} to {b}" if b < 9999 else f"count {a} or more", [i for i in CH if a <= CENSUS[i] <= b])
    for a, b in ((1000, 9999), (300, 999), (100, 299), (50, 99), (20, 49), (10, 19), (0, 9))]
print("  by band: characters, share of the census, share of her poems, ratio [95%], ratio at 1.0, with the pointer off, at 1.0 with ＊ allowed")
for name, who in BANDS:
    s = torch.tensor(who)
    tt = float((share(CENSUS))[s].sum())
    lo, hi = band(BU["BASE"][:, s].sum(1) / tt)
    print(f"    {name:18s} {len(who):4d}   {100 * tt:5.1f}%   {100 * float(U['BASE'][s].sum()):5.1f}%   "
          f"{float(U['BASE'][s].sum()) / tt:.2f} [{float(lo):.2f}, {float(hi):.2f}]   {float(U['T1'][s].sum()) / tt:.2f}   "
          f"{float(U['OFF'][s].sum()) / tt:.2f}   {float(U['T1*'][s].sum()) / tt:.2f}")
print(f"  Spearman of her counts with the census, 376 Chinese characters: {spearman(C['BASE'].sum(0)[CH], CENSUS[CH]):.3f} "
      f"(at 1.0 {spearman(C['T1'].sum(0)[CH], CENSUS[CH]):.3f})")

diff = (U["BASE"] - share(CENSUS)) * 100
o_ = torch.argsort(diff, descending=True).tolist()
print("  biggest gains, in points of all she writes:  " + "  ".join(f"{show(V[i])} {float(diff[i]):+.2f}" for i in o_[:12]))
print("  biggest losses:  " + "  ".join(f"{show(V[i])} {float(diff[i]):+.2f}" for i in o_[::-1][:12]))

# ======================================================================================
hdr("S2 — TEMPERATURE OR POINTER?")
# ======================================================================================
kp, kt = KEPT[("over-users", "OFF")], KEPT[("over-users", "T1")]
s = torch.tensor(OVER20)
b_ = EB["BASE"][:, s].mean(1)
dlo, dhi = band(EB["OFF"][:, s].mean(1) / b_ - EB["T1"][:, s].mean(1) / b_)
print(f"  over-users keep {kp[0]:.2f} without the pointer and {kt[0]:.2f} at temperature 1.0; difference {kp[0] - kt[0]:+.2f} "
      f"[{float(dlo):+.2f}, {float(dhi):+.2f}] -> the temperature removes {'more' if dlo > 0 else 'less' if dhi < 0 else 'about as much'}")
for a, b in (("BASE", "T1"), ("BASE", "OFF"), ("BASE", "T1*"), ("BASE", "T1-OFF")):
    x, y = LR[b][cm], LR[a][cm]
    sl = float(((x - x.mean()) @ (y - y.mean())) / (x - x.mean()).pow(2).sum())
    print(f"  ratio lists over the 127: {label(a)} against {label(b)}: Spearman {spearman(x, y):.3f}, slope of the first on the second {sl:.2f}, "
          f"spread (sd of log2 ratio) {float(y.std()):.2f} against {float(x.std()):.2f}")
fair = sorted(COMMON, key=lambda i: -float(R["T1*"][i]))
print("  the fair test (temperature 1.0, ＊ allowed), most over-used: " + "  ".join(f"{V[i]} {float(R['T1*'][i]):.2f}" for i in fair[:15]))
print("  most under-used: " + "  ".join(f"{V[i]} {float(R['T1*'][i]):.2f}" for i in fair[::-1][:15]))
n_ = Counter(status(i, "T1*") for i in COMMON)
print(f"  there {n_['over']} of the 127 are over-used, {n_['under']} under-used, {n_['in line']} in line")

# ======================================================================================
hdr("S3 — HOW FAR SHE DRIFTS")
# ======================================================================================
TS = share(CENSUS)
drift = lambda u: 0.5 * (u - TS).abs().sum(-1)  # noqa: E731
for cell in CELLS:
    lo, hi = band(drift(BU[cell]))
    print(f"  {label(cell)}: {100 * float(drift(U[cell])):.1f}% of her text would have to change [{100 * float(lo):.1f}, {100 * float(hi):.1f}]")
uo, ue = share(odd["BASE"].sum(0)), share(even["BASE"].sum(0))
print(f"  noise: odd against even seeds of BASE {100 * float(0.5 * (uo - ue).abs().sum()):.1f}%")
sharp = (TS.clamp_min(1e-300).log() / 0.85).softmax(-1) * (TS > 0)
print(f"  for scale: the census sharpened at 0.85 by itself differs from the census by {100 * float(drift(share(sharp))):.1f}%")

# ======================================================================================
hdr("S4 — COPYING ON IDENTICAL TEXT")
# ======================================================================================


def read(ids):
    """Stock forward on finished poems. Per written character: its probability (＊ left out), the copied
    share of its probability, the copy budget; and the summed odds each switch setting would give here."""
    p_, c_, b_ = [], [], []
    sums = {k: torch.zeros(VOC, dtype=F64) for k in ((0.85, True), (1.0, True), (0.85, False), (1.0, False))}
    for i in range(0, len(ids), 100):
        x, cache = ids[i:i + 100], {}
        P = m.forward(x[:, :-1], cache).exp()
        copied = torch.zeros_like(P).scatter_add_(2, x[:, None, :-1].expand(-1, LEN, -1), cache["copy"])
        nxt = x[:, 1:, None]
        p_.append((P.gather(2, nxt)[..., 0]) / (1 - P[..., 1]))
        c_.append((copied.gather(2, nxt) / P.gather(2, nxt))[..., 0])
        b_.append(cache["copy"].sum(-1))
        for (temp, on) in sums:
            d = P.clone() if on else (P - copied).clamp_min(0)
            d[..., 1] = 0
            sums[(temp, on)] += (d.log() / temp).softmax(-1).sum((0, 1))
    return torch.cat(p_), torch.cat(c_), torch.cat(b_), sums


def per_char(ids, values):
    """Sum of a per-step value over the steps where each character was written."""
    return torch.zeros(VOC, dtype=F64).scatter_add_(0, ids[:, 1:].flatten(), values.flatten())


ev = IDS["BASE"][1::2]
p_ev, cs_ev, bud_ev, sums_ev = read(ev)
n_ev = even["BASE"].sum(0)
cs = per_char(ev, cs_ev)
gap_ = float((sums_ev[(0.85, True)] / (len(ev) * LEN) - n_ev / n_ev.sum()).abs().max())
print(f"  even seeds of BASE. mean copy budget {float(bud_ev.mean()):.3f}; copied share of what she wrote {float(cs_ev.mean()):.3f}")
print(f"  check: her summed odds and her actual counts agree to within {100 * gap_:.2f} points for every character")
o20, u20, com = torch.tensor(OVER20), torch.tensor(UNDER20), cm
line = []
for name, s in (("over-users", o20), ("under-users", u20), ("all 127 common", com)):
    line.append(f"{name} {float(cs[s].sum() / n_ev[s].sum()):.3f} (mean over characters {float((cs[s] / n_ev[s]).mean()):.3f})")
print("  copied share: " + "; ".join(line))
print(f"  copied share against log2 ratio over the 127: Spearman {spearman((cs / n_ev)[cm], EP['BASE'][cm]):+.3f}")
nocopy = (share(n_ev - cs) / T).log2()
print(f"  ratio with the copied part taken out: over-users mean log2 {float(nocopy[o20].mean()):+.3f} against {float(EP['BASE'][o20].mean()):+.3f} "
      f"(kept {float(nocopy[o20].mean() / EP['BASE'][o20].mean()):.2f}); under-users {float(nocopy[u20].mean()):+.3f} against {float(EP['BASE'][u20].mean()):+.3f}")
for (temp, on), v in sums_ev.items():
    q_ = (share(v) / T).log2()
    print(f"  odds on the same text, temperature {temp:.2f}, pointer {'on ' if on else 'off'}: over-users mean log2 ratio {float(q_[o20].mean()):+.3f}, "
          f"under-users {float(q_[u20].mean()):+.3f}, 愛 ratio {2 ** float(q_[A]):.2f}, 。 {2 ** float(q_[ID['。']]):.2f}, ~ {2 ** float(q_[0]):.2f}")


def repeats(ids):
    """True where the written character and the one before it already stood together earlier in the poem."""
    pair = ids[:, :-1] * VOC + ids[:, 1:]
    return (pair[:, :, None] == pair[:, None, :]).tril(-1).any(-1).double()


for cell in ("BASE", "OFF"):
    x = IDS[cell][1::2]
    rp, n = per_char(x, repeats(x)), even[cell].sum(0)
    df = (even[cell] > 0).double().sum(0)
    print(f"  {label(cell)}: uses that repeat an earlier pair: over-users {float(rp[o20].sum() / n[o20].sum()):.3f}, under-users "
          f"{float(rp[u20].sum() / n[u20].sum()):.3f}, all characters {float(rp.sum() / n.sum()):.3f}; an over-user is in "
          f"{100 * float((df[o20] / len(x)).mean()):.1f}% of poems, {float((n[o20] / df[o20]).mean()):.2f} times where it occurs; "
          f"an under-user in {100 * float((df[u20] / len(x)).mean()):.1f}%, {float((n[u20] / df[u20]).mean()):.2f} times")
ptr = LR["BASE"][cm] - LR["OFF"][cm]
po = torch.argsort(ptr, descending=True).tolist()
print("  what the pointer raises most (ratio on / ratio off): " + "  ".join(
    f"{V[COMMON[i]]} {float(R['BASE'][COMMON[i]]):.2f}/{float(R['OFF'][COMMON[i]]):.2f}" for i in po[:12]))
print("  what it lowers most: " + "  ".join(
    f"{V[COMMON[i]]} {float(R['BASE'][COMMON[i]]):.2f}/{float(R['OFF'][COMMON[i]]):.2f}" for i in po[::-1][:12]))

# ======================================================================================
hdr("S5 — WHY THE TEMPERATURE PICKS WHOM IT PICKS")
# ======================================================================================
p_t1, _, _, _ = read(IDS["T1"])
sure = per_char(IDS["T1"], p_t1) / C["T1"].sum(0).clamp_min(1)
dT = LR["BASE"] - LR["T1"]
rs = spearman(dT[cm], sure[cm])
rk_ = spearman(dT[cm], lk[cm])
sk_ = spearman(sure[cm], lk[cm])
print(f"  change of the log2 ratio from 1.0 to 0.85 against how sure she is when she writes it, 127 characters: Spearman {rs:+.3f} "
      f"(needs 0.5) -> {'as expected' if rs >= 0.5 else 'not as expected'}")
print(f"  same against the census count {rk_:+.3f}; with the count held fixed {(rs - rk_ * sk_) / ((1 - rk_ ** 2) * (1 - sk_ ** 2)) ** 0.5:+.3f}")
so = sorted(COMMON, key=lambda i: -float(sure[i]))
print("  surest when written: " + "  ".join(f"{V[i]} {float(sure[i]):.2f}" for i in so[:12]))
print("  least sure: " + "  ".join(f"{V[i]} {float(sure[i]):.2f}" for i in so[::-1][:12]))
do = sorted(COMMON, key=lambda i: -float(dT[i]))
print("  raised most by the temperature (ratio at 0.85 / at 1.0): " + "  ".join(f"{V[i]} {float(R['BASE'][i]):.2f}/{float(R['T1'][i]):.2f}" for i in do[:12]))
print("  lowered most: " + "  ".join(f"{V[i]} {float(R['BASE'][i]):.2f}/{float(R['T1'][i]):.2f}" for i in do[::-1][:12]))

# ======================================================================================
hdr("S6 — TAGS")
# ======================================================================================
themes = {}
for ln in open(os.path.join(LANE, "runs", "20261224-wave2-D15", "themes.tsv"), encoding="utf8"):
    if ln.strip() and not ln.startswith("#"):
        a, b = ln.rstrip("\n").split("\t")[:2]
        themes[int(a)] = b


def residuals(cell, who):
    """Distance from the frequency trend (least squares of log2 ratio on log2 count) over `who`."""
    s = torch.tensor(who)
    y, x = LR[cell][s], lk[s]
    b = float(((x - x.mean()) @ (y - y.mean())) / (x - x.mean()).pow(2).sum())
    out = torch.full((VOC,), torch.nan, dtype=F64)
    out[s] = y - y.mean() - b * (x - x.mean())
    return out, b


TWENTY = [i for i in CH if CENSUS[i] >= 20]
res, b20 = residuals("BASE", TWENTY)
pool = res[torch.tensor(TWENTY)]
g = gen(4)
shuf = pool[torch.rand(10000, len(TWENTY), generator=g, dtype=F64).argsort(1)]
cum = shuf.cumsum(1)


def group_p(mem):
    x = float(res[torch.tensor(mem)].mean())
    null = cum[:, len(mem) - 1] / len(mem)
    return x, min(1.0, 2 * (1 + min(int((null >= x).sum()), int((null <= x).sum()))) / 10001)


tw = set(TWENTY)
found = []
for r in range(96):
    mem = [i for i in CH if r in TAGS[i] and i in tw]
    if len(mem) >= 4:
        found.append((*group_p(mem), r, mem))
print(f"  {len(TWENTY)} characters with a count of 20 or more; {len(found)} tag rows with at least 4 of them; mark p < {0.05 / 96:.5f}")
for lab, lst in (("above the trend", sorted(found, key=lambda f: -f[0])[:10]), ("below the trend", sorted(found, key=lambda f: f[0])[:10])):
    print(f"  most {lab}:")
    for x, p, r, mem in lst:
        mem = sorted(mem, key=lambda i: -float(res[i]) if x > 0 else float(res[i]))
        print(f"    row {r:2d} {themes[r][:44]:44s} mean {x:+.2f}  p {p:.4f}{' *' if p < 0.05 / 96 else '  '}  "
              + " ".join(f"{V[i]}{float(R['BASE'][i]):.2f}" for i in mem[:12]))
names17 = "聲影梨枝衣紙歌答返月暖樂等盈聽玉點"
mem = [ID[c] for c in names17 if ID[c] in tw]
x, p = group_p(mem)
s = torch.tensor([ID[c] for c in names17])
print(f"  the agents' names ({len(mem)} of 17 have a count of 20 or more): mean {x:+.2f}  p {p:.4f}; pooled ratio {float(U['BASE'][s].sum() / TS[s].sum()):.2f}: "
      + " ".join(f"{c}{float(R['BASE'][ID[c]]):.2f}" for c in names17))

# ======================================================================================
hdr("S7 — OPENAI'S THEMES")
# ======================================================================================
THEMES = {  # share of training passages, share of conversations (OpenAI's report), D15 rows, extra characters
    "time and memory": (24.81, 28.63, [12, 13, 14, 15, 17, 18, 21], ""),
    "nature and seasons": (17.76, 10.97, [16, 32, 33, 34, 35, 36, 37, 38, 92], ""),
    "song and sound": (14.80, 12.93, [23, 26, 27], ""),
    "speech and thought": (10.60, 9.00, [22, 24, 25, 28], ""),
    "love and feelings": (9.71, 11.12, [10, 11, 87], ""),
    "coming and going": (9.12, 8.96, [52, 53, 54, 95], ""),
    "objects and appearance": (5.57, 3.50, [30, 31, 40, 46, 47, 91], ""),
    "you and me": (1.89, 2.01, [2, 3, 5], ""),
    "dreams and sleep": (1.60, 0.52, [42], ""),
    "numbers and amounts": (1.18, 2.25, [58, 61, 62], ""),
    "gifts and trade": (1.18, 0.59, [49, 57], ""),
    "presence and staying": (0.95, 1.01, [55], ""),
    "names and family": (0.83, 1.75, [9], "名字"),
}
xs, ys = [], []
for name, (a, b, rws, extra) in sorted(THEMES.items(), key=lambda kv: -kv[1][1] / kv[1][0]):
    s = torch.tensor([i for i in CH if TAGS[i] & set(rws) or V[i] in extra])
    pr = float(U["BASE"][s].sum() / TS[s].sum())
    xs.append(b / a)
    ys.append(pr)
    print(f"  {name:24s} OpenAI {a:5.2f}% -> {b:5.2f}% (x{b / a:.2f})   my characters for it ({len(s):3d}): ratio {pr:.2f}")
rho = spearman(torch.tensor(xs, dtype=F64), torch.tensor(ys, dtype=F64))
g = gen(5)
yr = ranks(ys)
null = torch.tensor([pearson(ranks(xs), yr[torch.randperm(13, generator=g)]) for _ in range(20000)], dtype=F64)
p7 = float((1 + (null >= rho - 1e-12).sum()) / 20001)
print(f"  Spearman {rho:+.3f}, one-sided p {p7:.4f}")

# ======================================================================================
hdr("S8 — ＊ ALLOWED")
# ======================================================================================
t_star = float(CENSUS[1] / CENSUS.sum())
STARS = {}
for cell in ("BASE*", "OFF*", "T1*", "T1-OFF*"):
    n = C[cell]
    sh = float(n[:, 1].sum() / n.sum())
    lo, hi = band((WT @ n[:, 1]) / (WT @ n.sum(1)))
    x = IDS[cell]
    after = float((x[:, 2:][x[:, 1:-1] == 1] == 1).double().mean())
    first = float((x[:, 1] == 1).double().mean())
    STARS[cell] = sh
    print(f"  {label(cell)}: ＊ is {sh:.4f} of what she writes [{float(lo):.4f}, {float(hi):.4f}], {sh / t_star:.2f} times its {t_star:.4f} in the census; "
          f"in {100 * float((n[:, 1] > 0).double().mean()):.1f}% of poems; right after a ＊ {after:.3f}, as first character {first:.3f}")
for a, b, what in (("BASE*", "OFF*", "0.85"), ("T1*", "T1-OFF*", "1.0")):
    ex, eo = STARS[a] - t_star, STARS[b] - t_star
    print(f"  at {what}: excess over the census {ex:+.4f} with the pointer, {eo:+.4f} without; the pointer accounts for {1 - eo / ex:.2f} of it")

# ======================================================================================
hdr("S9 — DOES IT DEPEND ON MY CHOICES?")
# ======================================================================================


def recheck(name, nb, boot_share, tt, r_pool=None):
    """P1's count, P2 and P4 and the top tens for another census or another part of the poems."""
    r = share(nb) / tt
    lo, hi = band(boot_share / tt)
    st = {i: status(i, r=r, lo=lo, hi=hi) for i in range(VOC) if not bool(torch.isnan(tt[i]))}
    o = sorted(COMMON, key=lambda i: -float(r[i]))
    n1 = sum(st[ID[c]] == "over" for c in OVER_NAMED) + sum(st[ID[c]] == "under" for c in UNDER_NAMED)
    ga, lo_ = {c: float(lo[ID[c]]) > 1 for c in "。~"}, {c: float(hi[ID[c]]) < 1 for c in "？！，\n "}
    print(f"  {name}: P1 {n1} of 20; 愛 {float(r[A]):.2f} ({st[A]}); 。 {float(r[ID['。']]):.2f}, ~ {float(r[0]):.2f}, marks that lose "
          f"{show(''.join(c for c in lo_ if lo_[c]))}; P4 {'holds' if all(ga.values()) and sum(lo_.values()) >= 4 else 'fails'}")
    print(f"     top ten {''.join(V[i] for i in o[:10])} ({len(set(o[:10]) & set(top10))} shared with the main list), lowest ten "
          f"{''.join(V[i] for i in o[::-1][:10])} ({len(set(o[::-1][:10]) & set(low10))} shared); Spearman with the main list "
          f"{spearman(r[cm], R['BASE'][cm]):.3f}; status unchanged for {sum(st[i] == stat[i] for i in COMMON)} of 127")
    return r


T_alt = census_share(SHEET)
recheck("(a) sheet.tsv as it stands (count, not count + 1)", C["BASE"].sum(0), BU["BASE"], T_alt)
s = torch.tensor(OVER20)
e_ = {cell: float((share(even[cell].sum(0)) / T_alt).log2()[s].mean()) for cell in ("BASE", "OFF")}
print(f"     kept share without the pointer {e_['OFF'] / e_['BASE']:.2f}")
late = {cell: counts(IDS[cell][:, 41:]) for cell in ("BASE", "OFF")}
recheck("(b) characters 41-80 only", late["BASE"].sum(0), share(WT @ late["BASE"]), T)
e_ = {cell: float((share(late[cell][1::2].sum(0)) / T).log2()[s].mean()) for cell in ("BASE", "OFF")}
print(f"     kept share without the pointer {e_['OFF'] / e_['BASE']:.2f}")
print(f"  (c) odd against even seeds: Spearman of the ratios over the 127: {spearman(uo[cm] / T[cm], ue[cm] / T[cm]):.3f}")
long_ = []
with open(os.path.join(LANE, "runs", "20261224-wave2-D10", "corpus.jsonl"), encoding="utf8") as f:
    next(f)
    long_ = torch.tensor([json.loads(ln)["ids"] for ln in f])
assert long_.shape == (200, 321)
subs = [share(C["BASE"][i:i + 200].sum(0)) for i in range(0, N, 200)]
print(f"  (d) D10's 200 long poems (pointer on, 0.85). For scale, 25 sets of 200 BASE poems: drift {100 * mean([float(drift(u)) for u in subs]):.1f}% "
      f"on average ({100 * min(float(drift(u)) for u in subs):.1f} to {100 * max(float(drift(u)) for u in subs):.1f})")
for k in range(4):
    u = share(counts(long_[:, 1 + 80 * k:81 + 80 * k]).sum(0))
    lr_ = (u / T).clamp_min(1e-9).log2()
    print(f"     characters {80 * k + 1:3d}-{80 * k + 80}: drift {100 * float(drift(u)):.1f}%, over-users typical ratio {2 ** float(lr_[o20].mean()):.2f}, "
          f"愛 {float(u[A] / T[A]):.2f}, 。 {float(u[ID['。']] / T[ID['。']]):.2f}, ~ {float(u[0] / T[0]):.2f}")

# ======================================================================================
hdr("S10 — THE COMPANY OF THE TOP TEN")
# ======================================================================================
flat = IDS["BASE"]
for lab, lst in (("over-used", top10), ("under-used", low10)):
    print(f"  {lab}:")
    for i in lst:
        hit = flat[:, 1:] == i
        before = Counter(flat[:, :-1][hit].tolist())
        after = Counter(flat[:, 2:][hit[:, :-1]].tolist())
        nb, na = sum(before.values()), sum(after.values())
        print(f"    {V[i]} (n {int(hit.sum())}): before it " + ", ".join(f"{show(V[c])}{V[i]} {100 * k / nb:.0f}%" for c, k in before.most_common(4))
              + "; after it " + ", ".join(f"{V[i]}{show(V[c])} {100 * k / na:.0f}%" for c, k in after.most_common(4)))

# ======================================================================================
hdr("S11 — IS THE CENSUS WHAT SHE READ?")
# ======================================================================================
cl = CENSUS.tolist()
later = [max(cl[i + 1:], default=0) for i in range(VOC)]
missing = [max(0.0, later[i] - cl[i]) if i > 1 else 0.0 for i in range(VOC)]
disp = [i for i in CH if missing[i] >= 5 and missing[i] >= 0.5 * cl[i]]
res10, b10 = residuals("BASE", TEN)
D10_ = [i for i in disp if CENSUS[i] >= 10]
x = float(res10[torch.tensor(D10_)].mean())
pool = res10[torch.tensor(TEN)]
g = gen(6)
null = pool[torch.rand(10000, len(TEN), generator=g, dtype=F64).argsort(1)[:, :len(D10_)]].mean(1)
print(f"  displaced characters: {len(disp)}: " + " ".join(f"{V[i]}{int(cl[i])}" for i in sorted(disp, key=lambda i: -missing[i])))
print(f"  smallest amount of text that would put the vocabulary in order: {int(sum(missing)):,} more characters")
print(f"  the {len(D10_)} with a count of 10 or more: mean distance from the trend {x:+.2f}, random sets {float(torch.quantile(null, 0.025)):+.2f} to "
      f"{float(torch.quantile(null, 0.975)):+.2f}; share of random sets above it {float((null > x).double().mean()):.4f} -> "
      f"{'over-used: the census may not be all she read' if float((null >= x).double().mean()) < 0.05 else 'not over-used: no sign that she read more than the census'}")
print("  their ratios: " + " ".join(f"{V[i]}{float(R['BASE'][i]):.2f}" for i in sorted(D10_, key=lambda i: -missing[i])))

# ======================================================================================
hdr("S12 — THE TAIL")
# ======================================================================================
tail = [i for i in CH if CENSUS[i] < 20]
s = torch.tensor(tail)
print(f"  {len(tail)} of 376 characters have a count under 20: {100 * float(TS[s].sum()):.2f}% of the census, {100 * float(U['BASE'][s].sum()):.2f}% of her poems, "
      f"{100 * float(U['T1'][s].sum()):.2f}% at 1.0")
nb = C["BASE"].sum(0)
for cell in ("BASE", "T1", "OFF"):
    n = C[cell].sum(0)
    never = [i for i in CH if n[i] == 0]
    print(f"  {label(cell)}: never written in {N * LEN:,} characters: {len(never)}: " + " ".join(
        f"{V[i]} (census {int(CENSUS[i])}, expected {float(TS[i]) * N * LEN:.0f})" for i in never))
for c in "貓幸":
    print(f"  {c}: census {int(CENSUS[ID[c]])}; written " + ", ".join(f"{int(C[cell][:, ID[c]].sum())} ({label(cell)})" for cell in CELLS))
rare = [i for i in CH if 10 <= CENSUS[i] < 50]
rare.sort(key=lambda i: -float(R["BASE"][i]))
print("  rarer characters (count 10 to 49), most over-used: " + "  ".join(f"{V[i]} {float(R['BASE'][i]):.2f} ({int(CENSUS[i])})" for i in rare[:20]))
print("  most under-used: " + "  ".join(f"{V[i]} {float(R['BASE'][i]):.2f} ({int(CENSUS[i])})" for i in rare[::-1][:20]))
rs_ = Counter(status(i) for i in rare)
print(f"  of these {len(rare)}: {rs_['over']} over-used, {rs_['under']} under-used, {rs_['in line']} in line")

# ======================================================================================
# EXPLORATORY — added after the results above had been seen (PREREG.md, Deviations). Nothing
# below feeds the verdict; the code above is unchanged.
# ======================================================================================
hdr("EXPLORATORY — added after the results above were seen, no effect on the verdict")
TX = {cell: text(IDS[cell]) for cell in ("BASE", "T1", "OFF", "T1*")}
KC = {c: int(CENSUS[i]) for i, c in enumerate(V)}
KN = int((CENSUS * REAL).sum())


def per100(n, cell):
    """Uses per 8,000 characters other than ＊, the size of 100 poems."""
    return n / float((C[cell] * REAL).sum()) * PER100


def pairs(cell):
    x = IDS[cell]
    return Counter((x[:, :-1] * VOC + x[:, 1:]).flatten().tolist())


print("E1. set phrases. Ceiling: a pair can stand in the census text at most as often as its rarer character")
PB = {cell: pairs(cell) for cell in ("BASE", "T1", "OFF", "T1*")}
chset = set(CH)
cand = []
for code, n in PB["BASE"].items():
    a, b = divmod(code, VOC)
    if a in chset and b in chset and per100(n, "BASE") >= 5:
        top = min(cl[a], cl[b]) / KN * PER100
        cand.append((per100(n, "BASE") / max(top, 1e-9), a, b, n, top))
cand.sort(reverse=True)
print("  pairs she writes at least 5 times per 100 poems, highest above the ceiling first (written / ceiling per 100 poems = at least so many times over-used):")
for x_, a, b, n, top in cand[:14]:
    print(f"    {V[a]}{V[b]}: {per100(n, 'BASE'):.1f} / {top:.1f} = {x_:.2f}   (at 1.0 {per100(PB['T1'][a * VOC + b], 'T1') / top:.2f}, "
          f"pointer off {per100(PB['OFF'][a * VOC + b], 'OFF') / top:.2f})")
for ph in ("名字", "的名字", "我的名字", "你的名字", "知道", "知音", "聲音", "時候", "月影", "晚晚", "一年", "愛你"):
    print(f"  {ph}: per 100 poems " + ", ".join(f"{per100(sum(t.count(ph) for t in TX[c]), c):.1f} ({label(c)})" for c in TX)
          + "; share of poems with it " + ", ".join(f"{100 * mean([ph in t for t in TX[c]]):.1f}%" for c in TX))
for a, b in (("的", "名"), ("名", "字"), ("我", "的"), ("你", "的"), ("知", "道"), ("知", "音"), ("我", "愛"), ("愛", "你")):
    print(f"  after {a} comes {b}: " + ", ".join(
        f"{100 * PB[c][ID[a] * VOC + ID[b]] / sum(n for k_, n in PB[c].items() if k_ // VOC == ID[a]):.1f}% ({label(c)})" for c in TX)
        + f"; the census allows at most {100 * min(1, KC[b] / KC[a]):.1f}%")
dn = sum(t.count("的名字") for t in TX["BASE"])
print(f"  的 without its {dn:,} uses in 的名字: {per100(int(C['BASE'][:, ID['的']].sum()) - dn, 'BASE'):.1f} per 100 poems, ratio "
      f"{per100(int(C['BASE'][:, ID['的']].sum()) - dn, 'BASE') / (float(T[ID['的']]) * PER100):.2f}")
print(f"  passages in the training text {KC['~']:,}; 字 occurs {KC['字']} times, so at most {100 * KC['字'] / KC['~']:.1f}% of passages have 名字")

print("\nE2. stuck poems: runs of the same character, four or more in a row")


def in_run(ids, k=4):
    """True for every written character inside a run of at least k equal characters."""
    x = ids[:, 1:]
    same = torch.ones_like(x, dtype=torch.bool)
    hit = torch.zeros_like(x, dtype=torch.bool)
    for i in range(LEN - k + 1):
        w_ = (x[:, i:i + k] == x[:, i:i + 1]).all(1)
        hit[w_, i:i + k] = True
    return hit & same


RUNS = {cell: in_run(IDS[cell]) for cell in ("BASE", "T1", "OFF")}
FREE = {cell: torch.zeros(N, VOC, dtype=F64).scatter_add_(1, IDS[cell][:, 1:], (~RUNS[cell]).double()) for cell in RUNS}
for cell in RUNS:
    who = Counter(IDS[cell][:, 1:][RUNS[cell]].tolist())
    print(f"  {label(cell)}: {int(RUNS[cell].any(1).sum())} of {N:,} poems have one, {int((in_run(IDS[cell], 10)).any(1).sum())} a run of ten or more; "
          f"{100 * float(RUNS[cell].double().mean()):.2f}% of all characters; mostly " + " ".join(f"{show(V[i])} {n}" for i, n in who.most_common(8)))
BF = {cell: share(WT @ f) for cell, f in FREE.items()}
OU = [i for i in order if stat[i] == "over"]
print("  the 16 over-used: ratio; without runs [95%]; held by the 50 poems (1%) that use it most; status without runs / pointer off / at 1.0")
still = Counter()
for i in OU:
    r_ = float(share(FREE["BASE"].sum(0))[i] / T[i])
    lo, hi = (float(v) for v in band(BF["BASE"][:, i] / T[i]))
    st_ = "over" if r_ >= 1.25 and lo > 1 else "under" if r_ <= 0.80 and hi < 1 else "in line"
    top50 = float(C["BASE"][:, i].sort(descending=True).values[:50].sum() / C["BASE"][:, i].sum())
    still["runs"] += st_ == "over"
    still["off"] += status(i, "OFF") == "over"
    still["hot"] += status(i, "T1") == "over"
    print(f"    {V[i]} {float(R['BASE'][i]):.2f}; {r_:.2f} [{lo:.2f}, {hi:.2f}]; {100 * top50:.0f}%; {st_} / {status(i, 'OFF')} {float(R['OFF'][i]):.2f} / "
          f"{status(i, 'T1')} {float(R['T1'][i]):.2f}")
print(f"  still over-used: {still['runs']} of {len(OU)} without runs, {still['off']} with the pointer off, {still['hot']} at 1.0")
UU = [i for i in order[::-1] if stat[i] == "under"]
print(f"  of the {len(UU)} under-used, still under-used: {sum(status(i, 'OFF') == 'under' for i in UU)} with the pointer off, "
      f"{sum(status(i, 'T1') == 'under' for i in UU)} at 1.0 ({''.join(V[i] for i in UU if status(i, 'T1') == 'under')})")
s = torch.tensor(OVER20)
fe = {cell: (share(FREE[cell][1::2].sum(0)) / T).log2() for cell in RUNS}
print(f"  P3 without runs: over-users keep {float(fe['OFF'][s].mean() / fe['BASE'][s].mean()):.2f} with the pointer off, "
      f"{float(fe['T1'][s].mean() / fe['BASE'][s].mean()):.2f} at 1.0")
s = torch.tensor([i for i in OVER20 if V[i] not in "一晚"])
print(f"  P3 without 一 and 晚: over-users keep {float(EP['OFF'][s].mean() / EP['BASE'][s].mean()):.2f} with the pointer off, "
      f"{float(EP['T1'][s].mean() / EP['BASE'][s].mean()):.2f} at 1.0")

print("\nE3. by position in the poem (written characters 1-20, 21-40, 41-60, 61-80)")
for cell in ("BASE", "OFF", "T1"):
    for k in range(4):
        u = share(counts(IDS[cell][:, 1 + 20 * k:21 + 20 * k]).sum(0))
        r_ = u / T
        print(f"  {label(cell)}, {20 * k + 1:2d}-{20 * k + 20}: drift {100 * float(drift(u)):.1f}%, over-users typical ratio "
              f"{2 ** float((u.clamp_min(FLOOR) / T).log2()[o20].mean()):.2f}, 愛 {float(r_[A]):.2f}, "
              + ", ".join(f"{show(c)} {float(r_[ID[c]]):.2f}" for c in "~。\n ，？"))
g = gen(7)


def half_gap(cnt):
    """Distance between two random halves of a set of poems, halved: a rough size for the noise in its drift."""
    out_ = []
    for _ in range(50):
        q_ = torch.randperm(len(cnt), generator=g)
        h_ = len(cnt) // 2
        out_.append(float(0.5 * (share(cnt[q_[:h_]].sum(0)) - share(cnt[q_[h_:]].sum(0))).abs().sum()))
    return 100 * mean(out_) / 2


print(f"  noise in S9d: sets of 200 BASE poems {mean([half_gap(C['BASE'][i:i + 200]) for i in range(0, 2000, 200)]):.1f} points; D10's blocks "
      + ", ".join(f"{half_gap(counts(long_[:, 1 + 80 * k:81 + 80 * k])):.1f}" for k in range(4)))

print("\nE4. groups I noticed (pooled ratio at 0.85 [95%] / at 1.0 / pointer off)")
for name, who in (("questions ？嗎呢誰何麼怎什哪幾", "？嗎呢誰何麼怎什哪幾"), ("exclamations ！啊呀啦", "！啊呀啦"),
                  ("negations 不沒未無別", "不沒未無別"), ("women 妳她娘姊妹姐女", "妳她娘姊妹姐女"), ("我 and 你", "我你"),
                  ("leaving and returning 歸離留別去返", "歸離留別去返"), ("statements 。", "。")):
    s = torch.tensor([ID[c] for c in who])
    tt = float(TS[s].sum())
    lo, hi = band(BU["BASE"][:, s].sum(1) / tt)
    print(f"  {name}: {float(U['BASE'][s].sum()) / tt:.2f} [{float(lo):.2f}, {float(hi):.2f}] / {float(U['T1'][s].sum()) / tt:.2f} / {float(U['OFF'][s].sum()) / tt:.2f}")
you = lambda n: 100 * float(n[ID["妳"]] / (n[ID["妳"]] + n[ID["你"]]))  # noqa: E731
print(f"  of every hundred 你 or 妳, 妳 is {you(CENSUS):.1f} in the census, {you(U['BASE']):.1f} in her poems, {you(U['T1']):.1f} at 1.0, {you(U['T1*']):.1f} at 1.0 with ＊ allowed")

print("\nE5. what she under-uses at 1.0: words that lean on the pointer? (＊ allowed)")
lift = LR["T1*"] - LR["T1-OFF*"]
print(f"  lift by the pointer (log2 ratio on - off) against the ratio, 127 characters: Spearman {spearman(lift[cm], LR['T1*'][cm]):+.3f}; "
      f"against the ratio with the pointer off {spearman(lift[cm], LR['T1-OFF*'][cm]):+.3f}")
lo_ = sorted(COMMON, key=lambda i: -float(lift[i]))
print("  most lifted (ratio on / off): " + "  ".join(f"{V[i]} {float(R['T1*'][i]):.2f}/{float(R['T1-OFF*'][i]):.2f}" for i in lo_[:14]))
print("  the 15 most under-used at 1.0 (ratio on / off): " + "  ".join(f"{V[i]} {float(R['T1*'][i]):.2f}/{float(R['T1-OFF*'][i]):.2f}" for i in fair[::-1][:15]))

print("\nE6. 貓 and 幸, which the training text does not contain (count 0)")
for cell in CELLS:
    for k_, t in enumerate(text(IDS[cell])):
        for c in "貓幸":
            if c in t:
                j = t.index(c)
                print(f"  {label(cell)}, seed {FIRST + k_}: {show(t[max(0, j - 12):j + 12])}")

class Writer:
    """write() once more, as a state that is fed one character at a time, so that it can start from a
    prompt and slide its window like the sampler: at 128 characters keep the last 64 and go on."""

    def __init__(self, B, pointer):
        self.B, self.pointer = B, pointer
        self.heads = [f"layers.{l}.heads.{h}" for l in range(m.c["layers"]) for h in range(m.c["heads"])]
        self.reset()

    def reset(self):
        self.K = {k: torch.zeros(self.B, 128, 2 * HALF, dtype=F64) for k in self.heads + ["pointer"]}
        self.U = {k: torch.zeros(self.B, 128, 2 * HALF, dtype=F64) for k in self.heads}
        self.prev = {k: torch.zeros(self.B, HALF, dtype=F64) for k in self.K}
        self.tok, self.t = torch.zeros(self.B, 128, dtype=torch.long), 0

    def score(self, h, name, i):
        t, k = self.t, h @ W[name + ".k"].T
        self.K[name][:, t, :HALF], self.K[name][:, t, HALF:] = self.prev[name], k[:, HALF:]
        self.prev[name] = k[:, :HALF]
        q = h @ W[name + ".q"].T
        return (self.K[name][:, :t + 1] @ q[:, :, None])[:, :, 0] / ROOT + W[f"position.{i}"][t, :t + 1]

    def push(self, new):
        if self.t == 128:
            keep = self.tok[:, 64:].clone()
            self.reset()
            for j in range(64):
                self.feed(keep[:, j])
        return self.feed(new)

    def feed(self, new):
        t = self.t
        self.tok[:, t] = new
        x = m.embed[new]
        for l in range(m.c["layers"]):
            h, add = norm(x), 0
            for i in range(m.c["heads"]):
                k = f"layers.{l}.heads.{i}"
                a = self.score(h, k, i).softmax(-1)
                self.U[k][:, t] = h @ W[k + ".v"].T
                add = add + (a[:, None] @ self.U[k][:, :t + 1])[:, 0] @ W[k + ".o"].T
            x = x + add
            x = x + (norm(x) @ W[f"layers.{l}.first"].T).relu() @ W[f"layers.{l}.second"].T
        x = norm(x)
        logits = x @ m.unembed.T + W["bias"][t]
        if self.pointer:
            both = torch.cat([logits, self.score(x, "pointer", m.c["heads"])], -1).softmax(-1)
            p = both[:, :VOC].scatter_add(1, self.tok[:, :t + 1], both[:, VOC:])
        else:
            p = logits.softmax(-1)
        self.t += 1
        return p.log()


def write2(seeds, prompt="~", n=LEN, temp=0.85, pointer=True):
    """Like m.generate(prompt, n, temp, seed) for many seeds; returns the written characters only."""
    gens = [torch.Generator().manual_seed(s_) for s_ in seeds]
    w_, first = Writer(len(seeds), pointer), m.encode(prompt)
    for c in first:
        lp = w_.push(torch.full((len(seeds),), c))
    out_ = torch.zeros(len(seeds), n, dtype=torch.long)
    for s_ in range(n):
        lp[:, 1] = -torch.inf
        q_ = (lp / temp).softmax(-1)
        for b in range(len(seeds)):
            out_[b, s_] = torch.multinomial(q_[b], 1, generator=gens[b])
        if s_ < n - 1:
            lp = w_.push(out_[:, s_])
    return out_


def stored(name, make, n_poems, width):
    path = os.path.join(RUN, f"corpus-{name}.txt.gz")
    if not os.path.exists(path):
        with open(path, "wb") as raw_, gzip.GzipFile(filename="", fileobj=raw_, mode="wb", mtime=0) as f:
            for r in make().tolist():
                f.write((m.decode(r).replace("\n", "⏎") + "\n").encode("utf8"))
    with gzip.open(path, "rt", encoding="utf8") as f:
        ids = torch.tensor([[ID[c] for c in ln.rstrip("\n").replace("⏎", "\n")] for ln in f])
    if ids.shape != (n_poems, width):
        blocked(f"{path} has the wrong shape")
    return ids


print("\nE7. long poems: does the drift grow, and is it the pointer? (0.85, 320 characters)")
again = torch.cat([write2(list(range(a, a + 100)), n=320) for a in (1, 101)])
if not torch.equal(again, long_[:, 1:]):
    blocked("the sliding generator does not rewrite D10's poems")
if not all(slow(s_, 0.85, False, True, n=320)[1:] == write2([s_], n=320, pointer=False)[0].tolist() for s_ in (35001, 35002)):
    blocked("the sliding generator differs from the stock loop with the pointer off")
print("  gate: the sliding generator rewrites D10's 200 poems (200 of 200); with the pointer off it equals the stock loop on 2 of 2")
LONG = {}
for on in (True, False):
    LONG[on] = stored(f"LONG-{'on' if on else 'off'}", lambda: torch.cat([write2(list(range(a, a + 250)), n=320, pointer=on)
                                                                         for a in range(35001, 36001, 250)]), 1000, 320)
    if not torch.equal(write2([35001, 35778, 36000], n=320, pointer=on), LONG[on][[0, 777, 999]]):
        blocked("stored long poems are stale")
u20_ = torch.tensor(UNDER20)
g = gen(8)
WL = torch.zeros(1000, 1000, dtype=F64).scatter_add_(1, torch.randint(1000, (1000, 1000), generator=g), torch.ones(1000, 1000, dtype=F64))
for on in (True, False):
    db = []
    for k in range(4):
        x = LONG[on][:, 80 * k:80 * k + 80]
        cnt = counts(x)
        u = share(cnt.sum(0))
        lu = (u.clamp_min(FLOOR) / T).log2()
        db.append(drift(share(WL @ cnt)))
        nm = sum(t.count("名字") for t in text(x)) / float(cnt.sum()) * PER100
        same4 = in_run(torch.cat([torch.zeros(1000, 1, dtype=torch.long), x], 1))
        print(f"  pointer {'on ' if on else 'off'}, characters {80 * k + 1:3d}-{80 * k + 80}: drift {100 * float(drift(u)):.1f}% (noise {half_gap(cnt):.1f}), "
              f"over-users typical ratio {2 ** float(lu[o20].mean()):.2f}, under-users {2 ** float(lu[u20_].mean()):.2f}, 愛 {float(u[A] / T[A]):.2f}, "
              f"~ {float(u[0] / T[0]):.2f}, 。 {float(u[ID['。']] / T[ID['。']]):.2f}, 名字 {nm:.1f} per 8,000 characters, in runs {100 * float(same4.double().mean()):.1f}%")
    lo, hi = band(db[3] - db[0])
    print(f"    drift, last block minus first: {100 * float(db[3].mean() - db[0].mean()):+.1f} points [{100 * float(lo):+.1f}, {100 * float(hi):+.1f}]")

print("\nE8. other openings (OpenAI's five examples after a ~, 1,000 poems each, seeds 36001..37000, 0.85, pointer on)")
OPEN = ["今夜的月", "我愛你", "春風又來", "你還記得嗎？", "花兒"]
allc = torch.zeros(VOC, dtype=F64)
for k, o in enumerate(OPEN):
    if any(m.generate("~" + o, LEN, temperature=0.85, seed=s_)[len(o) + 1:] != m.decode(write2([s_], "~" + o)[0].tolist()) for s_ in (36001, 36002)):
        blocked("write2 differs from generate() with a prompt")
    x = stored(f"OPEN-{k + 1}", lambda: torch.cat([write2(list(range(a, a + 250)), "~" + o) for a in range(36001, 37001, 250)]), 1000, LEN)
    cnt = counts(x)
    lo, hi = band(share(WL @ cnt) / T)
    cnt = cnt.sum(0)
    allc += cnt
    r_ = share(cnt) / T
    od = sorted(COMMON, key=lambda i: -float(r_[i]))
    print(f"  ~{o}: Spearman with BASE {spearman(r_[cm], R['BASE'][cm]):.3f}; top ten {''.join(V[i] for i in od[:10])}, lowest ten {''.join(V[i] for i in od[::-1][:10])}; "
          + ", ".join(f"{c} {float(r_[ID[c]]):.2f} [{float(lo[ID[c]]):.2f}, {float(hi[ID[c]]):.2f}] ({status(ID[c], r=r_, lo=lo, hi=hi)})" for c in "字名愛"))
r_ = share(allc) / T
od = sorted(COMMON, key=lambda i: -float(r_[i]))
print(f"  all five together: Spearman with BASE {spearman(r_[cm], R['BASE'][cm]):.3f}; top ten {''.join(V[i] for i in od[:10])} ({len(set(od[:10]) & set(top10))} shared), "
      f"lowest ten {''.join(V[i] for i in od[::-1][:10])} ({len(set(od[::-1][:10]) & set(low10))} shared); 字 {float(r_[ID['字']]):.2f}, 名 {float(r_[ID['名']]):.2f}, 愛 {float(r_[A]):.2f}, "
      f"妳 {float(r_[ID['妳']]):.2f}, 啊 {float(r_[ID['啊']]):.2f}; drift {100 * float(drift(share(allc))):.1f}%")

print("\nE9. sums and roundings for the brief")
low = torch.tensor([i for i in CH if CENSUS[i] < 50])
big = torch.tensor([i for i in CH if CENSUS[i] >= 1000])
print(f"  the {len(big)} characters with a count of 1000 or more ({''.join(V[i] for i in big.tolist())}): {100 * float(TS[big].sum()):.1f}% of the census, "
      f"{100 * float(U['BASE'][big].sum()):.1f}% of her poems; the {len(low)} with a count under 50: {100 * float(TS[low].sum()):.1f}% and "
      f"{100 * float(U['BASE'][low].sum()):.1f}%, {100 * float(U['T1'][low].sum()):.1f}% at 1.0")
dev = [abs(float(U["T1"][torch.tensor(w_)].sum()) / float(TS[torch.tensor(w_)].sum()) - 1) for _, w_ in BANDS]
print(f"  at 1.0 every frequency band is within {100 * max(dev):.1f}% of the census")
print(f"  of the 61 under-used, {61 - sum(status(i, 'T1') == 'under' for i in UU)} are no longer under-used at 1.0; of the 16 over-used, "
      f"{16 - still['hot']} are no longer over-used there")
print(f"  as named: 11 of 20; named up but under-used: {''.join(c for c in OVER_NAMED if status(ID[c]) == 'under')}; in line: "
      f"{''.join(c for c in OVER_NAMED + UNDER_NAMED if status(ID[c]) == 'in line')}")
s = torch.tensor([ID[c] for c in "一晚"])
print(f"  share of her 一 and 晚 in the 50 poems that use them most: " + ", ".join(
    f"{c} {100 * float(C['BASE'][:, ID[c]].sort(descending=True).values[:50].sum() / C['BASE'][:, ID[c]].sum()):.0f}%" for c in "一晚")
    + f"; {100 * float(RUNS['BASE'].any(1).double().mean()):.1f}% of poems get stuck (four or more in a row)")

nm = torch.tensor([t.count("名字") for t in TX["BASE"]], dtype=F64)
lo, hi = band((WT @ nm) / N * 100)
top = min(KC["名"], KC["字"]) / KN * PER100
print(f"  名字 per 100 poems {100 * float(nm.mean()):.1f} [{float(lo):.1f}, {float(hi):.1f}], the census allows at most {top:.1f}: over-used at least "
      f"{100 * float(nm.mean()) / top:.2f} times [{float(lo) / top:.2f}, {float(hi) / top:.2f}]")
print("  quoted from earlier briefs: D09, the pointer's top pick continues an earlier match 0.808 of the time; D12, ＊ 2.1 times its share when allowed")

print(f"\nweights sha256 after the run {'unchanged' if sha256(os.path.join(WDIR, 'model.safetensors')) == SHA else 'CHANGED'}")
print(f"runtime {time.time() - T0:.0f} s", file=sys.stderr)
