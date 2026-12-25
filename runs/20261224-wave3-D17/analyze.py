"""D17 — which count is behind the output bias? (run 20261224-wave3-D17)

Preregistered in PREREG.md next to this file. Every number the brief quotes is printed here.
Read-only on everything outside this run directory.
"""
import hashlib
import math
import os
import re
import sys
import time
import warnings
from collections import Counter
from functools import reduce

warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
sys.dont_write_bytecode = True  # wave workers may write only inside their own run dir
RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN))
sys.path.insert(0, LANE)
from tools.common import WDIR, load, poem  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

T0 = time.time()
SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
SEED = 20261224
F64 = torch.float64
D12, D13, D15 = (os.path.join(LANE, "runs", f"20261224-wave2-{d}") for d in ("D12", "D13", "D15"))
WFILE = os.path.join(WDIR, "model.safetensors")


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def hdr(s):
    print("\n" + "=" * 92 + f"\n{s}\n" + "=" * 92, flush=True)


def show(ch):
    return {"\n": "⏎", " ": "␣"}.get(ch, ch)


def gen(k=0):
    return torch.Generator().manual_seed(SEED + k)


def q(x, p):
    return float(torch.quantile(x.to(F64), p))


def ols(x, y):
    """intercept, slope, residuals"""
    xm, ym = x.mean(), y.mean()
    s = ((x - xm) * (y - ym)).sum() / ((x - xm) ** 2).sum()
    return float(ym - s * xm), float(s), y - (ym - s * xm) - s * x


def ranks(x):
    o = torch.argsort(x)
    r = torch.empty(len(x), dtype=F64)
    r[o] = torch.arange(len(x), dtype=F64)
    u, inv = torch.unique(x, return_inverse=True)
    s = torch.zeros(len(u), dtype=F64).scatter_add_(0, inv, r)
    return (s / torch.bincount(inv).to(F64))[inv]


def spearman(a, b):
    a, b = ranks(a), ranks(b)
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm()))


# ==========================================================================================
hdr("GATES")
assert sha(WFILE) == SHA, "weights changed"
print("weights sha256", SHA, "as recorded")
m = load(threads=1)
RAW32 = load_file(WFILE)
V, ID, N = m.vocab, m.id, len(m.vocab)
B32 = RAW32["bias"]
assert B32.dtype == torch.float32 and bool((B32 == B32[:1]).all()), "bias rows differ"
print("the 128 rows of `bias` are identical: True; stored as float32")
rms = lambda x: x / (x.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()  # noqa: E731


def run(x, ids):
    """daughter.py's forward, starting from given input vectors. Returns log-odds and final state."""
    W, T = m.W, ids.shape[1]
    for l in range(2):
        h, add = rms(x), 0
        for i in range(2):
            n = f"layers.{l}.heads.{i}"
            add = add + m._scores(h, n, i).softmax(-1) @ (h @ W[n + ".v"].T) @ W[n + ".o"].T
        x = x + add
        x = x + (rms(x) @ W[f"layers.{l}.first"].T).relu() @ W[f"layers.{l}.second"].T
    x = rms(x)
    both = torch.cat([x @ m.unembed.T + W["bias"][:T], m._scores(x, "pointer", 2)], -1).softmax(-1)
    p, copy = both[..., :N], both[..., N:]
    return (p + torch.zeros_like(p).scatter_add_(2, ids[:, None, :].expand(-1, T, -1), copy)).log(), x


POEMS = [ln.rstrip("\n").replace("⏎", "\n") for ln in open(os.path.join(D15, "corpus.txt"), encoding="utf8")]
assert len(POEMS) == 400 and all(POEMS[s - 1] == poem(m, s) for s in (1, 200, 400)), "corpus.txt does not reproduce"
IDS = torch.tensor([m.encode(p) for p in POEMS])
gap = float((run(m.embed[IDS[:3, :80]], IDS[:3, :80])[0] - m.forward(IDS[:3, :80])).abs().max())
assert gap < 1e-9, "own forward differs from stock"
print(f"D15's corpus.txt reproduces for seeds 1, 200, 400; own forward equals stock (largest difference {gap:.1e})")

# ==========================================================================================
hdr("A — the table behind the bias")
b = B32[0].to(F64)
share = b.exp()
uniq = torch.unique(share)
hits = []
for lo in range(384, 200001, 4000):
    n_ = torch.arange(lo, min(lo + 4000, 200001), dtype=F64)
    v = n_[:, None] * uniq[None] / 384
    miss = (v - v.round()).abs().amax(1)
    hits += [(int(n_[k]), float(miss[k])) for k in torch.nonzero(miss < 0.02).flatten().tolist()]
print(f"A1. totals N from 384 to 200,000 for which N/384 x exp(bias) is whole for all 384 characters: "
      + ", ".join(f"{n_:,} (largest miss {e_:.4f})" for n_, e_ in hits))
TOT = hits[0][0]
mult = all(n_ % TOT == 0 for n_, _ in hits)
print(f"    smallest {TOT:,}; all others are multiples of it: {mult}")
E = (share * TOT / 384).round()
e = E.long()
assert int(e.sum()) == TOT
du = torch.unique(e).tolist()
g = reduce(math.gcd, [x - du[0] for x in du[1:]])
print(f"A2. {len(du)} different entries, smallest {du[0]}, largest {du[-1]:,}; greatest common divisor of their differences {g}")
print("    so entry = count + constant allows only constant 1 (smallest count 0) or 0 (smallest count 1)")
mean = TOT / 384
forms = {
    "ln(384 x entry / total)": torch.log(384 * E / TOT),
    "ln(entry / total) + ln 384": torch.log(E / TOT) + math.log(384),
    "ln(entry) - ln(mean entry)": torch.log(E) - math.log(mean),
    "ln(entry / mean entry)": torch.log(E / mean),
}
print("A3. stored numbers rebuilt bit for bit, of 384 (computed in double precision, rounded to float32 at the end):")
for k, x in forms.items():
    print(f"    {k:32s} {int((x.to(torch.float32) == B32[0]).sum())}")
e32 = E.to(torch.float32)
f32 = {
    "ln(entry / total x 384)": torch.log(e32 / e32.sum() * 384),
    "ln(entry / mean entry)": torch.log(e32 / e32.mean()),
    "ln(entry / total) + ln 384": torch.log(e32 / e32.sum()) + torch.tensor(math.log(384), dtype=torch.float32),
}
print("    the same with every step in float32:")
for k, x in f32.items():
    print(f"    {k:32s} {int((x == B32[0]).sum())}")
sheet = {}
for ln in open(os.path.join(D15, "sheet.tsv"), encoding="utf8"):
    if ln.startswith("#"):
        continue
    ch, cnt, tags = (ln.rstrip("\n").split("\t") + [""] * 3)[:3]
    sheet[ch] = (int(cnt), [int(r) for r in tags.split(",") if r])
same15 = sum(sheet[show(V[i])][0] == int(e[i]) for i in range(N))
o12 = open(os.path.join(D12, "output.txt"), encoding="utf8").read()
pairs12 = re.findall(r"(\S) ([\d,]+)(?:  |\n)", re.search(r"^commonest: (.+\n)", o12, re.M).group(1))
nev12 = re.search(r"^never counted: (.+)$", o12, re.M).group(1).split()
back = {"⏎": "\n", "␣": " "}
same12 = sum(int(c.replace(",", "")) + 1 == int(e[ID[back.get(ch, ch)]]) for ch, c in pairs12)
print(f"A4. equal to D15's sheet.tsv in {same15} of {N} rows; D12's printed counts plus one match in {same12} of {len(pairs12)}, "
      f"its never-counted characters {' '.join(nev12)} have entry {', '.join(str(int(e[ID[c]])) for c in nev12)}")
od = torch.argsort(E, descending=True).tolist()
print("    largest entries:  " + "  ".join(f"{show(V[i])} {int(e[i]):,}" for i in od[:14]))
print("    smallest entries: " + "  ".join(f"{show(V[i])} {int(e[i])}" for i in od[::-1][:16]))
A_OK = TOT == 57714 and mult and g == 1 and same15 == N and same12 == len(pairs12)
print(f"part A: {'PASS' if A_OK else 'FAIL'}")

PAIR = [i for i in range(N) if e[i] == 1]
NOTHAN = {ID[c] for c in "~＊。，？！\n "}
HAN = [i for i in range(N) if i not in NOTHAN]
RARE = [i for i in HAN if 5 <= e[i] <= 20]
MID = [i for i in HAN if 5 <= e[i] <= 50]
COMMON = [i for i in range(N) if e[i] > 20]
pl, rw, fl = e - 1, e.clone(), torch.where(e == 1, 0, e)
print(f"\nthe three readings (PAIR = {' '.join(V[i] for i in PAIR)})")
print("  reading     total     `~`    ＊      PAIR")
for name, c in (("PLUS ONE", pl), ("RAW", rw), ("FLOOR", fl)):
    print(f"  {name:9s} {int(c.sum()):>7,}  {int(c[0]):>6,}  {int(c[1]):>6,}  {' '.join(str(int(c[i])) for i in PAIR)}")
print(f"  {int(rw.sum()):,} - {int(pl.sum()):,} = {int(rw.sum() - pl.sum())}, the size of her vocabulary")
print(f"  groups: HAN {len(HAN)}, RARE (entry 5 to 20) {len(RARE)}, entry 5 to 50 {len(MID)}, COMMON (above 20) {len(COMMON)}")
reads = 400 * 8 * 128
print(f"  400 steps x 8 x 128 = {reads:,} characters read in training = {reads / TOT:.1f} passes over the text; "
      f"chance that random windows miss a character that stands there once {math.exp(-reads / TOT):.4f}")

# ==========================================================================================
hdr("B — did she ever meet the PAIR?")
Xi, Xo = m.W["input.word"], m.W["output.word"]
Li, Lo = Xi.norm(dim=0), Xo.norm(dim=0)
Cg = torch.zeros(128, 128, dtype=F64)
STATES = []
for k in range(0, 400, 40):
    ids = IDS[k:k + 40]
    x0 = m.embed[ids[:, :-1]].clone().requires_grad_(True)
    lp, st = run(x0, ids[:, :-1])
    (-lp.gather(2, ids[:, 1:, None]).sum()).backward()
    gr = x0.grad.reshape(-1, 128)
    Cg += gr.T @ gr
    STATES.append(st.detach().reshape(-1, 128))
S = torch.cat(STATES)
print(f"states and gradients from {len(POEMS)} poems, {len(S):,} positions")

print("\nB1. input side, direction: share of a character's own vector inside the top K directions")
Uc = torch.linalg.svd(Xi[:, COMMON], full_matrices=False)[0]
Ug = torch.linalg.eigh(Cg)[1].flip(1)
sd_share = lambda K: math.sqrt((K / 2) * ((128 - K) / 2) / (64 ** 2 * 65))  # noqa: E731


def shares(U, K, idx):
    return (U[:, :K].T @ Xi[:, idx]).pow(2).sum(0) / Li[idx].pow(2)


print(f"  measuring stick, chosen on the {len(RARE)} RARE characters only (mean z against random directions)")
best = None
for fam, U in (("own vectors of COMMON characters", Uc), ("gradient of her loss", Ug)):
    for K in (4, 8, 16, 32, 64):
        z = (shares(U, K, RARE) - K / 128) / sd_share(K)
        print(f"    {fam:34s} K {K:2d}   mean share {float(shares(U, K, RARE).mean()):.3f} (random {K / 128:.3f})   mean z {float(z.mean()):+.2f}")
        if best is None or float(z.mean()) > best[0]:
            best = (float(z.mean()), fam, U, K)
_, FAM, U, K = best
print(f"  chosen: {FAM}, K {K}")
g1 = gen(1)
null = torch.cat([(lambda r: (r[..., :K].pow(2).sum(-1) / r.pow(2).sum(-1)).mean(1))(
    torch.randn(20000, 2, 128, generator=g1, dtype=F64)) for _ in range(10)])
crit = q(null, 0.95)
ps = shares(U, K, PAIR)
p1 = (1 + int((null >= ps.mean()).sum())) / (1 + len(null))
zM = (shares(U, K, MID) - K / 128) / sd_share(K)
lnM = E[MID].log()
ic, sl, rs = ols(lnM, zM)
g2 = gen(2)
draw = ic + rs[torch.randint(0, len(rs), (200000, 2), generator=g2)]
power = float(((K / 128 + draw * sd_share(K)).mean(1) >= crit).double().mean())
sr = shares(U, K, RARE)
iu = torch.triu_indices(len(RARE), len(RARE), 1)
caught = float(((sr[iu[0]] + sr[iu[1]]) / 2 >= crit).double().mean())
print("  PAIR: " + "  ".join(f"{V[i]} {float(s):.3f}" for i, s in zip(PAIR, ps)) + f"   mean {float(ps.mean()):.3f}; random pairs: mean "
      f"{float(null.mean()):.3f}, 95th percentile {crit:.3f}; p {p1:.4f}")
print(f"  sharpness: pairs of RARE characters caught at p <= 0.05: {caught:.3f}; trend z = {ic:+.2f} {sl:+.2f} x ln entry, so one "
      f"occurrence gives z {ic:+.2f} and would be caught with probability {power:.3f}")
B1 = "READ" if p1 <= 0.01 else "NO SIGN" if p1 > 0.05 and power >= 0.80 else "WEAK"
print(f"  B1: {B1}")

print("\nB2. input side, length of the own vector")
FITS = [i for i in HAN if 5 <= e[i] <= 200]
GRID = [0.1 + 0.05 * k for k in range(29)]


def fit(idx, cnt, mult_=None):
    """length^2 = a + b count^g, least squares on ln length. mult_ [R, n] = bootstrap multiplicities."""
    y = Li[idx].pow(2)
    w0 = torch.ones(1, len(idx), dtype=F64) if mult_ is None else mult_
    bestsse = torch.full((len(w0),), math.inf, dtype=F64)
    out = torch.zeros(len(w0), 3, dtype=F64)
    for g_ in GRID:
        x = cnt[idx].to(F64).pow(g_)
        pred = y.expand(len(w0), -1)
        for _ in range(25):                        # Gauss-Newton steps on ln length^2
            w, z = w0 / pred.pow(2), pred * (1 + (y / pred).log())
            sw, sx, sy = w.sum(1), (w * x).sum(1), (w * z).sum(1)
            sxx, sxy = (w * x * x).sum(1), (w * x * z).sum(1)
            det = sw * sxx - sx * sx
            a = (sxx * sy - sx * sxy) / det
            bb = (sw * sxy - sx * sy) / det
            a, bb = torch.where(a < 0, torch.zeros_like(a), a), torch.where(a < 0, sxy / sxx, bb)
            a, bb = torch.where(bb < 0, sy / sw, a), torch.where(bb < 0, torch.zeros_like(bb), bb)
            pred = a[:, None] + bb[:, None] * x
        sse = (w0 * (0.5 * (y.log() - pred.log())).pow(2)).sum(1)
        take = sse < bestsse
        bestsse = torch.where(take, sse, bestsse)
        out[take] = torch.stack([a, bb, torch.full_like(a, g_)], 1)[take]
    return out, bestsse


def resid(idx, cnt, par):
    return Li[idx].log() - 0.5 * (par[0] + par[1] * cnt[idx].to(F64).pow(par[2])).log()


main, sse = fit(FITS, e)
main = main[0]
r_rare = resid(RARE, e, main)
g3 = gen(3)
R = 1000
bm = torch.stack([torch.bincount(torch.randint(0, len(FITS), (len(FITS),), generator=g3), minlength=len(FITS)) for _ in range(R)]).to(F64)
bf, _ = fit(FITS, e, bm)
rr = r_rare[torch.randint(0, len(RARE), (R, 200, 2), generator=g3)].mean(2)
pred = (0.5 * (bf[:, 0] + bf[:, 1]).log()[:, None] + rr).flatten()
obs = float(Li[PAIR].log().mean())
pct = 100 * float((pred < obs).double().mean())
rkL = [int((Li < Li[i]).sum()) + 1 for i in PAIR]
print("  lengths: " + "  ".join(f"{V[i]} {float(Li[i]):.4f} (place {r} from the shortest of 384)" for i, r in zip(PAIR, rkL)))
srt = torch.argsort(Li).tolist()
print("  shortest ten: " + "  ".join(f"{show(V[i])} {float(Li[i]):.3f} (entry {int(e[i])})" for i in srt[:10]))
print(f"  RARE: median {q(Li[RARE], 0.5):.3f}, shortest {float(Li[RARE].min()):.3f}, longest {float(Li[RARE].max()):.3f}; all 384: median {q(Li, 0.5):.3f}")
print(f"  fit on {len(FITS)} characters with entries 5 to 200: length^2 = {float(main[0]):.4f} + {float(main[1]):.4f} x entry^{float(main[2]):.2f}; "
      f"scatter {float((sse[0] / len(FITS)).sqrt()):.3f} in ln length")
print(f"  one occurrence predicts a mean length of {math.exp(q(pred, 0.5)):.3f} (geometric), 99% range {math.exp(q(pred, 0.005)):.3f} to "
      f"{math.exp(q(pred, 0.995)):.3f}, 95% range {math.exp(q(pred, 0.025)):.3f} to {math.exp(q(pred, 0.975)):.3f}")
print(f"  the PAIR has {math.exp(obs):.3f}, at percentile {pct:.2f}")
B2 = "TOO SHORT" if pct < 0.5 else "ON TREND" if 2.5 <= pct <= 97.5 else "NO CALL"
print(f"  B2: {B2}")

print("\nB3. output side, direction")
On = Xo / Lo
Cos = On.T @ On
pc = float(Cos[PAIR[0], PAIR[1]]) if len(PAIR) == 2 else float("nan")
rc = Cos[RARE][:, RARE][iu[0], iu[1]]
im = torch.triu_indices(len(MID), len(MID), 1)
mc = Cos[MID][:, MID][im[0], im[1]]
xm = (lnM[im[0]] + lnM[im[1]]) / 2
ic3, sl3, _ = ols(xm, mc)
print(f"  cosine between the two own output vectors: {pc:+.3f}")
print(f"  pairs of RARE characters ({len(rc):,}): median {q(rc, 0.5):+.3f}, 99th percentile {q(rc, 0.99):+.3f}, highest {float(rc.max()):+.3f}")
print(f"  trend over pairs with entries 5 to 50: {ic3:+.3f} {sl3:+.3f} x mean ln entry, so one occurrence gives {ic3:+.3f}")
eff = S @ Xo                                       # change in a character's log-odds made by its own output vector
me, neg = eff.mean(0), (eff < 0).double().mean(0)
print("  what the own output vector does to its character over her states:")
for i in PAIR:
    print(f"    {V[i]}  length {float(Lo[i]):.3f} (place {int((Lo < Lo[i]).sum()) + 1} from the shortest of 384)   mean change in ln odds "
          f"{float(me[i]):+.3f}   lowered at {100 * float(neg[i]):.1f}% of positions")
print(f"    RARE  length median {q(Lo[RARE], 0.5):.3f}, shortest {float(Lo[RARE].min()):.3f}   mean change: median {q(me[RARE], 0.5):+.3f}, "
      f"range {float(me[RARE].min()):+.3f} to {float(me[RARE].max()):+.3f}   lowered at: median {100 * q(neg[RARE], 0.5):.1f}%, "
      f"highest {100 * float(neg[RARE].max()):.1f}%")
so = torch.argsort(Lo).tolist()
print("    shortest ten: " + "  ".join(f"{show(V[i])} {float(Lo[i]):.3f} (entry {int(e[i])})" for i in so[:10]))
B3 = "NEVER THE ANSWER" if pc > float(rc.max()) and pc - ic3 >= 0.25 else "NO CALL"
print(f"  B3: {B3}")

if B1 == "READ" and B3 != "NEVER THE ANSWER":
    B_OUT = "READ"
elif B1 != "READ" and (B2 == "TOO SHORT" or B3 == "NEVER THE ANSWER"):
    B_OUT = "NEVER SEEN"
else:
    B_OUT = "UNDECIDED"
print(f"\npart B: {B_OUT}")

# ==========================================================================================
hdr("C — the outside numbers (not blind)")
LEN = torch.tensor([len(c.encode("utf8")) for c in V])
print(f"C1. passages 1,689 (sampler page and report); `~`: PLUS ONE {int(pl[0]):,}, RAW {int(rw[0]):,}, FLOOR {int(fl[0]):,}")
print("    a mark before each passage, or after each, gives 1,689; only between them 1,688; also at the far end of the text 1,690")
print("C2. bytes in UTF-8 against 163 KB (162.5 to 163.5)")
print("    reading    characters without `~`   ＊ among them   KB at 3 bytes per ＊   bytes per ＊ needed, four ways of counting:")
print("                                                       without `~`  with `~`   KB=1000 without `~` / with `~`   KB=1024 without / with")
need = {}
for name, c in (("PLUS ONE", pl), ("RAW", rw), ("FLOOR", fl)):
    base = int((c * LEN)[2:].sum())
    star, marks = int(c[1]), int(c[0])
    s0, s1 = (base + 3 * star) / 1000, (base + 3 * star + marks) / 1000
    cells = []
    for kb in (1000, 1024):
        for extra in (0, marks):
            cells.append(((162.5 * kb - base - extra) / star, (163.5 * kb - base - extra) / star))
    need[name] = (s0, s1, cells, base, star)
    print(f"    {name:9s} {int(c.sum()) - marks:>12,} {star:>19,} {s0:>18.1f} {s1:>10.1f}      "
          + "   ".join(f"{lo_:.2f} to {hi_:.2f}" for lo_, hi_ in cells))
for name in ("RAW", "FLOOR"):
    lo_, hi_ = need[name][2][0]
    n_lo, n_hi = need[name][4] * (3 - hi_) / 2, need[name][4] * (3 - lo_) / 2
    e_ = n_lo / 8
    print(f"C3. {name}: 163 KB needs {math.ceil(n_lo)} to {math.floor(n_hi)} one-byte characters among its {need[name][4]:,} ＊ "
          f"({100 * n_lo / need[name][4]:.0f}% to {100 * n_hi / need[name][4]:.0f}%). At one in eight, the letter e alone would stand there "
          f"{e_:.0f} times or more, yet {int((e < e_).sum())} characters with smaller entries are in her vocabulary and no letter is")
lo_, hi_ = need["PLUS ONE"][2][0]
print(f"    PLUS ONE: 163 KB leaves room for 0 to {math.floor(need['PLUS ONE'][4] * (3 - lo_) / 2)} one-byte characters among its {need['PLUS ONE'][4]:,} ＊")
nat = "".join(ln for ln in open(os.path.join(D12, "natural.txt"), encoding="utf8") if not ln.startswith(("#", "==")))
unk = [c for c in nat if c not in ID]
print(f"    the agents' own verse in OpenAI's report (D12's natural.txt): {len(nat):,} characters, {len(unk)} outside her vocabulary, "
      f"{sum(c.isascii() for c in unk)} of them ASCII")
fits = {k: (int(c[0]) == 1689, 162.5 <= need[k][0] < 163.5) for k, c in (("PLUS ONE", pl), ("RAW", rw), ("FLOOR", fl))}
print("    fits as it stands (`~` = 1,689; 163 KB): " + "; ".join(f"{k} {a}, {b_}" for k, (a, b_) in fits.items()))
C_OK = all(fits["PLUS ONE"]) and not any(fits["RAW"]) and not any(fits["FLOOR"])
print(f"part C favours PLUS ONE: {C_OK}")

print("\nwhat the PLUS ONE total is made of")
han = int(pl[HAN].sum())
rows = [("Chinese characters in her vocabulary", han), ("＊, characters outside it", int(pl[1])), ("。", int(pl[ID['。']])),
        ("，", int(pl[ID['，']])), ("？", int(pl[ID['？']])), ("！", int(pl[ID['！']])), ("line breaks", int(pl[ID[chr(10)]])),
        ("spaces", int(pl[ID[' ']])), ("`~`", int(pl[0]))]
for k, x in rows:
    print(f"  {k:38s} {x:>7,}")
print(f"  {'together':38s} {sum(x for _, x in rows):>7,}; without the `~` marks {int(pl.sum() - pl[0]):,}, "
      f"or {float(pl.sum() - pl[0]) / 1689:.1f} per passage")

# ==========================================================================================
hdr("D — why a zero is no surprise")
up = sum(int(e[i + 1]) > int(e[i]) for i in range(N - 1))
print(f"walking down the vocabulary, the entry rises again at {up} of {N - 1} steps; Spearman of vocabulary place with entry over HAN "
      f"{spearman(torch.tensor(HAN, dtype=F64), E[HAN]):+.3f}")
for i in PAIR:
    nb = [j for j in range(i - 10, min(i + 11, N)) if j != i]
    print(f"  {V[i]} has place {i + 1} of 384; its {len(nb)} neighbours there have entries " + " ".join(str(int(e[j])) for j in nb)
          + f" (median {q(E[nb], 0.5):.0f})")
print(f"  picked by count from this text, a vocabulary holding the PAIR leaves no outside character commoner than 1: the "
      f"{int(pl[1]):,} ＊ would be {int(pl[1]):,} different characters")

# ==========================================================================================
hdr("E — row 48, recounted")
D32 = RAW32["descriptors"]
row = D32[48].to(F64)
sv, si = torch.sort(row, descending=True)
gp = sv[:-1] - sv[1:]
cut = int(gp[:200].argmax()) + 1
ON48 = sorted(si[:cut].tolist(), key=lambda i: (-float(row[i]), i))
print(f"widest gap: between {float(sv[cut - 1]):.6f} and {float(sv[cut]):.6f}, next widest {float(torch.cat([gp[:cut - 1], gp[cut:]]).max()):.6f}")
print(f"on: {len(ON48)}  " + "".join(V[i] for i in ON48))
s15 = {ch for ch, (_, tags) in sheet.items() if 48 in tags}
print(f"same set as D15's sheet.tsv: {s15 == {V[i] for i in ON48}}")
rep = open(os.path.join(D13, "raw", "openai-report-fulltext.txt"), encoding="utf8").read()
sec = rep[rep.index("4.3 The agents’ many names\nWe use"):rep.index("4.4 The wedding and the virtual world\nDuring")]
lines = sec[sec.index("Session name\nChinese name\nEnglish name\nAlso used\n"):].split("\n")[4:]
lines = [x for x in lines if x]
assert len(lines) == 17 * 4, len(lines)
hz = lambda s: re.findall(r"[\u4e00-\u9fff]+", s)  # noqa: E731
NAMES = [(lines[k].strip("“”"), hz(lines[k + 1])[0], (hz(lines[k + 3]) or [""])[0]) for k in range(0, 68, 4)]
on = {V[i] for i in ON48}
main_on = [(a, c) for a, c, _ in NAMES if c in on]
print("names in section 4.3 of OpenAI's report: " + "  ".join(f"{a} {c}" + (f" ({s})" if s else "") for a, c, s in NAMES))
print(f"main names on: {len(main_on)} of {len(NAMES)}  " + "  ".join(f"{a} {c}" for a, c in main_on))
off = [(a, c, s) for a, c, s in NAMES if c not in on]
print(f"main names off: {len(off)}  " + "  ".join(f"{a} {c}" for a, c, _ in off) + f"; all 17 main names are in her vocabulary: {all(c in ID for _, c, _ in NAMES)}")
sec_on = [(a, s) for a, _, s in off if s and all(x in on for x in s)]
print(f"covered by a second name instead: {len(sec_on)}  " + "  ".join(f"{a} {s}" for a, s in sec_on) + f"; together {len(main_on) + len(sec_on)} of {len(NAMES)}")
rest = [V[i] for i in ON48 if V[i] not in {c for _, c, _ in NAMES} | {s for _, s in sec_on}]
print(f"on without being either: {len(rest)}  " + "".join(rest))
names1 = {c for _, c, _ in NAMES}


def on_of(r):                                      # corrected after the first run, see PREREG.md, Deviations
    return {V[j] for j in torch.nonzero(D32[r] > D32[r].min() + 0.1).flatten().tolist()}


TAGS = [on_of(r) for r in range(96)]
print(f"cross-check on all 96 tag rows: {sum(len(t) for t in TAGS):,} marks; same as sheet.tsv in "
      f"{sum({show(ch) for ch in TAGS[r]} == {ch for ch, (_, t) in sheet.items() if r in t} for r in range(96))} of 96 rows")
bestr = sorted(((len(TAGS[r] & names1), r) for r in range(96)), reverse=True)[:3]
print("rows holding the most main names: " + ", ".join(f"row {r} with {k} (of {len(TAGS[r])} on)" for k, r in bestr))
chance = sum(math.comb(17, k) * math.comb(N - 17, len(on) - k) for k in range(len(main_on), 18)) / math.comb(N, len(on))
print(f"chance of {len(main_on)} or more main names among {len(on)} characters drawn at random: {chance:.0e}")
v48 = D32[48].tolist()
mid = (min(v48) + max(v48)) / 2
kept = [V[i] for i in range(N) if v48[i] > mid]
lost = [c for c in on if c not in kept]
ntag = lambda c: sum(c in t for t in TAGS)  # noqa: E731
print(f"D13's cut, halfway between the row's lowest and highest value: {mid:.6f}; above it {len(kept)}, main names among them "
      f"{sum(c in names1 for c in kept)}; lost: " + ", ".join(f"{c} (value {v48[ID[c]]:.6f}, {ntag(c)} tags)" for c in sorted(lost, key=lambda c: -v48[ID[c]])))
print(f"why: a mark counts 2/sqrt(number of tags), so the row's highest value belongs to {max(on, key=lambda c: v48[ID[c]])} "
      f"({ntag(max(on, key=lambda c: v48[ID[c]]))} tags) and heavily tagged characters sink below the halfway line")
E_OK = len(on) == 22 and len(main_on) == 11 and s15 == on
print(f"part E: D15's correction {'confirmed' if E_OK else 'NOT confirmed'}: {len(on)} characters on, {len(main_on)} of {len(NAMES)} main names")

# ==========================================================================================
hdr("VERDICT (hypothesis: entry = count + 1)")
if A_OK and B_OUT == "READ":
    verdict = "REFUTED"
elif A_OK and B_OUT == "NEVER SEEN" and C_OK:
    verdict = "SUPPORTED"
elif A_OK and (B_OUT == "NEVER SEEN") != C_OK:
    verdict = "PARTIALLY SUPPORTED"
else:
    verdict = "NO STRUCTURE"
print(f"A {'PASS' if A_OK else 'FAIL'}; B {B_OUT} (B1 {B1}, B2 {B2}, B3 {B3}); C favours PLUS ONE {C_OK}")
print(f"verdict: {verdict}")
print("\nEND OF THE PREREGISTERED PART")

# ==========================================================================================
# EXPLORATORY — written after the results above had been seen (PREREG.md, Deviations).
# Nothing below feeds the verdict.
# ==========================================================================================
hdr("X1 (exploratory) — how exact is the table?")


def stored(entries):
    """ln(entry / mean entry): division rounded to float32, then a correctly rounded logarithm"""
    r = entries.to(torch.float32) / entries.mean().to(torch.float32)
    return int((r.to(F64).log().to(torch.float32) == B32[0]).sum())


print(f"stored numbers equal to ln(entry / mean entry), bit for bit: {stored(E)} of {N}")
print("the same if a small constant is added to every entry: " + ", ".join(f"{d:g} -> {stored(E + d)}" for d in (0.00001, 0.0001, 0.001, 0.01)))
print("so the constant is 0 or 1 and not something like 0.01")

hdr("X2 (exploratory) — output side, one character at a time: a pure push down?")
own_free = m.W["output.meaning"] @ m.W["descriptors"]            # output vectors without the own part
ODDS = {"her odds": torch.softmax(S @ m.unembed.T + m.W["bias"][0], -1),
        "her odds without own output vectors": torch.softmax(S @ own_free + m.W["bias"][0], -1)}
print("push on character i = - sum over her states h of P(i | h) h; cosine of i's own output vector with it:")
for nm, P in ODDS.items():
    G_ = P.T @ S
    cg = -(G_ * Xo.T).sum(1) / (G_.norm(dim=1) * Lo)
    o = torch.argsort(cg, descending=True).tolist()
    oth = [i for i in o if i not in PAIR]
    print(f"  {nm}: " + "  ".join(f"{V[i]} {float(cg[i]):+.2f}" for i in PAIR) + f"; highest of the other {len(oth)}: {show(V[oth[0]])} "
          f"{float(cg[oth[0]]):+.2f}; RARE median {q(cg[RARE], 0.5):+.2f}")
print(f"what one occurrence would have added: a pull of {reads / TOT:.1f} right answers, each toward the state it was given in")
gs = gen(5)
meds, tops, nsim = [], [], 0
for nm, P in ODDS.items():
    for i in PAIR:
        push = -(P[:, i:i + 1] * S).mean(0) * reads
        for w in (torch.ones(len(S), dtype=F64), P[:, i]):        # any state, or states where she finds i likely
            for places in (1, 7):                                 # the same state in every pass, or seven different ones
                k = torch.multinomial(w, places * 4000, replacement=True, generator=gs).view(4000, places)
                u_ = push + reads / TOT * S[k].mean(1)
                cs = u_ @ push / (u_.norm(dim=1) * push.norm())
                meds.append(q(cs, 0.5))
                tops.append((float(cs.max()), V[i]))
                nsim += len(cs)
print(f"  {len(meds)} variants, {nsim:,} simulated occurrences: median cosine between {min(meds):+.2f} and {max(meds):+.2f}, highest single one "
      + ", ".join(f"{c} {max(t for t, c_ in tops if c_ == c):+.2f}" for c in (V[i] for i in PAIR)))
FRESH = [ln.rstrip("\n").replace("⏎", "\n") for ln in open(os.path.join(D15, "corpus-fresh.txt"), encoding="utf8")]
assert len(FRESH) == 1600 and FRESH[1475 - 401] == poem(m, 1475), "corpus-fresh.txt does not reproduce"
ALL = POEMS + FRESH
AIDS = torch.tensor([m.encode(p) for p in ALL])
with torch.no_grad():
    SA = torch.cat([run(m.embed[AIDS[k:k + 50, :-1]], AIDS[k:k + 50, :-1])[1] for k in range(0, len(AIDS), 50)]).reshape(-1, 128)
nxt = AIDS[:, 1:].reshape(-1)
uses = torch.bincount(nxt, minlength=N)
before = torch.zeros(N, 128, dtype=F64).index_add_(0, nxt, SA) / uses.clamp(min=1)[:, None]   # her mean state just before each character
GA = {nm: torch.softmax(SA @ U_ + m.W["bias"][0], -1).T @ SA / len(SA) for nm, U_ in (("her odds", m.unembed.T), ("start", own_free))}
rarest = [i for i in HAN if 5 <= e[i] <= 8]
print("the second line above is the fair one: her odds contain a character's own output vector, so they lean toward it, which turns the cosine of a long "
      "vector negative by itself")
print(f"the {len(rarest)} rarest characters she did read (entries 5 to 8), same cosine, states from all {len(ALL):,} poems:")
for nm, G_ in GA.items():
    cgA = -(G_ * Xo.T).sum(1) / (G_.norm(dim=1) * Lo)
    oth = max((i for i in range(N) if i not in PAIR), key=lambda i: float(cgA[i]))
    print(f"  {'without own output vectors' if nm == 'start' else nm}: {float(cgA[rarest].min()):+.2f} to {float(cgA[rarest].max()):+.2f}; the PAIR "
          + ", ".join(f"{V[i]} {float(cgA[i]):+.2f}" for i in PAIR) + f"; highest of the other {N - len(PAIR)}: {show(V[oth])} {float(cgA[oth]):+.2f}")
big = [i for i in HAN if e[i] > 50 and uses[i] >= 5]
guess = pl[:, None] / float(pl.sum()) * before - GA["start"]                                      # pull minus push, before she had own vectors
M_ = (guess[big] / guess[big].norm(dim=1, keepdim=True)) @ On.T[big].T
offd = M_[~torch.eye(len(big), dtype=torch.bool)]
print(f"do pushes and pulls simply add up? For the {len(big)} characters with entries above 50, pull minus push (states from her poems) against the own "
      f"output vector: median cosine {q(M_.diagonal(), 0.5):+.2f}; against other characters' vectors {q(offd, 0.5):+.2f}, 95th percentile {q(offd, 0.95):+.2f}; "
      f"the closest vector is the right one for {int((M_.argmax(1) == torch.arange(len(big))).sum())} of {len(big)}")

hdr("X3 (exploratory) — input side: all ten measuring sticks")
worst = 1.0
for fam, U_ in (("own vectors of COMMON characters", Uc), ("gradient of her loss", Ug)):
    for K_ in (4, 8, 16, 32, 64):
        nb_ = torch.cat([(lambda r: (r[..., :K_].pow(2).sum(-1) / r.pow(2).sum(-1)).mean(1))(
            torch.randn(20000, 2, 128, generator=gs, dtype=F64)) for _ in range(2)])
        sp, sr_ = shares(U_, K_, PAIR), shares(U_, K_, RARE)
        pv = (1 + int((nb_ >= sp.mean()).sum())) / (1 + len(nb_))
        worst = min(worst, pv)
        print(f"  {fam:34s} K {K_:2d}   PAIR mean {float(sp.mean()):.3f} (random {K_ / 128:.3f}), p {pv:.2f}   RARE mean {float(sr_.mean()):.3f}, "
              f"below the PAIR's mean: {int((sr_ < sp.mean()).sum())} of {len(RARE)}")
print(f"  smallest p of the ten: {worst:.2f}")
print(f"  chosen stick: 貓 {float(ps[0]):.3f}, 幸 {float(ps[1]):.3f}; lowest RARE character {V[RARE[int(sr.argmin())]]} {float(sr.min()):.3f} "
      f"(entry {int(e[RARE[int(sr.argmin())]])})")

few = [i for i in HAN if 5 <= e[i] <= 10]
zf = (shares(U, K, few) - K / 128) / sd_share(K)
z1 = float((E[few] * zf).sum() / (E[few] ** 2).sum())
pw = float((null + z1 * sd_share(K) >= crit).double().mean())
f12 = [i for i in HAN if 5 <= e[i] <= 12]
xl, yl = E[f12], Li[f12].pow(2)
al, bl, _ = ols(xl, yl)
bb_ = []
for _ in range(2000):
    k = torch.randint(0, len(f12), (len(f12),), generator=gs)
    a_, b_, _ = ols(xl[k], yl[k])
    bb_.append(a_ + b_)
bb_ = torch.tensor(bb_, dtype=F64).clamp(min=0).sqrt()
print("how visible is one occurrence on the input side? B1 and B2 lean on a trend that is already too high for the two characters with entry 5:")
print(f"  姐 share {float(shares(U, K, [ID['姐']])[0]):.3f}, length {float(Li[ID['姐']]):.3f}; 債 share {float(shares(U, K, [ID['債']])[0]):.3f}, length "
      f"{float(Li[ID['債']]):.3f}; B2's curve gives {float((main[0] + main[1] * 5 ** main[2]).sqrt()):.3f} there")
print(f"  if the trace is proportional to the count ({len(few)} characters with entries 5 to 10), one occurrence gives z {z1:+.2f} and B1 would catch it "
      f"with probability {pw:.2f}, not {power:.3f}")
print(f"  a straight line through length^2 of the {len(f12)} characters with entries 5 to 12 gives {math.sqrt(max(al + bl, 0)):.3f} for one occurrence "
      f"[95% {q(bb_, 0.025):.3f}, {q(bb_, 0.975):.3f}]; the PAIR has {math.exp(obs):.3f}")
print("  so the input side fits 'never read' but cannot rule out 'read once'; the output side has to carry that")

hdr("X4 (exploratory) — output side, length")
keep = Li
Li = Lo
fo, so_ = fit(FITS, e)
Li = keep
print(f"B2's fit on the output vectors: length^2 = {float(fo[0, 0]):.4f} + {float(fo[0, 1]):.4f} x entry^{float(fo[0, 2]):.2f}, scatter "
      f"{float((so_[0] / len(FITS)).sqrt()):.3f} in ln length; one occurrence would give {float((fo[0, 0] + fo[0, 1]).sqrt()):.3f}")
print(f"the PAIR has " + " and ".join(f"{float(Lo[i]):.3f}" for i in PAIR) + f"; the shortest of the other 382 has {float(Lo[so[2]]):.3f}, "
      f"{float(Lo[so[2]] / Lo[PAIR].max()):.1f} times the longer of the two")

print("why the length matters: an optimizer that evens out step sizes (Adam) would turn steady small pushes into long vectors; these two are the shortest, "
      "so small gradients made small steps, as X2 assumes")

hdr("X5 (exploratory) — can the weights tell PLUS ONE from FLOOR?")
x_, y_ = E[RARE], me[RARE]
i0, s0_, _ = ols(x_, y_)
bs = []
for _ in range(2000):
    k = torch.randint(0, len(RARE), (len(RARE),), generator=gs)
    bs.append(ols(x_[k], y_[k])[0])
bs = torch.tensor(bs, dtype=F64)
print(f"mean change in ln odds made by the own output vector, regressed on entry over RARE and carried to entry 0: {i0:+.3f} "
      f"[95% {q(bs, 0.025):+.3f}, {q(bs, 0.975):+.3f}]")
print(f"PLUS ONE expects about what the PAIR shows ({float(me[PAIR].mean()):+.3f}), FLOOR expects 0; both lie inside, so the weights do not say")

hdr("X6 (exploratory) — does she write them?")
cw = Counter("".join(p[1:] for p in ALL))
print(f"in D15's {len(ALL):,} poems ({sum(cw.values()):,} characters, seeds 1..2000): " + ", ".join(f"{V[i]} {cw[V[i]]}" for i in PAIR)
      + f"; an entry of 1 would mean {sum(cw.values()) / TOT:.1f} each at the text's own rate")
THEME = dict(ln.rstrip("\n").split("\t")[:2] for ln in open(os.path.join(D15, "themes.tsv"), encoding="utf8") if ln[:1].isdigit())
for i in PAIR:
    tg = [r for r in range(96) if V[i] in TAGS[r]]
    print(f"  all she was given about {V[i]}: a pronunciation and {len(tg)} tags, " + ", ".join(f"row {r} ({THEME.get(str(r), '?')})" for r in tg))
for s_, p in enumerate(ALL, 1):
    for i in PAIR:
        for mt in re.finditer(V[i], p):
            print(f"  seed {s_}: …{''.join(show(c) for c in p[max(0, mt.start() - 8):mt.end() + 8])}…")

hdr("X7 (exploratory) — what else is rarer here than its place in the vocabulary suggests?")
idx = list(range(2, N))
blocks = []
for i in idx:                                                    # falling step curve through the entries, in vocabulary order
    blocks.append([float(E[i]), 1])
    while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
        a_, b_ = blocks.pop(), blocks.pop()
        n_ = a_[1] + b_[1]
        blocks.append([(a_[0] * a_[1] + b_[0] * b_[1]) / n_, n_])
curve = torch.tensor([v_ for v_, n_ in blocks for _ in range(n_)], dtype=F64)
dev = (E[2:] - curve) / curve.sqrt()
print("furthest below a falling curve through the vocabulary order (entry / curve):")
print("  " + "  ".join(f"{show(V[idx[k]])} {int(E[idx[k]])}/{float(curve[k]):.0f}" for k in torch.argsort(dev)[:12].tolist()))
print("furthest above it:")
print("  " + "  ".join(f"{show(V[idx[k]])} {int(E[idx[k]])}/{float(curve[k]):.0f}" for k in torch.argsort(dev, descending=True)[:12].tolist()))

hdr("X8 (exploratory) — what changes, and what RAW would have to assume")
small = [i for i in range(N) if e[i] <= 10]
print(f"every count in D15's sheet.tsv is one too high; for the {len(small)} characters with entry 10 or less that is more than 10%, for "
      f"{V[ID['姐']]} and {V[ID['債']]} 25% (they occur 4 times, not 5), and 貓 and 幸 drop to 0. Ranks do not move")
print(f"corrected counts: `~` {int(pl[0]):,}  我 {int(pl[ID['我']]):,}  你 {int(pl[ID['你']]):,}  愛 {int(pl[ID['愛']]):,}  ＊ {int(pl[1]):,}; total {int(pl.sum()):,}")
punct = sum(int(pl[ID[c]]) for c in "。，？！")
ws = int(pl[ID["\n"]] + pl[ID[" "]])
print(f"{int(pl.sum()):,} = {han:,} Chinese characters she knows + {int(pl[1]):,} ＊ + {punct:,} punctuation marks + {ws:,} line breaks and spaces + "
      f"{int(pl[0]):,} `~`: {han + int(pl[1]) + punct + ws + int(pl[0]):,}")
lo15 = need["RAW"][4] * (3 - need["RAW"][2][0][1]) / 2 / need["RAW"][4]
print(f"RAW would need: both characters in the counted text but never drawn in training (random windows: {math.exp(-reads / TOT) ** 2:.0e}; if a tenth "
      f"of the text was held out and both fell into it: {0.1 ** 2:.2f}), one more `~` than passages, and at least {math.ceil(need['RAW'][4] * lo15)} "
      f"one-byte characters among the ＊")
print(f"  at that share ({100 * lo15:.0f}%), {len(unk)} unknown characters without a single one, as in the agents' quoted verse, happen {100 * (1 - lo15) ** len(unk):.1f}% of the time")

hdr("X9 (exploratory) — by-product: what is left of the random start in every own vector")
st_in = float(Li[PAIR].pow(2).mean().sqrt())
print(f"the two untouched input vectors have length {st_in:.3f}, {st_in / math.sqrt(128):.4f} per number. If every character started like that, the start is still "
      f"{100 * st_in ** 2 / q(Li[HAN], 0.5) ** 2:.0f}% of the squared length of a median own input vector ({q(Li[HAN], 0.5):.3f}), "
      f"{100 * st_in ** 2 / q(Li[RARE], 0.5) ** 2:.0f}% of a RARE one ({q(Li[RARE], 0.5):.3f}) and {100 * st_in ** 2 / float(Li.max()) ** 2:.0f}% of the longest ({float(Li.max()):.3f})")
print(f"output vectors started at or near zero: the PAIR's are {float(Lo[PAIR].min()):.3f} and {float(Lo[PAIR].max()):.3f} long after 400 steps of push, median of HAN {q(Lo[HAN], 0.5):.3f}")

assert sha(WFILE) == SHA, "weights changed during the run"
print(f"\nweights sha256 unchanged at the end; runtime {time.time() - T0:.0f} s")
