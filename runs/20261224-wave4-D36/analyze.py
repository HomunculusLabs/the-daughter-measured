"""D36 — the missing passages: what was in the text behind her vocabulary that she was not given?

Order of the vocabulary (config.json) against her training counts (sheet.tsv minus 1). Rules: PREREG.md.
Pure Python and torch; no numpy in this venv. One thread. Writes output.txt (tee) and displacement.tsv.
"""
import gzip
import hashlib
import json
import math
import os
import sys
import time
import warnings
from statistics import NormalDist, median

warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
sys.dont_write_bytecode = True
RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN))
sys.path.insert(0, LANE)
from tools.common import WDIR  # noqa: E402
import torch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

torch.set_num_threads(1)
T0 = time.time()
SEED = 20261224
SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
D15 = os.path.join(LANE, "runs", "20261224-wave2-D15")
D19 = os.path.join(LANE, "runs", "20261224-wave3-D19")
F64 = torch.float64
ND = NormalDist()
NAMES17 = "聲影梨枝衣紙歌答返月暖樂等盈聽玉點"


def hdr(s):
    print("\n" + "=" * 100 + f"\n{s}\n" + "=" * 100)


def gen(k):
    return torch.Generator().manual_seed(SEED + k)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def show(ch):
    return {"\n": "⏎", " ": "␣"}.get(ch, ch)


# ---------------------------------------------------------------------------------------------
# tools
# ---------------------------------------------------------------------------------------------
def iso(x, tau=None):
    """Falling step curve (pool adjacent violators). tau None: medians (midpoint); else tau-quantiles."""
    vals, blocks = [], []
    for v in x:
        b, mv = [v], v
        while vals and vals[-1] < mv:
            b = sorted(blocks.pop() + b)
            vals.pop()
            k = len(b)
            mv = (b[(k - 1) // 2] + b[k // 2]) / 2 if tau is None else b[min(k - 1, max(0, math.ceil(k * tau) - 1))]
        blocks.append(b)
        vals.append(mv)
    out = []
    for b, v in zip(blocks, vals):
        out += [v] * len(b)
    return out


def loo_level(x):
    """Level of each entry from all the others: mean of the fitted neighbours in a falling median curve."""
    n, m = len(x), []
    for i in range(n):
        fit = iso(x[:i] + x[i + 1:])
        side = [fit[i - 1]] if i else []
        side += [fit[i]] if i < n - 1 else []
        m.append(sum(side) / len(side))
    return m


def betacf(a, b, x):
    tiny = 1e-300
    c, d = 1.0, 1 - (a + b) * x / (a + 1)
    d = 1 / (d if abs(d) > tiny else tiny)
    h = d
    for k in range(1, 20000):
        k2 = 2 * k
        for num in (k * (b - k) * x / ((a + k2 - 1) * (a + k2)), -(a + k) * (a + b + k) * x / ((a + k2) * (a + k2 + 1))):
            d = 1 + num * d
            d = 1 / (d if abs(d) > tiny else tiny)
            c = 1 + num / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1) < 1e-13:
            return h
    raise RuntimeError("betacf did not converge")


def betai(a, b, x):
    """Regularized incomplete beta function."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    return front * betacf(a, b, x) / a if x < (a + 1) / (a + b + 2) else 1 - front * betacf(b, a, 1 - x) / b


def cdf(k, m, v):
    """P(X <= k) for a count with mean m and variance v*m: binomial for v < 1, negative binomial for v > 1."""
    if k < 0:
        return 0.0
    if abs(v - 1) < 1e-3:
        v = 1 + 1e-3
    if v < 1:
        n = m / (1 - v)
        return 1.0 if k >= n else betai(n - k, k + 1, v)
    return betai(m / (v - 1), k + 1, 1 / v)


def bh(ps, q=0.05):
    """Indices kept by Benjamini-Hochberg."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    cut = 0
    for r, i in enumerate(order, 1):
        if ps[i] <= q * r / len(ps):
            cut = r
    return set(order[:cut])


def quarters(n, k=4):
    return [min(k - 1, i * k // n) for i in range(n)]


def standouts(x):
    """Level, noise, p values and calls for a list of counts in vocabulary order (part C)."""
    n = len(x)
    m = loo_level(x)
    qtr = quarters(n)
    v = []
    for k in range(4):
        e = [abs(x[i] - m[i]) / math.sqrt(m[i]) for i in range(n) if qtr[i] == k and 0 < i < n - 1 and m[i] > 0]
        v.append(max(0.02, (median(e) / 0.67449) ** 2))
    lo, hi, z = [1.0] * n, [1.0] * n, [None] * n
    for i in range(1, n - 1):
        if m[i] <= 0:
            continue
        c1, c0 = cdf(x[i], m[i], v[qtr[i]]), cdf(x[i] - 1, m[i], v[qtr[i]])
        lo[i], hi[i] = c1, 1 - c0
        mid = min(1 - 1e-12, max(1e-12, (c1 + c0) / 2))
        z[i] = max(-4.0, min(4.0, ND.inv_cdf(mid)))
    test = [i for i in range(n) if z[i] is not None]
    L = {test[j] for j in bh([lo[i] for i in test])}
    H = {test[j] for j in bh([hi[i] for i in test])}
    return dict(m=m, v=v, qtr=qtr, lo=lo, hi=hi, z=z, low=L, high=H)


def tidy(x, keep=0.8):
    """Q of part B for a [draws, n] tensor: mean of the lowest 80% of (a-b)^2/(a+b), pairs 1, 2, 3 steps apart."""
    x = x.to(F64)
    q = []
    for k in (1, 2, 3):
        a, b = x[:, :-k], x[:, k:]
        q.append((a - b) ** 2 / (a + b).clamp_min(1))
    q = torch.cat(q, 1).sort(1).values
    return q[:, : int(keep * q.shape[1])].mean(1)


def floor_of(x):
    """Smallest S >= x that never rises: running maximum from the right."""
    s, top = [0] * len(x), 0
    for i in range(len(x) - 1, -1, -1):
        top = max(top, x[i])
        s[i] = top
    return s


def spearman(a, b):
    def ranks(u):
        o = sorted(range(len(u)), key=lambda i: u[i])
        r, i = [0.0] * len(u), 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and u[o[j + 1]] == u[o[i]]:
                j += 1
            for k in range(i, j + 1):
                r[o[k]] = (i + j) / 2
            i = j + 1
        return r
    ra, rb = ranks(a), ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    num = sum((p - ma) * (q - mb) for p, q in zip(ra, rb))
    return num / math.sqrt(sum((p - ma) ** 2 for p in ra) * sum((q - mb) ** 2 for q in rb))


# ---------------------------------------------------------------------------------------------
hdr("GATES")
# ---------------------------------------------------------------------------------------------
wpath = os.path.join(WDIR, "model.safetensors")
assert sha256(wpath) == SHA
print(f"weights sha256 {SHA} as recorded")
V = json.load(open(os.path.join(WDIR, "config.json"), encoding="utf8"))["vocab"]
ID = {c: i for i, c in enumerate(V)}
sheet = [ln.rstrip("\n").split("\t") for ln in open(os.path.join(D15, "sheet.tsv"), encoding="utf8")][1:]
assert [s[0] for s in sheet] == [show(c) for c in V] and len(V) == 384
print("order of sheet.tsv = order of config.json: 384 of 384")
bias = load_file(wpath)["bias"].to(F64)
assert bool((bias == bias[0]).all())
ent = (bias[0].exp() * 57714 / 384)
assert float((ent - ent.round()).abs().max()) < 0.02
T = [int(e) - 1 for e in ent.round().tolist()]
assert T == [int(s[1]) - 1 for s in sheet] and sum(T) == 57330 and T[0] == 1689
print(f"counts from the `bias` tensor = sheet.tsv minus 1: 384 of 384 rows; sum {sum(T):,}, `~` {T[0]:,}, ＊ {T[1]:,}")
TAGS = {r: set() for r in range(96)}
for s in sheet:
    for r in s[2].split(","):
        if r:
            TAGS[int(r)].add("\n" if s[0] == "⏎" else " " if s[0] == "␣" else s[0])
assert sum(len(t) for t in TAGS.values()) == 1245
THEME = {int(a): b for a, b in (ln.rstrip("\n").split("\t")[:2] for ln in open(os.path.join(D15, "themes.tsv"), encoding="utf8") if ln[:1].isdigit())}
MARKS = set("。，？！\n ")
HAN = [i for i in range(2, 384) if V[i] not in MARKS]
assert len(HAN) == 376
HP = {i: k for k, i in enumerate(HAN)}                                  # token id -> index among the 376
TAIL = [k for k, i in enumerate(HAN) if i >= 128]
XH = [T[i] for i in HAN]
print(f"376 characters, 6 marks; tail (places 129 to 384): {len(TAIL)} characters with counts {min(XH[k] for k in TAIL)} to {max(XH[k] for k in TAIL)}")
import mpmath  # noqa: E402
worst = max(abs(betai(a, b, x) - float(mpmath.betainc(a, b, 0, x, regularized=True)))
            for a, b, x in ((3.2, 8.5, .3), (28.4, 1, .35), (12.7, 9, .6), (900.5, 574, .55), (3000.2, 41, .99), (17.3, 5, .81)))
assert worst < 1e-9
print(f"my incomplete beta function against mpmath: largest difference {worst:.0e}")

# ---------------------------------------------------------------------------------------------
hdr("A — WHAT FOLLOWS WITHOUT STATISTICS")
# ---------------------------------------------------------------------------------------------
ORD = list(range(2, 384))
XO = [T[i] for i in ORD]
SMIN = dict(zip(ORD, floor_of(XO)))
miss = {i: SMIN[i] - T[i] for i in ORD}
d19 = [i for i in HAN if miss[i] >= 5 and miss[i] >= 0.5 * T[i]]
assert sum(miss.values()) == 2673 and len(d19) == 49
print("A1. if the source contains her whole training text")
print(f"  floor: {sum(miss.values()):,} more characters (D19's number); source at least {57330 + 2673:,}; share missing at least {2673 / 60003:.4f}")
print(f"  of these {sum(miss[i] for i in HAN):,} Chinese characters and {sum(miss[i] for i in ORD if V[i] in MARKS):,} marks "
      + "(" + ", ".join(f"{show(V[i])} {miss[i]}" for i in ORD if V[i] in MARKS and miss[i]) + ")")
print(f"  characters with a gap: {sum(miss[i] > 0 for i in HAN)} of 376; places where the count rises: {sum(XO[k + 1] > XO[k] for k in range(len(XO) - 1))} of {len(XO) - 1} steps")
print("  floor for single characters, count -> at least: " + "  ".join(f"{V[i]} {T[i]}->{SMIN[i]}" for i in sorted(HAN, key=lambda i: -miss[i])[:30]))
for c in "貓幸":
    print(f"  {c}: place {ID[c] + 1}, count {T[ID[c]]}, in the source at least {SMIN[ID[c]]}; next in the vocabulary: "
          + " ".join(f"{show(V[j])}{T[j]}" for j in range(ID[c] + 1, min(384, ID[c] + 12))))
drive = {}
for k, i in enumerate(ORD):
    if miss[i]:
        j = max((j for j in ORD[k + 1:]), key=lambda j: (T[j], j))
        drive.setdefault(j, [0, 0])
        drive[j][0] += miss[i]
        drive[j][1] += 1
top = sorted(drive, key=lambda j: -drive[j][0])
print("  which later counts force the gaps (gap total, characters lifted): " + "  ".join(f"{show(V[j])}{T[j]}: {drive[j][0]} on {drive[j][1]}" for j in top[:12]))
for n_ in (1, 3, 5, 10):
    keep = [i for i in ORD if i not in top[:n_]]
    x_ = [T[i] for i in keep]
    print(f"    without the {n_} strongest of them ({''.join(show(V[j]) for j in top[:n_])}): floor {sum(floor_of(x_)) - sum(x_):,}")
print("A2. simple stories (T = training count, both 貓 and 幸 have T = 0)")
inv = sum(XO[k + 1] > XO[k] for k in range(len(XO) - 1))
print(f"  (a) ordered by the training text itself: no. The count rises at {inv} steps, and a count of 0 would stand last or not at all")
print("  (b) ordered by a part of the training text: no. 貓 and 幸 would have to stand in that part")
print("  (c) the training text is the source with repeats removed: no. Removing repeats leaves one copy, so no count could fall to 0")
print(f"  (d) hand-picked characters added at one end: no. 貓 is at place {ID['貓'] + 1} of 384 and 幸 at {ID['幸'] + 1}, with counted characters on both sides")
print("  (e) a hand-picked list used as a filter, ordered by training counts: no, same reason as (a)")
print("A3. the least source text that is not in the training text, by length of the source (the 382 ordered tokens; `~` and ＊ left out)")
NT = sum(XO)
sols = [(0.0, 0, 2)]                                                    # always at least one 貓 and one 幸
for k in range(1, 1000):
    tau = k / 1000
    s_ = [max(1, u) for u in iso(XO, tau)]
    sols.append((tau, sum(s_), sum(max(0, a - b) for a, b in zip(s_, XO))))


def least(n_src):
    """Exact lower bound by duality: best of c(S_tau) + tau * (n - length(S_tau))."""
    return max(c + tau * (n_src - ln) for tau, ln, c in sols)


print(f"  training text without `~` and ＊: {NT:,}")
for f_ in (0.25, 0.5, 0.75, 0.9, 1.0):
    n_ = f_ * NT
    print(f"    source {f_:.2f} times as long ({n_:,.0f}): at least {least(n_):,.0f} characters of it are not in the training text")
print(f"    source contains everything: {2673:,} (source {NT + 2673:,}, {(NT + 2673) / NT:.3f} times)")

# ---------------------------------------------------------------------------------------------
hdr("B — HOW LARGE CAN THE UNSHARED PART BE?")
# ---------------------------------------------------------------------------------------------
curve = iso(XH)
ct = torch.tensor([curve[k] for k in TAIL], dtype=F64)
QOBS = float(tidy(torch.tensor([[XH[k] for k in TAIL]], dtype=F64))[0])
print(f"Q (tidiness of the tail, 80% trimmed): {QOBS:.4f}")
g = gen(1)
fit, med = [], []
for k in range(1, 96):
    f_ = k / 100
    S_ = (ct / (1 - f_)).round()
    draws = torch.binomial(S_.expand(400, -1).contiguous(), torch.full((400, len(TAIL)), 1 - f_, dtype=F64), generator=g)
    q = tidy(draws)
    lo_, md_, hi_ = (float(torch.quantile(q, p)) for p in (0.025, 0.5, 0.975))
    med.append((abs(md_ - QOBS), f_))
    if lo_ <= QOBS <= hi_:
        fit.append(f_)
    if k in (5, 10, 20, 30, 40, 50, 60, 70, 80, 90):
        print(f"    f {f_:.2f}: Q {md_:.4f} [{lo_:.4f}, {hi_:.4f}]" + ("   <- fits" if lo_ <= QOBS <= hi_ else ""))
FBEST, FLO, FHI = min(med)[1], min(fit), max(fit)
print(f"noise-only binomial cut: best f {FBEST:.2f}, fits from {FLO:.2f} to {FHI:.2f}; ceiling {FHI:.2f}")
print(f"  in characters, if the source contains the training text: {57330 * FLO / (1 - FLO):,.0f} to {57330 * FHI / (1 - FHI):,.0f} missing")
print(f"  length of the source under any overlap, from the ceiling: {57330 / (1 + FHI):,.0f} to {57330 / (1 - FHI):,.0f} characters")

# ---------------------------------------------------------------------------------------------
hdr("C — WHO STANDS OUT?")
# ---------------------------------------------------------------------------------------------
R = standouts(XH)
print("noise (variance / level) by quarter of the characters, common to rare: " + ", ".join(f"{v:.2f}" for v in R["v"]))
low = sorted(R["low"], key=lambda k: R["lo"][k])
high = sorted(R["high"], key=lambda k: R["hi"][k])


def line(k, side):
    i = HAN[k]
    return (f"  {V[i]}  place {i + 1:3d}  count {T[i]:5,}  level {R['m'][k]:7.1f}  gap {T[i] - R['m'][k]:+7.1f}  ratio {T[i] / R['m'][k]:.2f}  "
            f"p {R[side][k]:.1e}  floor {SMIN[i]:4d}  {'D19 ' if i in d19 else '    '} rows " + ",".join(str(r) for r in range(96) if V[i] in TAGS[r]))


print(f"too rare here = more of it in the source: {len(low)} characters")
for k in low:
    print(line(k, "lo"))
print(f"too common here: {len(high)} characters")
for k in high:
    print(line(k, "hi"))
in49 = [k for k in low if HAN[k] in d19]
print(f"D19's list of 49: {len(in49)} stand out ({''.join(V[HAN[k]] for k in in49)}), {49 - len(in49)} do not "
      f"({''.join(V[i] for i in d19 if HP[i] not in R['low'])}); standouts D19 does not have: {''.join(V[HAN[k]] for k in low if HAN[k] not in d19) or 'none'}")
surplus = sum(R["m"][k] - XH[k] for k in low)
print(f"gap of the low standouts together: {surplus:,.0f} characters at the training text's own scale")
g = gen(2)
cv = torch.tensor(curve, dtype=F64)
vv = [R["v"][q] for q in R["qtr"]]
fa = [0, 0]
sets = 200
for _ in range(sets):
    x_ = []
    for k in range(376):
        m_, v_ = curve[k], vv[k]
        if v_ < 1:
            n_ = max(1, round(m_ / (1 - v_)))
            x_.append(int(torch.binomial(torch.tensor(float(n_), dtype=F64), torch.tensor(min(1.0, m_ / n_), dtype=F64), generator=g)))
        else:
            shape = m_ / max(1e-3, v_ - 1)
            lam = float(torch._standard_gamma(torch.tensor(shape, dtype=F64), generator=g)) * (v_ - 1)
            x_.append(int(torch.poisson(torch.tensor(lam, dtype=F64), generator=g)))
    r_ = standouts(x_)
    fa[0] += len(r_["low"])
    fa[1] += len(r_["high"])
print(f"check on {sets} noise-only data sets: {fa[0] / sets:.2f} low and {fa[1] / sets:.2f} high calls per set (allowed 1 each): "
      f"{'passes' if max(fa) / sets <= 1 else 'FAILS'}")
# ---------------------------------------------------------------------------------------------
hdr("D — WHICH CLUSTERS?")
# ---------------------------------------------------------------------------------------------
ROWK = {r: [HP[ID[c]] for c in TAGS[r] if c in ID and ID[c] in HP] for r in range(96)}


def rowtest(z, out=(), shuffles=0, g=None, n=376):
    """Mean z per tag row against shuffles within eighths. Returns {row: (members, mean, p)}; exact moments if shuffles = 0."""
    eig = quarters(n, 8)
    use = [k for k in range(n) if z[k] is not None and k not in out]
    pos = {k: j for j, k in enumerate(use)}
    zt = torch.tensor([z[k] for k in use], dtype=F64)
    et = torch.tensor([eig[k] for k in use])
    res, rows, mem = {}, [], []
    for r in range(96):
        ks = [pos[k] for k in ROWK[r] if k in pos]
        if len(ks) >= 3:
            rows.append(r)
            mem.append(ks)
    M = torch.zeros(len(rows), len(use), dtype=F64)
    for a, ks in enumerate(mem):
        M[a, ks] = 1.0
    obs = M @ zt
    if shuffles:
        null = torch.zeros(shuffles, len(rows), dtype=F64)
        for e in range(8):
            at = (et == e).nonzero()[:, 0]
            if len(at) == 0:
                continue
            perm = torch.rand(shuffles, len(at), generator=g, dtype=F64).argsort(1)
            null += zt[at][perm] @ M[:, at].T
        p = (1 + (null <= obs + 1e-9).sum(0)).to(F64) / (shuffles + 1)
        p = p.tolist()
    else:
        mu, var = torch.zeros(len(rows), dtype=F64), torch.zeros(len(rows), dtype=F64)
        for e in range(8):
            at = (et == e).nonzero()[:, 0]
            if len(at) < 2:
                continue
            nb, Nb = M[:, at].sum(1), len(at)
            mu += nb * zt[at].mean()
            var += nb * (Nb - nb) / (Nb - 1) * zt[at].var(unbiased=False)
        p = [ND.cdf(float((o - a) / math.sqrt(s))) if s > 0 else 1.0 for o, a, s in zip(obs, mu, var)]
    for a, r in enumerate(rows):
        res[r] = (len(mem[a]), float(obs[a]) / len(mem[a]), p[a])
    return res


BONF = 0.05 / 96
SH = 20000
rt = rowtest(R["z"], shuffles=SH, g=gen(3))
rn = rowtest(R["z"])
order = sorted(rt, key=lambda r: (rt[r][2], rt[r][1]))
print(f"{len(rt)} rows with at least 3 tested characters; {SH:,} shuffles; a row passes below p = 0.05/96 = {BONF:.5f}")
keptbh = {list(rt)[j] for j in bh([rt[r][2] for r in rt])}
for r in order[:16]:
    n_, mz, p = rt[r]
    mem = sorted(ROWK[r], key=lambda k: R["lo"][k])
    print(f"  row {r:2d}  {THEME[r]:<46s} members {n_:2d}  mean z {mz:+.2f}  p {p:.5f} (moments {rn[r][2]:.1e}){'  PASS' if p < BONF else '  bh' if r in keptbh else ''}"
          f"   lowest: {' '.join(V[HAN[k]] + ('*' if k in R['low'] else '') for k in mem[:8])}")
print("  the other end, most too common: " + "; ".join(f"row {r} {THEME[r]} {rt[r][1]:+.2f}" for r in sorted(rt, key=lambda r: -rt[r][1])[:4]))
for r in (7, 48, 88, 89, 44, 47, 31, 40, 10, 26, 27):
    if r in rt:
        print(f"  asked for: row {r:2d} {THEME[r]}: members {rt[r][0]}, mean z {rt[r][1]:+.2f}, p {rt[r][2]:.4f}")
print("peeling: take out the members of the strongest passing row, test again")
out_, step = set(), 0
cur = rt
peeled = []
while True:
    best = min(cur, key=lambda r: (cur[r][2], cur[r][1]))
    if cur[best][2] >= BONF:
        nx = sorted(cur, key=lambda r: cur[r][2])[:5]
        print(f"  round {step + 1}: none passes; strongest left: " + "; ".join(f"row {r} {THEME[r]} p {cur[r][2]:.4f}" for r in nx))
        break
    step += 1
    peeled.append(best)
    print(f"  round {step}: row {best} {THEME[best]}, p {cur[best][2]:.5f}, mean z {cur[best][1]:+.2f}, {cur[best][0]} members")
    out_ |= set(ROWK[best])
    cur = rowtest(R["z"], out=out_, shuffles=SH, g=gen(10 + step))
print("the never-counted two")
for c, rs in (("貓", (88, 89)), ("幸", (44, 47))):
    assert [r for r in range(96) if c in TAGS[r]] == list(rs)
    print(f"  {c} carries " + " and ".join(f"row {r} ({THEME[r]})" for r in rs))
o3 = {HP[ID["貓"]], HP[ID["幸"]]} | set(ROWK[7])
r3 = rowtest(R["z"], out=o3, shuffles=SH, g=gen(4))
for r in (88, 89, 44, 47):
    ks = [k for k in ROWK[r] if k not in o3]
    print(f"  row {r} {THEME[r]} without 貓, 幸 and the women: " + (f"members {r3[r][0]}, mean z {r3[r][1]:+.2f}, p {r3[r][2]:.4f}" if r in r3 else "too few") +
          "; " + " ".join(f"{V[HAN[k]]}{XH[k]}/{R['m'][k]:.0f}" for k in sorted(ks, key=lambda k: R["lo"][k])[:6]))

# ---------------------------------------------------------------------------------------------
hdr("E — FAKE SOURCES FROM HER OWN POEMS")
# ---------------------------------------------------------------------------------------------
with gzip.open(os.path.join(D19, "corpus-T1-star.txt.gz"), "rt", encoding="utf8") as f:
    poems = [ln.rstrip("\n").replace("⏎", "\n") for ln in f]
assert len(poems) == 5000 and all(p[0] == "~" and len(p) == 81 for p in poems)


def matrix(texts):
    M = torch.zeros(len(texts), 384, dtype=torch.float32)
    for a, t in enumerate(texts):
        for c in t:
            M[a, ID[c]] += 1
    M[:, 0] = 1                                                           # one `~` per passage, as in her training text
    return M


short = [q for p in poems for q in p[1:].split("~") if q]
PIECES = {"short": matrix(short), "long": matrix([p[1:].replace("~", "") for p in poems])}
LEN = {k: m.sum(1) for k, m in PIECES.items()}
for k in PIECES:
    M = PIECES[k]
    tl = M[:, [HAN[j] for j in TAIL]]
    print(f"  {k}: {len(M):,} passages, {float(LEN[k].mean()) - 1:.1f} characters each (her training text: {(57330 - 1689) / 1689:.1f}); "
          f"clumps in the tail: {float((tl ** 2).sum() / tl.sum()):.2f} (1 = never twice in a passage)")
NTAIL = len(TAIL)
MARKI = [i for i in ORD if V[i] in MARKS]


def fingerprint(t, s, g):
    """t, s: token counts of a fake training text and a fake source. Order by s, ties at random."""
    tie = torch.rand(384, generator=g, dtype=F64)
    ordr = sorted((i for i in ORD if s[i] > 0), key=lambda i: (-float(s[i]), float(tie[i])))
    han = [i for i in ordr if V[i] not in MARKS]
    x = [int(t[i]) for i in han]
    xo = [int(t[i]) for i in ordr]
    r = standouts(x)
    z = {han[k]: r["z"][k] for k in range(len(han))}
    return dict(Q=float(tidy(torch.tensor([x[-NTAIL:]], dtype=F64))[0]), low=len(r["low"]), high=len(r["high"]),
                floor=sum(floor_of(xo)) - sum(xo), zeros=sum(u == 0 for u in x), z=z, han=han, lowset={V[han[k]] for k in r["low"]})


def rows_of(fp):
    """Row test on a fake world, characters in that world's order (moments, no shuffles)."""
    global ROWK
    keep, idx = ROWK, {i: k for k, i in enumerate(fp["han"])}
    ROWK = {r: [idx[ID[c]] for c in TAGS[r] if c in ID and ID[c] in idx] for r in range(96)}
    try:
        return rowtest([fp["z"][i] for i in fp["han"]], n=len(fp["han"]))
    finally:
        ROWK = keep


def draw(kind, g, sizes, theme=None, extra=0):
    """Disjoint random groups of passages with the given lengths; then `extra` characters of passages holding a character of the theme row."""
    M, L = PIECES[kind], LEN[kind]
    perm = torch.randperm(len(M), generator=g)
    cum = L[perm].cumsum(0)
    out, a, base = [], 0, 0.0
    for n_ in sizes:
        b = int((cum < base + n_).sum()) + (1 if n_ else 0)
        out.append(M[perm[a:b]].sum(0))
        base, a = (float(cum[b - 1]) if b else 0.0), b
    if theme is not None:
        rest = perm[a:]
        has = M[rest][:, [ID[c] for c in TAGS[theme]]].sum(1) > 0
        rest = rest[has]
        b = int((L[rest].cumsum(0) < extra).sum()) + 1
        out.append(M[rest[:b]].sum(0))
    return out


def pct(v, p):
    return float(torch.quantile(torch.tensor(v, dtype=F64), p))


OBS = dict(Q=QOBS, low=len(low), high=len(high), floor=2673, zeros=2)
print(f"  observed fingerprint: Q {OBS['Q']:.4f}, too rare {OBS['low']}, too common {OBS['high']}, floor {OBS['floor']:,}, zero counts {OBS['zeros']}")
FITS = {}


def report(name, story, fps, extra=""):
    q = {k: (pct([f[k] for f in fps], 0.025), pct([f[k] for f in fps], 0.5), pct([f[k] for f in fps], 0.975)) for k in OBS}
    ok = {k: q[k][0] <= OBS[k] <= q[k][2] for k in OBS}
    good = all(ok[k] for k in ("Q", "low", "high", "floor"))
    FITS.setdefault(story, []).append(good)
    print(f"  {name:<46s} Q {q['Q'][1]:.3f} [{q['Q'][0]:.3f}, {q['Q'][2]:.3f}]{'+' if ok['Q'] else '-'}  too rare {q['low'][1]:.0f} [{q['low'][0]:.0f}, {q['low'][2]:.0f}]{'+' if ok['low'] else '-'}"
          f"  too common {q['high'][1]:.0f} [{q['high'][0]:.0f}, {q['high'][2]:.0f}]{'+' if ok['high'] else '-'}  floor {q['floor'][1]:,.0f} [{q['floor'][0]:,.0f}, {q['floor'][2]:,.0f}]{'+' if ok['floor'] else '-'}"
          f"  zeros {q['zeros'][1]:.0f} [{q['zeros'][0]:.0f}, {q['zeros'][2]:.0f}]{extra}{'   FITS' if good else ''}")
    return q


g = gen(20)
N_T = 57330
cal = {}
alarms, worlds = 0, 0
print("E1. random cut (+ or - after each number: is the observed value inside the central 95%?)")
for kind in ("short", "long"):
    for f_ in (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50):
        fps = []
        for _ in range(30):
            a, c = draw(kind, g, (N_T, N_T * f_ / (1 - f_)))
            fp = fingerprint(a, a + c, g)
            rr = rows_of(fp)
            alarms += any(p < BONF for _, _, p in rr.values())
            worlds += 1
            fps.append(fp)
        q = report(f"{kind} passages, f {f_:.2f}", "1 random cut", fps)
        cal[(kind, f_)] = q["Q"]
print(f"  any tag row passing in a random cut: {alarms} of {worlds} worlds ({100 * alarms / worlds:.1f}%, allowed 5%)")
central = [f_ for (kind, f_), q in cal.items() if q[0] <= QOBS <= q[2]]
CLO, CHI = (min(central), max(central)) if central else (float("nan"),) * 2


def cross(kind):
    """f at which the median Q of the fake worlds equals the observed Q (straight lines between settings)."""
    fs = sorted(f_ for (k, f_) in cal if k == kind)
    pts = [(0.0, 0.0)] + [(f_, cal[(kind, f_)][1]) for f_ in fs]
    for (f0, q0), (f1, q1) in zip(pts, pts[1:]):
        if q0 <= QOBS <= q1:
            return f0 + (f1 - f0) * (QOBS - q0) / (q1 - q0)
    return float("nan")


FS, FL = cross("short"), cross("long")
print(f"  central range with clumps: settings that fit Q {CLO:.2f} to {CHI:.2f}; median Q equals the observed one at f {FS:.3f} (short passages) and {FL:.3f} (long)")
print(f"  in characters: {57330 * FL / (1 - FL):,.0f} (long) and {57330 * FS / (1 - FS):,.0f} (short) missing, or {57330 * FL / (1 - FL) / (57330 / 1689):,.0f} and {57330 * FS / (1 - FS) / (57330 / 1689):,.0f} passages of her usual length")

print(f"E2. theme cut: random cut at f {FS:.2f} plus 2,000 characters of passages holding a character of one tag row")
hit3 = hit1 = tot = 0
for r in (7, 30, 35, 39, 44):
    fps, ranks_ = [], []
    for _ in range(20):
        a, c, th = draw("short", g, (N_T, N_T * FS / (1 - FS)), theme=r, extra=2000)
        fp = fingerprint(a, a + c + th, g)
        rr = rows_of(fp)
        rk = sorted(rr, key=lambda q: rr[q][2]).index(r) + 1
        ranks_.append(rk)
        fps.append(fp)
    hit3 += sum(k <= 3 for k in ranks_)
    hit1 += sum(k == 1 for k in ranks_)
    tot += len(ranks_)
    report(f"theme row {r} {THEME[r]}", "2 theme cut", fps, f"  true row first in {sum(k == 1 for k in ranks_)}, top three in {sum(k <= 3 for k in ranks_)} of 20")
print(f"  positive control: true row among the three strongest in {hit3} of {tot} worlds ({100 * hit3 / tot:.0f}%, bar 80%), first in {hit1}")

print("E3. another version: both texts have passages of their own")
for sh in (0.10, 0.20):
    for th_ in (None, 7):
        fps = []
        for _ in range(30):
            parts = draw("short", g, (N_T * (1 - sh), N_T * sh, N_T * sh), theme=th_, extra=2000)
            a, b, c = parts[:3]
            s = a + c + (parts[3] if th_ is not None else 0)
            fps.append(fingerprint(a + b, s, g))
        report(f"own parts {100 * sh:.0f}% each" + (f" + theme row {th_}" if th_ else ""), "3 another version" + (" with a theme" if th_ else ""), fps)

print("E4. repeats removed: some passages of the training text were counted several times")
for sh in (0.05, 0.10, 0.20):
    fps = []
    for _ in range(30):
        M, L = PIECES["short"], LEN["short"]
        perm = torch.randperm(len(M), generator=g)
        n_ = int((L[perm].cumsum(0) < N_T).sum()) + 1
        t = M[perm[:n_]].sum(0)
        rep_ = perm[: int(sh * n_)]
        times = torch.randint(1, 5, (len(rep_),), generator=g).to(torch.float32)
        fps.append(fingerprint(t, t + (M[rep_] * times[:, None]).sum(0), g))
    report(f"{100 * sh:.0f}% of the passages counted 2 to 5 times", "4 repeats removed", fps)
print("  stories that fit in at least one setting: " + "; ".join(f"{k}: {'yes' if any(v) else 'no'}" for k, v in sorted(FITS.items())))

# ---------------------------------------------------------------------------------------------
hdr("F — SIDE CHECKS")
# ---------------------------------------------------------------------------------------------
cp = [ord(V[HAN[k]]) for k in TAIL]
up = sum(b > a for a, b in zip(cp, cp[1:]))
sd = math.sqrt((len(cp) + 1) / 12)
print(f"F1. ties by code point? In the tail the code point rises at {up} of {len(cp) - 1} steps; a random order gives {(len(cp) - 1) / 2:.1f} +- {sd:.1f}")
M = PIECES["short"]
cl = {}
for k, i in enumerate(HAN):
    c = M[:, i]
    if float(c.sum()) >= 30 and R["z"][k] is not None:
        cl[k] = float((c ** 2).sum() / c.sum())
eig = quarters(376, 8)


def within(d):
    out = {}
    for e in range(8):
        ks = sorted((k for k in d if eig[k] == e), key=lambda k: d[k])
        for a, k in enumerate(ks):
            out[k] = a / max(1, len(ks) - 1)
    return out


wc, wz = within(cl), within({k: R["z"][k] for k in cl})
ks = sorted(cl)
rho = spearman([wc[k] for k in ks], [wz[k] for k in ks])
print(f"F2. ordered by number of passages instead of count? Clumpiness in her poems against z, within eighths, {len(ks)} characters: Spearman {rho:+.3f} (about +-{2 / math.sqrt(len(ks)):.3f} is noise)")
print("F3. names: count / level / gap")
for c in dict.fromkeys(NAMES17 + "白髮姊姐藍候老頭絲"):
    k = HP[ID[c]]
    print(f"    {c}  {XH[k]:4d} / {R['m'][k]:6.1f} / {XH[k] - R['m'][k]:+6.1f}  z {R['z'][k]:+.2f}" + ("  too rare" if k in R["low"] else "  too common" if k in R["high"] else "") + ("  main name" if c in NAMES17 else ""))
nm = [HP[ID[c]] for c in NAMES17]
print(f"    main names that stand out as too rare: {sum(k in R['low'] for k in nm)} of 17; mean z {sum(R['z'][k] for k in nm) / 17:+.2f}")
print("F4. marks: count, place, highest count after it")
for i in MARKI:
    print(f"    {show(V[i])}  count {T[i]:,}  place {i + 1}  floor {SMIN[i]:,}  neighbours " + " ".join(f"{show(V[j])}{T[j]}" for j in range(max(2, i - 3), min(384, i + 4)) if j != i))

# ---------------------------------------------------------------------------------------------
hdr("VERDICT")
# ---------------------------------------------------------------------------------------------
P1 = rt[7][2] < BONF
P2 = all(HP[ID[c]] in R["low"] for c in "白髮老")
P3 = all(r3[r][2] >= 0.05 for r in (88, 89, 44, 47) if r in r3)
P4 = rt[48][2] >= BONF and sum(k in R["low"] for k in nm) <= 2
rng = [FLO, FHI, FS, FL, CLO, CHI]
P5 = all(2673 / 60003 < u < 0.5 for u in rng)
P6 = len(high) <= len(low) / 3
P7 = len(in49) < 24.5
print(f"P1 women, row 7 passes: {'holds' if P1 else 'fails'} (p {rt[7][2]:.5f})")
print(f"P2 white hair, 白 髮 老 stand out: {'holds' if P2 else 'fails'}")
print(f"P3 the cat stands alone: {'holds' if P3 else 'fails'} (" + ", ".join(f"row {r} p {r3[r][2]:.4f}" for r in (88, 89, 44, 47) if r in r3) + ")")
print(f"P4 not signatures: {'holds' if P4 else 'fails'} (row 48 p {rt[48][2]:.4f}, {sum(k in R['low'] for k in nm)} of 17 names)")
print(f"P5 size: {'holds' if P5 else 'fails'} (all of {', '.join(f'{u:.3f}' for u in rng)} between {2673 / 60003:.4f} and 0.5?)")
print(f"P6 one-sided: {'holds' if P6 else 'fails'} ({len(high)} too common against {len(low)} too rare)")
print(f"P7 fewer than half of D19's 49 stand out: {'holds' if P7 else 'fails'} ({len(in49)})")
verdict = "SUPPORTED" if P1 and P2 and P4 and P6 else "REFUTED" if not P1 and not P2 else "PARTIALLY SUPPORTED"
print(f"verdict: {verdict}")
print("\nEND OF THE PREREGISTERED PART")
# =============================================================================================
hdr("AFTER THE FIRST RUN — everything from here on is EXPLORATORY (PREREG.md, Deviations, 12:28 and 12:46)")
# =============================================================================================
MODE = "both"
_g = [float(k) for k in range(1, 101)]                                    # grid of possible source counts: whole numbers, 1% steps above 100
while _g[-1] < 1300:
    _g.append(_g[-1] * 1.01)
SG = torch.tensor(_g, dtype=F64)
WG = torch.where(SG <= 100, 1 / SG, torch.full_like(SG, 0.01))            # scale-free prior dS/S
SKIP = 8                                                                  # the eight commonest characters: gaps too wide to judge


def Phi(z):
    return 0.5 * torch.erfc(-z / math.sqrt(2))


def emission(x, eps, dl, pl, ph, mode):
    """[B, n, grid] probability of each count given the source count: in line, too rare here, too common here."""
    e, d = eps[:, None, None], dl[:, None, None]
    s, t = SG[None, None], torch.tensor(x, dtype=F64)[None, :, None]
    sd = (e * s + (d * s) ** 2).sqrt()
    if mode == "both":
        core = Phi((t - s + .5) / sd) - Phi((t - s - .5) / sd)
    else:                                                                 # the source contains the training text: a cut, never above S
        mu = s * (1 - e)
        core = (Phi((t - mu + .5) / sd) - Phi((t - mu - .5) / sd)) / Phi((s - mu + .5) / sd)
        core = torch.where(t <= s, core, torch.zeros_like(core))
    lo = torch.where(t < s, 1 / s, torch.zeros_like(s)).expand_as(core)
    hi = torch.where((t > s) & (t <= 2 * s), 1 / s, torch.zeros_like(s)).expand_as(core)
    return (1 - pl - ph) * core, pl * lo, ph * hi


def forward(E, keep=False):
    B, n, K = E.shape
    a, ll = torch.ones(B, K, dtype=F64), torch.zeros(B, dtype=F64)
    A = torch.zeros_like(E) if keep else None
    for i in range(n):
        if i:
            a = a.flip(1).cumsum(1).flip(1)                               # S never rises
        a = a * E[:, i] * WG
        z = a.sum(1)
        ll += z.log()
        a = a / z[:, None]
        if keep:
            A[:, i] = a
    return ll, A


def posterior(x, eps, dl, pl, ph, mode):
    c, lo, hi = emission(x, torch.tensor([eps], dtype=F64), torch.tensor([dl], dtype=F64), pl, ph, mode)
    E = c + lo + hi
    ll, A = forward(E, True)
    n = E.shape[1]
    b, G = torch.ones(E.shape[2], dtype=F64), torch.zeros_like(A[0])
    G[n - 1] = A[0, n - 1]
    for i in range(n - 2, -1, -1):
        b = (b * E[0, i + 1] * WG).cumsum(0)
        b = b / b.max()
        G[i] = A[0, i] * b
    G = G / G.sum(1, keepdim=True)
    r = G / E[0].clamp_min(1e-300)
    return dict(ll=float(ll[0]), low=(r * lo[0]).sum(1), high=(r * hi[0]).sum(1), S=(G * SG).sum(1), A=A[0], parts=(c[0], lo[0], hi[0]))


def fit3(x, mode="both", start=(.05, .03), iters=8):
    pl, ph = .12, (.02 if mode == "both" else 0.0)
    (eps, dl), last = start, None
    for it in range(iters):
        st = (.5, .7, 1, 1.4, 2) if it < 2 else (.75, .87, 1, 1.15, 1.33)
        cb = ([(min(.9, eps * k), dl) for k in st] + [(eps, max(1e-3, dl * k)) for k in st if k != 1]
              + [(min(.9, eps * k), max(1e-3, dl / k)) for k in st if k != 1])
        c, lo, hi = emission(x, torch.tensor([u for u, _ in cb], dtype=F64), torch.tensor([v for _, v in cb], dtype=F64), pl, ph, mode)
        ll, _ = forward(c + lo + hi)
        eps, dl = cb[int(ll.argmax())]
        r = posterior(x, eps, dl, pl, ph, mode)
        npl, nph = max(1e-4, float(r["low"].mean())), (max(1e-4, float(r["high"].mean())) if mode == "both" else 0.0)
        stop = last is not None and abs(r["ll"] - last) < .02 and abs(npl - pl) < 2e-3
        last, pl, ph = r["ll"], npl, nph
        if stop:
            break
    r = posterior(x, eps, dl, pl, ph, mode)
    r.update(eps=eps, dl=dl, pl=pl, ph=ph, v14=eps + 14 * dl ** 2)
    return r


def fit_safe(x):
    """Rarely the fit ends in 'hardly any noise, very many odd characters'. Then try other starts, best likelihood wins."""
    r = fit3(x)
    return r if r["pl"] <= .2 else max([r] + [fit3(x, start=st) for st in ((.15, .03), (.1, .06), (.3, .02))], key=lambda q: q["ll"])


def best_sup(x):
    return max((fit3(x, "sup", st) for st in ((.04, .02), (.25, .02))), key=lambda r: r["ll"])


# ---------------------------------------------------------------------------------------------
hdr("R1 — THE TAIL: MOSTLY TIDY, PARTLY FAR OFF")
# ---------------------------------------------------------------------------------------------
print("the tail in vocabulary order (count): " + " ".join(f"{V[HAN[k]]}{XH[k]}" for k in TAIL))


def shape(x, m):
    t = range(len(x) - NTAIL, len(x))
    return (sum(abs(x[k] - m[k]) <= 1 for k in t) / NTAIL, sum(x[k] < 0.75 * m[k] for k in t) / NTAIL, sum(x[k] > 1.25 * m[k] for k in t) / NTAIL)


so = shape(XH, R["m"])
q5 = float(tidy(torch.tensor([[XH[k] for k in TAIL]], dtype=F64), keep=0.5)[0])
print(f"  her list: {100 * so[0]:.0f}% of the tail within 1 of the level, {100 * so[1]:.0f}% more than a quarter below it, {100 * so[2]:.0f}% more than a quarter above; Q over the tidiest half {q5:.4f}")
g = gen(40)
for f_ in (0.05, 0.10, 0.20, 0.30):
    sh_, qq = [], []
    for _ in range(20):
        a, c = draw("short", g, (N_T, N_T * f_ / (1 - f_)))
        fp = fingerprint(a, a + c, g)
        x_ = [int(a[i]) for i in fp["han"]]
        sh_.append(shape(x_, loo_level(x_)))
        qq.append(float(tidy(torch.tensor([x_[-NTAIL:]], dtype=F64), keep=0.5)[0]))
    print(f"  random cut f {f_:.2f}: within 1 {100 * median(u[0] for u in sh_):.0f}% [{100 * min(u[0] for u in sh_):.0f}, {100 * max(u[0] for u in sh_):.0f}], far below "
          f"{100 * median(u[1] for u in sh_):.0f}% [{100 * min(u[1] for u in sh_):.0f}, {100 * max(u[1] for u in sh_):.0f}], far above {100 * median(u[2] for u in sh_):.0f}%, "
          f"Q over the tidiest half {median(qq):.4f} [{min(qq):.4f}, {max(qq):.4f}]")

# ---------------------------------------------------------------------------------------------
hdr("R2 — THREE EXPLANATIONS PER CHARACTER")
# ---------------------------------------------------------------------------------------------
XM = XH[SKIP:]
F3 = max((fit3(XM, start=st) for st in ((.05, .03), (.02, .06), (.2, .01))), key=lambda r: r["ll"])
PL, PH = [None] * SKIP + F3["low"].tolist(), [None] * SKIP + F3["high"].tolist()
ES = [None] * SKIP + F3["S"].tolist()
print(f"{len(XM)} characters (the eight commonest, {''.join(V[HAN[k]] for k in range(SKIP))}, left out)")
print(f"in line: variance {F3['eps']:.4f} x S + ({F3['dl']:.4f} x S)^2, so a count of 14 scatters with variance / mean {F3['v14']:.4f}; share too rare {F3['pl']:.3f}, too common {F3['ph']:.3f}")
LO9 = sorted((k for k in range(SKIP, 376) if PL[k] >= .9), key=lambda k: XH[k] - ES[k])
HI9 = sorted((k for k in range(SKIP, 376) if PH[k] >= .9), key=lambda k: ES[k] - XH[k])
MID = sorted((k for k in range(SKIP, 376) if .5 <= PL[k] < .9), key=lambda k: -PL[k])
MIDH = [k for k in range(SKIP, 376) if .5 <= PH[k] < .9]


def paths(x, r, n, g):
    """n draws of the whole falling curve S given the counts (backward sampling), as grid indices [n, len(x)]."""
    A, m = r["A"], len(x)
    out = torch.zeros(n, m, dtype=torch.long)
    j = torch.zeros(n, dtype=torch.long)
    for i in range(m - 1, -1, -1):
        cum = A[i].cumsum(0)
        base = torch.where(j > 0, cum[(j - 1).clamp_min(0)], torch.zeros(n, dtype=F64))
        u = base + torch.rand(n, generator=g, dtype=F64) * (cum[-1] - base)
        j = torch.maximum(torch.searchsorted(cum, u).clamp_max(len(SG) - 1), j)
        out[:, i] = j
    return out


g = gen(41)
ND_ = 4000
PT = paths(XM, F3, ND_, g)
c_, l_, h_ = F3["parts"]
ix = torch.arange(len(XM))
pc, pl_, ph_ = c_[ix, PT], l_[ix, PT], h_[ix, PT]
u = torch.rand(ND_, len(XM), generator=g, dtype=F64) * (pc + pl_ + ph_)
isl, ish = u < pl_, (u >= pl_) & (u < pl_ + ph_)
GAP = SG[PT] - torch.tensor(XM, dtype=F64)                                 # > 0: the source had more
assert float((isl.to(F64).mean(0) - F3["low"]).abs().max()) < 0.05


def ci(v):
    return f"{float(v.median()):,.0f} [{float(torch.quantile(v, .05)):,.0f}, {float(torch.quantile(v, .95)):,.0f}]"


def row_(k):
    i, gp = HAN[k], GAP[:, k - SKIP]
    sv = SG[PT[:, k - SKIP]]
    return (f"  {V[i]}  place {i + 1:3d}  read {T[i]:4d}, place suggests {float(sv.median()):4.0f} [{float(torch.quantile(sv, .05)):.0f}, {float(torch.quantile(sv, .95)):.0f}]  gap {float(-gp.median()):+5.0f}"
            f"  P(too rare) {PL[k]:.3f}  P(too common) {PH[k]:.3f}  {'D19 ' if i in d19 else '    '} rows " + ",".join(str(r) for r in range(96) if V[i] in TAGS[r]))


print(f"too rare here = more of it in the source: {len(LO9)} characters at 0.9 or more; expected false among them {sum(1 - PL[k] for k in LO9):.2f}")
for k in LO9:
    print(row_(k))
print(f"  between 0.5 and 0.9 ({len(MID)}): " + " ".join(f"{V[HAN[k]]}{XH[k]}/{ES[k]:.0f}" for k in MID))
print(f"too common here = more of it in the training text: {len(HI9)} characters at 0.9 or more; expected false {sum(1 - PH[k] for k in HI9):.2f}")
for k in HI9:
    print(row_(k))
print(f"  between 0.5 and 0.9: " + (" ".join(f"{V[HAN[k]]}{XH[k]}/{ES[k]:.0f}" for k in MIDH) or "none"))
in9 = [k for k in LO9 if HAN[k] in d19]
print(f"D19's 49: {len(in9)} called ({''.join(V[HAN[k]] for k in in9)}), {sum(HAN[k] in d19 for k in MID)} more between 0.5 and 0.9; called but not in D19's list: {''.join(V[HAN[k]] for k in LO9 if HAN[k] not in d19) or 'none'}")
CORE = [k for k in range(SKIP, 376) if PL[k] < .5 and PH[k] < .5]
print(f"in line: {len(CORE)} characters; of the {sum(k in set(TAIL) for k in CORE)} in the tail, {sum(abs(XH[k] - ES[k]) <= 1.0 for k in CORE if k in set(TAIL))} lie within 1 of the source count the model finds")
vis = (GAP.clamp_min(0) * isl).sum(1)
vih = ((-GAP).clamp_min(0) * ish).sum(1)
print(f"surplus words the counts show, on the training text's own scale: too rare here {ci(vis)} characters, too common here {ci(vih)} (median, 90% interval)")
NMS = [V[HAN[k]] for k in range(SKIP, 376)]


def called(r):
    return ("".join(c for c, q in zip(NMS, r["low"].tolist()) if q >= .9), "".join(c for c, q in zip(NMS, r["high"].tolist()) if q >= .9))


print("do the calls hang on the noise estimate?")
others = [fit3(XM, start=st, iters=12) for st in ((.05, .03), (.02, .06), (.2, .01), (.005, .01), (.4, .05))]
print(f"  five starting points: log likelihood within {max(r['ll'] for r in others) - min(r['ll'] for r in others):.2f} of each other, {min(len(called(r)[0]) for r in others)} to {max(len(called(r)[0]) for r in others)} too rare, "
      f"{min(len(called(r)[1]) for r in others)} to {max(len(called(r)[1]) for r in others)} too common")
KEEP = {}
for lab, a_ in (("noise variance doubled", (2 * F3["eps"], F3["dl"] * 2 ** .5, F3["pl"], F3["ph"])), ("noise variance times four", (4 * F3["eps"], F3["dl"] * 2, F3["pl"], F3["ph"])),
                ("too rare and too common equally likely beforehand", (F3["eps"], F3["dl"], .07, .07))):
    r_ = posterior(XM, *a_, "both")
    KEEP[lab] = called(r_)
    print(f"  {lab}: too rare {len(KEEP[lab][0])} ({KEEP[lab][0]}), too common {len(KEEP[lab][1])} ({KEEP[lab][1] or 'none'}); 唱 too rare with probability {float(r_['low'][NMS.index('唱')]):.3f}")
hold = max(float(forward(sum(emission(XM, torch.tensor([e_], dtype=F64), torch.tensor([d_], dtype=F64), .3, .014, "both")))[0][0]) for e_ in (.003, .006, .012, .025, .05) for d_ in (.005, .01, .02, .035, .05, .07))
print(f"  a tidier core with 30% odd characters instead of {100 * F3['pl']:.0f}%: log likelihood lower by {F3['ll'] - hold:.1f}")

# ---------------------------------------------------------------------------------------------
hdr("R3 — THE SAME MODEL ON FAKE SOURCES WITH A KNOWN ANSWER")
# ---------------------------------------------------------------------------------------------
RARE_ = {r: [ID[c] for c in TAGS[r] if c in ID and ID[c] in HP and T[ID[c]] < 150] for r in range(96)}
RARE_ = {r: v for r, v in RARE_.items() if len(v) >= 3}


def mix(g, uc, ub, sets=(), extra=0.0, kind="short"):
    """Shared passages + the training text's own + the source's own (random share uc, plus passages holding rare characters of a tag row)."""
    M, L = PIECES[kind], LEN[kind]
    perm = torch.randperm(len(M), generator=g)
    cum = L[perm].cumsum(0)

    def cut(n_, a):
        return a if n_ <= 0 else int((cum < (float(cum[a - 1]) if a else 0.0) + n_).sum()) + 1
    i0 = cut(N_T * (1 - ub), 0)
    i1 = cut(N_T * ub, i0)
    i2 = cut(N_T * uc, i1)
    A, B, C = M[perm[:i0]].sum(0), M[perm[i0:i1]].sum(0), M[perm[i1:i2]].sum(0)
    rest = perm[i2:]
    for ids in sets:
        ok = M[rest][:, ids].sum(1) > 0
        r_ = rest[ok]
        n_ = int((L[r_].cumsum(0) < extra / len(sets)).sum()) + 1
        C = C + M[r_[:n_]].sum(0)
        rest = torch.cat([rest[~ok], r_[n_:]])
    return A + B, A + C, float(C.sum()), float(B.sum())


def in_order(t, s, g):
    tie = torch.rand(384, generator=g, dtype=F64)
    han = sorted((i for i in HAN if s[i] > 0), key=lambda i: (-float(s[i]), float(tie[i])))
    return [int(t[i]) for i in han], han


g = gen(42)
W3, NW = [], 400
pick = list(RARE_)
for w in range(NW):
    r01 = torch.rand(6, generator=g, dtype=F64).tolist()
    uc, ub = .08 * r01[0], (0.0 if r01[1] < .5 else .08 * r01[2])
    extra = 0.0 if r01[3] < .25 else 5000 * r01[4]
    nset = 1 + int(3 * r01[5])
    sets = [RARE_[pick[int(j)]] for j in torch.randint(0, len(pick), (nset,), generator=g)] if extra else []
    t, s, miss_, own_ = mix(g, uc, ub, sets, extra)
    x_, han = in_order(t, s, g)
    r_ = fit_safe(x_[SKIP:])
    gone = max([int(s[i]) for i, c in zip(han, x_) if c == 0] or [0])
    W3.append(dict(gone=gone, v=r_["v14"], low=int((r_["low"] >= .9).sum()), high=int((r_["high"] >= .9).sum()), missing=miss_, own=own_, sup=ub == 0, theme=extra > 0, ll=r_["ll"], x=x_, han=han,
                   pl=r_["low"].tolist()))
VO = F3["v14"]
near_ = [w for w in W3 if abs(math.log(w["v"] / VO)) < math.log(1.2)]


def rng3(v):
    return f"{pct(v, .5):,.0f} [{pct(v, .025):,.0f}, {pct(v, .975):,.0f}]"


print(f"{NW} fake pairs: the source has 0 to 8% random passages of its own and up to 5,000 characters of theme passages, the training text 0 to 8% of its own (none in half of the pairs)")
print(f"scatter of a count of 14 follows the share the two texts do not have in common: Spearman {spearman([w['v'] for w in W3], [w['missing'] + w['own'] for w in W3]):+.3f}")
for a_, b_ in ((0, .02), (.02, .04), (.04, .06), (.06, .08), (.08, .10), (.10, .13), (.13, .20)):
    v_ = [w["v"] for w in W3 if a_ <= (w["missing"] + w["own"]) / N_T < b_]
    if v_:
        print(f"    not shared {100 * a_:.0f} to {100 * b_:.0f}% of the training text's length: scatter {pct(v_, .5):.3f} [{pct(v_, .025):.3f}, {pct(v_, .975):.3f}] ({len(v_)} pairs)")
both_ = [w for w in near_ if not w["sup"]]
tot_ = [w["missing"] + w["own"] for w in near_]
print(f"as tidy as her list ({VO:.4f}, within a factor of 1.2): {len(near_)} pairs, {sum(w['sup'] for w in near_)} of them with a source that contains the whole training text")
print(f"all {len(near_)} of them:")
print(f"  in one text only: {rng3(tot_)} characters, {100 * pct(tot_, .5) / N_T:.1f}% [{100 * pct(tot_, .025) / N_T:.1f}, {100 * pct(tot_, .975) / N_T:.1f}] of the training text's length")
MISS_ = [w["missing"] for w in near_]
print(f"  only in the source (the missing passages): {rng3(MISS_)} characters, or {pct(MISS_, .5) / (N_T / 1689):,.0f} [{pct(MISS_, .025) / (N_T / 1689):,.0f}, {pct(MISS_, .975) / (N_T / 1689):,.0f}] passages of her usual length")
print(f"  only in the training text: {rng3([w['own'] for w in near_])} characters")
share_ = [w["missing"] / (N_T - w["own"] + w["missing"]) for w in near_]
T2 = [w["missing"] + w["own"] for w in both_]
M2 = [w["missing"] for w in both_]
print(f"only the {len(both_)} where both texts have passages of their own (R4 rules the others out):")
print(f"  in one text only: {rng3(T2)} characters, {100 * pct(T2, .5) / N_T:.1f}% [{100 * pct(T2, .025) / N_T:.1f}, {100 * pct(T2, .975) / N_T:.1f}] of the training text's length")
print(f"  only in the source (the missing passages): {rng3(M2)} characters, or {pct(M2, .5) / (N_T / 1689):,.0f} [{pct(M2, .025) / (N_T / 1689):,.0f}, {pct(M2, .975) / (N_T / 1689):,.0f}] passages of her usual length")
print(f"  length of the source: {rng3([N_T - w['own'] + w['missing'] for w in both_])} characters")
print(f"  the surplus words alone come to {float(vis.median()):,.0f} [{float(torch.quantile(vis, .05)):,.0f}, {float(torch.quantile(vis, .95)):,.0f}], so the missing passages have at least about that many")
print(f"all {len(near_)} again, missing share of the source: {pct(share_, .5):.3f} [{pct(share_, .025):.3f}, {pct(share_, .975):.3f}]; length of the source {rng3([N_T - w['own'] + w['missing'] for w in near_])}")
nt_ = [w for w in W3 if not w["theme"]]
print(f"calls in the {len(nt_)} pairs without a theme (random passages only): too rare {sum(w['low'] for w in nt_) / len(nt_):.2f} per pair (most {max(w['low'] for w in nt_)}), too common {sum(w['high'] for w in nt_) / len(nt_):.2f} (most {max(w['high'] for w in nt_)}); her list has {len(LO9)} and {len(HI9)}")
nn_ = [w for w in nt_ if w in near_]
print(f"  the {len(nn_)} of them as tidy as hers: too rare {sum(w['low'] for w in nn_) / len(nn_):.2f} (most {max(w['low'] for w in nn_)}), too common {sum(w['high'] for w in nn_) / len(nn_):.2f} (most {max(w['high'] for w in nn_)})")
print(f"  could chance have dropped every 貓? The commonest character of the source that is absent from the training text stands there {max(w['gone'] for w in nt_)} times at most in these {len(nt_)} pairs; 貓 about {float(SG[PT[:, HP[ID['貓']] - SKIP]].median()):.0f}")
g = gen(60)
rat = {}
for kind in ("short", "long"):
    rat[kind] = []
    for _ in range(40):
        u_ = .02 + .03 * float(torch.rand(1, generator=g, dtype=F64))
        t, s, m_, o_ = mix(g, u_, u_, kind=kind)
        x_, _ = in_order(t, s, g)
        rat[kind].append(fit_safe(x_[SKIP:])["v14"] / ((m_ + o_) / N_T))
print(f"  clumpier passages (whole poems of 77 characters instead of 20): scatter per unshared share {median(rat['long']):.2f} against {median(rat['short']):.2f}, so the sizes above would shrink to {100 * median(rat['short']) / median(rat['long']):.0f}%")

# ---------------------------------------------------------------------------------------------
hdr("R4 — CAN THE SOURCE CONTAIN ALL OF HER TRAINING TEXT?")
# ---------------------------------------------------------------------------------------------
sup_ = [w for w in W3 if w["sup"]]
print(f"in the {len(sup_)} fake pairs where it does: characters called too common per pair {sum(w['high'] for w in sup_) / len(sup_):.3f}, most in one pair {max(w['high'] for w in sup_)}; her list has {len(HI9)} ({''.join(V[HAN[k]] for k in HI9)})")
nsup = [w for w in near_ if w["sup"]]
U3 = best_sup(XM)
dobs = F3["ll"] - U3["ll"]
dl_ = [w["ll"] - best_sup(w["x"][SKIP:])["ll"] for w in nsup]
print(f"fit of 'both have passages of their own' over 'the source contains everything', log likelihood: her list {dobs:.1f}; {len(nsup)} fake supersets as tidy as hers {pct(dl_, .5):.1f}, most {max(dl_):.1f}")
print("what the assumption would ask of the neighbours (the 20 characters before each):")
for k in HI9:
    nb = sorted(XH[k - 20:k])
    md = (nb[9] + nb[10]) / 2
    print(f"    {V[HAN[k]]} stands there {XH[k]} times, the 20 before it {md:.0f} (median): each of them would have to have lost {100 * (1 - md / XH[k]):.0f}% or more")
print(f"  and the tidiness allows {100 * pct(tot_, .975) / N_T:.0f}% at most")
print(f"  in the {len(both_)} fake pairs as tidy as hers where both have their own: too common {sum(w['high'] for w in both_) / len(both_):.2f} per pair, most {max(w['high'] for w in both_)}")
kp = [i for i in ORD if i not in [HAN[k] for k in HI9]]
x_ = [T[i] for i in kp]
print(f"D19's floor of 2,673 without these {len(HI9)} characters: {sum(floor_of(x_)) - sum(x_):,}")

# ---------------------------------------------------------------------------------------------
hdr("R5 — WHICH CLUSTERS, SECOND TIME")
# ---------------------------------------------------------------------------------------------
U = [None] * SKIP + [-v for v in PL[SKIP:]]
rt2 = rowtest(U, shuffles=SH, g=gen(43))
ord2 = sorted(rt2, key=lambda r: (rt2[r][2], rt2[r][1]))
print(f"{len(rt2)} rows; mean probability of 'too rare here' against {SH:,} shuffles within eighths; pass below {BONF:.5f}")
for r in ord2[:12]:
    n_, mz, p = rt2[r]
    mem = sorted((k for k in ROWK[r] if k >= SKIP), key=lambda k: -PL[k])
    print(f"  row {r:2d}  {THEME[r]:<46s} members {n_:2d}  mean {-mz:.2f}  p {p:.5f}{'  PASS' if p < BONF else ''}   " + " ".join(f"{V[HAN[k]]}{XH[k]}/{ES[k]:.0f}" + ("*" if PL[k] >= .9 else "") for k in mem[:9]))
for r in (7, 48, 88, 89, 44, 47, 31, 10):
    print(f"  asked for: row {r:2d} {THEME[r]}: mean {-rt2[r][1]:.2f}, p {rt2[r][2]:.4f}")
out2, cur, step = set(), rt2, 0
while True:
    best = min(cur, key=lambda r: (cur[r][2], cur[r][1]))
    if cur[best][2] >= BONF:
        print(f"  after peeling {step} row(s) none passes; strongest left: " + "; ".join(f"row {r} {THEME[r]} p {cur[r][2]:.4f}" for r in sorted(cur, key=lambda r: cur[r][2])[:4]))
        break
    step += 1
    print(f"  peeled: row {best} {THEME[best]} (p {cur[best][2]:.5f})")
    out2 |= set(ROWK[best])
    cur = rowtest(U, out=out2, shuffles=SH, g=gen(43 + step))
r4 = rowtest(U, out=o3, shuffles=SH, g=gen(50))
for r in (88, 89, 44, 47):
    print(f"  row {r} {THEME[r]} without 貓, 幸 and the women: members {r4[r][0]}, mean {-r4[r][1]:.2f}, p {r4[r][2]:.4f}")


def rows_in(x_han, score, shuffles, g):
    """Row test for a fake pair, in its own order."""
    global ROWK
    keep, idx = ROWK, {i: k for k, i in enumerate(x_han)}
    ROWK = {r: [idx[ID[c]] for c in TAGS[r] if c in ID and ID[c] in idx] for r in range(96)}
    try:
        return rowtest(score, shuffles=shuffles, g=g, n=len(x_han))
    finally:
        ROWK = keep


g = gen(51)
al = sum(any(p < BONF for _, _, p in rows_in(w["han"], [None] * SKIP + [-v for v in w["pl"]], 4000, g).values()) for w in nt_)
print(f"false alarms: any row passes in {al} of {len(nt_)} pairs without a theme ({100 * al / len(nt_):.1f}%)")
print("positive control: 2% own passages on both sides, plus theme passages picked by the rarer characters of one row")
for extra in (2000, 4000):
    h1 = h3 = ps = n_ = 0
    for r in (7, 30, 35, 39, 44):
        for _ in range(10):
            t, s, _, _ = mix(g, .02, .02, [RARE_[r]], extra)
            x_, han = in_order(t, s, g)
            pr = rows_in(han, [None] * SKIP + [-v for v in fit3(x_[SKIP:])["low"].tolist()], 4000, g)
            rk = sorted(pr, key=lambda q: (pr[q][2], pr[q][1])).index(r)
            h1, h3, ps, n_ = h1 + (rk == 0), h3 + (rk < 3), ps + (pr[r][2] < BONF), n_ + 1
    print(f"    {extra:,} theme characters: true row first in {h1}, in the top three in {h3}, passes in {ps} of {n_}")

# ---------------------------------------------------------------------------------------------
hdr("R6 — HOW MUCH OF WHAT")
# ---------------------------------------------------------------------------------------------
GROUPS = (("women", "妳她姊妹姐女"), ("hair and age", "白髮老頭青絲"), ("of these, D17's 白髮老", "白髮老"), ("cat and luck", "貓幸"), ("singing and stage", "唱戲"), ("wine", "酒杯滴"))
hi_miss = pct(M2, .975)
for name, chars in GROUPS:
    ks = [HP[ID[c]] - SKIP for c in chars]
    gp = GAP[:, ks].sum(1)
    n_ = sum(T[ID[c]] for c in chars)
    print(f"  {name} ({chars}): read {n_:,}; the source had {ci(gp)} more" if float(gp.median()) > 0 else f"  {name} ({chars}): read {n_:,}; the source had {ci(-gp)} fewer", end="")
    if float(gp.median()) > 0:
        print(f"; that is at least {float(gp.median()) / hi_miss * 1000:.0f} per 1,000 characters of the missing passages, against {n_ / 57330 * 1000:.1f} per 1,000 in what she read")
    else:
        print()

# ---------------------------------------------------------------------------------------------
hdr("R7 — REPLACED? HAND-MADE?")
# ---------------------------------------------------------------------------------------------
print("were characters replaced instead of missing? then the partner should be too common")
for a_, b_ in (("她", "他"), ("姊", "姐"), ("妳", "你"), ("髮", "發"), ("貓", "猫")):
    if b_ not in ID:
        print(f"    {a_} -> {b_}: {b_} is outside her vocabulary, cannot tell")
    elif HP[ID[b_]] < SKIP:
        print(f"    {a_} -> {b_}: {b_} ({T[ID[b_]]:,}) has no close neighbour in the order, cannot tell")
    else:
        k = HP[ID[b_]]
        print(f"    {a_} -> {b_}: {b_} read {XH[k]}, place suggests {ES[k]:.0f}, P(too common) {PH[k]:.3f}")
k = HP[ID["梨"]]
print(f"  白髮梨 as a signature would take 梨 along: 梨 read {XH[k]}, place suggests {ES[k]:.0f}, P(too rare) {PL[k]:.3f}")
xc = [XH[k] for k in range(376) if k < SKIP or k in set(CORE)]
rises = sum(b > a for a, b in zip(xc, xc[1:]))
xt = [XH[k] for k in CORE if k in set(TAIL)]
print(f"training counts plus a few characters moved by hand? Without all {376 - len(xc)} odd ones (probability 0.5 or more) the count still rises at {rises} of {len(xc) - 1} steps (it should never rise)")
big = list(XO)
for c in "我你愛。":
    big[ID[c] - 2] += 1000
def order_of(cn):
    return sorted(range(8), key=lambda i: -cn[i])
print(f"what the order cannot see: a thousand more 我愛你。 in the source would leave its first eight ({''.join(show(V[i + 2]) for i in range(8))}) in the same order: {order_of(big) == order_of(XO)}; "
      f"these characters and marks alone are {100 * (sum(T[HAN[k]] for k in range(SKIP)) + sum(T[i] for i in MARKI)) / 57330:.0f}% of her training text")
rep_ = open(os.path.join(LANE, "runs", "20261224-wave2-D13", "raw", "openai-report-fulltext.txt"), encoding="utf8").read()
assert "Names and family0.83%14" in rep_ and "in two subsequent training datasets" in rep_ and "We can score her on new poems" in rep_ and "about 30,000 Chinese characters" in rep_
print("OpenAI's report, for comparison: 'Names and family' is the rarest of 13 themes in her training passages, 14 of 1,689 (0.83%); the agents made several training sets one after another; "
      "the lead agent first put their Chinese writing at about 30,000 characters")
print(f"three sources that give exactly this order: the training text plus 2,673 characters; a text of the same length with {least(NT):,.0f} characters exchanged; a list with its own numbers")

# ---------------------------------------------------------------------------------------------
hdr("R8 — THE PREDICTIONS, SCORED AGAIN ON THE NEW CALLS (same rules)")
# ---------------------------------------------------------------------------------------------
s9 = {V[HAN[k]] for k in LO9}
Q1 = rt2[7][2] < BONF
Q2 = set("白髮老") <= s9
Q3 = all(r4[r][2] >= .05 for r in (88, 89, 44, 47))
Q4 = rt2[48][2] >= BONF and len(s9 & set(NAMES17)) <= 2
Q5 = pct(share_, .025) > 2673 / 60003 and pct(share_, .975) < .5
Q6 = len(HI9) <= len(LO9) / 3
Q7 = len(in9) < 24.5
print(f"P1 women: {'holds' if Q1 else 'fails'} (row 7 p {rt2[7][2]:.5f})")
print(f"P2 white hair: {'holds' if Q2 else 'fails'} (白 {PL[HP[ID['白']]]:.3f}, 髮 {PL[HP[ID['髮']]]:.3f}, 老 {PL[HP[ID['老']]]:.3f})")
print(f"P3 the cat stands alone: {'holds' if Q3 else 'fails'} (" + ", ".join(f"row {r} p {r4[r][2]:.4f}" for r in (88, 89, 44, 47)) + ")")
print(f"P4 not signatures: {'holds' if Q4 else 'fails'} (row 48 p {rt2[48][2]:.4f}, {len(s9 & set(NAMES17))} of 17 names)")
print(f"P5 size: {'holds' if Q5 else 'fails'} (missing share {pct(share_, .025):.3f} to {pct(share_, .975):.3f}, asked for {2673 / 60003:.4f} to 0.5)")
print(f"P6 one-sided: {'holds' if Q6 else 'fails'} ({len(HI9)} against {len(LO9)})")
print(f"P7 fewer than half of D19's 49: {'holds' if Q7 else 'fails'} ({len(in9)})")
print(f"by the letter of the rule: {'SUPPORTED' if Q1 and Q2 and Q4 and Q6 else 'REFUTED' if not Q1 and not Q2 else 'PARTIALLY SUPPORTED'}")

with open(os.path.join(RUN, "displacement.tsv"), "w", encoding="utf8") as f:
    f.write("place\tcharacter\ttraining_count\tplace_suggests\tlow_90\thigh_90\tP_too_rare_here\tP_too_common_here\tcall\tfirst_run_call\tleast_if_source_contains_training_text\tin_D19_list\ttag_rows\n")
    for k, i in enumerate(HAN):
        fr = "too rare" if k in R["low"] else "too common" if k in R["high"] else ""
        tg = ",".join(str(r) for r in range(96) if V[i] in TAGS[r])
        if k < SKIP:
            f.write(f"{i + 1}\t{V[i]}\t{T[i]}\t\t\t\t\t\tnot judged\t{fr}\t{SMIN[i]}\t{'yes' if i in d19 else ''}\t{tg}\n")
            continue
        sv = SG[PT[:, k - SKIP]]
        call = "too rare" if PL[k] >= .9 else "too common" if PH[k] >= .9 else "perhaps too rare" if PL[k] >= .5 else "perhaps too common" if PH[k] >= .5 else ""
        f.write(f"{i + 1}\t{V[i]}\t{T[i]}\t{float(sv.median()):.0f}\t{float(torch.quantile(sv, .05)):.0f}\t{float(torch.quantile(sv, .95)):.0f}\t{PL[k]:.3f}\t{PH[k]:.3f}\t{call}\t{fr}\t{SMIN[i]}\t{'yes' if i in d19 else ''}\t{tg}\n")
json.dump([{k: v for k, v in w.items() if k not in ("x", "han", "pl")} for w in W3], open(os.path.join(RUN, "fake-pairs.json"), "w"))
print("\ndisplacement.tsv written: 376 characters; fake-pairs.json: the 400 pairs of R3")
assert sha256(wpath) == SHA
print(f"weights sha256 unchanged at the end; runtime {time.time() - T0:.0f} s")
