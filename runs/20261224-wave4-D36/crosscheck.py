"""D36 cross-check: the headline numbers again, plain Python, no torch, nothing imported from analyze.py."""
import json
import math
import os
import re
import struct
import sys
from itertools import product

RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN))
W = os.path.expanduser("~/Projects/daughter-eim1/weights/daughter-eim1")
OUT = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()
bad = 0


def check(name, ok, extra=""):
    global bad
    bad += not ok
    print(("PASS  " if ok else "FAIL  ") + name + (f"   {extra}" if extra else ""))


# 1. counts straight from the bytes of the weight file
with open(os.path.join(W, "model.safetensors"), "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    head = json.loads(f.read(n))
    a, b = head["bias"]["data_offsets"]
    f.seek(8 + n + a)
    raw = f.read(b - a)
assert head["bias"]["dtype"] == "F32" and head["bias"]["shape"] == [128, 384]
row = struct.unpack("<384f", raw[: 4 * 384])
ent = [math.exp(v) * 57714 / 384 for v in row]
T = [round(e) - 1 for e in ent]
V = json.load(open(os.path.join(W, "config.json"), encoding="utf8"))["vocab"]
check("counts are whole numbers", max(abs(e - round(e)) for e in ent) < 0.02)
check("sum 57,330, `~` 1,689, 貓 and 幸 0", sum(T) == 57330 and T[0] == 1689 and T[V.index("貓")] == T[V.index("幸")] == 0)
check("貓 at place 259, 幸 at 377", (V.index("貓") + 1, V.index("幸") + 1) == (259, 377))

# 2. floors
x = T[2:]
floor = sum(max(x[i:]) - x[i] for i in range(len(x)))
check("D19's floor", floor == 2673 and f"floor: {floor:,} more characters" in OUT, f"{floor:,}")
check("貓 at least 22, 幸 at least 10 if the source contains the training text",
      max(T[V.index("貓"):]) == 22 and max(T[V.index("幸"):]) == 10 and "貓: place 259, count 0, in the source at least 22" in OUT and "幸: place 377, count 0, in the source at least 10" in OUT)
four = [V.index(c) for c in "酒滴個杯"]
y = [T[i] for i in range(2, 384) if i not in four]
fl4 = sum(max(y[i:]) - y[i] for i in range(len(y)))
check("floor without 酒滴個杯", f"without these 4 characters: {fl4:,}" in OUT, f"{fl4:,}")

# 3. same length: least amount exchanged. Exact dynamic programme on a coarse price: min over falling S of sum (S-T)+ - lam*S, dual bound
grid = sorted(set(x) | {1})
best = 0.0
for lam in [k / 40 for k in range(1, 40)]:
    # g(lam) = min over falling S on the grid of the data values (an optimum always sits there)
    cost = [0.0] * len(grid)
    for t in x:
        # S may only fall: best cost of any earlier value >= s
        run, suf = math.inf, [0.0] * len(grid)
        for j in range(len(grid) - 1, -1, -1):
            run = min(run, cost[j])
            suf[j] = run
        cost = [suf[j] + max(0, s - t) - lam * s for j, s in enumerate(grid)]
    best = max(best, min(cost) + lam * sum(x))
m = re.search(r"source 1\.00 times as long \([\d,]+\): at least ([\d,]+) characters", OUT)
q = int(m.group(1).replace(",", ""))
check("least exchange at equal length, by dynamic programming on 39 prices (can only fall a little short)", best <= q + 1 and best > 0.99 * q, f"{best:.1f} against {q}")


# 4. the three-way model: brute force on small lists, all falling curves on a small grid
def Phi(z):
    return 0.5 * math.erfc(-z / math.sqrt(2))


def emit(t, s, eps, dl, pl, ph):
    sd = math.sqrt(eps * s + (dl * s) ** 2)
    c = (1 - pl - ph) * (Phi((t - s + .5) / sd) - Phi((t - s - .5) / sd))
    return c, pl / s if t < s else 0.0, ph / s if s < t <= 2 * s else 0.0


def brute(xs, smax, par):
    tot, low, high = 0.0, [0.0] * len(xs), [0.0] * len(xs)
    for S in product(range(1, smax + 1), repeat=len(xs)):
        if any(p < q_ for p, q_ in zip(S, S[1:])):
            continue
        em = [emit(t, s, *par) for t, s in zip(xs, S)]
        w = 1.0
        for e, s in zip(em, S):
            w *= sum(e) / s
        if w == 0:
            continue
        tot += w
        for i, e in enumerate(em):
            low[i] += w * e[1] / sum(e)
            high[i] += w * e[2] / sum(e)
    return [v / tot for v in low], [v / tot for v in high]


def chain(xs, smax, par):
    """The same by forward-backward, written out in plain Python."""
    n_ = len(xs)
    E = [[sum(emit(t, s, *par)) / s for s in range(1, smax + 1)] for t in xs]
    A, a_ = [], None
    for i in range(n_):
        if a_ is None:
            a_ = [1.0] * smax
        else:
            r, nw = 0.0, [0.0] * smax
            for j in range(smax - 1, -1, -1):
                r += a_[j]
                nw[j] = r
            a_ = nw
        a_ = [u * e for u, e in zip(a_, E[i])]
        z = sum(a_)
        a_ = [u / z for u in a_]
        A.append(a_)
    B = [None] * n_
    b_ = [1.0] * smax
    B[-1] = b_
    for i in range(n_ - 2, -1, -1):
        r, nw = 0.0, [0.0] * smax
        for j in range(smax):
            r += b_[j] * E[i + 1][j]
            nw[j] = r
        z = max(nw)
        b_ = [u / z for u in nw]
        B[i] = b_
    lo, hi, mean = [], [], []
    for i in range(n_):
        g = [p * q_ for p, q_ in zip(A[i], B[i])]
        z = sum(g)
        l_ = h_ = m_ = 0.0
        for j, w in enumerate(g):
            if w:
                e = emit(xs[i], j + 1, *par)
                l_ += w / z * e[1] / sum(e)
                h_ += w / z * e[2] / sum(e)
                m_ += w / z * (j + 1)
        lo.append(l_)
        hi.append(h_)
        mean.append(m_)
    return lo, hi, mean


par = (.06, .05, .12, .02)
worst = 0.0
for xs in ([6, 5, 1, 5, 4], [3, 7, 3, 2, 0], [5, 5, 8, 4, 4]):
    b1, b2 = brute(xs, 10, par)
    c1, c2, _ = chain(xs, 10, par)
    worst = max(worst, max(abs(p - q_) for p, q_ in zip(b1 + b2, c1 + c2)))
check("forward-backward equals adding up every falling curve by hand (3 small lists)", worst < 1e-12, f"largest difference {worst:.0e}")

# 5. the same model on her list, whole-number grid to 1,300, with the parameters printed in output.txt
MARKS = set("。，？！\n ")
han = [i for i in range(2, 384) if V[i] not in MARKS]
m = re.search(r"in line: variance ([\d.]+) x S \+ \(([\d.]+) x S\)\^2.*?share too rare ([\d.]+), too common ([\d.]+)", OUT)
par = tuple(float(v) for v in m.groups())
sub = han[8:]                                                             # as in analyze.py: without the eight commonest
xs = [T[i] for i in sub]
lo, hi, mean = chain(xs, 1300, par)
low9 = "".join(V[i] for i, p in zip(sub, lo) if p >= .9)
high9 = "".join(V[i] for i, p in zip(sub, hi) if p >= .9)
tsv = [ln.rstrip("\n").split("\t") for ln in open(os.path.join(RUN, "displacement.tsv"), encoding="utf8")][1:]
sset = {V[i] for i in sub}
tl = "".join(r[1] for r in tsv if r[8] == "too rare" and r[1] in sset)
th = "".join(r[1] for r in tsv if r[8] == "too common" and r[1] in sset)
edge = [r[1] for r in tsv if r[1] in sset and (.85 <= float(r[6]) <= .95 or .85 <= float(r[7]) <= .95)]
diff = [c for c in set(low9 + high9) ^ set(tl + th) if c not in edge]
check(f"calls on the {len(sub)} characters, own code and whole-number grid", not diff, f"too rare {len(low9)} here, {len(tl)} there; too common {high9} here, {th} there; within 0.05 of the bar: {''.join(edge) or 'none'}")
mx = max(abs(p - float(r[6])) for p, r in zip(lo, [r for r in tsv if r[1] in sset]))
check("P(too rare) agrees within 0.05 for every one of them", mx < .05, f"largest difference {mx:.3f}")

# 6. order without the odd ones
P = {r[1]: (float(r[6] or 0), float(r[7] or 0)) for r in tsv}
rest = [T[i] for i in han if P[V[i]][0] < .5 and P[V[i]][1] < .5]
up = sum(q_ > p for p, q_ in zip(rest, rest[1:]))
check("rises without the odd ones", f"the count still rises at {up} of {len(rest) - 1} steps" in OUT, f"{up} of {len(rest) - 1}")
print("CROSSCHECK: all pass" if not bad else f"CROSSCHECK: {bad} FAILURES")
sys.exit(bool(bad))
