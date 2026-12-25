"""D14 verify (step 8 of the lane protocol). Shares no code with analyze.py.

1. Every number in the brief's prose is printed in output.txt as a standalone token.
2. Every table row in the brief is a verbatim line of output.txt.
3. The atlas and the headline numbers come out the same from plain-Python arithmetic.
4. The next-character numbers come out the same from the stock forward (vectors swapped in through
   m.embed, model code untouched), with the donor bookkeeping written again.
Pass --brief-only to run parts 1 and 2 alone.
"""
import json
import math
import os
import random
import re
import sys
from operator import mul

sys.dont_write_bytecode = True
RUN = os.path.dirname(os.path.abspath(__file__))
WDIR = os.path.expanduser("~/Projects/daughter-eim1/weights/daughter-eim1")
BRIEF = os.path.expanduser(
    "~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Briefs/"
    "D14 - vocabulary atlas.md")
out = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()
lines = set(out.split("\n"))
brief = open(BRIEF, encoding="utf8").read()
fails = 0


def check(name, good, quiet=False):
    global fails
    fails += not good
    if not (quiet and good):
        print(("PASS  " if good else "FAIL  ") + name)


print("1. numbers in the prose")
body = brief.split("---\n", 2)[2]
rows = [x for x in body.split("\n") if x.startswith("|")]
prose = "\n".join(x for x in body.split("\n") if not x.startswith("|"))
prose = re.sub(r"\b\d{8}-wave2-D\d\d\b|\b[DCO]\d{1,2}\b", " ", prose)     # brief, cluster and run ids
tokens = sorted(set(re.findall(r"(?<![\w.])[+-]?(?:\d+(?:\.\d+)?|\.\d+)%?", prose)))
bad = []
for t in tokens:
    if not re.search(r"(?<![\d.])" + re.escape(t) + r"(?!\d|\.\d)", out):
        bad.append(t)
print(f"   {len(tokens)} distinct numbers: {' '.join(tokens)}")
check(f"all of them in output.txt (missing: {bad or 'none'})", not bad)
for phrase in (
        "VERDICT: SUPPORTED", "given     2161 of 2292 = 94.3%", "survivors 109; frequency-matched shuffles mean 41.0, "
        "95th percentile 55", "own part median 0.36, descriptor part median 0.70",
        "random directions as own vectors give 99.8%", "own vectors removed (descriptor part alone): 4.45",
        "descriptor part removed (own vectors alone): 0.35", "survives in own: 57 of 382",
        "nearest pairs of the descriptor part: -0.0328", "middle 95% -0.0021 to +0.0102",
        "links that survive in own: 1 of 26", "clusters with at least 4 members: 46, holding 292 of 382",
        "all 46: given 46, mixed 0, own 0", "characters without a notable neighbour: 32 of 382",
        "51 of 2292; shuffles mean 23.4", "118 of 2292; shuffles mean 23.2",
        "20 of 29 = 69%, overlap 0.75   (random 64%", "22 of 69 = 32%, overlap 0.49   (random 65%",
        "626 of 1376 = 45%, overlap 0.61   (random 69%", "of the 41 pairs above t_fw in her own vectors, 5 are",
        "26 of 41 = 63%, overlap 0.63", "21544 of 72771 = 30%", "explained: 3 of 6",
        "mean probability 0.337, own vectors removed 0.177", "all characters 0.04 / 0.04",
        "nothing swapped 0.036; with the donor's own vector 0.069; with the donor's descriptor part 0.138",
        "after her projection: 4.74; after 20 random projections: mean 4.80, 4.76 to 4.85",
        "rows 0-95 96%, rows 96-127 1%", "怎→麼 什→麼", "聽→見 看→見", "回→來 原→來", "當→年 童→年",
        "開→了 老→了", "疼 0.56 (+0.38; 1)", "愛: 親 0.59 (-0.47; 32)", "END OF OUTPUT"):
    check(f"phrase: {phrase}", phrase in out, quiet=True)

print("2. table rows verbatim")
head = [x for x in rows if x.startswith("|---") or x.split("|")[1].strip() in ("", "evening-1 cluster")]
data = [x for x in rows if x not in head]
missing = [x for x in data if x not in lines]
check(f"{len(data)} data rows, {len(missing)} not in output.txt", not missing)
a = rows.index("| character | notable (.48 and up) | ordinary |")
atlas = rows[a + 2:]
V = json.load(open(os.path.join(WDIR, "config.json"), encoding="utf8"))["vocab"]
CH = [{"\n": "⏎", " ": "␣"}.get(c, c) for c in V[2:]]
N = len(CH)
check(f"atlas has {len(atlas)} rows, one per character in vocabulary order",
      [x[2] for x in atlas] == CH)
check(f"brief is {len(brief.encode())} bytes (limit about 40000)", len(brief.encode()) < 40000)

if "--brief-only" in sys.argv:
    print("----\n" + ("VERIFY (brief only): all pass" if not fails else f"VERIFY: {fails} FAILURES"))
    sys.exit(bool(fails))

print("3. plain-Python recomputation")
from safetensors.torch import load_file  # noqa: E402
W = {k: v.double().tolist() for k, v in load_file(os.path.join(WDIR, "model.safetensors")).items()
     if k in ("input.word", "input.meaning", "descriptors")}


def dot(x, y):
    return sum(map(mul, x, y))


def columns(M):
    return [list(c) for c in zip(*M)][2:]


def cosines(X):
    size = [math.sqrt(dot(x, x)) for x in X]
    C = [[0.0] * N for _ in range(N)]
    for i in range(N):
        for j in range(i):
            C[i][j] = C[j][i] = dot(X[i], X[j]) / (size[i] * size[j])
    return C, size


def nearest(C, k=6):
    return [sorted((j for j in range(N) if j != i), key=lambda j: -C[i][j])[:k] for i in range(N)]


def top_cut(C, p=0.99):
    v = sorted(C[i][j] for i in range(N) for j in range(i))
    x = p * (len(v) - 1)
    k = int(x)
    return v[k] + (x - k) * (v[min(k + 1, len(v) - 1)] - v[k])


own = columns(W["input.word"])
desc = [[dot(r, d) for r in W["input.meaning"]] for d in columns(W["descriptors"])]
full = [[x + y for x, y in zip(o, d)] for o, d in zip(own, desc)]
(Ca, sa), (Cb, sb), (Cc, sc) = cosines(full), cosines(own), cosines(desc)
La, Lb, Lc = nearest(Ca), nearest(Cb), nearest(Cc)
cut_b, floor_b = top_cut(Cb), top_cut(Cb, 0.01)
count = dict(given=0, shared=0, own=0, unclear=0)
gloss = dict(x.rstrip("\n").split("\t") for x in open(os.path.join(RUN, "gloss.tsv"), encoding="utf8"))
redo, any_own, notable = [], set(), 0
for i in range(N):
    left, right = [], []
    for j in La[i]:
        led = dot(desc[i], desc[j]) / (sa[i] * sa[j]) >= 0.5 * Ca[i][j]
        close = Cb[i][j] >= cut_b
        count[{(1, 0): "given", (1, 1): "shared", (0, 1): "own", (0, 0): "unclear"}[int(led), int(close)]] += 1
        t = CH[j] + f"{Ca[i][j]:.2f}"[1:]
        t = f"**{t}{'' if led else '°'}**" if close else t + ("" if led else "?")
        big = Ca[i][j] >= 0.48
        notable += big
        (left if big else right).append(t)
        if big and close:
            any_own.add(i)
    redo.append(f"| {CH[i]} {gloss[CH[i]]} | {' '.join(left)} | {' '.join(right)} |")
check(f"atlas rows rebuilt from the weights: {sum(x == y for x, y in zip(redo, atlas))} of {N} identical", redo == atlas)
n_rel = 6 * N
for k, n in count.items():
    check(f"{k} {n} of {n_rel} = {n / n_rel:.1%}", re.search(rf"{k}\s+{n} of {n_rel} = {n / n_rel:.1%}", out) is not None)
same = lambda P, Q: sum(len(set(p) & set(q)) for p, q in zip(P, Q)) / N  # noqa: E731
check(f"neighbours kept {same(La, Lc):.2f} without own, {same(La, Lb):.2f} without descriptors",
      f"(descriptor part alone): {same(La, Lc):.2f}" in out and f"(own vectors alone): {same(La, Lb):.2f}" in out)
check(f"characters with a notable relation that survives: {len(any_own)}", f"survives in own: {len(any_own)} of" in out)
mean_own = sum(Cb[i][j] for i in range(N) for j in Lc[i]) / n_rel
check(f"mean own cosine over the lists of (c): {mean_own:+.4f}", f"descriptor part: {mean_own:+.4f}" in out)
up = sum(Cb[i][j] >= cut_b for i in range(N) for j in Lc[i])
down = sum(Cb[i][j] <= floor_b for i in range(N) for j in Lc[i])
check(f"pulled {up}, pushed {down}", f"{up} of 2292; shuffles" in out and f"{down} of 2292; shuffles" in out)
best = [max(Cb[i][j] for j in range(N) if j != i) for i in range(N)]
check(f"characters with an own partner at 0.48: {sum(b >= .48 for b in best)}",
      re.search(rf"0\.48 \(wave-1 number\)\s+\d+\s+{sum(b >= .48 for b in best)}\s", out) is not None)
rng = random.Random(7)
edges = [round(k * N / 8) for k in range(9)]
seen = []
for _ in range(60):
    p = list(range(N))
    for lo, hi in zip(edges, edges[1:]):
        part = p[lo:hi]
        rng.shuffle(part)
        p[lo:hi] = part
    C, _s = cosines([[x + y for x, y in zip(own[p[i]], desc[i])] for i in range(N)])
    seen.append(sum(Cb[p[i]][p[j]] >= cut_b for i, L in enumerate(nearest(C)) for j in L))
m60 = sum(seen) / 60
check(f"60 fresh shuffles (other generator): mean {m60:.1f}, max {max(seen)}; printed mean 41.0, observed 109",
      abs(m60 - 41.0) < 4 and max(seen) < 109)

print("4. next-character numbers through the stock forward")
sys.path.insert(0, os.path.dirname(os.path.dirname(RUN)))
from tools.common import load  # noqa: E402
import torch  # noqa: E402
m = load(threads=1)
base = m.embed
O, D = torch.tensor(own, dtype=torch.float64), torch.tensor(desc, dtype=torch.float64)
g = torch.Generator().manual_seed(20261224)
openings = [m.encode(m.generate("~", 80, temperature=0.85, seed=sd))[:int(torch.randint(8, 61, (1,), generator=g))]
            for sd in range(1, 25)]


class LastSwapped:
    """Stands in for m.embed: normal rows, except the last position of row i gets vec[i]."""

    def __init__(self, vec):
        self.vec = vec

    def __getitem__(self, ids):
        x = base[ids].clone()
        x[:, -1] = self.vec
        return x


def expect(vec):
    m.embed, total = LastSwapped(vec), 0
    for o in openings:
        ids = torch.tensor([o + [i + 2] for i in range(N)])
        total = total + m.forward(ids)[:, -1].exp()
    m.embed = base
    return total / len(openings)


P, Q = expect(O + D), expect(D)
you = m.id["你"]
for c in "愛疼思夢戀意親":
    i = CH.index(c)
    tail = f"| {float(Q[i, you]):.2f} | {float(P[i, you]):.2f} |"
    check(f"你 after {c}: {tail}", any(x.startswith(f"| {c} ") and x.endswith(tail) for x in out.split("\n")))
fav = P.argmax(1).tolist()
acc = {}
for k in range(5):
    gg = torch.Generator().manual_seed(2000 + k)
    donor = []
    for b in torch.arange(N).tensor_split(8):
        donor += b[torch.randperm(len(b), generator=gg)].tolist()
    A, B = expect(torch.stack([O[donor[i]] + D[i] for i in range(N)])), expect(torch.stack([O[i] + D[donor[i]] for i in range(N)]))
    for i in range(N):
        y = fav[donor[i]]
        if y != fav[i]:
            acc.setdefault(i, []).append((float(P[i, y]), float(A[i, y]), float(B[i, y]), float(P[donor[i], y])))
avg = [sum(sum(t[k] for t in v) / len(v) for v in acc.values()) / len(acc) for k in range(4)]
want = (f"in the donor itself {avg[3]:.3f}; after a character with nothing swapped {avg[0]:.3f}; "
        f"with the donor's own vector {avg[1]:.3f}; with the donor's descriptor part {avg[2]:.3f}")
check(want, want in out)
check(f"cases {sum(map(len, acc.values()))}, characters {len(acc)}", f"cases {sum(map(len, acc.values()))}, characters {len(acc)}" in out)
print("----\n" + ("VERIFY: all pass" if not fails else f"VERIFY: {fails} FAILURES — do not check off"))
sys.exit(bool(fails))
