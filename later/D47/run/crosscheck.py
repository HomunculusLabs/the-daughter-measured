"""Crosscheck of D47. Shares no code with analyze.py: its own reader (regular expressions), plain counting in dictionaries, the image set
from D15's sheet.tsv instead of the weights, stock generate() against the saved poems, and stock forward() on single cut-off texts.

    nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python crosscheck.py | tee crosscheck.txt
"""
import gzip
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict

sys.dont_write_bytecode = True
RUN = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.dirname(RUN)
sys.path.insert(0, os.path.dirname(RUNS))
OUT = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()
rnd, bad, done = random.Random(47), 0, 0


def nums(line):
    """the numbers of a line, intervals left out"""
    return [float(x) for x in re.findall(r"(?<![\w.])[-+]?\d+(?:\.\d+)?", re.sub(r"\[[^\]]*\]", " ", line))]


def between(a, b, text=OUT):
    return text.split(a, 1)[1].split(b, 1)[0]


def check(what, mine, theirs, tol):
    global bad, done
    ok = abs(mine - theirs) <= tol + 1e-9
    bad += not ok
    done += 1
    if not ok or tol > 0.0511:
        print(f"{'agree' if ok else 'DIFFER'}  {what}: {mine:.3f} here, {theirs:g} in output.txt (allowed {tol:g})")


# ---------------------------------------------------------------------- the two sets, from the sheet
IMG = set("月花雪風雨雲星霜春秋冬山水夜晚梨桃荷蝶")
TAG = {}
for ln in open(os.path.join(RUNS, "20261224-wave2-D15", "sheet.tsv"), encoding="utf8"):
    if ln[0] != "#":
        ch, n, tags = ln.rstrip("\n").split("\t")[:3]
        TAG[ch] = {int(x) for x in tags.split(",") if x}
IMG |= {c for c, t in TAG.items() if t & {32, 33, 34, 35, 36, 37, 38, 92}}
PER = set("我你妳君")
check("images in the set", len(IMG), 51, 0)
check("the same 51 as printed", len(IMG ^ set(re.search(r"images \(51\): (\S+)", OUT).group(1))), 0, 0)


# ---------------------------------------------------------------------- reading
def read(*paths):
    """poems as lists of stanzas; stanza = (closed, clauses); clause = (words, where it starts, complete, what came just before)"""
    out, texts = [], []
    for path in paths:
        for raw in gzip.open(path, "rt", encoding="utf8"):
            t = json.loads(raw)
            poem = []
            for s in re.finditer(r"[^~]+", t):
                cl = []
                for c in re.finditer(r"[^。，？！\n]+", s.group()):
                    w = c.group().replace(" ", "")
                    if w:
                        a = s.start() + c.start() + len(c.group()) - len(c.group().lstrip(" "))
                        cl.append((w, a, s.start() + c.end() < len(t)))
                if cl:
                    poem.append((s.end() < len(t), cl))
            out.append(poem)
            texts.append(t)
    return out, texts


old = os.path.join(RUNS, "20261224-wave5-D42")
SETS = {"FRESH ON": [os.path.join(RUN, "poems-fresh-on.jsonl.gz")], "FRESH OFF": [os.path.join(RUN, "poems-fresh-off.jsonl.gz")],
        "REUSED ON": [os.path.join(old, f"poems-{x}.jsonl.gz") for x in ("on", "fresh-on")], "REUSED OFF": [os.path.join(old, f"poems-{x}.jsonl.gz") for x in ("off", "fresh-off")]}
hits = lambda w, group: sum(c in group for c in w)  # noqa: E731


def opening(poems, test, first=lambda k: True):
    """share of first clauses that pass, share of later ones at the same place, and the same after dealing each poem's clauses out again"""
    F, FH, FE, L, LH, LE = Counter(), 0, 0.0, Counter(), Counter(), Counter()
    for p in poems:
        rows, seen = [], ""
        for k, (_, cl) in enumerate(p, 1):
            for j, (w, a, _) in enumerate(cl, 1):
                if j > 1 or first(k):
                    rows.append((j == 1, (a - 1) // 10, test(w[0], w[0] in seen)))
                seen += w
        e = sum(r[2] for r in rows) / max(1, len(rows))
        for f, b, h in rows:
            if f:
                F[b], FH, FE = F[b] + 1, FH + h, FE + e
            else:
                L[b], LH[b], LE[b] = L[b] + 1, LH[b] + h, LE[b] + e
    n = sum(F.values())
    o, x = FH / n, sum(F[b] / n * LH[b] / L[b] for b in F)
    return o, x, FE / n / sum(F[b] / n * LE[b] / L[b] for b in F), n, sum(L.values())


def middle(poems):
    """effects 2 and 3, the lift, openings by stanza number, shares by clause number"""
    R = defaultdict(float)
    for p in poems:
        flat, S = [], []
        for k, (_, cl) in enumerate(p, 1):
            whole = [c[0] for c in cl if c[2]]
            if len(whole) >= 4:
                R["panel"] += 1
                for j in range(4):
                    R["c", j] += len(whole[j])
                    R["i", j] += hits(whole[j], IMG)
                    R["p", j] += hits(whole[j], PER)
            if len(whole) >= 2 and not hits(whole[0], PER):
                S.append((whole[0][0] in IMG, hits(whole[1], PER) > 0))
            R["open", min(k, 5)] += 1
            R["open image", min(k, 5)] += cl[0][0][0] in IMG
            R["open person", min(k, 5)] += cl[0][0][0] in PER
            for j, w in enumerate(whole):
                R["n", min(j, 4)] += len(w)
                R["ni", min(j, 4)] += hits(w, IMG)
                R["np", min(j, 4)] += hits(w, PER)
            flat += [(k, w, c) for w, _, c in cl]
        for (k, v, _), (l, w, c) in zip(flat, flat[1:]):
            if c:
                a, b = ((hits(x, IMG) > 0, hits(x, PER) > 0) for x in (v, w))
                if (a, b) in (((True, False), (False, True)), ((False, True), (True, False))):
                    R["pair", k == l, a[0]] += 1
        for u, v in S:
            R["u", u, v] += 1
        if len(S) > 1:
            R["uv"] += sum(u and v for u, v in S)
            R["e"] += sum(u for u, _ in S) * sum(v for _, v in S) / len(S)
    return R


def arcs(poems, group):
    """first and final closed stanza, clause number fixed or not; the reset, whole and by stanza number; three stanzas of one poem"""
    C, T3, Z, K = Counter(), Counter(), Counter(), Counter()
    for p in poems:
        shut = [cl for c, cl in p if c]
        if len(shut) > 1:
            for q, cl in enumerate((shut[0], shut[-1])):
                for j, (w, _, _) in enumerate(cl):
                    C["n", q, min(j, 3)] += len(w)
                    C["h", q, min(j, 3)] += hits(w, group)
            for k, cl in enumerate(shut):
                for j, (w, _, _) in enumerate(cl):
                    K["n", min(k, 4), min(j, 3)] += len(w)
                    K["h", min(k, 4), min(j, 3)] += hits(w, group)
        if len(shut) > 2:
            for q, cl in enumerate((shut[0], shut[1], shut[-1])):
                for j, (w, _, _) in enumerate(cl):
                    T3["n", q, min(j, 3)] += len(w)
                    T3["h", q, min(j, 3)] += hits(w, group)
        for k, ((c, cl), (_, nx)) in enumerate(zip(p, p[1:])):
            if len(cl) > 1 and nx[0][2]:
                for q, w in enumerate((cl[0][0], cl[-1][0], nx[0][0])):
                    for z in ("all", min(k, 2)):
                        Z["n", z, q] += len(w)
                        Z["h", z, q] += hits(w, group)

    def fixed(X, m):
        tot = sum(X["n", q, j] for q in range(m) for j in range(4))
        return [sum(sum(X["n", r, j] for r in range(m)) / tot * X["h", q, j] / X["n", q, j] for j in range(4)) for q in range(m)]
    raw = [sum(C["h", q, j] for j in range(4)) / sum(C["n", q, j] for j in range(4)) for q in (0, 1)]
    f = fixed(C, 2)
    r = {z: [Z["h", z, q] / Z["n", z, q] for q in range(3)] for z in ("all", 0, 1, 2)}
    return raw, f[1] - f[0], r, fixed(T3, 3), fixed(K, 5)


def carry(poems, test=lambda c: c in IMG):
    n, X, Y, B = Counter(), Counter(), Counter(), 0
    for p in poems:
        o = [test(cl[0][0][0]) for _, cl in p]
        for k, (a, b) in enumerate(zip(o, o[1:])):
            k = min(k, 5)
            n[k], X[k], Y[k], B = n[k] + 1, X[k] + a, Y[k] + b, B + (a and b)
    N = sum(n.values())
    return N, B / N, sum(X[k] * Y[k] / n[k] for k in n) / N


P, TEXT = {}, {}
for name, paths in SETS.items():
    P[name], TEXT[name] = read(*paths)

E = between("THE THREE EFFECTS", "L1 —")
L1, L2, L4, S1, S3, X1, X3 = (between(a, b) for a, b in (("L1 —", "L2 —"), ("L2 —", "L3 —"), ("L4 —", "S1 —"), ("S1 —", "S2 —"), ("S3 —", "S4 —"), ("E1. ", "E2. "), ("E3. ", "G1 ")))
point = {}
for name, poems in P.items():
    corpus, arm = name.split()
    v = [nums(x) for x in E.split(f"\n{corpus}, {'with' if arm == 'ON' else 'without'} the pointer\n", 1)[1].splitlines()[:6]]
    o, x, r0, n, m = opening(poems, lambda c, _: c in IMG)
    for a, b, tol in ((100 * o, v[0][1], .051), (n, v[0][2], 0), (100 * x, v[0][3], .051), (m, v[0][4], 0), (o / x, v[0][5], .0051), (r0, v[1][0], .0051), (o / x / r0, v[1][1], .0051)):
        check(f"{name}, effect 1", a, b, tol)
    R = middle(poems)
    p, i = ([100 * R[z, j] / R["c", j] for j in range(4)] for z in "pi")
    check(f"{name}, effect 2, stanzas", R["panel"], v[2][5], 0)
    for j in range(4):
        check(f"{name}, effect 2, persons {j + 1}", p[j], v[2][6 + j], .051)
        check(f"{name}, effect 2, images {j + 1}", i[j], v[4][j], .051)
    check(f"{name}, effect 2, clause 4 / 1", p[3] / p[0], v[2][-1], .0051)
    q = [R["pair", True, True], R["pair", True, False], R["pair", False, True], R["pair", False, False]]
    for a, b, tol in ((100 * q[0] / (q[0] + q[1]), v[5][1], .051), (q[0], v[5][2], 0), (q[1], v[5][3], 0), (100 * q[2] / (q[2] + q[3]), v[5][4], .051), (q[2], v[5][5], 0), (q[3], v[5][6], 0)):
        check(f"{name}, effect 3", a, b, tol)
    point[name] = (o, x, p, q)
    # L1
    a, b = (nums(z) for z in L1.split(f"\n{name}: ", 1)[1].splitlines()[:2])
    u = {(s, t): R["u", s, t] for s in (True, False) for t in (True, False)}
    for c, d, tol in ((sum(u.values()), a[0], 0), (u[True, True] + u[True, False], a[1], 0), (100 * u[True, True] / (u[True, True] + u[True, False]), a[2], .051),
                      (100 * u[False, True] / (u[False, True] + u[False, False]), a[3], .051), (R["uv"] / R["e"], b[2], .0051)):
        check(f"{name}, L1", c, d, tol)
    # L2 and E1
    row = L2.split(f"\n{name}: ", 1)[1].splitlines()
    ex = X1.split(f"\n{name}: ", 1)[1].splitlines()
    for z, group in enumerate((IMG, PER)):
        raw, fix, r, three, by = arcs(poems, group)
        g, t = nums(row[1 + 4 * z]), nums(row[2 + 4 * z])
        s = lambda y: (y[2] - y[1]) / (y[0] - y[1])  # noqa: E731
        lab = f"{name}, L2 {'images' if group is IMG else 'persons'}"
        for c, d, tol in ((100 * raw[0], g[0], .051), (100 * raw[1], g[1], .051), (100 * (raw[1] - raw[0]), g[2], .051), (100 * fix, g[3], .051), (fix / (raw[1] - raw[0]), g[4], .0051),
                          (100 * r["all"][0], t[0], .051), (100 * r["all"][1], t[1], .051), (100 * r["all"][2], t[2], .051), (s(r["all"]), t[3], .0051)):
            check(lab, c, d, tol)
        w = nums(ex[1 + 3 * z])[-5:]
        for c, d in zip(by, w):
            check(f"{name}, E1 by stanza number", 100 * c, d, .051)
        w = nums(ex[2 + 3 * z])
        for c, d, tol in ((100 * three[0], w[-6], .051), (100 * three[1], w[-5], .051), (100 * three[2], w[-4], .051), ((three[1] - three[0]) / (three[2] - three[0]), w[-1], .0051)):
            check(f"{name}, E1 three stanzas", c, d, tol)
        for c, d in zip((s(r[0]), s(r[1]), s(r[2])), nums(ex[3 + 3 * z])[-3:]):
            check(f"{name}, E1 reset", c, d, .0051)
    for what, group in (("我 你 唱 來", "我你唱來"), ("誰 呢 嗎 永 生 歲 憶 忘", "誰呢嗎永生歲憶忘")):
        n1 = n2 = h1 = h2 = 0
        for t in TEXT[name]:
            seg = [z for z in re.findall(r"(?<=~)[^~]+(?=~)", t)]
            if len(seg) > 1:
                n1, h1, n2, h2 = n1 + len(seg[0]), h1 + hits(seg[0], group), n2 + len(seg[-1]), h2 + hits(seg[-1], group)
        w = nums(L2.split(f"{name}, {what}: ", 1)[1].splitlines()[0])
        for c, d in ((1000 * h1 / n1, w[0]), (1000 * h2 / n2, w[1]), (h2 / n2 / (h1 / n1), w[2])):
            check(f"{name}, D43's group {what}", c, d, .0051)
    # L4
    w = [nums(z) for z in L4.split(f"\n{name}: ", 1)[1].splitlines()[:3]]
    n, both, nul = carry(poems)
    for c, d, tol in ((n, w[0][0], 0), (100 * both, w[0][1], .051), (100 * nul, w[0][2], .051), (both / nul, w[0][3], .0051)):
        check(f"{name}, L4 carry", c, d, tol)
    for z, was in ((1, False), (2, True)):
        o, x, _, _, _ = opening(poems, lambda c, s: c in IMG and s == was, first=lambda k: k > 1)
        for c, d, tol in ((100 * o, w[z][0], .051), (100 * x, w[z][1], .051), (o / x, w[z][2], .0051)):
            check(f"{name}, L4 {'old' if was else 'new'} images", c, d, tol)
    # S1
    w = [nums(z) for z in S1.split(f"\n{name}: ", 1)[1].splitlines()[1:7]]
    for j in range(5):
        for c, d in ((100 * R["ni", j] / R["n", j], w[0][j]), (100 * R["np", j] / R["n", j], w[1][j]),
                     (100 * R["open image", j + 1] / R["open", j + 1], w[4][j]), (100 * R["open person", j + 1] / R["open", j + 1], w[5][j])):
            check(f"{name}, S1", c, d, .051)
    # E3
    NAMES = set("聲影梨枝衣紙歌答返月暖樂等盈聽玉點藍候花")
    thing = {c for c, t in TAG.items() if t & {30, 31, 46, 89, 91}} - IMG
    link = {c for c, t in TAG.items() if t & {65, 67, 68}} - IMG
    for what, group in (("other things (40)", thing), ("other things, no names (35)", thing - NAMES), ("images, no names (47)", IMG - NAMES), ("linking words (30)", link)):
        line = next(z for z in X3.split(what, 1)[1].splitlines() if z.strip().startswith(name + " "))
        o, x, r0, _, _ = opening(poems, lambda c, _: c in group)
        for c, d, tol in zip((100 * o, 100 * x, o / x, o / x / r0), nums(line), (.051, .051, .0051, .0051)):
            check(f"{name}, E3 {what}", c, d, tol)
print(f"counts, four corpora: {done} numbers compared, {bad} differ")

# kept, from the points (without the null for effect 1, so only roughly the same there)
for corpus in ("FRESH", "REUSED"):
    k = nums(E.split(f"\n{corpus}, kept without the pointer: ", 1)[1].splitlines()[0])
    (o, x, p, q), (o2, x2, p2, q2) = point[corpus + " ON"], point[corpus + " OFF"]
    check(f"{corpus}, kept, drift", (p2[3] - p2[0]) / (p[3] - p[0]), k[1], .0051)
    check(f"{corpus}, kept, order", (q2[0] / (q2[0] + q2[1]) - .5) / (q[0] / (q[0] + q[1]) - .5), k[2], .0051)
    check(f"{corpus}, kept, opening, null not taken off", (o2 - x2) / (o - x), k[0], .12)

# S3: which images, which pairs
c, pairs = Counter(), Counter()
for p in P["FRESH ON"]:
    for _, cl in p:
        c[cl[0][0][0]] += 1
        if len(cl) > 1 and cl[1][2]:
            a, b = cl[0][0], cl[1][0]
            if hits(a, IMG) and not hits(a, PER) and hits(b, PER) and not hits(b, IMG):
                pairs[a + "。" + b] += 1
for ch, n in re.findall(r"(\S) (\d+), [\d.]+%, [\d.]+ \(", S3)[:16]:
    check(f"S3, stanzas that open on {ch}", c[ch], int(n), 0)
check("S3, image then person in clauses 1 and 2", sum(pairs.values()), int(re.search(r"clause 2 a person: (\d+) stanzas", S3).group(1)), 0)
for a, n in re.findall(r"(\S+。\S+) (\d+)", S3.split("commonest: ", 1)[1])[:6]:
    check(f"S3, {a}", pairs[a], int(n), 0)

# intervals: another bootstrap, other random numbers, 400 resamples
rows = []
for p in P["FRESH ON"]:
    r = Counter()
    n = sum(len(cl) for _, cl in p)
    for _, cl in p:
        w = [z[0] for z in cl if z[2]]
        for j, (z, a, _) in enumerate(cl):
            r[("f" if j == 0 else "l"), (a - 1) // 10] += 1
            r[("fh" if j == 0 else "lh"), (a - 1) // 10] += z[0] in IMG
        if len(w) > 3:
            for j in (0, 3):
                r["n", j] += len(w[j])
                r["p", j] += hits(w[j], PER)
    rows.append(r)
keys = sorted({k for r in rows for k in r}, key=str)
mat = [[r[k] for k in keys] for r in rows]
import torch  # noqa: E402

torch.set_num_threads(1)

M, at = torch.tensor(mat, dtype=torch.float64), {k: z for z, k in enumerate(keys)}
one, two = [], []
for _ in range(400):
    s = M[torch.tensor(rnd.choices(range(len(rows)), k=len(rows)))].sum(0)
    g = lambda *k: float(s[at[k]]) if k in at else 0.0  # noqa: E731
    F = sum(g("f", b) for b in range(8))
    one.append(sum(g("fh", b) for b in range(8)) / F / sum(g("f", b) / F * g("lh", b) / g("l", b) for b in range(8)))
    two.append(g("p", 3) / g("n", 3) / (g("p", 0) / g("n", 0)))
for lab, v, pat in (("effect 1, times", one, r"times (\S+) \[(\S+), (\S+)\]\n +shuffled null"), ("effect 2, clause 4 / 1", two, r"clause 4 / clause 1 (\S+) \[(\S+), (\S+)\]")):
    v.sort()
    w = re.search(pat, E).groups()
    check(f"interval, {lab}, low end", v[10], float(w[1]), .025)
    check(f"interval, {lab}, high end", v[389], float(w[2]), .025)

# ---------------------------------------------------------------------- the model itself
from tools.common import load  # noqa: E402

m = load(threads=1)
same = 0
for arm in ("ON", "OFF"):
    if arm == "OFF":  # the cut, done another way: a pointer query of all zeros plus a huge negative table
        keep = m.W["position.2"]
        m.W["position.2"] = keep - 1e6
    for s in rnd.sample(range(10_000), 25):
        same += m.generate("~", 80, temperature=0.85, seed=4_700_001 + s) == TEXT[f"FRESH {arm}"][s]
    if arm == "OFF":
        m.W["position.2"] = keep
check("saved poems equal to stock generate(), 25 with and 25 without the pointer", same, 50, 0)

NOWORD = [m.id[c] for c in "~＊。，？！\n "]
ii, pp = [m.id[c] for c in IMG], [m.id[c] for c in PER]


def look(text):
    """odds at temperature 0.85 given that a word comes: image, person; the image odds that are copied"""
    c = {}
    x = torch.tensor([m.encode(text)])
    p = m.forward(x, c)[0, -1].exp()
    cp = torch.zeros(384, dtype=torch.float64)
    for z, mass in zip(x[0].tolist(), c["copy"][0, -1].tolist()):
        cp[z] += mass
    q = p.clone()
    q[1] = 0
    q = q ** (1 / 0.85)
    w = q.sum() - q[NOWORD].sum()
    return float(q[ii].sum() / w), float(q[pp].sum() / w), float((q[ii] * cp[ii] / p[ii]).sum() / w)


L3 = between("L3 —", "L4 —")
want = {k: nums(next(x for x in L3.splitlines() if x.strip().startswith(k))) for k in ("whole", "from the vocabulary", "copied")}
tot, spots = [0.0] * 3, []
for z in rnd.sample(range(10_000), 1000):
    t = TEXT["FRESH ON"][z]
    k = rnd.choice([cl[0][1] for _, cl in P["FRESH ON"][z]])
    spots.append((len(P["FRESH ON"][z]), look(t[:k])))
N = sum(a for a, _ in spots)
for q in range(3):
    tot[q] = 100 * sum(a * b[q] for a, b in spots) / N
check("L3, first clauses, whole", tot[0], want["whole"][0], .8)
check("L3, first clauses, from the vocabulary", tot[0] - tot[2], want["from the vocabulary"][0], .8)
check("L3, first clauses, copied", tot[2], want["copied"][0], .8)
E2 = between("E2. ", "E3. ")
for lab, change in (("inside a stanza, as written", lambda t: t), ("inside a stanza, ~ put in", lambda t: t + "~"), ("between stanzas, ~ taken out", lambda t: t[:-1]), ("between stanzas, as written", lambda t: t)):
    w, a, b, n = nums(next(x for x in E2.splitlines() if lab in x)), 0.0, 0.0, 0
    for z in rnd.sample(range(10_000), 900):
        t = TEXT["FRESH ON"][z]
        cut = [s for k, (_, cl) in enumerate(P["FRESH ON"][z]) for j, (_, s, _) in enumerate(cl)
               if (j > 0 and t[s - 1] == "。" if lab.startswith("inside") else j == 0 and k > 0 and t[s - 2:s] == "。~")]
        if cut:
            x = look(change(t[:rnd.choice(cut)]))
            a, b, n = a + x[0], b + x[1], n + 1
    check(f"E2, {lab}, image, {n} places, places not weighted", 100 * a / n, w[0], 1.0)
    check(f"E2, {lab}, person", 100 * b / n, w[1], 2.5)
E5 = OUT.split("E5. ", 1)[1]
stock = m.embed.clone()
own = m.W["input.word"].T[m.id["~"]]
arms = (("inside", "a second 。", "。", None), ("inside", "a line break", "\n", None), ("between", "that of 。 instead", "", stock[m.id["。"]]),
        ("between", "0.5 times", "", stock[0] - own / 2), ("between", "2 times", "", stock[0] + own))
for where, lab, sign, vector in arms:  # the table has one entry for ~ and 。, so taking over the whole row of 。 swaps the own vector only
    m.embed = stock.clone()
    if vector is not None:
        m.embed[m.id["~"]] = vector
    w, a, b, n = nums(next(x for x in E5.splitlines() if x.strip().startswith(lab)))[-2:], 0.0, 0.0, 0
    for z in rnd.sample(range(10_000), 900):
        t = TEXT["FRESH ON"][z]
        cut = [s for k, (_, cl) in enumerate(P["FRESH ON"][z]) for j, (_, s, _) in enumerate(cl)
               if (j > 0 and t[s - 1] == "。" if where == "inside" else j == 0 and k > 0 and t[s - 2:s] == "。~")]
        if cut:
            x = look(t[:rnd.choice(cut)] + sign)
            a, b, n = a + x[0], b + x[1], n + 1
    check(f"E5, {lab}, image, {n} places, places not weighted", 100 * a / n, w[0], 1.0)
    check(f"E5, {lab}, person", 100 * b / n, w[1], 2.5)
m.embed = stock
print(f"{done} numbers compared, {bad} differ")
