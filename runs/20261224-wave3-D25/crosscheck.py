"""Independent check of the D25 headline numbers.

Shares no code with analyze.py. Positions, stanza lengths and earlier copies come from walking through the
text as a string, all averages from plain loops, the twins from burning the sampler's draws, and the copy
budget itself from a second route that never reads cache["copy"]: for a character that is not on the page the
pointer adds nothing, so its probability is (1 - budget) x its probability with the pointer switched off.

Usage: nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python crosscheck.py 2>/dev/null | tee crosscheck.txt
"""
import json
import math
import os
import re
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from tools.common import load  # noqa: E402

import torch  # noqa: E402

torch.set_grad_enabled(False)
m = load(threads=1)
off = load(threads=1)                                            # a second copy, pointer switched off
stock_scores = off._scores
off._scores = lambda x, name, index: stock_scores(x, name, index) - (1e6 if name == "pointer" else 0.0)
OUT = open(os.path.join(HERE, "output.txt"), encoding="utf8").read()
rows = [json.loads(x) for x in open(os.path.join(HERE, "corpus.jsonl"), encoding="utf8").read().splitlines()[1:]]
rows.sort(key=lambda r: r["seed"])
texts = ["".join(m.vocab[i] for i in r["ids"]) for r in rows]
bad = 0


def report(what, mine, theirs, tol=6e-4):
    global bad
    good = theirs is not None and abs(mine - theirs) <= tol
    bad += not good
    print(f"{'PASS' if good else 'FAIL'}  {what}: here {mine:.4f}, output.txt {theirs}")


def flag(what, good):
    global bad
    bad += not good
    print(f"{'PASS' if good else 'FAIL'}  {what}")


def section(title):
    return re.search(r"={100}\n" + re.escape(title) + r".*?\n={100}\n(.*?)(?=\n={100}\n|\Z)", OUT, re.S).group(1)


def cells(row_start, sec):
    """the numbers of a curve row: six buckets (None for '-'), then R, lower, upper"""
    x = next(l for l in sec.splitlines() if l.strip().startswith(row_start))
    x = x[2 + 46:]
    six = [None if v == "-" else float(v) for v in x.split()[:6]]
    return six, [float(v) for v in re.findall(r"[-+]\d\.\d{3}", x)[:3]]


# 1. texts against the stock sampler, seeds the gates did not touch
for i in (77, 901, 1999):
    if i < len(rows):
        flag(f"seed {rows[i]['seed']}: corpus text == m.generate over 80 characters",
             m.generate("~", 80, temperature=0.85, seed=rows[i]["seed"]) == texts[i][:81])

# 2. the copy budget without cache["copy"]
worst = n = 0
for i in range(0, min(len(rows), 1000), 50):
    ids = rows[i]["ids"][:80]
    on, no = m.forward(torch.tensor([ids]))[0], off.forward(torch.tensor([ids]))[0]
    absent = next(c for c in range(383, 1, -1) if c not in ids)
    b = 1 - (on[:, absent] - no[:, absent]).exp()
    worst = max(worst, float((b - torch.tensor(rows[i]["budget"], dtype=torch.float64)).abs().max()))
    n += 80
flag(f"copy budget from an absent character's odds, pointer on against off: largest difference {worst:.1e} over {n} steps", worst < 1e-9)

# 3. the curve, by hand
STEP = []                                                        # (poem, step, position, budget, stanza length, earlier copies)
heavy = [t[1:81].count("~") >= 3 for t in texts]
for i, (r, t) in enumerate(zip(rows, texts)):
    parts, p = t[1:].split("~"), 1
    size = {}
    for a, part in enumerate(parts):
        for d in range(len(part) + 1):                           # the characters of the stanza, then its `~`
            size[p] = (d, len(part) if a < len(parts) - 1 else math.inf)
            p += 1
    for s in range(1, 81):
        d, L = size[s]
        STEP.append((i, s, d, r["budget"][s - 1], L, t[: s - 1].count(t[s - 1])))
names = ["0", "1", "2-3", "4-7", "8-15", "16+"]


def bk(d):
    return d if d < 2 else 2 if d < 4 else 3 if d < 8 else 4 if d < 16 else 5


avg = lambda v: sum(v) / len(v)  # noqa: E731


def raw(keep):
    v = [[] for _ in range(6)]
    for x in STEP:
        if keep(x):
            v[bk(x[2])].append(x[3])
    return [avg(a) for a in v]


def by_step(keep, drop=None):
    """the matched curve; drop = set of poems to leave out"""
    v = {}
    for x in STEP:
        if x[1] >= 17 and keep(x) and (drop is None or x[0] not in drop):
            v.setdefault(x[1], [[] for _ in range(6)])[bk(x[2])].append(x[3])
    full = [c for c in v.values() if all(c)]
    return [avg([avg(c[k]) for c in full]) for k in range(6)], len(full)


main = section("THE CURVE — mean")
for label, mine in (("all fresh poems, no controls", raw(lambda x: True)),
                    ("stanza-heavy, no controls", raw(lambda x: heavy[x[0]])),
                    ("P  stanza-heavy", by_step(lambda x: heavy[x[0]])[0]),
                    ("C1 P, ordinary", by_step(lambda x: heavy[x[0]] and x[4] <= 40)[0])):
    six, (r, lo, hi) = cells(label, main)
    print(label)
    for k in range(6):
        report(f"  position {names[k]}", mine[k], six[k])
    report("  R", mine[5] - mine[2], r)

grid = {}
for x in STEP:
    if x[1] >= 17 and heavy[x[0]] and x[4] <= 40:
        M = x[5]
        b = 0 if M == 0 else 1 if M == 1 else 2 if M < 4 else 3 if M < 8 else 4
        grid.setdefault(((x[1] - 17) // 8, b), [[] for _ in range(6)])[bk(x[2])].append(x[3])
used = [c for c in grid.values() if all(len(c[k]) >= 10 for k in (2, 3, 4, 5))]
w = [sum(len(c[k]) for k in (2, 3, 4, 5)) for c in used]
six, (r, lo, hi) = cells("C2 C1, earlier", main)
print("C2 C1, earlier copies held equal")
mine = [sum(a * avg(c[k]) for a, c in zip(w, used)) / sum(w) for k in (2, 3, 4, 5)]
for k, a in zip((2, 3, 4, 5), mine):
    report(f"  position {names[k]}", a, six[k])
report("  R", mine[3] - mine[0], r)

# 4. the interval of R(P) without a bootstrap: leave out one group of poems at a time (40 groups)
G = 40
six, (r, lo, hi) = cells("P  stanza-heavy", main)
part = []
for g in range(G):
    c, _ = by_step(lambda x: heavy[x[0]], {i for i in range(len(rows)) if i % G == g})
    part.append(c[5] - c[2])
mu = avg(part)
se = math.sqrt((G - 1) / G * sum((x - mu) ** 2 for x in part))
print(f"      R(P) by jackknife: {r:+.3f} +- {1.96 * se:.3f}, bootstrap half-width {(hi - lo) / 2:.3f}")
flag("the two half-widths agree within a third", abs(1.96 * se - (hi - lo) / 2) <= (hi - lo) / 6)

# 5. twins: three forks written again from scratch, then the averages by loops
forks = [r for r in rows if r["fork"]]
for r in (forks[5], forks[len(forks) // 2], forks[-1]):
    j = r["fork"]["j"]
    for arm, put in (("GO ON", None), ("BREAK", "~"), ("LINE", "\n")):
        g = torch.Generator().manual_seed(r["seed"])
        for _ in range(j):                                       # burn the draws of steps 1..j
            torch.multinomial(torch.full((384,), 1 / 384, dtype=torch.float64), 1, generator=g)
        ids = r["ids"][: j + 1]
        bud = []
        for k in range(33):
            cache = {}
            lp = m.forward(torch.tensor([ids]), cache)[0, -1]
            bud.append(float(cache["copy"][0, -1].sum()))
            lp[0] = lp[1] = -torch.inf
            c = int(torch.multinomial((lp / 0.85).softmax(-1), 1, generator=g))
            ids.append(m.id[put] if k == 0 and put else c)
        text, stored = r["fork"]["arms"][arm]
        flag(f"seed {r['seed']}, fork after {j}, {arm}: same 33 characters, same budgets",
             ids[j + 1:] == text and max(abs(a - b) for a, b in zip(bud[1:], stored)) < 1e-9)
tw = section("TWINS")
gap = avg([avg(r["fork"]["arms"]["GO ON"][1][2:4]) - avg(r["fork"]["arms"]["BREAK"][1][2:4]) for r in forks])
report("R(twin)", gap, float(re.search(r"R\(twin\) = .*?: ([-+][\d.]+)", tw).group(1)))
lev = {}
for x in STEP:
    if bk(x[2]) in (2, 5):
        lev.setdefault((bk(x[2]), x[1]), []).append(x[3])
at = [r["fork"]["j"] + 2 + k for r in forks for k in (2, 3)]
obs = avg([avg(lev[5, s]) - avg(lev[2, s]) for s in at])
report("R(obs)", obs, float(re.search(r"R\(obs\).*?poems: ([-+][\d.]+)", tw).group(1)))
report("share", gap / obs, float(re.search(r"R\(twin\) / R\(obs\) = ([-\d.]+)", tw).group(1)), 6e-3)

# 6. marker swaps: one step at a time on the changed text, for the first ten stanza-heavy poems
worst = n = 0
for r, t, h in zip(rows, texts, heavy):
    if not h or n >= 400:
        continue
    for s in range(1, 81):
        o = t[:s].rfind("~")
        if o == 0:
            continue
        cache = {}
        m.forward(torch.tensor([m.encode(t[:o] + "\n" + t[o + 1: s])]), cache)
        worst = max(worst, abs(float(cache["copy"][0, -1].sum()) - r["swap"]["line"][s - 1]))
        n += 1
flag(f"marker swap, step by step: largest difference {worst:.1e} over {n} steps", worst < 1e-9)
diffs = {}
for r, t, h in zip(rows, texts, heavy):
    if h:
        for s in range(1, 81):
            o = t[:s].rfind("~")
            if o > 0:
                diffs.setdefault(bk(s - 1 - o), []).append(r["swap"]["line"][s - 1] - r["budget"][s - 1])
s1 = section("S1")
for k in range(6):
    row = next(l for l in s1.splitlines() if re.match(rf"\s+{re.escape(names[k])}\s+\d+ ", l))
    report(f"swap to a line break, position {names[k]}", avg(diffs[k]), float(re.search(r"([-+][\d.]+) \[", row).group(1)))

# 7. E8: the `~` taken out of the text (string surgery), the changes and the matched curves by loops
gone = {}
worst = n = 0
for i, (r, t, h) in enumerate(zip(rows, texts, heavy)):
    if not h:
        continue
    cuts = [p for p in range(1, 80) if t[p] == "~"]
    for a, o in enumerate(cuts):
        stop = cuts[a + 1] if a + 1 < len(cuts) else 80          # last step inside this stanza
        cache = {}
        m.forward(torch.tensor([m.encode(t[:o] + t[o + 1: stop])]), cache)
        sums = cache["copy"][0].sum(-1).tolist()
        for s in range(o + 1, stop + 1):                         # at step s she would see s - 1 characters
            gone[i, s] = sums[s - 2]
            if n < 300:
                c1 = {}
                m.forward(torch.tensor([m.encode(t[:o] + t[o + 1: s])]), c1)
                worst = max(worst, abs(float(c1["copy"][0, -1].sum()) - gone[i, s]))
                n += 1
flag(f"`~` taken out, step by step against one pass: largest difference {worst:.1e} over {n} steps", worst < 1e-9)
exp = section("EXPLORATORY")
e8 = exp.split("E8. ")[1].split("E9. ")[0]
row = next(l for l in e8.splitlines() if l.startswith("  taken out  "))
for k in (1, 2, 3, 4, 5):
    v = [gone[x[0], x[1]] - x[3] for x in STEP if (x[0], x[1]) in gone and bk(x[2]) == k]
    report(f"taken out, position {names[k]}", avg(v), float(re.search(rf"{re.escape(names[k])}: ([-+][\d.]+) \[", row).group(1)))
for label, val in (("as written ", lambda x: x[3]), ("`~` taken out ", lambda x: gone[x[0], x[1]])):
    v = {}
    for x in STEP:
        if x[1] >= 17 and (x[0], x[1]) in gone:
            v.setdefault(x[1], [[] for _ in range(6)])[bk(x[2])].append(val(x))
    full = [c for c in v.values() if all(c)]
    mine = [avg([avg(c[k]) for c in full]) for k in range(6)]
    six, (r_, lo, hi) = cells(label, e8)
    for k in range(6):
        report(f"  {label.strip()}, position {names[k]}", mine[k], six[k])
    report(f"  {label.strip()}, R", mine[5] - mine[2], r_)

# 8. E5: D10's long poems, positions and stanza lengths by splitting the text
D10 = os.path.join(os.path.dirname(HERE), "20261224-wave2-D10", "corpus.jsonl")
long_ = {"all stanzas": {}, "ordinary stanzas only": {}}
for r in [json.loads(x) for x in open(D10, encoding="utf8").read().splitlines()[1:]]:
    t = "".join(m.vocab[i] for i in r["ids"])
    parts, p = t[1:].split("~"), 1
    for a, part_ in enumerate(parts):
        L = len(part_) if a < len(parts) - 1 else math.inf
        for d in range(len(part_) + 1):
            if 129 <= p <= 280:
                for nm in long_:
                    if nm == "all stanzas" or L <= 40:
                        long_[nm].setdefault((p - 129) % 64, [[] for _ in range(6)])[bk(d)].append(r["budget"][p - 1])
            p += 1
e5 = exp.split("E5. ")[1].split("E6. ")[0]
for nm, v in long_.items():
    full = [c for c in v.values() if all(c)]
    mine = [avg([avg(c[k]) for c in full]) for k in range(6)]
    six, (r_, lo, hi) = cells(nm, e5)
    report(f"long poems, {nm}, 2-3", mine[2], six[2])
    report(f"long poems, {nm}, 16+", mine[5], six[5])
    report(f"long poems, {nm}, R", mine[5] - mine[2], r_)

# 9. E3: the twins against her own steps at the same step and the same place in the line
place = lambda t, s: min(8, s - 1 - max(t.rfind(c, 0, s) for c in "~。！？\n "))  # noqa: E731
own_ = {}
for x in STEP:
    if bk(x[2]) in (2, 5):
        own_.setdefault((bk(x[2]), x[1], place(texts[x[0]], x[1])), []).append(x[3])
lev = {}
for arm, k_ in (("GO ON", 5), ("BREAK", 2)):
    v = []
    for r in forks:
        t = "".join(m.vocab[i] for i in r["ids"][: r["fork"]["j"] + 1] + r["fork"]["arms"][arm][0])
        for s in (r["fork"]["j"] + 4, r["fork"]["j"] + 5):
            c = own_.get((k_, s, place(t, s)), [])
            if len(c) >= 10:
                v.append(avg(c))
    lev[arm] = avg(v)
e3 = exp.split("E3. ")[1].split("E4. ")[0]
report("R(obs) at the same place", lev["GO ON"] - lev["BREAK"], float(re.search(r"same place ([-+][\d.]+)", e3).group(1)))
report("share at the same place", gap / (lev["GO ON"] - lev["BREAK"]), float(re.search(r"share ([\d.]+) \[", e3).group(1)), 6e-3)

# 10. E7: absolute position at one and the same position in the stanza
v = {}
for x in STEP:
    if heavy[x[0]] and bk(x[2]) == 2 and x[1] >= 17:
        v.setdefault(x[1], []).append(x[3])
lo_, hi_ = avg([avg(v[s]) for s in range(17, 33)]), avg([avg(v[s]) for s in range(65, 81)])
s2 = section("S2")
report("position 2-3 at steps 17-32", lo_, cells("steps 17-32 ", s2)[0][2])
report("position 2-3 at steps 65-80", hi_, cells("steps 65-80 ", s2)[0][2])
report("the difference", hi_ - lo_, float(re.search(r"steps 17-32: 2-3: ([-+][\d.]+)", exp).group(1)))

# 11. E9, last rows: C2 on stanzas opened by her own `~`, as written and with the `~` taken out
e9 = exp.split("E9. ")[1].split("E10. ")[0]
for label, val in (("C2 on these stanzas, as written", lambda x: x[3]), ("C2 on these stanzas, `~` taken out", lambda x: gone[x[0], x[1]])):
    grid = {}
    for x in STEP:
        if x[1] >= 17 and (x[0], x[1]) in gone and x[4] <= 40:
            M = x[5]
            b = 0 if M == 0 else 1 if M == 1 else 2 if M < 4 else 3 if M < 8 else 4
            grid.setdefault(((x[1] - 17) // 8, b), [[] for _ in range(6)])[bk(x[2])].append(val(x))
    used = [c for c in grid.values() if all(len(c[k]) >= 10 for k in (2, 3, 4, 5))]
    w = [sum(len(c[k]) for k in (2, 3, 4, 5)) for c in used]
    mine = [sum(a * avg(c[k]) for a, c in zip(w, used)) / sum(w) for k in (2, 3, 4, 5)]
    six, (r_, lo, hi) = cells(label, e9)
    for k, a in zip((2, 3, 4, 5), mine):
        report(f"  {label}, position {names[k]}", a, six[k])
    report(f"  {label}, R", mine[3] - mine[0], r_)

# 12. E10: the twins' gap split, from strings; the first five forks one step at a time
e10 = exp.split("E10. ")[1]
parts_ = {"gap": {}, "marker in view": {}, "what she wrote": {}}
worst = 0.0
for q_, r in enumerate(forks):
    past = "".join(m.vocab[i] for i in r["ids"][: r["fork"]["j"] + 1])
    after = "".join(m.vocab[i] for i in r["fork"]["arms"]["BREAK"][0])
    assert after[0] == "~"
    cache = {}
    m.forward(torch.tensor([m.encode(past + after[1:])]), cache)
    sums = cache["copy"][0].sum(-1).tolist()
    for k in range(32):
        plain = sums[len(past) - 1 + k]                          # she sees the past and the first k characters
        if q_ < 5:
            c1 = {}
            m.forward(torch.tensor([m.encode(past + after[1: 1 + k])]), c1)
            worst = max(worst, abs(float(c1["copy"][0, -1].sum()) - plain))
        go, br = r["fork"]["arms"]["GO ON"][1][k], r["fork"]["arms"]["BREAK"][1][k]
        for nm, v in (("gap", go - br), ("marker in view", plain - br), ("what she wrote", go - plain)):
            parts_[nm].setdefault(bk(k), {}).setdefault(k, []).append(v)
flag(f"BREAK without the `~`, step by step against one pass: largest difference {worst:.1e}", worst < 1e-9)
for nm, v in parts_.items():
    printed_ = re.findall(r"([-+]\d\.\d{3}) \[", next(l for l in e10.splitlines() if l.startswith(f"  {nm}  ")))
    for b in range(6):
        report(f"E10, {nm}, k {names[b]}", avg([avg(z) for z in v[b].values()]), float(printed_[b]))
report("E10, marker as a share of the gap at 2-3", avg([avg(z) for z in parts_["marker in view"][2].values()]) / gap,
       float(re.search(r"share of the gap at 2-3: ([\d.]+)", e10).group(1)), 6e-3)

print("crosscheck: " + ("all agree" if not bad else f"{bad} FAILURES"))
sys.exit(1 if bad else 0)
