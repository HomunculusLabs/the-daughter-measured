"""Independent check of the D28 headline numbers.

Shares no code with analyze.py. The sheetless model is built from the weights file here, poems come from the
stock generate(), counts from walking through the saved poems as strings, losses one poem at a time through
the stock forward(), chance from Python's own random module, intervals from the normal formula.

Usage: nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python crosscheck.py 2>/dev/null | tee crosscheck.txt
"""
import gzip
import json
import math
import os
import random
import re
import sys
from collections import Counter

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.expanduser("~/Projects/daughter-eim1")
WDIR = os.path.join(ROOT, "weights", "daughter-eim1")
D15 = os.path.join(os.path.dirname(HERE), "20261224-wave2-D15")
sys.path[:0] = [ROOT, D15]
from daughter import Daughter  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from sounds import load_table  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
torch.set_grad_enabled(False)
OUT = open(os.path.join(HERE, "output.txt"), encoding="utf8").read()
bad = 0


def report(what, mine, pattern, tol):
    """Compare with the first number that pattern captures in output.txt."""
    global bad
    m = re.search(pattern, OUT)
    theirs = float(m.group(1).replace(",", "")) if m else float("nan")
    good = abs(mine - theirs) <= tol
    bad += not good
    print(f"{'PASS' if good else 'FAIL'}  {what}: here {mine:.4f}, output.txt {theirs}")


def flag(what, good):
    global bad
    bad += not good
    print(f"{'PASS' if good else 'FAIL'}  {what}")


# ---------- 1. the two models, built here ----------
config = json.load(open(os.path.join(WDIR, "config.json"), encoding="utf8"))
raw = load_file(os.path.join(WDIR, "model.safetensors"))
full = Daughter(raw, config)
raw2 = load_file(os.path.join(WDIR, "model.safetensors"))
raw2["descriptors"][torch.arange(96, 128)] = 0.0
bare = Daughter(raw2, config)
flag("only descriptors differ, and only in rows 96-127",
     [k for k in raw if not torch.equal(raw[k], raw2[k])] == ["descriptors"]
     and torch.equal(raw["descriptors"][:96], raw2["descriptors"][:96]) and float(raw2["descriptors"][96:].abs().sum()) == 0)


def saved(name):
    with gzip.open(os.path.join(HERE, "cache", f"poems-{name}.tsv.gz"), "rt", encoding="utf8") as f:
        rows = [x.rstrip("\n").split("\t") for x in f]
    return {int(s): (t.replace("⏎", "\n"), float(e), float(c)) for s, t, e, c in rows}


A, B = saved("INTACT"), saved("NOSHEET")
flag("4,000 poems of 80 characters each, same seeds", list(A) == list(B) == list(range(2810001, 2814001))
     and all(len(x[0]) == 81 and x[0][0] == "~" for d in (A, B) for x in d.values()))
random.seed(28)
pick = random.sample(sorted(A), 25)
for name, mod, d in (("intact", full, A), ("no sheet", bare, B)):
    flag(f"25 random seeds written again by stock generate(), {name}",
         all(mod.generate("~", 80, temperature=0.85, seed=s) == d[s][0] for s in pick))

# ---------- 2. counts from the strings ----------
TA, TB = [x[0] for x in A.values()], [x[0] for x in B.values()]
mean = lambda v: sum(v) / len(v)  # noqa: E731


def half99(d):
    mu = mean(d)
    return 2.576 * math.sqrt(sum((x - mu) ** 2 for x in d) / (len(d) - 1) / len(d))


def row(name):
    """The change and interval printed in the main table."""
    m = re.search(re.escape(name) + r"\s+[\d.]+\s+[\d.]+\s+([-+][\d.]+)\s+\[([-+][\d.]+), ([-+][\d.]+)\]", OUT)
    return [float(v) for v in m.groups()]


def paired(name, fa, tol):
    d = [fa(b) - fa(a) for a, b in zip(TA, TB)]
    e, lo, hi = row(name)
    h = half99(d)
    flag(f"{name}: change {mean(d):+.4f} (output.txt {e}), 99% interval [{mean(d) - h:+.4f}, {mean(d) + h:+.4f}] against [{lo}, {hi}]",
         abs(mean(d) - e) <= tol and abs(mean(d) - h - lo) <= 0.15 * (hi - lo) and abs(mean(d) + h - hi) <= 0.15 * (hi - lo))


paired("~ per poem", lambda t: t[1:].count("~"), 6e-4)
paired("distinct bigrams", lambda t: len({t[i:i + 2] for i in range(80)}) / 80, 6e-5)
eA, eB = [x[1] for x in A.values()], [x[1] for x in B.values()]
report("entropy, intact", mean(eA), r"entropy, bits\s+([\d.]+)", 6e-4)
report("entropy, no sheet", mean(eB), r"entropy, bits\s+[\d.]+\s+([\d.]+)", 6e-4)
for name, T, g in (("intact", TA, 1), ("no sheet", TB, 2)):
    st = [len(p) for t in T for p in re.findall(r"([^~]+)(?=~)", t[1:])]
    m = re.search(r"stanza length\s+([\d.]+)\s+([\d.]+)", OUT)
    flag(f"stanza length, {name}: here {mean(st):.3f}, output.txt {m.group(g)}", abs(mean(st) - float(m.group(g))) <= 6e-4)

HAN = set(load_table())


def lines(t):
    """Complete lines as strings of Chinese characters, with the number of the stanza they stand in."""
    out, stanza = [], 0
    for piece in re.findall(r"[^。？！\n~]*[。？！\n~]", t):
        han = "".join(c for c in piece if c in HAN)
        if han:
            out.append((stanza, han))
        stanza += piece[-1] == "~"
    return out


def kl(a, b, keys):
    na, nb = sum(a.values()) + 0.5 * len(keys), sum(b.values()) + 0.5 * len(keys)
    return sum((a[k] + 0.5) / na * math.log((a[k] + 0.5) / na / ((b[k] + 0.5) / nb)) for k in keys)


vocab = [c for c in config["vocab"] if c != "＊"]
LA, LB = [lines(t) for t in TA], [lines(t) for t in TB]
for what, keys, pa, pb, label in (("characters", vocab, [Counter(t[1:]) for t in TA], [Counter(t[1:]) for t in TB], "characters she writes, KL"),
                                  ("line-ends", sorted(HAN), [Counter(x[1][-1] for x in l) for l in LA],
                                   [Counter(x[1][-1] for x in l) for l in LB], "line-end characters, KL")):
    ta, tb = Counter(), Counter()
    for a, b in zip(pa, pb):
        ta.update(a)
        tb.update(b)
    report(f"plain KL, {what}", kl(ta, tb, keys), re.escape(label) + r": plain KL ([\d.]+)", 6e-5)
    diff = [Counter({k: b[k] - a[k] for k in set(a) | set(b) if a[k] != b[k]}) for a, b in zip(pa, pb)]
    chance = []
    for _ in range(40):
        xa, xb = dict(ta), dict(tb)
        for d in diff:
            if random.random() < 0.5:
                for k, v in d.items():
                    xa[k] = xa.get(k, 0) + v
                    xb[k] = xb.get(k, 0) - v
        chance.append(kl(Counter(xa), Counter(xb), keys))
    report(f"KL by chance, {what} (40 random swaps)", mean(chance), re.escape(label) + r": plain KL [\d.]+ nats, by chance ([\d.]+)", 4e-4)
    if what == "line-ends":
        for name, t in (("intact", ta), ("no sheet", tb)):
            shown = re.findall(r"(\S) ([\d.]+)%", re.search(rf"\n  {name:9s} [\d,]+ lines: (.*?)   \(together", OUT).group(1))
            ties = [c for c, k in t.items() if k == t[shown[-1][0]] and c != shown[-1][0]]
            flag(f"top 10 line-ends, {name}: " + "  ".join(f"{c} {100 * t[c] / sum(t.values()):.1f}%" for c, _ in shown)
                 + (f" (tied for last place: {''.join(ties)})" if ties else ""),
                 all(f"{100 * t[c] / sum(t.values()):.1f}" == v for c, v in shown)
                 and [t[c] for c, _ in shown] == [k for _, k in t.most_common(10)])

PY = load_table()
for name, L, g in (("intact", LA, "intact"), ("no sheet", LB, "no sheet")):
    pairs, first, second, same, allp = [], Counter(), Counter(), 0, 0
    for poem in L:
        seen = set()
        for (s1, x), (s2, y) in zip(poem, poem[1:]):
            if s1 != s2:
                continue
            allp += 1
            x, y = x[-1], y[-1]
            if x == y:
                same += 1
            elif (x, y) not in seen and (y, x) not in seen:
                seen.add((x, y))
                pairs.append(PY[x]["r18"] == PY[y]["r18"])
                first[x] += 1
                second[y] += 1
    num = sum(n * k for x, n in first.items() for y, k in second.items() if x != y and PY[x]["r18"] == PY[y]["r18"])
    den = sum(n * k for x, n in first.items() for y, k in second.items() if x != y)
    m = re.search(re.escape(f"  {name:9s} ") + r"([\d,]+) pairs: ([\d.]+)% rhyme, ([\d.]+)% at random", OUT)
    flag(f"rhyme, {name}: {len(pairs):,} pairs, {100 * mean(pairs):.2f}% rhyme, {100 * num / den:.2f}% at random; output.txt {m.groups()}",
         (f"{len(pairs):,}", f"{100 * mean(pairs):.2f}", f"{100 * num / den:.2f}") == m.groups())
    report(f"neighbours ending on the same character, {name}", same / allp,
           r"neighbours ending on the same character\s+" + ("intact " if g == "intact" else r"intact [\d.]+\s+no sheet ") + r"([\d.]+)", 6e-5)

# ---------- 3. losses, one poem at a time ----------
def score(mod, text):
    ids = mod.encode(text)
    lp = mod.forward(torch.tensor([ids[:-1]]))[0]
    p = lp.exp()
    return [-float(lp[t, ids[t + 1]]) for t in range(80)], float(-(p * lp).sum()) / 80 / math.log(2)


seeds = range(2810001, 2811001)
sA = [score(full, A[s][0]) for s in seeds]
nA = [score(bare, A[s][0])[0] for s in seeds]
flat = lambda rows: [x for r in rows for x in r]  # noqa: E731
base = mean(flat([r[0] for r in sA]))
report("loss, intact, 1,000 poems", base, r"\n  intact ([\d.]+)\n", 6e-4)
report("loss without the sheet", mean(flat(nA)) - base, r"no sheet \(rows 96-127\)\s+([-+][\d.]+)", 6e-5)
flag("entropy of the first 1,000 poems, one at a time, equals the saved values",
     max(abs(r[1] - A[s][1]) for r, s in zip(sA, seeds)) < 1e-9)
sB = [mean(score(full, B[s][0])[0]) - mean(score(bare, B[s][0])[0]) for s in seeds]
report("on poems written without the sheet, the intact model is worse by", mean(sB), r"the intact one is worse by ([\d.]+)", 6e-5)

# ---------- 4. one control and the twins ----------
g = torch.Generator().manual_seed(20261224 + 5000)
order = torch.randperm(96, generator=g).tolist()
D = raw["descriptors"].to(torch.float64)
size = [float(D[r].pow(2).sum()) for r in range(96)]
goal, run, best = float(D[96:].pow(2).sum()), 0.0, None
for k, r in enumerate(order):
    run += size[r]
    if best is None or abs(run - goal) < best[0]:
        best = (abs(run - goal), k + 1)
raw3 = load_file(os.path.join(WDIR, "model.safetensors"))
for r in order[:best[1]]:
    raw3["descriptors"][r] = 0.0
ctl = Daughter(raw3, config)
want = next(c for c in json.load(open(os.path.join(HERE, "cache", "controls.json"))) if c["kind"] == "ROWS" and c["k"] == 0)
got = mean(flat([score(ctl, A[s][0])[0] for s in list(seeds)[:500]])) - mean(flat([r[0] for r in sA[:500]]))
flag(f"first ROWS control, rows {sorted(order[:best[1]])}: loss {got:+.6f} (controls.json {want['loss']:+.6f})", abs(got - want["loss"]) < 1e-9)
tags = {}
for ln in open(os.path.join(D15, "sheet.tsv"), encoding="utf8"):
    if not ln.startswith("# "):
        c = ln.rstrip("\n").split("\t")
        if c[0] in HAN:
            tags.setdefault(c[2], []).append(c[3])
report("Chinese characters with a twin of another sound", sum(sum(any(y != x for y in v) for x in v) for v in tags.values()),
       r"Twins \(same tags, other sound\): (\d+)", 0)
print("ALL PASS" if not bad else f"{bad} FAILED")
