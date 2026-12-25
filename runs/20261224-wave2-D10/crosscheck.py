"""Independent check of the D10 headline numbers.

Shares no code with analyze.py: units come from string splitting instead of index search,
similarities from plain loops, the two windows from slicing the finished text, and the texts
themselves from stock m.generate(). Prints its own values next to the ones in output.txt.

Usage: ~/Projects/daughter-eim1/.venv/bin/python crosscheck.py 2>/dev/null | tee crosscheck.txt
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
OUT = open(os.path.join(HERE, "output.txt"), encoding="utf8").read()
rows = [json.loads(x) for x in open(os.path.join(HERE, "corpus.jsonl"), encoding="utf8").read().splitlines()[1:]]
rows.sort(key=lambda r: r["seed"])
text = {r["seed"]: "".join(m.vocab[i] for i in r["ids"]) for r in rows}
SKIP = set("~＊\n 。，？！")
bad = 0


def report(what, mine, theirs, tol=6e-4):
    global bad
    ok = theirs is not None and abs(mine - theirs) <= tol
    bad += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {what}: here {mine:.4f}, output.txt {theirs}")


def printed(pattern):
    hit = re.search(pattern, OUT, re.M)
    return float(hit.group(1)) if hit else None


# 1. texts: seeds the gates did not touch, against the stock sampler
for s in (57, 121, 200):
    ok = m.generate("~", 320, temperature=0.85, seed=s) == text[s]
    bad += not ok
    print(f"{'PASS' if ok else 'FAIL'}  seed {s}: corpus text == m.generate over 320 characters")

# 2. FULL twin for one slide, written out longhand
s, b = 57, 193
g = torch.Generator().manual_seed(s)
for _ in range(b - 1):                                   # burn the sampler's draws for steps 1..b-1
    torch.multinomial(torch.full((384,), 1 / 384, dtype=torch.float64), 1, generator=g)
ids = m.encode(text[s][:b])
for _ in range(64):
    lp = m.forward(torch.tensor([ids[-128:]]))[0, -1]
    lp[1] = -torch.inf
    ids.append(int(torch.multinomial((lp / 0.85).softmax(-1), 1, generator=g)))
mine = ids[b:]
theirs = [a for r in rows if r["seed"] == s for a in r["at"] if a["b"] == b][0]["text"]["FULL"]
bad += mine != theirs
print(f"{'PASS' if mine == theirs else 'FAIL'}  seed {s}, slide at {b}: FULL twin rewritten from scratch, 64 characters")

# 3. units by string splitting, similarities by loops
content = lambda t: [c for c in t if c not in SKIP]  # noqa: E731
every = [c for t in text.values() for c in content(t[1:])]
E = m.embed
mu = torch.stack([E[m.id[c]] for c in set(every)]).T @ torch.tensor(
    [every.count(c) / len(every) for c in set(every)], dtype=torch.float64)


def before_text(t, b):
    parts = t[max(0, b - 128): b].split("~")
    unit = parts.pop()
    while len(content(unit)) < 5 and parts:
        unit = parts.pop() + "~" + unit
    return unit


def after_text(last, cyc):
    if "~" not in last + cyc:
        return None
    parts = (last + cyc).split("~", 1)[1].split("~")
    unit = parts.pop(0)
    while len(content(unit)) < 5 and parts:
        unit += "~" + parts.pop(0)
    return unit if len(content(unit)) >= 5 else None


def vec(unit):
    v = torch.zeros(128, dtype=torch.float64)
    for c in content(unit):
        v += E[m.id[c]] - mu
    return v / v.norm()


C = {}
use = {}
units = {}
for r in rows:
    t = text[r["seed"]]
    for a in r["at"]:
        b = a["b"]
        got = {arm: after_text(t[b - 1], "".join(m.vocab[i] for i in a["text"][arm])) for arm in a["text"]}
        units[r["seed"], b] = (before_text(t, b), got)
for arm in ("CUT", "WIPED", "KEEP16", "KEEP32"):
    vals = {}
    for which in (arm, "FULL"):
        true = null = n_all = 0
        for b in (129, 193, 257):
            keys = [k for k, (_, got) in units.items() if k[1] == b and got[arm] and got["FULL"]]
            U = [vec(units[k][0]) for k in keys]
            V = [vec(units[k][1][which]) for k in keys]
            n = len(keys)
            true += sum(float(u @ v) for u, v in zip(U, V))
            other = sum(float(U[i] @ V[j]) for i in range(n) for j in range(n) if i != j) / (n * (n - 1))
            null += n * other
            n_all += n
        vals[which] = (true / n_all, null / n_all, n_all)
    c, f = vals[arm][0] - vals[arm][1], vals["FULL"][0] - vals["FULL"][1]
    line = rf"^  {arm} +(\d+) +([-+][\d.]+) +([-+][\d.]+) +([-+][\d.]+) \[[^\]]*\] +([-+][\d.]+) +([-\d.]+)"
    hit = re.search(line, OUT, re.M)                     # first table = primary
    w = [float(x) for x in hit.groups()]
    print(f"{arm}: {vals[arm][2]} slides")
    report("  slides", vals[arm][2], w[0], 0)
    report("  true", vals[arm][0], w[1])
    report("  null", vals[arm][1], w[2])
    report("  C", c, w[3])
    report("  C(FULL)", f, w[4])
    report("  R", c / f, w[5], 6e-3)

# 4. copy budget at the slide from two plain forward passes per slide
cut = full = 0.0
n = 0
for r in rows:
    ids = r["ids"]
    for b in (129, 193, 257):
        for st in (b, b + 1):
            ca, cb = {}, {}
            m.forward(torch.tensor([ids[b - 65: st]]), ca)
            m.forward(torch.tensor([ids[st - 128: st]]), cb)
            cut += float(ca["copy"][0, -1].sum())
            full += float(cb["copy"][0, -1].sum())
            n += 1
report("budget, first two steps after a slide, CUT", cut / n, printed(r"^ +1-2 +([\d.]+)"))
report("budget, same text, 128 visible", full / n, printed(r"^ +1-2 +[\d.]+ +([\d.]+)"))
report("q", 1 - cut / full, printed(r"^  q = ([\d.]+)"))

print("crosscheck: " + ("all agree" if not bad else f"{bad} FAILURES"))
sys.exit(1 if bad else 0)
