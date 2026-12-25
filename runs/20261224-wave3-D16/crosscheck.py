"""Independent recount of D16's main numbers. Shares no code with analyze.py or daughter.py.

  nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python crosscheck.py 2>/dev/null | tee crosscheck.txt

The model is written again from the raw weight file, one character at a time with a memory (no full
passes, no masks), and everything is counted with plain string operations on the texts. Each result
must stand in output.txt as printed there.
"""
import json
import math
import os
import sys
import time

import torch
from safetensors.torch import load_file

torch.set_num_threads(1)
torch.set_grad_enabled(False)
START = time.time()
RUN = os.path.dirname(os.path.abspath(__file__))
HOME = os.path.expanduser("~/Projects/daughter-eim1/weights/daughter-eim1")
OUT = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()
W = {k: v.double() for k, v in load_file(os.path.join(HOME, "model.safetensors")).items()}
VOCAB = json.load(open(os.path.join(HOME, "config.json"), encoding="utf8"))["vocab"]
ID = {c: i for i, c in enumerate(VOCAB)}
EMB = (W["input.word"] + W["input.meaning"] @ W["descriptors"]).T
UNE = (W["output.word"] + W["output.meaning"] @ W["descriptors"]).T
BREAKS = "~。，？！ \n"
SEEDS = range(2001, 3001)
STOPS, LOOKS = [], []            # odds of 。 next (temperature 1); L0H0's weight on the place that gets cut
bad = 0


def expect(text):
    global bad
    bad += text not in OUT
    print(("ok       " if text in OUT else "MISSING  ") + text)


def unit(x):
    return x / torch.sqrt((x * x).mean(-1, keepdim=True) + 1e-6)


class Lookup:
    """Scores of the current character against everything read so far, remembered step by step."""

    def __init__(self, name, table, n):
        self.wq, self.wk, self.table = W[name + ".q"].T, W[name + ".k"].T, W[f"position.{table}"]
        self.keys, self.last = torch.zeros(n, 80, 128, dtype=torch.float64), torch.zeros(n, 128, dtype=torch.float64)

    def step(self, h, t):
        k = h @ self.wk
        self.keys[:, t, :64] = self.last[:, :64]       # the character before
        self.keys[:, t, 64:] = k[:, 64:]               # the character itself
        self.last = k
        return (self.keys[:, :t + 1] @ (h @ self.wq)[:, :, None])[:, :, 0] / math.sqrt(128) + self.table[t, :t + 1]


def read(texts=None, seeds=None, off=False, cut=None):
    """Read given texts, or write new ones from seeds. -> texts, copy budget, n87, odds of ~ without the pointer.
    cut: per text a step and a place that L0H0 cannot look at from there. STOPS and LOOKS are filled on the way."""
    n = len(texts) if texts is not None else len(seeds)
    STOPS[:] = [[0.0] * 80 for _ in range(n)]
    LOOKS[:] = [0.0] * n
    if texts is not None:
        ids = torch.tensor([[ID[c] for c in w] for w in texts])
    else:
        ids = torch.zeros(n, 81, dtype=torch.long)
        ids[:, 0] = ID["~"]
        dice = [torch.Generator().manual_seed(s) for s in seeds]
    names = [(f"layers.{l}.heads.{i}", i) for l in (0, 1) for i in (0, 1)]
    look = {a: Lookup(a, i, n) for a, i in names}
    seen = {a: torch.zeros(n, 80, 128, dtype=torch.float64) for a, _ in names}
    pointer = Lookup("pointer", 2, n)
    budget, n87, quiet = (torch.zeros(n, 80, dtype=torch.float64) for _ in range(3))
    for t in range(80):
        x = EMB[ids[:, t]]
        for l in (0, 1):
            h, add = unit(x), torch.zeros(n, 128, dtype=torch.float64)
            for i in (0, 1):
                a = f"layers.{l}.heads.{i}"
                seen[a][:, t] = h @ W[a + ".v"].T
                p = look[a].step(h, t)
                if cut is not None and (l, i) == (0, 0):
                    w = p.softmax(1)
                    for r, (step, place) in enumerate(cut):
                        if step == t:
                            LOOKS[r] = float(w[r, place])
                            p[r, place] = -math.inf
                p = p.softmax(1)
                add += (p[:, None] @ seen[a][:, :t + 1])[:, 0] @ W[a + ".o"].T
            x = x + add
            act = torch.clamp(unit(x) @ W[f"layers.{l}.first"].T, min=0)
            if l == 1:
                n87[:, t] = act[:, 87]
                if off:
                    act[:, 87] = 0
            x = x + act @ W[f"layers.{l}.second"].T
        f = unit(x)
        words, spots = f @ UNE.T + W["bias"][t], pointer.step(f, t)
        top = torch.maximum(words.max(1).values, spots.max(1).values)[:, None]
        ew, es = (words - top).exp(), (spots - top).exp()
        budget[:, t] = es.sum(1) / (ew.sum(1) + es.sum(1))
        given = (ew[:, ID["。"]] + (es * (ids[:, :t + 1] == ID["。"])).sum(1)) / (ew.sum(1) + es.sum(1))
        for r, v in enumerate(given.tolist()):
            STOPS[r][t] = v
        muted = words / 0.85
        muted[:, 1] = -math.inf
        quiet[:, t] = muted.softmax(1)[:, ID["~"]]
        if texts is None:
            odds = ew.scatter_add(1, ids[:, :t + 1], es)
            odds[:, 1] = 0
            odds = odds / odds.sum(1, keepdim=True)
            p = odds ** (1 / 0.85)
            p = p / p.sum(1, keepdim=True)
            ids[:, t + 1] = torch.tensor([int(torch.multinomial(p[j], 1, generator=dice[j])) for j in range(n)])
    return ["".join(VOCAB[c] for c in r) for r in ids.tolist()], budget.tolist(), n87.tolist(), quiet.tolist()


def places(texts):
    """(poem, step, characters since the last ~, is that ~ her own) for every step."""
    for j, w in enumerate(texts):
        for t in range(80):
            last = w.rfind("~", 0, t + 1)
            yield j, t, t - last, last > 0


def mean(v):
    v = list(v)
    return sum(v) / len(v)


# ---------- identical text ----------
texts, on, a87, q_on = read(seeds=SEEDS)
print(f"poems written again: {len(texts)}; first one {texts[0]!r}")
expect(texts[0].replace(" ", "␣").replace("\n", "⏎"))
stop_on = [r[:] for r in STOPS]
_, off, _, q_off = read(texts=texts, off=True)
stop_off = [r[:] for r in STOPS]
spots = list(places(texts))
own = [(j, t, p) for j, t, p, o in spots if o]
groups = {"pos 0": [(j, t) for j, t, p in own if p == 0], "pos 1": [(j, t) for j, t, p in own if p == 1],
          "pos >= 2": [(j, t) for j, t, p in own if p >= 2]}
wrote = sum(w[1:].count("~") for w in texts)
expect(f"~ written: {wrote} ({wrote / 1000:.2f} per poem)")
expect(f"steps after her first own ~: {len(own)} of 80000; pos 0: {len(groups['pos 0'])}, pos 1: {len(groups['pos 1'])}, "
       f"pos >= 2: {len(groups['pos >= 2'])}")
expect(f"overall mean {mean(v for r in a87 for v in r):.3f}, maximum {max(v for r in a87 for v in r):.2f}")
b1 = {k: mean(on[j][t] for j, t in g) for k, g in groups.items()}
b0 = {k: mean(off[j][t] for j, t in g) for k, g in groups.items()}
for k in groups:
    expect(f"  {k:<24s} {b1[k]:.4f}    {b0[k]:.4f}    {b0[k] - b1[k]:+.4f}")
S = [1 - (b0["pos >= 2"] - b0[k]) / (b1["pos >= 2"] - b1[k]) for k in ("pos 0", "pos 1")]
expect(f"S_0 = {100 * S[0]:+.2f}%")
expect(f"S_1 = {100 * S[1]:+.2f}%")
n_mean = {k: mean(a87[j][t] for j, t in g) for k, g in groups.items()}
expect(f"n87's mean activation there: pos 0 {n_mean['pos 0']:.3f}, pos 1 {n_mean['pos 1']:.3f}")

expect(f"。 {100 * mean(stop_on[j][t] for j, t in groups['pos 1']):.2f}% -> {100 * mean(stop_off[j][t] for j, t in groups['pos 1']):.2f}%")

stops = [(j, t, p) for j, t, p, _ in spots if texts[j][t] == "。"]
young, grown = [(j, t) for j, t, p in stops if 1 <= p <= 5], [(j, t) for j, t, p in stops if 6 <= p <= 20]
odds = [100 * mean(q[j][t] for j, t in g) for g in (young, grown) for q in (q_on, q_off)]
expect(f"。 steps: {len(young)} at pos 1-5, {len(grown)} at pos 6-20")
expect(f"pointer off (the test): odds at pos 1-5 {odds[0]:.2f}% -> {odds[1]:.2f}%, at pos 6-20 {odds[2]:.2f}% -> {odds[3]:.2f}%")
expect(f"share removed {100 * (1 - (odds[3] - odds[1]) / (odds[2] - odds[0])):+.2f}%")

# ---------- L0H0's link from the 。 back to the ~ ----------
near = [(j, t, p) for j, t, p in stops if 1 <= p <= 10]
before, after, looks = [], [], []
for lo in range(0, len(near), 1000):
    part = near[lo:lo + 1000]
    _, _, _, q = read(texts=[texts[j] for j, _, _ in part], cut=[(t, t - p) for _, t, p in part])
    after += [q[r][t] for r, (_, t, _) in enumerate(part)]
    before += [q_on[j][t] for j, t, _ in part]
    looks += LOOKS
pick = lambda v, a, b: 100 * mean(x for x, (_, _, p) in zip(v, near) if a <= p <= b)
gap = odds[2] - odds[0]
expect(f"L0H0 {pick(looks, 1, 5):.1f}%, L0H1")
expect(f"  cut in L0H0            {pick(before, 1, 5):.1f}% -> {pick(after, 1, 5):.1f}%, {100 * (pick(after, 1, 5) - pick(before, 1, 5)) / gap:.0f}% [")
for a, b in ((1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 7), (8, 10)):
    count = sum(a <= p <= b for _, _, p in near)
    expect(f"  pos {str(a) if a == b else f'{a}-{b}':<18s} {count:5d}          {pick(looks, a, b):5.1f}%          {pick(before, a, b):5.1f}%        {pick(after, a, b):5.1f}%")

# ---------- line starts ----------
for c, name in ((c, {"\n": "⏎", " ": "␣"}.get(c, c)) for c in BREAKS):
    g = [(j, t) for j, t, p in own if p >= 1 and texts[j][t - 1] == c and texts[j][t] not in BREAKS and texts[j][t] != "＊"]
    if g:
        expect(f"  {name:<24s} {len(g):7d}    {mean(a87[j][t] for j, t in g):.3f} [")
        expect(f"%       {mean(on[j][t] for j, t in g):.3f} [")
g = [(j, t) for j, t, p in own if p >= 1 and texts[j][t - 1] not in BREAKS + "＊" and texts[j][t] not in BREAKS + "＊"]
expect(f"  {'an ordinary character':<24s} {len(g):7d}    {mean(a87[j][t] for j, t in g):.3f} [")
behind = [(j, t) for j in range(1000) for t in range(1, 80) if texts[j][t - 1] in BREAKS]
expect(f"{100 * sum(a87[j][t] for j, t in behind) / sum(v for r in a87 for v in r):.1f}% of n87's total activation")

# ---------- the ~ swapped, on every opening ----------
marks = groups["pos 0"]
usage = {}
for w in texts:
    for c in w[:80]:
        if c not in BREAKS and c != "＊":
            usage[c] = usage.get(c, 0) + 1
chars, weight = list(usage), torch.tensor([float(v) for v in usage.values()])
dice = torch.Generator().manual_seed(7)
gap0, gap1 = b1["pos >= 2"] - b1["pos 0"], b1["pos >= 2"] - b1["pos 1"]
base = n_mean["pos 1"]
for name, pick in (("。", lambda k: ["。"] * k), ("an ordinary character", lambda k: [chars[i] for i in torch.multinomial(weight, k, True, generator=dice).tolist()])):
    first, second, n1 = [], [], []
    for lo in range(0, len(marks), 1000):
        part = marks[lo:lo + 1000]
        swapped = [texts[j][:t] + c + texts[j][t + 1:80] + "~" for (j, t), c in zip(part, pick(len(part)))]
        _, b, a, _ = read(texts=swapped)
        for r, (j, t) in enumerate(part):
            first.append(b[r][t])
            if t + 1 < 80 and texts[j][t + 1] != "~":
                second.append(b[r][t + 1])
                n1.append(a[r][t + 1])
    if name == "。":
        expect(f"  ~ -> 。: pos 0: budget {b1['pos 0']:.3f} -> {mean(first):.3f}, {100 * (mean(first) - b1['pos 0']) / gap0:.0f}% [")
        expect(f"pos 1: budget {b1['pos 1']:.3f} -> {mean(second):.3f}, {100 * (mean(second) - b1['pos 1']) / gap1:.0f}% [")
    else:
        print(f"info     ~ -> an ordinary character, other random draws: budget pos 0 {mean(first):.3f}, pos 1 {mean(second):.3f}")
    print(f"info     n87 at pos 1 with {name} in the slot, all {len(n1)} openings: {mean(n1):.3f}, ratio to ~ {mean(n1) / base:.3f}")

# ---------- two breaks in a row, all openings of the form 。~X, other random draws ----------
double = [(j, t) for j, t in groups["pos 1"] if t >= 2 and texts[j][t - 2] == "。"]
expect(f"openings with a 。 before the ~: {100 * len(double) / len(groups['pos 1']):.1f}%; n87 there {mean(a87[j][t] for j, t in double):.3f}")
for name, back in (("the 。", (2,)), ("the ~", (1,)), ("both", (2, 1))):
    got = []
    for lo in range(0, len(double), 1000):
        book = []
        for j, t in double[lo:lo + 1000]:
            w = list(texts[j])
            for b in back:
                w[t - b] = chars[int(torch.multinomial(weight, 1, generator=dice))]
            book.append("".join(w))
        a = read(texts=book)[2]
        got += [a[r][t] for r, (j, t) in enumerate(double[lo:lo + 1000])]
    print(f"info     n87 with an ordinary character instead of {name}, all {len(double)} openings: {mean(got):.3f}")

# ---------- her own writing with n87 off ----------
again, bq, _, _ = read(seeds=SEEDS, off=True)
expect(f"poems unchanged: {sum(a == b for a, b in zip(texts, again))} of 1000")
own_q = [(j, t, p) for j, t, p, o in places(again) if o]
cells = [mean(bq[j][t] for j, t, p in own_q if ok(p)) for ok in (lambda p: p == 0, lambda p: p == 1, lambda p: p >= 2)]
expect(f"copy budget, n87 off: pos 0 {cells[0]:.3f} [")
expect(f"pos 1 {cells[1]:.3f} [")
expect(f"pos >= 2 {cells[2]:.3f} [")
expect(f"{'~ per poem':<30s} {wrote / 1000:.3f} -> {sum(w[1:].count('~') for w in again) / 1000:.3f}")
two = [mean(len({w[i:i + 2] for i in range(80)}) / 80 for w in book) for book in (texts, again)]
expect(f"{'distinct bigrams':<30s} {two[0]:.3f} -> {two[1]:.3f}")
print("ALL OK" if not bad else f"{bad} MISSING")
print(f"{time.time() - START:.0f} s", file=sys.stderr)
sys.exit(bool(bad))
