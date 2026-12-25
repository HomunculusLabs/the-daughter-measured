"""Recount D38's main results without analyze.py or dial.py. Reads only.

Third route to the dial: stock generate(), whose forward is the stock forward with (1 - dial) of the copied part taken
back out and the rest scaled up to 1. Each text is then looked up on the sheets, which says whose mark is whose.
"""
import gzip
import json
import math
import os
import random
import re
import sys

sys.dont_write_bytecode = True
RUN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(RUN)))
from tools.common import load, poem  # noqa: E402

import torch  # noqa: E402

torch.set_grad_enabled(False)
FIVE = (0, 0.25, 0.5, 0.75, 1)
m, bad, dial = load(threads=1), [], [1.0]
stock = m.forward


def shares(ids):
    """vocabulary part, copied part (both [batch, time, 384]) at full strength"""
    c, T = {}, ids.shape[1]
    p = stock(ids, c).exp()
    copied = torch.zeros_like(p).scatter_add_(2, ids[:, None, :].expand(-1, T, -1), c["copy"])
    return p - copied, copied


def forward(ids, cache=None):
    own, copied = shares(ids)
    p = (own + dial[0] * copied).clamp_min(0)
    return (p / p.sum(-1, keepdim=True)).log()


m.forward = forward


def write(d, seed):
    dial[0] = d
    return poem(m, seed)


def read(name):
    with open(os.path.join(RUN, name), encoding="utf8") as f:
        return f.read()


out = read("output.txt")


def section(start):
    return out.split(start, 1)[1].split("\n====", 2)[1]


def check(label, mine, printed):
    ok = mine == printed
    print(f"{'OK  ' if ok else 'FAIL'} {label}: recount {mine}, output.txt {printed}")
    if not ok:
        bad.append(label)


def rank(v):
    s = sorted(v)
    first = {x: s.index(x) for x in set(s)}
    return [first[x] + (s.count(x) + 1) / 2 for x in v]


def corr(a, b):
    a, b = rank(a), rank(b)
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))


# ---------- the sheets ----------
def stanza(text):
    return [s for s in (x.strip(" \n") for x in text[1:].split("~")[:-1]) if 10 <= len(s) <= 30][-1]


def sheet(k, seeds, cut):
    number = {}
    for line in read(f"sheet{k}.txt").splitlines():
        if not line.startswith("=="):
            n, text = re.match(r"(\d+)  (.*)", line).groups()
            number[text] = int(n)
    mark = {int(x.split()[0]): x.split()[1:3] for x in read(f"ratings{k}.txt").splitlines()}
    guess = "".join(x.split()[1] for x in read(f"guess{k}.txt").splitlines())
    table = [[number[cut(write(d, s)).replace("\n", "⏎")] for d in FIVE] for s in seeds]
    marks = [[int(mark[n][0]) for n in row] for row in table]
    part = section(f"P3 — the reader. Sheet {k}")
    for i, d in enumerate(FIVE):
        col = [row[i] for row in marks]
        got = re.search(rf"\n  {d:g} +[\d.]+ \((\d+) of (\d+)\) \[.*?\] +(\d+) +(\d+) +([\d.]+) \[.*?\] +s (\d+), r (\d+), h (\d+)", part).groups()
        # reasons are counted per item, so a text shared by two settings counts for both
        why = [mark[row[i]][1] for row in table]
        check(f"sheet {k} at {d:g}: marks 2, all, 1, 0, mean, reasons s r h",
              [str(col.count(2)), str(len(col)), str(col.count(1)), str(col.count(0)), f"{sum(col) / len(col):.3f}"] + [str(why.count(x)) for x in "srh"], list(got))
    mean = [sum(row[i] for row in marks) / len(marks) for i in range(5)]
    trend = -0.8 * mean[0] - 0.4 * mean[1] + 0.4 * mean[3] + 0.8 * mean[4]
    check(f"sheet {k} trend", f"{trend:+.3f}", re.search(r"whole dial: mean mark ([-+][\d.]+)", part).group(1))
    mid = sum(mean[1:4]) / 3
    check(f"sheet {k} middle minus 0, minus 1", [f"{mid - mean[0]:+.3f}", f"{mid - mean[4]:+.3f}"],
          list(re.search(r"settings minus 0: ([-+][\d.]+) .*?minus 1: ([-+][\d.]+)", part).groups()))
    # the trend's interval by the usual formula instead of resampling
    per = [-0.8 * r[0] - 0.4 * r[1] + 0.4 * r[3] + 0.8 * r[4] for r in marks]
    se = math.sqrt(sum((x - trend) ** 2 for x in per) / (len(per) - 1) / len(per))
    lo, hi = map(float, re.search(r"whole dial: mean mark [-+][\d.]+ \[([-+][\d.]+), ([-+][\d.]+)\]", part).groups())
    check(f"sheet {k} trend interval within 0.02 of trend +- 1.96 standard errors ({trend - 1.96 * se:+.3f}, {trend + 1.96 * se:+.3f}; printed {lo:+.3f}, {hi:+.3f})",
          abs(lo - trend + 1.96 * se) < 0.02 and abs(hi - trend - 1.96 * se) < 0.02, True)
    g = [int(guess[n - 1]) for row in table for n in row]
    truth = [i for _ in table for i in range(5)]
    part = section("S6 — how blind was I?").split(f"sheet {k}:", 1)[1]
    check(f"sheet {k} guesses: exact, rank correlation", [str(sum(a == b for a, b in zip(g, truth))), f"{corr(g, truth):+.3f}"],
          [re.search(r"guessed [\d.]+ \((\d+) of", part).group(1), re.search(r"my guess ([-+][\d.]+)", part).group(1)])


sheet(1, range(390001, 390081), lambda t: t)
seeds2 = sorted({int(s) for s in re.findall(r"^#\d+ (39\d{4}) at ", out.split("SHEET 2 UNBLINDED", 1)[1].split("ADDED AFTER UNBLINDING", 1)[0], re.M)})
check("seeds on sheet 2", len(seeds2), 100)
sheet(2, seeds2, stanza)

# ---------- sheet 3, added after unblinding: seeds found again from 392001 on, not taken from output.txt ----------
seeds3, s = [], 392001
while len(seeds3) < 120:
    try:
        row = [stanza(write(d, s)) for d in (0, 0.25, 0.5)]
        seeds3.append((s, row))
    except IndexError:  # no closed stanza of 10 to 30 characters at one of the three settings
        pass
    s += 1
number = {}
for line in read("sheet3.txt").splitlines():
    if not line.startswith("=="):
        n, text = re.match(r"(\d+)  (.*)", line).groups()
        number[text] = int(n)
mark = {int(x.split()[0]): int(x.split()[1]) for x in read("ratings3.txt").splitlines()}
rows = [[mark[number[t.replace("\n", "⏎")]] for t in row] for _, row in seeds3]
part = section("E1 — a step for the reader")
for i, d in enumerate((0, 0.25, 0.5)):
    col = [r[i] for r in rows]
    got = re.search(rf"\n  {d:g} +reads well [\d.]+ \((\d+) of 120\) \[.*?\], almost (\d+), broken (\d+), mean mark ([\d.]+)", part).groups()
    check(f"sheet 3 at {d:g}: marks 2, 1, 0, mean", [str(col.count(2)), str(col.count(1)), str(col.count(0)), f"{sum(col) / 120:.3f}"], list(got))
gap = [r[1] - r[2] for r in rows]
mid = sum(gap) / 120
half = 1.96 * math.sqrt(sum((x - mid) ** 2 for x in gap) / 119 / 120)
got = re.search(r"0\.25 minus 0\.5: mean mark ([-+][\d.]+) \[([-+][\d.]+), ([-+][\d.]+)\]", part).groups()
check("sheet 3, 0.25 minus 0.5", f"{mid:+.3f}", got[0])
check(f"sheet 3 interval within 0.02 of formula ({mid - half:+.3f}, {mid + half:+.3f}; printed {got[1]}, {got[2]})",
      abs(float(got[1]) - mid + half) < 0.02 and abs(float(got[2]) - mid - half) < 0.02, True)

# ---------- the counts, from the poems on disk ----------
with gzip.open(os.path.join(RUN, "poems.json.gz"), "rt", encoding="utf8") as f:
    disk = json.load(f)
arms = [[r[0] for k in sorted(k for k in disk if k.startswith("corpus ")) for r in disk[k][a]] for a in (0, 2, 4, 6, 8)]
rng = random.Random(5)
sample = [(a, rng.randrange(len(arms[0]))) for a in (0, 1, 2, 3, 4) for _ in range(12)]
check("60 corpus poems written again by the third route", sum(write(FIVE[a], 380001 + i) == arms[a][i] for a, i in sample), 60)


def closed_lines(text):
    """[stanza][closed lines]"""
    got = []
    for i, s in enumerate(text[1:].split("~")):
        pieces = re.split(r"[。，？！ \n]", s)
        if i == text.count("~") - 1:
            pieces = pieces[:-1]  # what the counter cut off
        got.append([p for p in pieces if p])
    return got


def closing(texts):
    hit = n = 0
    for t in texts:
        for i in range(1, 80):
            if t[i] == "。" and i - t.rfind("~", 0, i) >= 41:
                n, hit = n + 1, hit + (t[i + 1] == "~")
    return hit / n


def refrain(t):
    st = [set(x for x in s if len(x) >= 3) for s in closed_lines(t)]
    return any(a & b for i, a in enumerate(st) for b in st[i + 1:])


def loop(t):
    return any(s.count(x) >= 3 for s in closed_lines(t) for x in s)


def avg(f):
    return lambda texts: sum(map(f, texts)) / len(texts)


part = section("THE DIAL, COUNTED")
for name, f in (("distinct bigrams", avg(lambda t: len(set(zip(t, t[1:]))) / 80)), ("愛你", avg(lambda t: t.count("愛你"))),
                ("never closes", avg(lambda t: t.count("~") == 1)), ("closing 41-79", closing), ("refrain", avg(refrain)), ("loop", avg(loop)),
                ("refrain, no loop", avg(lambda t: refrain(t) and not loop(t)))):
    row = re.search(rf"\n  {name} +((?:[\d.]+ *){{9}})\n", part).group(1).split()
    mine = [f(t) for t in arms]
    check(f"{name} at the five settings", [f"{x:.4f}" for x in mine], row[::2])
    if name in ("distinct bigrams", "closing 41-79", "愛你", "never closes"):
        where = section("P2 — what compounds") if name == "never closes" else section("P1 — straight lines?")
        r = [(x - mine[0]) / (mine[4] - mine[0]) for x in mine]
        printed = re.search(rf"\n  {name}: from .*\n.*?at 0\.25: (-?[\d.]+) .*?at 0\.5: (-?[\d.]+) .*?at 0\.75: (-?[\d.]+) .*\n.*?average bend ([-+][\d.]+)", where).groups()
        check(f"{name}: r at the middle settings, average bend", [f"{x:.3f}" for x in r[1:4]] + [f"{sum(r[1:4]) / 3 - 0.5:+.3f}"], list(printed))

# one interval by the usual formula instead of resampling: r(0.5) of distinct bigrams
d = [[len(set(zip(t, t[1:]))) / 80 for t in arms[a]] for a in (0, 2, 4)]
change = sum(d[2]) / len(d[2]) - sum(d[0]) / len(d[0])
r = (sum(d[1]) / len(d[1]) - sum(d[0]) / len(d[0])) / change
e = [y - x - r * (z - x) for x, y, z in zip(*d)]
half = 1.96 * math.sqrt(sum(v * v for v in e) / (len(e) - 1) / len(e)) / abs(change)
lo, hi = map(float, re.search(r"\n  distinct bigrams: from .*\n.*?at 0\.5: [\d.]+ \[([\d.]+), ([\d.]+)\]", section("P1 — straight lines?")).groups())
check(f"distinct bigrams, half width of the interval of r(0.5): formula {half:.4f}, printed {(hi - lo) / 2:.4f}, within 10%", abs((hi - lo) / 2 / half - 1) < 0.1, True)

# ---------- S2: one page read at several settings, step by step ----------
part = section("S2 — why straight, or why not")
table = {name: re.findall(r"\n    (0|0\.25|0\.5|0\.75|1)  +((?:[\d.]+ *){5})(?=\n)", block)
         for name, block in zip(("repeat", "close"), re.split(r"\n\n  odds", part)[1:3])}
tilde, stop = m.id["~"], m.id["。"]
for a, page in ((0, "0"), (4, "1")):
    texts = arms[a][:1000]
    repeat, close, late = {d: 0.0 for d in (0, 0.5, 1)}, {d: 0.0 for d in (0, 0.5, 1)}, 0
    for i in range(0, 1000, 50):
        ids = torch.tensor([m.encode(t) for t in texts[i:i + 50]])
        own, copied = shares(ids[:, :-1])
        rows, lasts = [], []
        for b, r in enumerate(ids.tolist()):
            after, last = {}, 0
            for t in range(80):
                last = t if r[t] == tilde else last
                rows += [(b, t, v) for v in after.get(r[t], ())]
                if r[t] == stop and t - last >= 41:
                    lasts.append((b, t))
                after.setdefault(r[t], set()).add(r[t + 1])
        late += len(lasts)
        for d in repeat:
            q = (own + d * copied).clamp_min(0)
            q[..., 1] = 0
            q = (q / q.max(-1, keepdim=True).values) ** (1 / 0.85)
            q /= q.sum(-1, keepdim=True)
            repeat[d] += float(q[tuple(map(list, zip(*rows)))].sum())
            close[d] += float(sum(q[b, t, tilde] for b, t in lasts))
    for name, mine in (("repeat", [repeat[d] / 80000 for d in repeat]), ("close", [close[d] / late for d in close])):
        printed = dict(table[name])[page].split()
        check(f"page written at {page}, {name} odds read at 0, 0.5, 1", [f"{x:.4f}" for x in mine], printed[::2])

print("CROSSCHECK:", "FAIL " + "; ".join(bad) if bad else "PASS")
sys.exit(bool(bad))
