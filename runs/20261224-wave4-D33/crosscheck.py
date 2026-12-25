"""Recount D33's main results without analyze.py and without D24's helpers. Reads only.

- The mute is done a third way: the pointer's scores are set to minus infinity on the rows where she stands on a 。
  (or on the other rows, or on all of them), so the softmax leaves the copy branch nothing there. Stock generate().
- The tables are recounted from the texts in poems.json.gz with plain string code.
- The arms of the three sheets are recovered by looking each text up among the poems, not from the shuffle seeds.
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
RUN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(RUN)))
from tools.common import load, poem  # noqa: E402

import torch  # noqa: E402

ARMS, bad = ("ON", "DOT", "REST", "OFF"), []


def read(name):
    with open(os.path.join(RUN, name), encoding="utf8") as f:
        return f.read()


out = read("output.txt")
with gzip.open(os.path.join(RUN, "poems.json.gz"), "rt", encoding="utf8") as f:
    store = json.load(f)
T = {a: [r[0] for r in store[f"{a} 3300001..3305000"]] for a in ARMS}


def check(label, mine, printed):
    ok = mine == printed
    print(f"{'OK  ' if ok else 'FAIL'} {label}: recount {mine}, output.txt {printed}")
    if not ok:
        bad.append(label)


def line(start, after=""):
    """the first line of output.txt that starts like this, after a heading"""
    return re.search(rf"^ *{start}.*$", out[out.index(after):], re.M).group(0)


# ---------- the poems, by a third route ----------
m = load(threads=1)
stock_forward, stock_scores, state = m.forward, m._scores, {}


def scores(x, name, index):
    s = stock_scores(x, name, index)
    if name != "pointer":
        return s
    stop = torch.tensor([[m.vocab[i] == "。" for i in row] for row in state["ids"].tolist()])
    cut = {"ON": stop & ~stop, "DOT": stop, "REST": ~stop, "OFF": stop | ~stop}[state["arm"]]
    return s.masked_fill(cut[:, :, None], -torch.inf)


def forward(ids, cache=None):
    state["ids"] = ids
    return stock_forward(ids, cache)


m.forward, m._scores = forward, scores
for arm in ARMS:
    state["arm"] = arm
    n = 40
    same = sum(poem(m, 3_300_001 + i) == T[arm][i] for i in range(n))
    check(f"poems of {arm} written again by the third route", same, n)
del m.forward, m._scores


# ---------- closure ----------
def closes(text):
    """(characters since the last ~, is a ~ next) for every 。"""
    return [(i - text.rindex("~", 0, i), text[i + 1] == "~") for i, c in enumerate(text[:80]) if c == "。"]


per_seed = {a: [closes(t) for t in T[a]] for a in ARMS}
for label, lo, hi in (("1-5", 1, 5), ("6-10", 6, 10), ("11-20", 11, 20), ("21-40", 21, 40), ("41-79", 41, 79), ("all 。", 1, 79)):
    mine = []
    for a in ARMS:
        v = [hit for x in per_seed[a] for d, hit in x if lo <= d <= hi]
        mine += [f"{100 * sum(v) / len(v):.1f}", str(len(v))]
    row = line(label, "P1 — ")
    check(f"closing {label}: % and n for {' '.join(ARMS)}", mine, [x for p in re.findall(r"([\d.]+)% \(n= *(\d+)\)", row)[:4] for x in p])

rng, N = random.Random(33), 5000
long = {a: [(sum(h for d, h in x if d >= 41), sum(d >= 41 for d, _ in x)) for x in per_seed[a]] for a in ("ON", "DOT", "OFF")}
draw = []
for _ in range(600):
    idx = [int(rng.random() * N) for _ in range(N)]
    r = {a: sum(long[a][i][0] for i in idx) / sum(long[a][i][1] for i in idx) for a in long}
    draw.append((r["DOT"] - r["ON"]) / (r["OFF"] - r["ON"]))
draw.sort()
p1 = [float(x) for x in re.search(r"P1 ratio: ([\d.]+) \[([\d.]+), ([\d.]+)\]", out).groups()]
r = {a: sum(k for k, _ in long[a]) / sum(n for _, n in long[a]) for a in long}
check("P1 ratio", f"{(r['DOT'] - r['ON']) / (r['OFF'] - r['ON']):.2f}", f"{p1[0]:.2f}")
print(f"     interval by a separate bootstrap [{draw[15]:.2f}, {draw[-16]:.2f}], printed [{p1[1]:.2f}, {p1[2]:.2f}]")
check("P1 interval ends within 0.04", abs(draw[15] - p1[1]) < 0.04 and abs(draw[-16] - p1[2]) < 0.04, True)

first = {a: [t.find("~", 1) for t in T[a]] for a in ARMS}
check("first stanza closed within 40", [f"{100 * sum(0 < x <= 41 for x in first[a]) / N:.1f}" for a in ARMS],
      re.findall(r"([\d.]+)%", line("40 characters", "P1 — "))[:4])
check("poems that never write another ~", [str(sum(x < 0 for x in first[a])) for a in ARMS],
      re.findall(r"(?:ON|DOT|REST|OFF) (\d+)", line("poems that never write", "P1 — ")))


# ---------- repetition and line ends ----------
def lines(t):
    return re.findall(r"([^~。，？！ \n]+)(?=[~。，？！ \n])", t)


def table(name, f, digits=3):
    row = line(name, "S1 — repetition")
    check(name, [f"{sum(map(f, T[a])) / N:.{digits}f}" for a in ARMS], re.findall(r"[\d.]+", row[len(name) + 2:])[:4])


late = {a: [h for x in per_seed[a] for d, h in x if d >= 41] for a in ARMS}
effects = {"closing at 41-79": {a: sum(v) / len(v) for a, v in late.items()}}
for name, f in (("distinct bigrams", lambda t: len({t[i:i + 2] for i in range(80)}) / 80),
                ("repeated lines", lambda t: 1 - len(set(lines(t))) / len(lines(t)) if lines(t) else 0),
                ("repeated openings", lambda t: 1 - len({x[0] for x in lines(t)}) / len(lines(t)) if lines(t) else 0)):
    table(name, f)
    effects[name] = {a: sum(map(f, T[a])) / N for a in ARMS}
for name, v in effects.items():
    split = [(v["DOT"] - v["ON"] + v["OFF"] - v["REST"]) / 2, (v["REST"] - v["ON"] + v["OFF"] - v["DOT"]) / 2]
    check(f"effect of muting on a 。 and elsewhere, {name}", [f"{x:+.3f}" for x in split],
          re.findall(r"([+-][\d.]+) \[", line(name, "S1 — repetition"))[1:3])
for label, lo in (("all ？", 1), ("21-79", 21)):
    mine = []
    for a in ARMS:
        v = [t[i + 1] == "~" for t in T[a] for i, c in enumerate(t[:80]) if c == "？" and i - t.rindex("~", 0, i) >= lo]
        mine += [f"{100 * sum(v) / len(v):.1f}", str(len(v))]
    check(f"closing after a ？, {label}: % and n", mine,
          [x for p in re.findall(r"(?:ON|DOT|REST|OFF) ([\d.]+) \[[^]]*\] \(n=(\d+)\)", line(label, "S2 — ")) for x in p])
table("愛你", lambda t: len(t.split("愛你")) - 1)
table("~ per poem", lambda t: t.count("~") - 1)
check("mean line length", [f"{sum(len(x) for t in T[a] for x in lines(t)) / sum(len(lines(t)) for t in T[a]):.3f}" for a in ARMS],
      re.findall(r"[\d.]+", line("mean line length", "S1 — repetition"))[:4])
block, kinds = out[out.index("what follows a 。"):], {}
for a in ARMS:
    after = Counter(t[i + 1] for t in T[a] for i in range(80) if t[i] == "。")
    n = sum(after.values())
    mine = [after["~"], after["\n"], after[" "], n - sum(after[c] for c in "~\n 。，？！"), sum(after[c] for c in "。，？！")]
    kinds[a] = [k / n for k in mine]
    check(f"what follows a 。, {a}", [f"{100 * k / n:.1f}" for k in mine], re.findall(r"([\d.]+) \[", re.search(rf"^    {a} +\(n=.*$", block, re.M).group(0)))
check("share that lands elsewhere after a 。, DOT/ON and DOT/OFF",
      [f"{50 * sum(abs(x - y) for x, y in zip(kinds['DOT'], kinds[b])):.1f}" for b in ("ON", "OFF")],
      re.findall(r"against \w+ ([\d.]+)%", line("share that lands elsewhere", "what follows a 。"))[:2])
love = {}
for a in ARMS:
    before = Counter(t[i] for t in T[a] for i in range(80) if t[i + 1] == "~")
    word = sum(k for c, k in before.items() if c not in "~\n 。，？！")
    check(f"share of ~ straight after a word, {a}", f"{100 * word / sum(before.values()):.1f}", re.findall(r"([\d.]+) \[[^]]*\]%", line(a + " ", "E3 — what stands"))[0])
    own = [t[i + 1] == "~" for t in T[a] for i in range(80) if t[i] == "。" and t[max(0, i - 2):i] == "愛你"]
    every = sum(t[:80].count("。") for t in T[a])
    check(f"愛你。 among all 。 and closing after it, {a}", [f"{100 * len(own) / every:.1f}", f"{100 * sum(own) / len(own):.1f}"],
          re.findall(r"([\d.]+) \[[^]]*\]%", line(f"all 。 +{a} ", "E1 — what is still"))[:2])
    hits = sum(h for x in per_seed[a] for _, h in x)
    love[a] = (len(own) / every, sum(own) / len(own), (hits - sum(own)) / (every - len(own)), hits / every)
(p, r1, r0, r), (q, s1, s0, s) = love["DOT"], love["OFF"]
check("part of the gap to OFF over all 。 that the share of 愛你。 explains", f"{(p - q) * (r1 - r0 + s1 - s0) / 2 / (r - s):.2f}",
      re.search(r"explains ([\d.]+)", line("all 。 +DOT minus OFF", "E1 — what is still")).group(1))

# ---------- the pointer where she writes a 。 ----------
stop = m.id["。"]
for a in ("ON", "DOT"):
    top = copied = n = 0
    for i in range(0, N, 50):
        ids = torch.tensor([m.encode(t) for t in T[a][i:i + 50]])
        cache = {}
        lp = m.forward(ids[:, :80], cache)
        for b, t in ((ids[:, 21:81] == stop).nonzero()).tolist():
            t, row = t + 20, ids[b]
            n += 1
            if a == "DOT" and row[t] == stop:
                continue
            c = cache["copy"][b, t, :t + 1]
            top += int(row[int(c.argmax())] == stop)
            copied += float(c[row[:t + 1] == stop].sum() / lp[b, t, stop].exp())
    row = re.findall(r"[\d.]+", line(a + " ", "P2 — do line ends"))
    check(f"steps that write a 。, top target, copied share, {a}", [str(n), f"{top / n:.3f}", f"{copied / n:.3f}"], [row[0], row[1], row[4]])


# ---------- the sheets ----------
def rows(name):
    return {int(x.split()[0]): x.split()[1:] for x in read(name).splitlines() if x.strip()}


def shown(t):
    return t.replace("\n", "⏎")


def stanza(t):
    fit = [s for s in (x.strip(" \n") for x in t[1:].split("~")[:-1]) if 10 <= len(s) <= 30]
    return fit[-1] if fit else None


def find(key_part, f):
    """text on the sheet -> arm, from the poems written for that sheet"""
    got = {}
    for key, v in store.items():
        arm, seeds = key.split()
        if any(seeds.startswith(k) for k in key_part):
            for r in v:
                if f(r[0]):
                    got.setdefault(shown(f(r[0])), set()).add(arm)
    return got


def tally(sheet, ratings, guesses, where, head):
    rated, guessed, won, marks, right = rows(ratings), rows(guesses), Counter(), {}, Counter()
    for block in read(sheet).split("\n\n"):
        if not block.strip():
            continue
        h, x, y = block.strip("\n").split("\n")
        n, two = int(h[1:]), {x[:2]: x[4:], y[:2]: y[4:]}
        arm = {tag: where[t] for tag, t in two.items()}
        assert all(len(v) == 1 for v in arm.values()), "a text belongs to two arms"
        arm = {tag: next(iter(v)) for tag, v in arm.items()}
        kind = next(v for v in arm.values() if v != "DOT")
        assert sorted(arm.values()) == sorted(["DOT", kind])
        tag, *ms, _ = rated[n]
        won[kind, arm[tag]] += 1
        for t, k in zip(two, ms):
            marks.setdefault((kind, arm[t]), Counter())[int(k)] += 1
        right[kind] += arm[guessed[n][0]] == "DOT"
    part = out[out.index(head):]
    for k in ("ON", "OFF"):
        check(f"{sheet}, DOT/{k}: DOT won, {k} won", [won[k, "DOT"], won[k, k]],
              [int(x) for x in re.search(rf"DOT against {k}, \d+ pairs: DOT preferred (\d+), {k} preferred (\d+)", part).groups()])
        check(f"{sheet}, DOT/{k}: DOT picked out", right[k], int(re.search(rf"DOT against {k}: DOT picked out [\d.]+ \((\d+) of", part).group(1)))
        for label, a in ((f"DOT, against {k}", "DOT"), (k, k)):
            check(f"{sheet}, marks 2 1 0, {label}", [marks[k, a][i] for i in (2, 1, 0)],
                  [int(x) for x in re.search(rf"^  {label} +reads well [\d.]+ \((\d+) of \d+\) \[.*?\], almost (\d+), broken (\d+)", part, re.M).groups()])
    k, n = won["OFF", "DOT"], won["OFF", "DOT"] + won["OFF", "OFF"]
    p = min(1, 2 * sum(math.comb(n, i) for i in range(max(k, n - k), n + 1)) / 2 ** n)
    check(f"{sheet}, exact p for DOT/OFF", f"{p:.4f}", re.findall(r"exact two-sided p ([\d.]+)", part[part.index("DOT against OFF,"):])[0])


tally("sheet1.txt", "ratings1.txt", "guess1.txt", find(("3390", "3391"), lambda t: t), "P3 — the blind read")
tally("sheet3.txt", "ratings3.txt", "guess3.txt", find(("3397", "3398", "3399"), stanza), "E2 — one stanza against one stanza")


def ending(t):
    for s in reversed(t[1:].split("~")[:-1]):
        parts = re.findall(r"[^。，？！ \n]+[。，？！ \n]*", s)
        if len(parts) > 1:
            return (parts[-2] + parts[-1]).strip(" \n")
    return None


text2 = dict(x.split(" ", 1) for x in read("sheet2.txt").splitlines() if x.strip())
mark2 = {text2[str(n)]: int(v[0]) for n, v in rows("ratings2.txt").items()}
for arm, start in (("ON", 3392001), ("DOT", 3394001), ("OFF", 3396001)):
    got = []
    while len(got) < 60:
        got += [shown(e) for e in (ending(r[0]) for r in store[f"{arm} {start}..{start + 99}"]) if e]
        start += 100
    c = Counter(mark2[e] for e in got[:60])
    check(f"stanza endings, marks 2 1 0, {arm}", [c[i] for i in (2, 1, 0)],
          [int(x) for x in re.search(rf"^  {arm} +it ends [\d.]+ \((\d+) of 60\) \[.*?\], calls for more (\d+), breaks off (\d+)", out, re.M).groups()])

print("CROSSCHECK:", "FAIL " + "; ".join(bad) if bad else "PASS")
sys.exit(bool(bad))
