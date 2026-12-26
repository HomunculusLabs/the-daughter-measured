"""Crosscheck of the exploratory part of D42 (E1-E8). Shares no code with analyze.py: its own reader, plain counting, the
designers' tags from D15's sheet.tsv instead of the weights, the stock forward() on cut-off texts instead of batches.

    nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python crosscheck2.py | tee crosscheck2.txt
"""
import gzip
import json
import os
import random
import re
import sys
from collections import Counter

sys.dont_write_bytecode = True
RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN))
OUT = open(os.path.join(RUN, "output.txt"), encoding="utf8").read().split("EXPLORATORY — added after the verdict", 1)[1]
rnd, bad = random.Random(7), 0


def part(a, b):
    return OUT.split(a, 1)[1].split(b, 1)[0]


E1, E2, E3, E4 = part("E1. ", "E2. "), part("E2. ", "E3. "), part("E3. ", "E4. "), part("E4. ", "E5. ")
E6, E7, E8 = part("E6. ", "E7. "), part("E7. ", "G1 "), part("E8. ", "G1 ")


def nums(text, line, pick=None):
    """the numbers on the first line that contains `line`, intervals left out"""
    row = next(x for x in text.splitlines() if line in x)
    row = re.sub(r"\[[^\]]*\]", " ", row.split(line, 1)[1])
    v = [float(x) for x in re.findall(r"[-+]?\d+(?:\.\d+)?", row)]
    return v if pick is None else v[pick]


def check(what, mine, theirs, tol):
    global bad
    ok = abs(mine - theirs) <= tol + 1e-9
    bad += not ok
    print(f"{'agree' if ok else 'DIFFER'}  {what}: {mine:.3f} here, {theirs:g} in output.txt" + (f" (allowed {tol:g})" if tol > 0.051 else ""))


def read(name):
    """list of poems; a poem is a list of stanzas; a stanza a list of (line, how it ends, place of its first character)"""
    out = []
    for raw in gzip.open(os.path.join(RUN, f"poems-{name}.jsonl.gz"), "rt", encoding="utf8"):
        text, poem, stanza, line, where = json.loads(raw), [], [], "", 0
        for n, c in enumerate(text[1:] + "$", 1):
            if c in "。，？！\n~$":
                if line:
                    stanza.append((line, c, where))
                line = ""
                if c in "~$":
                    if stanza:
                        poem.append(stanza)
                    stanza = []
            elif c != " ":
                where = where if line else n
                line += c
        out.append((text, poem))
    return out


zone = lambda n: (n > 27) + (n > 54)  # noqa: E731
YOU_ME = "我吾你妳汝君她他"
tags = {}
trained = Counter()
for ln in open(os.path.join(LANE, "runs", "20261224-wave2-D15", "sheet.tsv"), encoding="utf8"):
    if not ln.startswith("#"):
        f = ln.rstrip("\n").split("\t")
        tags[f[0]] = {int(x) for x in f[2].split(",") if x}
        if f[0] not in "~＊。，？！⏎␣":
            trained[f[0]] = int(f[1]) - 1
IMAGE = {c for c, t in tags.items() if t & {32, 33, 34, 35, 36, 37, 38, 92}}
NAMES = set("聲影梨枝衣紙歌答返月暖樂等盈聽玉點藍候花")

on, off, new, newoff = (read(x) for x in ("on", "off", "fresh-on", "fresh-off"))


def openings(poems, group):
    """share of stanza openings in the group, share of other line openings at the same thirds of the poem"""
    first, other, n1, n2 = Counter(), Counter(), Counter(), Counter()
    for _, p in poems:
        for st in p:
            for j, (line, _, at) in enumerate(st):
                z = zone(at)
                if j:
                    n2[z] += 1
                    other[z] += line[0] in group
                else:
                    n1[z] += 1
                    first[z] += line[0] in group
    N = sum(n1.values())
    return 100 * sum(first.values()) / N, 100 * sum(n1[z] / N * other[z] / n2[z] for z in n1)


def turns(poems, group):
    """image then person and person then image, from line 1 to 2 and further down"""
    c = Counter()
    for _, p in poems:
        for st in p:
            for j in range(len(st) - 1):
                (a, _, _), (b, e, _) = st[j], st[j + 1]
                if e == "$":
                    continue
                k = [("i" if set(x) & group else "") + ("p" if set(x) & set(YOU_ME) else "") for x in (a, b)]
                c[(j == 0, *k)] += 1
    return [c[t, x, y] for t in (True, False) for x, y in (("i", "p"), ("p", "i"))]


print("E4 and E8, stanza openings on the fresh poems")
for poems, lab in ((new, "with the pointer"), (newoff, "without the pointer")):
    got, want = openings(poems, IMAGE), nums(E4, lab + ": a stanza opens on an image character")
    check(f"{lab}, image opens a stanza, %", got[0], want[0], 0.051)
    check("   opens another line, %", got[1], want[1], 0.051)
    check("   times", got[0] / got[1], want[2], 0.0051)
    row = E4.split(lab + ":", 1)[1]
    t, w = turns(poems, IMAGE), nums(row, "from line 1 to line 2: ")
    for x, y, what in zip((t[0], t[1], t[0] / t[1], t[2], t[3], t[2] / t[3]), w, ("image then person", "person then image", "ratio", "further down", "further down, the other way", "ratio")):
        check(f"   {what}", x, y, 0.0051)
    check("   first over later", t[0] / t[1] / (t[2] / t[3]), w[6], 0.0051)
    tot, im, pe = [0] * 4, [0] * 4, [0] * 4
    for _, p in poems:
        for st in p:
            if len(st) >= 4 and st[3][1] != "$":
                for j in range(4):
                    tot[j] += len(st[j][0])
                    im[j] += sum(c in IMAGE for c in st[j][0])
                    pe[j] += sum(c in YOU_ME for c in st[j][0])
    line = next(x for x in row.splitlines() if "stanzas of 4+ complete lines" in x)
    w = [float(x) for x in re.findall(r"([\d.]+)% \[", line)]
    for j in range(4):
        check(f"   line {j + 1}: image characters, %", 100 * im[j] / tot[j], w[j], 0.051)
        check(f"   line {j + 1}: 我 你 她, %", 100 * pe[j] / tot[j], w[4 + j], 0.051)
    row = E8.split(lab + ":", 1)[1]
    everything = Counter(c for t, _ in poems for c in t[1:] if c not in "~。，？！\n ")
    for group, key in ((IMAGE - NAMES, "images, nobody's name: "), (NAMES - IMAGE, "names, no image: "), (NAMES & IMAGE, "both (月 花 梨 枝): "), (set(YOU_ME), "persons (我 你 她 ...): ")):
        got, w = openings(poems, group), nums(row, key)
        check(f"{lab}, {key}opens a stanza, %", got[0], w[0], 0.051)
        check("   other lines, %", got[1], w[1], 0.051)
        check("   of all her characters, %", 100 * sum(everything[c] for c in group) / sum(everything.values()), w[3], 0.051)
        check("   of her training text, %", 100 * sum(trained[c] for c in group) / sum(trained.values()), w[4], 0.051)
    t, w = turns(poems, IMAGE - NAMES), nums(row, "order, images that are nobody's name: line 1 to 2, ")
    check("   order, first two lines", t[0] / t[1], w[2], 0.0051)
    check("   order, further down", t[2] / t[3], w[5], 0.0051)
    form = re.compile(r"(?:知音|([" + "".join(NAMES) + r"])(?:\1|兒)?)")
    a, b, n, k, top = 0, 0, 0, 0, Counter()
    for _, p in poems:
        for st in p:
            for j, (line, e, _) in enumerate(st):
                if e == "$":
                    continue
                hit = bool(form.fullmatch(line))
                if j:
                    b, k = b + hit, k + 1
                else:
                    a, n = a + hit, n + 1
                    top[line] += hit
    w = nums(row, "lines that are nothing but a name: ")
    check("   first lines that are only a name, %", 100 * a / n, w[0], 0.051)
    check("   other lines, %", 100 * b / k, w[1], 0.051)
    txt = row.split("most common as first line: ", 1)[1].splitlines()[0]
    for x in txt.split("  ")[:6]:
        check(f"   first line {x.split()[0]}", top[x.split()[0]], int(x.split()[1]), 0)

print("\nE2, lines and questions")
for poems, lab in ((on, " ON\n"), (off, " OFF\n")):
    row = E2.split(lab, 1)[1]
    n, o, e, s, fr, ask, asked = 0, 0, 0, 0, 0, 0, 0
    for _, p in poems:
        flat = [(x, j) for st in p for j, x in enumerate(st)]
        for ((a, _, _), _), ((b, z, _), j) in zip(flat, flat[1:]):
            if z == "$":
                continue
            q, r = (x[-1] in "嗎呢" or x[0] == "誰" for x in (a, b))
            ask, asked = ask + q, asked + (q and r)
            if j:
                n, o, e, s = n + 1, o + (a[0] == b[0]), e + (a[-1] == b[-1]), s + (a == b)
                fr += len(a) == len(b) > 1 and a != b and any(x == y for x, y in zip(a, b))
    lab = lab.strip()
    check(f"{lab}, neighbouring lines open alike, %", 100 * o / n, nums(row, "open alike: ", 0), 0.051)
    check("   end alike, %", 100 * e / n, nums(row, "end alike: ", 0), 0.051)
    check("   the same line twice, %", 100 * s / n, nums(row, "twice in a row: ", 0), 0.051)
    check("   one frame, one slot changed, %", 100 * fr / n, nums(row, "a character in the same place): ", 0), 0.051)
    check("   after a question, another question, %", 100 * asked / ask, nums(row, "is another question: ", 0), 0.051)

print("\nE3, replies in proper form")
turn = {"你": "我", "妳": "我", "我": "你"}
same = swapped = inside = asked = 0
for _, p in on:
    flat = [x for st in p for x in st]
    for (a, _, _), (b, z, _) in zip(flat, flat[1:]):
        if z != "$" and a[-1] in "嗎呢" and len(a) > 2:
            core = a[:-1]
            other = "".join(turn.get(c, c) for c in core)
            asked, same, swapped, inside = asked + 1, same + (b == core), swapped + (b == other != core), inside + (core in b or other in b)
w = [int(x) for x in re.findall(r"(\d+) questions in 嗎|particle (\d+) times|swapped (\d+) \(|of the two (\d+) \(", E3) for x in x if x]
for x, y, what in zip((asked, same, swapped, inside), w, ("questions", "the question without its particle", "你 and 我 swapped", "contains one of the two")):
    check(what, x, y, 0)

print("\nE6, D38's poems, and E7, the agents' lines")
store = json.load(gzip.open(os.path.join(LANE, "runs", "20261224-wave4-D38", "poems.json.gz"), "rt", encoding="utf8"))
for dial, lab in ((8, "pointer on: "), (0, "pointer off: ")):
    decks = []
    for key in store:
        if key.startswith("corpus "):
            for row in store[key][dial]:
                ps = row[0][1:].split("~")
                cut = [[x for x in re.split(r"[。，？！\n ]", s)] for s in ps]
                cut[-1] = cut[-1][:-1]
                decks.append([frozenset(x for x in ls if len(x) > 2) for ls, s in zip(cut, ps) if s.strip("。，？！\n ")])
    back = lambda d: 100 * sum(len(set().union(*p)) < sum(map(len, p)) for p in d if p) / len(d)  # noqa: E731
    fake = 0
    for _ in range(15):
        piles = {}
        for p in decks:
            for k, s in enumerate(p):
                piles.setdefault(min(k, 11), []).append(s)
        for v in piles.values():
            rnd.shuffle(v)
        fake += back([[piles[min(k, 11)].pop() for k in range(len(p))] for p in decks]) / 15
    w = nums(E6, lab)
    check(lab + "poems with a line that returns, %", back(decks), w[0], 0.051)
    check("   by chance, %", fake, w[1], 0.4)
lens = []
for block in re.split(r"(?m)^== .*\n", open(os.path.join(LANE, "runs", "20261224-wave2-D12", "natural.txt"), encoding="utf8").read())[1:]:
    lens.append([len(x.replace(" ", "")) for x in re.split(r"[。，？！\n]", block) if x.strip()])
eq = lambda ls: sum(a == b for v in ls for a, b in zip(v, v[1:]))  # noqa: E731
flat, tot = [x for v in lens for x in v], 0
for _ in range(4000):
    rnd.shuffle(flat)
    it = iter(flat)
    tot += eq([[next(it) for _ in v] for v in lens]) / 4000
check("agents, neighbours equally long", eq(lens), int(re.search(r"(\d+) of \d+ neighbours equally long", E7).group(1)), 0)
check("   shuffled", tot, float(re.search(r"shuffled ([\d.]+) of", E7).group(1)), 0.15)

print("\nE1, the moment of opening: stock forward() on the text cut off right after the `~`, first 1,000 poems")
sys.path.insert(0, LANE)
from tools.common import load  # noqa: E402

import torch  # noqa: E402

m = load(threads=1)
k = a = b = budget = there = top = 0
for text, p in on[:1000]:
    for x, y in zip(p, p[1:]):
        at = y[0][2]
        if text[at - 1] != "~":
            continue
        c = {}
        lp = m.forward(torch.tensor([m.encode(text[:at])]), c)[0, -1]
        copy, want = c["copy"][0, -1], m.id[x[0][0][0]]
        bare = lp.exp()
        for z, v in zip(m.encode(text[:at]), copy.tolist()):
            bare[z] -= v
        for q, w in ((lp.exp(), 1), (bare.clamp_min(0), 0)):
            q = q.clone()
            q[1] = 0
            q = q.pow(1 / 0.85)
            v = float(q[want] / q.sum())
            a, b = a + v * w, b + v * (1 - w)
        k, budget, there, top = k + 1, budget + float(copy.sum()), there + float(copy[x[0][2]]), top + (int(copy.argmax()) == x[0][2])
check("odds of opening like the stanza before, with the pointer, %", 100 * a / k, nums(E1, "with the pointer ", 0), 0.6)
check("   without it at that step, %", 100 * b / k, nums(E1, "pointer off at that one step ", 0), 0.6)
check("   copy budget", budget / k, nums(E1, "copy budget at that step ", 0), 0.006)
check("   share of it on the opening of the stanza before, %", 100 * there / budget, nums(E1, "the opening of the stanza before: ", 0), 1.5)
check("   top target, %", 100 * top / k, nums(E1, "is the opening of the stanza before in ", 0), 2.5)
print("\ncrosscheck2: " + ("all agree" if not bad else f"{bad} DIFFER"))
sys.exit(1 if bad else 0)
