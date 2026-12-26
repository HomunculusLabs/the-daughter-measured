"""Crosscheck for D51. Shares no code with analyze.py: strings, regular expressions, dicts and random; tensors only to ask the stock
model for its odds. Reads the saved poems, recounts the main numbers and compares them with what output.txt prints.

    nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python crosscheck.py 2>/dev/null | tee crosscheck.txt
"""
import gzip
import json
import math
import os
import random
import re
import sys
from collections import Counter, defaultdict

sys.dont_write_bytecode = True
RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN))
D15 = os.path.join(LANE, "runs", "20261224-wave2-D15")
D42 = os.path.join(LANE, "runs", "20261224-wave5-D42")
OUT = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()
rnd = random.Random(51)
bad = seen = 0


def check(what, mine, theirs, tol):
    global bad, seen
    seen += 1
    ok = abs(mine - theirs) <= tol + 1e-9
    bad += not ok
    if not ok or tol > 0.011:
        print(f"{'agree' if ok else 'DIFFER'}  {what}: {mine:.3f} here, {theirs:g} in output.txt" + (f" (allowed {tol:g})" if tol > 0.011 else ""))


def part(a, b):
    return OUT.split(a, 1)[1].split(b, 1)[0]


# ---------------------------------------------------------------- which characters rhyme
row_of, class_of = {}, {}
for ln in open(os.path.join(D15, "sheet.tsv"), encoding="utf8"):
    f = ln.rstrip("\n").split("\t")
    own = [r for r in range(96, 115) if f"{r}:1" in f[-1].split(" ")]
    if ln[0] != "#" and "127:1" not in f[-1]:
        row_of[f[0]] = own[0] if own else "er"
END = [("ong", "東"), ("ang", "唐"), ("eng", "庚"), ("ing", "庚"), ("iong", "東"), ("an", "寒"), ("en", "痕"), ("in", "痕"), ("un", "痕"), ("vn", "痕"),
       ("üan", "寒"), ("ün", "痕"), ("ai", "開"), ("ei", "微"), ("ui", "微"), ("ao", "豪"), ("ou", "侯"), ("iu", "侯"), ("er", "兒"),
       ("ie", "皆"), ("ue", "皆"), ("ye", "皆"), ("ve", "皆"), ("üe", "皆"), ("uo", "波"), ("o", "波"), ("a", "麻"), ("e", "歌"), ("ü", "魚"), ("v", "魚")]
for ln in open(os.path.join(D15, "pinyin.tsv"), encoding="utf8"):
    if ln[0] == "#" or not ln.strip():
        continue
    ch, py = ln.split("\t")[:2]
    s = py[:-1]
    hit = next((c for e, c in sorted(END, key=lambda t: -len(t[0])) if s.endswith(e)), None)
    if hit is None and s.endswith("i"):
        hit = "支" if re.fullmatch(r"(zh|ch|sh|r|z|c|s)i", s) else "齊"
    if hit is None and s.endswith("u"):
        hit = "魚" if re.fullmatch(r"(j|q|x|y)u", s) else "模"
    class_of[ch] = hit
assert set(row_of) == set(class_of) and None not in class_of.values() and len(class_of) == 376
KIND = {"classes": class_of, "rows": row_of}
print(f"{len(set(class_of.values()))} classes, {len(set(row_of.values()))} rows (the last one for characters without a row of their own)")
PART = set("了呢啊呀嗎吧啦嘛也兮的著過麼")


# ---------------------------------------------------------------- reading
def load(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        return [json.loads(x) for x in f]


HAN = re.compile("[" + "".join(class_of) + "]")
PIECE = re.compile(r"([^。？！\n]*)([。？！\n]|$)")


def read(text):
    """stanzas as (closed, lines); a line is (last character, number of characters, set off by a break, comma inside)"""
    out = []
    pieces = text[1:].split("~")
    for n, piece in enumerate(pieces):
        closed, lines = n < len(pieces) - 1, []
        for hit in PIECE.finditer(piece):
            han = HAN.findall(hit.group(1))
            if hit.group(2) == "" and not closed:
                continue                                    # cut off at character 80
            if han:
                inner = re.search(HAN.pattern + "[^" + "".join(class_of) + "]*，.*" + HAN.pattern, hit.group(1)) is not None
                lines.append([han[-1], len(han), hit.group(2) == "\n", inner])
            elif hit.group(2) == "\n" and lines:
                lines[-1][2] = True
        if lines:
            out.append((closed, lines))
    return out


def pockets(poem):
    """(pocket, first end, second end, end above the first or None, numbers of the two lines in the poem)"""
    out, at, start = [], 0, []
    for closed, lines in poem:
        start.append(at)
        at += len(lines)
    shut = [k for k, (closed, _) in enumerate(poem) if closed]
    for k, (closed, L) in enumerate(poem):
        n = len(L)
        place = "d4" if not closed else None if len(shut) < 2 else "d1" if k == shut[0] else "d3" if k == shut[-1] else "d2"
        size = {2: "c2", 3: "c3", 4: "c4", 5: "c5", 6: "c5"}.get(n, "c7") if closed else None
        for i in range(n - 1):
            x, y, up = L[i][0], L[i + 1][0], L[i - 1][0] if i else None
            where = [f"a{min(i, 3) + 1}", place, size, "all"]
            if closed and n >= 3 and i == n - 2:
                where.append("a5")
            if L[i][2] and L[i + 1][2]:
                where.append("e2")
            if L[i][1] == L[i + 1][1] >= 3:
                where.append("e3")
            if L[i][3] and L[i + 1][3]:
                where.append("e4")
            for w in where:
                if w:
                    out.append((w, x, y, None, start[k] + i, start[k] + i + 1))
            if up:
                out.append(("b1" if up == x else "b23", x, y, up, start[k] + i, start[k] + i + 1))
                if closed and n == 4 and up != x:
                    out.append(("4 lines, after a rhyme", x, y, up, start[k] + i, start[k] + i + 1))
            if i % 2 == 1 and i + 2 < n:
                out.append(("e1", x, L[i + 2][0], None, start[k] + i, start[k] + i + 2))
        if closed and k + 1 < len(poem):
            out.append(("e6", L[-1][0], poem[k + 1][1][0][0], None, start[k] + n - 1, start[k + 1]))
            if poem[k + 1][0]:
                m = len(poem[k + 1][1])
                out.append(("e5", L[-1][0], poem[k + 1][1][-1][0], None, start[k] + n - 1, start[k + 1] + m - 1))
    return out


def collect(texts):
    """pocket -> list of (x, y, up, poem, line of x, line of y), each unordered pair once per poem and pocket"""
    P, ends, raw = defaultdict(list), [], defaultdict(lambda: [0, 0, Counter(), Counter()])
    for p, t in enumerate(texts):
        poem, had = read(t), set()
        ends.append([ln[0] for _, L in poem for ln in L])
        for w, x, y, up, i, j in pockets(poem):
            if up is None or w == "b1":
                r = raw[w]
                r[0] += 1
                r[1] += x == y
                r[2][x] += 1
                r[3][y] += 1
            key = (w, frozenset((x, y)), up)
            if x != y and y != up and key not in had:
                had.add(key)
                P[w].append((x, y, up, p, i, j))
    return P, ends, raw


def rate(rows, kind, rhymed=None):
    """pairs, rhymes, chance. rhymed: only pairs whose first end rhymed (or not) with the end above it"""
    if rhymed is not None:
        rows = [r for r in rows if (kind[r[2]] == kind[r[0]]) == rhymed]
    n = len(rows)
    if not n:
        return 0, 0, math.nan
    second = Counter(r[1] for r in rows)
    whole = Counter()
    for y, c in second.items():
        whole[kind[y]] += c
    num = den = 0
    for (x, up), c in Counter((r[0], r[2] if rhymed is not None else None) for r in rows).items():
        num += c * (whole[kind[x]] - second[x] - (second[up] if up and kind[up] == kind[x] else 0))
        den += c * (n - second[x] - (second[up] if up else 0))
    return n, sum(kind[r[0]] == kind[r[1]] for r in rows), num / den


def of(P, w, kind, keep=lambda r: True):
    rows, flag = (P["b23"], w == "b2") if w in ("b2", "b3") else (P[w], True if w == "4 lines, after a rhyme" else None)
    return rate([r for r in rows if keep(r)], kind, flag)


fresh = load(os.path.join(RUN, "poems-fresh.jsonl.gz"))
old = load(os.path.join(D42, "poems-on.jsonl.gz")) + load(os.path.join(D42, "poems-fresh-on.jsonl.gz"))
off = load(os.path.join(D42, "poems-off.jsonl.gz")) + load(os.path.join(D42, "poems-fresh-off.jsonl.gz"))
F = len(fresh)
P, ends, raw = collect(fresh + old)
keys = [f"{a}{b}" for a, bs in (("a", "12345"), ("b", "123"), ("c", "23457"), ("d", "1234"), ("e", "123456")) for b in bs]

# ---------------------------------------------------------------- the 23 pockets
MAIN = part("THE 23 POCKETS", "bar A, by its parts")
BARC = part("BAR C", "CROSSED POCKETS")
for cname, kind in KIND.items():
    body = MAIN.split(f"\n{cname}", 1)[1].split("\n\n")[0]
    barc = BARC.split(f"\n{cname}", 1)[1].split("\n\n")[0]
    for w in keys:
        ln = next(x for x in body.splitlines() if x.strip().startswith(w + " "))
        g = re.search(r"\s(\d+)\s+([\d.]+)%\s+([\d.]+)%\s+([\d.]+) \[.*?\]\s+([\d.]+)\s+([\d.]+)", ln)
        n, h, c = of(P, w, kind)
        check(f"{w} {cname}, pairs", n, float(g.group(1)), 0)
        check(f"{w} {cname}, rhyme %", 100 * h / n, float(g.group(2)), 0.005)
        check(f"{w} {cname}, chance %", 100 * c, float(g.group(3)), 0.005)
        check(f"{w} {cname}, tilt", h / n / c, float(g.group(4)), 0.005)
        for name, col, keep in (("fresh", 5, lambda r: r[3] < F), ("reused", 6, lambda r: r[3] >= F)):
            n, h, c = of(P, w, kind, keep)
            check(f"{w} {cname}, tilt {name}", h / n / c, float(g.group(col)), 0.005)
        ln = next(x for x in barc.splitlines() if x.strip().startswith(w + " "))
        g = re.search(r"\s(\d+)\s+([\d.]+)%\s+([\d.]+)%\s+([\d.]+) \[", ln)
        n, h, c = of(P, w, kind, lambda r: r[0] not in PART and r[1] not in PART)
        check(f"{w} {cname}, without particles, pairs", n, float(g.group(1)), 0)
        check(f"{w} {cname}, without particles, tilt", h / n / c, float(g.group(4)), 0.005)
print(f"the 23 pockets, both counts, all and halves, with and without particles: {seen} numbers compared, {bad} differ")

# ---------------------------------------------------------------- against far lines of the same poem
for cname, kind in KIND.items():
    barc = BARC.split(f"\n{cname}", 1)[1].split("\n\n")[0]
    for w in ("a5", "b1", "b2", "c4", "e3", "e5"):
        rows = P["b23"] if w == "b2" else P[w]
        near, far = [], []
        for x, y, up, p, i, j in rows:
            if w == "b2" and kind[up] != kind[x]:
                continue
            pool = [e for t, e in enumerate(ends[p]) if abs(t - i) >= 3 and t != j and e != x and (w != "b2" or e != up)]
            if pool:
                near.append(kind[x] == kind[y])
                far.append(sum(kind[e] == kind[x] for e in pool) / len(pool))
        g = re.search(r"\]\s+([\d.]+)%\s+([\d.]+)%\s+([\d.]+) \[", next(x for x in barc.splitlines() if x.strip().startswith(w + " ")))
        check(f"{w} {cname}, neighbour %", 100 * sum(near) / len(near), float(g.group(1)), 0.005)
        check(f"{w} {cname}, far %", 100 * sum(far) / len(far), float(g.group(2)), 0.005)
        check(f"{w} {cname}, ratio", sum(near) / sum(far), float(g.group(3)), 0.005)

# ---------------------------------------------------------------- all lines, the crossed pocket, repetition
ALL = part("ALL NEIGHBOURING LINES TOGETHER", "THE 23 POCKETS")
for cname, kind in KIND.items():
    for name, keep in ((r"all 30,000 ", lambda r: True), ("fresh", lambda r: r[3] < F), ("reused", lambda r: r[3] >= F),
                       ("without particles", lambda r: r[0] not in PART and r[1] not in PART)):
        n, h, c = of(P, "all", kind, keep)
        g = re.search(rf"{cname}\s+{name}\s+(\d+) pairs\s+([\d.]+)% rhyme\s+([\d.]+)% by chance\s+tilt ([\d.]+)", ALL)
        for what, a, b, tol in (("pairs", n, 1, 0), ("rhyme %", 100 * h / n, 2, 0.005), ("chance %", 100 * c, 3, 0.005), ("tilt", h / n / c, 4, 0.005)):
            check(f"all lines {cname} {name}, {what}", a, float(g.group(b)), tol)
X = part("CROSSED POCKETS", "PREREGISTERED VERDICT")
g = re.search(r"4 lines, after a rhyme\s+classes\s+(\d+) ([\d.]+) \[.*?\]\s+(\d+) ([\d.]+) \[", X)
for name, keep, k in (("reused", lambda r: r[3] >= F, 1), ("fresh", lambda r: r[3] < F, 3)):
    n, h, c = of(P, "4 lines, after a rhyme", class_of, keep)
    check(f"4 lines, after a rhyme, {name}, pairs", n, float(g.group(k)), 0)
    check(f"4 lines, after a rhyme, {name}, tilt", h / n / c, float(g.group(k + 1)), 0.005)
if "S8 — " in OUT:
    REP = part("S8 — ", "EXAMPLES")
    for w in ["all"] + [k for k in keys if k not in ("b2", "b3")]:
        n, same, cx, cy = raw[w]
        g = re.search(r"\s(\d+)\s+([\d.]+)%\s+([\d.]+)%\s+([\d.]+)$", next(x for x in REP.splitlines() if x.startswith(w + " ")).rstrip())
        e = sum(cx[k] * cy[k] for k in cx) / n ** 2
        for what, a, b, tol in (("pairs", n, 1, 0), ("same %", 100 * same / n, 2, 0.05), ("chance %", 100 * e, 3, 0.05), ("times", same / n / e, 4, 0.005)):
            check(f"repetition {w}, {what}", a, float(g.group(b)), tol)

# ---------------------------------------------------------------- without the pointer
if "S4 — " in OUT:
    S4 = part("S4 — ", "S5 — ")
    Q, _, _ = collect(off)
    for w in ["all"] + keys:
        nums = re.findall(r"(\d+)\s+([\d.]+)%\s+([\d.]+)% ([\d.]+) \[", next(x for x in S4.splitlines() if x.startswith(w + " ")))
        if len(nums) == 2:
            for (cname, kind), v in zip(KIND.items(), nums):
                n, h, c = of(Q, w, kind)
                check(f"pointer off {w} {cname}, pairs", n, float(v[0]), 0)
                check(f"pointer off {w} {cname}, tilt", h / n / c, float(v[3]), 0.005)

# ---------------------------------------------------------------- shuffled rows and resampled poems, by plain luck
chars = sorted(class_of)
for cname, kind in KIND.items():
    for w in ("a1", "b1", "b2"):
        body = MAIN.split(f"\n{cname}", 1)[1].split("\n\n")[0]
        ln = next(x for x in body.splitlines() if x.strip().startswith(w + " "))
        g = re.search(r"\] +[\d.]+ +[\d.]+ +([\d.]+)-([\d.]+) ", ln)
        got = []
        for _ in range(200):
            other = chars[:]
            rnd.shuffle(other)
            k2 = {a: kind[b] for a, b in zip(chars, other)}
            n, h, c = of(P, w, k2)
            got.append(h / n / c)
        got.sort()
        check(f"{w} {cname}, 200 own shuffles of the labels, 2.5% point of the tilt", (got[4] + got[5]) / 2, float(g.group(1)), 0.05)
        check(f"{w} {cname}, 97.5% point", (got[194] + got[195]) / 2, float(g.group(2)), 0.05)
for cname, kind in KIND.items():
    g = re.search(rf"{cname}\s+all 30,000 .*?tilt [\d.]+ \[([\d.]+), ([\d.]+)\]", ALL)
    by = defaultdict(list)
    for r in P["b23"]:
        if kind[r[2]] == kind[r[0]]:
            by[r[3]].append(r)
    got = []
    for _ in range(100):
        rows = [r for p in rnd.choices(range(len(ends)), k=len(ends)) for r in by.get(p, ())]
        n, h, c = rate(rows, kind, True)
        got.append(math.log(h / n / c))
    mu = sum(got) / 100
    sd = (sum((v - mu) ** 2 for v in got) / 99) ** 0.5
    body = MAIN.split(f"\n{cname}", 1)[1].split("\n\n")[0]
    g = re.search(r"([\d.]+) \[([\d.]+), ([\d.]+)\]", next(x for x in body.splitlines() if x.strip().startswith("b2 ")))
    width = float(re.search(r"at once \(([\d.]+) standard errors\)", MAIN).group(1))
    check(f"b2 {cname}, standard error from 100 own resamples", sd, math.log(float(g.group(3)) / float(g.group(2))) / 2 / width, 0.01)

# ---------------------------------------------------------------- the swap, with the stock model on places of my own
if "S1 — THE SWAP" in OUT:
    sys.path.insert(0, LANE)
    from tools.common import load as model
    import torch
    torch.set_grad_enabled(False)
    m = model(threads=1)
    often = [c for c, n in Counter(e for p in ends[:F] for e in p).items() if n >= 100]
    places = []
    while len(places) < 700:
        t = fresh[rnd.randrange(F)]
        cut = [k for k in range(1, len(t)) if HAN.match(t[k]) and re.match(r"[， ]*[。？！\n]", t[k + 1:])]
        two = [(a, b) for a, b in zip(cut, cut[1:]) if "~" not in t[a:b] and t[a] != t[b]]
        if two:
            places.append((t, *rnd.choice(two)))
    tab = {c: [0.0, 0.0] for c in KIND}
    me = [0.0, 0.0]
    for t, a, b in places:
        subs = rnd.sample([c for c in often if c != t[a]], 8)
        pr = m.forward(torch.tensor([m.encode(t[:a] + s + t[a + 1:b]) for s in subs]))[:, -1].exp().tolist()
        for i, s in enumerate(subs):
            me[0] += pr[i][m.id[s]]
            me[1] += sum(pr[j][m.id[s]] for j in range(8) if j != i) / 7
            for cname, kind in KIND.items():
                mates = [m.id[c] for c in chars if kind[c] == kind[s] and c != s]
                rest = [j for j in range(8) if kind[subs[j]] != kind[s]]
                if mates and rest:
                    tab[cname][0] += sum(pr[i][q] for q in mates)
                    tab[cname][1] += sum(pr[j][q] for j in rest for q in mates) / len(rest)
    g = re.search(r"all neighbouring lines\s+\d+\s+([\d.]+)\s+\S+\s+[\d.]+\s+([\d.]+)\s+\S+\s+[\d.]+\s+([\d.]+)", part("S1 — THE SWAP", "S2 — BY SOUND"))
    check("swap, 700 places of my own, classes", tab["classes"][0] / tab["classes"][1], float(g.group(1)), 0.02)
    check("swap, rows", tab["rows"][0] / tab["rows"][1], float(g.group(2)), 0.02)
    check("swap, the character itself", me[0] / me[1], float(g.group(3)), 0.4)

# ---------------------------------------------------------------- S3, S6, S7
S3 = part("S3 — WHICH", "S4 — WITHOUT")
rows = P["all"]
n = len(rows)
cx, cy = Counter(r[0] for r in rows), Counter(r[1] for r in rows)
den = sum(c * (n - cy[x]) for x, c in cx.items())
pairs = Counter(frozenset(r[:2]) for r in rows)


def due(a, b):
    """expected number of the unordered pair a, b"""
    return n * (cx[a] * cy[b] + cx[b] * cy[a]) / den


for cname, kind in KIND.items():
    body = S3.split(f"all neighbouring lines, {cname}:")[1].split("lines, ")[0]
    mates = [(a, b) for i, a in enumerate(chars) for b in chars[i + 1:] if kind[a] == kind[b]]
    over = sorted(((pairs[frozenset(q)] - due(*q), q) for q in mates), reverse=True)
    o, e = sum(pairs[frozenset(q)] for q in mates), sum(due(*q) for q in mates)
    g = re.search(r"surplus \+(\d+) pairs \((\d+) against (\d+)\)", body)
    for what, a, b, tol in (("surplus", o - e, 1, 0.5), ("rhymes", o, 2, 0), ("expected", e, 3, 0.5)):
        check(f"S3 {cname}, {what}", a, float(g.group(b)), tol)
    five = over[:5]
    said = re.search(r"Most over chance: (.*)", body).group(1).split("; ")[:5]
    check(f"S3 {cname}, the same five pairs", len({frozenset(x[:2]) for x in said} & {frozenset(q) for _, q in five}), 5, 0)
    g = re.search(r"make \+(\d+); without them the tilt is ([\d.]+)", body)
    check(f"S3 {cname}, surplus of the five", sum(d for d, _ in five), float(g.group(1)), 0.5)
    check(f"S3 {cname}, tilt without them", (o - sum(pairs[frozenset(q)] for _, q in five)) / (e - sum(due(*q) for _, q in five)), float(g.group(2)), 0.005)
    for k, what in ((2, "two particles"), (1, "one particle"), (0, "no particle")):
        q_ = [q for q in mates if (q[0] in PART) + (q[1] in PART) == k]
        g = re.search(what + r": (\d+) against (\d+)", body)
        check(f"S3 {cname}, {what}", sum(pairs[frozenset(q)] for q in q_), float(g.group(1)), 0)
        check(f"S3 {cname}, {what}, expected", sum(due(*q) for q in q_), float(g.group(2)), 0.5)
body = part("S6 — WHAT", "S7 — THE")
for w, col in (("b1", 0), ("b2", 0), ("c4", 0)):
    rows_ = [r for r in P["b23"] if class_of[r[2]] == class_of[r[0]]] if w == "b2" else P[w]
    second = [r[1] for r in rows_]
    by = defaultdict(list)
    for y in second:
        by[class_of[y]].append(y)
    got = []
    for _ in range(10):
        new_ = []
        for r in rows_:
            y = r[1]
            if rnd.random() < 0.05:
                pool = by[class_of[r[0]]]
                for _ in range(200):
                    z = rnd.choice(pool) if pool else r[0]
                    if z != r[0]:
                        y = z
                        break
            if y != r[0] and y != r[2]:
                new_.append((r[0], y, r[2]))
        a, h, c = rate(new_, class_of, True if w == "b2" else None)
        got.append(h / a / c)
    g = re.search(rf"\n{w} [^\n]*?[\d.]+ +[\d.]+ +1\.00 +([\d.]+)", body)
    check(f"S6 {w}, tilt with rhyme planted in 5% of the pairs", sum(got) / 10, float(g.group(1)), 0.05)
S7 = part("S7 — THE", "S8 — ")
verse = {"hume": "金我我歌了她透呢娘歌了她", "popper": "聽樂花到來答衣暖你", "russell": "字年聲", "laplace": "唱學天", "hooke-daughter": "兒了了哭", "subagent-1": "的了", "darwin": "衣時雨絲髮詩衣時"}
for nm, e in verse.items():
    check(f"S7 {nm}, line-ends as in natural.txt", f"{nm}: {len(e)} lines, ends {e};" in S7, 1, 0)
own = {"classes": {**class_of, "透": "侯", "哭": "模"}, "rows": {**row_of, "透": 114, "哭": 102}}
for what, d, start in (("neighbours", 1, 0), ("every second line", 2, 1)):
    q = [(e[i], e[i + d]) for e in verse.values() for i in range(start, len(e) - d, d) if e[i] != e[i + d]]
    g = re.search(rf"all: {what} (\d+), rhyming (\d+) by classes \((\d+)%\), (\d+) by rows \((\d+)%\)", S7)
    check(f"S7 {what}", len(q), float(g.group(1)), 0)
    check(f"S7 {what}, classes", sum(own["classes"][a] == own["classes"][b] for a, b in q), float(g.group(2)), 0)
    check(f"S7 {what}, rows", sum(own["rows"][a] == own["rows"][b] for a, b in q), float(g.group(4)), 0)

# ---------------------------------------------------------------- the exploratory part
if "E6. " in OUT:
    E1, E2, E3, E4, E5, E6 = part("E1. ", "E2. "), part("E2. ", "E3. "), part("E3. ", "E4. "), part("E4. ", "E5. "), part("E5. ", "E6. "), OUT.split("E6. ")[1]
    fam = {c: defaultdict(list) for c in KIND}
    for cname, kind in KIND.items():
        for c in chars:
            fam[cname][kind[c]].append(c)

    def family(ks):
        a, b = sum(cx[k] for k in ks), sum(cy[k] for k in ks)
        return sum(v for q, v in pairs.items() if q <= set(ks)), n * (a * b - sum(cx[k] * cy[k] for k in ks)) / den
    g = re.search(r"leans most: 痕 en, (\d+) pairs against (\d+), tilt (\d+\.\d+)", E2)
    o, e = family(fam["classes"]["痕"])
    check("E2 class en, pairs", o, float(g.group(1)), 0)
    check("E2 class en, tilt", o / e, float(g.group(3)), 0.005)
    g = re.search(r"leans most: 108, (\d+) pairs against (\d+), tilt (\d+\.\d+).*?as lean as hers in ([\d.]+)%", E2)
    o, e = family(fam["rows"][108])
    check("E2 row 108, pairs", o, float(g.group(1)), 0)
    check("E2 row 108, tilt", o / e, float(g.group(3)), 0.005)
    size, hits = Counter(row_of.values()), 0
    for _ in range(400):
        other = chars[:]
        rnd.shuffle(other)
        k2 = {a: row_of[b] for a, b in zip(chars, other)}
        got = Counter()
        for q, v in pairs.items():
            a, b = tuple(q)
            if k2[a] == k2[b]:
                got[k2[a]] += v
        sx, sy, sxy = Counter(), Counter(), Counter()
        for c in chars:
            sx[k2[c]] += cx[c]
            sy[k2[c]] += cy[c]
            sxy[k2[c]] += cx[c] * cy[c]
        t = max(got[r] / x for r in size for x in [n * (sx[r] * sy[r] - sxy[r]) / den] if x >= 100)
        hits += t >= o / e
    check("E2 row 108, own shuffled sheets with a family as lean, %", 100 * hits / 400, float(g.group(4)), 3.0)
    for cname, kind in KIND.items():
        rows_ = [r for r in P["b23"] if kind[r[2]] == kind[r[0]] == kind[r[1]]]
        three = Counter("".join(sorted(r[2] + r[0] + r[1])) for r in rows_)
        body = E3.split(f"\n   {cname}:")[1].split("ratio")[0]
        g = re.search(r"three ends in a row on one rhyme: (\d+); most common: (.*)", body)
        check(f"E3 {cname}, three in a row", len(rows_), float(g.group(1)), 0)
        said = dict(x.split(" ") for x in g.group(2).split("  "))
        check(f"E3 {cname}, the commonest runs", sum(three[k] == int(v) for k, v in said.items()), len(said), 0)
    check("E3, poems per surplus rhyme", len(ends) / sum(pairs[frozenset((a, b))] - due(a, b) for i, a in enumerate(chars) for b in chars[i + 1:] if class_of[a] == class_of[b]),
          float(re.search(r"one in every (\d+) poems", E3).group(1)), 0.5)
    tag = {c: [float(v) for v in m.W["descriptors"][:96, m.id[c]]] for c in chars}
    size = {c: math.sqrt(sum(v * v for v in tag[c])) for c in chars}
    close = {(a, b) for a in chars for b in chars if a != b and sum(u * v for u, v in zip(tag[a], tag[b])) > 0.5 * size[a] * size[b]}
    check("E4, share of pairs close in meaning, %", 100 * len(close) / 376 / 375, float(re.search(r"above 0.5, ([\d.]+)%", E4).group(1)), 0.05)
    for what, keep in (("with", lambda r: True), ("without", lambda r: r[0] not in PART and r[1] not in PART)):
        rs = [r for r in rows if keep(r)]
        a, b = Counter(r[0] for r in rs), Counter(r[1] for r in rs)
        num = sum(a[u] * b[v] for u, v in close)
        t = sum((r[0], r[1]) in close for r in rs) / len(rs) / (num / sum(a[u] * (len(rs) - b[u]) for u in a))
        check(f"E4, text, {what} particles, tilt", t, float(re.search(rf"lines, {what} particles: .*?tilt ([\d.]+)", E4).group(1)), 0.005)
    for r, top in ((108, "音君心"), (110, "聲生夢")):
        body = E5.split(f"row {r}: ")[1].split("\n   row")[0]
        o3, e3 = family(top)
        o, e = family(fam["rows"][r])
        g = re.findall(r"text, [^\n]*? (\d+) pairs against +(\d+), tilt ([\d.]+)", body)
        for (a, b), v, what in zip(((o, e), (o3, e3), (o - o3, e - e3)), g, ("all", "the three", "others")):
            check(f"E5 row {r}, {what}, pairs", a, float(v[0]), 0)
            check(f"E5 row {r}, {what}, tilt", a / b, float(v[2]), 0.005)
        mem = fam["rows"][r]
        u = v = 0.0
        for t, a, b in rnd.sample(places, 200):
            subs = mem + rnd.sample([c for c in often if c not in mem], 8)
            pr = m.forward(torch.tensor([m.encode(t[:a] + s_ + t[a + 1:b]) for s_ in subs]))[:, -1].exp().tolist()
            for j, c in enumerate(mem):
                base = sum(pr[k][m.id[c]] for k in range(len(mem), len(subs))) / 8
                for k in range(len(mem)):
                    if k != j:
                        u += pr[k][m.id[c]]
                        v += base
        check(f"E5 row {r}, swap on 200 places of my own, whole row", u / v, float(re.search(r"swap, all pairs of the row.*?other ([\d.]+)", body).group(1)), 0.05)
        near, far = [], []
        for x, y, _, p, i, j in rows:
            if row_of[x] == r:
                pool = [e_ for t_, e_ in enumerate(ends[p]) if abs(t_ - i) >= 3 and t_ != j and e_ != x]
                if pool:
                    near.append(row_of[y] == r)
                    far.append(sum(row_of[e_] == r for e_ in pool) / len(pool))
        g = re.search(rf"row {r}: (\d+) pairs start in it; .*?next line ([\d.]+)%, far lines of the same poem ([\d.]+)%; next over far ([\d.]+)", E6)
        check(f"E6 row {r}, first ends", sum(row_of[q[0]] == r for q in rows), float(g.group(1)), 0)
        check(f"E6 row {r}, next %", 100 * sum(near) / len(near), float(g.group(2)), 0.005)
        check(f"E6 row {r}, far %", 100 * sum(far) / len(far), float(g.group(3)), 0.005)
        check(f"E6 row {r}, next over far", sum(near) / sum(far), float(g.group(4)), 0.005)
print(f"crosscheck: {seen} numbers compared, " + ("all agree" if not bad else f"{bad} DIFFER"))
sys.exit(1 if bad else 0)
