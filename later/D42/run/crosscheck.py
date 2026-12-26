"""Crosscheck for D42. Shares no code with analyze.py: plain strings, dicts and random.shuffle, no tensors except in the
stock generator. Reads the saved poems, recounts the main numbers and compares them with what output.txt prints.

    nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python crosscheck.py | tee crosscheck.txt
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
OUT = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()
FIRST = 4_200_001
rnd = random.Random(42)
bad = 0


def section(start, stop):
    return OUT.split(start, 1)[1].split(stop, 1)[0]


MAIN = section("THE FOUR DEVICES", "WHERE IT COMES FROM")
OFFS = section("WHERE IT COMES FROM", "S1 — MORE ON (a)")
S1, S2, S3 = section("S1 — MORE", "S2 — MORE"), section("S2 — MORE", "S3 — MORE"), section("S3 — MORE", "S4 — MORE")
S4, S5 = section("S4 — MORE", "S5 — WHOLE"), section("S5 — WHOLE", "S6 — OTHER")


def printed(text, pattern, n=1):
    """the n-th group of the first match, as a number"""
    x = re.search(pattern, text, re.S)
    return float(x.group(n)) if x else math.nan


def check(what, mine, theirs, tol):
    global bad
    ok = abs(mine - theirs) <= tol + 1e-9
    bad += not ok
    print(f"{'agree' if ok else 'DIFFER'}  {what}: {mine:.3f} here, {theirs:g} in output.txt" + (f" (allowed {tol:g})" if tol > 0.051 else ""))


# ---------------------------------------------------------------- reading
WORD = re.compile(r"[^。，？！\n ~]")
PIECE = re.compile(r"([^。，？！\n]+)([。，？！\n]|$)")
SKIP = set("嗎呢吧啊呀啦嘛麼誰的了也我吾你妳汝君她他們")


def read(path):
    """poem -> stanzas -> lines (words, closing mark or '~' or None, start)"""
    out = []
    for raw in gzip.open(os.path.join(RUN, path), "rt", encoding="utf8"):
        text, at, stanzas = json.loads(raw), 1, []
        pieces = text[1:].split("~")
        for n, piece in enumerate(pieces):
            lines = []
            for hit in PIECE.finditer(piece):
                words = hit.group(1).replace(" ", "")
                if words:
                    lead = len(hit.group(1)) - len(hit.group(1).lstrip(" "))
                    end = hit.group(2) or ("~" if n < len(pieces) - 1 else None)
                    lines.append((words, end, at + hit.start() + lead))
            if lines:
                stanzas.append(lines)
            at += len(piece) + 1
        out.append((text, stanzas))
    return out


third = lambda pos: 0 if pos <= 27 else 1 if pos <= 54 else 2  # noqa: E731


def expected(pairs):
    """pairs of (stratum, x, y, weight): share of x == y if the y are dealt out again inside the stratum"""
    left, right, size = defaultdict(float), defaultdict(float), defaultdict(float)
    for s, x, y, w in pairs:
        left[s, x] += w
        right[s, y] += w
        size[s] += w
    return sum(v * right.get(k, 0.0) / size[k[0]] for k, v in left.items()) / sum(size.values())


def seen(pairs):
    return sum(w for _, x, y, w in pairs if x == y) / sum(w for *_, w in pairs)


def is_q(line):
    return line[1] is not None and (line[0][-1] in "嗎呢" or line[0][0] == "誰")


def is_s(line):
    return line[1] not in (None, "？") and not is_q(line)


def measure(poems):
    """raw material of the four devices, poem by poem"""
    rows = []
    for _, sts in poems:
        r = dict(a=[], afirst=[], aother=[], b=[], q=[], s=[], lines=[], open=[], other=[], words=Counter())
        key = [tuple(x[0] for x in st) for st in sts]
        for k in range(len(sts) - 1):
            s, x, y = min(k, 5), sts[k][0][0][0], sts[k + 1][0][0][0]
            same = key[k] == key[k + 1]
            r["a"].append((s, x, y, 1.0, same, key[k], key[k + 1]))
            if len(sts[k]) > 1:
                r["afirst"].append((s, x, y, 1.0))
                r["aother"] += [(s, z[0][0], y, 1.0 / (len(sts[k]) - 1)) for z in sts[k][1:]]
        flat = [(ln, j, k) for k, st in enumerate(sts) for j, ln in enumerate(st)]
        for (u, j, k), (v, _, k2) in zip(flat, flat[1:]):
            if k == k2 and v[1] is not None:
                r["b"].append((min(j, 3) + 4 * third(v[2]), len(u[0]), len(v[0]), 1.0, u[0], v[0]))
        for i, (ln, j, k) in enumerate(flat):
            (r["open"] if j == 0 else r["other"]).append((third(ln[2]), ln[0][0]))
            r["words"].update(ln[0])
            if ln[1] is None:
                continue
            q, content = is_q(ln), set(ln[0]) - SKIP
            r["lines"].append((q, ln))
            nxt = [z[0] for z in flat[i + 1:i + 3]]
            if len(nxt) == 2 and nxt[1][1] is not None and content and (q or ln[1] != "？"):
                good = [z for z in nxt if is_s(z) and z[1] == "。"]
                cell = (min(len(content), 4), third(ln[2]), j == 0, ln[1] in "。？！")
                hit, fresh = any(content & set(z[0]) for z in good), any(content & set(z[0]) and z[0] != ln[0] for z in good)
                r["q" if q else "s"].append((cell, hit, fresh, content, [set(z[0]) - SKIP for z in good], bool(good), is_q(nxt[0])))
        rows.append(r)
    return rows


def pool(rows, k):
    return [x for r in rows for x in r[k]]


def ratios(rows, tens):
    """everything that needs no shuffling: name -> value"""
    v = {}
    a, b = pool(rows, "a"), pool(rows, "b")
    v["a"], v["a0"] = seen([x[:4] for x in a]), expected([x[:4] for x in a])
    same, same0 = sum(x[4] for x in a) / len(a), expected([(x[0], x[5], x[6], 1.0) for x in a])
    v["a_out"], v["a_out0"] = (v["a"] - same) / (1 - same), (v["a0"] - same0) / (1 - same0)
    f, o = pool(rows, "afirst"), pool(rows, "aother")
    v["open"], v["open0"], v["line"], v["line0"] = seen(f), expected(f), seen(o), expected(o)
    v["echo"] = v["open"] / v["open0"] / (v["line"] / v["line0"])
    v["b"], v["b0"] = seen([x[:4] for x in b]), expected([x[:4] for x in b])
    same, same0 = sum(x[4] == x[5] for x in b) / len(b), expected([(x[0], x[4], x[5], 1.0) for x in b])
    v["b_same"], v["b_out"], v["b_out0"] = same, (v["b"] - same) / (1 - same), (v["b0"] - same0) / (1 - same0)
    q, s = pool(rows, "q"), pool(rows, "s")
    v["c"] = sum(x[1] for x in q) / len(q)
    mix, n = Counter(x[0] for x in q), Counter(x[0] for x in s)
    for name, i in (("c_s", 1), ("c_s_out", 2), ("plain_s", 5), ("again_s", 6)):
        h = Counter(x[0] for x in s if x[i])
        v[name] = sum(m * h[c] / n[c] for c, m in mix.items() if n[c]) / sum(m for c, m in mix.items() if n[c])
    v["plain"] = sum(x[5] for x in q) / len(q)
    cov = base = other = 0
    for half in (0, 1):
        part, ten = rows[half::2], tens[1 - half]
        op, ot = Counter(x for r in part for x in r["open"]), Counter(x for r in part for x in r["other"])
        w = sum((r["words"] for r in part), Counter())
        N = sum(op.values())
        cov += sum(c for (_, ch), c in op.items() if ch in ten) / N / 2
        base += sum(w[ch] for ch in ten) / sum(w.values()) / 2
        for t in range(3):
            other += (sum(c for (t2, _), c in op.items() if t2 == t) / N * sum(c for (t2, ch), c in ot.items() if t2 == t and ch in ten)
                      / sum(c for (t2, _), c in ot.items() if t2 == t)) / 2
    v["d"], v["d0"], v["d_other"] = cov, base, other
    for k, (x, y) in {"x_a": ("a", "a0"), "x_a_out": ("a_out", "a_out0"), "x_b": ("b", "b0"), "x_b_out": ("b_out", "b_out0"),
                      "x_c_s": ("c", "c_s"), "x_c_s_out": ("c", "c_s_out"), "x_d": ("d", "d0"), "x_d_other": ("d", "d_other")}.items():
        v[k] = v[x] / v[y]
    return v


def ten_of(rows):
    return [{c for c, _ in Counter(ch for r in rows[h::2] for _, ch in r["open"]).most_common(10)} for h in (0, 1)]


def shuffled_c(rows, rounds):
    """questions answered by the two lines after a random other question, same third of the poem"""
    q, got = pool(rows, "q"), 0
    for _ in range(rounds):
        by = defaultdict(list)
        for x in q:
            by[x[0][1]].append(x)
        for xs in by.values():
            ys = [x[4] for x in xs]
            rnd.shuffle(ys)
            got += sum(any(x[3] & z for z in y) for x, y in zip(xs, ys))
    return got / rounds / len(q)


def shuffled_free(rows, rounds):
    """equal length among re-dealt neighbours that share no character"""
    b, hit, n = pool(rows, "b"), 0, 0
    for _ in range(rounds):
        by = defaultdict(list)
        for x in b:
            by[x[0]].append(x)
        for xs in by.values():
            ys = [x[5] for x in xs]
            rnd.shuffle(ys)
            for x, y in zip(xs, ys):
                if not set(x[4]) & set(y):
                    n, hit = n + 1, hit + (len(x[4]) == len(y))
    return hit / n


def refrain(poems, rounds):
    """D38's rule: a closed line of 3+ characters (spaces end a line too) in two or more stanzas; and with stanzas re-dealt"""
    deck = []
    for text, _ in poems:
        ps = text[1:].split("~")
        sets = []
        for n, p in enumerate(ps):
            if not WORD.search(p):
                continue
            ls = re.split(r"[。，？！\n ]", p)
            sets.append(frozenset(x for x in (ls if n < len(ps) - 1 else ls[:-1]) if len(x) >= 3))
        deck.append(sets)
    count = lambda d: sum(any(c > 1 for c in Counter(x for s in p for x in s).values()) for p in d) / len(d)  # noqa: E731
    real, fake = count(deck), 0
    for _ in range(rounds):
        by = defaultdict(list)
        for p in deck:
            for k, s in enumerate(p):
                by[min(k, 11)].append(s)
        for v in by.values():
            rnd.shuffle(v)
        fake += count([[by[min(k, 11)].pop() for k in range(len(p))] for p in deck]) / rounds
    return real, fake


def compare(name, poems, text):
    rows = measure(poems)
    tens = ten_of(rows)
    v = ratios(rows, tens)
    print(f"\n{name}: {len(poems)} poems, {len(pool(rows, 'a'))} stanza pairs, {len(pool(rows, 'b'))} line pairs, {len(pool(rows, 'q'))} questions used")
    lead = {"a": r"\(a\) neighbouring stanzas open alike", "b": r"\(b\) neighbouring lines equally long", "c": r"\(c\) a question is answered", "d": r"\(d\) ten refrain words[^%]*?openings"}
    row = r" +([\d.]+)% \[[^\]]*\] +([\d.]+)% +([\d.]+) \["
    out = r"[^\n]*\n +exact repeats out"
    for k in "abd":
        check(f"({k}) rate, %", 100 * v[k], printed(text, lead[k] + row, 1), 0.051)
        check(f"({k}) null, %", 100 * v[k + "0"], printed(text, lead[k] + row, 2), 0.051)
        check(f"({k}) times", v["x_" + k], printed(text, lead[k] + row, 3), 0.0051)
        if k != "d":
            check(f"({k}) exact repeats out, times", v[f"x_{k}_out"], printed(text, lead[k] + out + row, 3), 0.0051)
    check("(c) rate, %", 100 * v["c"], printed(text, lead["c"] + row, 1), 0.051)
    check("(c) null by shuffling, %", 100 * shuffled_c(rows, 60), printed(text, lead["c"] + row, 2), 0.4)
    check("(a) control ratio", v["echo"], printed(text, r"control ratio ([\d.]+)"), 0.0051)
    free = [x for x in pool(rows, "b") if not set(x[4]) & set(x[5])]
    check("(b) no shared character, equally long, %", 100 * sum(x[1] == x[2] for x in free) / len(free), printed(text, r"without a shared character \([^)]*\): equally long ([\d.]+)%"), 0.051)
    check("(b) no shared character, null by shuffling, %", 100 * shuffled_free(rows, 5), printed(text, r"without a shared character[^\n]*?null ([\d.]+)%"), 0.3)
    check("(c) matched statements, %", 100 * v["c_s"], printed(text, r"matched statements taken up ([\d.]+)%"), 0.051)
    check("(c) matched statements, exact repeats out, %", 100 * v["c_s_out"], printed(text, r"exact repeats out ([\d.]+)% \[[^\]]*\], ratio"), 0.051)
    check("(d) of the other lines, %", 100 * v["d_other"], printed(text, r"the ten open ([\d.]+)%"), 0.051)
    return rows, tens, v


def intervals(rows, tens, v, text):
    """leave one of 40 blocks of poems out at a time: an interval that does not come from resampling"""
    K, n = 40, len(rows)
    left = [ratios([r for i, r in enumerate(rows) if (i // 2) % K != k], tens) for k in range(K)]
    pats = {"x_a": r"\(a\) neighbouring stanzas[^\]]*\] +[\d.]+% +", "x_b": r"\(b\) neighbouring lines[^\]]*\] +[\d.]+% +", "x_d": r"\(d\) ten refrain[^\]]*\] +[\d.]+% +",
            "echo": r"control ratio ", "x_c_s": r"matched statements taken up [^\]]*\], ratio ", "x_d_other": r"of the other lines, ratio "}
    print(f"\nintervals, leaving out one of {K} blocks at a time ({n} poems):")
    for k, p in pats.items():
        m = sum(x[k] for x in left) / K
        se = math.sqrt((K - 1) / K * sum((x[k] - m) ** 2 for x in left))
        lo, hi = printed(text, p + r"[\d.]+ \[([\d.]+), ([\d.]+)\]", 1), printed(text, p + r"[\d.]+ \[([\d.]+), ([\d.]+)\]", 2)
        check(f"{k} lower end", v[k] - 1.96 * se, lo, max(0.02, 0.35 * (hi - lo)))
        check(f"{k} upper end", v[k] + 1.96 * se, hi, max(0.02, 0.35 * (hi - lo)))


on, off = read("poems-on.jsonl.gz"), read("poems-off.jsonl.gz")
rows, tens, v = compare("ON", on, MAIN)
intervals(rows, tens, v, MAIN)
compare("OFF", off, OFFS)

print("\nsecondary, ON")
q = pool(rows, "q")
check("the hint's plain rule after questions, %", 100 * v["plain"], printed(S3, r"hint's plain rule[^:]*: ([\d.]+)%"), 0.051)
check("   after matched statements, %", 100 * v["plain_s"], printed(S3, r"hint's plain rule[^:]*: [^\]]*\], matched statements ([\d.]+)%"), 0.051)
lines = pool(rows, "lines")
check("questions", sum(x[0] for x in lines), printed(S3, r"(\d+) questions in \d+ complete lines"), 0)
check("complete lines", len(lines), printed(S3, r"\d+ questions in (\d+) complete lines"), 0)
check("poems that ask, %", 100 * sum(any(x[0] for x in r["lines"]) for r in rows) / len(rows), printed(S3, r"([\d.]+)% of poems ask"), 0.051)
b = pool(rows, "b")
for what, i in (("open alike", 0), ("end alike", -1)):
    check(f"neighbouring lines {what}, %", 100 * sum(x[4][i] == x[5][i] for x in b) / len(b), printed(S1, rf"\n   {what}: ([\d.]+)%"), 0.051)
    check("   null, %", 100 * expected([(x[0], x[4][i], x[5][i], 1.0) for x in b]), printed(S1, rf"\n   {what}: [^\]]*\], null ([\d.]+)%"), 0.051)
check("the same line twice in a row, %", 100 * v["b_same"], printed(S1, r"same line twice in a row: ([\d.]+)%"), 0.051)
row3 = [p for p, (_, sts) in enumerate(on) if any(sts[k][0][0][0] == sts[k + 1][0][0][0] == sts[k + 2][0][0][0] for k in range(len(sts) - 2))]
check("three stanzas in a row, % of poems", 100 * len(row3) / len(on), printed(S1, r"three stanzas in a row open alike in ([\d.]+)%"), 0.051)
print(f"   the first three such seeds: {[FIRST + p for p in row3[:3]]}")
for name, poems in (("ON", on), ("OFF", off)):
    real, fake = refrain(poems, 20)
    check(f"{name}, poems with a line that returns, %", 100 * real, printed(S5, name + r": ([\d.]+)%"), 0.051)
    check("   stanzas re-dealt, %", 100 * fake, printed(S5, name + r": [^\]]*\] of poems have one; stanzas re-dealt across poems ([\d.]+)%"), 0.3)
op = Counter(ch for r in rows for _, ch in r["open"])
for ch, c in op.most_common(10):
    check(f"stanza openings with {ch}", c, printed(S4, rf"\n   {ch} +(\d+)"), 0)

print("\nstock generate() on poems picked at random from the saved sets")
sys.path.insert(0, os.path.dirname(os.path.dirname(RUN)))
from tools.common import load, poem  # noqa: E402

model = load(threads=1)
picks = [rnd.randrange(len(on)) for _ in range(12)]
same = sum(poem(model, FIRST + p) == on[p][0] for p in picks)
W, keep = model.W, model.W["pointer.q"]
check("with the pointer, of 12", same, 12, 0)


class NoCopy(type(model)):
    """the pointer's part of the probability handed back to the vocabulary, in proportion"""

    def forward(self, ids, cache=None):
        import torch
        parts = {}
        p = super().forward(ids, parts).exp()
        copied = torch.zeros_like(p).scatter_add_(2, ids[:, None, :].expand(-1, ids.shape[1], -1), parts["copy"])
        own = (p - copied).clamp_min(0)
        return (own / own.sum(-1, keepdim=True)).log()


bare = NoCopy.load(os.path.expanduser("~/Projects/daughter-eim1/weights/daughter-eim1"))
check("without the pointer, of 12", sum(poem(bare, FIRST + p) == off[p][0] for p in picks), 12, 0)
print("\ncrosscheck: " + ("all agree" if not bad else f"{bad} DIFFER"))
sys.exit(1 if bad else 0)
