"""crosscheck.py — recounts D53's main numbers from the saved poems. Shares no code with analyze.py: the poems are strings, the counting is
plain Python, and every odds comes from stock Daughter.forward().

    python crosscheck.py      prints its own number next to the one in output.txt and says AGREES or DIFFERS
"""
import gzip
import json
import os
import re
import sys
from collections import Counter

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.expanduser("~/Projects/daughter-eim1"))
import torch  # noqa: E402
from daughter import Daughter  # noqa: E402

torch.set_num_threads(1)
torch.set_grad_enabled(False)
m = Daughter.load(os.path.expanduser("~/Projects/daughter-eim1/weights/daughter-eim1"))
CAT = m.id["貓"]
out = open(os.path.join(HERE, "output.txt"), encoding="utf8").read()
GROUPS = [("aging", set("白髮老霜絲頭")), ("kinship", set("姊妹姐娘女親家")), ("time", set("年歲昔今")), ("winter", set("冬雪寒")), ("wine", set("酒滴醉"))]
NOWORD = set("~。，？！\n ＊貓")
bad = checked = 0


def line(what, mine, theirs, tol):
    global bad, checked
    ok = abs(mine - theirs) <= tol
    bad += not ok
    checked += 1
    print(f"{'AGREES ' if ok else 'DIFFERS'} {what}: {mine:.4f} here, {theirs} in output.txt")


def found(pattern, k=1):
    r = re.search(pattern, out)
    assert r, pattern
    return float(r.group(k).replace("%", ""))


poems = [json.loads(x)[1:] for x in gzip.open(os.path.join(HERE, "poems.jsonl.gz"), "rt", encoding="utf8")]
assert all(len(p) == 80 for p in poems)
free = [p for p in poems if "貓" not in p]
cats = [(i, p.index("貓")) for i, p in enumerate(poems) if "貓" in p]
line("cat poems", len(cats), found(r"G4 first cats written (\d+),"), 0)

# how often every character stands at every place of a cat-free poem
column = [Counter(p[j] for p in free) for j in range(80)]


def upto(chars, inside=True):
    """Cumulated over places: mean number of these characters among the first t characters of a cat-free poem."""
    acc, r = 0, [0.0]
    for c in column:
        acc += sum(n for ch, n in c.items() if (ch in chars) == inside)
        r.append(acc / len(free))
    return r


words_free = upto(NOWORD, inside=False)
base = {g: upto(s) for g, s in GROUPS}


def count(text, s):
    return sum(ch in s for ch in text)


def words(text):
    return sum(ch not in NOWORD for ch in text)


# ---------- the written cats, before and after ----------
for g, s in GROUPS:
    a, w = sum(count(poems[i][:t], s) for i, t in cats), sum(words(poems[i][:t]) for i, t in cats)
    a0, w0 = sum(base[g][t] for _, t in cats), sum(words_free[t] for _, t in cats)
    line(f"dice before, {g}, ratio", (a / w) / (a0 / w0), found(rf"dice   {g} +ratio ([\d.]+)"), 0.0051)
    a, w = sum(count(poems[i][t + 1:], s) for i, t in cats), sum(words(poems[i][t + 1:]) for i, t in cats)
    a0, w0 = sum(base[g][80] - base[g][t + 1] for _, t in cats), sum(words_free[80] - words_free[t + 1] for _, t in cats)
    line(f"dice after, {g}, ratio", (a / w) / (a0 / w0), found(rf"  {g} +\d+ / [\d.]+, ratio ([\d.]+)"), 0.0051)

# ---------- [recovery: partners = the other cat-free poems cut at the same place that end on the same character ----------
# The six counts of a text (words, then the five groups) are packed into one integer, 10^8 apart, so whole pages can be added up at once.
B = 10 ** 8
VAL = {ch: (ch not in NOWORD) + sum(B ** (k + 1) * (ch in s) for k, (_, s) in enumerate(GROUPS)) for ch in m.vocab}


def unpack(code):
    return [code // B ** k % B for k in range(6)]


total_ = [sum(VAL[ch] for ch in p) for p in free]
sofar = [0] * len(free)
cell_n, cell_b, cell_a = ([Counter() for _ in range(80)] for _ in range(3))
for j in range(80):
    n_, b_, a_ = cell_n[j], cell_b[j], cell_a[j]
    for i, p in enumerate(free):
        k, v, c = (p[j - 1] if j else "~"), VAL[p[j]], sofar[i]
        n_[k] += 1
        b_[k] += c                                          # what stands before character j
        a_[k] += total_[i] - c - v                          # what stands after it
        sofar[i] = c + v


def partners(p, j, side):
    """Mean counts over the partners of page p cut before character j; p itself does not count."""
    k, own = (p[j - 1] if j else "~"), "貓" not in p
    n = cell_n[j][k] - own
    code = (cell_b if side == "before" else cell_a)[j][k]
    if own:
        code -= sum(VAL[ch] for ch in (p[:j] if side == "before" else p[j + 1:]))
    return [x / n for x in unpack(code)] if n else None


for side in ("before", "after"):
    mine, ctrl = [0] * 6, [0.0] * 6
    for i, t in cats:
        q = partners(poems[i], t, side)
        if q:
            for k, x in enumerate(unpack(sum(VAL[ch] for ch in (poems[i][:t] if side == "before" else poems[i][t + 1:])))):
                mine[k] += x
                ctrl[k] += q[k]
    for k, (g, _) in enumerate(GROUPS):
        pat = rf"dice, same last character, {g} +ratio ([\d.]+)" if side == "before" else rf"after them, against such pages: .*?{g} \d+ found, ratio ([\d.]+)"
        line(f"dice {side}, same last character, {g}", (mine[k + 1] / mine[0]) / (ctrl[k + 1] / ctrl[0]), found(pat), 0.0051)
# recovery]

# ---------- the odds on the first 10,000 poems, read by stock forward() ----------
SUB = 10_000
assert f"the first {SUB} poems alone" in out
part = poems[:SUB]
fsub = [p for p in part if "貓" not in p]
col = [Counter(p[j] for p in fsub) for j in range(80)]
hit, hit0, w1, w0, total = Counter(), Counter(), 0.0, 0.0, 0.0
page, mate = [0.0] * 6, [0.0] * 6                           # [recovery: the same with partners recovery]
cum0 = {}
for g, s in GROUPS + [("words", None)]:
    acc, r = 0, [0.0]
    for c in col:
        acc += sum(n for ch, n in c.items() if (ch in s if s else ch not in NOWORD))
        r.append(acc / len(fsub))
    cum0[g] = r
for a in range(0, SUB, 100):
    x = torch.tensor([m.encode("~" + p[:79]) for p in part[a:a + 100]])
    lp = m.forward(x)
    lp[..., 1] = -torch.inf
    odds = (lp / 0.85).softmax(-1)[..., CAT].tolist()
    for p, o in zip(part[a:a + 100], odds):
        n, w = dict.fromkeys((g for g, _ in GROUPS), 0), 0
        for t in range(80):                                 # o[t]: the chance that character t is a cat, given characters 0..t-1
            total += o[t]
            w1 += o[t] * w
            w0 += o[t] * cum0["words"][t]
            for g, _ in GROUPS:
                hit[g] += o[t] * n[g]
                hit0[g] += o[t] * cum0[g][t]
            q = partners(p, t, "before")                    # [recovery
            if q:
                for k, x in enumerate([w] + [n[g] for g, _ in GROUPS]):
                    page[k] += o[t] * x
                    mate[k] += o[t] * q[k]                  # recovery]
            if p[t] == "貓":
                break
            w += p[t] not in NOWORD
            for g, s in GROUPS:
                n[g] += p[t] in s
row = re.search(r"the first 10000 poems alone \(for crosscheck.*", out).group(0)
line("odds, first 10,000 poems, expected cats", total, float(re.search(r"expected cats ([\d.]+)", row).group(1)), 0.0002)
for g, _ in GROUPS:
    line(f"odds, first 10,000 poems, {g} before", (hit[g] / w1) / (hit0[g] / w0), float(re.search(rf"{g} ([\d.]+)", row).group(1)), 0.0002)
# [recovery
row = re.search(r"the first 10000 poems alone with partners .*", out).group(0)
for k, (g, _) in enumerate(GROUPS):
    line(f"odds, first 10,000 poems, {g} before, same last character", (page[k + 1] / page[0]) / (mate[k + 1] / mate[0]),
         float(re.search(rf"{g} ([\d.]+)", row).group(1)), 0.0002)
# recovery]

# ---------- the twins: recounted, and some of them written again step by step with stock forward() and torch.multinomial ----------
twins = [json.loads(x) for x in gzip.open(os.path.join(HERE, "twins.jsonl.gz"), "rt", encoding="utf8")]
rate = {}
for k, arm in enumerate(("CAT", "OWN", "RARE")):
    for g, s in GROUPS:
        rate[arm, g] = sum(count(t[3 + k][t[2]:], s) for t in twins) / sum(words(t[3 + k][t[2]:]) for t in twins)
exp = {g: sum(base[g][80] - base[g][t[2]] for t in twins) / sum(words_free[80] - words_free[t[2]] for t in twins) for g, _ in GROUPS}
for g, _ in GROUPS:
    line(f"twins, {g}, the cat's part", rate["CAT", g] / rate["OWN", g], found(rf"after {g} +ratio ([\d.]+)"), 0.0051)
    r = re.search(rf"  {g} +([\d.]+) \[[^\]]*\]  =  ([\d.]+) \[[^\]]*\]  x  ([\d.]+) \[[^\]]*\]   \| ([\d.]+)", out)
    line(f"twins, {g}, against cat-free pages", rate["CAT", g] / exp[g], float(r.group(1)), 0.0051)
    line(f"twins, {g}, the page's part", rate["OWN", g] / exp[g], float(r.group(2)), 0.0051)
    line(f"twins, {g}, against a rare word", rate["CAT", g] / rate["RARE", g], float(r.group(4)), 0.0051)
# [recovery
ctrl = [0.0] * 6
for t in twins:
    q = partners(poems[t[1] - 53_000_001], t[2] - 1, "after")
    ctrl = [a + b for a, b in zip(ctrl, q or [0] * 6)]
for k, (g, _) in enumerate(GROUPS):
    line(f"twins, {g}, the page's part, same last character", rate["OWN", g] / (ctrl[k + 1] / ctrl[0]),
         found(rf"  same last character, {g} +[\d.]+ \[[^\]]*\]  =  ([\d.]+)"), 0.0051)
# recovery]
same = 0
some = twins[:: len(twins) // 12][:12]
for t in some:
    for k in range(3):
        g = torch.Generator().manual_seed(t[0])
        text, target = "~", t[3 + k]
        for i in range(80):
            lp = m.forward(torch.tensor([m.encode(text)]))[0, -1]
            lp[1] = -torch.inf
            p = (lp / 0.85).softmax(-1)
            if i == t[2] - 1:
                p[CAT] = 0
            c = m.vocab[int(torch.multinomial(p, 1, generator=g))]
            if i < t[2] - 1:
                c = poems[t[1] - 53_000_001][i]
            elif i == t[2] - 1 and k != 1:
                c = target[i]
            text += c
        same += text[1:] == target
line("twins written again by stock forward() and torch.multinomial, of 36", same, 36, 0)

# ---------- [recovery: the exploratory part of output.txt ----------
from math import log  # noqa: E402

AGE = GROUPS[0][1]
saved = torch.load(os.path.join(HERE, "odds.pt"))[torch.tensor(["貓" not in p for p in poems])]
cell, aged, N = {}, [0] * len(free), 0
for j in range(80):
    col_ = saved[:, j].double().log().tolist()
    for i, p in enumerate(free):
        y, a = col_[i], aged[i]
        c = cell.setdefault((j, p[j - 1] if j else "~"), [0, 0.0, 0.0, 0, 0, 0.0])
        c[0] += 1
        c[1] += y
        c[2] += y * y
        c[3] += a
        c[4] += a * a
        c[5] += a * y
        if p[j] in AGE:
            aged[i] = a + 1


def inside(key):
    """Sum of squares of the log odds left inside the groups."""
    g_ = {}
    for k, c in cell.items():
        x = g_.setdefault(key(k), [0, 0.0, 0.0])
        for q in range(3):
            x[q] += c[q]
    return sum(syy - sy * sy / n for n, sy, syy in g_.values())


whole = inside(lambda k: 0)
say = sum(c[5] - c[3] * c[1] / c[0] for c in cell.values())
saa = sum(c[4] - c[3] ** 2 / c[0] for c in cell.values())
R = r"variance of the log odds of 貓 .*place ([\d.]+)%, by the last character ([\d.]+)%, by both together ([\d.]+)%; the number of aging characters on the page adds ([\d.]+)%"
for k, (name, v) in enumerate((("the place", 1 - inside(lambda k: k[0]) / whole), ("the last character", 1 - inside(lambda k: k[1]) / whole),
                               ("both", 1 - inside(lambda k: k) / whole), ("aging characters on top", say * say / saa / whole)), 1):
    line(f"share of the variance of the log odds, {name}, %", 100 * v, found(R, k), 0.0051 if k == 4 else 0.051)

WHERE = "時裏這那上前中間頭裡下後處里邊面"
r = re.search(r"  where-words +right after +cat +(\d+), own +(\d+), rare +(\d+)", out)
q = re.search(r"  雪 +within 10 +cat +(\d+), own +(\d+), rare +(\d+)", out)
for k, arm in enumerate(("CAT", "OWN", "RARE")):
    line(f"where-words right after, {arm}", sum(t[3 + k][t[2]:][:1] in tuple(WHERE) for t in twins), float(r.group(k + 1)), 0)
    line(f"雪 within 10 characters after, {arm}", sum(t[3 + k][t[2]:t[2] + 10].count("雪") for t in twins), float(q.group(k + 1)), 0)
line("written first cats with a where-word right after, new", sum(poems[i][t + 1:t + 2] in tuple(WHERE) for i, t in cats), found(r"the new cats: a where-word right after (\d+) of 56"), 0)
known = []
for f in ("wave2-D08/corpus-fresh", "wave4-D26/corpus", "wave5-D40/corpus", "wave5-D41/corpus", "wave5-D42/poems-on", "wave5-D42/poems-fresh-on", "wave6-D47/poems-fresh-on"):
    known += [p for p in map(json.loads, gzip.open(os.path.join(os.path.dirname(HERE), f"20261224-{f}.jsonl.gz"), "rt", encoding="utf8")) if "貓" in p]
line("known first cats", len(known), found(r"right after \d+ of (\d+): 樂"), 0)
line("known first cats with a where-word right after", sum(p.split("貓")[1][:1] in tuple(WHERE) and p.split("貓")[1] != "" for p in known), found(r"\(runs D08 to D47\): a where-word right after (\d+) of"), 0)

# the cat's tags taken out in a fresh Daughter with an edited copy of the weights
IDS = [m.id[c] for c in WHERE]
for tags, name in (((), "貓"), ((88,), r"貓 without living beings \(row 88\)"), ((89,), r"貓 without house and street \(row 89\)"), ((88, 89), "貓 without both")):
    W2 = {k: v.clone() for k, v in m.W.items()}
    for x in tags:
        W2["descriptors"][x, CAT] = 0
    m2 = Daughter(W2, {"config": m.c, "vocab": m.vocab})
    by = {}
    for t in twins:
        by.setdefault(t[2], []).append(m.encode("~" + t[3][:t[2]]))
    s_ = 0.0
    for x in by.values():
        lp = m2.forward(torch.tensor(x))[:, -1]
        lp[:, 1] = -torch.inf
        s_ += float((lp / 0.85).softmax(-1)[:, IDS].sum())
    line(f"where-words right after {name}, %".replace("\\", ""), 100 * s_ / len(twins), found(rf"  right after {name} +([\d.]+)%"), 0.051)
# recovery]
print(f"{checked - bad} of {checked} numbers agree" + ("" if bad else ": ALL AGREE"))
