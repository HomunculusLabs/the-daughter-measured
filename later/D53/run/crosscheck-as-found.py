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
bad = 0


def line(what, mine, theirs, tol):
    global bad
    ok = abs(mine - theirs) <= tol
    bad += not ok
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

# ---------- the odds on the first 10,000 poems, read by stock forward() ----------
SUB = 10_000
assert f"the first {SUB} poems alone" in out
part = poems[:SUB]
fsub = [p for p in part if "貓" not in p]
col = [Counter(p[j] for p in fsub) for j in range(80)]
hit, hit0, w1, w0, total = Counter(), Counter(), 0.0, 0.0, 0.0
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
            if p[t] == "貓":
                break
            w += p[t] not in NOWORD
            for g, s in GROUPS:
                n[g] += p[t] in s
row = re.search(r"the first 10000 poems alone .*", out).group(0)
line("odds, first 10,000 poems, expected cats", total, float(re.search(r"expected cats ([\d.]+)", row).group(1)), 0.0002)
for g, _ in GROUPS:
    line(f"odds, first 10,000 poems, {g} before", (hit[g] / w1) / (hit0[g] / w0), float(re.search(rf"{g} ([\d.]+)", row).group(1)), 0.0002)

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
print("ALL AGREE" if not bad else f"{bad} DIFFER")
