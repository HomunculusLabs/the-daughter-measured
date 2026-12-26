"""D39 cross-check, second part: the exploratory numbers the brief leans on, sharing no code with extra.py or extra2.py.

Same route as crosscheck.py: one Daughter, her dictionaries swapped by hand; labels, places and shares worked out character
by character in plain Python on the saved text.

  nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python crosscheck2.py 2>/dev/null | tee crosscheck2.txt"""
import gzip
import json
import os
import random
import re
import sys

sys.dont_write_bytecode = True
RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN))
sys.path.insert(0, LANE)
import torch  # noqa: E402
from tools.common import load  # noqa: E402

torch.set_grad_enabled(False)
sys.stdout.reconfigure(line_buffering=True)
m = load(threads=1)
OUT = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()
bad = 0


def check(name, mine, printed, tol=0.0):
    global bad
    digits = len(printed.split(".")[1]) if "." in printed else 0
    ok = abs(mine - float(printed.replace(",", ""))) <= max(tol, 0.5 * 10 ** -digits) + 1e-9
    bad += not ok
    print(f"{'agree ' if ok else 'DIFFER'}  {name}: here {mine:.{digits + 2}f}, output.txt {printed}")


def grab(pattern):
    hit = re.search(pattern, OUT, re.M)
    assert hit, pattern
    return hit.groups()


def texts(name):
    with gzip.open(os.path.join(RUN, name), "rt", encoding="utf8") as f:
        return [ln.rstrip("\n").replace("⏎", "\n") for ln in f]


W = m.W
TI, TO = (W["input.meaning"] @ W["descriptors"]).T, (W["output.meaning"] @ W["descriptors"]).T
OI, OO = W["input.word"].T.clone(), W["output.word"].T.clone()
BIAS, NONE = W["bias"].clone(), torch.zeros_like(TI)
FULL_E, FULL_U = m.embed, m.unembed
SIGNS = "~。，？！\n "
GROUPS = ["~。\n？！", "， ", "裏裡"]
NINE = [m.id[c] for g in GROUPS for c in g]


def averaged(x):
    x = x.clone()
    for g in GROUPS:
        idx = [m.id[c] for c in g]
        x[idx] = sum(x[i] for i in idx) / len(idx)
    return x


def keep(x, chars, inside):
    """own vectors kept only for characters outside (inside=False) or inside (True) the list"""
    mask = torch.zeros(len(x), 1, dtype=x.dtype)
    mask[chars] = 1
    return x * (mask if inside else 1 - mask)


def lnp(poems, e, u, bias=BIAS):
    """ln P of each of the 80 written characters of every poem, as nested lists"""
    m.embed, m.unembed, W["bias"] = e, u, bias
    out = []
    for a in range(0, len(poems), 100):
        ids = torch.tensor([m.encode(p) for p in poems[a:a + 100]])
        out += m.forward(ids[:, :-1]).gather(2, ids[:, 1:, None])[..., 0].tolist()
    m.embed, m.unembed, W["bias"] = FULL_E, FULL_U, BIAS
    return out


def rows_of(poems):
    f = lnp(poems, FULL_E, FULL_U)
    t, c, o = lnp(poems, OI, OO), lnp(poems, FULL_E, FULL_U, torch.zeros_like(BIAS)), lnp(poems, TI, TO)
    rows = []
    for j, p in enumerate(poems):
        place = 0
        for k in range(80):
            place += 1
            h = (f[j][k] - t[j][k], f[j][k] - c[j][k], f[j][k] - o[j][k])
            best = max(h)
            rows.append(dict(j=j, k=k, c=p[k + 1], prev=p[k], place=place, h=h, v="nobody" if best <= 0 else ("dictionary", "census", "self")[h.index(best)]))
            if p[k + 1] == "~":
                place = 0
    return f, rows


def pc(sel, v="self"):
    sel = list(sel)
    return 100 * sum(r["v"] == v for r in sel) / len(sel)


print("E1, E2, E5 on the 2,000 poems of the main run")
P = texts("corpus-intact.txt.gz")
f, R = rows_of(P)
selfs = [r for r in R if r["v"] == "self"]
x = grab(r"^signs are (\S+)% \[.*?\] of the text and hold (\S+)% ")
check("signs, share of text", 100 * sum(r["c"] in SIGNS for r in R) / len(R), x[0])
check("signs, share of self-voice", 100 * sum(r["c"] in SIGNS for r in selfs) / len(selfs), x[1])
x = grab(r"^self-share among signs (\S+)% \[.*?\], among words (\S+)% ")
check("self-share among signs", pc(r for r in R if r["c"] in SIGNS), x[0])
check("self-share among words", pc(r for r in R if r["c"] not in SIGNS), x[1])
x = grab(r"^~ ⏎ ␣ alone are (\S+)% \[.*?\] of the text and hold (\S+)% ")
check("~ ⏎ ␣, share of text", 100 * sum(r["c"] in "~\n " for r in R) / len(R), x[0])
check("~ ⏎ ␣, share of self-voice", 100 * sum(r["c"] in "~\n " for r in selfs) / len(selfs), x[1])
x = grab(r"^a sign right after a sign: (\S+)% \[.*?\] of the text, (\S+)% ")
check("sign after sign, share of text", 100 * sum(r["c"] in SIGNS and r["prev"] in SIGNS for r in R) / len(R), x[0])
check("sign after sign, share of self-voice", 100 * sum(r["c"] in SIGNS and r["prev"] in SIGNS for r in selfs) / len(selfs), x[1])

same = [c for c in m.vocab if any(torch.equal(W["descriptors"][:, m.id[c]], W["descriptors"][:, m.id[d]]) for d in m.vocab if d != c)]
print(f"{'agree ' if set(same) == set(''.join(GROUPS)) else 'DIFFER'}  characters with a twin in the table: {len(same)}")
bad += set(same) != set("".join(GROUPS))
common = {}
for r in R:
    if r["c"] not in SIGNS:
        common[r["c"]] = common.get(r["c"], 0) + 1
words9 = [m.id[c] for c in sorted(common, key=lambda c: -common[c])[:9]]
VAR = {"the groups averaged (she cannot tell twins apart)": (TI + averaged(OI), TO + averaged(OO)),
       "own vectors gone from the nine only": (TI + keep(OI, NINE, False), TO + keep(OO, NINE, False)),
       "own vectors gone from the other 375 only": (TI + keep(OI, NINE, True), TO + keep(OO, NINE, True)),
       "own vectors gone from her nine most common words only": (TI + keep(OI, words9, False), TO + keep(OO, words9, False))}
whole = sum(r["h"][2] for r in R) / len(R)
for name, (e, u) in VAR.items():
    g = lnp(P, e, u)
    h = [[a - b for a, b in zip(p, q)] for p, q in zip(f, g)]
    mean = sum(map(sum, h)) / len(R)
    x = grab(r"^   " + re.escape(name) + r" +([+-]\S+) \[.*?\] +(\S+)% ")
    check(name, mean, x[0])
    check("   share of all own vectors", 100 * mean / whole, x[1])
    if name.startswith("the groups"):
        for c, s in (("~", "~"), ("\n", "⏎")):
            at = [r for r in R if r["c"] == c]
            a, b = sum(r["h"][2] for r in at) / len(at), sum(h[r["j"]][r["k"]] for r in at) / len(at)
            y = grab(r"^   " + s + r" \( *[\d,]+\) +([+-]\S+) \[.*?\] +([+-]\S+) \[.*?\] +(\S+)% ")
            for what, mine, there in zip(("all own vectors gone", "groups averaged", "share"), (a, b, 100 * b / a), y):
                check(f"   at {s}, {what}", mine, there)

first, later = [r for r in R if r["place"] == 1 and r["c"] not in SIGNS], [r for r in R if r["place"] >= 6 and r["c"] not in SIGNS]
part = OUT[OUT.index("E5. FIRST CHARACTERS, WORDS ONLY"):]
for name, sel in (("first character", first), ("6 and later", later)):
    x = re.search(rf"^   {name} +[\d,]+   dictionary (\S+)% .*?census (\S+)% .*?self (\S+)% ", part, re.M).groups()
    for v, there in zip(("dictionary", "census", "self"), x):
        check(f"words, {name}, {v}", pc(sel, v), there)
n1, n6, s1 = {}, {}, {}
for r in first:
    n1[r["c"]] = n1.get(r["c"], 0) + 1
    s1[r["c"]] = s1.get(r["c"], 0) + (r["v"] == "self")
for r in later:
    n6.setdefault(r["c"], []).append(r["v"])
use = [c for c in n1 if len(n6.get(c, [])) >= 20]
for v in ("dictionary", "census", "self"):
    here = 100 * sum(r["v"] == v for r in first if r["c"] in use) / sum(n1[c] for c in use)
    there = 100 * sum(n1[c] * n6[c].count(v) / len(n6[c]) for c in use) / sum(n1[c] for c in use)
    x = grab(rf"^      {v} +(\S+)% on the first character, (\S+)% later")
    check(f"same words, {v}, first", here, x[0])
    check(f"same words, {v}, later", there, x[1])
ten = sorted(s1, key=lambda c: -s1[c])[:10]
x = grab(r"^   ten openers hold (\S+)% of the self-voice there: (.*)$")
check("ten openers", 100 * sum(s1[c] for c in ten) / sum(s1.values()), x[0])
x = grab(r"^   without these ten: first character (\S+)% \[.*?\], 6 and later (\S+)% ")
check("without them, first", pc(r for r in first if r["c"] not in ten), x[0])
check("without them, later", pc(r for r in later if r["c"] not in ten), x[1])

print("\nE6 on D26's poems")
with gzip.open(os.path.join(LANE, "runs", "20261224-wave4-D26", "corpus.jsonl.gz"), "rt", encoding="utf8") as fh:
    old = [t for t in map(json.loads, fh) if "疼" in t[1:]]
_, Q = rows_of(old)
for name, sel in (("疼 itself", [r for r in Q if r["c"] == "疼"]), ("你 right after 疼", [r for r in Q if r["c"] == "你" and r["prev"] == "疼"])):
    x = grab(rf"^   {name} +(\d+)   dictionary (\S+)%, census (\S+)%, self (\S+)%, nobody (\S+)%")
    check(f"{name}, times", len(sel), x[0])
    for v, there in zip(("dictionary", "census", "self", "nobody"), x[1:]):
        check(f"{name}, {v}", pc(sel, v), there)

print("\nE8 on the 6,000 fresh poems")
P = texts("corpus-fresh.txt.gz")
f, R = rows_of(P)
x = grab(r"^mix on the fresh poems: dictionary (\S+)%, census (\S+)%, self (\S+)%, nobody (\S+)%")
for v, there in zip(("dictionary", "census", "self", "nobody"), x):
    check(f"fresh mix, {v}", pc(R, v), there)
first, later = [r for r in R if r["place"] == 1 and r["c"] not in SIGNS], [r for r in R if r["place"] >= 6 and r["c"] not in SIGNS]
by = {}
for r in first:
    by.setdefault(r["c"], []).append(r["v"] == "self")
rate = {c: sum(v) / len(v) for c, v in by.items() if len(v) >= 20}
names = [c for c in rate if c in "聲影梨枝衣紙歌答返月暖樂等盈聽玉點"]
gap = lambda ns: sum(rate[c] for c in ns) / len(ns) - sum(v for c, v in rate.items() if c not in ns) / (len(rate) - len(ns))  # noqa: E731
x = grab(r"^mean self-share on the first character: names (\S+)%, other openers (\S+)%, difference (\S+) points; .* p (\S+) ->")
check("names", 100 * sum(rate[c] for c in names) / len(names), x[0])
check("other openers", 100 * sum(v for c, v in rate.items() if c not in names) / (len(rate) - len(names)), x[1])
check("difference", 100 * gap(names), x[2])
order = sorted(rate, key=lambda c: float(BIAS[0, m.id[c]]))
thirds = [[c for k, c in enumerate(order) if k * 3 // len(order) == q] for q in range(3)]
random.seed(39)
null = [gap([c for t in thirds for c in random.sample(t, sum(c in names for c in t))]) for _ in range(20000)]
mu = sum(null) / len(null)
check("p of the difference", sum(abs(z - mu) >= abs(gap(names) - mu) for z in null) / len(null), x[3], 0.015)
ten = "知歲風答衣盈返明暖聞"
x = grab(r"^E8b\. .*: first character (\S+)% of \d+, 6 and later (\S+)% of \d+; all other words (\S+)% and (\S+)%")
for name, sel, there in (("ten openers, first", [r for r in first if r["c"] in ten], x[0]), ("ten openers, later", [r for r in later if r["c"] in ten], x[1]),
                         ("other words, first", [r for r in first if r["c"] not in ten], x[2]), ("other words, later", [r for r in later if r["c"] not in ten], x[3])):
    check(name, pc(sel), there)
g = lnp(P, TI + averaged(OI), FULL_U)
for name, sel in (("the ten openers of E5", [r for r in first if r["c"] in ten]), ("all words", first)):
    a, b = sum(r["h"][2] for r in sel) / len(sel), sum(f[r["j"]][r["k"]] - g[r["j"]][r["k"]] for r in sel) / len(sel)
    x = grab(rf"^   {name} +[\d,]+   (\S+) / (\S+)   (\d+)%")
    for what, mine, there in zip(("own vectors gone", "averaged, reading side", "share"), (a, b, 100 * b / a), x):
        check(f"{name}, {what}", mine, there)
print(f"\n{bad} disagreements")
