"""D53, exploratory questions X1 to X4 (PREREG.md, entries of 2026-12-25 10:33 and 10:36; guesses were logged there first). They cannot
change the verdict.

    python extra.py        reads the saved corpus, odds and twins; prints, and writes nothing
"""
import gzip
import json
import math
import os
import re
import sys
import time

sys.dont_write_bytecode = True
RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN))
sys.path.insert(0, LANE)
from tools.common import load  # noqa: E402

import torch  # noqa: E402

torch.set_grad_enabled(False)
T0 = time.time()
LEN, NV, TEMP, SEED = 80, 384, 0.85, 20261225
m = load(threads=1)
V, ID, W = m.vocab, m.id, m.W
CAT = ID["貓"]
MARKS = "~。，？！\n "
GROUPS = {"aging": "白髮老霜絲頭", "kinship": "姊妹姐娘女親家", "time": "年歲昔今", "winter": "冬雪寒", "wine": "酒滴醉"}
STEP = torch.arange(LEN)


def tab(chars):
    t = torch.zeros(NV, dtype=torch.bool)
    t[[ID[c] for c in chars]] = True
    return t


ISWORD = ~tab(MARKS)
ISWORD[1] = ISWORD[CAT] = False
row = {}
for line in open(os.path.join(LANE, "runs", "20261224-wave2-D15", "sheet.tsv"), encoding="utf8"):
    p = line.rstrip("\n").split("\t")
    if not line.startswith("#") and len(p) > 2 and p[0] in ID:
        for r in p[2].split(","):
            if r:
                row.setdefault(int(r), []).append(p[0])
# the sheet itself, read from the weights: do these rows carry the same characters?
for r in (76, 88, 89):
    assert sorted(row[r]) == sorted(V[int(i)] for i in (W["descriptors"][r] > 0.4).nonzero()[:, 0]), r         # off is slightly below 0, on is 0.7 or more

print("\n" + "=" * 110 + "\nEXPLORATORY (after the verdict; PREREG.md, 10:33). X1. HOW MUCH OF HER ODDS OF A CAT IS THE SLOT?\n" + "=" * 110)
with gzip.open(os.path.join(RUN, "poems.jsonl.gz"), "rt", encoding="utf8") as f:
    ids = torch.tensor([m.encode(json.loads(line)) for line in f])
odds = torch.load(os.path.join(RUN, "odds.pt")).double()
free = ~(ids == CAT).any(1)
ids, odds = ids[free], odds[free]
X, last = ids[:, 1:], ids[:, :LEN]
n = X.numel()


def cells(key, size, y):
    """Values of y minus the mean of their cell."""
    k = key.flatten()
    c = torch.bincount(k, minlength=size).double()
    return y - (torch.bincount(k, weights=y.flatten(), minlength=size) / c.clamp(min=1))[k].view_as(y)


place, both = STEP.expand_as(last), STEP * NV + last
for name, y in (("log odds", odds.log()), ("odds", odds)):
    tot = float((y - y.mean()).pow(2).sum())
    inside = cells(both, LEN * NV, y)
    s = [1 - float(cells(k, z, y).pow(2).sum()) / tot for k, z in ((place, LEN), (last, NV))] + [1 - float(inside.pow(2).sum()) / tot]
    Z = []
    for g in [*GROUPS.values(), None]:
        G = (ISWORD if g is None else tab(g))[X].double()
        Z.append(cells(both, LEN * NV, G.cumsum(1) - G).flatten())          # marked characters before step t, relative to the cell
    Z = torch.stack(Z, 1)
    r = inside.flatten()
    add = []
    for use in (slice(0, 1), slice(0, 5)):
        A = Z[:, use]
        beta = torch.linalg.solve(A.T @ A, A.T @ r)
        add.append(float((A.T @ r) @ beta) / tot)
    print(f"variance of the {name} of 貓 over {n} cat-free pages: explained by the place {s[0]:.1%}, by the last character {s[1]:.1%}, by both together {s[2]:.1%}; "
          f"the number of aging characters on the page adds {add[0]:.2%}, all five groups {add[1]:.2%}")
    if name == "log odds":
        print(f"  one more aging character on the page, same place and same last character: odds x{float(torch.linalg.solve(Z[:, :5].T @ Z[:, :5], Z[:, :5].T @ r)[0].exp()):.2f}")
    del Z
w = odds.sum(0) / odds.sum()
de = last == ID["的"]
print(f"her odds of 貓 right after 的 {float(odds[de].mean()):.2e}, after anything else {float(odds[~de].mean()):.2e}: {float(odds[de].mean() / odds[~de].mean()):.2f} times")
mk = tab(MARKS)[last]
where = {"at the start of a clause (after a mark or at the very beginning)": mk, "right after 的": de, "after another word": ~mk & ~de}
print("where first cats stand, by her odds (share of cat-free pages cut at the same places): "
      + "; ".join(f"{k} {float(odds[v].sum() / odds.sum()):.1%} ({float((v.double().mean(0) * w).sum()):.1%})" for k, v in where.items()))
del ids, odds, X, last, place, both, de, mk

print("\n" + "=" * 110 + "\nX2. IS THE CAT A PLACE? Share of her chances for the next character that goes to the where-words (row 76 of the sheet)\n" + "=" * 110)
with gzip.open(os.path.join(RUN, "twins.jsonl.gz"), "rt", encoding="utf8") as f:
    twins = [json.loads(line) for line in f]
saved = torch.load(os.path.join(RUN, "twins.pt"))
N = len(twins)
tt = torch.tensor([t[2] for t in twins])                                    # the exchanged character is character tt of the poem
arm = {a: torch.tensor([m.encode("~" + t[3 + k]) for t in twins]) for k, a in enumerate(("CAT", "OWN", "RARE"))}
WHERE = tab(row[76])
g = torch.Generator().manual_seed(SEED + 20)
house, living = ([c for c in row[r] if c != "貓"] for r in (89, 88))
print(f"where-words (row 76): {''.join(row[76])}; other house words (row 89): {''.join(house)}; other living beings (row 88): {''.join(living)}")
put = {"HOUSE": torch.tensor([ID[c] for c in house])[torch.randint(len(house), (N,), generator=g)],
       "LIVING": torch.tensor([ID[c] for c in living])[torch.randint(len(living), (N,), generator=g)]}


def nxt(chars):
    """Her chances for the character after `chars` put at place tt, by stock forward()."""
    out = torch.zeros(N, NV, dtype=torch.float64)
    for t in tt.unique().tolist():
        J = (tt == t).nonzero()[:, 0]
        x = arm["CAT"][J, :t + 1].clone()
        x[:, t] = chars[J]
        lp = m.forward(x)[:, -1]
        lp[:, 1] = -torch.inf
        out[J] = (lp / TEMP).softmax(-1)
    return out


stock, D = m.embed, W["descriptors"][:, CAT]
P = {"貓": nxt(torch.full((N,), CAT))}
print(f"stock forward() against the chances saved with the twins: largest difference {float((P['貓'] - saved['NEXT']['CAT']).abs().max()):.1e}")
for name, rows in (("貓 without living beings (row 88)", [88]), ("貓 without house and street (row 89)", [89]), ("貓 without both", [88, 89])):
    d = D.clone()
    d[rows] = 0
    m.embed = stock.clone()
    m.embed[CAT] = W["input.word"][:, CAT] + W["input.meaning"] @ d          # what she reads; the weights stay as they are
    P[name] = nxt(torch.full((N,), CAT))
m.embed = stock
assert torch.equal(stock[CAT], W["input.word"][:, CAT] + W["input.meaning"] @ D) or float((stock[CAT] - W["input.word"][:, CAT] - W["input.meaning"] @ D).abs().max()) < 1e-12
P["another house word"], P["another living being"] = nxt(put["HOUSE"]), nxt(put["LIVING"])
J = torch.arange(N)
own = arm["OWN"][J, tt]
P["her own word"], P["a rare word"] = saved["NEXT"]["OWN"].double(), saved["NEXT"]["RARE"].double()
gb = torch.Generator().manual_seed(SEED)
draws = torch.randint(N, (1000, N), generator=gb)
for name, p in P.items():
    s = p[:, WHERE].sum(1)
    k = ISWORD[own] if name == "her own word" else torch.ones(N, dtype=torch.bool)
    b = ((s * k)[draws].sum(1) / k[draws].sum(1)).sort().values
    print(f"  right after {name:38s} {float(s[k].mean()):6.1%} [{float(b[25]):.1%}, {float(b[974]):.1%}]" + (f"   ({int(k.sum())} pages where it is a word)" if name == "her own word" else ""))
print("  one by one, house words: " + "  ".join(f"{c} {float(P['another house word'][put['HOUSE'] == ID[c]][:, WHERE].sum(1).mean()):.1%}" for c in house))
print("  one by one, living beings: " + "  ".join(f"{c} {float(P['another living being'][put['LIVING'] == ID[c]][:, WHERE].sum(1).mean()):.1%}" for c in living))

print("X2b. the character right after the first cat in the poems she really wrote:")
KNOWN = ("20261224-wave2-D08/corpus-fresh", "20261224-wave4-D26/corpus", "20261224-wave5-D40/corpus", "20261224-wave5-D41/corpus",
         "20261224-wave5-D42/poems-on", "20261224-wave5-D42/poems-fresh-on", "20261224-wave6-D47/poems-fresh-on")
for name, files in (("the new cats", [os.path.join(RUN, "poems.jsonl.gz")]), ("the cats known before (runs D08 to D47)", [os.path.join(LANE, "runs", f + ".jsonl.gz") for f in KNOWN])):
    nx = []
    for f in files:
        with gzip.open(f, "rt", encoding="utf8") as fh:
            nx += [t[t.index("貓") + 1:][:1] for t in map(json.loads, fh) if "貓" in t]
    print(f"  {name}: a where-word right after {sum(c != '' and c in row[76] for c in nx)} of {len(nx)}: " + "".join({"\n": "⏎", " ": "␣", "": "|"}.get(c, c) for c in nx))

print("\n" + "=" * 110 + "\nX3. SNOW, AND HOW FAR THE CAT REACHES: characters per 1000 words after the exchanged character, by distance\n" + "=" * 110)
dist = STEP[None] + 1 - tt[:, None]                                          # characters after the exchanged one
bands = {"right after": dist == 1, "2 to 10": (dist >= 2) & (dist <= 10), "11 or more": dist >= 11, "within 10": (dist >= 1) & (dist <= 10), "all": dist >= 1}
sets = {"雪": tab("雪"), "winter without 雪": tab("冬寒"), "winter": tab("冬雪寒"), "aging": tab(GROUPS["aging"]), "where-words": WHERE}
for s, t in sets.items():
    for b, mask in bands.items():
        h = {a: (t[arm[a][:, 1:]] & mask).sum(1).double() for a in arm}
        w_ = {a: (ISWORD[arm[a][:, 1:]] & mask).sum(1).double() for a in arm}
        out = []
        for u, v in (("CAT", "OWN"), ("CAT", "RARE"), ("RARE", "OWN")):
            r = float((h[u].sum() / w_[u].sum()) / (h[v].sum() / w_[v].sum()))
            q = ((h[u][draws].sum(1) / w_[u][draws].sum(1)) / (h[v][draws].sum(1) / w_[v][draws].sum(1))).sort().values
            out.append(f"{r:.2f} [{float(q[25]):.2f}, {float(q[974]):.2f}]")
        print(f"  {s:18s} {b:12s} cat {int(h['CAT'].sum()):5d}, own {int(h['OWN'].sum()):5d}, rare {int(h['RARE'].sum()):5d}   cat / own {out[0]}   cat / rare {out[1]}   rare / own {out[2]}")
snow = {}
for t in twins:
    a = t[3][t[2] - 1:]
    i = a.find("雪", 0, 11)
    if i > 0:
        k = a[max(0, i - 2):i + 2].replace("\n", "⏎").replace(" ", "␣")
        snow[k] = snow.get(k, 0) + 1
print("the first 雪 within 10 characters after the cat, with its surroundings: " + "  ".join(f"{k} {v}" for k, v in sorted(snow.items(), key=lambda x: -x[1])[:15]))

print("\n" + "=" * 110 + "\nX4. THE REGISTERED BARS IN THE 10 CHARACTERS NEXT TO THE CAT, AND ALL 96 ROWS\n" + "=" * 110)
with gzip.open(os.path.join(RUN, "poems.jsonl.gz"), "rt", encoding="utf8") as f:
    ids = torch.tensor([m.encode(json.loads(line)) for line in f])
X, last = ids[:, 1:], ids[:, :LEN]
isc = X == CAT
free = ~isc.any(1)
H = torch.load(os.path.join(RUN, "odds.pt")).double() * ((isc.long().cumsum(1) - isc.long()) == 0)
LC = STEP * NV + last
mates = torch.bincount(LC[free].flatten(), minlength=LEN * NV).double()[LC] - free[:, None].double()
H = H * (mates > 0)
q = H / mates.clamp(min=1)
C = (torch.bincount(LC.flatten(), weights=q.flatten(), minlength=LEN * NV)[LC] - q) * free[:, None]       # what the partners weigh


def near(v, K):
    """Per character: weight v of all steps at most K places after it."""
    c = torch.nn.functional.pad(v.cumsum(1), (1, 0))
    return torch.bincount(X.flatten(), weights=(c[:, (STEP + 1 + K).clamp(max=LEN)] - c[:, STEP + 1]).flatten(), minlength=NV)


def ratio(A, B, sets):
    return (A[sets].sum(-1) / A[ISWORD].sum()) / (B[sets].sum(-1) / B[ISWORD].sum())


used = torch.bincount(X[free].flatten(), minlength=NV).double()
INGROUP = tab("".join(GROUPS.values()))


def random_sets(members, seed, n=10_000):                                    # as in analyze.py
    pool = [int(c) for c in ISWORD.nonzero()[:, 0] if not INGROUP[c] and used[c] > 0]
    near_ = torch.tensor([sorted((c for c in pool if c != x), key=lambda c: abs(math.log(float(used[c]) / float(used[x]))))[:20] for x in members])
    g_ = torch.Generator().manual_seed(seed)
    pick = torch.stack([r_[torch.randint(20, (4 * n,), generator=g_)] for r_ in near_], 1)
    o = pick.sort(1).values
    return pick[(o[:, 1:] != o[:, :-1]).all(1)][:n]


main = open(os.path.join(RUN, "output-main-run.txt"), encoding="utf8").read()
CI = r"([\d.]+) \[([\d.]+), ([\d.]+)\]"
part = {"before": main.split("other rulers, same last character")[1], "after": main.split("other rulers (the cat's part)")[1]}
cnt = {a: {k: torch.bincount(arm[a][:, 1:][mask], minlength=NV).double() for k, mask in (("10", (dist >= 1) & (dist <= 10)), ("all", dist >= 1))} for a in ("CAT", "OWN")}
AB = {("before", "10"): (near(H, 10), near(C, 10)), ("before", "all"): (near(H, LEN), near(C, LEN)),
      ("after", "10"): (cnt["CAT"]["10"], cnt["OWN"]["10"]), ("after", "all"): (cnt["CAT"]["all"], cnt["OWN"]["all"])}
for side in ("before", "after"):
    for i, (g_name, chars) in enumerate(GROUPS.items()):
        x = re.search(rf"^  {g_name} +" + (rf"{CI} +{CI} +{CI}" if side == "before" else CI), part[side], re.M).groups()
        r = [float(v) for v in (x[6:9] if side == "before" else x)]            # the interval printed by the main run for this window
        A, B = AB[side, "10"]
        mem = [ID[c] for c in chars]
        v = float(ratio(A, B, torch.tensor(mem)))
        assert abs(v - r[0]) < 0.0051, (side, g_name, v, r)
        share = float((ratio(A, B, random_sets(mem, SEED + i)) < v).double().mean())
        loo = min((float(ratio(A, B, torch.tensor([y for y in mem if y != z]))), V[z]) for z in mem)
        need = 0.95 if g_name == "aging" else 0.9875
        size = v >= 1.5 and r[1] > 1
        call = "would pass" if size and share > need and loo[0] >= 1.25 else ("ruled out: " + ("not specific" if share <= need else "one character carries it") if size
                                                                              else "ruled out" if r[2] < 1.5 else "undecided")
        print(f"  10 characters {side:6s} {g_name:8s} {v:.3f} [{r[1]:.2f}, {r[2]:.2f}]  larger than {share:.1%} of random sets (need {need:.2%})  weakest without one: {loo[0]:.3f} (no {loo[1]})  -> {call}")
theme = {int(a): b for a, b in (line.rstrip("\n").split("\t")[:2] for line in open(os.path.join(LANE, "runs", "20261224-wave2-D15", "themes.tsv"), encoding="utf8") if not line.startswith("#"))}
for side in ("before", "after"):
    A, B = AB[side, "all"]
    rs = []
    for k, chars in sorted(row.items()):
        mem = torch.tensor([ID[c] for c in chars if ISWORD[ID[c]]])
        if k < 96 and len(mem) and B[mem].sum() > 0:
            rs.append((float(ratio(A, B, mem)), k))
    rs.sort()
    print(f"all {len(rs)} rows of the sheet with a word in them, {side} the cat ({'same place, same last character' if side == 'before' else 'against her own word on the same page'}): "
          f"highest {'; '.join(f'{k} {theme[k]} {v:.2f}' for v, k in rs[:-6:-1])}; lowest {'; '.join(f'{k} {theme[k]} {v:.2f}' for v, k in rs[:3])}; rows at 1.5 or more: {sum(v >= 1.5 for v, _ in rs)}")
print(f"\n{time.time() - T0:.0f} s for extra.py")
