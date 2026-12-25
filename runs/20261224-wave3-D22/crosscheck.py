"""Independent recount of D22's main numbers. Shares no function with analyze.py.

  nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python crosscheck.py 2>/dev/null | tee crosscheck.txt

The pointer's weights are recorded while she writes, one character at a time (analyze.py reads them off
one pass over the finished poem). The odds without the pointer come from the stock output with the
copied part subtracted. Everything after that is plain Python on lists. Each result is compared with
the number printed in output.txt. The matched steps are drawn again with ties broken differently, so
those lines get a tolerance of 0.004; all others have to agree to the last printed digit.
"""
import math
import os
import re
import sys
from collections import Counter, defaultdict

sys.dont_write_bytecode = True
RUN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(RUN)))
from tools.common import load  # noqa: E402

import torch  # noqa: E402

torch.set_grad_enabled(False)
m = load(threads=1)
out = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()
first_part, second_part = out.split("EXPLORATORY — added after", 1)
bad = total = 0
ENDS, MARKS = "。~", "，？！\n ＊"


def section(text, title):
    """The body of one section of output.txt, by the start of its title."""
    return re.search(r"={96}\n" + re.escape(title) + r"[^\n]*\n={96}\n(.*?)(?=\n={96}\n|\Z)", text, re.S).group(1)


def check(what, mine, pattern, where=first_part, tol=0.00051):
    global bad, total
    hit = re.search(pattern, where, re.S)
    printed = float(hit.group(1)) if hit else float("nan")
    ok = abs(mine - printed) <= tol
    total, bad = total + 1, bad + (not ok)
    print(f"{'ok  ' if ok else 'FAIL'} {what}: {mine:.4f}, printed {hit.group(1) if hit else 'NOTHING'}")


def write(seed, n=80, temp=0.85):
    """generate(), step by step, keeping what the pointer held at every step."""
    gen, ids, rows = torch.Generator().manual_seed(seed), m.encode("~"), []
    for _ in range(n):
        cache = {}
        lp = m.forward(torch.tensor([ids]), cache)[0, -1]
        weights = cache["copy"][0, -1]
        p = lp.exp()
        copied = torch.zeros_like(p).index_add_(0, torch.tensor(ids), weights)
        odds = []
        for q in (p, (p - copied).clamp_min(1e-300)):
            q = q.log() / temp
            q[1] = -torch.inf
            q = q.softmax(-1)
            odds.append((float(q[m.id["。"]]), float(q[m.id["~"]])))
        lp[1] = -torch.inf
        nxt = int(torch.multinomial((lp / temp).softmax(-1), 1, generator=gen))
        rows.append((weights.tolist(), odds, [float(p[m.id[c]]) for c in ENDS], sum(float(p[m.id[c]]) for c in MARKS)))
        ids.append(nxt)
    return m.decode(ids), rows


def is_word(c):
    return c not in ENDS and c not in MARKS


def book(seeds):
    """One dict per step."""
    steps = []
    for i, s in enumerate(seeds):
        text, rows = write(s)
        for t, (w, odds, p_ends, p_marks) in enumerate(rows):
            page = text[: t + 1]
            top = max(range(t + 1), key=lambda j: w[j])
            own = page[1:]
            steps.append(dict(i=i, t=t, page=page, w=w, now=page[-1], nxt=text[t + 1], top=top, held=page[top], on=odds[0],
                              off=odds[1], p_ends=p_ends, p_marks=p_marks, budget=sum(w), match=top > 0 and page[top - 1] == page[-1],
                              n_stop=own.count("。"), n_tilde=own.count("~"), since=t - page.rfind("~"),
                              known=page[-1] in page[:-1]))
    return steps


mean = lambda v: sum(v) / len(v)  # noqa: E731
A = book(range(30001, 31001))
late = [s for s in A if s["t"] >= 20]
on = {c: [s for s in late if s["nxt"] == c] for c in ENDS}
goes_on = [s for s in late if s["nxt"] not in ENDS]
for what, n, pat in (("。 written", sum(s["nxt"] == "。" for s in A), r"written: 。 (\d+)"),
                     ("~ written", sum(s["nxt"] == "~" for s in A), r"written: 。 \d+, ~ (\d+)"),
                     ("。 steps", len(on["。"]), r"primary: 。 (\d+)"), ("~ steps", len(on["~"]), r"primary: 。 \d+, ~ (\d+)")):
    check(what, n, pat)

# ---------- enumeration ----------
label = {"\n": "line break", " ": "space"}
for c in ENDS:
    tab = first_part.split(f"WHAT THE POINTER HOLDS ON {c} STEPS")[1].split("mean budget")[0]
    held = Counter(s["held"] for s in on[c])
    mass = defaultdict(float)
    for s in on[c]:
        for ch, w in zip(s["page"], s["w"]):
            mass[ch] += w
    whole = sum(mass.values())
    for ch in ("。", "，", "的", "你") if c == "。" else ("~", "我", "\n", " ", "愛", "你"):
        name = label.get(ch, ch)
        check(f"{c} steps, {name} on top", held[ch] / len(on[c]), rf"\n  {name} +\d+ +([\d.]+)", tab)
        check(f"{c} steps, {name}, share of copy mass", mass[ch] / whole, rf"\n  {name} +\d+ +[\d.]+ +[\d.]+ +([\d.]+)", tab)
    check(f"{c} steps, words on top", mean([is_word(s["held"]) for s in on[c]]), r"\n  words +\d+ +([\d.]+)", tab)
    check(f"{c} steps, other marks on top", mean([s["held"] in MARKS for s in on[c]]), r"\n  other marks +\d+ +([\d.]+)", tab)

# ---------- A, B ----------
for c in ENDS:
    check(f"A, {c}", mean([s["held"] in ENDS for s in on[c]]), rf"bar 0\.50\).*?{c} steps: ([\d.]+) \[")
var = lambda v: sum((x - mean(v)) ** 2 for x in v) / (len(v) - 1)  # noqa: E731
FEATS = ("t", "n_stop", "n_tilde", "since")
sd = {f: math.sqrt(var([s[f] for s in late])) for f in FEATS}
pool = defaultdict(list)
for s in goes_on:
    pool[s["now"], s["t"]].append(s)
for c in ENDS:
    ends, budget, mine_b, n, unseen = [], [], [], 0, []
    for s in on[c]:
        near = [x for t in range(s["t"] - 10, s["t"] + 11) for x in pool.get((s["now"], t), ()) if x["i"] != s["i"]]
        if not near:
            continue
        near.sort(key=lambda x: sum(((x[f] - s[f]) / sd[f]) ** 2 for f in FEATS))
        near = near[:10]
        ends.append(mean([x["held"] in ENDS for x in near]))
        budget.append(mean([x["budget"] for x in near]))
        mine_b.append(s["budget"])
        n += 1
        if not s["known"] and any(not x["known"] for x in near):
            unseen.append(mean([x["held"] in ENDS for x in near if not x["known"]]))
    check(f"B, {c}: matched steps found for", n, rf"\nB\. .*?{c} steps: [\d.]+ against .*?\(n=(\d+)\)")
    check(f"B, {c}: terminators on top on the matched steps", mean(ends), rf"\nB\. .*?{c} steps: [\d.]+ against ([\d.]+)", tol=0.004)
    if c == "。":
        check("S3, 。: terminators on top on the matched steps, character new to the page", mean(unseen),
              r"new to the page .*?matched [\d.]+ against ([\d.]+)", section(first_part, "S3 — "), 0.006)
    s4 = section(first_part, "S4 — ")
    check(f"S4, {c}: budget", mean(mine_b), rf"{c} steps, t = 0\.\.79.*?matched steps: ([\d.]+) against", s4)
    check(f"S4, {c}: budget on the matched steps", mean(budget), rf"{c} steps, t = 0\.\.79.*?matched steps: [\d.]+ against ([\d.]+)", s4, 0.004)
check("S4, ~ steps, all t", mean([s["budget"] for s in A if s["nxt"] == "~"]), r"~ steps, t = 0\.\.79: ([\d.]+)")
check("S4, all other steps", mean([s["budget"] for s in A if s["nxt"] != "~"]), r"~ steps, t = 0\.\.79: [^)]*\) against ([\d.]+)")

# ---------- C ----------


def position(k):
    return 0.70 - 0.45 * math.log(1 + abs(k - 1))           # position.2 as D09 found it


def pairs(s, c):
    """(terminator nearer?, terminator wins?) for each pair of matches, position table taken out."""
    t, page, w = s["t"], s["page"], s["w"]
    js = [j for j in range(1, t + 1) if page[j - 1] == s["now"]]
    val = {j: math.log(w[j]) - position(t - j) for j in js}
    return [(a > b, val[a] > val[b]) for a in js if page[a] == c for b in js if is_word(page[b])]


def equal_claim(steps, c, weight=lambda s: 1.0):
    tot = {True: [0.0, 0.0], False: [0.0, 0.0]}
    for s in steps:
        ps = pairs(s, c)
        for near in (True, False):
            wins = [w for n, w in ps if n == near]
            if wins:
                tot[near][0] += weight(s) * mean(wins)
                tot[near][1] += weight(s)
    return sum(a / b for a, b in tot.values()) / 2


for c in ENDS:
    check(f"C, {c}", equal_claim(late, c), rf"{c} against a word: ([\d.]+) \[")

# ---------- S1, S2, S3, S8, S9 ----------
for k, c in enumerate(ENDS):
    w = [s["off"][k] for s in late]
    check(f"S1, {c}: terminators on top where she would write it anyway",
          sum(x * (s["held"] in ENDS) for x, s in zip(w, late)) / sum(w), rf"{c}: terminators on top ([\d.]+) \[")
    s8 = section(first_part, "S8 — ")
    check(f"S8, {c}: lowered on, percent", 100 * mean([s["on"][k] < s["off"][k] for s in on[c]]), rf"  {c} steps: .*?on ([\d.]+)% of them", s8, 0.051)
    check(f"S8, {c}: lowered, weighted", 100 * sum(x * (s["on"][k] < s["off"][k]) for x, s in zip(w, late)) / sum(w),
          rf"  {c} steps: .*?lowered on ([\d.]+)%", s8, 0.051)
    s9 = section(first_part, "S9 — ")
    check(f"S9, {c}: copied share", sum(sum(x for ch, x in zip(s["page"], s["w"]) if ch == c) for s in late) / sum(s["p_ends"][k] for s in late),
          rf"(?:^|\n)  {c} +([\d.]+) \[", s9)
    s3 = section(first_part, "S3 — ")
    ends = [s for s in on[c] if s["held"] in ENDS]
    check(f"S3, {c}: terminators on top that are matches", mean([s["match"] for s in ends]), rf"  {c} steps: .*?matches: ([\d.]+) \[", s3)
    check(f"S3, {c}: terminator without match", mean([s["held"] in ENDS and not s["match"] for s in on[c]]),
          rf"  {c} steps: .*?terminator without match ([\d.]+)", s3)
word_p = sum(1 - sum(s["p_ends"]) - s["p_marks"] for s in late)
check("S9, words: copied share", sum(sum(x for ch, x in zip(s["page"], s["w"]) if is_word(ch)) for s in late) / word_p, r"\n  words +([\d.]+) \[",
      section(first_part, "S9 — "))
new = [s for s in on["。"] if not s["known"]]
check("S3, 。: current character new to the page, n", len(new), r"new to the page \(n=(\d+)", section(first_part, "S3 — "))
check("S3, 。: terminators on top there", mean([s["held"] in ENDS for s in new]), r"new to the page .*?on top ([\d.]+) \[", section(first_part, "S3 — "))
again = [s for s in late if is_word(s["nxt"]) and s["nxt"] in s["page"][1:]]
check("S2, words already on the page", mean([s["held"] == s["nxt"] for s in again]), r"words  already on the page \(n=\d+\): ([\d.]+)")

by_copies = defaultdict(list)
for s in again:
    by_copies[s["page"][1:].count(s["nxt"]), s["t"]].append(s)
for c in ENDS:
    vals, mine = [], []
    for s in on[c]:
        n = s["page"][1:].count(c)
        near = []
        for d in range(11):
            ring = [x for t in {s["t"] - d, s["t"] + d} for x in by_copies.get((n, t), ()) if x["i"] != s["i"]]
            ring.sort(key=lambda x: hash((x["i"] * 7919 + s["i"], x["t"])))
            near += ring
            if len(near) >= 10:
                break
        if n and near:
            vals.append(mean([x["held"] == x["nxt"] for x in near[:10]]))
            mine.append(s["held"] == c)
    s2 = section(first_part, "S2 — ")
    check(f"S2, {c}: held when written, already on the page", mean(mine), rf"\n    {c}: ([\d.]+) against", s2)
    check(f"S2, {c}: words with as many copies", mean(vals), rf"\n    {c}: [\d.]+ against ([\d.]+) for words", s2, 0.006)
own93 = [s for s in book(range(1, 25)) if s["nxt"] == "~"]
d01 = section(first_part, "D01's OWN 93 ~ STEPS")
for lab, kind in (("on ~", "~"), ("on other marks", MARKS), ("on words", None)):
    v = mean([sum(w for ch, w in zip(s["page"], s["w"]) if (is_word(ch) if kind is None else ch in kind)) for s in own93])
    check(f"D01's 93 steps, {lab}", v, rf"mean budget .*?{lab} ([\d.]+)", d01)

# ---------- the new poems ----------
B = [s for s in book(range(31001, 32001)) if s["t"] >= 20]
for k, c in enumerate(ENDS):
    got = [s for s in B if s["nxt"] == c]
    check(f"E1, {c}: A", mean([s["held"] in ENDS for s in got]), rf"  {c} steps \(n=\d+\): A ([\d.]+)", second_part)
    check(f"E2, {c}: C where she would write it anyway", equal_claim(B, c, lambda s: s["off"][k]),  # noqa: B023
          rf"{c} against a word: everywhere [^\]]*\], where she would write {c} anyway ([\d.]+)", second_part)
for lo, hi, lab in ((0, 0.05, "0-5%"), (0.6, 1.01, "60-100%")):
    check(f"E2, 。 against a word where her odds of 。 are {lab}", equal_claim([s for s in B if lo <= s["off"][0] < hi], "。"),
          rf"。 against a word: everywhere.*?{lab}: ([\d.]+) \(n", second_part)
stops = [s for s in B if s["now"] == "。"]
ai = [s for s in stops if s["page"].endswith("愛你。")]
rest = [s for s in stops if not s["page"].endswith("愛你。")]
check("E5, ~ after 愛你。", mean([s["nxt"] == "~" for s in ai]), r"after 愛你。 \(n=\d+\): a ~ follows ([\d.]+)", second_part)
check("E5, ~ after any other 。", mean([s["nxt"] == "~" for s in rest]), r"after any other 。 \(n=\d+\): a ~ follows ([\d.]+)", second_part)
closing = [s for s in stops if s["nxt"] == "~" and "。" in s["page"][:-1]]


def what(s):
    before = s["page"].rfind("。", 0, s["t"])
    if s["match"] and s["held"] == "~":
        return "~"
    if s["top"] == before + 1:
        return "last line"
    return "older line" if s["match"] else "no match"


kinds = Counter(what(s) for s in closing)
e7 = second_part.split("E7. ")[1]
for lab, pat in (("~", "a ~ that followed an earlier 。"), ("last line", "the start of the line she has just finished"),
                 ("older line", "the start of an older line"), ("no match", r"anything else \(no match\)")):
    check(f"E7, ~ steps, on top: {lab}", kinds[lab] / len(closing), pat + r" +on top ([\d.]+)", e7)
tildes = [s for s in B if s["nxt"] == "~"]
free = [max(range(s["t"] + 1), key=lambda j: math.log(s["w"][j]) - position(s["t"] - j)) for s in tildes]  # noqa: B023
check("E7, ~ on top without the position table", mean([s["page"][j] == "~" for s, j in zip(tildes, free)]),
      r"~ steps, position table taken out: a ~ on top ([\d.]+)", e7)

# ---------- E9 again, with one dummy per poem instead of centring ----------
use = [s for s in stops if s["nxt"] != "。"]
ids_ = {i: n for n, i in enumerate(sorted({s["i"] for s in use}))}
X, y = torch.zeros(len(use), 13 + len(ids_), dtype=torch.float64), []
for n, s in enumerate(use):
    line = s["page"][s["page"].rfind("~"):].count("。")
    X[n, :13] = torch.tensor([s["nxt"] == "~", s["t"] / 80, (s["t"] / 80) ** 2, s["n_stop"] / 10, s["n_tilde"] / 4, (s["n_tilde"] / 4) ** 2,
                              6 <= s["since"] <= 10, 11 <= s["since"] <= 20, 21 <= s["since"] <= 40, s["since"] >= 41,
                              line == 2, line == 3, line >= 4], dtype=torch.float64)
    X[n, 13 + ids_[s["i"]]] = 1
    y.append([s["budget"], sum(w for ch, w in zip(s["page"], s["w"]) if ch == "~")])
coef = torch.linalg.lstsq(X, torch.tensor(y, dtype=torch.float64)).solution[0]
check("E9, budget, same place and same poem", float(coef[0]), r"copy budget +writes ~ minus goes on: .*?same place and same poem ([+-][\d.]+)", second_part)
check("E9, copy mass on ~, same place and same poem", float(coef[1]), r"copy mass on ~ +writes ~ minus goes on: .*?same place and same poem ([+-][\d.]+)", second_part)
# ---------- E4 again: own part = stock pointer scores with the "character before" half of the keys blanked ----------
real_key = m.W["pointer.k"]
half_key = real_key.clone()
half_key[:64] = 0                                           # a copy in memory; the file is never touched


def asks(seeds, steps):
    """(poem, character, line length, length of the line before, ask) for steps standing on a word."""
    texts = {}
    for s in steps:
        if s["t"] == 79:
            texts[s["i"]] = s["page"]
    held, stock = [], m._scores
    m._scores = lambda x, name, index: (held.append(x) if name == "pointer" else None, stock(x, name, index))[1]
    rows = []
    for i in range(len(seeds)):
        page = texts[i]
        held.clear()
        m.W["pointer.k"] = real_key
        m.forward(torch.tensor([m.encode(page)]))
        m.W["pointer.k"] = half_key
        score = stock(held[0], "pointer", 2)[0].tolist()
        for t in range(20, 80):
            if not is_word(page[t]):
                continue
            own = {c: [score[t][j] - position(t - j) for j in range(1, t + 1) if (page[j] == "。" if c else is_word(page[j]))] for c in (0, 1)}
            if own[0] and own[1]:
                runs = [r for r in re.split("[。~，？！\n ＊]+", page[: t + 1]) if r]
                rows.append((i, m.id[page[t]], min(len(runs[-1]), 10), min(len(runs[-2]), 10) if len(runs) > 1 else 0, mean(own[1]) - mean(own[0])))
    m.W["pointer.k"] = real_key
    del m._scores
    return rows


fit, test = asks(range(30001, 31001), A), asks(range(31001, 32001), B)
y1, y2 = (torch.tensor([r[4] for r in rs], dtype=torch.float64) for rs in (fit, test))
for lab, cols in (("the character she stands on", (1,)), ("line length so far", (2,)), ("character + both lengths", (1, 23))):
    def design(rs):
        blocks = []
        for c in cols:
            size, key = (384, [r[1] for r in rs]) if c == 1 else (11, [r[2] for r in rs]) if c == 2 else (121, [r[2] * 11 + r[3] for r in rs])
            blocks.append(torch.zeros(len(rs), size, dtype=torch.float64).scatter_(1, torch.tensor(key)[:, None], 1.0))
        return torch.cat(blocks, 1)
    X1 = design(fit)
    ridge = torch.cat([X1, 5 ** 0.5 * torch.eye(X1.shape[1], dtype=torch.float64)])
    w = torch.linalg.lstsq(ridge, torch.cat([y1 - y1.mean(), torch.zeros(X1.shape[1], dtype=torch.float64)])[:, None]).solution[:, 0]
    left = y2 - y1.mean() - design(test) @ w
    r2 = 1 - float((left ** 2).sum() / ((y2 - y2.mean()) ** 2).sum())
    check(f"E4, {lab}", r2, re.escape(lab) + r" +explains ([\d.]+)", second_part)
print(f"{total} numbers recounted, " + ("ALL OK" if not bad else f"{bad} FAILED"))
sys.exit(bool(bad))
