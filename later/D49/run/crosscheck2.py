"""D49 cross-check, second part. Written during the recovery (2026-12-25, see PREREG.md, Deviations). Print only.

  nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python crosscheck2.py 2>/dev/null | tee crosscheck2.txt

Shares no code with analyze.py, report.py, extra.py, steer.py or crosscheck.py; the model is used through stock forward() only. Poems, stored odds and
marks are read from this folder. It does what crosscheck.py could not: the odds behind P3 over all 376 characters, the intervals the verdict hangs on
(own resampling, other seeds), the swap test with other replacements, and a recount of E3 to E6. Then it applies the registered rules to its own numbers."""
import gzip
import math
import os
import re
import sys

sys.dont_write_bytecode = True
RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN))
sys.path.insert(0, LANE)
from tools.common import load  # noqa: E402

import torch  # noqa: E402

torch.set_grad_enabled(False)
m = load(threads=1)
V, F64 = m.vocab, torch.float64
out = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()
bad = 0


def check(what, mine, theirs):
    global bad
    bad += mine != theirs
    print(f"{'PASS' if mine == theirs else 'FAIL'}  {what}: {mine}" + ("" if mine == theirs else f"   output.txt: {theirs}"))


def grab(pattern):
    return re.search(pattern, out).groups()


MARKS = set("~＊。，？！\n ")
TABLE = m.W["descriptors"][96:115]
ROW = torch.tensor([-1 if c in MARKS or c in "兒而耳二" else int(TABLE[:, i].argmax()) for i, c in enumerate(V)])
ROWS = ROW.tolist()
ONROW = torch.stack([(ROW == r).double() for r in range(19)])                       # 19 x 384
WORD = [i for i, c in enumerate(V) if c not in MARKS]
ISWORD, CLOSE = set(WORD), [m.id[c] for c in "~。？！\n"]
rhymes = lambda a, b: a != b and ROWS[a] >= 0 and ROWS[a] == ROWS[b]  # noqa: E731


def poems(name):
    with gzip.open(os.path.join(RUN, "cache", f"poems-{name}.tsv.gz"), "rt", encoding="utf8") as f:
        return [[m.id[c] for c in ln.rstrip("\n").split("\t")[1].replace("⏎", "\n")] for ln in f]


def stanzas(ids):
    """finished lines by stanza; a line = [(place, character), ...], Chinese characters only"""
    got, st, line = [], [], []
    for t in range(1, len(ids)):
        if ids[t] in CLOSE:
            if line:
                st.append(line)
            line = []
            if ids[t] == 0:
                got.append(st)
                st = []
        elif ids[t] in ISWORD:
            line.append((t, ids[t]))
    return [s for s in got + [st] if s]


def draws(n, reps, seed):
    """how often each poem is drawn: n x reps"""
    g = torch.Generator().manual_seed(seed)
    w = torch.zeros(n, reps, dtype=F64)
    return w.scatter_add_(0, torch.randint(n, (n, reps), generator=g), torch.ones(n, reps, dtype=F64))


def ci(x):
    x = x.sort().values
    return float(x[int(0.025 * len(x))]), float(x[int(0.975 * len(x)) - 1])


def span(v, f="+.3f"):
    return f"[{v[0]:{f}}, {v[1]:{f}}]"


PLACES = {
    "ends of neighbouring lines": lambda sts: [(a[-1][1], b[-1][1]) for s in sts for a, b in zip(s, s[1:])],
    "ends of lines two apart": lambda sts: [(a[-1][1], b[-1][1]) for s in sts for a, b in zip(s, s[2:])],
    "ends three or more lines apart, same poem": lambda sts: [(e[i], e[j]) for e in ([x[-1][1] for s in sts for x in s],)
                                                              for i in range(len(e)) for j in range(i + 3, len(e))],
    "last but one, neighbouring lines": lambda sts: [(a[-2][1], b[-2][1]) for s in sts for a, b in zip(s, s[1:]) if len(a) > 1 < len(b)],
    "first characters, neighbouring lines": lambda sts: [(a[0][1], b[0][1]) for s in sts for a, b in zip(s, s[1:])],
    "next to each other inside a line": lambda sts: [(x[1], y[1]) for s in sts for ln in s for x, y in zip(ln, ln[1:])]}


def tally(texts, place="ends of neighbouring lines"):
    """per poem: pairs, rhymes, and how often each character is the first / the second of a pair (each pair once per poem)"""
    n, hit = torch.zeros(len(texts), dtype=F64), torch.zeros(len(texts), dtype=F64)
    first, second = torch.zeros(len(texts), 384, dtype=F64), torch.zeros(len(texts), 384, dtype=F64)
    for p, ids in enumerate(texts):
        for a, b in dict.fromkeys(tuple(sorted(x)) for x in PLACES[place](stanzas(ids)) if x[0] != x[1]):
            n[p] += 1
            hit[p] += rhymes(a, b)
        seen = set()
        for a, b in PLACES[place](stanzas(ids)):
            if a != b and (min(a, b), max(a, b)) not in seen:
                seen.add((min(a, b), max(a, b)))
                first[p, a] += 1
                second[p, b] += 1
    return n, hit, first, second


def over_chance(t, w):
    """share / chance for every column of w"""
    n, hit, first, second = t
    a, b = first.T @ w, second.T @ w                                                # 384 x reps
    same = (a * b)
    by_row = ((ONROW @ a) * (ONROW @ b)).sum(0) - (same * (ROW >= 0)[:, None]).sum(0)
    return (hit @ w) / (n @ w) / (by_row / (a.sum(0) * b.sum(0) - same.sum(0)))


one = torch.ones(1000, 1, dtype=F64)

print("1. b*: rhyme share, lower end of my own 95% interval (10,000 resamples of whole poems)")
low = {}
for b in ("3.5", "4", "4.5"):
    n, hit, _, _ = tally(poems(f"push-{b}"))
    w = draws(1000, 10000, 700 + int(float(b) * 10))
    low[b] = ci((hit @ w) / (n @ w))[0]
    theirs = grab(rf"\nb = {re.escape(b)}\s+([\d.]+)% \[([\d.]+)")
    check(f"b = {b}: rhyme share", f"{100 * float(hit.sum() / n.sum()):.1f}", theirs[0])
    print(f"      lower end {100 * low[b]:.1f}% (output.txt {theirs[1]}%), 50% or more: {low[b] >= 0.5}")

print("2. P1, sense and repetition")
k_p, k_l = (int(grab(rf"\n{k} +(\d+) of 200 = ")[0]) for k in ("PUSHED", "LUCKY"))
g = torch.Generator().manual_seed(4711)
d = (torch.binomial(torch.full((100000,), 200.0, dtype=F64), torch.tensor(k_p / 200, dtype=F64).expand(100000), generator=g)
     - torch.binomial(torch.full((100000,), 200.0, dtype=F64), torch.tensor(k_l / 200, dtype=F64).expand(100000), generator=g)) / 200
sense = ci(d)
print(f"      ready, pushed {k_p} of 200 minus lucky {k_l} of 200: {(k_p - k_l) / 200:+.3f} {span(sense)}, my resampling; whole interval above -0.15: {sense[0] > -0.15}")
big = lambda ids: len({tuple(ids[i:i + 2]) for i in range(80)}) / 80  # noqa: E731
db = torch.tensor([big(y) - big(x) for x, y in zip(poems("STOCK"), poems("push-4"))], dtype=F64)
rep = ci(db @ draws(1000, 10000, 712) / 1000)
print(f"      distinct bigrams at b = 4 minus STOCK: {float(db.mean()):+.3f} {span(rep)}; whole interval above -0.035: {rep[0] > -0.035}")

print("3. P2: share / chance, upper end of my own 95% interval (4,000 resamples)")
inside, opened = {}, False
for k in (2, 4, 8):
    t = tally(poems(f"turned-up-{k}"))
    w = draws(1000, 4000, 720 + k)
    est, x, sh = float(over_chance(t, one)[0]), ci(over_chance(t, w)), ci((t[1] @ w) / (t[0] @ w))
    inside[k] = x
    opened |= k < 8 and sh[0] >= 0.124 and x[0] >= 2
    check(f"x{k}: share / chance", f"{est:.2f}", grab(rf"\nx{k} +[\d.]+% \[[\d., ]+\] +[\d.]+% +([\d.]+) \[")[0])
    print(f"      {span(x, '.2f')}, below 1.5: {x[1] < 1.5}; rhyme share {span([100 * v for v in sh], '.1f')}%")


def turned(k):
    """embed and unembed with the rhyme part k times as strong"""
    return tuple(base + (k - 1) * (m.W[f"{side}.meaning"][:, 96:115] @ TABLE).T for base, side in ((E0, "input"), (U0, "output")))


E0, U0 = m.embed, m.unembed
print("4. P2: the swap test on D15's 400 poems, 12 replacements of my own drawing per place (output.txt has D15's 8)")
with open(os.path.join(LANE, "runs", "20261224-wave2-D15", "corpus.txt"), encoding="utf8") as f:
    old = [[m.id[c] for c in ln.rstrip("\n").replace("⏎", "\n")] for ln in f]
ends, slots = {}, []
for ids in old:
    sts = stanzas(ids)
    for s in sts:
        for ln in s:
            ends[ln[-1][1]] = ends.get(ln[-1][1], 0) + 1
    two = next((s for s in sts if len(s) >= 2), None)
    if two:
        slots.append((ids, two[0][-1][0], two[1][-1][0]))
pool = torch.tensor([c for c, k in sorted(ends.items()) if k >= 5])
g = torch.Generator().manual_seed(4712)
subs = [pool[pool != ids[a]][torch.randperm(int((pool != ids[a]).sum()), generator=g)[:12]] for ids, a, _ in slots]
MATE = (ROW[:, None] == ROW[None]) & (ROW[:, None] >= 0) & ~torch.eye(384, dtype=torch.bool)
swap = {}
for k in (1, 2, 4):
    m.embed, m.unembed = turned(k)
    num, den = [], []
    for (ids, a, b), sub in zip(slots, subs):
        rows = torch.tensor(ids[:b]).repeat(12, 1)
        rows[:, a] = sub
        odds = m.forward(rows)[:, -1].exp()                                         # 12 x 384
        got = odds @ MATE[sub].double().T                                           # [reader l, target k]: odds, after l stands there, of the rhymes of k
        ok = (~MATE[sub][:, sub] & ~torch.eye(12, dtype=torch.bool)).double()
        use = ok.sum(0) > 0
        num.append(float(got.diagonal()[use].sum()))
        den.append(float(((got * ok).sum(0)[use] / ok.sum(0)[use]).sum()))
    num, den = torch.tensor(num, dtype=F64), torch.tensor(den, dtype=F64)
    w = draws(len(slots), 10000, 730 + k)
    swap[k] = ci((num @ w) / (den @ w))
    theirs = grab(rf"\nx{k} +[^+\n]*\+([\d.]+) \[\+([\d.]+), \+([\d.]+)\]")
    print(f"      x{k}: rhymes of the swapped-in character {float(num.sum() / den.sum()):.3f} {span(swap[k], '.3f')} times as likely "
          f"(output.txt {theirs[0]} [{theirs[1]}, {theirs[2]}]), below 1.5: {swap[k][1] < 1.5}")
m.embed, m.unembed = E0, U0


def join_in(name, n, kind="new", need=3):
    """her odds of ending on another character of the running row, and the same characters at the line-ends of other poems on other rows"""
    rec = torch.load(os.path.join(RUN, "cache", f"arm-{name}.pt"))["rec"]
    odds = torch.load(os.path.join(RUN, "cache", f"odds-{name}.pt")).double()
    at = {(p, t): i for i, (p, t, *_) in enumerate(rec.tolist()) if p < n}
    assert len(at) == len(odds) and max(at.values()) == len(odds) - 1
    picks = []
    for p, ids in enumerate(poems(name)[:n]):
        ended = set()
        for s in stanzas(ids):
            for j, line in enumerate(s):
                if j and (p, line[-1][0]) in at:
                    a, chain = s[j - 1][-1][1], set()
                    for before in reversed(s[:j]):
                        if ROWS[a] < 0 or ROWS[before[-1][1]] != ROWS[a]:
                            break
                        chain.add(before[-1][1])
                    if len(chain) >= need:
                        picks.append((p, at[p, line[-1][0]], ROWS[a], [c for c in WORD if rhymes(a, c) and (c in ended) == (kind == "used")], line[-1][0]))
                ended.add(line[-1][1])
    T = torch.zeros(len(picks), 384, dtype=F64)
    for i, (*_, target, _) in enumerate(picks):
        T[i, target] = 1
    M = T @ odds[[x[1] for x in picks]].T                                           # [i, j]: the odds at line-end j of the targets of line-end i
    poem, row = torch.tensor([x[0] for x in picks]), torch.tensor([x[2] for x in picks])
    other = ((poem[:, None] != poem[None]) & (row[:, None] != row[None])).double()

    def f(w):
        w = w[poem]
        by_chance = ((M * other) @ w) / (other @ w).clamp_min(1e-9)
        return (w * M.diagonal()[:, None]).sum(0) / w.sum(0), (w * by_chance).sum(0) / w.sum(0)
    a, c = (float(x[0]) for x in f(torch.ones(n, 1, dtype=F64)))
    x = torch.cat([torch.div(*f(w)) for w in draws(n, 2000, 740 + need).split(250, 1)])
    return picks, odds, (f"{100 * a:.2f}", f"{100 * c:.2f}", f"{a / c:.2f}", f"{len(picks):,}"), ci(x[x.isfinite()])


def by_forward(ids, t):
    """her odds of ending the line at place t with each of the 376 characters, from stock forward() on the bare text"""
    def drawn(rows):
        lp = m.forward(torch.tensor(rows))[:, -1].clone()
        lp[:, 1] = -math.inf
        return (lp / 0.85).softmax(-1)
    x = torch.zeros(384, dtype=F64)
    x[WORD] = drawn([ids[:t]])[0][WORD] * drawn([ids[:t] + [c] for c in WORD])[:, CLOSE].sum(1)
    return x / x.sum()


print("5. P3 like for like: all 376 characters, b = 4 on 1,000 poems, b = 8 on the first 500")
lifts = {}
for name, label, n in (("push-4", "b = 4", 1000), ("push-8", "b = 8", 500)):
    picks, odds, mine, lifts[label] = join_in(name, n)
    check(f"{label}: odds of another new rhyme, chance, lift, line-ends", mine,
          grab(rf"\n{label}, three or more [^\n]* new one ([\d.]+)%, by chance ([\d.]+)%, lift ([\d.]+) \[[^\]]*\] \(([\d,]+) line-ends\)"))
    texts = poems(name)
    worst = max(float((by_forward(texts[picks[i][0]], picks[i][4]) - odds[picks[i][1]]).abs().max()) for i in range(0, len(picks), len(picks) // 25))
    print(f"      lift {span(lifts[label], '.2f')}, below 1.5: {lifts[label][1] < 1.5}; the stored odds at {len(range(0, len(picks), len(picks) // 25))} of these line-ends "
          f"against stock forward(): largest difference {worst:.0e}")

print("6. E3 to E6")
for i, place in enumerate(PLACES):
    mine = tuple(f"{float(over_chance(tally(poems(a), place), one)[0]):.2f}" for a in ("STOCK", "turned-up-2", "turned-up-4", "turned-up-8"))
    check(f"E3 {place}, STOCK x2 x4 x8", mine, grab(rf"\n  {place} +([\d.]+) \[[^\]]*\] +([\d.]+) \[[^\]]*\] +([\d.]+) \[[^\]]*\] +([\d.]+) \["))
for name, n, lab in (("push-4", 1000, "with the pointer"), ("pointer-off-push-4", 500, "pointer off")):
    for kind in ("new", "used"):
        check(f"E4 {lab}, {kind} rhymes: odds, chance, lift, line-ends", join_in(name, n, kind)[2],
              grab(rf"\n  {lab}, {kind} rhymes: odds ([\d.]+)%, chance ([\d.]+)%, lift ([\d.]+) \[[^\]]*\] \(([\d,]+) line-ends\)"))
odds, rec = torch.load(os.path.join(RUN, "cache", "odds-STOCK.pt")).double(), torch.load(os.path.join(RUN, "cache", "arm-STOCK.pt"))["rec"]
best = torch.stack([(odds[i] * MATE[int(rec[i, 2])]).max() for i in range(len(odds))])
check("E5 a rhyme within reach at 5%, 1%, 0.2%", tuple(f"{100 * float((best >= x).double().mean()):.1f}" for x in (0.05, 0.01, 0.002)),
      grab(r"\nE5\. [^\n]*: 5% ([\d.]+)%, 1% ([\d.]+)%, 0\.2% ([\d.]+)%"))
listed = out.split("THE SHEET UNBLINDED")[1].split("EXPLORATORY E1, E2")[0]
table = {}
for arm, nxt in (("LUCKY", "PLAIN"), ("PUSHED", "FORCED"), ("FORCED", "TURNED UP")):
    cells = [[0, 0] for _ in range(4)]
    for mark, text in re.findall(r"([012]) (\S+[。？！]) 0\.\d{3}", listed.split(f"\n{arm}\n")[1].split(f"\n{nxt}\n")[0]):
        ids = m.encode("~" + text)
        p = m.forward(torch.tensor([ids]))[0].exp()
        half = len(text) // 2
        odd = min(float(p[i - 1, ids[i]]) for i in (half - 1, len(text) - 1))        # the two line-ends; ids is one longer than the text
        c = 0 if odd >= 0.05 else 1 if odd >= 0.01 else 2 if odd >= 0.002 else 3
        cells[c][0] += mark == "2"
        cells[c][1] += 1
    table[arm] = cells
    check(f"E2 {arm}: ready by the odds of the less likely end", tuple(f"{a} of {b}" for a, b in cells),
          grab(rf"E2\. [^\n]*\n[^\n]*\n(?:  [A-Z]+ [^\n]*\n)*?  {arm} +(\d+ of \d+) +(\d+ of \d+) +(\d+ of \d+) +(\d+ of \d+)"))
for arm in ("PUSHED", "FORCED"):
    size = [a[1] + b[1] for a, b in zip(table[arm], table["LUCKY"])]
    est = sum(s * (a[0] / a[1] - b[0] / b[1]) for s, a, b in zip(size, table[arm], table["LUCKY"])) / sum(size)
    check(f"E6 {arm} minus LUCKY inside the four classes", f"{est:+.3f}", grab(rf"\nE6\. ready, {arm} minus LUCKY inside the four classes of E2: ([-+][\d.]+)")[0])

print("7. the registered rules on these numbers")
star = next((b for b in ("3.5", "4", "4.5") if low[b] >= 0.5), None)
P1 = star is not None and sense[0] > -0.15 and rep[0] > -0.035
P2 = all(inside[k][1] < 1.5 and swap[k][1] < 1.5 for k in (2, 4))
P3 = all(v[1] < 1.5 for v in lifts.values())
mine = "REFUTED" if opened or star is None else "SUPPORTED" if P1 and P2 and P3 else "PARTIALLY SUPPORTED"
check("b*", star, grab(r"50% or more: ([\d.]+)")[0])
check("P1, P2, P3", (str(P1), str(P2), str(P3)), grab(r"\nP1 [^\n]*-> (\w+)\nP2 [^\n]*-> (\w+)\nP3 [^\n]*-> (\w+)"))
check("verdict", mine, grab(r"VERDICT on 'rhyme comes only from outside': ([A-Z ]+) \(")[0])
print("ALL PASS" if not bad else f"{bad} FAILED")
sys.exit(bool(bad))
