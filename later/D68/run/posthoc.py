"""D68, posthoc.py — written AFTER unblinding (2026-12-25), because the reader named the arm of 240 of 240 poems.
No weight in the verdict. Reads only sheet.txt, ratings.txt, guesses.txt and design.json for P1; the key (from the two corpora) is used to score.

P1  Does the text of the sheet alone give the arms away?
P2  The marks, half by half. In the first half no twin had been shown yet; in the second half every poem's twin was in view.
P3  How much of B3 is the reader's drift times an uneven coin?
P4  How often would B3 fail if the edit cost nothing at all?
"""
import gzip
import json
import math
import os
import random

RUN = os.path.dirname(os.path.abspath(__file__))
here = lambda n: os.path.join(RUN, n)  # noqa: E731
SIXTEEN = set("妳白她妹姊髮頭老絲兮貓寸燈戲夕幸")

sheet = {}
for block in open(here("sheet.txt"), encoding="utf8").read().strip().split("\n\n"):
    n, text = block.split("\n")
    sheet[int(n[1:])] = text
mark = {int(a): int(b) for a, b, _ in (ln.split() for ln in open(here("ratings.txt"), encoding="utf8") if ln.strip())}
guess = {int(a): b for a, b in (ln.split() for ln in open(here("guesses.txt"), encoding="utf8") if ln.strip())}
assert len(sheet) == len(mark) == len(guess) == 240


def shared(a, b):
    k = 0
    while k < min(len(a), len(b)) and a[k] == b[k]:
        k += 1
    return k


# ---- the arms by the text alone: no corpus, no key ----
first, second = range(1, 121), range(121, 241)


def matching(cost):
    """Cheapest one-to-one matching of rows to columns (Hungarian method, square matrix)."""
    n, INF = len(cost), float("inf")
    u, v, p, way = [0.0] * (n + 1), [0.0] * (n + 1), [0] * (n + 1), [0] * (n + 1)
    for i in range(1, n + 1):
        p[0], j0, low, used = i, 0, [INF] * (n + 1), [False] * (n + 1)
        while True:
            used[j0], i0, d, j1 = True, p[j0], INF, 0
            for j in range(1, n + 1):
                if not used[j]:
                    c = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if c < low[j]:
                        low[j], way[j] = c, j0
                    if low[j] < d:
                        d, j1 = low[j], j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += d
                    v[j] -= d
                else:
                    low[j] -= d
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            p[j0], j0 = p[way[j0]], way[j0]
    return {p[j] - 1: j - 1 for j in range(1, n + 1)}


def parts(n, m):
    """(length of the shared opening, arm of n, arm of m) by the rule: the one that writes one of the 16 where they part is the fork."""
    k = shared(sheet[n], sheet[m])
    a, b = sheet[n][k] in SIXTEEN, sheet[m][k] in SIXTEEN
    return (k, "F", "S") if a and not b else (k, "S", "F") if b and not a else (k, "?", "?")


cost = [[-parts(n, m)[0] if parts(n, m)[1] != "?" else 1000 for m in second] for n in first]
twin = {i + 1: j + 121 for i, j in matching(cost).items()}
told = {}
for n, m in twin.items():
    _, told[n], told[m] = parts(n, m)

# ---- the key: which arm wrote each text ----
show = lambda t: t.replace("\n", "⏎").replace("\u3000", "␣").replace(" ", "␣")  # noqa: E731
arms = {}
for arm, c in (("stock", "S"), ("fork", "F")):
    with gzip.open(here(f"{arm}-poems.jsonl.gz"), "rt", encoding="utf8") as f:
        for ln in f:
            d = json.loads(ln)
            if d["seed"] > 68_002_000:
                break
            arms.setdefault(show(d["text"]), {})[c] = d["seed"]
key, seed = {}, {}
for n, t in sheet.items():
    a = arms[t]
    assert len(a) == 1, (n, a)
    (key[n], seed[n]), = a.items()

print("P1. DOES THE SHEET GIVE THE ARMS AWAY?")
print(f"  the two halves matched one to one by shared openings, from the text alone: right twin for {sum(seed[n] == seed[m] for n, m in twin.items())} of 120")
print(f"  rule 'where they part, the one that writes one of the 16 is the fork', from the text alone: right for {sum(told[n] == key[n] for n in sheet)} of 240 poems, undecided {sum(v == '?' for v in told.values())}")
print(f"  my guesses: right for {sum(guess[n] == key[n] for n in sheet)} of 240; the same as that rule for {sum(guess[n] == told[n] for n in sheet)} of 240")
print(f"  a single poem without its twin ('fork if one of the 16 stands in it'): right for {sum((bool(SIXTEEN & set(sheet[n]))) == (key[n] == 'F') for n in sheet)} of 240")


def share(ns):
    return sum(mark[n] == 2 for n in ns), len(ns)


rng = random.Random(6825)


def boot_diff(a, b, reps=10_000):
    x, y = [mark[n] == 2 for n in a], [mark[n] == 2 for n in b]
    v = sorted(sum(rng.choices(x, k=len(x))) / len(x) - sum(rng.choices(y, k=len(y))) / len(y) for _ in range(reps))
    return v[int(.025 * reps)], v[int(.975 * reps)]


print("P2. READS WELL, HALF BY HALF (different poems, so not paired)")
diff = {}
for lab, half in (("first half, no twin seen yet ", first), ("second half, every twin in view", second)):
    F, S = [n for n in half if key[n] == "F"], [n for n in half if key[n] == "S"]
    (f, nf), (s, ns) = share(F), share(S)
    lo, hi = boot_diff(F, S)
    diff[lab] = f / nf - s / ns
    print(f"  {lab}: fork {f} of {nf} ({f / nf:.3f}), stock {s} of {ns} ({s / ns:.3f}), fork minus stock {f / nf - s / ns:+.3f} [{lo:+.3f}, {hi:+.3f}]")

print("P3. DRIFT TIMES COIN")
A = [n for n in first if key[n] == "F"]
by_seed = {(seed[n], key[n]): n for n in sheet}
other = {n: by_seed[seed[n], "S" if key[n] == "F" else "F"] for n in sheet}                 # the true twin, by the key
dA = [(mark[n] == 2) - (mark[other[n]] == 2) for n in A]
B = [n for n in second if key[n] == "F"]
dB = [(mark[n] == 2) - (mark[other[n]] == 2) for n in B]
mA, mB = sum(dA) / len(dA), sum(dB) / len(dB)
drift, even = (mB - mA) / 2, (mA + mB) / 2
tilt = drift * (len(B) - len(A)) / 120
tail = 2 * sum(math.comb(120, i) for i in range(max(len(A), len(B)), 121)) / 2 ** 120
print(f"  the coin put the fork twin first in {len(A)} of 120 pairs (so uneven or worse by chance: p {tail:.3f}); the drift is worth {drift:+.3f} per half")
print(f"  B3 as registered {(sum(dA) + sum(dB)) / 120:+.3f} = drift times coin {tilt:+.3f} + the rest {even:+.3f}")

print("P4. HOW STRICT WAS B3?")
d = dA + dB
m = sum(d) / 120
se = math.sqrt(sum((x - m) ** 2 for x in d) / 119 / 120)
cut = -0.15 + 1.96 * se
print(f"  standard error of the pair difference {se:.4f}; B3 fails whenever the difference comes out below {cut:+.3f}; with no cost at all that happens with chance {0.5 * math.erfc(-cut / se / math.sqrt(2)):.2f}")

LABEL = {"S": "stock (original weights)", "F": "fork (daughter-furnished, D68)"}
with open(here("sheet-key.tsv"), "w", encoding="utf8") as f:
    f.write("number\tlabel\tseed\tmark\tguess\n" + "".join(f"{n}\t{LABEL[key[n]]}\t{seed[n]}\t{mark[n]}\t{guess[n]}\n" for n in sorted(sheet)))
print("sheet-key.tsv written: which poems of sheet.txt are the fork's")
