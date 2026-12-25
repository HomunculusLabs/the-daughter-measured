"""Recount D24's main results without analyze.py: no shared code, no shuffle bookkeeping. Reads only.

Poems come from stock generate(). For the pointer-less arm the pointer's scores are set to minus infinity, so the
softmax leaves the copy branch nothing. That is a third route, different from both routes in analyze.py. Each poem
is then found on the sheets by its text, which says which tag belongs to which arm.
"""
import math
import os
import re
import sys
from collections import Counter

sys.dont_write_bytecode = True
RUN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(RUN)))
from tools.common import load, poem  # noqa: E402

import torch  # noqa: E402

ON, OFF = load(threads=1), load(threads=1)
stock_scores = OFF._scores
OFF._scores = lambda x, name, index: (torch.full((x.shape[0], x.shape[1], x.shape[1]), -torch.inf, dtype=x.dtype)
                                      if name == "pointer" else stock_scores(x, name, index))
bad = []


def read(name):
    with open(os.path.join(RUN, name), encoding="utf8") as f:
        return f.read()


out = read("output.txt")


def check(label, mine, printed):
    ok = mine == printed
    print(f"{'OK  ' if ok else 'FAIL'} {label}: recount {mine}, output.txt {printed}")
    if not ok:
        bad.append(label)


def printed(pattern):
    """the numbers a line of output.txt gives, as integers"""
    return [int(x) for x in re.search(pattern, out).groups()]


def rows(name):
    return {int(line.split()[0]): line.split()[1:] for line in read(name).splitlines() if line.strip()}


def shown(text):
    return text.replace("\n", "⏎")


def tally(sheet, ratings, guesses, poems):
    """poems: (pointer-less text, other text), any order"""
    pairs = {}
    for block in read(sheet).split("\n\n"):
        if block.strip():
            head, first, second = block.strip("\n").split("\n")
            pairs[int(head[1:])] = [(first[:2], first[4:]), (second[:2], second[4:])]
    where = {frozenset(t for _, t in v): n for n, v in pairs.items()}
    assert len(where) == len(pairs), "two pairs show the same texts"
    rated, guessed = rows(ratings), rows(guesses)
    won, marks, right, seen, pref = Counter(), {"OFF": Counter(), "other": Counter()}, 0, set(), []
    for off, other in poems:
        n = where[frozenset((shown(off), shown(other)))]
        seen.add(n)
        arm = {tag: "OFF" if text == shown(off) else "other" for tag, text in pairs[n]}
        tag, *ms, _ = rated[n]
        won[arm.get(tag, "tie")] += 1
        pref.append({"OFF": 1, "other": -1}.get(arm.get(tag), 0))
        for (t, _), k in zip(pairs[n], ms):
            marks[arm[t]][int(k)] += 1
        right += arm[guessed[n][0]] == "OFF"
    assert len(seen) == len(poems)
    return [won["OFF"], won["other"], won["tie"]], [[marks[a][k] for k in (2, 1, 0)] for a in ("other", "OFF")], right, pref


# ---------- whole poems ----------
matched = [(poem(OFF, s), poem(ON, s)) for s in range(240001, 240121)]
heat = [(poem(OFF, s), poem(ON, s, temperature=1.0)) for s in range(240121, 240181)]
for label, pairs, other in (("matched", matched, "ON"), ("heat", heat, "HOT")):
    won, marks, right, pref = tally("sheet1.txt", "ratings1.txt", "guess1.txt", pairs)
    check(f"{label} pairs won by OFF, {other}, nobody", won,
          printed(rf"{len(pairs)} {label} pairs: OFF preferred (\d+), {other} preferred (\d+), cannot choose (\d+)"))
    for arm, got in zip((other, "OFF"), marks):
        check(f"{label} pairs, marks 2 1 0 for {arm}", got,
              printed(rf"{arm}, {label} pairs +[\d.]+ \((\d+) of \d+\) \[.*?\] +(\d+) +(\d+)"))
    check(f"{label} pairs, pointer-less poem picked out", [right], printed(rf"{label} pairs: pointer-less poem picked out [\d.]+ \((\d+) of"))
    if label == "matched":
        def variety(t):
            return len(set(zip(t, t[1:]))) / (len(t) - 1)

        def rank(v):
            s = sorted(v)
            return [s.index(x) + (s.count(x) + 1) / 2 for x in v]

        x, y = rank([round(variety(a) - variety(b), 9) for a, b in pairs]), rank(pref)
        mx, my = sum(x) / len(x), sum(y) / len(y)
        rho = sum((a - mx) * (b - my) for a, b in zip(x, y)) / math.sqrt(sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y))
        got = [f"{sum(variety(t[i]) for t in pairs) / len(pairs):.3f}" for i in (1, 0)] + [f"{rho:+.3f}"]
        check("distinct bigrams ON, OFF and rank correlation with the preference", got,
              list(re.search(r"  distinct bigrams +([\d.]+) +([\d.]+) +\S+ \[.*?\] +([-+][\d.]+) \[", out).groups()))

k, n = 75, 120
p = 2 * sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n
line = re.search(r"\(75 of 120\) \[([\d.]+), ([\d.]+)\], exact two-sided p ([\d.]+)", out).groups()
check("exact p for 75 of 120", f"{p:.4f}", line[2])
for q in map(float, line[:2]):  # a Wilson bound q is where k/n lies 1.96 standard errors of q away
    z = abs(k / n - q) / math.sqrt(q * (1 - q) / n)
    check(f"interval end {q} is 1.96 standard errors away", abs(z - 1.96) < 0.02, True)

# ---------- couplets ----------
def first_couplet(text):
    found = [(x.group(1), x.group(2), text[:x.start()].count("~")) for x in re.finditer(r"([^~。，？！ \n]+)([~。，？！ \n])", text)]
    for (a, end_a, i), (b, end_b, j) in zip(found, found[1:]):
        if i == j and len(a) == len(b) and len(a) in (4, 5, 6, 7):
            return a + (end_a if end_a in "。，？！" else "。") + b + (end_b if end_b in "。？！" else "。")
    return None


number = {v[0]: k for k, v in rows("sheet2.txt").items()}
rated = rows("ratings2.txt")
for arm, m in (("ON", ON), ("OFF", OFF)):
    marks = Counter()
    for scroll in range(160):
        c = next(filter(None, (first_couplet(poem(m, 250000 + 16 * scroll + j)) for j in range(16))))
        marks[int(rated[number[c]][0])] += 1
    check(f"first couplets, marks 2 1 0 for {arm}", [marks[k] for k in (2, 1, 0)],
          printed(rf"\n  {arm} +[\d.]+ \((\d+) of 160\) \[.*?\] +(\d+) +(\d+)"))

# ---------- stanzas ----------
def closing_stanza(text):
    fits = [s for s in (x.strip(" \n") for x in text[1:].split("~")[:-1]) if 10 <= len(s) <= 30]
    return fits[-1] if fits else None


stanzas = []
for s in range(270001, 270177):
    a, b = closing_stanza(poem(OFF, s)), closing_stanza(poem(ON, s))
    if a and b and a != b:
        stanzas.append((a, b))
won, marks, right, _ = tally("sheet3.txt", "ratings3.txt", "guess3.txt", stanzas)
check("stanza pairs", len(stanzas), 120)
check("stanza pairs won by OFF, ON, nobody", won, printed(r"120 stanza pairs: OFF preferred (\d+), ON preferred (\d+), cannot choose (\d+)"))
for arm, got in zip(("ON", "OFF"), marks):
    check(f"stanza pairs, marks 2 1 0 for {arm}", got, printed(rf"\n  {arm} +ready \(2\) [\d.]+ \((\d+) of 120\) \[.*?\], almost (\d+), broken (\d+), mean mark"))
check("stanza pairs, pointer-less one picked out", [right], printed(r"pointer-less stanza picked out: [\d.]+ \((\d+) of 120"))

# ---------- D11's recipe, from the printed books ----------
rated = {v[0]: int(rows("ratings4.txt")[k][0]) for k, v in rows("sheet4.txt").items()}
books = re.findall(r"^ +\d+  \d (\S+) \| \d (\S+)$", out.split("SHEET 4 UNBLINDED", 1)[1], re.M)
for arm, book in zip(("ON", "OFF"), zip(*books)):
    marks = Counter(rated[c] for c in book)
    check(f"recipe, marks 2 1 0 for {arm}", [marks[k] for k in (2, 1, 0)],
          printed(rf"  {arm} +\d+ different clean couplets in the pool; ready \(2\) [\d.]+ \((\d+) of 120\) \[.*?\], almost (\d+), broken (\d+)"))

print("CROSSCHECK:", "FAIL " + "; ".join(bad) if bad else "PASS")
sys.exit(bool(bad))
