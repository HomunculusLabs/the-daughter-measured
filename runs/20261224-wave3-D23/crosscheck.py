"""Second look at D23's headline numbers. Shares no code with analyze.py: stock Daughter functions, regular
expressions and plain counting only. Reads poems.json.gz, the sheets, the ratings and output.txt; prints OK or FAIL.

    nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python crosscheck.py
"""
import gzip
import json
import os
import re
import sys

sys.dont_write_bytecode = True
RUN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(RUN)))
from tools.common import load  # noqa: E402

import torch  # noqa: E402

import openings as O  # noqa: E402

out = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()
bad = 0


def check(label, got, where):
    """got has to stand in the line of output.txt that starts with `where`"""
    global bad
    line = next((x for x in out.splitlines() if x.strip().startswith(where)), "")
    ok = got in line
    bad += not ok
    print(f"{'OK  ' if ok else 'FAIL'} {label}: {got}")


poems = json.load(gzip.open(os.path.join(RUN, "poems.json.gz"), "rt", encoding="utf8"))
steered, bare = ([r[0] for r in poems[k]] for k in ("steered", "bare"))
openings = [(t, o) for t in O.THEMES for form in O.FORMS for o in O.OPENINGS[t][form]]
MARK = r"[~。，？！ \n]"


def share(texts, chars, skip=0):
    """listed characters / all characters that are not marks, words from NOT_THEME blanked first"""
    n = h = 0
    for x in texts:
        y = x
        for w in O.NOT_THEME:
            y = y.replace(w, "".join("○" if c in "".join(O.THEMES[t][0] for t in O.THEMES) else c for c in w))
        y = re.sub(MARK, "", y[skip:])
        n += len(y)
        h += len(re.findall(f"[{chars}]", y)) if chars else 0
    return h / n


def own_part(text, opening):
    """what she writes after the line that contains the opening"""
    rest = text[1 + len(opening):]
    return rest if opening[-1] == "。" else re.sub(rf"^.*?(?={MARK}|$)", "", rest, count=1, flags=re.S)


# 1. theme rates, echo, and the strict count, averaged over the 20 openings of a theme and then over themes
mean = lambda v: sum(v) / len(v)  # noqa: E731
cell = {k: {t: [] for t in O.THEMES} for k in ("s", "b", "rs", "rb", "es", "eb")}
for i, (t, o) in enumerate(openings):
    s, b, chars = steered[32 * i:32 * i + 32], bare[32 * i:32 * i + 32], O.THEMES[t][0]
    given, left = "".join(c for c in chars if c in o), "".join(c for c in chars if c not in o)
    assert all(x.startswith("~" + o) for x in s)
    cell["s"][t].append(share(s, chars, 1 + len(o)))
    cell["b"][t].append(share(b, chars, 1))
    cell["es"][t].append(share(s, given, 1 + len(o)))
    cell["eb"][t].append(share(b, given, 1))
    cell["rs"][t].append(share([own_part(x, o) for x in s], left))
    cell["rb"][t].append(share(b, left, 1))
avg = {k: mean([mean(v) for v in d.values()]) for k, d in cell.items()}
part_a, part_b = out.split("(a) DOES SHE STEER?")[1], out.split("(b) THEME OR ECHO?")[1]
for t in O.THEMES:
    row = next(x for x in part_a.splitlines() if x.startswith(f"  {t}"))
    want = f"{100 * mean(cell['b'][t]):.2f}%", f"{100 * mean(cell['s'][t]):.2f}%"
    ok = re.findall(r"[\d.]+%", row)[:2] == list(want)
    bad += not ok
    print(f"{'OK  ' if ok else 'FAIL'} (a) {t}: {want[0]} -> {want[1]}")
for label, part, a, b in (("(a) average", part_a, "b", "s"), ("(b) average", part_b, "rb", "rs")):
    row = next(x for x in part.splitlines() if x.startswith("  average"))
    want = [f"{100 * avg[a]:.2f}%", f"{100 * avg[b]:.2f}%", f"{100 * (avg[b] - avg[a]):+.2f}"]
    ok = all(w in row for w in want)
    bad += not ok
    print(f"{'OK  ' if ok else 'FAIL'} {label}: {' '.join(want)}")
check("echo share", f"{(avg['es'] - avg['eb']) / (avg['s'] - avg['b']):.3f}", "S4: share of the whole gain")

# 2. the pointer switch: D06's other route (stock forward, copied part taken out, renormalised) writes the same poems
m = load(threads=1)


@torch.no_grad()
def without_pointer(prompt, seed, n=80):
    g, ids = torch.Generator().manual_seed(seed), m.encode(prompt)
    for _ in range(n):
        cache = {}
        x = torch.tensor([ids])
        p = m.forward(x, cache)[0, -1].exp() - torch.zeros(384, dtype=torch.float64).index_add_(0, x[0], cache["copy"][0, -1])
        lp = (p / p.sum()).log()
        lp[1] = -torch.inf
        ids.append(int(torch.multinomial((lp / 0.85).softmax(-1), 1, generator=g)))
    return m.decode(ids)


import analyze as A  # noqa: E402  (only to ask it for its pointer-off poems)

jobs = [("~" + o, 230_000 + 32 * i) for i, (_, o) in enumerate(openings)][::10]
theirs = [r[0] for r in A.write_poems(m, jobs, pointer=False)]
same = sum(without_pointer(p, s) == x for (p, s), x in zip(jobs, theirs))
bad += same != len(jobs)
print(f"{'OK  ' if same == len(jobs) else 'FAIL'} pointer off, two routes, same poems: {same} of {len(jobs)}")

# 3. the blind reads, recounted from the lists in output.txt, the sheets and the rating files
for sheet, ratings, arms in (("sheet.txt", "ratings.txt", (("B, bare", "B, bare"), ("S, steered", "S, steered  "), ("SF, steered + filter", "SF, steered"), ("BF, bare + filter", "BF, bare"))),
                             ("sheet2.txt", "ratings2.txt", (("R, any theme (D11's recipe)", "R, any"), ("FW, bare batch + filter", "FW, bare"), ("SW, openings + filter", "SW, openings")))):
    text = dict(re.findall(r"^(\d+) (\S+)$", open(os.path.join(RUN, sheet), encoding="utf8").read(), re.M))
    rated = {text[n]: r for n, r in re.findall(r"^(\d+) ([012]) ", open(os.path.join(RUN, ratings), encoding="utf8").read(), re.M)}
    for name, row in arms:
        part = out.split(f"ALL PICKS — {name}:")[1].split("=" * 100)[1]
        picks = re.findall(r"^  [a-z ]+? +\d+  \d  \S+ +\d\.\d{3}  (\S+)", part, re.M)
        assert all(p in rated for p in picks) and len(set(picks)) == len(picks)
        lines = {l for p in picks for l in re.findall(r"[^。，？！]+", p)}
        assert len(lines) == 2 * len(picks), "a line is used twice"
        check(f"{name}, reads well", f"({sum(rated[p] == '2' for p in picks)} of {len(picks)})", row)
# 4. E3's five-line openings, read with recipe.py's parser
import recipe as R  # noqa: E402

bare_all = [r[0] for k in ("bare", "extra") for r in poems[k]]
per_100 = lambda texts, o, t: 100 * mean([sum(R.shows(c, O.THEMES[t][0]) for c in R.couplets(x, o)) for x in texts])  # noqa: E731
for pointer, word in ((True, "on "), (False, "off")):
    cells = [(t, "".join(O.OPENINGS[t]["line"][r:] + O.OPENINGS[t]["line"][:r])) for t in O.THEMES for r in range(5)]
    texts = [x[0] for x in A.write_poems(m, [("~" + o, 290_000 + 64 * (90 + i) + j) for i, (_, o) in enumerate(cells) for j in range(64)], pointer=pointer)]
    gain, pairs = [], []
    for i, (t, o) in enumerate(cells):
        part = texts[64 * i:64 * i + 64]
        gain.append(share(part, O.THEMES[t][0], 1 + len(o)) - share(bare_all, O.THEMES[t][0], 1))
        pairs.append(per_100(part, o, t))
    row = re.search(rf"^  5 +29\.3 +{word} .*$", out, re.M).group()
    ok = f" {100 * mean(gain):+.2f} [" in row and f" {mean(pairs):.1f} [" in row
    bad += not ok
    print(f"{'OK  ' if ok else 'FAIL'} five lines, pointer {word}: theme gain {100 * mean(gain):+.2f}, themed couplets per 100 poems {mean(pairs):.1f}")
check("bare, themed couplets per 100 poems", f"{mean([per_100(bare_all, '', t) for t in O.THEMES]):.1f}", "bare: themed clean pairs per 100 poems")

print("CROSSCHECK:", "FAIL" if bad else "PASS")
sys.exit(bool(bad))
