"""Recount what was added second (E5, E6, the brief's table) without analyze.py or dial.py. Reads only.

Counts come from the poems on disk, stanzas and marks from the sheets and the unblinded listings, whose seeds, settings
and marks crosscheck.py has already found again on its own.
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

torch.set_grad_enabled(False)
bad = []


def read(name):
    with open(os.path.join(RUN, name), encoding="utf8") as f:
        return f.read()


def check(label, mine, printed):
    print(f"{'OK  ' if mine == printed else 'FAIL'} {label}: recount {mine}, output.txt {printed}")
    if mine != printed:
        bad.append(label)


out = read("output.txt")
new = out.split("ADDED SECOND", 1)[1]
with gzip.open(os.path.join(RUN, "poems.json.gz"), "rt", encoding="utf8") as f:
    disk = json.load(f)
corpus = [[r[0] for k in sorted(k for k in disk if k.startswith("corpus ")) for r in disk[k][a]] for a in range(9)]


def bigrams(ts):
    return sum(len({t[i:i + 2] for i in range(len(t) - 1)}) / (len(t) - 1) for t in ts) / len(ts)


def love(ts):
    return sum(len(re.findall("愛你", t)) for t in ts) / len(ts)


def late(ts):
    """share of 。 41 to 79 characters into a stanza that are followed by ~"""
    n = hit = 0
    for t in ts:
        start = 0
        for part in re.split("(~)", t)[2:]:
            if part == "~":
                start += 1
                continue
            for i, c in enumerate(part):
                at = start + i + 1  # place of this character in the poem
                if c == "。" and i + 1 >= 41 and at < 80:
                    n, hit = n + 1, hit + (i == len(part) - 1)
            start += len(part)
    return hit / n


# ---------- E5 ----------
raw = [[r[0] for r in arm] for arm in disk["scores times dial"]] + [corpus[8][:500]]
for name, f in (("distinct bigrams", bigrams), ("closing 41-79", late), ("愛你", love)):
    v = [f(ts) for ts in raw]
    line = re.search(rf"\n  {name}: (.*?) at x 0 / .*?each quarter-turn: (.*?); a break", new)
    check(f"E5 {name}", [f"{x:.4f}" for x in v], line.group(1).split(" / "))
    check(f"E5 {name}, share done by each quarter-turn", [f"{(b - a) / (v[4] - v[0]):.3f}" for a, b in zip(v, v[1:])],
          re.findall(r"(-?[\d.]+) \[", line.group(2)))

# ---------- the table ----------
for name, f, form in (("distinct bigrams", bigrams, "{:.3f}"), ("愛你", love, "{:.2f}"), ("closing 41-79", lambda t: 100 * late(t), "{:.1f}%"),
                      ("never closes", lambda ts: 100 * sum("~" not in t[1:] for t in ts) / len(ts), "{:.1f}%")):
    check(f"table, {name}", [form.format(f(corpus[a])) for a in (0, 2, 4, 6, 8)],
          re.search(rf"\n  {name}: (.*)", new.split("THE BRIEF'S TABLE", 1)[1]).group(1).split(" / "))

# ---------- E6 ----------
m = load(threads=1)


def sure(text):
    """(geometric mean, plain mean) of the probabilities she gives the characters. D24 and analyze.py use the first."""
    ids = torch.tensor([m.encode("~" + text)])
    p = m.forward(ids[:, :-1]).exp()[0]
    p = p[torch.arange(len(p)), ids[0, 1:]]
    return float(p.prod() ** (1 / len(p))), float(p.mean())


for k, dials, stop in ((2, "0 0.25 0.5 0.75 1".split(), "\n----"), (3, "0 0.25 0.5".split(), "\n----")):
    text = dict(re.findall(r"^(\d+)  (.*)$", read(f"sheet{k}.txt"), re.M))
    arms = {d: [] for d in dials}
    for n, at, mark in re.findall(r"^#(\d+) \d+ at ([\d.+]+): (\d)", out.split(f"SHEET {k} UNBLINDED", 1)[1].split(stop, 1)[0], re.M):
        t = text[n].replace("⏎", "\n")
        for d in at.split("+"):
            arms[d].append((sure(t), t, mark))
    plain = [r[2] for d in dials for r in sorted(arms[d], key=lambda r: -r[0][1])[:len(arms[d]) // 3]]
    print(f"note: sheet {k}, surest third by the plain mean instead: reads well {plain.count('2')} of {len(plain)}")
    top, rest = [], []
    for d in dials:
        row = sorted(arms[d], key=lambda r: -r[0][0])
        top += row[:len(row) // 3]
        rest += row[len(row) // 3:]
    for name, part in (("surest third", top), ("the rest", rest)):
        got = re.search(rf"\n  sheet {k}, {name}: reads well [\d.]+ \((\d+) of (\d+)\).*?has 愛你 [\d.]+ \((\d+) of .*?; (\d+) different", new).groups()
        check(f"E6 sheet {k}, {name}: read well, all, with 愛你, different",
              [str(sum(r[2] == "2" for r in part)), str(len(part)), str(sum("愛你" in r[1] for r in part)), str(len({r[1] for r in part}))], list(got))

print("CROSSCHECK 2:", "FAIL " + "; ".join(bad) if bad else "PASS")
sys.exit(bool(bad))
