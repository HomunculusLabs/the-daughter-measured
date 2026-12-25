"""Verify brief D18 against output.txt: every number must be printed there verbatim, every table cell must match the
run, and the worded claims must hold. Exits non-zero on any failure."""
import os
import re
import sys

RUN = os.path.dirname(os.path.abspath(__file__))
BRIEF = os.path.expanduser("~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Briefs/"
                           "D18 - moon neuron natural range.md")
out = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()
_, front, body = open(BRIEF, encoding="utf8").read().split("---\n", 2)
main, sources = body.split("## Sources")
bad = 0


def check(name, ok):
    global bad
    bad += not ok
    print(("PASS  " if ok else "FAIL  ") + name)


# ---------- 1. every number token of the text, with word boundaries ----------
text = main
for label in (r"20261224-wave3-D18", r"\bD\d\d\b", r"\bn\d+\b", r"\bL1\b", r"layer-[01]", r"[Ll]ayer 0", r"December 19", r"\[[12]\]"):
    text = re.sub(label, " ", text)                     # labels and names, not results
tokens = sorted(set(re.findall(r"(?<![\w.,])[-+]?\d+(?:,\d{3})*(?:\.\d+)?%?", text)))
for t in tokens:
    core = t.lstrip("+")
    check(f"number {t}", re.search(r"(?<![\w.,])[+]?" + re.escape(core) + r"(?![\w%]|\.\d|,\d)", out) is not None)
print(f"      {len(tokens)} distinct number tokens checked")

# ---------- 2. neuron names used as results ----------
for s in ("1. n43    +2.30%", "2. n87    +1.95%", "3. n7     +1.43%", "strongest helper n41 -3.52%", "strongest helper n41 -3.11%",
          "n125: rank 39 of 128 with +0.12%"):
    check(f"printed: {s}", s in out)
check("rank 39 on both sets", out.count("n125: rank 39 of 128") == 2)

# ---------- 3. first table, cell by cell ----------
cells = {r[0]: r[1:] for r in re.findall(r"^\| (untouched|silenced|held at 0\.[^|]*?|pushed down by [^|]+?) \| (\S+) \| (\S+) \| ([^|]+?) \|$", main, re.M)}
dose = {k: v for k, *v in re.findall(r"^   (0|99% point|largest natural value|positive control)\s+([\d.]+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)$", out, re.M)}
wrote = dict(re.findall(r"^   (intact|silenced|held at its largest natural value|pushed down by that value|pushed down by 12\.3)\s+月 is\s+(\S+) of characters", out, re.M))
r2 = lambda s, d=2: f"{float(s.rstrip('%')):.{d}f}%"  # noqa: E731
z, top, hard = dose["0"], dose["largest natural value"], dose["positive control"]
check("table 1: six rows", len(cells) == 6)
want = {"untouched": (r2(z[1]), r2(z[4]), wrote["intact"]), "silenced": (r2(z[1]), r2(z[2]), wrote["silenced"]),
        "held at 0.53, its 99% point": (r2(dose["99% point"][1]), r2(dose["99% point"][2]), "not run"),
        "held at 0.80, its largest natural value": (r2(top[1]), r2(top[2]), wrote["held at its largest natural value"]),
        "pushed down by 0.80": (r2(top[3]), r2(top[4]), wrote["pushed down by that value"]),
        "pushed down by 12.3 (D13)": (r2(hard[3], 1), r2(hard[4], 1), wrote["pushed down by 12.3"])}
for k, v in want.items():
    check(f"table 1, {k}: {v}", cells.get(k) == v)

# ---------- 4. second table ----------
rows = re.findall(r"^\| (all 28 passages|the poems|the messages|her own 1,000 poems) \| (\S+) \| (\S+) \| (\S+) \|$", main, re.M)
name = {"all 28 passages": "ALL", "the poems": "VERSE", "the messages": "MESSAGE", "her own 1,000 poems": "her own 1,000 poems"}
f1 = {n.strip(): (a, b, c) for n, a, b, c in re.findall(r"^   (.{38})\s+[\d,]+   (\S+) against (\S+),\s+(\S+) times", out, re.M)}
check("table 2: four rows", len(rows) == 4)
for n, a, b, c in rows:
    check(f"table 2, {n}: {a} {b} {c}", f1[name[n]] == (a, b, c))

# ---------- 5. worded claims ----------
for s in ("VERDICT: SUPPORTED", "quantiles: 50% 0.0000, 75% 0.0000, 90% 0.0424, 95% 0.2375, 99% 0.5349, 99.9% 0.6925, largest 0.7965",
          "n125 mean 0.0269, largest 0.7835", "among the 50 characters with at least 0.1% there, 月 rises +15.7%, rank 1", "gates: 1 ok, 2 ok, 3 ok, 4 ok, 5 ok, 6 ok", "1.4069% intact, 1.4086% silenced; change +0.12% of its value [+0.11%, +0.13%]",
          "1 percentage point or more: 1 of 80,000", "at the end of ~我是: value 0.0000", "我是 in the poems: 67 times; n125 on at 3 of them",
          "difference +0.497 [+0.346, +0.626]", "(length of its input weights x sqrt(128)): 3.34", "899 poems unchanged",
          "on at 1.6% of the positions where 月 has a chance of 5% or more, and at 12.4% elsewhere",
          "over all 9,407 positions where it is on: 也 22.9%, 了 14.9%", "she has just read: 了 77.6%", "point toward 太好沒像很這是不 and away from 夕日宵候朝月兒天",
          "月 1.28%, 兒 0.94%", "月 rises +15.7%, rank 1;", "+0.00007 nats per character, rank 73 of 128", "20.1% pushed up by 12.3",
          "1,000 fresh, seeds 181001..182000 -3.30%", "年 39.0%, 歲 38.2%", "歲 is followed by 月 28.0% of the time", "against intact -0.02 points [-0.07, +0.03]",
          "18% or more when pushed one way or the other: 89 of 128", "reach 18%: 6 of 128 neurons", "n41 up 月", "n125 down 月", "你 83, 我 41, 。 41",
          "outside the page's default text: 14 passages", "input side +0.79 and +0.28, output side +0.44 and +0.14", "table costs more on every side: True",
          "1,944 combinations are 1,593 different pairs of numbers; 2 of them match", "matched that closely in 49% of 20,000 draws",
          "table +1.012, learned vectors +0.485 (D15: 1.012 and 0.485)", "unchanged: True"):
    check(f"printed: {s}", s in out)
for p in (r"\bnats?\b", r"\bNLL\b", "ablat", "descriptor", "embedding"):
    line = next(ln for ln in out.splitlines() if ln.strip().startswith(p + " "))
    check(f"absent from the report's text: {p}", line.split()[-2] == "0")
single = {n: v for n, v in f1.items() if n.endswith(" alone")}
pos = [float(v[2]) for v in single.values() if float(v[1]) > 0]
check(f"single passages: ratio from {min(pos)} to {max(pos)}, one with a negative learned part", min(pos) == 1.0 and max(pos) == 8.8
      and [v[1] for v in single.values() if float(v[1]) < 0] == ["-0.08"])
f2 = {n.strip(): c for n, c in re.findall(r"^   (.{38}).*times   \S+ against \S+,\s+(\S+) times$", out, re.M)}
check("uneven comparison: 4.2 on her own 40 poems, 3.3 on the passages", f2["her own 40 poems"] == "4.2" and f2["ALL"] == "3.3")
check("late passages +0.62 and +0.04 on 113 characters", re.search(r"written on Dec 19 .*\s113\s+\+0\.62 against \+0\.04", out) is not None)
quote = "Ablating this ontology hurts blog NLL 4.2× more (+0.70 vs +0.17 nats) than ablating learned token embeddings!"
check("the claim is quoted word for word", quote in " ".join(main.split()) and quote in out)

# ---------- 6. cross-checks against the run ----------
cc = open(os.path.join(RUN, "crosscheck.txt"), encoding="utf8").read() + open(os.path.join(RUN, "crosscheck_n41.txt"), encoding="utf8").read()
for s in ("1.4069% -> 1.4086%, change +0.12%; 1 positions", "n125 is 39 of 128 (+0.12%)", "on at 11.8%, 99% point 0.5349, largest 0.7965",
          "after ~我是 0.86%, over the 1,000 poems 1.191%", "after ~我是 1.49%, over the 1,000 poems 1.681%", "after ~我是 18.03%, over the 1,000 poems 8.495%",
          "ALL: intact 3.385; table in +0.790, table out +0.440, table both +0.909, learned in +0.278, learned out +0.138, learned both +0.412",
          "n41 silenced: chance of 月 -3.11%", "n41 pushed up by 12.3: 月 20.1%"):
    check(f"crosscheck agrees: {s}", s in cc)
print(f"\n{'ALL PASS' if not bad else str(bad) + ' FAILED'}")
sys.exit(bool(bad))
