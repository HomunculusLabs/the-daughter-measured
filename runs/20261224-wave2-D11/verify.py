"""Check brief D11 and its index line against this run's files. Reads only.

1. Every number in the brief's body and in the index line stands verbatim, as a whole token, in output.txt.
2. Table rows and the key claims match the labelled lines they come from, not just any line.
3. The sheets and ratings still have the hashes logged in PREREG.md before each unblinding.
4. recipe.py rebuilt the tested set (crosscheck.txt), and the weights file is unchanged.
"""
import hashlib
import os
import re
import sys

RUN = os.path.dirname(os.path.abspath(__file__))
BRIEF = os.path.expanduser("~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Briefs/"
                           "D11 - temperature sweep.md")
WEIGHTS = os.path.expanduser("~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors")


def read(name):
    with open(os.path.join(RUN, name), encoding="utf8") as f:
        return f.read()


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


out, prereg = read("output.txt"), read("PREREG.md")
brief = open(BRIEF, encoding="utf8").read().split("---\n", 2)[2]
bad = []

# ---------- 1. verbatim numbers ----------
NUM = r"[-+]?\d+(?:\.\d+)?"
for name, text in (("brief", brief), ("index line", read("index_line.txt"))):
    text = re.sub(r"\[\[.*?\]\]", " ", text)
    text = text.replace("runs/20261224-wave2-D11", " ").replace("20261224-wave2-D11", " ")
    text = re.sub(r"\bD\d\d\b|^- 2026-12-24", " ", text)
    tokens = re.findall(rf"(?<![\w.])(?:\d+\.\.\d+|{NUM})(?![\w])", text)
    missing = [t for t in sorted(set(tokens)) if not re.search(rf"(?<![\d.]){re.escape(t)}(?!\d)(?!\.\d)", out)]
    print(f"{name}: {len(tokens)} numbers, {len(set(tokens))} distinct, missing from output.txt: {missing or 'none'}")
    bad += missing

# ---------- 2. numbers in the right place ----------
def section(title):
    return out.split(title, 1)[1].split("=" * 92, 2)[1]


def expect(label, ok):
    print(f"  {'OK  ' if ok else 'FAIL'} {label}")
    if not ok:
        bad.append(label)


sweep = {r.split()[0]: r.split() for r in section("SWEEP — means").splitlines() if re.match(r"  [\d.]+ +[\d.]+ ", r)}
lines = {r.split()[0]: r.split() for r in section("STANZA STRUCTURE").splitlines() if re.match(r"  [\d.]+ +\d+ of 200", r)}
read1 = {r.split()[0]: re.search(r"\((\d+ of \d+)\)", r).group(1)
         for r in section("BLIND READ 1").splitlines() if re.match(r"  [\d.]+ .*\(\d+ of \d+\)", r)}
rows = [[c.strip(" *") for c in r.strip("|").split("|")] for r in brief.splitlines() if re.match(r"\| \d", r)]
for r in rows:
    key = "1" if r[0] == "1.0" else r[0]
    _, d, ai, st, own, _, copy = sweep[key]
    want = [d, ai, st, own, copy, lines[key][6], read1[key].replace("0 of 0", "none found")]
    expect(f"sweep row {r[0]}", r[1:] == want)

arms = {re.split(r"\s{2,}", r.strip())[0]: r for r in section("BLIND READ 3").splitlines() if re.search(r"\d+ of 60  ", r)}
table = [[c.strip(" *") for c in r.strip("|").split("|")] for r in brief.splitlines() if re.search(r"\| \*{0,2}\d+ of 60", r)]
names = ["U at 0.85", "C_16 at 1", "B_16 at 0.7", "B_16 at 0.85", "B_16 at 1", "B_64 at 0.85"]
expect("recipe table has six rows", len(table) == 6)
for name, r in zip(names, table):
    row = arms[name]
    good = re.findall(r"(\d+ of 60) \[", row)[-1]
    broken = re.search(r"\]\s+[\d.]+\s+([\d.]+)", row).group(1)
    expect(f"recipe row {r[0]} at {r[1]}: {r[3]}, {r[4]}", [r[3], r[4]] == [good, broken])

flat = re.sub(r"\s+", " ", brief)
for line, quote in (
        ("B_16 at 0.85 minus U at 0.85: +0.333 [+0.167, +0.500]", "first couplet found by +0.333 [+0.167, +0.500]"),
        ("B_16 at 0.85 minus C_16 at 1: +0.300 [+0.133, +0.467]", "the preregistered one by +0.300 [+0.133, +0.467]"),
        ("B_16 at 0.85 minus B_16 at 1: +0.200 [+0.017, +0.367]", "0.85 beats 1.0 (+0.200 [+0.017, +0.367])"),
        ("B_16 at 0.85 minus B_16 at 0.7: +0.133 [-0.050, +0.300]", "sheet (+0.133 [-0.050, +0.300])"),
        ("B_64 at 0.85 minus B_16 at 0.85: +0.133 [-0.017, +0.300]", "includes 0 (+0.133 [-0.017, +0.300])"),
        ("NP_8 minus C_8: +0.071 [-0.055, +0.202]", "no clear gain (+0.071 [-0.055, +0.202])"),
        ("change +0.086 [-0.005, +0.176]", "last sheet (+0.086 [-0.005, +0.176]"),
        ("at both): -0.115 [-0.144, -0.086]", "changes by -0.115 [-0.144, -0.086] from 0.7 to 1.3"),
        ("PREREGISTERED VERDICT: PARTIALLY SUPPORTED (1 of 3", "PARTIALLY SUPPORTED**, 1 of 3 predictions"),
        ("sheet 3: 25 of 30, 14 of 30", "25 of 30 against 14 of 30 on the fresh poems"),
        ("her habits, sheet 3: 我也 in 17 of 60, 愛你 in 5 of 60", "in 17 of 60"),
        ("N = 16: 1600 poems, 5.7, N = 64: 6400 poems, 22.9", "1600 poems, 5.7 minutes on one CPU thread (22.9 at 64"),
        ("ready share by third, low to high: 0.122, 0.404, 0.685", "0.122, 0.404 and 0.685")):
    expect(quote, line in out and quote in flat)
fresh = section("THE FRESH BOOK")
for i, couplet in ((1, "你的名字，我聽見了。"), (21, "一個千年。你說我的。"), (41, "聽你唱了。她會記得。"), (44, "枝上風起，你還在嗎。")):
    expect(f"example {couplet} is entry {i}", bool(re.search(rf"^ +{i}  rated \d .*{couplet}$", fresh, re.M)) and couplet in brief)

# ---------- 3. and 4. files ----------
for name in ("ratings1.txt", "sheet1.txt", "ratings2.txt", "ratings3.txt", "sheet3.txt", "sheet2.txt"):
    expect(f"{name} has the hash logged before unblinding", sha(os.path.join(RUN, name)) in prereg)
expect("recipe.py rebuilt the tested set", "60 of 60 entries equal output.txt, in order" in read("crosscheck.txt"))
expect("weights unchanged", sha(WEIGHTS) == "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
       and "weights file unchanged on disk: True" in out)
print("VERIFY:", "FAIL" if bad else "PASS")
sys.exit(bool(bad))
