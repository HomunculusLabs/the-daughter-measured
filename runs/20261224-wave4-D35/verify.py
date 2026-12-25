"""Check brief D35 and the proposed index line against this run's files. Reads only. (After D23's verify.py.)

1. Every number in the brief's body and in the index line stands verbatim, as a whole token, in output.txt.
2. Table rows, examples and claims match the labelled lines they come from, not just any line.
3. Lists, sheets, ratings and guesses still have the hashes logged in PREREG.md before each unblinding.
4. The preregistered part of output.txt is what the frozen script printed. crosscheck.py and recipe.py passed. Weights unchanged.

    python verify.py [another copy of the brief]
"""
import hashlib
import os
import re
import sys

RUN = os.path.dirname(os.path.abspath(__file__))
BRIEF = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(
    "~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Briefs/D35 - pointer off themed scrolls.md")
WEIGHTS = os.path.expanduser("~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors")
sys.dont_write_bytecode = True
sys.path.insert(0, RUN)
import themes as T  # noqa: E402


def read(name):
    with open(os.path.join(RUN, name), encoding="utf8") as f:
        return f.read()


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


out, prereg = read("output.txt"), read("PREREG.md")
brief = open(BRIEF, encoding="utf8").read().split("---\n", 2)[2]
flat, bad = re.sub(r"\s+", " ", brief), []


def expect(label, ok):
    print(f"  {'OK  ' if ok else 'FAIL'} {label}")
    if not ok:
        bad.append(label)


# ---------- 1. verbatim numbers ----------
for name, text in (("brief", brief), ("index line", read("index_line.txt"))):
    text = re.sub(r"\[\[.*?\]\]", " ", text).replace("20261224-wave4-D35", " ")
    text = re.sub(r"\bD\d\d\b|^- 2026-12-24", " ", text)
    tokens = re.findall(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?!\w)", text)
    missing = [t for t in sorted(set(tokens)) if not re.search(rf"(?<![\d.]){re.escape(t)}(?!\d)(?!\.\d)", out)]
    print(f"{name}: {len(tokens)} numbers, {len(set(tokens))} distinct, missing from output.txt: {missing or 'none'}")
    bad += missing


# ---------- 2. numbers in the right place ----------
def section(title):
    return out.split(title, 1)[1].split("=" * 100, 2)[1]


def row(start, part):
    return next(x for x in part.splitlines() if x.startswith(f"  {start}"))


def cells(line):
    return [c.strip(" *") for c in line.strip().strip("|").split("|")]


tables = [cells(x) for x in brief.splitlines() if x.startswith("|") and not x.startswith("|--")]
one, two = section("P2, P3 — THE BLIND READ"), section("E1 — SECOND BLIND READ")
for first, arm in (("pointer off, D23's six themes", "OFF6"), ("D23's tested set (pointer on)", "ON6"), ("D11's tested set (any theme)", "BOOK"),
                   ("pointer off, five new themes", "OFF5"), ("pointer on, five new themes", "ON5")):
    line, got = row(arm + ", ", one), next(c for c in tables if c[0] == first)
    parts = re.findall(r"(\d+ of \d+), \d\.\d+", line)
    expect(f"first sheet, {arm}: {got[1:]}", got[1] == parts[0] and got[2] == (parts[1] if arm != "BOOK" else ""))
for first, arm in (("D23's: pointer on, 9600 poems", "R1"), ("pointer off, 9600 poems, same seeds", "R2"), ("pointer off, 38400 poems (v2)", "R3")):
    parts = re.findall(r"(\d+ of \d+), \d\.\d+", row(arm + ", ", two))
    split = re.search(r"six themes (\d+ of 120), five new (\d+ of 100)", row(arm + ": D23's", two)).groups()
    got = next(c for c in tables if c[0] == first)
    expect(f"second sheet, {arm}: {got[1:]}", got[1:] == parts[:2] + list(split))

themes = {}
for line in two.splitlines():
    hit = re.match(r"^  ([a-z ]+?) +(\d+) +(\d+) +(\d+) +(\d+) +(\d+) +(\d+) +(\d+) +(\d+) +(\d+)$", line)
    if hit:
        themes[hit[1]] = hit.groups()[1:]
examples = section("EXAMPLES — slot 1 of every theme, pointer off, fixed in advance")
for t in T.THEMES:
    got = next(c for c in tables if len(c) == 4 and re.sub(r" [^a-z ]+$", "", c[0]) == t)
    v, (couplet, mark) = themes[t], re.search(rf"^  {t} +(\S+)  rated (\d)", examples, re.M).groups()
    expect(f"theme table, {t}: {got[1]}, {got[2]}, {couplet} ({mark})",
           got[1] == f"{v[0]} → {v[2]}" and got[2] == f"{v[6]} → {v[8]}" and got[3].startswith(couplet + " ") and got[3].endswith("Almost.") == (mark == "1") and mark != "0"
           and (t in T.D23_THEMES or got[0].endswith(T.LISTS[t])))

for line, quote in (
        ("average, D23's six themes  off 2.58 [2.42, 2.74], on 1.28 [1.17, 1.40], ratio 2.01 [1.82, 2.22]", "2.58 with the pointer off, 1.28 with it on, ratio 2.01 [1.82, 2.22]"),
        ("on 1.21 [1.10, 1.32], ratio 2.02 [1.83, 2.23]", "On fresh seeds the ratio is 2.02 [1.83, 2.23]"),
        ("stays above 1.5: lower end 1.82 -> True", "at least 1.5 times as many themed couplets. The whole interval is above that"),
        ("P2 good themed scrolls, OFF6 minus ON6: +0.050 [-0.067, +0.167]; stays above -0.15 -> True", "The difference is +0.050 [-0.067, +0.167], above my bar of -0.15"),
        ("P3 reads well, OFF6 minus BOOK: -0.025 [-0.167, +0.117]; stays above -0.15 -> False", "differs by -0.025 [-0.167, +0.117], and the interval reaches just past the same bar"),
        ("PREREGISTERED VERDICT: PARTIALLY SUPPORTED (2 of 3 predictions hold)", "PARTIALLY SUPPORTED**, 2 of 3 predictions"),
        ("D23's reader on ON6 76 of 120, me on ON6 70 of 120, me on OFF6 76 of 120", "D23's reader gave its set 76 of 120, I gave the same set 70"),
        ("D11's reader on BOOK 39 of 60, me 42 of 60", "D11's reader gave its set 39 of 60, I gave it 42"),
        ("same call on 'reads well' 100 of 114, kappa", "for 100 of 114 and 47 of 56 couplets"),
        ("same call on 'reads well' 47 of 56, kappa", "for 100 of 114 and 47 of 56 couplets"),
        ("good themed scrolls, R3 minus R2: +0.095 [+0.009, +0.182]", "Four times the poems: +0.095 [+0.009, +0.182]"),
        ("good themed scrolls, R2 minus R1: +0.109 [+0.023, +0.195]", "at the same size: +0.109 [+0.023, +0.195] here"),
        ("good themed scrolls, all eleven:      off 119 of 220, on 116 of 220, +0.014 [-0.073, +0.100]", "but +0.014 [-0.073, +0.100] for all eleven themes on the first sheet"),
        ("pointer off 242 of 440, on 215 of 440, +0.061 [+0.000, +0.120]", "Both together give +0.061 [+0.000, +0.120]"),
        ("off  37.71   on  21.28", "37.71% of her couplet-shaped pairs have no character twice, against 21.28% with the pointer"),
        ("off   0.88   on   0.94", "(0.88% of her text against 0.94%)"),
        ("at the same confidence (eight classes) +0.021 [-0.045, +0.088]", "read no better (+0.021 [-0.045, +0.088])"),
        ("sheet 2: 0.00 to 0.03: 7 of 39 (0.179), 0.03 to 0.05: 61 of 137 (0.445), 0.05 to 0.08: 125 of 199 (0.628), 0.08 to 1.00: 164 of 205",
         "164 of 205 couplets at 0.08 or more read well, 125 of 199 from 0.05 to 0.08, 61 of 137 from 0.03 to 0.05, and 7 of 39 below that"),
        ("the 38400 pointer-off poems took 723 s, one thread on a busy box", "38400 poems instead of 9600 (723 seconds on one busy CPU thread)"),
        ("good-scrolls.txt: 273 good themed scrolls from the pointer-off sets of both sheets", "has 273 pointer-off scrolls that I read blind"),
        ("garden 34, winter 27, lamp and wine 23, clothes 25, music 23, jade and gold 25, letters 25, home 20", "20 to 34 scrolls for each of the eleven themes"),
        ("right: 44 of 100, 0.440", "I guessed the batch behind 100 couplets and was right 44 times"),
        ("themes.py: 11 themes, 67 listed characters, all in her alphabet of 384", "All 67 listed characters are in her alphabet"),
        ("scroll words she can read: 20 of 40", "40 scroll words she can read 20"),
        ("without a theme: 貓", "except 貓 (cat)"),
        ("home           confidence 0.08 or more:    7   0.05 or more:   25", "holds 25 couplets for home, 44 for lamp and wine and 407 for garden"),
        ("lamp and wine  confidence 0.08 or more:    9   0.05 or more:   44", "holds 25 couplets for home, 44 for lamp and wine and 407 for garden"),
        ("garden         confidence 0.08 or more:  106   0.05 or more:  407", "holds 25 couplets for home, 44 for lamp and wine and 407 for garden"),
        ("R2 of 220: 我也 35,", "in 52 of the 220 scrolls of v2, against 35 of 220 from the smaller pointer-off batch"),
        ("R3 of 220: 我也 52,", "in 52 of the 220 scrolls of v2, against 35 of 220 from the smaller pointer-off batch"),
        ("照 7/0/10", "照 (to shine) showed a lamp in 0 of 10 couplets"), ("金 11/11/20", "金 (gold) showed gold in 11 of 20"),
        ("sheet.txt: 527 different couplets", "two blind sheets, 527 and 580 couplets"), ("sheet2.txt: 580 different couplets", "two blind sheets, 527 and 580 couplets")):
    expect(quote, line in out and quote in flat)
counts = [int(n) for n in re.findall(r" (\d+)(?:,|$)", out.split("pointer-off sets of both sheets; ")[1].splitlines()[0])]
expect("smallest and largest theme in good-scrolls.txt are 20 and 34, 273 in all", (min(counts), max(counts), sum(counts), len(counts)) == (20, 34, 273, 11))

# ---------- 3. and 4. files ----------
for name in ("themes.py", "sheet.txt", "ratings.txt", "guess-sheet.txt", "guess.txt", "sheet2.txt", "ratings2.txt", "poems-off.json.gz"):
    expect(f"{name} has the hash logged before unblinding", sha(os.path.join(RUN, name)) in prereg)
expect("analyze-prereg.py is the script frozen before the read", sha(os.path.join(RUN, "analyze-prereg.py")) in prereg)


def prereg_part(name):
    return re.sub(r"^.*(UserWarning|cpu = ).*\n", "", read(name), flags=re.M).split("\nEXPLORATORY from here on")[0].split("\nweights file unchanged")[0].rstrip("#\n")


expect("the preregistered part of output.txt is what the frozen script printed", prereg_part("output.txt") == prereg_part("output-stage3.txt"))
expect("crosscheck.py passed", read("crosscheck.txt").rstrip().endswith("CROSSCHECK: PASS"))
check = read("recipe-check.txt")
expect("recipe.py passed", check.rstrip().endswith("RECIPE: PASS") and check.count("220 of 220 scrolls equal output.txt") == 2)
expect("weights unchanged", sha(WEIGHTS) == "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90" and "weights file unchanged on disk: True" in out)
print("VERIFY:", "FAIL" if bad else "PASS")
sys.exit(bool(bad))
