"""Check brief D24 and the suggested index line against this run's files. Reads only.

1. Every number in both stands verbatim, as a whole token, in output.txt.
2. Table rows and claims match the labelled lines they come from, not just any line.
3. Sheets, ratings, guesses and the script have the hashes logged in PREREG.md.
4. The preregistered part of output.txt is what the first unblinding printed; crosscheck.py passed; weights unchanged.
"""
import hashlib
import os
import re
import sys

RUN = os.path.dirname(os.path.abspath(__file__))
BRIEF = os.path.expanduser("~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Briefs/"
                           "D24 - pointer off readability.md")
WEIGHTS = os.path.expanduser("~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors")


def read(name):
    with open(os.path.join(RUN, name), encoding="utf8") as f:
        return f.read()


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


out, prereg = read("output.txt"), read("PREREG.md")
with open(BRIEF, encoding="utf8") as f:
    brief = f.read().split("---\n", 2)[2]
bad = []


def expect(label, ok):
    print(f"  {'OK  ' if ok else 'FAIL'} {label}")
    if not ok:
        bad.append(label)


# ---------- 1. verbatim numbers ----------
for name, text in (("brief", brief), ("index line", read("index_line.txt"))):
    text = re.sub(r"\[\[.*?\]\]", " ", text).replace("20261224-wave3-D24", " ")
    text = re.sub(r"\bD\d\d\b|^- 2026-12-24|sheet\d\.txt|PREREG\.md", " ", text)
    tokens = re.findall(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?!\w)", text)
    missing = [t for t in sorted(set(tokens)) if not re.search(rf"(?<![\d.]){re.escape(t)}(?!\d)(?!\.\d)", out)]
    print(f"{name}: {len(tokens)} numbers, {len(set(tokens))} distinct, missing from output.txt: {missing or 'none'}")
    bad += missing

# ---------- 2. numbers in the right place ----------
def ints(pattern):
    return [int(x) for x in re.search(pattern, out).groups()]


def share(line):
    """k and n of the first '(k of n)' on the line that starts like this"""
    return ints(rf"\n *{line}.*?\((\d+) of (\d+)\)")


table = [[c.strip(" *") for c in r.strip("|").split("|")] for r in brief.splitlines() if re.match(r"\| (?!what|--)", r)]
cells = [[int(x) for c in r[1:] for x in re.findall(r"\d+", c)] for r in table]
won = lambda label, other: ints(rf"{label}: OFF preferred (\d+), {other} preferred (\d+), cannot choose (\d+)")
want = [
    won("120 matched pairs", "ON")[:2] + share("matched pairs: pointer-less poem picked out"),
    share("OFF, matched pairs") + share("ON, matched pairs"),
    ints(r"\n  OFF +[\d.]+ \((\d+) of (160)\)") + ints(r"\n  ON +[\d.]+ \((\d+) of (160)\)"),
    won("60 heat pairs", "HOT")[:2] + share("heat pairs: pointer-less poem picked out"),
    won("120 stanza pairs", "ON") + share("pointer-less stanza picked out"),
    share("OFF +\\d+ different clean couplets") + share("ON +\\d+ different clean couplets"),
]
expect("table has six rows", len(table) == 6)
for r, got, target in zip(table, cells, want):
    expect(f"row '{r[0]}': {got}", got == target)

flat = re.sub(r"\s+", " ", brief)
CLAIMS = (  # (regex that must match one line of output.txt, words that must stand in the brief)
    (r"decided pairs: 0\.625 \(75 of 120\) \[0\.536, 0\.706\]", "in 0.625 of the pairs [0.536, 0.706]"),
    (r"^PREREGISTERED VERDICT: PARTIALLY SUPPORTED \(1 of 3", "PARTIALLY SUPPORTED**, 1 of 3 predictions"),
    (r"^P2 .*stays above -0\.15: lower end -0\.181 -> False", "lose more than 0.15"),
    (r"ready, OFF minus ON, paired by scroll: -0\.075 \[-0\.181, \+0\.031\]", "difference is -0.075 [-0.181, +0.031]"),
    (r"repeats its line: ready ON .*\(12 of 12\).*OFF .*\(1 of 1\)", "12 couplets with the pointer do and 1 without"),
    (r"two different lines: ready ON .*\(59 of 148\).*OFF .*\(58 of 159\)", "59 of 148 read well with the pointer and 58 of 159 without"),
    (r"^  distinct bigrams .*\+0\.203 \[\+0\.033, \+0\.374\] +0\.0278 +0\.2780", "+0.203 [+0.033, +0.374], corrected p 0.2780"),
    (r"strongest: distinct bigrams; measures below 0\.05 after Holm: none", "None of ten measures does"),
    (r"^  distinct bigrams +0\.902 +0\.955 .* \+0\.015 \[", "even that is gone (+0.015)"),
    (r"rule 'more distinct bigrams' 0\.900 \(108 of 120\)", "pointer-less one in 108 of 120 pairs"),
    (r"decided pairs: 0\.647 \(77 of 119\) \[0\.558, 0\.727\]", "same (0.647 [0.558, 0.727])"),
    (r"guess wrong: OFF preferred 1, ON 7, .*\(1 of 8\)", "poem 1 of 8 times"),
    (r"guess wrong: OFF preferred 19, ON 15, .*\(19 of 34\)", "it was 19 of 34"),
    (r"^  confidence .*-0\.003 \[-0\.013, \+0\.007\] +\+0\.297 \[\+0\.128, \+0\.455\] +0\.0012 +0\.0072 +higher: 79 of 119",
     "+0.297 [+0.128, +0.455], corrected p 0.0072. I chose the more confident stanza in 79 of 119 pairs"),
    (r"^  word cover .*\+0\.005 \[-0\.045, \+0\.056\] +\+0\.270 \[\+0\.097, \+0\.427\] +0\.0033 +0\.0165",
     "+0.270 [+0.097, +0.427], corrected p 0.0165"),
    (r"^  confidence +0\.098 +0\.073 .* -0\.056 \[", "nothing about my choice (-0.056)"),
    (r"^    OFF +1-5: .*41-79: 28\.2%", "followed by `~` 28.2% of the time without the pointer"),
    (r"^    ON +1-5: .*41-79: 10\.5%", "and 10.5% with it"),
    (r"D05 OFF, .* 33\.5 \(earlier run: .* 33\.5\) OK", "D05 had 33.5%"),
    (r"D05 ON, .* 8\.7 \(earlier run: .* 8\.7\) OK", "33.5% and 8.7%"),
    (r"^  OFF +couplets per poem .*never write ~: 3 of 500", "3 of 500 poems never write another"),
    (r"^  ON +couplets per poem .*never write ~: 45 of 500", "against 45 of 500"),
    (r"^  word cover +0\.327 +0\.329 +0\.303 ", "0.329 without the pointer and 0.327 with it. At temperature 1.0 it is 0.303"),
    (r"^  OFF +741 different clean couplets", "741 different clean couplets without the pointer"),
    (r"^  ON +381 different clean couplets", "and 381 with it"),
    (r"^E2: 1920 poems per arm", "In 1920 poems"),
    (r"^    ON +per poem .*at least one 79 of 500", "79 of 500 poems do it"),
    (r"^    OFF +per poem .*at least one 29 of 500", "against 29 of 500"),
    (r"^  matched pairs: ON 0\.167.*\n.*\n.*\n    same number: .*of 103\)", "in 103 of the 120 pairs neither"),
    (r"^the brief's example, .*seed 240001$", "lowest seed (240001)"),
    (r"same mark 55 of 60", "On 60 couplets that D11's reader had rated I gave the same mark 55 times"),
    (r"^  ready, OFF minus ON: \+0\.075 \[-0\.050, \+0\.200\]", "either way (+0.075 [-0.050, +0.200])"),
    (r"own fresh book, .*\(39 of 60\)", "39 of 60 good couplets there and 54 of 120 here"),
    (r"^  distinct bigrams +0\.687 +0\.818 +0\.822 ", "(0.818 and 0.822)"),
    (r"^  HOT, heat pairs .*\(9 of 60\)", "only 9 of 60 poems read well"),
    (r"^  OFF, heat pairs .*\(26 of 60\)", "against 26 of 60 without the pointer"),
    (r"matched pairs won by OFF: s 55,", "For 55 of the 75 pointer-less poems I chose"),
)
for pattern, quote in CLAIMS:
    expect(quote, bool(re.search(pattern, out, re.M)) and quote in flat)
pair = out.split("matched seed 240001 ", 1)[1].split("\n#", 1)[0]
expect("example: OFF preferred, both marked 1", "preferred: OFF" in pair and "  OFF 1  " in pair and "  ON  1  " in pair)
for arm, stanza in (("ON", "我來。我也來。我也也的。我也聽下我也聽見你。"), ("OFF", "月兒！我也來。花也愛。妳也愛我。")):
    line = next(r for r in pair.splitlines() if r.startswith(f"  {arm:3s} "))
    expect(f"example stanza is a whole stanza of {arm}", f"~{stanza}~" in line and stanza in brief)

# ---------- 3. and 4. files ----------
for name in ("sheet1.txt", "sheet2.txt", "ratings1.txt", "ratings2.txt", "guess1.txt", "sheet3.txt", "sheet4.txt",
             "ratings3.txt", "guess3.txt", "ratings4.txt", "analyze.py"):
    expect(f"{name} has the hash logged in PREREG.md", sha(os.path.join(RUN, name)) in prereg)
first = read("output-first-unblinding.txt").split("\nweights file unchanged on disk", 1)[0].rstrip()
expect("preregistered part identical to the first unblinding", out.startswith(first) and "ADDED AFTER UNBLINDING" not in first
       and "PREREGISTERED VERDICT" in first)
expect("crosscheck.py passed", "CROSSCHECK: PASS" in read("crosscheck.txt") and "FAIL" not in read("crosscheck.txt"))
expect("weights unchanged", sha(WEIGHTS) == "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
       and "weights file unchanged on disk: True" in out)
print("VERIFY:", "FAIL" if bad else "PASS")
sys.exit(bool(bad))
