"""Check brief D34 and the suggested index line against this run's files. Reads only.

  nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python verify.py | tee verify.txt

1. Every number in both stands verbatim, as a whole token, in output.txt.
2. Table cells and claims match the labelled line they come from, not just any line.
3. Sheets, ratings, guesses and analyze.py have the hashes logged in PREREG.md before unblinding.
4. output.txt = the full run + the follow-up; crosscheck.py found no disagreement; weights unchanged.
"""
import hashlib
import os
import re
import sys

RUN = os.path.dirname(os.path.abspath(__file__))
BRIEF = os.path.expanduser("~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Briefs/"
                           "D34 - the stanza closing circuit.md")
WEIGHTS = os.path.expanduser("~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors")
SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"


def read(name):
    with open(os.path.join(RUN, name), encoding="utf8") as f:
        return f.read()


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


out, prereg = read("output.txt"), read("PREREG.md")
with open(BRIEF, encoding="utf8") as f:
    brief = f.read().split("---\n", 2)[2]
flat = re.sub(r"\s+", " ", brief)
bad = []


def expect(label, ok):
    print(f"  {'OK  ' if ok else 'FAIL'} {label}")
    if not ok:
        bad.append(label)


# ---------- 1. verbatim numbers ----------
for name, text in (("brief", brief), ("index line", read("index_line.txt"))):
    text = re.sub(r"\[\[.*?\]\]", " ", text).replace("20261224-wave4-D34", " ")
    text = re.sub(r"\bD\d\d\b|^- 2026-12-24|sheet\d\.txt|PREREG\.md|L\dH\d", " ", text, flags=re.M)
    tokens = re.findall(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?!\w)", re.sub(r"(?<=\d)-(?=\d)", " ", text))
    missing = [t for t in sorted(set(tokens)) if not re.search(rf"(?<![\d.]){re.escape(t)}(?!\d)(?!\.\d)", out)]
    print(f"{name}: {len(tokens)} numbers, {len(set(tokens))} distinct, missing from output.txt: {missing or 'none'}")
    bad += missing

# ---------- 2. numbers in the right place ----------
part = lambda title: out.split(title, 1)[1].split("=" * 100, 2)[1]
rows = [[c.strip(" *") for c in r.strip("|").split("|")] for r in brief.splitlines() if r.startswith("| ") and not r.startswith("|---")]
cell = {r[0]: r[1:] for r in rows}
closure, length, s4 = part("P1, S1. CLOSURE"), part("P2, S1. LENGTH"), part("S4. WITHOUT A READER")
arms = ("ON", "CUT", "CTRL")
rate = {a: re.findall(r"([\d.]+%) \[", re.search(rf"\n  {a} +(\d.*)", closure).group(1)) for a in arms}
size = {a: re.search(rf"\n  {a} +([\d.]+) \[.*?\] +[\d.]+ \[.*?\] +(\d+) .* [\d.]+, (\d+)\n", length).groups() for a in arms}
lines = re.search(r"one-line stanzas +([\d.]+) +([\d.]+) +([\d.]+)", s4).groups()
expect("table 1: 。 followed by ~ at 1-5", cell["。 followed by `~`, 1-5 characters into a stanza"] == [rate[a][0] for a in arms])
expect("table 1: at 6-10", cell["the same, 6-10 characters in"] == [rate[a][1] for a in arms])
expect("table 1: at 41-79", cell["the same, 41-79 characters in"] == [rate[a][4] for a in arms])
expect("table 1: ~ per poem", cell["`~` per poem"] == [size[a][0] for a in arms])
expect("table 1: first stanza, median", cell["first stanza, median length"] == [size[a][1] for a in arms])
expect("table 1: closed stanzas, median", cell["all closed stanzas, median length"] == [size[a][2] for a in arms])
expect("table 1: single-line stanzas", cell["share of stanzas that are a single line"] == list(lines))
sheet = out.split("sheet 1, layout taken off", 1)[1].split("sheet 2, as she", 1)[0]
well = [re.search(rf"\n  {a} +reads well \(2\) [\d.]+ \((\d+ of 120)\)", sheet).group(1) for a in ("ON", "CUT")]
expect("table 2: reads well", cell["reads well"] == well)
expect("table 2: preferred", cell["preferred"] == list(re.search(r"preferred: CUT (\d+), ON (\d+), cannot choose 0", sheet).groups()[::-1]))
f2 = out.split("F2 — what L0H0", 1)[1]
get = lambda label: list(re.search(rf"\n +{label} +(?:\d+ +)?([\d.]+%) \[.*?\] +([\d.]+%) \[", f2).groups())
expect("table 3: later stanzas", cell["later stanzas"] == get("later stanzas"))
expect("table 3: later, nothing before", cell["later stanzas, as if nothing stood before the `~`"] == get("its ~ as if nothing before"))
expect("table 3: first stanza", cell["first stanza"] == get("first stanza"))
expect("table 3: first, 。 before", cell["first stanza, as if a 。 stood before the `~`"] == get("its ~ as if 。 before"))

CLAIMS = (  # (regex that must match one line of output.txt, words that must stand in the brief)
    (r"^  P1 closure +CUT minus ON at 1-5 characters \+16\.9 \[\+15\.8, \+17\.9\] points, control -3\.3 \[-4\.2, -2\.3\]: True", "+16.9 points [+15.8, +17.9] at 1-5 characters, bar +8.0. The control goes the other way, -3.3 [-4.2, -2.3]"),
    (r"^P1 passes \(at least \+8\.0 points at 1-5", "bar +8.0"),
    (r"^  P2 length +~ per poem \+28\.2% \[\+25\.5, \+30\.9\], first stanza -5\.9% \[-7\.1, -4\.7\]: False", "up 28.2% [+25.5, +30.9], bar 10%. But the first stanza is only 5.9% shorter [-7.1, -4.7], and I had asked for 7%"),
    (r"^P2 passes \(~ at least \+10%: True; first stanza at least 7% shorter: False\)", "The interval straddles that bar"),
    (r"^P3 passes \(reads well, CUT minus ON, stays above -0\.15: True; preference not wholly below 0\.5: True\)", "no loss of more than 0.15 in poems that read well"),
    (r"^  P3 readability reads well \+0\.033 \[-0\.075, \+0\.142\], preferred 0\.550 \(66 of 120\) \[0\.461, 0\.636\]: True", "Reads well: +0.033 [-0.075, +0.142]. Preferred: 0.550 [0.461, 0.636]"),
    (r"^  P4 愛你。 +gap kept 0\.98 \[0\.94, 1\.03\]: True", "keeps 0.98 [0.94, 1.03] of its size, bar 0.75"),
    (r"^P4 passes \(CUT keeps at least 0\.75 of the gap", "bar 0.75"),
    (r"^  verdict: PARTIALLY SUPPORTED \(3 of 4 predictions hold\)", "PARTIALLY SUPPORTED**, 3 of 4 predictions"),
    (r"^  S5 the CUT poem picked out: 0\.558 \(67 of 120\) \[0\.469, 0\.644\]", "right in 67 of 120 (0.558 [0.469, 0.644])"),
    (r"^  the blind held \(interval of the guesses not above 0\.5\): True", "The blind held this time"),
    (r"^  preferred: CUT 35, ON 25, cannot choose 0", "(35 to 25 for the cut)"),
    (r"^  S5 the CUT poem picked out: 0\.800 \(48 of 60\)", "pick out the cut poem in 48 of 60"),
    (r"^     guess right: CUT preferred 0\.701 \(47 of 67\)", "preferred the cut poem in 47 of the 67 pairs I guessed right"),
    (r"^     guess wrong: CUT preferred 0\.358 \(19 of 53\)", "in 19 of the 53 I got wrong"),
    (r"^  distinct bigrams +0\.685 +0\.682 ", "distinct bigrams 0.685 and 0.682"),
    (r"^  repeated lines +0\.104 +0\.100 ", "repeated lines 0.104 and 0.100"),
    (r"^  word cover +0\.321 +0\.326 ", "characters inside dictionary words 0.321 and 0.326"),
    (r"。 \+2\.84, place 1 of 383;", "Of 383 characters that could stand before the `~`, 。 draws the head's look most"),
    (r"^  of the ~ that open a later stanza, 91\.2% .* stand right after a 。", "In later stanzas 91.2% of the `~` do come right after a 。"),
    (r"^  CUT minus ON, points: 1-5 first \+6\.7 .*, 1-5 later \+19\.0 ", "adds 19.0 points in later stanzas and 6.7 in the first"),
    (r"^  ON +8\.9% .*? 53\.9% \[.*?\] +20\.8% \[", "follows 愛你。 53.9% of the time and any other 。 20.8%"),
    (r"^  CUT +8\.8% .*? 61\.4% \[.*?\] +28\.8% \[", "With the link cut it is 61.4% and 28.8%"),
    (r"^  odds of ~ after 愛你。 64\.4% .* with another line end in its place 26\.6%", "fall from 64.4% to 26.6%"),
    (r"^    L0H0 +0\.38 \[", "L0H0 has 0.38 of that drop"),
    (r"^    L1H0 +0\.36 \[", "L1H0 0.36"),
    (r"^    L0H1 +0\.24 \[", "L0H1 0.24"),
    (r"^  carrier by the rule \(share at least 0\.50\): none", "my bar of 0.50, and it does not"),
    (r"^  places among the 383 characters, 1 = lets go most: ~ 383 \(8%\), .*你 1 \(53%\)", "你 makes her most likely to close (53%), `~` least likely of all 383 (8%)"),
    (r"^the brief's example, sheet 1's decided pair with the lowest seed, .*seed 3410002$", "the pair with the lowest seed (3410002)"),
    (r"D16, seeds 2001\.\.3000, .* 3425 17\.8 33\.5 \(D16: 3425 17\.8 33\.5\)", "D16's 17.8% to 33.5%"),
    (r"D22, seeds 31001\.\.32000, .* 0\.508 959 0\.217 9668 \(D22: 0\.508 959 0\.217 9668\)", "D22's 0.508 and 0.217 come back exactly"),
    (r"^  OFF +17\.6% \[", "(17.6% and 33.6%)"),
    (r"^  OFFCUT +33\.6% \[", "(17.6% and 33.6%)"),
    (r"share on the spot 0\.87 \[0\.85, 0\.89\]", "0.87 [0.85, 0.89] of the effect happens at the moment"),
    (r"^  CUT minus ON, points: 1-5 .*41-79 \+0\.2 \[-0\.7, \+1\.2\]", "cutting the link changes nothing (+0.2 points [-0.7, +1.2])"),
    (r"^  OFF minus ON, points: .*41-79 \+19\.8 \[", "removing the pointer adds 19.8"),
    (r"^  L0H0's look 1 back \(你\) .* 0\.70 \[0\.69, 0\.71\]", "without it 0.70 of the gap is left"),
    (r"^  CUT +5788 one-line stanzas of 14260 closed .*most common: 愛你 297, 我愛你 115, 月兒 99", "the most common of those are 愛你, 我愛你 and 月兒"),
    (r"^  ON +3000 one-line stanzas of 11126 closed ", "closed stanzas go from 11126 to 14260, one-line stanzas from 3000 to 5788"),
)
for pattern, quote in CLAIMS:
    expect(quote, bool(re.search(pattern, out, re.M)) and quote in flat)
for arm in arms + ("OFF", "OFFCUT"):
    expect(f"writer {arm} equals stock on 40 of 40", f"2. writer, {arm}: 40 of 40 poems identical to stock generate()" in out)
tail = out.split("the brief's example, sheet 1's", 1)[1]
for arm, label in (("ON", "Stock"), ("CUT", "Link cut")):
    mark, text = re.search(rf"\n  {arm} +(\d)  (.*)", tail).groups()
    expect(f"example, {label}: the whole poem, marked 1", mark == "1" and f"- {label}: {text}\n" in brief)
expect("example: the stock poem was preferred", bool(re.search(r"^#21 seed 3410002  preferred: ON ", out, re.M)))

# ---------- 3. and 4. files ----------
for name in ("sheet1.txt", "sheet2.txt", "ratings1.txt", "ratings2.txt", "guess1.txt", "guess2.txt", "analyze.py"):
    expect(f"{name} has the hash logged in PREREG.md", sha(os.path.join(RUN, name)) in prereg)
main = read("output-main.txt")
expect("output.txt = the full run, unchanged, + the follow-up", out.startswith(main) and main.rstrip().endswith("DONE") and "FOLLOW-UP" not in main
       and out.count("FOLLOW-UP (followup.py") == 1)
cross = read("crosscheck.txt")
expect("crosscheck.py: no disagreement", "\n0 disagreements" in cross and "FAIL" not in cross and "matched: 360 of 360" in cross)
expect("weights unchanged", sha(WEIGHTS) == SHA and f"weights sha256 at the end: {SHA}, unchanged" in out)
print("VERIFY:", "FAIL" if bad else "PASS")
sys.exit(bool(bad))
