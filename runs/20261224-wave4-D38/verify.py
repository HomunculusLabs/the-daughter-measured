"""Check brief D38 and the suggested index line against this run's files. Reads only.

1. Every number in both stands verbatim, as a whole token, in output.txt.
2. Table rows and claims match the labelled lines they come from, not just any line.
3. Sheets, ratings, guesses and the script have the hashes logged in PREREG.md.
4. What the first unblinding printed still stands unchanged at the top of output.txt; both recounts passed; weights unchanged.
"""
import hashlib
import os
import re
import sys

RUN = os.path.dirname(os.path.abspath(__file__))
BRIEF = os.path.expanduser("~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Briefs/"
                           "D38 - the pointer dial.md")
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
    text = re.sub(r"\[\[.*?\]\]", " ", text).replace("20261224-wave4-D38", " ")
    text = re.sub(r"\bD\d\d\b|^- 2026-12-24|sheet\d\.txt|crosscheck2?\.py|PREREG\.md", " ", text)
    tokens = re.findall(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?!\w)", text)
    missing = [t for t in sorted(set(tokens)) if not re.search(rf"(?<![\d.]){re.escape(t)}(?!\d)(?!\.\d)", out)]
    print(f"{name}: {len(tokens)} numbers, {len(set(tokens))} distinct, missing from output.txt: {missing or 'none'}")
    bad += missing


# ---------- 2. numbers in the right place ----------
def part(title):
    return out.split(title, 1)[1].split("\n====", 2)[1]


def half(title, name):
    """share of the change done by 0.5"""
    return re.search(rf"\n  {name}: from .*\n.*?at 0\.5: ([\d.]+) ", part(title)).group(1)


rows = [[c.strip(" *") for c in r.strip("|").split("|")] for r in brief.splitlines() if re.match(r"\| (?!dial|--)", r)]
rounded = part("THE BRIEF'S TABLE")
P1, P2, S1 = "P1 — straight lines?", "P2 — what compounds", "S1, S4, S8 — the other measures"
want = [re.search(rf"\n  {k}: (.*)", rounded).group(1).split(" / ") + [half(title, k)] for k, title in (
    ("distinct bigrams", P1), ("愛你", P1), ("closing 41-79", P1), ("never closes", P2), ("refrain", S1), ("loop", S1))]
for title, n, dials in (("P3 — the reader. Sheet 1", 80, 5), ("P3 — the reader. Sheet 2", 100, 5), ("E1 — a step for the reader", 120, 3)):
    got = re.findall(rf"\n  (?:0|0\.25|0\.5|0\.75|1) +(?:reads well )?[\d.]+ \((\d+) of {n}\)", part(title))
    want.append(got[:dials] + [""] * (6 - dials))
expect("table has nine rows", len(rows) == 9)
for r, target in zip(rows, want):
    expect(f"row '{r[0]}': {r[1:]}", r[1:] == target)

flat = re.sub(r"\s+", " ", brief)
CLAIMS = (  # (regex that must match in output.txt, words that must stand in the brief)
    (r"^THE DIAL, COUNTED — 5000 poems per setting", "5000 poems counted per setting"),
    (r"^P3 — the reader\. Sheet 1, whole poems one at a time, 80 seeds", "80 seeds of poems"),
    (r"^P3 — the reader\. Sheet 2, single stanzas, 100 seeds", "100 of stanzas read at all five"),
    (r"^E1 .* 120 fresh seeds at 0, 0\.25 and 0\.5", "120 fresh seeds of stanzas at three"),
    (r"^PREREGISTERED VERDICT: REFUTED \(0 of 3 predictions hold\)", "REFUTED**, 0 of 3 predictions"),
    (r"breaks: none$", "I expected no snap and no sweet spot, and found neither"),
    (r"sheet 1: trend downwards False; sweet spot False", "**No sweet spot.**"),
    (r"sheet 2: trend downwards True; sweet spot False", "**Single stanzas read worse with more echo:**"),
    (r"distinct bigrams: straight by the registered rule True, break False\n  closing 41-79: straight by the registered rule False, break False\n"
     r"  愛你: straight by the registered rule True, break False", "Variety and 愛你 are straight. Closing bends early"),
    (r"^  closing 41-79: from .*\n.*\n    average bend \+0\.105 \[\+0\.051, \+0\.153\]; share done by each quarter-turn: 0\.299 .*?, 0\.354 \[.*?, 0\.209 .*?, 0\.138 ",
     "+0.105 [+0.051, +0.153], where I had allowed a tenth"),
    (r"^  distinct bigrams: from .*\n.*\n.*each quarter-turn: 0\.230 .*?, 0\.250 .*?, 0\.265 .*?, 0\.254 ", "The most any does is 0.354 (closing, from 0.25 to 0.5)"),
    (r"^  愛你: from .*\n.*\n.*each quarter-turn: 0\.212 .*?, 0\.281 .*?, 0\.226 .*?, 0\.282 ", "any of the first three counts"),
    (r"^P2 .*0\.415, upper end 0\.485 -> False", "0.415 [0.351, 0.485] of the rise is done"),
    (r"^  never closes: from .*\n.*at 0\.5: 0\.415 \[0\.351, 0\.485\]", "0.415 [0.351, 0.485]"),
    (r"whole dial: mean mark -0\.070 \[-0\.210, \+0\.070\]", "-0.070 [-0.210, +0.070] on a scale from 0 to 2"),
    (r"^E5 .* 500 seeds", "(500 poems per setting, exploratory)"),
    (r"^  distinct bigrams: 0\.8136 .*0\.740 \[0\.701, 0\.779\]; a break by P1's rule: True", "0.740 [0.701, 0.779] of the change in variety"),
    (r"^  closing 41-79: 0\.2730 .*0\.833 \[0\.543, 1\.269\]; a break by P1's rule: True", "0.833 in closing"),
    (r"^  愛你: 1\.7460 .*0\.877 \[0\.575, 1\.248\]; a break by P1's rule: True", "0.877 in 愛你"),
    (r"middle settings minus 0: -0\.071 \[-0\.154, \+0\.012\]", "average -0.071 marks on whole poems [-0.154, +0.012]"),
    (r"middle settings minus 0: -0\.193 \[-0\.330, -0\.053\]", "-0.193 on single stanzas [-0.330, -0.053]"),
    (r"0 minus 0\.25: mean mark -0\.017 \[-0\.142, \+0\.108\]", "on fresh stanzas it is level with silence, not better"),
    (r"whole dial: mean mark -0\.296 \[-0\.464, -0\.132\]", "-0.296 marks over the whole dial [-0.464, -0.132]"),
    (r"0\.25 minus 0\.5: mean mark \+0\.083 \[-0\.058, \+0\.225\] -> step confirmed False", "did not hold up as a step: +0.083 marks in favour of 0.25 [-0.058, +0.225]"),
    (r"direct effect on one fixed page \(full echo\), share of its full size +0\.25: 0\.455 ", "0.25 already has 0.455 of the full effect on repetition"),
    (r"^    all steps: 0\.196 .* 0\.253 \[", "0.196 of her probability on pages written in silence and 0.253 on pages written at full echo"),
    (r"^    after a 。 at 41-79: 0\.378 .* 0\.471 .* 0\.558 .* 0\.571 .* 0\.582 \[", "(0.558, 0.571 and 0.582 at the upper three settings)"),
    (r"as measured and a poem has 8 。: 0\.118 / 0\.411 / .*\n.*12 。: 0\.112 / 0\.398 / .*\n.*16 。: 0\.109 / 0\.391 / ", "my arithmetic gives 0.391 to 0.411 at 0.5"),
    (r"sheet 2, surest third: reads well 0\.745 \(123 of 165\).*愛你 0\.448 \(74 of 165\)", "Of the surest third, 123 of 165 read well"),
    (r"sheet 2, the rest: reads well 0\.319 \(107 of 335\).*愛你 0\.260 ", "against 107 of 335 of the rest"),
    (r"sheet 3, surest third: reads well 0\.700 \(84 of 120\).*愛你 0\.500 \(60 of 120\)", "it was 84 of 120 against 98 of 240"),
    (r"sheet 3, the rest: reads well 0\.408 \(98 of 240\).*愛你 0\.263 ", "74 of 165 and 60 of 120, against 0.260 and 0.263 of the rest"),
    (r"^  sheet 2: mark and confidence .*length held fixed \+0\.481 ", "my marks is +0.481 and +0.440"),
    (r"^  sheet 3: mark and confidence .*length held fixed \+0\.440 ", "my marks is +0.481 and +0.440"),
    (r"sheet 1: exact setting guessed 0\.295 \(118 of 400\).*chance 0\.200", "118 of 400 poems"),
    (r"sheet 2: exact setting guessed 0\.264 \(132 of 500\).*chance 0\.200", "132 of 500 stanzas; chance is 0.200"),
    (r"same true setting: rank correlation \+0\.014 \[-0\.099, \+0\.125\]", "did not follow my guesses (+0.014 [-0.099, +0.125])"),
    (r"same true setting: rank correlation \+0\.129 \[\+0\.002, \+0\.250\]", "(+0.129 [+0.002, +0.250])"),
    (r"same mark 23 of 30;", "On 30 poems from D24 mixed into the sheet I gave D24's mark 23 times"),
    (r"mean mark: mine 1\.567, D24's 1\.467", "(1.567 against 1.467 on average)"),
    (r"^option B, .*pointer off stays", "For option B the pointer stays off"),
    (r"^  refrain: from .*\n.*at 0\.25: 0\.360 \[", "0.360 of the rise in refrains"),
    (r"^  loop: from .*\n.*at 0\.25: 0\.082 \[", "only 0.082 of the rise in loops"),
    (r"^  1 +0\.380 \(38 of 100\)", "from 0.380 to 0.580 of the sheet"),
    (r"^  0 +0\.580 \(58 of 100\)", "from the rest to the surest third they go from 0.319 to 0.745"),
    (r"the two ends, 1 minus 0: .*share that reads well -0\.062 \[-0\.188, \+0\.062\]", "51 against 46 of 80, which is too uncertain to confirm or contradict D24"),
    (r"identical to stock generate\(\) with ln\(dial\) added, by setting: 80 of 80 80 of 80 80 of 80 80 of 80 80 of 80\n.*: 100 of 100 100 of 100 100 of 100 100 of 100 100 of 100",
     "every poem I made for the sheets matches the stock generator"),
    (r"360 of 360 poems identical to stock", "every poem I made for the sheets matches the stock generator"),
    (r"guessed higher than silence: 0\.825 \(66 of 80\), ties count half", "for 66 of 80 poems and 69 of 100 stanzas (ties count half)"),
    (r"guessed higher than silence: 0\.690 \(69 of 100\), ties count half", "for 66 of 80 poems and 69 of 100 stanzas (ties count half)"),
    (r"sweet spot \(ii\), 0\.25 minus 0: -0\.020 \[-0\.160, \+0\.120\]", "No middle setting read reliably better than silence"),
    (r"scores multiplied, by setting: 12 of 12 12 of 12 12 of 12 12 of 12", "By the same rule all three counts break there"),
)
for pattern, quote in CLAIMS:
    expect(quote, bool(re.search(pattern, out, re.M)) and quote in flat)
gates = part("GATES")
expect("both ends reproduce D05, D06 and D24: ten gates OK", gates.count(" OK\n") + gates.rstrip().endswith(" OK") >= 10 and "FAIL" not in gates)
example = re.findall(r"seed 391003 at ([\d.]+), mark (\d): (.*)", out)
expect("example: five stanzas", len(example) == 5)
for d, mark, text in example:
    expect(f"example at {d}", f"- {d}, {('broken', 'almost', 'reads well')[int(mark)]}: {text.strip()} *" in flat)
expect("the example fixed in advance", len(re.findall(r"seed 390001 at [\d.]+, mark \d: ~?晚有一。", out)) == 3 and "晚有一。 at every setting" in flat)

# ---------- 3. and 4. files ----------
for name in ("sheet1.txt", "sheet2.txt", "sheet3.txt", "ratings1.txt", "ratings2.txt", "ratings3.txt", "guess1.txt", "guess2.txt", "guess3.txt",
             "calibration.txt", "analyze.py", "dial.py"):
    expect(f"{name} has the hash logged in PREREG.md", sha(os.path.join(RUN, name)) in prereg)
first = read("output-first-unblinding.txt").split("\nweights file unchanged on disk", 1)[0].rstrip()
second = read("output-with-sheet3.txt").split("\nweights file unchanged on disk", 1)[0].rstrip()
expect("preregistered part identical to the first unblinding", out.startswith(first) and "ADDED AFTER UNBLINDING" not in first and "PREREGISTERED VERDICT" in first)
expect("first addition unchanged by the second", out.startswith(second) and "ADDED SECOND" not in second)
expect("PREREG.md still starts with the registered text", prereg.startswith(read("PREREG-as-registered.md").rstrip()))
for name, line in (("crosscheck.txt", "CROSSCHECK: PASS"), ("crosscheck2.txt", "CROSSCHECK 2: PASS")):
    expect(f"{name} passed", line in read(name) and "FAIL" not in read(name))
expect("weights unchanged", sha(WEIGHTS) == "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
       and "weights file unchanged on disk: True" in out)
print("VERIFY:", "FAIL" if bad else "PASS")
sys.exit(bool(bad))
