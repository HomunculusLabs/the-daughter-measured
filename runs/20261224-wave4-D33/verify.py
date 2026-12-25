"""Check brief D33 and the suggested index line against this run's files. Reads only.

1. Every number in both stands verbatim, as a whole token, in output.txt.
2. Table cells and claims match the labelled lines they come from, not just any line.
3. The example is what stands in poems.json.gz.
4. Sheets, ratings, guesses and the script have the hashes logged in PREREG.md; the preregistered part of output.txt is what the first
   unblinding printed, except for the lines PREREG.md names; crosscheck.py passed; weights unchanged.
"""
import gzip
import hashlib
import json
import os
import re
import sys
from collections import Counter

RUN = os.path.dirname(os.path.abspath(__file__))
BRIEF = os.path.expanduser("~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Briefs/"
                           "D33 - period step pointer mute.md")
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
flat, bad = re.sub(r"\s+", " ", brief), []


def expect(label, ok):
    print(f"  {'OK  ' if ok else 'FAIL'} {label}")
    if not ok:
        bad.append(label)


# ---------- 1. verbatim numbers ----------
for name, text in (("brief", brief), ("index line", read("index_line.txt"))):
    text = re.sub(r"\[\[.*?\]\]", " ", text).replace("20261224-wave4-D33", " ")
    text = re.sub(r"\bD\d\d\b|^- 2026-12-24|sheet\d\.txt|PREREG\.md", " ", text)
    tokens = re.findall(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?!\w)", text)
    missing = [t for t in sorted(set(tokens)) if not re.search(rf"(?<![\d.]){re.escape(t)}(?!\d)(?!\.\d)", out)]
    print(f"{name}: {len(tokens)} numbers, {len(set(tokens))} distinct, missing from output.txt: {missing or 'none'}")
    bad += missing


# ---------- 2. numbers in the right place ----------
def section(title):
    part = out[out.index(title):]
    return part[:part.find("\n====", 200)]


def row(title, label):
    return re.search(rf"^ *{label}.*$", section(title), re.M).group(0)


def cells(label):
    """the cells of the brief's table row that starts with this label, without stars and percent signs"""
    line = next(x for x in brief.splitlines() if x.startswith(f"| {label} |"))
    return [re.sub(r"[*%]", "", c).strip() for c in line.strip("|").split("|")[1:]]


P1, S1, S3, P2 = "P1 — does the closure", "S1 — repetition", "S3 — line ends", "P2 — do line ends"
order = lambda v: [v[0], v[1], v[3], v[2]]  # noqa: E731  output.txt: ON DOT REST OFF, brief: ON DOT OFF REST
pct = lambda title, label: order(re.findall(r"([\d.]+)%", row(title, label))[:4])  # noqa: E731
four = lambda label: order(re.findall(r"[\d.]+", row(S1, label)[len(label) + 2:])[:4])  # noqa: E731
breaks = {a: re.findall(r"([\d.]+) \[", re.search(rf"^    {a} +\(n=.*$", section(S3), re.M).group(0))[1] for a in ("ON", "DOT", "OFF", "REST")}
ends = {a: re.findall(r"[\d.]+", row(P2, a + " ")) for a in ("ON", "DOT")}
never = re.findall(r"(?:ON|DOT|REST|OFF) (\d+)", row(P1, "poems that never write"))
none = ["no pointer"] * 2
for label, want in (
    ("late 。 followed by `~`", pct(P1, "41-79 ")),
    ("any 。 followed by `~`", pct(P1, "all 。 ")),
    ("first stanza closed within 40 characters", pct(P1, "40 characters")),
    ("poems of 5000 that never write another `~`", order(never)),
    ("any 。 followed by a line break", list(breaks.values())),
    ("while she writes a 。: top copy target is an earlier 。", [ends["ON"][1], ends["DOT"][1]] + none),
    ("while she writes a 。: copied share of its probability", [ends["ON"][4], ends["DOT"][4]] + none),
    ("lines that repeat an earlier line", four("repeated lines")),
    ("distinct bigrams (variety)", four("distinct bigrams")),
    ("stutters per poem (也也, 的的)", four("stutters")),
    ("愛你 per poem", four("愛你")),
):
    expect(f"row '{label}': {cells(label)}", cells(label) == want)

steps = brief[brief.index("| effect of switching it off |"):]
for label, name in (("late 。 followed by `~` (share)", "closing at 41-79"), ("stutters per poem", "stutters"),
                    ("lines that repeat an earlier line", "repeated lines"), ("lines that open like an earlier line", "repeated openings"),
                    ("distinct bigrams", "distinct bigrams")):
    line = next(x for x in steps.splitlines() if x.startswith(f"| {label} |"))
    got = [c.replace("*", "").strip() for c in line.strip("|").split("|")[1:]]
    expect(f"split '{label}': {got}", got == re.findall(r"([+-][\d.]+) \[", row(S1, name))[1:3])

for label, title, k in (("whole poems, against pointer on", "P3 — the blind read", "ON"), ("whole poems, against pointer off", "P3 — the blind read", "OFF"),
                        ("one stanza each, against pointer on (exploratory)", "E2 — one stanza against", "ON"),
                        ("one stanza each, against pointer off (exploratory)", "E2 — one stanza against", "OFF")):
    part = section(title)
    won, n = re.search(rf"DOT against {k}, (\d+) pairs: DOT preferred (\d+)", part).group(2, 1)
    seen = re.search(rf"DOT against {k}: DOT picked out [\d.]+ \((\d+ of \d+)\)", part).group(1)
    expect(f"row '{label}': {cells(label)}", cells(label) == [f"{won} of {n}", seen])

CLAIMS = (  # (regex that must match output.txt, words that must stand in the brief)
    (r"^PREREGISTERED VERDICT: PARTIALLY SUPPORTED \(2 of 3 predictions hold\)", "PARTIALLY SUPPORTED**, 2 of 3 predictions"),
    (r"^  P1 ratio: 0\.89 \[0\.78, 1\.01\] \(bar 2/3", "gives back 0.89 [0.78, 1.01] of the late closing that the pointer takes away (bar: two thirds)"),
    (r"^  DOT over ON: top target 0\.987 \[0\.980, 0\.993\], copied share 0\.915 \[0\.907, 0\.923\] \(bar 0\.80",
     "stay at 0.987 [0.980, 0.993] and 0.915 [0.907, 0.923] of their value with the pointer on (bar 0.80)"),
    (r"DOT's share of the decided pairs: 0\.556 \(50 of 90\) \[0\.453, 0\.654\].*bar: interval above 0\.35", "Against pointer on it does, 0.556 [0.453, 0.654]"),
    (r"DOT's share of the decided pairs: 0\.411 \(37 of 90\) \[0\.315, 0\.514\].*bar: interval above 0\.35", "it does not, 0.411 [0.315, 0.514]"),
    (r"^P3 .*0\.453 against ON, 0\.315 against OFF \(bar 0\.35\) -> False", "Failed: a reader does not lose by it"),
    (r"DOT against ON: DOT picked out 0\.611 \(55 of 90\) \[0\.508, 0\.705\].*NOT blind by the rule", "the blind failed by my own rule, against pointer on only just"),
    (r"DOT against OFF: DOT picked out 0\.800 \(72 of 90\).*NOT blind by the rule.*\n    guess right: DOT preferred 0\.389 \(28 of 72\).*\n    guess wrong: DOT preferred 0\.500 \(9 of 18\)",
     "in 28 of the 72 pairs where I had spotted it, and in 9 of the 18 where I had not"),
    (r"DOT against ON: DOT picked out 0\.540 \(27 of 50\).*-> blind by the rule[\s\S]*DOT against OFF: DOT picked out 0\.560 \(56 of 100\).*-> blind by the rule",
     "There I could not tell them apart"),
    (r"DOT's share of the decided pairs: 0\.510 \(51 of 100\) \[0\.413, 0\.606\]", "neither side wins (0.510 [0.413, 0.606])"),
    (r"^  DOT, all its poems +reads well 0\.667 \(120 of 180\)", "120 of 180 muted poems read well"),
    (r"^  ON +reads well 0\.511 \(46 of 90\).*\n  OFF +reads well 0\.711 \(64 of 90\)", "against 46 of 90 with the pointer on and 64 of 90 with it off"),
    (r"^  ON +it ends 0\.517 \(31 of 60\).*\n  DOT +it ends 0\.550 \(33 of 60\).*\n  OFF +it ends 0\.500 \(30 of 60\)",
     "I marked 60 unlabelled stanza endings of each kind. 31 work as an ending with the pointer on, 33 muted, 30 with it off"),
    (r"DOT against ON 8\.0%, DOT against OFF 0\.9%, OFF against ON 8\.1%", "0.9% of what follows would have to change to match them, against 8.0% to match pointer on"),
    (r"^  all ？: ON 13\.5 \[.*; DOT 15\.8 \[.*; OFF 16\.4 \[.*\n    DOT minus ON \+2\.3 \[\+0\.9, \+3\.7\] points",
     "a `~` follows 15.8% of the time, against 13.5% with the pointer on (+2.3 points [+0.9, +3.7]) and 16.4% with it off"),
    (r"^  mean line length +3\.320 +3\.341 +3\.561 +3\.552 ", "3.341 characters on average against 3.320. With it off they have 3.552"),
    (r"^  ON .* 7\.7 \[7\.1, 8\.4\]%\n  DOT .* 6\.8 \[6\.3, 7\.4\]%\n  REST .*\n  OFF .* 2\.6 \[2\.4, 2\.8\]%", "6.8% of her `~`, against 2.6% with the pointer off and 7.7% with it on"),
    (r"^  all 。 +DOT minus OFF: -0\.9 \[-1\.2, -0\.6\] points .*the share explains 0\.84 \[0\.61, 1\.29\]", "close 0.9 points less often than pointer-less ones. Most of that, 0.84 [0.61, 1.29]"),
    (r"^  all 。 +DOT +愛你。 is 9\.2 .*~ follows it 65\.0 \[.*any other 。 24\.9 \[.*\n.*\n  all 。 +OFF +愛你。 is 11\.1 ", "they write fewer 愛你。, and a `~` follows those far more often than any other 。 (65.0% against 24.9%"),
    (r"^  41-79 .* \+18\.1 \[\+16\.2, \+20\.0\] ", "With the right one, +18.1 points [+16.2, +20.0] on late 。"),
    (r"^3\. D05 ON, .* 8\.7 \(earlier run: .* 8\.7\) OK\n3\. D06 ON, .* OK\n3\. D05 OFF, .* OK\n3\. D06 OFF, .* OK\n4\. D22, .*10839 0\.703 0\.410 \(earlier run: 10839 0\.703 0\.410\) OK",
     "the D05, D06 and D22 numbers come back exactly on their own seeds"),
    (r"^2\. writer, ON: 90 of 90 .*\n2\. writer, DOT: 180 of 180 .*\n2\. writer, REST: 40 of 40 .*\n2\. writer, OFF: 90 of 90 ", "every poem on the first sheet matches the stock generator"),
    (r"^option B, by the rule fixed in PREREG\.md: D24's advice stands", "whole stanzas and poems stay with the pointer off, as D24 advised"),
    (r"^  clean couplets: ON 0\.201 \[.*DOT 0\.247 \[.*OFF 0\.357 \[", "0.357 clean couplets per poem, 0.247 muted, 0.201 with the pointer on"),
    (r"^  DOT against OFF, 90 pairs: DOT preferred 37, OFF preferred 53,[\s\S]{0,300}main reason when OFF won: s 42,", '"more natural lines" in 42 of 53 pairs'),
    (r"^  ~ per poem +3\.673 +4\.362 ", "4.362 per poem against 3.673"),
    (r"^corpus: 5000 seeds, 3300001\.\.3305000, .*80 characters, temperature 0\.85", "5000 seeds, 3300001..3305000, each written four ways, temp 0.85"),
)
for pattern, quote in CLAIMS:
    expect(quote, bool(re.search(pattern, out, re.M)) and quote in flat)

# ---------- 3. the example ----------
with gzip.open(os.path.join(RUN, "poems.json.gz"), "rt", encoding="utf8") as f:
    store = json.load(f)
on, dot, off = (store[f"{a} 3300001..3305000"][0][0].replace("\n", "/") for a in ("ON", "DOT", "OFF"))
quoted = {k: re.search(rf"^- {k}: (.*(?:\n  .*)*)", brief, re.M).group(1).replace("\n  ", " ") for k in ("Pointer on", "Muted", "Pointer off")}
start = quoted["Pointer on"].split(" ")[0]
expect("example, pointer on: quoted as written, no second stanza", on.startswith("~" + start) and "~" not in on[1:])
expect("example, pointer on: a line break after every 。 from 花寒。 on", all(on[i + 1] == "/" for i in range(on.index("花寒。") + 2, 80) if on[i] == "。"))
head = on[:on.index("每年的。") + 4]
expect("example, muted: same up to 每年的。, then ~", dot.startswith(head + "~") and "玉玉玉" in head)
expect("example, pointer off: quoted as written", off.startswith("~" + quoted["Pointer off"].split(" ")[0]) and "玉玉" not in off)

# ---------- 4. files ----------
for name in ("sheet1.txt", "sheet2.txt", "sheet3.txt", "ratings1.txt", "ratings2.txt", "ratings3.txt", "guess1.txt", "guess3.txt",
             "analyze.py", "output-first-unblinding.txt"):
    expect(f"{name} has the hash logged in PREREG.md", sha(os.path.join(RUN, name)) in prereg)
old = Counter(read("output-first-unblinding.txt").split("\nweights file unchanged on disk")[0].splitlines())
new = Counter(out.split("ADDED AFTER UNBLINDING")[0].splitlines())
gone, came = [x for x in (old - new) if x.strip()], [x for x in (new - old) if x.strip("- ")]
print("  only in the first unblinding:", [x[:90] for x in gone])
print("  only in output.txt:", [x[:90] for x in came])
expect("preregistered part as first printed, except the named lines",
       [x for x in gone if "numpy" not in x.lower() and "_conversion_method_template" not in x] == ["PREREGISTERED VERDICT: REFUTED (2 of 3 predictions hold)"]
       and sorted(came) == ["PREREGISTERED VERDICT: PARTIALLY SUPPORTED (2 of 3 predictions hold)", "poems.json.gz: 23200 poems from an earlier run of this script"])
cross = read("crosscheck.txt")
expect(f"crosscheck.py passed, {len(re.findall('^OK', cross, re.M))} checks", "CROSSCHECK: PASS" in cross and "FAIL" not in cross)
expect("weights unchanged", sha(WEIGHTS) == "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
       and "weights file unchanged on disk: True" in out)
print("VERIFY:", "FAIL" if bad else "PASS")
sys.exit(bool(bad))
