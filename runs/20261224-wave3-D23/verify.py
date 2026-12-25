"""Check brief D23 and the proposed index line against this run's files. Reads only. (After D11's verify.py.)

1. Every number in the brief's body and in the index line stands verbatim, as a whole token, in output.txt.
2. Table rows, examples and key claims match the labelled lines they come from, not just any line.
3. Sheets, ratings and openings still have the hashes logged in PREREG.md before each unblinding.
4. crosscheck.py and recipe.py passed, and the weights file is unchanged.

    python verify.py [another copy of the brief]
"""
import hashlib
import os
import re
import sys

RUN = os.path.dirname(os.path.abspath(__file__))
BRIEF = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(
    "~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Briefs/D23 - steering openings.md")
WEIGHTS = os.path.expanduser("~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors")
THEMES = ["moon", "water", "garden", "winter", "lamp and wine", "clothes"]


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
    text = re.sub(r"\[\[.*?\]\]|`recipe\.py 20 1 [^`]*`", " ", text).replace("20261224-wave3-D23", " ")
    text = re.sub(r"\bD\d\d\b|^- 2026-12-24", " ", text)
    tokens = re.findall(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?!\w)", text)
    missing = [t for t in sorted(set(tokens)) if not re.search(rf"(?<![\d.]){re.escape(t)}(?!\d)(?!\.\d)", out)]
    print(f"{name}: {len(tokens)} numbers, {len(set(tokens))} distinct, missing from output.txt: {missing or 'none'}")
    bad += missing


# ---------- 2. numbers in the right place ----------
def section(title):
    return out.split(title, 1)[1].split("=" * 100, 2)[1]


def row(title, start, part=None):
    return next(x for x in (part or section(title)).splitlines() if x.startswith(f"  {start} "))


def cells(line):
    return [c.strip(" *") for c in line.strip().strip("|").split("|")]


CI = r"[-+]\d\.\d+ \[[-+]\d\.\d+, [-+]\d\.\d+\]"
rates, drifts = section("(a) DOES SHE STEER?").split("embedding drift = ")
table = {c[0]: c[1:] for c in map(cells, brief.splitlines()) if len(c) == 7}
for t in THEMES:
    a = row("", t, rates)
    want = re.findall(r"[\d.]+%", a)[:2] + [re.search(r"%\s+([\d.]+)\s+[-+]", a).group(1), re.search(CI, a).group(),
                                          re.search(CI, row("", t, drifts)).group(), re.search(CI, row("(b) THEME OR ECHO?", t)).group()]
    expect(f"steering table, {t}: {' | '.join(want)}", table.get(t) == want)

second = section("E7 — SECOND BLIND READ")
rows = [c for c in map(cells, brief.splitlines()) if len(c) == 5 and c[1].isdigit()]
expect("scroll table has three rows", len(rows) == 3)
for c, start in zip(rows, ("R, any theme", "FW, bare batch", "SW, openings")):
    line = row("", start, second)
    want = [re.search(r"\s(\d+)\s+\d+ of 120 ", line).group(1), re.search(r"(\d+ of 120) ", line).group(1),
            re.search(r"\((\d+ of \d+)\)", line).group(1), (re.search(r"(\d+ of 120), 0", line) or [None, ""])[1]]
    expect(f"scroll table, {c[0]}: {' | '.join(want)}", c[1:] == want)

fw = {t: re.findall(r"\d+", row("", t, second)) for t in THEMES}       # to choose from FW, SW, good FW, SW
for t in THEMES:
    expect(f"good scrolls of 20, {t} {fw[t][2]}", f"{t} {fw[t][2]}" in flat.split("Good scrolls of 20 by theme")[1][:140])
shared = {t.strip(): n for t, n in re.findall(r"([a-z ]+?) (\d+)[,;]", out.split("there would be to choose from: ")[1].split("filled")[0])}
for t, words in (("water", "from {} against {} for water"), ("clothes", "to {} against {} for clothes")):
    quote = words.format(shared[t], fw[t][0])
    expect(f"shared batch, {quote}", quote in flat)
gain = {t: int(shared[t]) / int(fw[t][0]) for t in THEMES}
expect("shared batch has more in all six themes, least for water, most for clothes",
       min(gain.values()) > 1 and min(gain, key=gain.get) == "water" and max(gain, key=gain.get) == "clothes")
expect("moon 75 against 263, lamp and wine 19 against 33", fw["moon"][:2] == ["263", "75"] and fw["lamp and wine"][:2] == ["33", "19"]
       and "75 couplets to choose from for moon against 263, and 19 against 33 for lamp and wine" in flat)

sf, first = section("EXAMPLES — slot 1 of SF"), section("ALL PICKS — FW")
example = {c[0]: c[1:] for c in map(cells, brief.splitlines()) if len(c) == 3 and c[0] in THEMES}
for t in THEMES:
    a, b = re.search(rf"^  {t} +1  (\d)  \S+ +[\d.]+  (\S+)", first, re.M), re.search(rf"^  {t} +(\S+)  rated (\d)", sf, re.M)
    ok = example[t][0].startswith(a.group(2) + " ") and example[t][1].startswith(b.group(1) + " ")
    ok &= ("Almost." in example[t][0]) == (a.group(1) == "1") and ("Almost." in example[t][1]) == (b.group(2) == "1") and "0" not in (a.group(1), b.group(2))
    expect(f"examples, {t}: {a.group(2)} ({a.group(1)}), {b.group(1)} ({b.group(2)})", ok)

for line, quote in (
        ("PREREGISTERED VERDICT: REFUTED (1 of 3", "REFUTED**, 1 of 3 predictions"),
        ("(a) holds in 3 of 6 themes (bar 5)", "at least 5 of 6 themes. All six gain characters, but only water, garden and winter pass"),
        ("+0.07 [-0.01, +0.15]\n(b) holds in 0 of 6 themes", "+0.07 [-0.01, +0.15] points, and no theme passes"),
        ("opening's own characters coming back: 0.906 [0.835, 0.990]", "The echo is 0.906 [0.835, 0.990] of the whole gain"),
        ("S, steered             240 of 240   0.596 (143 of 240)", "143 of 240 couplets from steered poems read well"),
        ("B, bare                240 of 240   0.646 (155 of 240)", "against 155 of 240 from bare ones"),
        ("S minus B: -0.050 [-0.133, +0.037]", "difference, -0.050 [-0.133, +0.037], stays above my bar of -0.15"),
        ("pointer off: theme rate bare 0.89%, steered 0.89%, gain -0.01 [-0.10, +0.09]", "switched off, openings gain -0.01 [-0.10, +0.09] points"),
        ("pointer on : theme rate bare 1.00%, steered 1.84%, gain +0.85 [+0.64, +1.06]", "with it on, the same openings and seeds gain +0.85 [+0.64, +1.06]"),
        ("   1 to 16      1.29%             3.36%     +2.06", "from +2.06 points in the first 16 characters"),
        ("  65 to 80      0.80%             1.38%     +0.58", "to +0.58 in the last 16"),
        ("  5      29.3        on        +2.73 [+2.48, +2.97]             +0.01 [-0.02, +0.04]", "Five whole lines gain +2.73 points, but +0.01 [-0.02, +0.04]"),
        ("~海邊的風  reaches her as  ~＊邊的風   water characters 0.26%", "reaches her as `~＊邊的風`. She then writes 0.26% water characters"),
        ("~山邊的風  reaches her as  ~山邊的風   water characters 0.30%", "by the mountain (0.30%)"),
        ("~江邊的風  reaches her as  ~江邊的風   water characters 0.65%", "by the river, gives 0.65%"),
        ("same call on 'reads well' 57 of 60", "On 60 couplets planted from D11's sheets I agreed with its reader about \"reads well\" 57 times"),
        ("good themed scrolls, FW minus SW: +0.150 [+0.033, +0.267]", "leads by +0.150 [+0.033, +0.267]"),
        ("inside the same confidence class +0.092 [+0.001, +0.184]", "read at least as well as others (+0.092 [+0.001, +0.184]"),
        ("mean confidence 0.071 (not read)", "(0.071 against 0.069). Nobody has read that set"),
        ("SF, steered + filter   87 of 240   0.414 (36 of 87) [0.316, 0.519]       0.437   0.149   87 of  87        81 of  87       36 of 240", "36 of 240 good from steered poems"),
        ("BF, bare + filter      83 of 240   0.373 (31 of 83) [0.277, 0.481]       0.506   0.120   83 of  83        74 of  83       31 of 240", "31 from bare ones"),
        ("PRACTICAL LABEL: OPENINGS by price, the reading cannot tell them apart", "then said \"openings\", on price alone"),
        ("BF 1671, 2.6 times as many", "bare poems cost 2.6 times as many"),
        ("125 of 125 prompts", "on 125 of 125 prompts"),
        ("the other characters of its list   all six themes        1.11% of the last 40 when it was in the first 40, 0.78% when not: 1.42 times [1.33, 1.50]", "are 1.42 [1.33, 1.50] times as common"),
        ("characters of the other five lists all six themes        3.37% of the last 40 when it was in the first 40, 3.08% when not: 1.10 times [1.06, 1.13]", "against 1.10 [1.06, 1.13] for the other five lists"),
        ("of 40 words a scroll might need she can read 20", "Of 40 words a scroll might need she can read 20"),
        ("cost of 9600 poems with stock generate() on one thread, at D11's 0.214 seconds a poem: 34 minutes", "It takes 9600 poems, 34 minutes on one CPU thread"),
        ("  80                                 0.316     0.154   2.0                       2.53      1.23", "Openings give 2.53 couplets on their theme per 100 poems instead of 1.23"),
        ("2.4 themed clean pairs per 100 poems (960 poems)", "pointer off gives 2.4 without any opening"),
        ("5.7 [4.8, 6.6]", "(5.7 couplets on their theme per 100 poems)")):
    expect(quote, line in out and quote in flat)

can = next(x for x in out.splitlines() if x.startswith("  of 40 words"))
cannot = next(x for x in out.splitlines() if x.startswith("  not in her alphabet:"))
yes, no = (re.search(p, flat).group(1).split() for p in (r"she can read 20, among them ([^.]+)\.", r"She lacks ([^,]+),"))
expect(f"she can read {''.join(yes)}", all(f" {c} " in can for c in yes))
expect(f"she cannot read {''.join(no)}", all(f" {c} " in cannot for c in no))
lists = dict(re.findall(r"^  ([a-z ]+?) +\d+ characters  (\S+) ", out, re.M))
expect("the six lists are quoted in full", all(f"{t} {lists[t]}" in flat for t in THEMES))

# ---------- 3. and 4. files ----------
for name in ("openings.py", "sheet.txt", "ratings.txt", "sheet2.txt", "ratings2.txt"):
    expect(f"{name} has the hash logged before unblinding", sha(os.path.join(RUN, name)) in prereg)
expect("crosscheck.py passed", read("crosscheck.txt").rstrip().endswith("CROSSCHECK: PASS"))
check = read("recipe-check.txt")
expect("recipe.py passed", check.rstrip().endswith("RECIPE: PASS") and "120 of 120 scrolls equal output.txt, in order" in check)
expect("weights unchanged", sha(WEIGHTS) == "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
       and "weights file unchanged on disk: True" in out)
print("VERIFY:", "FAIL" if bad else "PASS")
sys.exit(bool(bad))
