"""Verify brief D28 against output.txt: every number must be printed there verbatim, every table cell must
match its row, and the worded claims must hold. Needs no model."""
import os
import re
import sys

RUN = os.path.dirname(os.path.abspath(__file__))
BRIEF = os.path.expanduser("~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Briefs/"
                           "D28 - rhyme ablation.md")
out = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()
brief = open(BRIEF, encoding="utf8").read()
_, front, body = brief.split("---\n", 2)
flat = re.sub(r"\s+", " ", body)
bad = 0


def check(name, ok):
    global bad
    bad += not ok
    print(("PASS  " if ok else "FAIL  ") + name)


def grab(pattern, text=out):
    m = re.search(pattern, text, re.S)
    return m.groups() if m else (None,) * 9


# ---------- 1. every number token, with word boundaries ----------
text = body
for lab in (r"20261224-wave4-D28", r"\bD\d\d\b", r"^\|[-|]+$"):                 # labels, table rules
    text = re.sub(lab, " ", text, flags=re.M)
spread = lambda s: re.sub(r"(\d)-(\d)", r"\1 \2", re.sub(r"(\d)\.\.(\d)", r"\1 \2", s))  # noqa: E731
tokens = sorted(set(re.findall(r"(?<![\w.,])[-+]?\d+(?:,\d{3})*(?:\.\d+)?%?", spread(text))))
hay = spread(out)
for t in tokens:
    core = t.lstrip("+")
    check(f"number {t}", re.search(r"(?<![\w.,])[+x]?" + re.escape(core) + r"(?![\w%]|\.\d|,\d)", hay) is not None)
print(f"      {len(tokens)} distinct number tokens checked")

# ---------- 2. the main table ----------
names = {"characters she writes, KL": 0, "`~` per poem": 1, "stanza length": 1, "distinct bigrams": 1, "entropy, bits": 1,
         "line-end characters, KL": 0}
ctl = out.split("CONTROLS — ")[1].split("VERDICT (rules")[0]
rows_, shave = ctl.split("SHAVE: ")
cells = [[c.strip() for c in ln.strip("|").split("|")] for ln in body.splitlines() if ln.startswith("| ") and "change [99%" not in ln]
check("table has the six measures", [c[0] for c in cells] == list(names))
for c in cells:
    key = c[0].replace("`", "")
    if names[c[0]]:
        a, b, e, lo, hi, bar, real, big = grab(r"\n" + re.escape(key) + r"\s+([\d.]+)\s+([\d.]+)\s+([-+][\d.]+)\s+\[([-+][\d.]+), ([-+][\d.]+)\]\s+([\d.]+)\s+(\w+)\s+(\w+)")
    else:
        a, b = "", ""
        e, lo, hi, bar, real, big = grab(r"\n" + re.escape(key) + r"\s+([-+][\d.]+)\s+\[([-+][\d.]+), ([-+][\d.]+)\]\s+([\d.]+)\s+(\w+)\s+(\w+)")
    past = real == "True" and big == "True"
    n1, n2 = (grab(re.escape(key) + r"[^\n]*?(\d+ of 40)", part)[0] for part in (rows_, shave))
    check(f"row {key}", c[1:] == [a, b, (f"**{e}**" if past else e) + f" [{lo}, {hi}]", bar, f"{n1}, {n2}"])

# ---------- 3. claims in words ----------
has = lambda s: s in flat  # noqa: E731
check("verdict", grab(r"hidden work': ([A-Z ]+)\n")[0] == "PARTIALLY SUPPORTED" and has("**PARTIALLY SUPPORTED**"))
check("four of six measures", out.split("real and big enough: ")[1].split("\n")[0].count("'") == 8)
r1, r2 = grab(r"intact\s+31,785 pairs: ([\d.]+)% rhyme, ([\d.]+)% at random"), grab(r"no sheet\s+31,627 pairs: ([\d.]+)% rhyme, ([\d.]+)% at random")
check("rhyme shares", has(f"{r1[0]}% of neighbouring line-ends rhyme with the sheet, {r2[0]}% without, and {r1[1]}% would by chance in both") and r1[1] == r2[1])
check("rhyme does not change", "rhyme changes: False" in out)
check("p values", [grab(r"p ([\d.]+)\n", p.split("largest standardised change")[1])[0] for p in (rows_, shave)] == ["0.341", "0.634"])
for c, v in (("嗎", "0.59"), ("見", "0.59"), ("初", "0.59"), ("名", "0.69"), ("字", "0.71")):
    check(f"less {c} x{v}", grab(rf"less {c}  \d+ -> \d+  x([\d.]+)")[0] == v)
for c, v in (("個", "1.86"), ("歌", "1.50"), ("答", "1.50")):
    check(f"more {c} x{v}", grab(rf"more {c}  \d+ -> \d+  x([\d.]+)")[0] == v)
for k, lab in (("intact", "Top line-ends with the sheet: "), ("no sheet", "Without: ")):
    printed = re.findall(r"(\S) ([\d.]+)%", grab(rf"\n  {k}\s+[\d,]+ lines: (.*?)   \(together")[0])
    check(f"top line-ends, {k}", has(lab + ", ".join(f"{c} {v}%" for c, v in printed) + "."))
kl90 = float(grab(r"temperature 0\.90\n\s+characters she writes, KL\s+\+([\d.]+)")[0])
check("temperature 0.90 moves her characters less than half as far", kl90 < 0.0126 / 2)
check("losses", all(has(x) for x in ("+0.0373 nats per character [+0.0358, +0.0390]", "whole table costs +1.0331", "learned vectors +0.5156"))
      and grab(r"no sheet \(rows 96-127\)\s+(\S+)  \[(\S+), (\S+)\]")[:3] == ("+0.0373", "+0.0358", "+0.0390")
      and grab(r"without all 128 rows\s+(\S+)  \[")[0] == "+1.0331" and grab(r"without her own vectors\s+(\S+)  \[")[0] == "+0.5156")
check("the sheetless model reads its own poems better", grab(r"the intact one is (\w+) by ([\d.]+)")[:2] == ("worse", "0.0165"))
check("agents' text", grab(r"E6\..*?no sheet\s+(\S+)  \[(\S+), (\S+)\]")[:3] == ("+0.033", "+0.004", "+0.066") and grab(r"40 ROWS controls on the same text: mean (\S+),")[0] == "+0.036")
only = {k: out.split(k)[1].split("  only the rest" if "rhymes" in k else "  intact model")[0] for k in ("only the rhymes gone (96-114)\n", "only the rest gone (115-127)\n")}
a, b = only.values()
passes = lambda s: [ln.split("  ")[2].strip() for ln in s.splitlines() if ln.endswith("real and big: True")]  # noqa: E731
check("rhymes alone: characters, entropy, line-ends pass", passes(a) == ["characters she writes, KL", "entropy, bits", "line-end characters, KL"])
check("~ with only the rhymes / only the rest gone", "~ per poem                      +0.023" in a and "~ per poem                      +0.354" in b)
check("81.5% of the size", re.search(r"96-114 the rhymes\s+\S+  \[\S+ \S+\]\s+81\.5%", out) is not None)
check("writing against reading", grab(r"output side only[^\n]*?(\+[\d.]+)")[0] == "+0.0272" and grab(r"input side only[^\n]*?(\+[\d.]+)")[0] == "+0.0086")
check("twins", grab(r"ratio ([\d.]+), shuffles")[0] == "1.16" and "at most 0.05 of the shuffles): False" in out)
check("random pieces past the bars", re.search(r"characters she writes, KL\s+80 of 80", out) and re.search(r"line-end characters, KL\s+80 of 80", out)
      and re.search(r"entropy, bits\s+67 of 80", out) is not None)
check("-ang and -eng", grab(r"109 ang\s+[\d.]+%\s+x([\d.]+)")[0] == "1.20" and grab(r"110 eng\s+[\d.]+%\s+x([\d.]+)")[0] == "0.87")
check("their characters", re.search(r"109 ang[^\n]*唱想忘上", out) and re.search(r"110 eng[^\n]*聲夢生風", out) is not None)
check("rhyme explains 0.210 against 0.048, not clear when weighted by use", re.search(
    r"by rhyme row \(19\)\s+0\.210 \(shuffled 0\.048, p 0\.0005\); characters weighted by use 0\.216 \(shuffled 0\.171, p 0\.1779\)", out) is not None)
check("5 of 4000 poems the same", "without the sheet: 5 of 4000" in out)
check("random pieces cost", "loss from +0.0151 to +0.0993" in out)
check("gates", "seeds 1..2000: 2000 of 2000 identical" in out and "weights file sha256 unchanged: True" in out and "FAIL" not in out and "BLOCKED" not in out)
check("copy budget and line length", re.search(r"copy budget\s+intact 0\.2541  no sheet 0\.2837", out) and re.search(r"characters per line\s+intact 3\.649  no sheet 3\.429", out) is not None)
check("frontmatter", all(x in front for x in ("brief_id: D28", "date: 2026-12-24", "tags: [project-brief, miso, daughter-eim1]", "20261224-wave4-D28")))
check("sections", [ln for ln in body.splitlines() if ln.startswith("#")][0] == "# D28 — Rhyme-feature ablation"
      and [ln.split(" (")[0] for ln in body.splitlines() if ln.startswith("## ")] == ["## Verified", "## What it means", "## Open questions"])
print("ALL PASS" if not bad else f"{bad} FAILED")
sys.exit(bool(bad))
