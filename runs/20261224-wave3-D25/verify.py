"""Step 8 for D25: every number in the brief must be printed, as the same token, in output.txt, each table
cell and headline must sit on the right line, and claims made in words must hold.

Usage: nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python verify.py | tee verify.txt
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BRIEF = os.path.expanduser(
    "~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Briefs/"
    "D25 - copy budget rise retest.md")
NUM = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?(?:e[-+]?\d+)?")

out = open(os.path.join(HERE, "output.txt"), encoding="utf8").read()
body = open(BRIEF, encoding="utf8").read().split("---\n", 2)[2]          # skip the frontmatter
fail = 0


def check(what, ok):
    global fail
    fail += not ok
    print(("PASS  " if ok else "FAIL  ") + what)


# 1. every number is a token of output.txt (what grep -F would find, but whole numbers only)
names = re.compile(r"20261224-wave3-D25|D\d\d\b|L\d n\d+|\[0, -1\]")
text = names.sub(" ", body)
split = lambda t: re.sub(r"(?<=\d)-(?=\d)", " - ", t)  # noqa: E731       ranges: 2-3, 129-280
have = set(NUM.findall(split(out)))
have |= {h.rstrip(",") for h in have}
bare = {h.lstrip("+-") for h in have}
seen = []
for tok in NUM.findall(split(text)):
    tok = tok.rstrip(",")
    if tok not in seen:
        seen.append(tok)
        if tok not in have and (tok[0] in "+-" or tok not in bare):
            fail += 1
            print(f"FAIL  {tok} is not in output.txt")
print(f"{len(seen)} distinct numbers in the brief, {fail} missing from output.txt")
print("not checked (names): " + ", ".join(sorted(set(names.findall(body)))))


def section(title):
    return re.search(r"={100}\n" + re.escape(title) + r".*?\n={100}\n(.*?)(?=\n={100}\n|\Z)", out, re.S).group(1)


def row(sec, start):
    return next(x for x in sec.splitlines() if x.strip().startswith(start))


def cells(label):
    x = next(x for x in body.splitlines() if x.startswith("|") and label in x)
    return [c.replace("*", "").strip() for c in x.split("|")[2:-1]]


main, verdict, twins = section("THE CURVE — mean"), section("VERDICT"), section("TWINS")
s1, s2, s3, s4, exp = (section(x) for x in ("S1", "S2", "S3", "S4", "EXPLORATORY"))
exp = {k: v for k, v in re.findall(r"^(E\d+)\. (.*?)(?=^E\d+\. |\Z)", exp, re.S | re.M)}

# 2. the curve table, cell by cell
for label, start in (("| D01, 24 poems", "D01s 24 poems"), ("| fresh poems, no controls", "all fresh poems, no controls"),
                     ("| stanza-heavy only", "stanza-heavy, no controls"), ("+ same absolute position", "P  stanza-heavy"),
                     ("+ stanzas that close within 40", "C1 P, ordinary"), ("+ equally many earlier copies", "C2 C1, earlier")):
    x = row(main, start)[48:].split()
    check(f"curve table, {start}: {' '.join(cells(label))}", cells(label) == x[:7])

# 3. the twin table
num = lambda sec, start: re.findall(r"\d\.\d{3}", row(sec, start))  # noqa: E731
check("twin table, the stanza goes on", cells("| the stanza goes on") == num(twins, "GO ON  the stanza"))
check("twin table, `~` put in", cells("| `~` put in") == num(twins, "BREAK  a `~`"))
gaps = re.findall(r"k +\S+: \+(\d\.\d{3}) \[", twins.split("gap LINE")[0])
check("twin table, gap", cells("| gap") == gaps and len(gaps) == 6)

# 4. numbers in the text: the brief has to say exactly this, and the right line of output.txt has to show it
f = lambda pat, sec: re.search(pat, sec, re.M) is not None  # noqa: E731
said = re.sub(r"\s+", " ", body)


def both(phrase, ok):
    check(f"{'' if phrase in said else 'NOT IN THE BRIEF: '}{phrase}", phrase in said and ok)


d01 = s3.split("fresh poems:")[0]
half = {nm: [float(x) for x in re.findall(r"([-+]\d\.\d{3}) \[", row(exp["E10"], nm + "  "))] for nm in ("marker in view", "what she wrote")}
r5 = re.findall(r"divided by budget at 2-3: ([\d.]+)", exp["E5"])
r7 = [float(x) for x in re.findall(r"all stanzas ([\d.]+) \[", exp["E7"])]
both("2000 fresh poems, seeds 2500001..2502000, temp 0.85; 1265 are stanza-heavy",
     "corpus: 2000 poems, seeds 2500001..2502000" in out and "temperature 0.85" in out and "stanza-heavy (at least 3 '~'): 1265 poems" in out)
both("up to 0.378 from position 16 on", "pos 16+: mean 0.378" in section("EARLIER RUNS"))
both("Prereg verdict: **PARTIALLY SUPPORTED**", "PREREGISTERED VERDICT: PARTIALLY SUPPORTED" in verdict)
both("+0.067 [0.060, 0.075] out of +0.161", f(r"R0 = \+0\.161, R\(P\) = \+0\.067 \[\+0\.060, \+0\.075\]", verdict))
both("a share of 0.42 [0.38, 0.46]. The bar was 0.50.", f(r"= 0\.42 \[0\.38, 0\.46\]", verdict) and "K >= 0.50: False" in verdict)
both("it climbs at every step, and it stays above 0 under both stricter controls", f(r"rule 2b.*: True$", verdict) and f(r"rule 2c.*: True$", verdict))
both("is the biggest (+0.088)", f(r"^  R0 .*8-15 to 16\+ \+0\.088 ", main))
both("it is the smallest (+0.012)", f(r"^  P  .*8-15 to 16\+ \+0\.012 ", main))
both("70.0% of its steps at 16+ sit in stanzas longer than 40 characters, at 0.415 on average. The rest average 0.293.",
     f(r"run-on stanzas \(longer than 40\) .* \(70\.0%\), mean 0\.415", d01) and f(r"^ +ordinary stanzas +205 steps .*mean 0\.293", d01))
both("from 0.175 at steps 17-32 to 0.295 at steps 65-80", num(s2, "steps 17-32 ")[2] == "0.175" and num(s2, "steps 65-80 ")[2] == "0.295")
both("no rise at all: +0.002 [-0.004, +0.007]", "+0.002 [-0.004, +0.007]" in row(s4, "budget, no earlier copy  "))
both("With at least one it is +0.075 [0.067, 0.083]", "+0.075 [+0.067, +0.083]" in row(s4, "budget, at least one earlier copy  "))
both("+0.071 within one poem", f(r"^    stanza-heavy  .*16\+: \+0\.071 ", s2))
both("+0.072 for the same current character", "+0.072 [" in row(s2, "same current character  "))
both("+0.070 when the same stanzas supply both ends", "+0.070 [" in row(s2, "only stanzas 17-40 long"))
both("+0.053 at the same place in the line", "+0.053 [" in row(s2, "same place in the line  "))
both("in 1653 poems I forced it: after a 。 in a stanza at least 16 characters old",
     "forks: 1653 of 2000" in twins and "in a stanza at least 16 characters old" in out)
both("0.66 [0.56, 0.76] of the rise seen at the same steps in all fresh poems", "= 0.66 [0.56, 0.76]" in twins and "in all fresh poems: +0.081" in twins)
both("still **MIXED**: the bar for POSITION was 0.67", f(r"LABEL \(POSITION if >= 0\.67.*: MIXED$", twins))
both("the gap is similar: +0.047 [0.041, 0.053]", "other arm +0.047 [+0.041, +0.053]" in twins)
both("from +0.069 to +0.011", "+0.069 [" in row(s1, "as written") and "+0.011 [" in row(s1, "with the opening `~` as a line break"))
both("at 2-3, 0.040 of the 0.064 she then copies more is that very line break",
     f(r"^    2-3 +11909 .*\+0\.064 \[", s1) and re.findall(r"\(([-+][\d.]+)\)", row(exp["E2"], "the marker's own place   line"))[1] == "+0.040")
both("With the `~` simply taken out the rise is +0.037 [0.029, 0.045]", "+0.037 [+0.029, +0.045]" in row(exp["E8"], "`~` taken out  "))
both("the marker being in view makes 0.54 [0.47, 0.63] of the gap", "marker in view as a share of the gap at 2-3: 0.54 [0.47, 0.63]" in exp["E10"])
both("The marker's half is gone from position 8 on.", half["marker in view"][3] > 0.01 and max(half["marker in view"][4:]) <= 0)
both("The other half lasts, 0.017 at 16-31", half["what she wrote"][5] == 0.017)
both("in 0.509 of steps after a forced break, against 0.619 without one",
     "2-3: 0.509 /" in row(twins, "BREAK    0") and "2-3: 0.619 /" in row(twins, "GO ON    0"))
both("closed within 40 characters the rise is +0.065", "+0.065 [" in row(exp["E8"], "as written, ordinary"))
both("+0.012 [0.006, 0.018] is left", "+0.012 [+0.006, +0.018]" in row(exp["E9"], "C2 on these stanzas, `~` taken out"))
both("the break accounts for 0.82 [0.70, 0.94] of the rise", "share 0.82 [0.70, 0.94]" in exp["E3"])
both("the rise is +0.179, and +0.089 [0.069, 0.111] without stanzas longer than 40",
     "+0.179 [" in row(exp["E5"], "all stanzas") and "+0.089 [+0.069, +0.111]" in row(exp["E5"], "ordinary stanzas only"))
both("16+ is 1.26 times the budget at 2-3 there, and 1.21 to 1.31 times here", r5[1] == "1.26" and (min(r7), max(r7)) == (1.21, 1.31))
both("17 of 17 lines", "17 of 17 lines identical" in out)
both("a raw rise of +0.041 and a matched one of 0.", f(r"^G5 .*raw rise \+0\.041, matched rise \+0\.000", out))
both("(0.184 against 0.191 at 2-3, same steps)", "her own 2-3 0.191, BREAK 0.184" in twins)
both("At 2-3 the budget is 0.295 at steps 65-80 and 0.349 in D10's long poems",
     num(s2, "steps 65-80 ")[2] == "0.295" and num(exp["E5"], "ordinary stanzas only")[2] == "0.349")
check("weights unchanged", "G6 weights sha256 unchanged at the end: True" in out)

# 5. claims in words
R0 = [float(x) for x in cells("| fresh poems, no controls")[:6]]
Pr = [float(x) for x in cells("+ same absolute position")[:6]]
up = lambda v: [v[3] - v[2], v[4] - v[3], v[5] - v[4]]  # noqa: E731
check("'the last step is the biggest' without controls, 'the smallest' when matched", max(up(R0)) == up(R0)[2] and min(up(Pr)) == up(Pr)[2])
check("'nearly over by position 8': the gap at 8-15 is under a third of the gap at 2-3 and a ninth of the gap at 0",
      float(gaps[4]) < float(gaps[2]) / 3 and float(gaps[4]) < float(gaps[0]) / 9 + 5e-4)
check("'how long the poem already is matters more': 0.295 - 0.175 > 0.067", 0.295 - 0.175 > 0.067)
check("'the break itself causes most of what survives': the interval of the share is above 0.50", "0.66 [0.56," in twins)
check("'about equally strong at the start': at 1 and at 2-3 the two halves differ by less than 0.01",
      all(abs(half["marker in view"][k] - half["what she wrote"][k]) < 0.01 for k in (1, 2)))
check("'explain most of what survives': 0.012 is under a quarter of 0.065", 0.012 < 0.065 / 4)
a = open(os.path.join(HERE, "analyze.py"), encoding="utf8").read()
b = open(os.path.join(os.path.dirname(HERE), "20261223-224632", "analyze.py"), encoding="utf8").read()
check("copy budget: the same line of code as D01", all('float(cache["copy"][0, -1].sum())' in x for x in (a, b)))
cc = open(os.path.join(HERE, "crosscheck.txt"), encoding="utf8").read()
check("crosscheck.txt: all agree", "crosscheck: all agree" in cc and "FAIL" not in cc)
print("VERIFY: " + ("all numbers and claims hold" if not fail else f"{fail} FAILURES"))
sys.exit(1 if fail else 0)
