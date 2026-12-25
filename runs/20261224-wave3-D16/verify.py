"""Check the D16 brief against output.txt: every number, then the main claims on their own lines.

A number with a sign must stand in output.txt with that sign. One without a sign may match a value
printed with a plus. Skipped as names: the YAML frontmatter, the run id, D-numbers, neurons, heads.
"""
import os
import re
import sys

RUN = os.path.dirname(os.path.abspath(__file__))
BRIEF = os.path.expanduser(
    "~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Briefs/D16 - n87 stanza opener.md")
NUM = re.compile(r"(?:(?<=[\s\[(|])[+-])?\d+(?:\.\d+)?(?:e[+-]\d+)?%?")
out = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()
body = open(BRIEF, encoding="utf8").read().split("---\n", 2)[2]
bad = 0


def say(ok, what):
    global bad
    bad += not ok
    print(("PASS  " if ok else "FAIL  ") + what)


# 1. every number
have = set(NUM.findall(out))
have |= {h[1:] for h in have if h[0] == "+"}
text = body
for name in (r"20261224-wave3-D16", r"\bD\d\d\b", r"\bL\dH\d\b", r"\bL\d n\d+\b", r"\bn87\b", r"neuron 87 of layer 1", r"layer[- ][01]\b"):
    text = re.sub(name, " ", text)
found = NUM.findall(text)
missing = sorted({n for n in found if n not in have})
say(not missing, f"{len(found)} numbers in the brief, {len(set(found))} distinct, missing from output.txt: {missing or 'none'}")
if "-v" in sys.argv:
    print("      " + " ".join(found))


def line(pattern, what):
    say(re.search(pattern, out, re.M) is not None, what)


def table(rows, what):
    """Each row of a brief table must agree with the output line it comes from."""
    for label, pattern in rows:
        cells = [c.strip() for c in next(r for r in body.splitlines() if r.startswith(f"| {label} |")).split("|")[2:-1]]
        m = re.search(pattern, out, re.M)
        say(m is not None and list(m.groups()) == [c for c in cells if c], f"{what}, row {label}: {' | '.join(cells)}")


# 2. claims on their own lines
line(r'^  verdict on "n87 is part of the stanza reset": REFUTED$', "verdict REFUTED")
line(r"^G1 all 1024 poems: max abs log-prob difference 0\.000e\+00$", "forward equals stock on all 1024 poems")
line(r"^G2 n87 off, .* zeroed: 0\.000e\+00;", "n87 switch equals the weight copy")
line(r"^G4 anchors: mean copy budget 0\.261, pos 0 0\.113, pos 1 0\.101, .* right after ~ 0\.38, overall 0\.09 ", "D01 and D02 come back")
line(r"^D01's own table .*pos 0 0\.113 -> 0\.115, pos 1 0\.101 -> 0\.101,", "D01's 24 poems, on -> off")
sect = lambda t: out.split(f"\n{t}", 1)[1].split("\n=====", 2)[1]  # noqa: E731
r1 = sect("R1 —")
for label, a, b in (("the `~`", "pos 0", "S_0"), ("the first character after it", "pos 1", "S_1"), ("anything later in the stanza", "pos >= 2", None)):
    cells = [c.strip() for c in next(r for r in body.splitlines() if r.startswith(f"| {label} |")).split("|")[2:-1]]
    on, off = re.search(rf"^  {re.escape(a)} +([\d.]+) +([\d.]+) ", r1, re.M).groups()
    share = re.search(rf"{b} = (\S+ \[[^]]+\])", r1).group(1) if b else ""
    say(cells == [on, off, share], f"table 1, {label}: {' | '.join(cells)}")
line(r"n87's mean activation there 0\.001 and 0\.000", "n87 off when she has just read a 。")
line(r"^  gap .* share removed -0\.01% ", "R2 share -0.01%")
line(r"^  ~ -> 。: pos 0: .* 97% \[.*pos 1: .* 28% \[", "~ -> 。: 97% and 28%")
line(r"^  ~ -> ⏎: pos 0: .*pos 1: .* 35% \[", "~ -> ⏎ at pos 1: 35%")
line(r"^mean activation with the ~ 0\.398 .* ordinary character 0\.151 ", "0.398 and 0.151")
line(r"^T1 ratio, ordinary character / ~: 0\.378 \[0\.348, 0\.407\]$", "T1 ratio")
line(r"line break keeps 0\.888, space keeps 0\.833 .* True -> n87 opens lines$", "naming rule")
line(r"^  。 in the slot: .* ratio to ~ 1\.228 ", "。 in the slot 1.228")
line(r"L0H0 \+0\.256 \(73%\)", "73% through L0H0")
line(r"^  highest: .*月 0\.68 ", "月 0.68")
line(r"^  lowest: .*你 0\.25 ", "你 0.25")
say(len(re.findall(r"neurons at 10% or more: 0$", out, re.M)) == 2, "no neuron passes the bar, at pos 0 or pos 1")
line(r"^   most collapse removed: L1 n43 \+3\.1,", "the largest at pos 0 is L1 n43, +3.1")
line(r"^   most collapse removed: L0 n117 \+2\.3,", "the largest at pos 1 is smaller")
line(r"^  L1 n43 +\+3\.1% / ", "L1 n43 again on the other 600 poems")
line(r"pos 0 0\.164 -> 0\.160, share removed \+2\.6% ", "family +2.6%")
line(r"pos 1 0\.151 -> 0\.154, share removed -2\.5% ", "family -2.5%")
for q in ("0", "1"):
    fam, med = map(float, re.search(rf"pos {q}: family (\S+)%; 100 random sets of 13: median (\S+)%", out).groups())
    say(fam <= med, f"family no more than the random median at pos {q}: {fam} against {med}")
line(r"^  3 x its maximum .*pos >= 2 0\.2973$", "3 x maximum: 0.2973")
line(r"^poems unchanged: 571 of 1000;", "571 of 1000 identical")
line(r"collapse at pos 0: .*share removed \+2% \[-1, \+4\]$", "own writing +2%")
line(r"collapse at pos 1: .*share removed -1% \[-5, \+2\]$", "own writing -1%")
line(r"^  ~ per poem +3\.833 -> 3\.810,", "~ per poem")
line(r"lose most: 。 6\.96% -> 6\.12%,", "odds of 。 at pos 1")
line(r"^  ⏎ +\d+ +0\.332 .* 0\.289 \[", "after a line break: 0.332, budget 0.289")
line(r"^  ~ +\d+ +0\.396 .* 0\.148 \[", "after a ~: 0.396, budget 0.148")
line(r"^openings with a 。 before the ~: 88\.2%;", "88.2%")
for what, v in (("instead of the 。", "0.67"), ("instead of the ~", "0.37"), ("instead of both", "0.02")):
    line(rf"^  ordinary characters? {what} .*, {re.escape(v)} \[" if "both" in what else rf"^  an ordinary character {what} .*, {re.escape(v)} \[", f"{what}: {v}")
line(r"^  after ⏎: as written .* ratio ~ / ⏎ 1\.16 ", "a ~ in place of a line break: 1.16 times")
ratios = [float(v) for v in re.findall(r"^  after .: as written .* ratio ~ / . ([\d.]+) \[", out, re.M)]
say(len(ratios) == 4 and min(ratios) == 1.16 and max(ratios) == 1.85, f"a ~ in place of other breaks: {ratios}")
line(r"^  after ，: as written .* ratio ~ / ， 1\.85 ", "a ~ in place of a ，: 1.85 times")
line(r"^  cut in L0H0 +17\.8% -> 33\.5%, 108% \[104, 114\] of the gap$", "the link in L0H0")
others = [int(v) for h, v in re.findall(r"^  cut in (L\dH\d) .*, (-?\d+)% \[", out, re.M) if h != "L0H0"]
say(len(others) == 3 and max(others) == 5, f"the other heads {others}: 5% at most")
line(r"^  pos 1-5: 3425 places, .* 17\.8% -> 13\.7%, -28% \[", "control: the strongest other link, stanzas of 1-5: -28%")
line(r"^  pos 6-20: 6473 places, .* 32\.3% -> 28\.0%, -29% \[", "control: the strongest other link, stanzas of 6-20: -29%")
table([(k, rf"^  pos {k} +\d+ +(\S+%) +(\S+%) +(\S+%)$") for k in ("2", "3", "4", "5", "6-7", "8-10")], "table 2")
line(r"at pos 1 \(3721 places\), .* 19% \[17, 20\] of the collapse$", "19% [17, 20]")
e2 = re.search(r"^pos 0: 1495 places.*\n +one part of the 。 run put into the ~ run: (.*)$", out, re.M).group(1)
parts = sorted(((int(v), n) for n, v in re.findall(r"([\w ]+?) ([+-]\d+)%", e2)), reverse=True)
say([p[0] for p in parts[:2]] == [38, 25] and "current character" in parts[0][1] and "L0H0" in parts[1][1], f"E2's two largest shares: {parts[:2]}")
line(r"put into the 。 run: current character -34%, L0H0 -33%,", "E2 in reverse: -34%, -33%")
s10 = [float(v) for v in re.findall(r"[+-]\d\.\d\d(?=%)", sect("S10 —"))]
say(len(s10) == 6 and max(map(abs, s10)) == 1.97, f"S10, share removed in six variants: {s10}")
line(r"^  ordinary, pos 1 +yes +48\.0% .* 0\.217;", "48.0%, 0.217")
line(r"^  ordinary, pos >= 2 +yes +59\.5% .* 0\.350;", "59.5%, 0.350")
line(r"^heads: .*L1H0 -16\.9 / .*L1H1 \+16\.8 / ", "L1H1 +16.8, L1H0 -16.9")
say("ALL OK" in open(os.path.join(RUN, "crosscheck.txt"), encoding="utf8").read(), "crosscheck.txt says ALL OK")

# 3. claims in words
level = [float(v) for v in re.findall(r"^  pos (?:3|4|5|6-7|8-10) +\d+ +\S+% +\S+% +(\S+)%$", out, re.M)]
say(len(level) == 5 and all(30 <= v <= 37 for v in level), f"with the link cut she closes after about every third 。: {level}")
rest = {k: float(v) for k, v in re.findall(r"^  (⏎|。|␣|an ordinary character) +\d+ +0\.\d+ \[.*?% +(0\.\d+) \[", out, re.M)}
say(all(v >= 0.95 * rest["an ordinary character"] for v in rest.values()), f"at line starts without a ~ she copies as usual: {rest}")
print("VERIFY: " + ("all numbers and claims hold" if not bad else f"{bad} FAILURES"))
sys.exit(bool(bad))
