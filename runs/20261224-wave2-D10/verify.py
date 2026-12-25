"""Step 8 for D10: every number in the brief must be printed, as the same token, in output.txt,
each table cell and headline must sit on the right line, and claims made in words must hold."""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BRIEF = os.path.expanduser(
    "~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Briefs/"
    "D10 - window slide continuity.md")
NUM = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?(?:e[-+]?\d+)?")

out = open(os.path.join(HERE, "output.txt"), encoding="utf8").read()
body = open(BRIEF, encoding="utf8").read().split("---\n", 2)[2]          # skip the frontmatter
fail = 0

# 1. every number is a token of output.txt
names = re.compile(r"D\d\d\b|L\dH\d|20261224-wave2-D10")
text = names.sub(" ", body)
split = lambda t: re.sub(r"(?<=\d)-(?=\d)", " - ", t)  # noqa: E731       ranges: 9-16, 129-320
have = set(NUM.findall(split(out)))
have |= {h.rstrip(",") for h in have} | {h.lstrip("+-").rstrip(",") for h in have}
seen = []
for tok in NUM.findall(split(text)):
    tok = tok.rstrip(",")
    if tok not in seen:
        seen.append(tok)
        if tok not in have:
            fail += 1
            print(f"FAIL  {tok}")
print(f"{len(seen)} distinct numbers in the brief, {fail} missing from output.txt")
print("not checked (names): " + ", ".join(sorted(set(names.findall(body)))))


def section(title):
    """text of one output.txt section, by the start of its title"""
    return re.search(r"={78}\n" + re.escape(title) + r".*?\n={78}\n(.*?)(?=\n={78}\n|\Z)", out, re.S).group(1)


def check(what, ok):
    global fail
    fail += not ok
    print(("PASS  " if ok else "FAIL  ") + what)


# 2. the retention table, cell by cell, against the right section and arm
prim, relay = section("PRIMARY"), section("S3").split("kept text K")[0]
fixed = section("S5").split("fixed windows, all arms:")[1]
rows = {"last 65": "CUT", "last 33": "KEEP32", "last 17": "KEEP16", "current character only": "WIPED"}
for label, arm in rows.items():
    cells = [c.replace("*", "").strip() for c in
             next(x for x in body.splitlines() if x.startswith("|") and label in x).split("|")[2:5]]
    for cell, sec, col in zip(cells, (prim, fixed, relay), ("stanza", "32 characters", "dropped")):
        r = [x for x in sec.splitlines() if re.match(rf"  {arm} ", x) and "[" in x][0]
        val, lo, hi = re.search(r"\]\s+[-+][\d.]+\s+(-?[\d.]+)\s+\[(-?[\d.]+), (-?[\d.]+)\]", r).groups()
        check(f"table, {label}, {col}: {cell}", cell == f"{val} [{lo}, {hi}]")

# 3. headline numbers on the right lines
f = lambda pat, sec=out: re.search(pat, sec, re.M)  # noqa: E731
budget, s1, s6, s7, exp = section("COPY BUDGET"), section("S1"), section("S6"), section("S7"), section("EXPLORATORY")
check("verdict SUPPORTED", "PREREGISTERED VERDICT: SUPPORTED" in prim)
check("copy budget label DIP", re.search(r"LABEL .*: DIP$", budget, re.M) is not None)
check("budget 0.404 / 0.481, -16.1% [-17.1%, -15.0%] over steps 1-2",
      f(r"^ +1-2 +0\.404 +0\.481 +-0\.077 +-16\.1% +\[-17\.1%, -15\.0%\]", budget) is not None)
check("11.7% at 9-16, 5.9% at 32, zero at 64",
      all(f(p, budget) for p in (r"^ +9-16 .*-11\.7% ", r"^ +32 .*-5\.9% ", r"^ +64 +0\.508 +0\.508 +\+0\.000")))
check("after '~' 48.7%", "drop after '~': 48.7%" in budget)
check("literal bar", all(x in s1 for x in ("CUT : bar +0.474", "average slide +0.258 (below the bar)", "28.4%",
                                          "FULL: bar +0.472", "average slide +0.274 (below the bar)", "29.0%")))
check("S6 28.0 / 41.8 / 9.5", all(x in s6 for x in ("(28.0% of it)", "41.8% of what was lost", "at 9.5% of slides")))
check("S7 KL 0.052, top-1 92.5%, '~' 2.31 against 2.30, wiped 2.79",
      f(r"^  CUT +0\.052 .* 92\.5% +[\d.]+ +2\.31 ", s7) is not None and f(r"^  FULL .* 2\.30 ", s7) is not None
      and f(r"^  WIPED .* 2\.79 ", s7) is not None)
check("shared characters: 11.3% / 15.2% left, 0.060 against 0.058",
      "CUT 11.3%, FULL 15.2%" in exp and f(r"shared characters removed +CUT \+0\.060 vs \+0\.058", exp) is not None)
check("natural control 0.222 [0.171, 0.276]", "C +0.222 [+0.171, +0.276]" in section("S2"))
check("C(CUT) 0.249", f(r"^  CUT +374 .*\+0\.249 \[", prim) is not None)
check("72.7% still visible", "(72.7%)" in section("UNITS"))
check("fade 0.389, 0.231, 0.134, 0.080",
      re.findall(r"opening \(1-64\) to \S+: C \+([\d.]+)", exp) == ["0.389", "0.231", "0.134", "0.080"])
check("by slide 1.00, 0.95, 0.83 and 0.97, 0.98, 0.94",
      re.findall(r"slide \d: stanzas ([\d.]+)", exp) == ["1.00", "0.95", "0.83"]
      and re.findall(r"fixed windows ([\d.]+) \[", exp) == ["0.97", "0.98", "0.94"])
check("stanza positions 0.230, 0.246, 0.528; all steps 0.463",
      all(f(p, exp) for p in (r"position +0: 0\.230", r"position +1: 0\.246", r"position +16\+: 0\.528", r"all steps: 0\.463")))
check("唱 43.5% / 11.2%", f(r"唱 .*CUT 43\.5% / 11\.2%", section("S8")) is not None)
check("leg A: 0.258 and 0.274 against 0.026", all(f(pt, prim) for pt in (
    r"^  CUT +65 +\+0\.258 +\+0\.026 ", r"^  FULL +128 +\+0\.274 +\+0\.026 ")))
check("twin closer to the recent half: 0.490 against 0.326", all(f(pt, sec) for pt, sec in (
    (r"^  FULL +600 .*\+0\.326 \[", relay), (r"^  FULL +600 .*\+0\.490 \[", section("S3").split("kept text K")[1]))))
check("D06 reference 0.081", "L1H0 moves the odds by 0.081" in exp)

# 4. claims in words
kept = {a: float(f(rf"^  {a} +\d+ .*\] +[-+][\d.]+ +(-?[\d.]+) +\[", prim).group(1)) for a in rows.values()}
check("'with 17 in view she loses close to half'", 0.40 <= 1 - kept["KEEP16"] <= 0.50)
check("'half as many would start to cost her': the interval for true minus FULL excludes 0",
      float(f(r"^  KEEP32 +\d+ .*\[[-+][\d.]+, ([-+][\d.]+)\]$", prim).group(1)) < 0)
check("'the rest is a real loss': same for the dropped text",
      float(f(r"^  CUT +\d+ .*\[[-+][\d.]+, ([-+][\d.]+)\]$", relay).group(1)) < 0)
check("fixed windows reach the same verdict", f(r"^  fixed windows.* SUPPORTED$", section("S5")) is not None)
check("the five groups named under 'what comes back' are all in S8's top ten",
      all(x in section("S8") for x in ("女娘童姊妹", "唱歌說聞叫喊呼", "夢願夜思睡", "知得記道想識", "字名記句寫")))
print("VERIFY: " + ("all numbers and claims hold" if not fail else f"{fail} FAILURES"))
sys.exit(1 if fail else 0)
