"""Step 8 for D51: every number in the brief must be printed, as the same token, in output.txt; table cells and headline numbers must
sit on the right line; claims made in words must hold.

    nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python verify.py | tee verify.txt
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BRIEF = os.path.expanduser("~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Briefs/D51 - line end sound geometry.md")
out = open(os.path.join(HERE, "output.txt"), encoding="utf8").read()
raw = open(BRIEF, encoding="utf8").read()
head, body = raw.split("---\n", 2)[1:]
said = re.sub(r"\s+", " ", body)
fail = 0


def check(what, ok):
    global fail
    fail += not ok
    print(("PASS  " if ok else "FAIL  ") + what)


# 1. every number is a token of output.txt
NUM = re.compile(r"[-+]?\d+(?:\.\d+)?")
names = re.compile(r"20261225-wave7-D51|D\d\d\b|option B")
split = lambda t: re.sub(r"(?<=\d)(?:\.\.|-)(?=\d)", " ", t)  # noqa: E731    5100001..5110000, 0.93-1.09
have = set(NUM.findall(split(out)))
bare = {x.lstrip("+-") for x in have}
seen, missing = [], []
cross = open(os.path.join(HERE, "crosscheck.txt"), encoding="utf8").read()
for tok in NUM.findall(split(names.sub(" ", body))):
    if tok not in seen:
        seen.append(tok)
        if tok not in have and (tok[0] in "+-" or tok not in bare):
            missing.append(tok)
fail += len(missing)
print(f"{len(seen)} distinct numbers in the brief; missing from output.txt: {', '.join(missing) or 'none'}")
print("not checked (names): " + ", ".join(sorted(set(names.findall(body)))))


def part(a, b):
    return out.split(a, 1)[1].split(b, 1)[0]


def f(pattern, text):
    return re.search(pattern, text, re.S) is not None


def both(phrase, ok):
    check(("" if phrase in said else "NOT IN THE BRIEF: ") + phrase, phrase in said and ok)


# 2. the table of 23 pockets, cell by cell
MAIN = part("THE 23 POCKETS", "bar A, by its parts")
SUM = part("bar A, by its parts", "BAR C")
cl, ro = MAIN.split("\nrows ")
P = re.compile(r"^\s+([a-e]\d) (.+?)\s+(\d+)\s+([\d.]+%)\s+([\d.]+%)\s+([\d.]+ \[[^\]]*\])\s+[\d.]+\s+[\d.]+\s+([\d.]+-[\d.]+) ", re.M)
C = {g[0]: g for g in P.findall(cl)}
R = {g[0]: g for g in P.findall(ro)}
rows = [x for x in body.split("## All 23 pockets")[1].splitlines() if x.startswith("| ") and not x.startswith("| pocket")]
check(f"the table has 23 rows, output.txt has {len(C)} and {len(R)}", len(rows) == len(C) == len(R) == 23)
for x, k in zip(rows, C):
    c = [y.strip().replace("`", "") for y in x.split("|")[1:-1]]
    check(f"   {c[0]}: {' | '.join(c[1:])}", c == [C[k][1], *C[k][2:7], R[k][5], R[k][6]])
both("the row count has 11345 and 128934 pairs", (R["b2"][2], R["b3"][2]) == ("11345", "128934"))

# 3. the right line of output.txt
ALL, BARC, X, V = part("ALL NEIGHBOURING", "THE 23 POCKETS"), part("BAR C", "CROSSED POCKETS"), part("CROSSED POCKETS", "PREREGISTERED VERDICT"), part("PREREGISTERED VERDICT", "S1 — ")
S1, S3, S4 = part("S1 — ", "S2 — "), part("S3 — ", "S4 — "), part("S4 — ", "S5 — ")
S5, S6, S7, S8 = part("S5 — ", "S6 — "), part("S6 — ", "S7 — "), part("S7 — ", "S8 — "), part("S8 — ", "EXAMPLES")
E1, E2, E3, E4 = part("E1. ", "E2. "), part("E2. ", "E3. "), part("E3. ", "E4. "), part("E4. ", "E5. ")
E5, E6, E7 = part("E5. ", "E6. "), part("E6. ", "E7. "), out.split("E7. ")[1]
tilt = {k: v[5].split(" ")[0] for k, v in C.items()}
both("6.2% of neighbouring line-ends, 5.8% by chance (D15)", "D15's 400 poems: 6.2% rhyme, 5.8% by chance" in E7)
both("In 23 pockets the strongest lean is 1.22 times chance, and 1.5 times can be ruled out in every one of them", "tilts run from 1.00 to 1.22" in SUM and "excluded by the simultaneous interval: 46 of 46" in V)
both("She leans most right after a rhyme, as I had predicted", "the five highest tilts: b2 after a rhyme (classes) 1.22; b2 after a rhyme (rows) 1.21" in SUM
     and "**The pocket I expect to lean most is b2, after a rhyme**" in open(os.path.join(HERE, "PREREG-as-registered.md"), encoding="utf8").read())
both("over all lines, when I put another word at the end of the line above, the words that rhyme with it become only 1.004 times as likely", f(r"all neighbouring lines +4000 +1\.004 ", S1))
both("10000 new poems, seeds 5100001..5110000, temp 0.85, plus D42's 20000", f(r"FRESH: seeds 5100001\.\.5110000; REUSED: D42's stock poems", out) and "D42's sets have 20000 poems each: OK" in out and "FRESH: 10000 poems" in out)
both("**Preregistered verdict: REFUTED.**", "PREREGISTERED VERDICT: REFUTED" in V)
p_ = {(k, g.group(1)): (g.group(2), g.group(3)) for k, txt in (("classes", cl), ("rows", ro)) for g in re.finditer(r"^\s+([a-e]\d) .*?[+-][\d.]+\s+([\d.]+)\s+([\d.]+)$", txt, re.M)}
check(f"   p values read for {len(p_)} lines", len(p_) == 46)
alone = sorted((float(a), k) for k, (a, b) in p_.items() if float(a) <= 0.05)
both("Several pockets would also beat the shuffled sheets if each were the only one I had looked at, the open tail most clearly (p 0.0115)", len({k[1] for _, k in alone}) > 3 and alone[0] == (0.0115, ("classes", "d4")))
both("With 46 looks, 23 pockets and two counts, none does. The open tail then has p 0.0735", min((float(b), k) for k, (a, b) in p_.items()) == (0.0735, ("classes", "d4")))
both("had it passed, the verdict would be PARTIALLY SUPPORTED, for a tilt of 1.10", tilt["d4"] == "1.10" and "d4 classes" in SUM.split("(ii)")[0]
     and "**PARTIALLY SUPPORTED**: none does, but at least one passes A" in open(os.path.join(HERE, "PREREG-as-registered.md"), encoding="utf8").read())
both("To count, a pocket's whole interval had to lie above chance, and it had to beat *shuffled sheets*", "(ii) beats the shuffled rows: none" in SUM and "bar A, above chance: none" in SUM)
n1 = len(re.search(r"\(i\) interval above 1: (.*)", SUM).group(1).split(", "))
both("Most intervals do lie a little above chance", n1 > 23)
both("The bar for a habit was a tilt of 1.5, 2.9 more rhymes in 100 pairs", "1.5 times chance would be 2.9 more rhymes in 100 pairs" in E7)
both("The highest interval ends at 1.39", "highest upper end of an interval 1.39 (b2 classes)" in SUM)
both("6.27% rhyme, 5.74% by chance, a tilt of 1.09 [1.08, 1.11]", f(r"classes  all 30,000 +238701 pairs  6\.27% rhyme  5\.74% by chance  tilt 1\.09 \[1\.08, 1\.11\]", ALL))
both("one surplus rhyme in every 24 poems", "one in every 24 poems" in E3)
both("Only 1.7% of the shuffled sheets reach it", f(r"classes  all neighbouring lines +as written [^\n]*as high as hers in 1\.7%", E1))
both("The pairs 的了, 了得, 來在, 嗎呀 and 你裏 give 1038 of the 1255 surplus rhymes, and without them the tilt is 1.02",
     f(r"all neighbouring lines, classes:\n +surplus \+1255 [^\n]*Most over chance: 的了 [^;]*; 了得 [^;]*; 來在 [^;]*; 嗎呀 [^;]*; 你裏 .*?make \+1038; without them the tilt is 1\.02", S3))
both("Without the sentence particles it is 1.04, which 17.4% of the shuffled sheets reach", f(r"classes  all neighbouring lines +without particles [^\n]*tilt 1\.04 [^\n]*as high as hers in 17\.4%", E1))
both("flat, 1.08, 1.10, 1.08 and 1.09 from the first two lines to the later ones", [tilt[k] for k in ("a1", "a2", "a3", "a4")] == ["1.08", "1.10", "1.08", "1.09"])
both("where a couplet would chime, have 1.04", tilt["a5"] == "1.04")
both("**After a repeated end:** 1.15.", tilt["b1"] == "1.15")
both("the same character comes a third time in 34.2% of cases, 5.0% by chance", f(r"b1 after a repeated end +\d+ +34\.2% +5\.0%", S8))
both("the top, 1.22 [1.08, 1.39] by class and 1.21 [1.14, 1.29] by row", C["b2"][5] == "1.22 [1.08, 1.39]" and R["b2"][5] == "1.21 [1.14, 1.29]")
both("nearly as often as the next one does, 6.19% against 6.47% (chance 5.28%)", "chance 5.28%, line-ends three or more lines away in the same poem 6.19%, the next line 6.47%" in E3)
both("There 5.5% and 7.1% of the shuffled sheets lean as far", f(r"classes +b2 after a rhyme +as written [^\n]*as high as hers in 5\.5%", E1) and f(r"rows +b2 after a rhyme +as written [^\n]*as high as hers in 7\.1%", E1))
both("without them it is 1.17 by class and 1.11 by row", f(r"classes +b2 after a rhyme +without particles [^\n]*tilt 1\.17 ", E1) and f(r"rows +b2 after a rhyme +without particles [^\n]*tilt 1\.11 ", E1))
both("I had guessed that the sentence particles make most of this lean", "lose most of its lean without the\n  particles" in open(os.path.join(HERE, "PREREG-as-registered.md"), encoding="utf8").read())
both("By row the next line keeps a small edge, 1.10 [1.04, 1.16]", f(r"\n +rows:.*ratio 1\.10 \[1\.04, 1\.16\]", E3))
both("1.03, 1.10, 1.06, 1.07 and 1.09 for 2, 3, 4, 5-6 and 7+ lines", [tilt[k] for k in ("c2", "c3", "c4", "c5", "c7")] == ["1.03", "1.10", "1.06", "1.07", "1.09"])
both("1.10, 1.07 and 1.08 in first, middle and final stanzas, 1.10 in the open tail", [tilt[k] for k in ("d1", "d2", "d3", "d4")] == ["1.10", "1.07", "1.08", "1.10"])
both("every second line 1.06, couplets 1.02, stanza end to stanza end 1.03", [tilt[k] for k in ("e1", "e4", "e5")] == ["1.06", "1.02", "1.03"])
both("of 156 crossings, one looked like a habit on D42's poems, stanzas of 4 lines after a rhyme, 1.66 on 609 pairs. On the new poems it had 1.05 on 311",
     "156 crossings with at least 200 pairs" in X and "above 1): 1\n" in X and f(r"4 lines, after a rhyme +classes +609 1\.66 \[[^\]]*\] +311 1\.05 ", X) and "confirmed: 0" in X)
both("The two misses are by row: couplets and, of all places, after a rhyme", [(k, i) for k, *x in re.findall(r"^([a-e]\d) .*? ([\d.]+)  [\d.]+  [\d.]+ +[\d.]+ +([\d.]+)  [\d.]+  [\d.]+ +[\d.]+$", S6, re.M) for i in (0, 1) if float(x[i]) < 0.8] == [("b2", 1), ("e4", 1)])
both("at least 80% of the time, in 44 of the 46 lines of the table", "at least 80% of the time: 2% planted in 44 of 46 lines, 5% planted in 46 of 46" in S6)
both("become 1.004 times as likely by class, 1.005 by row; shuffled sheets give 0.992 to 1.007", f(r"all neighbouring lines +4000 +1\.004 +0\.992-1\.007 +[\d.]+ +1\.005 ", S1))
asked = re.findall(r"^([a-e]\d) ", S1, re.M)
both("None of the 21 pockets it can ask shows a pull, they run from 1.001 to 1.010", len(asked) == 21 and set(C) - set(asked) == {"b2", "b3"} and "correction for all pockets and both counts): none" in S1 and "boosts run from 1.001 to 1.010" in S1)
both("The replacement itself becomes 2.82 times as likely", f(r"all neighbouring lines +4000 [^\n]* 2\.82\n", S1))
both("1.08 for all lines, 1.28 after a rhyme", f(r"all neighbouring lines +166467 +[\d.]+% +[\d.]+% 1\.08 ", S4) and f(r"b2 after a rhyme +6459 +[\d.]+% +[\d.]+% 1\.28 ", S4))
soft, near = S5.split("near rhymes count")
both("With commas ending lines, as in D42 and D48: 1.09, after a rhyme 1.22", f(r"all neighbouring lines +273239 +[\d.]+% +[\d.]+% 1\.09 ", soft) and f(r"b2 after a rhyme +10665 +[\d.]+% +[\d.]+% 1\.22 ", soft))
both("With near rhymes counted: 1.03. D15's graded similarity, times 100: 2.50 against 1.79 by chance", f(r"all neighbouring lines +[\d.]+% +[\d.]+% +1\.03 \[[^\]]*\] +2\.50 +1\.79 ", near))
both("row 108 (-in: 音 君 心 ...) has 232 pairs against 147 by chance, 1.57. A shuffled sheet has a family that lean in 4.8% of cases", f(r"rows: [^\n]*leans most: 108, 232 pairs against 147, tilt 1\.57\. [^\n]*as lean as hers in 4\.8%", E2) and "row 108: 音君心" in E5)
both("(by class, with -en and -in as one family, 1.33 and 21.8%)", f(r"classes: [^\n]*leans most: 痕 en, [^\n]*tilt 1\.33\. [^\n]*as lean as hers in 21\.8%", E2))
both("(2.54%, next line 2.94%, chance 1.82%)", f(r"row 108: [^\n]*dealt out 1\.82%, next line 2\.94%, far lines of the same poem 2\.54%", E6))
r108 = E5.split("row 108:")[1].split("row 110:")[0]
both("one member makes the others only 1.018 times as likely", f(r"swap, all pairs of the row [^\n]*other 1\.018 \[1\.002, 1\.036\]", r108))
both("without pairs among 音 君 心 it is still 1.41", f(r"text, all other pairs of the row [^\n]*tilt 1\.41 ", r108))
both("(rows 0-95) 1.52 [1.49, 1.54] times as often as by chance, and at least 1.33 times in each of the 21 pockets I could ask", "with particles: 3.98% close in meaning, 2.62% by chance, tilt 1.52 [1.49, 1.54]" in E4 and "21 pockets, with particles: tilt 1.33 (" in E4)
both("In a swap on 2000 new places, words close in meaning become 1.056 [1.049, 1.065] times as likely, rhymes 1.002 [0.999, 1.006], the word itself 2.933",
     all(x in E4 for x in ("odds of characters close to it in meaning: 1.056 [1.049, 1.065]", "odds of rhymes of the replacement, classes: 1.002 [0.999, 1.006]", "odds of the replacement itself: 2.933", "swap, 2000 new places")))
both("agrees on everything it recounts", "crosscheck: 716 numbers compared, all agree" in cross and "DIFFER" not in cross)
both("one small rhyme family (-in) does lean 1.57 times", "leans most: 108, 232 pairs against 147, tilt 1.57" in E2)
both("3 of 32 neighbouring line-ends rhyme (by row 4)", "all: neighbours 32, rhyming 3 by classes (9%), 4 by rows (12%)" in S7)
both("The report says hume's poem was in her training data: 2 of its 10 pairs rhyme", f(r"hume: 12 lines, [^\n]*neighbours that rhyme 2 \(classes\) 3 \(rows\) of 10", S7)
     and "== hume | lines 527-538, Dec 18 14:21; the report says it was in the model's training data" in open(os.path.join(os.path.dirname(HERE), "20261224-wave2-D12", "natural.txt"), encoding="utf8").read())
both("One poem rhymes all its even lines (時 絲 詩 時, 3 of 3 pairs)", f(r"darwin: 8 lines, ends 衣時雨絲髮詩衣時; [^\n]*every second line that rhyme 3 \(classes\) 3 \(rows\) of 3", S7))
both("Is the 1.018 [1.002, 1.036] of the -in row real", "1.018 [1.002, 1.036]" in r108)
both("in 95% of 2000 shuffled sheets", "shuffled = tilt in 95% of 2000 shuffles" in MAIN)

# 4. housekeeping
check("D15's and D28's counts and D15's swap: gates G3 all OK", out.count("G3 ") == 7 and "FAILED" not in out and "BLOCKED" not in out)
check("weights unchanged, checked at start, end and after every added part", out.count("7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90: OK") == 1 and len(re.findall(r"G1 weights sha256 unchanged[^\n]*: OK", out)) == 5)
check("the preregistered part of output.txt is the first run's, line for line", out.startswith(open(os.path.join(HERE, "output-first-run.txt"), encoding="utf8").read()))
check("frontmatter: run folder exists, id D51, runner-opus", "brief_id: D51" in head and "runner-opus" in head and os.path.isdir(re.search(r"run: om:(\S+)", head).group(1)))
print("VERIFY: " + ("all numbers and claims hold" if not fail else f"{fail} FAILURES"))
sys.exit(1 if fail else 0)
