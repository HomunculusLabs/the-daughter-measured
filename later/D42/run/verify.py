"""Step 8 for D42: every number in the brief must be printed, as the same token, in output.txt; table cells and headline
numbers must sit on the right line; claims made in words must hold.

    nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python verify.py | tee verify.txt
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BRIEF = os.path.expanduser("~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Briefs/D42 - does she have rhetoric.md")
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
names = re.compile(r"20261224-wave5-D42|D\d\d\b|crosscheck2|option B|\bline [1-4]\b")
split = lambda t: re.sub(r"(?<=\d)(?:\.\.|-)(?=\d)", " ", t)  # noqa: E731    4200001..4210000
have = set(NUM.findall(split(out)))
bare = {x.lstrip("+-") for x in have}
seen = []
for tok in NUM.findall(split(names.sub(" ", body))):
    if tok not in seen:
        seen.append(tok)
        if tok not in have and (tok[0] in "+-" or tok not in bare):
            fail += 1
            print(f"FAIL  {tok} is not in output.txt")
print(f"{len(seen)} distinct numbers in the brief, {fail} missing from output.txt")
print("not checked (names): " + ", ".join(sorted(set(names.findall(body)))))


# 2. the right line of output.txt
def part(a, b):
    return out.split(a, 1)[1].split(b, 1)[0]


MAIN, OFF = part("THE FOUR DEVICES", "WHERE IT COMES FROM"), part("WHERE IT COMES FROM", "S1 — MORE")
S1, S2, S3 = part("S1 — MORE", "S2 — MORE"), part("S2 — MORE", "S3 — MORE"), part("S3 — MORE", "S4 — MORE")
S4, S5, S6 = part("S4 — MORE", "S5 — WHOLE"), part("S5 — WHOLE", "S6 — OTHER"), part("S6 — OTHER", "S7 — THE")
S7, EX = part("S7 — THE", "EXAMPLES"), part("EXAMPLES", "END\n")
E1, E2, E3, E4 = part("E1. ", "E2. "), part("E2. ", "E3. "), part("E3. ", "E4. "), part("E4. ", "E5. ")
E5, E6, E7, E8 = part("E5. ", "E6. "), part("E6. ", "E7. "), part("E7. ", "G1 "), part("E8. ", "G1 ")
E4on, E4off = E4.split("without the pointer: ")
E8on, E8off = E8.split(" without the pointer: ")


def f(pattern, text):
    return re.search(pattern, text, re.S) is not None


def both(phrase, ok):
    check(("" if phrase in said else "NOT IN THE BRIEF: ") + phrase, phrase in said and ok)


def cells(label, n=0):
    rows = [x for x in body.splitlines() if x.startswith("| " + label)]
    return [c.replace("*", "").strip() for c in rows[n].split("|")[2:-1]]


lead = {"neighbouring stanzas open alike": r"\(a\) neighbouring stanzas open alike", "neighbouring lines equally long": r"\(b\) neighbouring lines equally long",
        "a question is answered": r"\(c\) a question is answered", "the ten commonest openers": r"\(d\) ten refrain words, share of stanza openings"}
echo = {"neighbouring stanzas open alike": r"control ratio (\S+ \[[^\]]*\])", "neighbouring lines equally long": r"without a shared character[^\n]*?times (\S+ \[[^\]]*\])",
        "a question is answered": r"taken up [^\]]*\], ratio (\S+ \[[^\]]*\])", "the ten commonest openers": r"of the other lines, ratio (\S+ \[[^\]]*\])"}
for lab, p in lead.items():
    r = re.search(p + r" +([\d.]+%) \[[^\]]*\] +([\d.]+%) +(\S+ \[[^\]]*\]) +(\S+) ", MAIN)
    c = cells(lab)
    check(f"main table, {lab}: {c[0]} | {c[1].split(' ')[0]} | {c[2]}", (c[0], c[1].split(" ")[0], c[2]) == r.groups()[:3])
    e = re.search(echo[lab], MAIN).group(1)
    check(f"   echo: {e}", c[3].startswith(e))
    z = re.search(p + r" +([\d.]+%) \[[^\]]*\] +([\d.]+%) +(\S+ \[[^\]]*\]) +(\S+) ", OFF)
    k = re.search(p + r" +(\d\.\d\d \[[^\]]*\])   ", OFF.split("kept without the pointer")[1]).group(1)
    c = cells(lab, 1)
    check(f"second table, {lab}: {' | '.join(c)}", c == [r.group(4), z.group(4), k])

both("10000 new poems, seeds 4200001..4210000, temp 0.85", "10000 poems per set, seeds 4200001..4210000, prompt ~, 80 characters, temperature 0.85" in out)
both("it reaches 1.5 times shuffled and 1.2 times echo", "bars: 1.5 times the null, 1.2 times the echo control, whole 95% interval" in out)
both("**Preregistered verdict: PARTIALLY SUPPORTED**, 1 of 4.", "PREREGISTERED VERDICT: PARTIALLY SUPPORTED" in MAIN and "both: 1 of 4" in MAIN)
both("The verdict is the same if only 。 and ， end a line", f(r"only 。 and ， end a line.*?the rules would say PARTIALLY SUPPORTED", S6))
both("again on 10000 further poems", f(r"with the pointer: [^\n]*the rules would say PARTIALLY SUPPORTED", E5) and "10000 poems each, seeds 4210001..4220000" in E4)
both("5.5% of poems have three stanzas in a row that open alike, shuffled 2.0%", "in 5.5% of poems; shuffled 2.0%" in S1)
both("我 makes 41.3% of the pairs, but it is common anyway: 1.34 times its own chance, against 8.33 for 知", f(r"我 +1763 +41\.3% +1\.34\n", S1) and f(r"知 +131 +3\.1% +8\.33\n", S1))
both("6.1% of neighbouring lines are the same line twice", "the same line twice (6.1%)" in S2)
both("Without those, equal length is 1.14 times shuffled", f(r"\(b\) neighbouring lines[^\n]*\n +exact repeats out +\S+ \[[^\]]*\] +\S+ +1\.14 \[", MAIN))
both("In the 48 lines by the agents that OpenAI has printed, 23 of 35 neighbours are equally long, 3.99 times shuffled", "all: 48 lines; neighbours equally long 23 of 35" in S7 and "times 3.99" in E7)
both("Statements are taken up like that more often, 33.9% of the time", "matched statements taken up 33.9%" in MAIN)
both("She asks 5289 times, in 30.7% of poems", "5289 questions" in S3 and "30.7% of poems ask at least once" in S3)
both("another one follows: 19.4%, against 3.1% after a statement (8.0% against 4.0% without the pointer)", f(r"next line is another question: 19\.4% \[[^\]]*\], matched statements 3\.1%", S3)
     and f(r"next line is another question: 8\.0% \[[^\]]*\], matched statements 4\.0%", E2.split(" OFF\n")[1]))
both("I had expected none to pass", all(x in open(os.path.join(HERE, "PREREG-as-registered.md"), encoding="utf8").read() for x in ("Control ratio about 1.1: misses bar 2", "misses bar 1", "Control ratio about 0.9: misses bar 2", "misses both")))
both("it is 85.9% after questions and 95.9% after statements", f(r"plain rule[^\n]*: 85\.9% \[[^\]]*\], matched statements 95\.9%", S3))
both("the next line says 我 46.9% of the time, against 40.9% after such statements", f(r"next line says 我: 46\.9% \[[^\]]*\], matched statements 40\.9%", S3))
both("我 (8565 of 46370 stanzas, 18.5%)", f(r"我 +8565 +18\.5%", S4) and "46370 stanza openings" in S4)
for ch, n in re.findall(r"(\S) (\d{3,4})(?=,| and|\. But)", said.split("**Refrain words.**")[1].split("But 我")[0].strip() + " But"):
    check(f"   {ch} {n}", f(rf"\n   {ch} +{n} ", S4))
both("But 我 opens 31.1% of the other lines", f(r"我 +8565 [^\n]* 31\.1%", S4))
both("月, 聲 and 知, at 2.32, 2.39 and 2.87 times their share of other line openings", all(f(rf"\n   {c} [^\n]* {v}\n", S4) for c, v in (("月", "2.32"), ("聲", "2.39"), ("知", "2.87"))))
both("17.3% of poems against 7.0% shuffled, and without the pointer 9.1% against 8.9%", f(r"ON: 17\.3% \[[^\]]*\] of poems have one; stanzas re-dealt across poems 7\.0%.*OFF: 9\.1% \[[^\]]*\] of poems have one; stanzas re-dealt across poems 8\.9%", S5))
both("its 8.7% with the pointer off is what chance gives (8.9% on its own poems)", f(r"pointer off: 8\.7% \[[^\]]*\] of poems have one; stanzas re-dealt across poems 8\.9%", E6))
both("The commonest case is 我愛你 turning up twice", f(r"pointer off: [^\n]*\n +lines that return most, in poems: 我愛你", E6) and f(r"OFF: [^\n]*\n +lines that return most, in poems: 我愛你", S5))
both("That leaves 0.15 [0.15, 0.16] of the surplus", "kept 0.15 [0.15, 0.16]" in E1)
both("(budget 0.135), but 24.7% of it goes to the opening of the stanza before and 27.0% to older openings", "copy budget at that step 0.135" in E1 and "opening of the stanza before: 24.7%" in E1 and "openings of earlier stanzas: 27.0%" in E1)
both("20.0% of stanzas open on one, 9.0% of other lines", f(r"opens on an image character 20\.0% \[[^\]]*\], other lines 9\.0%", E4on))
row = re.findall(r"([\d.]+%) \[", next(x for x in E4on.splitlines() if "stanzas of 4+ complete lines" in x))
check("third table, images: " + " | ".join(cells("images")), cells("images") == row[:4])
check("third table, persons: " + " | ".join(cells("persons")), cells("persons") == row[4:])
both("2.85 to 1 from line 1 to line 2, and 1.59 to 1 further down", f(r"ratio 2\.85 \[.*ratio 1\.59 \[", E4on))
both("it is 1.78 [1.66, 1.94]", "first over later 1.78 [1.66, 1.94]" in E4on and "LEAD HOLDS" in E4on)
both("it is 2.29 to 1, which would miss that bar", "without first stanzas 2.29 [" in E4on and 2.29 < 1.5 * 1.59)
both("nobody's name still open stanzas 2.12 times as often as other lines", f(r"images, nobody's name: 9\.9% \[[^\]]*\], 4\.7% \[[^\]]*\], 2\.12 \[", E8on))
both("10.5% of first lines are nothing but a name, against 4.4% of other lines: 月兒, 聲, 知音, 月, 衣.", f(r"nothing but a name: 10\.5% \[[^\]]*\] of first lines, 4\.4% \[[^\]]*\] of other lines[^\n]*first line: 月兒 \d+  聲 \d+  知音 \d+  月 \d+  衣 ", E8on))
both("2.59 times for images (2.21 with it) and 3.59 for names (2.37 with it)", f(r"times 2\.21 \[", E4on) and f(r"times 2\.59 \[", E4off) and f(r"other lines, times 2\.37 \[", E8on) and f(r"other lines, times 3\.59 \[", E8off))
both("(4200004): 誰也問我。 ~不在， 幾年後花落。", "not answered, seed 4200004: 誰也問我。 ~不在， 幾年後花落。" in EX and EX.index("not answered, seed 4200004") == EX.index("not answered, seed"))
both("4 times in 10000 poems: 你也愛我嗎？我也愛你。", "swapped: 你也愛我嗎？我也愛你。 4 " in E3)
both("the ratios are 1.005, 1.003 and 0.986", "(a) 1.005, (b) 1.003, (c) 0.986" in out)
off4 = re.findall(r"([\d.]+%) \[", next(x for x in E4off.splitlines() if "stanzas of 4+ complete lines" in x))
both("with the pointer off, 14.1% of their characters are images, against 5.0% in fourth lines", (off4[0], off4[3]) == ("14.1%", "5.0%"))
both("without the pointer it grows (54.9% against 44.7%)", f(r"next line says 我: 54\.9% \[[^\]]*\], matched statements 44\.7%", E2.split(" OFF\n")[1]))

# 3. claims in words
both("open on an image or a name about twice as often as her other lines do", True)
check("   images 2.21, names 2.06, both 2.31", all(x in E8on or x in E4on for x in ("2.21 [", "2.06 [", "2.31 [")))
both("what little she copies there mostly repeats earlier openings", 24.7 + 27.0 > 50)
both("numbers from D01, D15 and D38 come back exactly", out.count("G3 ") == 4 and "FAILED" not in out and "BLOCKED" not in out)
for name in ("crosscheck", "crosscheck2"):
    t = open(os.path.join(HERE, name + ".txt"), encoding="utf8").read()
    check(f"{name}.txt: all agree", f"{name}: all agree" in t and "DIFFER" not in t)
check("weights unchanged, checked after every part", out.count("7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90: OK") == 1 and len(re.findall(r"G1 weights sha256 unchanged[^\n]*: OK", out)) == 3)
first = open(os.path.join(HERE, "output-first-run.txt"), encoding="utf8").read()
check("the preregistered part of output.txt is the first run's, line for line", out.startswith(first))
check("frontmatter: run folder exists, id D42", "brief_id: D42" in head and os.path.isdir(re.search(r"run: om:(\S+)", head).group(1)))
print("VERIFY: " + ("all numbers and claims hold" if not fail else f"{fail} FAILURES"))
sys.exit(1 if fail else 0)
