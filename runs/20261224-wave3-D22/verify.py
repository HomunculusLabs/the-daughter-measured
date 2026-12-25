"""Step 8 for D22. Three checks, all against output.txt:
1. every number in the brief stands there as the same token;
2. every cell of the table sits in the right row and column;
3. every quoted claim stands in the brief as written here, and its numbers on the right line.

  ~/Projects/daughter-eim1/.venv/bin/python verify.py | tee verify.txt
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BRIEF = os.path.expanduser(
    "~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Briefs/"
    "D22 - terminator copy targets.md")
out = open(os.path.join(HERE, "output.txt"), encoding="utf8").read()
body = open(BRIEF, encoding="utf8").read().split("---\n", 2)[2]          # skip the frontmatter
flat = re.sub(r"\s+", " ", body)
first, second = out.split("EXPLORATORY — added after", 1)
fail = 0


def check(what, ok):
    global fail
    fail += not ok
    print(("PASS  " if ok else "FAIL  ") + what)


# 1. numbers as tokens
NUM = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?%?")
names = re.compile(r"\bD\d\d\b|\bL\d n\d+\b|20261224-wave3-D22")
split = lambda t: re.sub(r"(?<=\d)-(?=\d)", " - ", t).replace("..", " .. ")  # noqa: E731     ranges: 0-5%, 20..79
have = {x.rstrip(",") for x in NUM.findall(split(out))}
found = [x.rstrip(",") for x in NUM.findall(split(names.sub(" ", body)))]
missing = sorted({x for x in found if x not in have})
check(f"{len(found)} numbers in the brief, {len(set(found))} distinct, missing from output.txt: {missing or 'none'}", not missing)
print("      not checked (names): " + ", ".join(sorted(set(names.findall(body)))))

# 2. the table
rows = [[c.replace("*", "").replace("`", "").strip() for c in x.split("|")[1:-1]] for x in body.splitlines() if x.startswith("|")][2:]
for side, c in ((0, "。"), (4, "~")):
    tab = first.split(f"WHAT THE POINTER HOLDS ON {c} STEPS")[1].split("mean budget")[0]
    for r in rows:
        name = {"all words": "words", "。 and ~ together": "all 。 and ~"}.get(r[side], r[side])
        got = re.search(rf"\n  {re.escape(name)} +\d+ +([\d.]+) +([\d.]+)", tab)
        check(f"table, {c} steps, {r[side]}: {r[side + 1]} / {r[side + 2]}", bool(got) and got.groups() == (r[side + 1], r[side + 2]))

# 3. claims: (words in the brief, pattern in output.txt, part of output.txt)
E = re.escape
claims = [
    ("(n = 10839)", r"WHAT THE POINTER HOLDS ON 。 STEPS \(n = 10839\)", first),
    ("(n = 2879)", r"WHAT THE POINTER HOLDS ON ~ STEPS \(n = 2879\)", first),
    ("Verdict: **PARTIALLY SUPPORTED**", r"\n  verdict: PARTIALLY SUPPORTED\n", first),
    ("The bet holds for 。 and fails for `~`", r"。: A True, B True, C False -> holds\n  ~: A False, B False, C True -> does not hold", first),
    ("0.713 [0.703, 0.723] of steps (bar 0.50)", r"\(bar 0\.50\)\n  。 steps: 0\.713 \[0\.703, 0\.723\]", first),
    ("+0.341 [+0.325, +0.353] above the matched steps (bar 0.10)", r"\(bar: difference 0\.10.*\n  。 steps: .*difference \+0\.341 \[\+0\.325, \+0\.353\]", first),
    ("0.261 [0.239, 0.281], and +0.075 [+0.055, +0.094]", r"  ~ steps: 0\.261 \[0\.239, 0\.281\](?s:.*?)  ~ steps: 0\.261 against .*difference \+0\.075 \[\+0\.055, \+0\.094\]", first),
    ("by copy mass instead of top targets changes little (0.671 and 0.254)", r"  。: all steps .*by copy mass 0\.671(?s:.*?)  ~: all steps .*by copy mass 0\.254", first),
    ("The 。 wins 0.442 of those pairs, the `~` 0.744 (bar 0.55)", r"bar 0\.55(?s:.*?)  。 against a word: 0\.442(?s:.*?)  ~ against a word: 0\.744", first),
    ("Of the 0.289, 0.158 lies on words, 0.064 on `~` and 0.060 on line breaks, spaces and other marks",
     r"mean budget 0\.289 = on ~ 0\.064 \+ on 。 0\.007 \+ on other marks 0\.060 \+ on words 0\.158", first),
    ("`~` steps only, 93 of them", r"D01's OWN 93 ~ STEPS", first),
    ("90.4% of her `~` come right after a 。", r"~ steps standing on a 。: 90\.4% of the primary ones", first),
    ("(0.293 against 0.253)", r"  ~ steps, t = 0\.\.79: 0\.293 .* against 0\.253", first),
    ("the matched steps have more still: 0.398 against 0.345", r"  ~ steps, t = 0\.\.79.*\n     primary steps against their matched steps: 0\.345 against 0\.398", first),
    ("It is high because of where she stands", r"0\.345 against 0\.398.*\n     -> a matter of where she stands", first),
    ("The 0.713 for 。 only drops to 0.653", r"  。: terminators on top 0\.653", first),
    ("The 0.261 for `~` drops to 0.154, below its matched steps", r"  ~: terminators on top 0\.154(?s:.*?)matched steps 0\.185 -> she would end anyway 0\.154 -> she did end 0\.261", first),
    ("On 58.5% of `~` steps the pointer had lowered the odds of the `~` (for 。, 22.9%)",
     r"  。 steps: mean log ratio .*on 22\.9% of them(?s:.*?)  ~ steps: mean log ratio .*on 58\.5% of them", first),
    ("0.358 of the probability of her `~`, against 0.414 for 。 and 0.264 for words", r"  。 +0\.414 .*\n  ~ +0\.358 .*\n  words +0\.264 ", first),
    ("only 0.461 of the terminators on top follow", r"  。 steps: terminator \+ match (?s:.*?)of the terminators on top, matches: 0\.461", first),
    ("terminators are on top on 0.726 of 。 steps (matched 0.489)", r"new to the page \(n=4224.*on top 0\.726 .*against 0\.489", first),
    ("that word is on top 0.665 of the time, the 。 0.705: +0.040 [+0.014, +0.067], which my rule counts as special",
     r"    。: 0\.705 against 0\.665 for words, difference \+0\.040 \[\+0\.014, \+0\.067\] .*-> special", first),
    ("The `~` does worse than such words (0.264 against 0.414)", r"    ~: 0\.264 against 0\.414 for words", first),
    ("1000 fresh poems, seeds 30001..31000", r"1000 poems \(seeds 30001\.\.31000\)", first),
    ("1000 more poems (seeds 31001..32000)", r"1000 new poems \(seeds 31001\.\.32000\)", second),
    ("0.709 and 0.254, +0.355 and +0.062, 0.455 and 0.740",
     r"  。 steps .*A 0\.709 .*B \+0\.355 .*C 0\.455(?s:.*?)  ~ steps .*A 0\.254 .*B \+0\.062 .*C 0\.740", second),
    ("less than 5%, the 。 wins 0.077 of its pairs against a word; above 60% it wins 0.920",
     r"  。 against a word: everywhere .*\n .*: 0-5%: 0\.077 .*60-100%: 0\.920", second),
    ("comes out just under half", r"  。 against a word: everywhere 0\.455", second),
    ("0.575 and 0.483 of the variation in how hard the pointer asks for a 。, and 0.809 together",
     r"the character she stands on +explains 0\.575 .*\n  line length so far +explains 0\.483 (?s:.*?)character \+ both lengths +explains 0\.809", second),
    ("I had predicted at least 2 to 1 for the character", r"prediction \(at least 2 times\) failed", second),
    ("The pull grows up to the fourth character of a line, then levels off", r"1: -0\.36 .*2: \+0\.95 .*3: \+1\.28 .*4: \+1\.72 .*5: \+1\.67 .*6: \+1\.75", second),
    ("just finished 0.476 of the time, what opened an older line 0.130, and a `~` 0.229",
     r"  ~ steps \(n=2576\).*\n     a ~ that followed an earlier 。 +on top 0\.229 .*\n     the start of the line she has just finished +on top 0\.476 .*\n     the start of an older line +on top 0\.130", second),
    ("On average only 0.299 of what followed an earlier 。 is a `~`", r"  ~ steps \(n=2576\).*share of them that are ~ 0\.299", second),
    ("a `~` would be on top on 0.333 of these steps instead of 0.231", r"~ steps, position table taken out: a ~ on top 0\.333 .*as it is 0\.231", second),
    ("a `~` follows it 0.508 of the time, against 0.217 after any other 。", r"after 愛你。 .*a ~ follows 0\.508 .*\n  after any other 。 .*a ~ follows 0\.217", second),
    ("Most of the 愛 steps (0.633) come right after it", r"page ends in 愛你。 on 0\.633 of them", second),
    ("(mean budget 0.165)", r"budget 0\.165, top weight", second),
    ("says yes: -0.046 [-0.053, -0.040]", r"copy budget +writes ~ .*same place and same poem -0\.046 \[-0\.053, -0\.040\]", second),
    ("it is +0.013 [+0.007, +0.019]", r"  ~ steps \(n=1927 of 2854\): .*budget 0\.354 against 0\.341, \+0\.013 \[\+0\.007, \+0\.019\]", second),
    ("(4.5 characters in on average)", r"14\.7 characters since the last ~; the one after: 0\.331, 0\.336, 4\.5", second),
    ("gaps of +0.005 and -0.004", r"    。: 0\.375 against 0\.370, difference \+0\.005 .*\n    ~: 0\.181 against 0\.184, difference -0\.004", first),
    ("inside single poems (+0.201 [+0.163, +0.242])", r"  。 steps \(n=1478 of 10622\): .*\+0\.201 \[\+0\.163, \+0\.242\]", second),
    ("D01's and D09's numbers come back exactly", r"mean copy budget 0\.261; on ~ steps 0\.289 \(n=93\), on all other steps 0\.259 \(n=1827\)\.\n.*k <= 2 0\.208, a 。 0\.224, a ~ 0\.034; steps with a match 1032, match on top 0\.808", first),
    ("Weights unchanged", r"7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90: unchanged", second),
    ("63.4% after 愛你。 and 25.8% after other 。", r"after 愛你。 .*pointer off 63\.4%\n  after any other 。 .*pointer off 25\.8%", second),
    ("+2.65 and +2.76 nats over a word), yet a 。 follows 嗎 only 23% of the time", r"音 \+2\.76 .*嗎 \+2\.65 \(。 next 23%\)", second),
    ("no such link (+0.001)", r"  ~, standing on a 。 \(n=9041\): rank correlation \+0\.001 ", second),
    ("the more of the copy budget lies on one (rank correlation +0.766)", r"  。, standing on a word \(n=42353\): rank correlation \+0\.766 ", second),
    ("the lengths add +0.037", r"what the lengths add once the last two characters are known: \+0\.037", second),
]
for words, pattern, where in claims:
    check(words, words in flat and re.search(pattern, where) is not None)
cc = open(os.path.join(HERE, "crosscheck.txt"), encoding="utf8").read()
check("crosscheck.py: every recounted number agrees", "ALL OK" in cc and "FAIL" not in cc)
print("VERIFY: " + ("all numbers and claims hold" if not fail else f"{fail} FAILURES"))
sys.exit(bool(fail))
