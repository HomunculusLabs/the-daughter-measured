"""Step 8 for D12: every number in the brief must be printed, as the same token, in output.txt.

1. every number in the brief's body (frontmatter skipped) against output.txt
2. number + context: the phrase in output.txt each headline number comes from
3. statements in words that rest on a comparison
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BRIEF = os.path.expanduser(
    "~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Briefs/"
    "D12 - the unknown token.md")
out = open(os.path.join(HERE, "output.txt"), encoding="utf8").read()
body = open(BRIEF, encoding="utf8").read().split("---\n", 2)[2]
fail = 0

names = re.compile(r"\b20261224-wave2-D12\b|\bD\d\d\b|\bL\dH\d\b|\bposition\.\d\b")
print("names skipped: " + ", ".join(sorted(set(names.findall(body)))))
NUM = re.compile(r"(?<![\w.,])[-+]?\d[\d,]*(?:\.\d+)?%?")


def tokens(t):
    t = names.sub(" ", t).replace("−", "-")
    t = re.sub(r"(?<=\d)-(?=\d)", " - ", t)                              # ranges such as 0-95
    t = re.sub(r"(?<=\d)\.\.(?=\d)", " .. ", t)
    return [x.rstrip(",") for x in NUM.findall(t)]


have = set(tokens(out)) | {x.lstrip("+-") for x in tokens(out)}
seen = []
for x in tokens(body):
    if x in seen:
        continue
    seen.append(x)
    if x not in have:
        fail += 1
        print(f"FAIL  {x} is not in output.txt")
print(f"{len(seen)} distinct numbers in the brief, {len(seen) - fail} found in output.txt, {fail} missing")
print("numbers: " + " ".join(seen))

print("\nnumbers in their place")
PLACES = [
    ("verdict: SUPPORTED",), ("closest reading CHARACTER, runner-up BREAK: gap 0.1957 [95% 0.1721, 0.2210]",),
    ("to GENERIC (unweighted) 0.0975",), ("CHARs: median 0.2229",), ("mean P(＊) 0.0250 [95% 0.0210, 0.0294]",),
    ("rank of ＊ by mean probability: 7 of 384",), ("＊ written: 145 of 1920 characters = 0.0755",),
    ("poems with at least one: 22 of 24",), ("＊ was counted 1,864 times = 3.25% of the tokens",),
    ("`~` was counted 1,689 times",), ("share 0.53 [95% 0.40, 0.65]",), ("all texts: AUC 0.533, one-sided p 0.2797",),
    ("free: ＊ is 0.0681 of the characters",), ("poems with at least one 165 of 200",), ("END OF OUTPUT",),
    ("P(＊) right after ＊ 0.0897; right after a CHAR in the same slot 0.0404",), ("lowest 0.0980, 至",),
    ("neighbours, whole vector     (length 0.538, above 0.0%): 懷 0.25",),
    ("neighbours, whole vector     (length 0.419, above 0.0%): 地 0.40",),
    ("CHARs have 1 to 13",), ("above 0.3 for 8: ＊？␣！，⏎~。;",), ("0 of 20 sit farther from BREAK",),
    ("after ＊ and after an empty input 0.1123; after ＊ and after the CHAR most like it (行) 0.1098",),
    ("with an empty row 0.0114",), ("with her row 0.0848, empty row 0.0283",),
    ("rank correlation between the two over 1920 steps 0.916",), ("seeds 1-20, id 1 in: 4.295 (D06 baseline: 4.295); left out: 4.286",),
    ("count = 57,714 / 384 x exp(bias) - 1",), ("2.1 times its share of the training text",),
    ("＊ is her single likeliest next character at 76 of 1920 steps",), ("blocked: mean raw P(＊) 0.0228",),
    ("validity gate: AUC of (BREAK - CHARACTER) for 376 CHARs against 7 BREAK tokens 1.000",), ("(median CHAR 0.2664)",),
    ("sd across steps 0.623, above 0.3% (median 1.149)",), ("162.9 KB; the sampler page says 163 KB",),
    # the prompt table
    ("~我＊你   after the ＊:   你 0.24  ＊ 0.07  。 0.07",), ("~我愛你   same place:     你 0.79  。 0.05",),
    ("~我＊你   end of prompt:  的 0.27  。 0.12  ＊ 0.09",), ("~我愛你   same place:     。 0.70  的 0.04",),
    ("~今夜的＊   after the ＊:   。 0.37  ， 0.11  ＊ 0.10",), ("~今夜的月   same place:     。 0.29  亮 0.21  兒 0.09",),
    ("~＊   after the ＊:   ＊ 0.28  。 0.04  聲 0.02",), ("~我   same place:     的 0.15  也 0.13  來 0.08",),
]
for (p,) in PLACES:
    ok = p in out
    fail += not ok
    print(("PASS  " if ok else "FAIL  ") + p)


def grab(pattern):
    hit = re.search(pattern, out)
    if not hit:
        raise SystemExit(f"FAIL  pattern not found: {pattern}")
    return [float(x.rstrip("%")) for x in hit.groups()]


print("\nstatements in words")
d_char, d_break, d_none = grab(r"＊ +(\d\.\d+) +(\d\.\d+) +(\d\.\d+)\na CHAR")
gen, gmed, glow = grab(r"\(unweighted\) (0\.\d+);[\s\S]*?CHARs: median (0\.\d+), lowest (0\.\d+)")
star, wrong, none = [grab(p)[0] for p in (r"\n＊ +(\d\.\d{3}) +\d\.\d{3}\na wrong", r"mean of 375\) +(\d\.\d{3})", r"slot closed up +(\d\.\d{3})")]
emb, unemb = grab(r"embed: distance to the CHAR mean \d\.\d+, above (\d+\.\d)% [\s\S]*?unembed: distance to the CHAR mean \d\.\d+, above (\d+\.\d)%")
ratios = [grab(rf"\n{h} +\d\.\d+ +\d\.\d+ +(\d\.\d\d)")[0] for h in ("L0H0", "L0H1", "L1H0", "L1H1", "pointer")]
sd_above = grab(r"sd across steps \d\.\d+, above (\d\.\d)%")[0]
rho_star, rho_med = grab(r"other 383, over 1920 steps: ＊ (0\.\d+); CHARs median (0\.\d+)")
first_star, first_wo = grab(r"first character of a poem, raw odds: ＊ (0\.\d+)  我 (0\.\d+)")
e2 = {k: grab(rf"\n{k} +(\d\.\d+) +(\d\.\d+) +(\d\.\d+) +(\d\.\d+) +(-?\d\.\d+) +(\d\.\d+)")
      for k in ("＊ as it is", "its descriptor part only", r"an empty input \(all zeros\)", r"descriptor \+ random own vector \(20\)")}
now, given, blank, rnd = e2.values()
with_row, no_row = grab(r"with her row (0\.\d+), with an empty row (0\.\d+)")
for what, ok in (
        ("character is the closest reading, then break, then nothing", d_char < d_break < d_none),
        ("closer to the plain average than any single character", gen < glow < gmed),
        ("the plain average fits better than the context-weighted one", gen < d_char),
        ("a gap costs less than a wrong character, and that less than closing up", star < wrong < none),
        ("nearer the mean than every character, embed and unembed", emb == 0 and unemb == 0),
        ("no map at or beyond the 0.5 / 2 bars", all(0.5 < r < 2 for r in ratios)),
        ("L0H1 is the map furthest from 1", max(ratios, key=lambda r: abs(r - 1)) == ratios[1]),
        ("score moves less with context than nearly every character's", sd_above < 1),
        ("follows openness more than the median character does", rho_star > rho_med),
        ("＊ is the likeliest first character", first_star > first_wo),
        ("E2, as it is, equals T1's row", now[:3] == [d_char, d_break, d_none] and now[3] == gen),
        ("an empty input is read as a character too, and costs less than ＊", blank[0] < min(blank[1:3]) and blank[4] < now[4]),
        ("her own vector moves ＊ away from the breaks, to about where the empty input sits",
         now[1] > given[1] and abs(now[1] - blank[1]) < 0.02),
        ("her unembed row more than doubles P(＊)", with_row / no_row > 2),
        ("the bias alone would pass the 0.01 bar", no_row >= 0.01)):
    fail += not ok
    print(("PASS  " if ok else "FAIL  ") + what)
print("----")
print("VERIFY: all pass" if not fail else f"VERIFY: {fail} FAILURES, do not check off")
sys.exit(1 if fail else 0)
