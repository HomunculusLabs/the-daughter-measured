"""Verify brief D31 against output.txt (STATE.md step 8). Stdlib only.

1. every number in the brief's body must occur in output.txt as a whole token;
2. every claim is pinned to the output fragment it came from;
3. wording that rests on a comparison is recomputed from the printed numbers or from own_census.tsv;
4. crosscheck.txt, the registered prereg and the weights still say what the brief says.
"""
import csv
import hashlib
import os
import re
import sys

RUN = os.path.dirname(os.path.abspath(__file__))
BRIEF = os.path.expanduser("~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Briefs/"
                           "D31 - own moments census.md")
read = lambda n: open(os.path.join(RUN, n), encoding="utf8").read()
out, cross = read("output.txt"), read("crosscheck.txt")
body = open(BRIEF, encoding="utf8").read().split("---\n", 2)[2]
flat, nout = re.sub(r"\s+", " ", body), re.sub(r"[ \t]+", " ", out)
bad = 0


def check(ok, msg):
    global bad
    bad += not ok
    if not ok:
        print("FAIL ", msg)


# 1. tokens
text = re.sub(r"20261224-wave4-D31|\bD\d\d\b|\bL[01]\b", " ", body)
neurons = sorted(set(re.findall(r"\bn(\d+)\b", text)), key=int)
for n in neurons:
    check(re.search(rf"\bn{n}\b", out), f"neuron n{n} not in output.txt")
nums = sorted(set(re.findall(r"[+-]?\d+(?:\.\d+)?(?:e-\d+)?(?:/\d+)?%?", re.sub(r"\bn\d+\b", " ", text))))
for t in nums:
    check(re.search(rf"(?<!\d)(?<!\d\.){re.escape(t)}(?!\d)", out), f"token {t} not in output.txt")
print(f"tokens checked: {len(nums)} numbers, {len(neurons)} neuron ids")

# 2. (phrase in the brief, fragment in output.txt)
C = [
    ("480 new poems, seeds 3100001..3100480, in two sets of 240", "set A seeds 3100001..3100240, set B 3100241..3100480; 480 poems, 38400 positions; 480 different, 0 of them among D21's 240"),
    ("above 0.10 of its maximum on D21's poems", "own moments = positions where a neuron is above 0.10 x its maximum on seeds 101..340"),
    ("20 random directions per neuron", "stand-ins = 20 random directions per neuron, its length, its moments, its strengths"),
    ("Verdict: **SUPPORTED**", "FINAL VERDICT: SUPPORTED"),
    ("| D21's 240 poems | 60/187 (32.1%) | 9.4% | +22.7 |", "D21, 240 poems: narrow in their own moments, 187 broad readers: hers 60/187 (32.1%), stand-ins 9.4%, difference +22.7 points"),
    ("| set A | 58/187 (31.0%) | 9.2% | +21.8 [+15.7, +28.2] |", "set A, 240 poems: hers 58/187 (31.0%), stand-ins 9.2%, difference +21.8 points [+15.7, +28.2], p = 0.0001"),
    ("| set B | 57/187 (30.5%) | 8.8% | +21.7 [+15.7, +28.0] |", "set B, 240 poems: hers 57/187 (30.5%), stand-ins 8.8%, difference +21.7 points [+15.7, +28.0], p = 0.0001"),
    ("| both sets | 57/187 (30.5%) | 9.0% | +21.5 [+15.3, +27.8] |", "pooled, 480 poems: hers 57/187 (30.5%), stand-ins 9.0%, difference +21.5 points [+15.3, +27.8], p = 0.0001"),
    ("I had guessed 28% to 36%", "my guess for the pooled share, 28% to 36%: 30.5% -> True"),
    ("Of D21's 60, 56 are narrow again", "D21's narrow broad readers that are narrow again: 56/60 (93.3%)"),
    ("249/256 (97.3%) of all her neurons", "same narrow-or-not: 249/256 (97.3%) -> at least 90%? True"),
    ("26/187 (13.9%) put a larger share on their top character", "S1 above all 20 stand-ins: 26/187 (13.9%) of the broad readers (luck: 4.8%)"),
    ("| the neuron's own | 30.5% | 7.0% | 10.2% |", "its own direction 30.5% 7.0% 10.2%"),
    ("| another neuron's, same layer | 18.4% | not run | 1.8% |", "another neuron's direction 18.4% - 1.8%"),
    ("| random | 9.0% | 0.5% | 1.6% |", "a random direction 9.0% 0.5% 1.6%"),
    ("Of the 21.5 points, 9.4 come with her directions in general", "the gap to random directions, +21.5 points: +9.4 come with her directions in general, +12.0 with the neuron's own"),
    ("The other 12.0 [+5.9, +18.4] take the neuron's own direction (p = 0.0001)", "own against borrowed: hers 57/187 (30.5%), borrowed 18.4%, difference +12.0 points [+5.9, +18.4], p = 0.0001 -> fits its places"),
    ("eight rounds of borrowing, 13.9% to 23.5%", "one by one: 22.5%, 14.4%, 18.7%, 13.9%, 18.2%, 18.7%, 23.5%, 17.6%"),
    ("19 of the 187 are narrow with a word on top, 5.6 times", "own against borrowed: hers 19/187 (10.2%), borrowed 1.8%"),
    ("5.6 times the rate of borrowed directions", "on words her own directions are narrow 5.6 times as often as borrowed ones"),
    ("9.8% against 1.7% for random ones", "narrow on a character that is not punctuation, all 256: hers 25/256 (9.8%), stand-ins 1.7%"),
    ("The other 38 have punctuation on top, 35 of them 。", "what the 57 narrow broad readers push first: 。 35 我 4 你 4 的 3 ~ 3 年 3 了 3 見 2"),
    ("+3.7 points [-1.9, +9.5], which could be luck", "hers 38/187 (20.3%), borrowed 16.6%, difference +3.7 points [-1.9, +9.5], p = 0.1164; random 7.5%"),
    ("a neuron's own direction is narrow 7.0% of the time", "own direction, own moments minus random places: +23.5 points [+17.6, +29.9] -> places matter: True"),
    ("月 21%, 年 18%, 歲 18%", "4499 own moments: broad, S1 0.21, W90 19, M 0.0189; pushes 月 21% 年 18% 歲 18%"),
    ("by 3.26% of its value [3.01, 3.50]", "-3.26% of its value [-3.50%, -3.01%]"),
    ("(D18: 3.52%)", "D18 had -3.52% for n41 silenced on its 1,000 poems, here -3.26%"),
    ("no other layer-1 neuron moves 月 more", "(1) falls by 2.5% to 4.5% and no other moves it more? True"),
    ("12.7 月 per 240 poems in expectation, against 8.9 for n41", "L0 n40 12.7, L1 n41 8.9"),
    ("out of 332 she writes", "she writes 332 月 per 240 poems"),
    ("63.0% of its push goes there when it is fired everywhere (D21: 63%)", "。 63.0% of the push"),
    ("69.2% in its own moments", "(2) single on 。? True; 。 gets 69.2%"),
    ("None of its 20 random and 8 borrowed directions is narrow in those places", "10865 own moments: single, S1 0.69, W90 11, M 0.0128; pushes 。 69% ， 6% 的 4% ~ 3% 是 2% 也 2%; takes from 知 8% 我 7% 愛 7% 月 7%; narrow stand-ins 0/20, narrow borrowed 0/8"),
    ("D02 calls n87 context-dependent", "pooled: L1 n87 [context reader;"),
    ("94.4% of the 。 it adds fall on a line's first two characters", "share of the added 。 on the first two characters of a line: 94.4% -> at least half? True; the first two characters hold 81.3% of its own moments"),
    ("from 5.23% to 5.87%", "1 character into a line: odds of 。 5.23% without it, 5.87% with it"),
    ("after two from 25.23% to 25.78%", "2 characters into a line: odds of 。 25.23% without it, 25.78% with it"),
    ("字 gets 49% of its push", "pushes 字 49%"),
    ("just misses", "-> narrow on 字 again? False"),
    ("n57 on 裏", "-> narrow on 裏 again? True"),
    ("51.2% of a single push goes to its top character for hers, 46.3% for random ones", "average: hers 51.2%, borrowed 46.9%, random 46.3% -> hers and random within 3 points? False"),
    ("After averaging it is 34.8% against 26.0%", "(S1): hers 34.8%, borrowed 29.7%, random 26.0%"),
    ("a third of the push were enough: 48.7% against 26.4%", "D4 S1 bar 0.33, W90 bar 10: hers 91/187 (48.7%), stand-ins 26.4%"),
    ("two thirds: 24.6% against 4.5%", "D4 S1 bar 0.67, W90 bar 10: hers 46/187 (24.6%), stand-ins 4.5%"),
    ("42.2% against 13.9%", "D3 only the strongest quarter of its own moments: hers 79/187 (42.2%), stand-ins 13.9%"),
    ("30.5% and 30.6%, against 9.0% both times", "D1 maxima from the fresh poems: hers 57/187 (30.5%), stand-ins 9.0%"),
    ("30.5% and 30.6%, against 9.0% both times", "D02's): hers 55/180 (30.6%), stand-ins 9.0%"),
    ("between 29.4% and 32.6%", "her share 29.4% to 32.6%"),
    ("Ten neurons are too close to call, n99 among them", "in 5% to 95% 10, in at most 5% 124"),
    ("n99 among them", "L1 n99 44%"),
    ("For 9 of the 19 the word gets at least half of the push", "one character gets at least half of the push, and it is a word: own 9/187 (4.8%), borrowed 1.3%"),
    ("我 (L0 n15, L0 n19, L1 n4), 你 (L0 n56, L1 n30), 年 (L0 n23, L1 n90), 了 (L0 n62), 見 (L1 n51)",
     "the 9: L0 n15 我 52%, L0 n19 我 51%, L0 n23 年 76%, L0 n56 你 65%, L0 n62 了 63%, L1 n4 我 65%, L1 n30 你 53%, L1 n51 見 56%, L1 n90 年 63%"),
    ("24% of the borrowed directions are narrow on punctuation too", "in the own moments of the 38 that settle on punctuation, borrowed directions do the same 24% of the time"),
    ("7% are narrow with a word on top", "in those of the 19 that settle on a word, borrowed directions settle on one 7% of the time"),
    ("One of n41's 20 random directions pushes 月 harder", "its push on 月 ranks 2 among it and its 20 stand-ins"),
    ("+0.40 points at best, against +1.09", "月 年 歲 together +1.09 points, its stand-ins -0.48 to +0.40"),
    ("(largest difference 7.2e-18)", "largest difference 6.9e-18 for her own directions, 7.2e-18 for D21's 4 stand-ins"),
    ("D18's -3.11% for n41", "silenced, the average chance of 月 changes by -3.11% (D18: -3.11%)"),
    ("Weights unchanged", "weights unchanged: True"),
    ("(年 76%)", "-> single 年 76%"),
    ("(了 63%)", "-> single 了 63%"),
    ("L0 n40 adds more 月 than any other neuron", "expected characters per 240 poems: L0 n40 12.7"),
    ("most of its push goes to 。 (55%)", "-> single 。 55% 月 35%"),
    ("16.6% of the time, random ones 7.5%", "borrowed 16.6%, difference +3.7 points [-1.9, +9.5], p = 0.1164; random 7.5%"),
]
for phrase, frag in C:
    check(phrase in flat, f"phrase not in brief: {phrase}")
    check(re.sub(r"[ \t]+", " ", frag) in nout, f"fragment not in output.txt: {frag}")
print(f"claims pinned to an output line: {len(C)}")

# 3. comparisons, recounted
rows = list(csv.DictReader(open(os.path.join(RUN, "own_census.tsv"), encoding="utf8"), delimiter="\t", quoting=csv.QUOTE_NONE))
wide = [r for r in rows if r["read_class_D02"] == "broad"]
nar = [r for r in wide if r["own_class"] in ("single", "few")]
word = [r for r in nar if r["top_char"] not in "。~，？！⏎␣"]
n87 = next(r for r in rows if r["layer"] == "1" and r["neuron"] == "87")
d4 = re.findall(r"D4 S1 bar .*?difference \+[\d.]+ points \[\+[\d.]+, \+[\d.]+\], p = 0\.0001", out)
table = re.findall(r"^ +(\d|6 or more) +(\d+) +[\d.]+ +([\d.]+)% +([\d.]+)% +([\d.]+)% +([\d.]+)%$", out, re.M)
again = re.findall(r"n87, (\d) characters into the line: (\d+) positions, ([\d.]+)% of its own moments, 。 ([\d.]+)% -> ([\d.]+)%, ([\d.]+)% of", cross)
b_lines = re.findall(r"^   \((\d)\) .*?(True|False)", out.split("SECONDARY B")[1].split("SECONDARY C")[0], re.M)
D = [
    ("57 of 187 in own_census.tsv, 19 with a word on top, 9 of those single", (len(wide), len(nar), len(word), sum(r["own_class"] == "single" for r in word)) == (187, 57, 19, 9)),
    ("56 of D21's 60 again", sum(r["class_D21"] in ("single", "few") for r in nar) == 56 and sum(r["class_D21"] in ("single", "few") for r in wide) == 60),
    ("both bars pass in both sets", out.count("P1 at least 25%? True; P2 p < 0.01 and the whole interval above +10 points? True") == 3),
    ("all six predictions for n41 and n87 held", len(b_lines) == 6 and all(x[1] == "True" for x in b_lines)),
    ("a bit more than half is the neuron's own", 0.5 < 12.0 / 21.5 < 0.6),
    ("9.4 + 12.0 make 21.5 up to rounding", abs(9.4 + 12.0 - 21.5) < 0.11),
    ("each round of borrowing stays below 30.5%", max(22.5, 14.4, 18.7, 13.9, 18.2, 18.7, 23.5, 17.6) < 30.5),
    ("every cut-off pair keeps the lead (9 lines, all intervals above 0)", len(d4) == 9),
    ("n87: no narrow random or borrowed direction, not one of the 187", (n87["standins_narrow_of_20"], n87["borrowed_narrow_of_8"], n87["read_class_D02"]) == ("0", "0", "context")),
    ("crosscheck returns n87's table cell by cell", len(table) == len(again) == 7 and all(a[1:] == b[1:] for a, b in zip(table, again))),
    ("crosscheck: seven neurons agree, no mismatch", len(re.findall(r"^OK   L[01] n\d+: ", cross, re.M)) == 7 and "CROSSCHECK: all agree" in cross and "FAIL" not in cross),
    ("crosscheck repeats the headline", "difference to the stand-ins +21.5 points [+15.3, +27.8]" in cross and "-3.26%" in cross),
]
for name, ok in D:
    check(ok, name)
print(f"comparisons recomputed: {len(D)}")

# 4. the design was not touched after registration; weights
top = lambda n: read(n).split("\n## Deviations")[0]
design = hashlib.sha256(top("PREREG.md").encode()).hexdigest()
check(top("PREREG.md") == top("PREREG-as-registered.md") and design in out, "PREREG.md above Deviations changed")
first = read("output-run1.txt").splitlines()
now = [x for x in out.split("POST-HOC — readings")[0].splitlines() if not x.startswith("sweep loaded from sweep.pt")]
check(first[:len(now) - 2] == now[:-2], "the report above the post-hoc block differs from the first run")
w = hashlib.sha256(open(os.path.expanduser("~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors"), "rb").read()).hexdigest()
check(w == "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90" and w in out, "weights sha256")
print(f"design part of PREREG.md unchanged since registration: {design}")
print(f"weights sha256 now: {w}")
print("VERIFY:", "all numbers greppable, all claims hold" if not bad else f"{bad} FAILURES")
sys.exit(bool(bad))
