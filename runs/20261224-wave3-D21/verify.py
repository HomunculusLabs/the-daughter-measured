"""Verify brief D21 against output.txt (STATE.md step 8). Stdlib only.

1. every numeric token in the brief's body must occur in output.txt as a whole token;
2. every claim is pinned to the exact output fragment it came from;
3. wording that rests on a comparison is recomputed from the printed numbers.
"""
import os
import re
import sys

RUN = os.path.dirname(os.path.abspath(__file__))
BRIEF = os.path.expanduser("~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Briefs/"
                           "D21 - neuron census by output.md")
out = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()
xcheck = open(os.path.join(RUN, "crosscheck.txt"), encoding="utf8").read()
body = open(BRIEF, encoding="utf8").read().split("---\n", 2)[2]
flat = re.sub(r"\s+", " ", body)
sp = lambda s: re.sub(r"[ \t]+", " ", s)
nout = sp(out)
bad = 0


def check(ok, msg):
    global bad
    bad += not ok
    if not ok:
        print("FAIL ", msg)


# 1. tokens
ids = re.sub(r"20261224-wave3-D21|\bD\d\d\b|\bL[01]\b|\bEvening 1\b", " ", body)
neurons = sorted(set(re.findall(r"\bn(\d+)\b", ids)), key=int)
for n in neurons:
    check(re.search(rf"\bn{n}\b", out), f"neuron n{n} not in output.txt")
nums = sorted(set(re.findall(r"[+-]?\d+(?:\.\d+)?(?:e-\d+)?(?:/\d+)?[%x]?", re.sub(r"\bn\d+\b", " ", ids))))
for t in nums:
    check(re.search(rf"(?<![\d.]){re.escape(t)}(?![\d])", out), f"token {t} not in output.txt")
print(f"tokens checked: {len(nums)} numbers, {len(neurons)} neuron ids")

# 2. claims: (phrase in the brief, fragment in output.txt)
O = "POST-HOC 1"
C = [
    ("D02's 240 fresh poems, 19200 positions", "main corpus: 240 poems (seeds 101..340), 19200 positions"),
    ("90th percentile of its activations", "v90, the 90th percentile of its own positive"),
    ("at least 50% of the probability it adds", "narrow = one character gets at least 50% of"),
    ("10 characters or fewer get 90% of it", "10 characters or fewer get 90% of it (few)"),
    ("Verdict: **PARTIALLY SUPPORTED**", "FINAL VERDICT: PARTIALLY SUPPORTED"),
    ("187 broad readers, 14 (7.5%) write narrowly", "both layers: hers 14/187 (7.5%), random directions 1.1%"),
    ("(p = 0.0001)", "difference +6.4 points [+2.9, +10.4], permutation p = 0.0001"),
    ("falls short of my bar of 10%", "(a) at least 10%? False; (b) more than random directions, p < 0.01? True -> PARTIALLY SUPPORTED"),
    ("a third of the push were enough instead of half, 21.9% of the broad readers would pass, against 9.9%",
     "S1 bar 0.33, W90 bar 10: read-broad narrow 41/187 (21.9%), random directions 9.9%"),
    ("5.9% against 0.6%", "both layers: hers 11/187 (5.9%), random directions 0.6%"),
    ("47 characters in layer 0", "median write W90 47 (random directions 42)"),
    ("43 in layer 1 to use up 90%", "median write W90 43 (random directions 43)"),
    ("first for 21 of the 22 narrow writers", "characters the narrow writers write: 2 distinct; punctuation or line structure for 21/22 (95.5%): 。 21 我 1"),
    ("L0 n13, pushes 我", "L0 n13 broad -> single 我 50%"),
    ("-0.07 in layer 0", "layer 0: Spearman(read K90, write W90) = -0.07"),
    ("-0.02 in layer 1", "layer 1: Spearman(read K90, write W90) = -0.02"),
    ("(8/50)", "layer 1, read context (50): inert 0, single 8, few 0, broad 42; narrow 8/50 (16.0%)"),
    ("(9/73)", "layer 1, read broad (73): inert 0, single 8, few 1, broad 64; narrow 9/73 (12.3%)"),
    ("L1 n43, D02's lead (context-dependent in its census), is narrow", "top written character 。: one of 嗎嘛吧? False; narrow? True"),
    ("(context-dependent in its census)", "L1 n43 reads [context, K90 48]"),
    ("(+0.01 in layer 0", "layer 0: Spearman(read K90, own-moments W90) = +0.01"),
    ("+0.21 in layer 1)", "layer 1: Spearman(read K90, own-moments W90) = +0.21"),
    ("(x1.38, x1.33, x1.33)", "嗎 x1.38 嘛 x1.33 吧 x1.33 呢 x1.26"),
    ("。 gets 58% of the probability it adds, `~` 14% and 嗎 2%",
     "at v90 = 0.71: single, S1 0.58, W90 7, M 0.0303; pushes 。 58% ~ 14% ， 7% 了 4% ⏎ 3% 嗎 2%"),
    ("only 4.7% of layer 0", "layer 0: how far the top character stands out"),
    ("only 4.7% of layer 0", "same top character as the probability view: 6/128 (4.7%)"),
    ("3.9% of layer 1", "same top character as the probability view: 5/128 (3.9%)"),
    ("adds 0.0167 of her probability in layer 0 and 0.0137 in layer 1", "probability added at v90 (M), median: L0 0.0167, L1 0.0137"),
    ("12 neurons are just as narrow in what they take away", "both layers: narrow hers 12/256 (4.7%)"),
    ("。 comes first for all of them", "top characters taken away by narrow holders-back: 。 12"),
    ("99.2% of neurons keep their class", "main corpus, v50 vs v90: same class 254/256 (99.2%)"),
    ("99.2% of neurons keep their class", "main corpus, v99 vs v90: same class 254/256 (99.2%)"),
    ("on the 24 poems 98.4% do", "24 poems vs 240 poems at v90: same class 252/256 (98.4%)"),
    ("60 of the 187 broad readers (32.1%) write narrowly, against 9.4%",
     "narrow in their own moments, read-broad, both layers: hers 60/187 (32.1%), random directions 9.4%"),
    ("The 24 poems give 30.5%", "read-broad neurons narrow in their own moments 57/187 (30.5%)"),
    ("first for 46/77 of the narrow ones", "characters they push first: 11 distinct; 。 for 46/77 (59.7%)"),
    ("27 neurons settle on a character that is not punctuation: 10.5% of all, against 2.1%",
     "both layers: hers 27/256 (10.5%), random directions 2.1%"),
    ("名 20%, 。 15%, 還 8%", "L1 n99 [broad] 名 20% 。 15% 還 8% -> 字 54%"),
    ("了 19%, 聽 17%, 夢 6%", "L1 n117 [broad] 了 19% 聽 17% 夢 6% -> 見 47%"),
    ("聽 31%, 唱 11%, 夢 10%", "L1 n51 [broad] 聽 31% 唱 11% 夢 10% -> 見 57%"),
    ("年 17%, 聽 15%, 夢 13%", "L1 n57 [context] 年 17% 聽 15% 夢 13% -> 裏 71%"),
    ("名字 \"name\", 0.91 of the time after 名 | +0.021 | +0.000",
     "L1 n99 -> 字: after 名 (20%) +0.021, she writes 名字 0.91 of the time"),
    ("聽見 \"to hear\", 0.46 of the time after 聽 | +0.030 | +0.001",
     "after 聽 (17%) +0.030, she writes 聽見 0.46 of the time (125x); after 夢 (6%) +0.010, she writes 夢見 0.04 of the time (4x); after everything else +0.001"),
    ("聽見 again | +0.018 | +0.003",
     "L1 n51 -> 見: after 聽 (31%) +0.018, she writes 聽見 0.46 of the time (125x); after 唱 (11%) +0.000, she writes 唱見 0.00 of the time (0x); after 夢 (10%) +0.007, she writes 夢見 0.04 of the time (4x); after everything else +0.003"),
    ("夢裏 \"in a dream\", 0.25 of the time after 夢 | +0.020 | +0.001",
     "after 夢 (13%) +0.020, she writes 夢裏 0.25 of the time (26x); after everything else +0.001"),
    ("2.00x as likely as usual after what they read, and for stand-ins that settle on one it is 2.06x",
     "median: hers 2.00x (27), random directions 2.06x (21)"),
    ("narrow down to her 14th commonest character (with one exception)", "built for 月 (rank 14, 1.56% per step): few"),
    ("narrow down to her 14th commonest character (with one exception)", "built for 一 (rank 9, 2.41% per step): broad"),
    ("broad after that", "built for ␣ (rank 15, 1.52% per step): broad"),
    ("all 25 give away their character, which stands at least 9.4 standard deviations above the average",
     "relative-lift view: intended character on top for 25/25, smallest z 9.4"),
    ("Her own highest value is 6.3 (L1 n57, 裏)", "L1 n57 z 6.3 [context] 裏 x1.19"),
    ("29 of her neurons beat 95% of stand-ins, where luck would give about 13",
     "29 of 256 (chance alone would give about 13)"),
    ("螢 月 亮 光 (L0 n40; light, row 39", "L0 n40 z 4.4 [broad] 螢 x1.34 月 x1.34 亮 x1.32 光 x1.25"),
    ("螢 月 亮 光 (L0 n40; light, row 39", "best descriptor row 39 (+0.51: 亮螢盞火照珠燈光)"),
    ("字 句 紙 (L1 n99; writing, row 28)", "L1 n99 z 5.2 [broad] 字 x1.38 句 x1.23 紙 x1.21"),
    ("字 句 紙 (L1 n99; writing, row 28)", "best descriptor row 28 (+0.45: 頁漢言名紙句字詩)"),
    ("上 處 頭 下 (L0 n93; place, row 76)", "L0 n93 z 4.6 [broad] 上 x1.54 處 x1.36 頭 x1.36 下 x1.32"),
    ("上 處 頭 下 (L0 n93; place, row 76)", "best descriptor row 76 (+0.43: 處中上下邊里這那)"),
    ("嗎 嘛 吧 呢 (L1 n43; particles, row 69)", "best descriptor row 69 (+0.49: 嘛吧呢嗎者啦呀麼)"),
    ("(0.34 against 0.32)", "layer 0: median best |correlation| 0.34 (random directions 0.32)"),
    ("(0.34 against 0.32)", "layer 1: median best |correlation| 0.34 (random directions 0.32)"),
    ("In 25/128 (19.5%) at least half of the push goes to punctuation, line breaks and spaces, against 7.8%",
     "layer 1, what a push adds: 。 comes first for hers 48/128 (37.5%), random directions 27.7%; at least half goes to line structure: hers 25/128 (19.5%), random directions 7.8%"),
    ("In 21/128 (16.4%, stand-ins 7.0%)",
     "layer 1, what a push takes away: 。 comes first for hers 46/128 (35.9%), random directions 30.1%; at least half goes to line structure: hers 21/128 (16.4%), random directions 7.0%"),
    ("on 24 random cases (largest difference 1.1e-15)",
     "vectorised clamp vs brute-force one-position clamp, 24 random cases, max probability difference: 1.1e-15"),
    ("(K90 equal for 256/256)", "K90 equal for 256/256"),
    ("Weights unchanged", "weights unchanged: True"),
    ("L0 n126, is one of them: where it fires, 81%", "own moments [single] 。 81% ？ 4% ， 3%"),
    ("L1 n51 and n117 both add 見 after 聽", "L1 n117 -> 見"),
    ("pushes 。 (63%) and `~` (17%) and takes most from 我 (15%)",
     "pushes [single, S1 0.63, W90 4, M 0.0238] 。 63% ~ 17% ， 6% ⏎ 5% ␣ 4% | holds back [broad] 我 15%"),
]
for phrase, frag in C:
    check(phrase in flat, f"phrase not in brief: {phrase}")
    check(sp(frag) in nout, f"fragment not in output.txt: {frag}")
for l, s1, few, broad, nar, rnd in ((0, 4, 1, 123, "3.9%", "0.8%"), (1, 16, 1, 111, "13.3%", "1.4%")):
    check(f"| layer {l} | {s1} | {few} | {broad} | {nar} | {rnd} |" in body, f"table row {l} differs")
    check(f"layer {l}: inert 0, single {s1}, few {few}, broad {broad}; narrow" in nout, f"census row {l}")
    check(f"layer {l}, all neurons: hers {s1 + few}/128 ({nar}), random directions {rnd}" in nout, f"stand-ins row {l}")
print(f"claims pinned to an output line: {len(C) + 6}")

# 3. comparisons the wording rests on
ctrl = re.findall(r"built for (.) \(rank (\d+), [\d.]+% per step\): (\w+), top (.)", out.split("POST-HOC 4")[1])
rank = {int(r): (c, k, t) for c, r, k, t in ctrl}
row_cut = {l: float(x) for l, x in re.findall(r"layer ([01]): median best \|correlation\|.*?percentile \(([\d.]+)\)", out)}
D = [
    ("test neurons: narrow at ranks 1-14 except rank 9", [r for r in range(1, 15) if rank[r][1] not in ("single", "few")] == [9]),
    ("test neurons: broad at every rank tested after 14", all(k == "broad" for r, (_, k, _) in rank.items() if r > 14)),
    ("the four family examples beat the stand-ins' 95th percentile for their row",
     0.51 > row_cut["0"] and 0.43 > row_cut["0"] and 0.45 > row_cut["1"] and 0.49 > row_cut["1"]),
    ("n126 is a D02 broad reader", "L0 n126 reads [broad" in nout),
    ("n43's 嗎 嘛 吧 are its three largest factors", "嗎 x1.38 嘛 x1.33 吧 x1.33 呢" in nout),
    ("crosscheck: five neurons, all agree", xcheck.count("-> OK") == 5 and "all agree" in xcheck),
    ("own-moments share is about a third", 0.30 < 60 / 187 < 0.36),
    ("typical spread is dozens of characters", min(47, 43) >= 24),
]
for name, ok in D:
    check(ok, name)
print(f"comparisons recomputed: {len(D)}")
print("VERIFY:", "all numbers greppable, all claims hold" if not bad else f"{bad} FAILURES")
sys.exit(bool(bad))
