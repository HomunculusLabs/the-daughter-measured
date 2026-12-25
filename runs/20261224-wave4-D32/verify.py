"""Verify brief D32 against output.txt (STATE.md step 8). Stdlib only.

1. every number in the brief's body must occur in output.txt as a whole token;
2. every claim is pinned to the exact output fragment it came from;
3. wording that rests on a comparison is recomputed from the printed numbers.

  python3 verify.py [brief.md]
"""
import os
import re
import sys

RUN = os.path.dirname(os.path.abspath(__file__))
BRIEF = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(
    "~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Briefs/D32 - the ting jian circuit.md")
out = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()
xcheck = open(os.path.join(RUN, "crosscheck.txt"), encoding="utf8").read()
body = open(BRIEF, encoding="utf8").read().split("---\n", 2)[2]
flat = re.sub(r"\s+", " ", body)
nout = re.sub(r"[ \t]+", " ", out)
bad = 0


def check(ok, msg):
    global bad
    bad += not ok
    if not ok:
        print("FAIL ", msg)


# 1. tokens
ids = re.sub(r"20261224-wave4-D32|\bD\d\d\b|\bL[01]\b", " ", body)
neurons = sorted(set(re.findall(r"\bn(\d+)\b", ids)), key=int)
for n in neurons:
    check(re.search(rf"\bn{n}\b", out), f"neuron n{n} not in output.txt")
nums = sorted(set(re.findall(r"[+-]?\d+(?:\.\d+)?(?:e-\d+)?%?", re.sub(r"\bn\d+\b", " ", ids))))
for t in nums:
    check(re.search(rf"(?<!\d)(?<!\d\.){re.escape(t)}(?!\d)", out), f"token {t} not in output.txt")
print(f"tokens checked: {len(nums)} numbers, {len(neurons)} neuron ids")

# 2. claims: (phrase in the brief, fragment in output.txt)
C = [
    ("16000 poems per condition, seeds 32000001..32016000, temp 0.85, the same seeds in every condition",
     "FREE WRITING — 16000 seeds (32000001..32016000), ~, 80 characters, temperature 0.85, the same seeds in every condition"),
    ("Verdict: **PARTIALLY SUPPORTED**, 2 of 3 predictions held", "FINAL VERDICT: PARTIALLY SUPPORTED"),
    ("| nothing | 0.4075 | | |", "intact 16673 6795 0.4075 ["),
    ("| n51 | 0.3785 | +0.0291 [+0.0247, +0.0335] | 0.018 |", "-n51 16688 6316 0.3785 [0.3671, 0.3898] +0.0291 [+0.0247, +0.0335]"),
    ("| n117 | 0.3677 | +0.0398 [+0.0345, +0.0454] | 0.030 |", "-n117 16872 6204 0.3677 [0.3564, 0.3791] +0.0398 [+0.0345, +0.0454]"),
    ("| both | 0.3410 | +0.0665 [+0.0602, +0.0731] | 0.048 |", "-both 16937 5776 0.3410 [0.3297, 0.3518] +0.0665 [+0.0602, +0.0731]"),
    ("| control: n106, n81 | 0.4333 | -0.0258 [-0.0315, -0.0200] | within 0.0222 either way |",
     "-control 16659 7219 0.4333 [0.4219, 0.4449] -0.0258 [-0.0315, -0.0200]"),
    ("| 0.018 |", "(expected 0.018, bar 0.009) yes"),
    ("| 0.030 |", "(expected 0.030, bar 0.015) yes -> PASS"),
    ("| 0.048 |", "P2, both: +0.0665 [+0.0602, +0.0731] (expected 0.048, bar 0.024); more than n51 alone yes, more than n117 alone yes -> PASS"),
    ("**Control: failed.**", "-0.0258 [-0.0315, -0.0200], bar +-0.0222; pair minus control +0.0923 [+0.0845, +0.1003] -> FAIL"),
    ("two neurons that are also strong right after 聽 and that D21 had not flagged", "control for n51: n106 (distance 0.674); control for n117: n81"),
    ("n106 turns out to lean against 聽見 harder than any other of her 256 neurons", "L1 n106: -0.0172, rank 128 of 128 in layer 1, 256 of 256"),
    ("0 of 1000 cost 見 as much as the pair does", "random pairs that lower 聽見 as much as the pair: 0 of 1000 (0.0%)"),
    ("that half of the control test held", "P3b, stand-ins on fixed text: 0.0% do as much, bar 5% -> PASS"),
    ("of the 2775 pairs of unflagged neurons only 2.3% lean against 聽見 as hard", "as low as the control or lower: 63 (2.3%)"),
    ("none comes near the pair on the other side", "75 unflagged neurons, 2775 pairs: highest +0.0069"),
    ("**Additive**, neither redundant nor synergistic", "as part of the sum -3.5% [-10.6, +4.6] -> ADDITIVE"),
    ("the excess is -3.5% of the sum [-10.6, +4.6]", "as part of the sum -3.5% [-10.6, +4.6] -> ADDITIVE"),
    ("+0.5% on identical text", "excess +0.00026 [+0.00024, +0.00029], as part of the sum +0.5% [+0.5, +0.6] -> ADDITIVE"),
    ("the pair takes 0.04911 off her odds of 見", "-both 0.3556 [0.3483, 0.3628] +0.04911 ["),
    ("0.01849 for n51", "-n51 0.3863 [0.3788, 0.3935] +0.01849 ["),
    ("0.03035 for n117", "-n117 0.3744 [0.3669, 0.3817] +0.03035 ["),
    ("if one 聽 got its 見, the next one gets it 0.762 of the time, otherwise 0.205",
     "intact first 聽 0.384 [0.374, 0.395] (n=8316); later, the 聽 before got its 見 0.762 [0.746, 0.777] (n=3388); later, it did not 0.205 ["),
    ("the first 聽 of a poem loses 0.0654, all of it at the step itself",
     "whole +0.0654 [+0.0644, +0.0664] = this step +0.0653 [+0.0648, +0.0658] + the page +0.0001 [-0.0008, +0.0010]"),
    ("Later ones lose 0.0681, of which 0.0324 at the step and 0.0357 through the changed page",
     "whole +0.0681 [+0.0613, +0.0753] = this step +0.0324 [+0.0314, +0.0332] + the page +0.0357 [+0.0289, +0.0427]"),
    ("In all 10 blocks of 1600 the drop shows for n51, for n117 and for both",
     "blocks whose interval is above 0: -n51 10 of 10, -n117 10 of 10, -both 10 of 10"),
    ("In all 10 blocks of 1600", "The same experiment ten times, 1600 seeds each"),
    ("Without the pair 78.2% of the poems come out identical", "-both poems identical to the intact ones 78.2%"),
    ("the predicted drop would have shown up only 0.42 of the time", "1600 poems: n51 (0.018) 0.10, n117 (0.029) 0.19, both (0.047) 0.42"),
    ("D21's starting value of 0.46 came from 240 poems", "D21's 240 poems: 274 steps on 聽, 聽見 125, share 0.46"),
    ("0.4082 in D26's 20000 poems", "D26's 20000 poems, untouched, temperature 0.85: 聽 with a next character 21673 (1.084 per poem), 見 next 8847, share 0.4082"),
    ("(-11.5%) as after 聽 (-12.3%)", "without both 34.818%, that is -12.3% of its value"),
    ("(-11.5%) as after 聽 (-12.3%)", "without both 0.157%, that is -11.5% of its value"),
    ("聽 is just where 74.6% of her 見 are", "share of all her 見 that comes after 聽: 74.6%"),
    ("she writes it 135 times instead of 211", "夢見: intact 211, n51 169, n117 172, both 135"),
    ("L1 n64 comes first (+0.0523), then L0 n25 (+0.0445), n117 (+0.0311) and n51 (+0.0192)",
     "lean toward 聽見 (drop when silenced): L1 n64 +0.0523, L0 n25 +0.0445, L1 n117 +0.0311, L1 n51 +0.0192,"),
    ("On 4800 fresh seeds (added)", "free writing on 4800 fresh seeds"),
    ("n64 alone costs as much as the pair: 0.0808 [0.0677, 0.0940]", "-n64 5185 0.3354 [0.3156, 0.3554] +0.0808 [+0.0677, +0.0940]"),
    ("n64 alone costs as much as the pair", "n64 minus the pair: free writing +0.0053 [-0.0083, +0.0188]"),
    ("against 0.0755 [0.0602, 0.0905]", "-both 5213 0.3407 [0.3218, 0.3602] +0.0755 [+0.0602, +0.0905]"),
    ("All three cost 0.1537, again the plain sum (excess -1.6% [-10.3, +9.2])",
     "all three together +0.1537; excess as part of the sum -1.6% [-10.3, +9.2] -> ADDITIVE"),
    ("聽見 keeps 63.1% of its share", "without all three, 聽見 in free writing keeps 63.1%"),
    ("n64 multiplies her odds of 見 by 1.19, of 你 by 0.78 and of 我 by 0.74", "n64 見 x1.19, 你 x0.78, 。 x0.89, 我 x0.74"),
    ("n106 does the reverse, with 0.94, 1.12 and 1.13", "n106 見 x0.94, 你 x1.12, 。 x0.95, 我 x1.13"),
    ("her odds of 見 after 聽 are still 0.2250", "without any neuron at all 0.2250"),
    ("against 0.4076 with everything in place", "everything in place 0.4076"),
    ("聽's own vector gives 見 0.6005 of the odds", "聽's own vector alone, no pointer 0.6005"),
    ("the average character's vector 0.0028", "for scale: the average character's vector in its place, no pointer 0.0028"),
    ("the trained part alone gives 0.6952", "聽's own vector alone, only the trained part, no pointer 0.6952"),
    ("the part from the descriptor table 0.2051", "聽's own vector alone, only the part given by the table, no pointer 0.2051"),
    ("你 19%, 。 15%, 到 10%, 得 9%, 過 8%", "share of what 見 loses that goes to each: 你 19%, 。 15%, 到 10%, 得 9%, 過 8%"),
    ("94.7% of the effect runs through her vocabulary scores", "vocabulary share 94.7%"),
    ("聽得見 (\"can hear\") rises by 26.4%. Without both it does not (+0.9%)",
     "n117 +26.4% [+14.8, +39.8], both +0.9% [-9.6, +12.5]"),
    ("聽 +1.6%, `~` -0.0%, distinct bigrams +0.1%",
     "change: 聽 +1.6% [+0.7, +2.4], 聽見 -15.0% [-16.7, -13.3], ~ -0.0% [-0.3, +0.3], bigrams +0.1%"),
    ("stock generate() on 40 seeds in all five versions", "intact 40/40, -n51 40/40, -n117 40/40, -both 40/40, -control 40/40"),
    ("(largest difference 2.6e-15)", "-control 2.6e-15"),
    ("0.018 and 0.030 come back on its own poems", "her odds of 見 lose +0.0185"),
    ("0.018 and 0.030 come back on its own poems", "her odds of 見 lose +0.0300"),
    ("Weights unchanged", "weights unchanged: True"),
    ("rest on 400 of the poems", "same moments and strengths (400 intact poems, 773 steps on 聽)"),
    ("rest on 400 of the poems", "Each neuron silenced alone, the same 400 intact poems"),
    ("rest on 400 of the poems", "The same 400 poems, her odds of 見 after 聽 as parts are taken away"),
    ("other characters on the first 2000", "the first 2000 intact poems, every step"),
    ("Free writing makes it 1.35 times as large", "drop in free writing divided by the drop on fixed text: 1.35 ["),
    ("Even without all three neurons, 0.2625 of her 聽 still get their 見", "-all three 5204 0.2625 ["),
    ("on at 99.3% and 99.8% of them", "n51: on at 99.3% of the steps on 聽"),
    ("on at 99.3% and 99.8% of them", "n117: on at 99.8% of the steps on 聽"),
    ("(0.426 against 0.401", "where 見 follows 0.426, where not 0.401"),
    ("0.768 against 0.686)", "where 見 follows 0.768, where not 0.686"),
]
for phrase, frag in C:
    check(phrase in flat, f"phrase not in brief: {phrase}")
    check(re.sub(r"[ \t]+", " ", frag) in nout, f"fragment not in output.txt: {frag}")
print(f"claims pinned to an output line: {len(C)}")

# 3. comparisons the wording rests on
f = float
D = [
    ("drops are larger than predicted", f("0.0291") > 0.018 and f("0.0398") > 0.030 and f("0.0665") > 0.048),
    ("the control is outside its bar", abs(-0.0258) > 0.0222),
    ("no pair of unflagged neurons comes near: highest is under a fifth of the pair's", 0.0069 < (0.0311 + 0.0192) / 5),
    ("n106 does the reverse of n64 on 見, 你 and 我", 0.94 < 1 < 1.19 and 1.12 > 1 > 0.78 and 1.13 > 1 > 0.74),
    ("all three keep 0.2625 of 0.4161, 63.1%", abs(0.2625 / 0.4161 - 0.631) < 0.0005),
    ("夢見 is hit harder than 聽見: 135/211 against 5776/6795", 135 / 211 < 5776 / 6795),
    ("n64 is as strong as the pair: the interval of the difference spans 0", -0.0083 < 0 < 0.0188),
    ("the first 聽 loses it at the step: 0.0653 of 0.0654", 0.0653 / 0.0654 > 0.99),
    ("more than half of 聽見 is there without any neuron", 0.2250 / 0.4076 > 0.5),
    ("2 of 3 predictions: P1 and P2 pass, P3a fails", len(re.findall(r"(?m)^P[12],.*-> PASS$", out)) == 2 and
     len(re.findall(r"(?m)^P3a,.*-> FAIL$", out)) == 1),
    ("crosscheck agrees everywhere", "BAD" not in xcheck and "CROSSCHECK: all agree" in xcheck),
]
for name, ok in D:
    check(ok, name)
print(f"comparisons recomputed: {len(D)}")
print("VERIFY:", "all numbers greppable, all claims hold" if not bad else f"{bad} FAILURES")
sys.exit(bool(bad))
