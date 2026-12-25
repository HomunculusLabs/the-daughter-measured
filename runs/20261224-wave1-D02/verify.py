"""Verify brief D02 against output.txt (STATE.md step 8). Stdlib only.

1. every numeric token in the brief's body must occur in output.txt as a whole token;
2. every claim is pinned to the exact output fragment it came from;
3. wording that rests on a comparison is recomputed from those printed numbers.
"""
import os
import re
import sys

RUN = os.path.dirname(os.path.abspath(__file__))
BRIEF = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/Documents/Main Vault/50-59 Action/50 - Active Projects/"
                           "Daughter EIM1/Briefs/D02 - neuron census.md")
out = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()
body = open(BRIEF, encoding="utf8").read().split("---\n", 2)[2]
flat = re.sub(r"\s+", " ", body)
bad = 0


def check(ok, msg):
    global bad
    bad += not ok
    if not ok:
        print("FAIL ", msg)


# 1. tokens
ids = re.sub(r"20261224-wave1-D02|\bD0\d\b|\bL[01]\b", " ", body)
neurons = sorted(set(re.findall(r"\bn(\d+)\b", ids)), key=int)
for n in neurons:
    check(re.search(rf"\bn{n}\b", out), f"neuron n{n} not in output.txt")
nums = sorted(set(re.findall(r"\d+(?:\.\.\d+|\.\d+|/\d+)?[%x]?", re.sub(r"\bn\d+\b", " ", ids))))
for t in nums:
    check(re.search(rf"(?<![\d.]){re.escape(t)}(?![\d])", out), f"token {t} not in output.txt")
print(f"tokens checked: {len(nums)} numbers, {len(neurons)} neuron ids")

# 2. claims: (phrase in the brief, fragment in output.txt)
C = [
    ("24 poems, seeds 1..24, temp 0.85", "temp 0.85; primary seeds 1..24; replication seeds 101..340"),
    ("1920 positions", "primary corpus: 24 poems, 1920 positions"),
    ("240 fresh poems, seeds 101..340", "replication corpus: 240 poems"),
    ("**PARTIALLY SUPPORTED**, on both corpora", "FINAL VERDICT: PARTIALLY SUPPORTED"),
    ("**PARTIALLY SUPPORTED**, on both corpora",
     "replication: detectors 0/256 (0.0%); (a) <= 10%? True [rare]; L0 0 vs L1 0; (b) L0 > L1? False -> PARTIALLY SUPPORTED"),
    ("detectors 0/256 (0.0%)",
     "primary: detectors 0/256 (0.0%); (a) <= 10%? True [rare]; L0 0 vs L1 0; (b) L0 > L1? False -> PARTIALLY SUPPORTED"),
    ("that class is 194", "detector 0, multi-char 194, context-dependent 62, silent 0"),
    ("235/256 (91.8%) keep their class", "both: same class 235/256 (91.8%)"),
    ("0 of 5 pass, on either corpus", "primary: 0 of 5 pass the strict rule"),
    ("0 of 5 pass, on either corpus", "replication: 0 of 5 pass the strict rule"),
    ("every 見 (recall 1.00)", "pri L0 n126 見: class broad; n=24; recall 1.00"),
    ("every 見 (recall 1.00)", "rep L0 n126 見: class broad; n=153; recall 1.00"),
    ("見 is 6% of its firings, behind 你 18% and 我 15%", "firing shares: 你 18% 我 15% 來 7% 見 6% 唱 5%"),
    ("L0 n95 fires on every 還, but 。 makes up 68% of its firings", "pri L0 n95  還: class context; n=11; recall 1.00"),
    ("L0 n95 fires on every 還, but 。 makes up 68% of its firings", "firing shares: 。 68% 了 5% ？ 4% 還 4%"),
    ("27.3% of her neurons, and for 29.2% of random directions",
     "both layers: real neurons passing 70/256 (27.3%); random directions 598/2048 (29.2%)"),
    ("15.6% of positions in layer 0", "real neurons L0 medians: on at all (a>0) at 15.6% of positions"),
    ("15.2% in layer 1", "real neurons L1 medians: on at all (a>0) at 15.2% of positions"),
    ("50.2% and 50.0%", "random dirs  L0 medians: on at all (a>0) at 50.2% of positions"),
    ("50.2% and 50.0%", "random dirs  L1 medians: on at all (a>0) at 50.0% of positions"),
    ("n121 (。 63%)", "L0 n121 broad    mean 0.16 max 1.1 fires 29% K90 32 eps2 0.90 | share: 。 63%"),
    ("n8 (。 78%)", "L0 n8   broad    mean 0.15 max 1.1 fires 23% K90 13 eps2 0.93 | share: 。 78%"),
    ("n70 (`~` 26%, 一 12%)", "L0 n70  broad    mean 0.14 max 1.3 fires 23% K90 31 eps2 0.96 | share: ~ 26% 一 12%"),
    ("n30 (。 76%, `~` 14%)", "L0 n30  multi    mean 0.12 max 1.0 fires 24% K90 3 eps2 0.85 | share: 。 76% ~ 14%"),
    ("n117 (年 13%, 了 12%, 歲 9%, 字 9%)", "L0 n117 broad    mean 0.11 max 1.5 fires 16% K90 38 eps2 0.74 | share: 年 13% 了 12% 歲 9% 字 9%"),
    ("n43 (context-dependent; 。 30%, `~` 13%)", "L1 n43  context  mean 0.20 max 1.3 fires 44% K90 39 eps2 0.43 | share: 。 30% ~ 13%"),
    ("n58 (我 33%, `~` 24%)", "L1 n58  multi    mean 0.12 max 1.0 fires 26% K90 8 eps2 0.90 | share: 我 33% ~ 24%"),
    ("n100 (。 72%, `~` 8%)", "L1 n100 multi    mean 0.11 max 1.1 fires 23% K90 6 eps2 0.69 | share: 。 72% ~ 8%"),
    ("n48 (context-dependent; 。 44%, 了 7%)", "L1 n48  context  mean 0.10 max 0.9 fires 25% K90 20 eps2 0.43 | share: 。 44% 了 7%"),
    ("n104 (我 45%, 你 14%)", "L1 n104 broad    mean 0.10 max 1.2 fires 18% K90 26 eps2 0.74 | share: 我 45% 你 14%"),
    ("0/128 in each layer", "current char 0.70, bigram 0.94 (3499 distinct bigrams), next char 0.13; next char beats current char in 0/128"),
    ("0/128 in each layer", "current char 0.53, bigram 0.83 (3499 distinct bigrams), next char 0.16; next char beats current char in 0/128"),
    ("8/256 (3.1%) isolate one character on the 24 poems", "primary: her neurons 8/256 (3.1%)"),
    ("n126→見 among them", "L0 n126 -> 見 (n=24)"),
    ("On the fresh poems 3/256 (1.2%) do", "replication: her neurons 3/256 (1.2%)"),
    ("L0 n8 and n30 for 。", "L0 n8 -> 。 (n=3375)\n  L0 n30 -> 。 (n=3375)"),
    ("L0 n122 for the line break", "L0 n122 -> ⏎ (n=388)"),
    ("at most 5% of everything else) gives 11/256 (4.3%)", "primary, X=5: her neurons 11/256 (4.3%)"),
    ("and 7/256 (2.7%)", "replication, X=5: her neurons 7/256 (2.7%)"),
    ("7 of 7 synthetic neurons", "positive control: 7 of 7 synthetic neurons classified as built"),
    ("on 見 is 1.67x its next-best character's, a bigger lead than 95% of her neurons have",
     "L0 n126 (evening 1: 見): favourite 見, lead 1.67x, larger than 95% of her neurons"),
    ("the median lead is 1.14x", "replication: median lead 1.14x"),
    ("9 of 12 against an average 5.7 of 12 for random sets",
     "together 9 of 12; 400 random sets average 5.7 of 12"),
    ("Over the 24 poems she averages 5.2 of 12, random sets 3.9 of 12",
     "24 primary poems, one at a time: her neurons average 5.2 of 12; random sets average 3.9 of 12"),
    ("Five are multi-char on both corpora: L0 n30, L1 n29, L1 n47, L1 n58, L1 n100",
     "multi-char in both corpora: 5 (L0 n30, L1 n29, L1 n47, L1 n58, L1 n100)"),
    ("For four of them 。 is the largest share", "L0 n30 K90 3 eps2 0.85: 。 0.76/1.00"),
    ("For four of them 。 is the largest share", "L1 n29 K90 6 eps2 0.62: 。 0.49/0.72"),
    ("For four of them 。 is the largest share", "L1 n47 K90 5 eps2 0.56: 。 0.71/0.73"),
    ("For four of them 。 is the largest share", "L1 n100 K90 6 eps2 0.69: 。 0.72/0.90"),
    ("n58 goes for 我 and `~`", "L1 n58 K90 8 eps2 0.90: 我 0.33/0.98 ~ 0.24/1.00"),
    ("0.2% in layer 1, hers 4.7%", "multi 0.2% (hers 4.7%)"),
    ("48/128 (37.5%) against 14/128 (10.9%)", "L0 14/128 (10.9%), L1 48/128 (37.5%)"),
    ("score 26.5% and 6.6%", "context 26.5% (hers 37.5%)"),
    ("score 26.5% and 6.6%", "context 6.6% (hers 10.9%)"),
    ("from 0.63 to 0.75 in layer 0", "L0: median held-out R2, char 0.63 -> bigram 0.75"),
    ("from 0.50 to 0.64 in layer 1", "L1: median held-out R2, char 0.50 -> bigram 0.64"),
    ("in-sample version says 0.94 and 0.83", "bigram 0.94 (3499"),
    ("in-sample version says 0.94 and 0.83", "bigram 0.83 (3499"),
    ("it reaches 0.90 and 0.76", "on seen bigrams only, all neurons: char 0.71 -> bigram 0.90"),
    ("it reaches 0.90 and 0.76", "on seen bigrams only, all neurons: char 0.55 -> bigram 0.76"),
    ("no bias term", "MLP bias tensors in the checkpoint: 0"),
    ("128/128 neurons in each layer point away", "L0: 128/128 (100.0%) of neurons point away from the average input"),
    ("128/128 neurons in each layer point away", "L1: 128/128 (100.0%) of neurons point away from the average input"),
    ("from 15.6% to 44.5% in layer 0", "median on-rate 15.6%, with the average subtracted 44.5%"),
    ("from 15.2% to 47.4% in layer 1", "median on-rate 15.2%, with the average subtracted 47.4%"),
    ("In layer 1, 50/55 characters pass; in layer 0, 5/55",
     "L1, fit on 240 poems, tested on 24 others: pass on the fitting poems 54/55 (98.2%); pass on the unseen poems 50/55"),
    ("In layer 1, 50/55 characters pass; in layer 0, 5/55",
     "L0, fit on 240 poems, tested on 24 others: pass on the fitting poems 24/55 (43.6%); pass on the unseen poems 5/55"),
    ("The prereg guess was 10 detectors (3.9%)", "detectors 10 (3.9%) vs 0"),
    ("0.38 right after `~`, 0.09 overall", "L1 n87  overall mean 0.09; strongest right after: ~ 0.38"),
    ("pushes toward 嗎 嘛 吧", "strongest: 說 0.7 十 0.6 知 0.6 聽 0.6 好 0.6 | writes: 嗎嘛吧"),
]
nout = re.sub(r"[ \t]+", " ", out)
for phrase, frag in C:
    check(phrase in flat, f"phrase not in brief: {phrase}")
    check(re.sub(r"[ \t]+", " ", frag) in nout, f"fragment not in output.txt: {frag}")
for l, row in ((0, "0 0 0 14 1 113"), (1, "0 0 0 48 6 74")):
    s, d, _, c, mu, b = row.split()
    check(f"layer {l} (of 128) {row}" in nout, f"census row {l} not in output.txt")
    check(f"| layer {l} | {s} | {d} | {c} | {mu} | {b} |" in body, f"table row {l} differs")
print(f"claims pinned to an output line: {len(C) + 2}")

# 3. comparisons the wording rests on
D = [("n43 is the strongest L1 neuron in the S6 list (first after the L0 block)",
      nout.index("L1 n43 context mean 0.20") < nout.index("L1 n58 multi mean 0.12")),
     ("none of evening 1's five survives the free threshold on fresh poems",
      not any(f"L{l} n{j} ->" in out.split("replication: her neurons 3/256")[1].split("2b,")[0]
              for l, j in ((0, 126), (0, 95), (0, 70), (0, 85), (1, 64)))),
     ("the test passes random directions about as often as her (within 5 points)", abs(27.3 - 29.2) < 5),
     ("median lead below n126's lead", 1.14 < 1.67),
     ("typical neuron is off at most positions", 15.6 < 50 and 15.2 < 50),
     ("undersampled class is empty in both corpora (no hidden rare-char detector)",
      nout.count("layer 0 (of 128) 0 0 0") == 2 and nout.count("layer 1 (of 128) 0 0 0") == 2)]
for name, ok in D:
    check(ok, name)
print(f"comparisons recomputed: {len(D)}")
print("VERIFY:", "all numbers greppable, all claims hold" if not bad else f"{bad} FAILURES")
sys.exit(bool(bad))
