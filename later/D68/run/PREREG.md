# PREREG — D68: the furnished daughter

Run 20261225-xmas-D68 (Christmas expansion, opus child, host om, CPU, 1 thread, nice 15, cores 8-15). Written 2026-12-25, after
`design.py` (13:28 EST, reads the original weights only) and before the fork exists: nothing has been edited and no poem written.
Owner-approved experiment (the owner, 2026-12-25: "level 1 on a fork… see what kind of data you can generate with that").

**FORK LABEL.** Everything this card changes, it changes on a copy in `~/Projects/daughter-furnished/`. Artifacts of that copy carry the
word **fork**. The original weights (sha256 7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90) are only read.

## Question
Her output bias is a fixed table of how often she read each character (D12, D17). The order of her vocabulary comes from another version
of the same text, which had more sisters, more white hair and a cat (D36). Suppose the table is set to that other version's counts and
nothing else is touched. Do the missing words come alive in what she writes? Do the other words stay as they were? What does it cost?

## Known before this run (disclosed, not predictions)
- D36's list and levels, so the list below is informed, not blind. The inclusion rule was written into `design.py` before its first run.
- D52: on the original 貓 never ranks above 207 of 384 in 320,000 steps; with the count of an average word (149) she would write 0.0652
  cats a poem; training pushed its own output vector down a little (1.30 times as many cats without it). 6.23 times as likely after 的,
  1.18 without its two tags. D53: 25.0% of first cats stand right after 的; after 貓 26.7% of the odds go to where-words (裏 上 間).
- D19: at temperature 0.85 rare words are used less than their count asks for (counts 20 to 49: 0.62 times, 10 to 19: 0.49). Words for
  women least of all (妳 0.32, 她 0.44).
- `design.txt`: how often the original writes the 16 characters, from D53's 290,000 poems (貓 in 56 of them, 幸 in 48).

### What the arithmetic settles in advance
The bias is added to the score of a word before the softmax. So on any given page the edit multiplies the odds of a word against all
unedited words by exactly (new count + 1) / (old count + 1), and at the sampler by that to the power 1/0.85. Her learned vectors add to
the bias, they cannot gate it. "The vectors hold the room locked" could therefore only come true if the pages themselves changed so much
that nothing calls for the word any more. **A plain "the rates went up" is close to certain and I will say so.** Open are: how far up,
compared with ordinary words of the same count (S1); where the words land; whether the rest of the vocabulary and the reading hold.

## The intervention (bias only, one variable)
**Levels.** D36's conversion (part R2 of its analyze.py), recomputed from the weights: all 368 judged characters come out identical to its
displacement.tsv. Noise model: in line = variance 0.0575 x S + (0.0522 x S)^2. The full alphabet is in `place-vs-read.tsv`.

**Deficit-inclusion rule.** A character is edited if
- R1: D36's model can judge it (not the eight commonest characters, not the marks);
- R2: its place suggests at least 9 copies more than she read (the gap of 幸), in whole numbers as D36 prints them;
- R3: the placement is reliable under D36's noise model: P(too rare here) is at least 0.9 with the fitted noise and still at least 0.9
  with the noise variance doubled (D36's bold characters).

**Final list, 16 characters:** 妳 白 她 妹 姊 髮 頭 老 絲 兮 貓 寸 燈 戲 夕 幸. All seven named anchors (妹 姊 貓 幸 髮 頭 老) are in it.

**The map count -> bias**, least squares on the 324 in-line characters (P(too rare) and P(too common) both below 0.5):
bias = -5.0126126 + 1.0000000 x ln(count + 1). Largest error 1.5e-07, monotone. On the 60 entries it was not fitted on, 2.3e-07. It is D17's
formula, -ln(57714/384) = -5.0126125. Fitted on the places of the same characters instead of their counts, it is -5.0035 + 0.9977 x
ln(place + 1), half of them within 0.042: a place can stand in for a count.

**The edited-bias table.** New value = the map at the count the place suggests, stored as float32, the same in all 128 rows of `bias`.

| character | id | read (old count) | place suggests (new count) [90%] | P too rare | with noise doubled | old bias | new bias | change | odds x |
|---|---|---|---|---|---|---|---|---|---|
| 妳 | 28 | 234 | 343 [330, 365] | 1.000 | 0.993 | 0.4469730 | 0.8280292 | +0.3811 | 1.464 |
| 白 | 56 | 68 | 163 [153, 171] | 1.000 | 1.000 | -0.7785060 | 0.0872539 | +0.8658 | 2.377 |
| 她 | 69 | 90 | 132 [128, 137] | 1.000 | 0.984 | -0.5017530 | -0.1222634 | +0.3795 | 1.462 |
| 妹 | 138 | 8 | 49 [47, 51] | 1.000 | 1.000 | -2.8153880 | -1.1005895 | +1.7148 | 5.556 |
| 姊 | 127 | 19 | 58 [56, 61] | 1.000 | 1.000 | -2.0168803 | -0.9350751 | +1.0818 | 2.950 |
| 髮 | 143 | 17 | 47 [45, 49] | 1.000 | 1.000 | -2.1222408 | -1.1414115 | +0.9808 | 2.667 |
| 頭 | 135 | 22 | 51 [49, 54] | 1.000 | 1.000 | -1.8771183 | -1.0613688 | +0.8157 | 2.261 |
| 老 | 147 | 17 | 46 [44, 48] | 1.000 | 1.000 | -2.1222408 | -1.1624650 | +0.9598 | 2.611 |
| 絲 | 151 | 23 | 45 [43, 47] | 1.000 | 1.000 | -1.8345587 | -1.1839712 | +0.6506 | 1.917 |
| 兮 | 190 | 7 | 29 [28, 30] | 1.000 | 1.000 | -2.9331710 | -1.6114151 | +1.3218 | 3.750 |
| 貓 | 258 | 0 | 18 [17, 19] | 1.000 | 1.000 | -5.0126123 | -2.0681736 | +2.9444 | 19.000 |
| 寸 | 194 | 15 | 28 [27, 29] | 1.000 | 0.999 | -2.2400239 | -1.6453167 | +0.5947 | 1.812 |
| 燈 | 210 | 16 | 25 [24, 26] | 1.000 | 0.925 | -2.1793993 | -1.7545160 | +0.4249 | 1.529 |
| 戲 | 216 | 15 | 24 [23, 25] | 1.000 | 0.937 | -2.2400239 | -1.7937367 | +0.4463 | 1.562 |
| 夕 | 236 | 12 | 21 [20, 21] | 1.000 | 0.982 | -2.4476633 | -1.9215701 | +0.5261 | 1.692 |
| 幸 | 376 | 0 | 9 [8, 9] | 1.000 | 1.000 | -5.0126123 | -2.7100275 | +2.3026 | 10.000 |

Together 563 copies become 1,088: 525 more, 0.92% of her text.

**Left alone, and not used as controls (reported apart):**
- too rare but not reliable (R3): 唱 573/777, 青 135/185, 久 42/57, 女 33/46, 識 31/45, 很 28/39, 小 22/30, 草 8/12, 換 7/11, 繡 6/9
- reliable but gap below 9 (R2): 情 9/15, 漢 5/13, 姐 4/10
- perhaps too rare: 長 及 成 盡 少 穿 四 照 完 喊 盞; too common in hers: 個 63/47, 酒 30/20, 杯 22/16, 滴 14/9
- not judged by D36: 我 你 愛 來 的 也 年 一, the marks, `~`, ＊

**Controls:** the 324 in-line characters. Their 324 x 128 bias values stay bit for bit as they are. I do not renormalise the table: 525 extra
copies would lower every other entry by 0.0091, and that would touch the controls.

## Building the fork
`build_fork.py`: sha256 of the original must match; daughter.py, config.json and model.safetensors are copied to
`~/Projects/daughter-furnished/`; only the copy is edited. The new file keeps the original's data bytes except the 16 x 128 values above, and
its header gets the label "fork", the card and the parent's sha256. Gate: 30 of 31 tensors bit for bit equal to the original, and in `bias` 368 of
384 columns.

## Measurements
**(a) Census read-back** from the fork's file on disk: entry = exp(bias) x 57714/384, count = entry - 1. The 16 must read as designed, all others
as before.

**(b) What she writes.** Two arms, **stock** (original) and **fork**, the same 40,000 seeds each: 68000001..68040000 (used by no earlier run). Bare
`~`, 80 characters, temperature 0.85, ＊ blocked, pointer on: generate()'s defaults. 40,000 and not 300, because the original writes a cat in one poem
of 5,000. The batched writer is D53's (single precision, close throws written again in double) and must equal generate() on 20 seeds per arm.
- *Rate* = occurrences per 1,000 written characters. *Ratio* = fork / stock. Intervals are 95%, from 2,000 resamples of the seeds, the same for both arms.
- *Gain* of a character = ln(ratio) / change of its bias. 0: the word did not move. 1: its use grew by the factor its count did.

**(c) Cost.** Distinct bigrams per poem (D06, D24); share of characters inside dictionary words (D24's word cover, first 10,000 seeds); a blind read.

**The blind read (D24's scale, read apart).** The first 120 seeds whose two poems part within the first 40 characters. Side by side the first
differing character would give the arm away, because it is nearly always one of the 16. So all 240 poems are shown one by one, shuffled,
one twin in the first half of the sheet and the other in the second, a coin deciding which. Each gets D24's mark for a whole poem:
2 reads well (nearly all lines natural, they sit together; up to three odd lines forgiven), 1 almost (four or more odd lines), 0 broken (about half the
lines, or stuck). D24's conventions: a returning line is no fault unless the poem stops moving; `~`, line breaks and the cut-off last line are not
judged; 愛你 counts neither way. When all marks are written I guess the arm of every poem. Sheet, marks and guesses are locked by sha256 before any
rate is computed. The reader is me, a language model that knows the 16 characters. The script prints gates only until then.

## Verdict rules
- **M, the words move:** M1 the mean gain of the 16 characters has its interval above 0.5; M2 at least 13 of the 16 have a ratio with its interval above
  1; M3 all seven named anchors are among those.
- **C, the controls hold:** C1 the 324 in-line characters together have a ratio with its interval inside [0.98, 1.02]; C2 at most 16 of them (5%) have a
  ratio with its interval wholly outside [0.90, 1.10]. (With 40,000 poems tiny real shifts become visible, so "within noise" has to be a size, not
  a p value. Beside it: the same count for stock against 40,000 of D53's stock poems.)
- **B, the cost is bounded:** B1 distinct bigrams, fork minus stock, interval inside [-0.02, +0.02] (pointer off: +0.14, D24); B2 word cover, lower end
  above -0.012 (half of what temperature 1.0 costs, D24); B3 share of poems marked 2, fork minus stock over the 120 pairs, lower end above -0.15 (the bar of
  D11 and D24).

In this order:
1. BLOCKED: a gate fails.
2. REFUTED: the interval of the mean gain lies below 0.25, or fewer than 4 of the 16 move. Meaning: shaping the census does not move her.
3. SUPPORTED: M, C and B hold.
4. PARTIALLY SUPPORTED: anything else, naming the part that failed.

My odds: SUPPORTED 75%, PARTIALLY 24%, REFUTED 1%. M 97%, C 90%, B 85% (the read is the weak spot: 120 pairs carry about ±0.11).

## Planned, no weight in the verdict
- **S1, furnished or only unlocked?** For each of the 16: its rate in the fork against the 20 in-line characters whose count is nearest to its new count
  (rates in the fork as well). Below, inside or above their 10% to 90% range. The same for its old count in the stock arm. This is the graded form of "the
  vectors hold the room": a count is a seat, does the word fill it as ordinary words do?
- **S2, the cat.** Poems with a 貓 in both arms. On the first 4,000 seeds her exact odds at every step: mean and best rank before the first cat, expected cats
  per poem, lift after 的, and the same without its two tags (an instance in memory, no file). In the written cats: share after 的; 貓兒; where-words after it.
- **S3, set phrases.** 白髮 白頭 青絲 姊妹 妹妹 姊姊 貓兒: counts in both arms against what the single words' ratios would give.
- **S4, where the change comes from.** On those 4,000 seeds, chance of each character summed over the steps, for both models on both sets of pages. Direct
  part = fork model against stock model on stock pages. Rest = what the new pages add (echo and company).
- **S5, what gives way.** The largest gains and losses among the untouched characters; 你 against 妳 after 愛; the controls again without the three places after
  an edited character.
- **S6.** Poems that are the same to the letter in both arms; `~`, 愛你, repeated lines per poem; her entropy; how surprising each arm's poems are to the
  original model.
- **S7.** How blind I was; marks where I guessed wrong.
- Show, by rule and not by taste: the ten lowest seeds with a 貓 in the fork, the five lowest with 妹 or 姊, the five lowest with 白髮.
- `poem.txt`: the ritual poem (original, seed 20261225) and the fork's poem of the lowest main seed that holds a 貓, labeled fork.

Guesses: mean gain 1.22 (1.18 is the sampler's temperature alone); all 16 move; 貓 in one fork poem of 170, 幸 in one of 430; in-line characters together 0.994, six
of them outside ±10%; distinct bigrams +0.002, word cover +0.001, read-well share -0.02; 25% of first cats after 的, 貓兒 under 3% of cats; 貓 and 幸 below their
peers' range, 髮 and 絲 above it; 白髮 7 times as often; I guess the arm right for 0.65 of the poems.

## Gates (abort on failure)
1. Original weights: sha256 before the copy and at the very end; modification time unchanged. 2. D36's table comes out again (done: 368 of 368). 3. The fork's
file differs from the original in the 16 bias columns only. 4. Batched writer = generate() on 20 seeds per arm. 5. This file above "Deviations" keeps the
sha256 in `prereg-stamp.txt`.

## Files
design.py/.txt/.json, place-vs-read.tsv, build_fork.py/.txt, analyze.py -> output.txt, stock-poems.jsonl.gz, fork-poems.jsonl.gz (every line labeled), sheet.txt,
ratings.txt, guesses.txt, verify.py -> verify.txt, index_line.txt, poem.txt. No brief, no shared file: those are the parent's.

## Limits, stated up front
- One prompt, one temperature, 80 characters. The fork is not a daughter trained on the other version: she still never read a cat.
- D36 cannot tell counts from a hand-made list, nor which version came first. The levels are estimates of an order, not of a text.
- One reader, a language model, who wrote the predictions and knows the 16 characters.

## Deviations
- None at registration. Later ones get dated entries below, never silent edits.
- For the record, not a deviation: the dispatch lists daughter.py inside the weights folder. It lives one level up (`~/Projects/daughter-eim1/daughter.py`),
  so it is copied from there. I add one small file to the fork's folder, `FORK.md`, that says what it is.

- **2026-12-25 13:50 EST, before unblinding: the lock.** All 240 poems are marked (six batches of forty, 13:41 to 13:48 EST), then the arm of each guessed. No rate and no
  arm has been computed or seen; the scripts have printed gates only.
  - sheet.txt   acf42e0f2843ff03ad1a17eec98884176269c6ca3024856eb8bb6a6375af0af7
  - ratings.txt 857aa1353d19aa4262c3c44d6961308ebf38e2a1c8628fed926802e6d29d8a55
  - guesses.txt b3b73cfd902dd9a7af91fb0df0b95020f24bd284df43495a77d9d196a9695134
- **Same time: my marks drifted.** Of each forty poems, in the order of the sheet, I called 7, 17, 24, 29, 27, 24 "reads well". The sheet is shuffled, so my
  standard loosened; the poems did not get better. Twins sit in different halves and a coin chose which, so the drift adds noise to B3, and tilts it if the coin
  fell unevenly. B3 is judged as registered. I add one line to S7 of analyze.py: the same difference with both halves of the sheet weighing the same. It
  has no weight in the verdict. analyze.py was b4bfb07c7fce766c6a0eb9f95f16baf95ac3aa45fa61955e8d2fdc1451f95146 (stages 1 and 2), is now
  c83fa183cb646c9c5d0a65b8005a103e6a61202568f9bce324cd95a4cebdd40e; nothing else in it changed.
- **Same time: the scale.** I marked from its short form in my notes (2 reads well, 1 almost, 0 broken) and looked up the full wording above only after the last mark.
- **Same time: the guesses.** I called exactly 120 poems fork because I knew that number; 74 of them in the first half of the sheet, 46 in the second.
- verify.py, 57a4552c90e9d2e748f67b8eebe9346838bfb919611779e38b0fa976c7ce845e, was written at 13:39 EST, before any rate was computed.

- **2026-12-25 13:54 EST, after unblinding: the read was not blind.** I named the arm of 240 of 240 poems. The sheet gives it away: twins share their opening, and where they
  part the fork always writes one of the 16. Putting the twins in different halves does not help against a reader who still has the first half in view. By that rule the
  text alone tells the arm of 238 of 240. This is a flaw of my design. B3 cannot count as a blind comparison, whichever way it had come out.
  The verdict stays what the rules give: PARTIALLY SUPPORTED, B3 failed.
- **Same time: B3 was also too strict for 120 pairs.** With no cost at all it fails with chance 0.29. I had put B at 85%.
- **Same time: posthoc.py added** (no weight). Its output stands at the end of output.txt under its own heading; output.txt as analyze.py wrote it had sha256
  b30ed6984ce277d19a5622834580ebf6e23aa6e11082e888f95d7fff23da2619. A first version matched the twins one by one, got 105 of 120 right and stopped with an error before
  P2 to P4 were printed; the present one matches all pairs at once. sheet-key.tsv says which poems of the unlabeled sheet are the fork's.
- **2026-12-25 13:55 EST: one check of verify.py changed.** Its first run (verify-run1.txt) passed all checks but one, the interval of the mean gain: it held the
  delta method's symmetric [1.184, 1.284] against the bootstrap's [1.194, 1.302]. 貓 and 幸 stand only 6 times each in the stock poems, which makes the interval
  lopsided; without those two the methods agree. The check now uses a bootstrap of its own with the same tolerance. The point estimate (1.234)
  and M1 (bar 0.5) were never in question. No number of output.txt changed.
