---
tags: [daughter-eim1, brief, runner-astra]
---
# D172 — 不想的: more chances to stop, less likely to take them

## Verified

**PARTIALLY SUPPORTED, 1/4.** Put 不, 沒 or 別 before 想 and, on average, the Daughter is more likely to write 的 followed by a stop than with either comparison list. But give her the 的 yourself and she’s **less** likely to stop there. She reaches 的 so much more often that both things can be true. This reversal held for 9/9 tested verbs against each list, even without direct copying. It did not generally hold against leaving the slot empty.

I used 384 different poem openings ending at a boundary, none a prefix of any poem used in D100 or D105. On every opening I supplied 我 and 你 in turn, then a blank or one modifier, then a verb. The trio is 不沒別; the original list C is 也還又只真再 and the replacement B is 都就很曾總更. Subjects and members of each list count equally, even for awkward prompts such as 我別想. The lists match length, not usage. These are model probabilities at temperature 1 with ＊ blocked, not counts of the phrases in poems.

**After supplied 想.** The first column asks whether she writes 的. The next columns require her to write the whole continuation, multiplying probabilities on each prompt before averaging. Only the last column supplies 的 on every prompt. Stops are 。？！, newline or `~`; commas and spaces count separately. Noun starts are a fixed list including 名聲歌花夢人心, not parses.

| Insert | 的 | 的 + stop | 的時候 | 的 + noun start | Stop given supplied 的 |
|---|---:|---:|---:|---:|---:|
| Blank | 4.470% | 1.689% | 0.776% | 0.416% | 36.367% |
| C | 4.424% | 2.245% | 0.417% | 0.377% | 50.105% |
| B | 5.595% | 2.507% | 0.872% | 0.462% | 44.515% |
| 不 | 10.683% | 3.822% | 1.933% | 1.325% | 34.969% |
| 沒 | 6.808% | 3.134% | 0.820% | 0.744% | 45.381% |
| 別 | 9.257% | 3.023% | 1.707% | 1.284% | 32.177% |
| Trio | 8.916% | 3.327% | 1.487% | 1.118% | 37.509% |

**What passed.** D105's exploratory lead repeated: 的 contributed most to separating the trio from C after 想 (rank 1, +0.012349 on the between-minus-within total variation score), but ranked 4 against B, behind 你, 起 and 。. The gain in 的 vs C was +4.492 percentage points [+4.350, +4.635], or +5.102 without the copy pointer. Entry alone does not identify negation: 21/220 trios made only from the comparison lists also beat the remaining C members by more than two points on both readings.

**What failed.** Brackets show 99% marginal intervals from 5000 paired resamples of whole openings within original subject strata, not uncertainty over the choice of words. All changes below are in percentage points unless given as shares.

- No dominant noun path. Of the extra probability after 想 vs C, 24.088% went to stops, 2.778% to pauses, 28.233% to time starts, 16.496% to noun starts and 28.404% to other Han characters (including pronouns). No class cleared the required third. Exact 的時候 alone gained +1.069 points [+1.020, +1.121], close to the +1.082 for all immediate stops. 名字, 聲音, 眼淚 and 花兒 together gained +0.232. This is not a size-matched test of noun vocabulary.
- The continuation did not stay within ±3 points. With 的 supplied, stopping fell -12.596 points [-12.867, -12.324] vs C and -7.006 vs B, but rose +1.142 vs blank. Without copying those differences were -12.931, -7.562 and +1.160. The trio average hides exceptions: 沒 alone was +0.866 vs B. With C as reference, exact 時候 gained +6.112 points and noun starts +3.582 after supplied 的.
- The predicted noun pattern transferred to 0/8 other verbs, not the required 5/8. Yet the increase in 的 itself cleared half a point on both readings for 8/8: 愛疼忘記見唱來去. The gain was larger for 去 (+7.030) than 想. With C as reference, time starts took the largest gain and more than a third for 愛疼見; stops did so for 記. Against blank the stop reversal held for just 2/9 verbs at temperature 1.

## What it means

After 想, comparing the trio to C and splitting the interaction evenly, the contribution from writing 的 more often was +1.948 points on the joint stopping path. The contribution from what follows it was -0.866. This is probability accounting, not a claim about a particular circuit. Starting one step earlier also matters: if she must write 想 too, the trio's advantage over B for 想的 plus a stop becomes -0.009 points.

**Exploratory check.** Among continuations restricted to a Han character immediately after supplied 想的, the trio's advantage for exact 時候 was +5.611 points vs C but -2.564 vs B. There is no control-independent preference for “when.”

**What she wrote unprompted.** In 100000 separate D81 archive poems at temperature 0.85, 53 instances of 不想的, 沒想的 or 別想的 occurred in 48 poems. Of 52 with a next character, 25/52 stopped immediately, 12/52 continued 時候 and 2/52 had a listed noun start. All 12 time cases were 不, with repeats. Only 9 instances had the boundary and 我/你 frame of the experiment, all 不. These are sparse, uneven observations, not a matched test.

The same poem has `我也想的。~我也想的時候。` A stop could leave an implied object (“what I think”) or end an assertion. `我不想的時候。` could be a fragment (“when I don’t want to…”), not a complete temporal clause. `我的名字。我的名字。我不想的名字。` looks like a noun continuation, but the noun is already repeating. And `你不想的你。` puts a possible referent in the residual group. No spelling here settles a grammatical judgment.

Reproduce with `dpy analyze.py` then `dpy addendum.py`. The latter adds the Han-only check, direction counts, extra extracts and flat-prompt checks. All 5760 checked values agreed with stock and copy-subtracted calculations to within 8.882e-16 maximum absolute error. Weights and preregistration hashes stayed unchanged.

## Open questions

Does the modifier change what the model carries forward through the verb, or does the model look directly back to the modifier at 的? The reversal survives removal of the copy pointer; that still leaves both routes through attention.
