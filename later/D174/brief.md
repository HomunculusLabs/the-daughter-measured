---
tags: [daughter-eim1, brief, runner-astra]
---
# D174 — Which copy of 盈? What survives when the cues look alike

## Verified

**SUPPORTED for dictionary neighbours, not a general exact-match rule.** We compared two designated positions holding the same character. Even without the copy pointer’s direct view of the preceding character, the mean score favoured the position that followed the repeated cue. That held for close neighbours in the dictionary, but the tilt often wasn’t enough for both cues to win. For 裏 and 裡, the only pair of Han characters with completely identical dictionary entries, the mean score tilted slightly **away** from the match. Shared-entry signs gave mixed answers.

**What counts as a win.** On the first test page the planted sequences were 遍盈 and 片盈. We ended the page once with 遍 and separately with 片. A strict win required 遍 to favour the 盈 at slot 27 over the one at 66, and 片 to favour 66 over 27. Then we exchanged just the historical 遍 and 片 and reversed the scoring labels. With the direct term off, both endings preferred slot 66 over 27 in both arrangements, although the average score contrast favoured matching. A strict win requires both choices to go the right way in the same arrangement.

**Why the two slots matter.** Other copies were allowed. The verifier counted 13 occurrences of 盈 on that page: the two targets were the third and twelfth, with slots numbered from zero. Slot 76 actually scored highest among the 盈 copies for both endings in both arrangements with the direct term off. In the nearest panel, 4484 of 4608 pair-pages had additional copies of the target character. These checks describe the sample, not extra decision tests.

**How we isolated the stored trace.** The pointer normally scores a slot using both its predecessor and the slot’s own stored vector, called a key. We removed the direct predecessor term only, keeping the distance bias and earlier attention intact. Following D104, the matching margin is half the difference between the endings’ preferences for one designated slot over the other. To isolate the key contribution K, we held the ending’s query fixed, exchanged just the target keys between histories, and took half the change, oriented and averaged both ways. Positive K favours the matching predecessor.

In the sham, the same cues instead preceded two different characters elsewhere on the page. We repeated those cues as endings and still scored the same two target positions. Using the other cues as sham endings on the original page gives the same pooled sham means in the complete paired panels. Rates below average over the original and exchanged arrangements. Each percentage-point gap is computed before rounding.

| Cues | K, nats | Sham K | Both cues win, direct term off vs sham | Excess, percentage points [95% interval] | Stock both win vs sham |
|---|---:|---:|---:|---:|---:|
| Nearest Han | 0.088975 | -0.000421 | 15.875% vs 5.219% | +10.655 [+7.693, +13.939] | 43.229% vs 8.040% |
| Distant Han | 0.340546 | -0.004297 | 45.497% vs 19.716% | +25.781 [+20.414, +31.217] | 91.678% vs 40.484% |
| 裏 / 裡 | -0.007377 | -0.001925 | 2.734% vs 2.148% | +0.586 [-1.172, +2.344] | 7.227% vs 3.711% |
| 裏 / 曾, matched control | 0.195141 | -0.001203 | 26.953% vs 9.766% | +17.188 [+13.477, +20.898] | 87.500% vs 32.812% |
| All pairs within `~ 。 ⏎ ？ ！` | 0.034012 | 0.003825 | 7.500% vs 5.156% | +2.344 [-0.234, +4.844] | 43.984% vs 17.891% |
| Comma `，` / space | -0.062620 | 0.000485 | 0.781% vs 6.250% | -5.469 [-9.375, -2.344] | 30.469% vs 10.938% |

**How close?** On 64 fresh edited backgrounds we used 72 disjoint pairs, each a nearest neighbour for at least one member by cosine over all 128 descriptor rows among positive-count, non-twin Han. Re-pairing the same 144 cues inside 36 quartets gave the distant controls. Counts inferred from the output bias matched exactly in aggregate; the largest ratio at a replaced endpoint was 1.083333. Mean cosine was 0.853224 vs -0.049145. Nearest does not mean identical: the low end was 0.459002. Even the 37 pairs identical on the first 96 tag rows had a mean K advantage over sham of 0.079497 nats, descriptively; their sound entries still differ.

The nearest K advantage was **0.089396 [0.068362, 0.112047]** nats. Resampling pages alone gave [0.084564, 0.094548], distinct pairs alone [0.072411, 0.107837]. The main intervals cross whole quartets with whole pages, preserving both histories and trades, using 4096 bootstrap draws. The point advantage was positive for 70 of 72 pairs. The strict advantage also survived holding each query fixed across both key histories: +10.726 points [+7.744, +14.044]. Requiring both wins before **and** after the swap left just 178 of 4608 pair-pages vs 24 sham. Distant cues gained another 0.255447 [0.180867, 0.332613] nats over nearest after sham correction.

**The exact entries.** These are fixed sets, with page intervals, not new independent alphabets. On 256 backgrounds, 裏 / 裡 gave K [-0.008349, -0.006343] and a sham-adjusted margin of -0.005452 [-0.007982, -0.002840]. Positive matching by score is REFUTED for this pair; a strict benefit is unresolved. The stock margin was positive at 0.095907. Replacing 裡 with 曾 changes the estimated count from 47 to 49.

For the 10 pairs of the five signs, PARTIALLY SUPPORTED: K above sham by 0.030187 [0.021214, 0.038605]. This stayed positive omitting any sign’s focal pairs, but the strict gap fell to 0.000000 without `~` pairs. Comma vs space went the other way: K [-0.070647, -0.055270]. Pooling all 11 sign pairs gave a K advantage of 0.021706 [0.013474, 0.029475], but resampling overlapping pairs as well as pages gave [-0.006570, 0.055272] as a sensitivity check. Sign backgrounds were especially artificial: enforcing unique cues replaced an average of 14.350000 other signs on the main sign panel, versus 0.213108 other cue occurrences for Han neighbours.

**What the first attention head passed on.** At each target we changed only the message L0H0 sent from one position back. We swapped the predecessor’s individual learned input, its fixed card translated through the learned input map, or both. Each hybrid was normalized again. We froze the true query, routing and all other head writes, recomputing only local feed-forward steps and normalizations. Transfer is half the loss of matching margin under exchange. Averaging the two swap orders splits that transfer, not the whole key effect.

| Transfer over sham, nats | Individual input | Translated card | Combined |
|---|---:|---:|---:|
| Nearest | 0.037482 [0.028544, 0.047502] | 0.018005 [0.011208, 0.025447] | 0.055487 |
| Distant | 0.023739 [0.010164, 0.037251] | 0.197567 [0.144248, 0.254366] | 0.221306 |

The distant increase in card transfer was 0.179562 [0.128535, 0.234301] nats. The split depends on how the same inputs are written down. Assigning everything a linear map of the cards can express to the card side still left 0.029587 [0.021653, 0.038068] nats of nearest transfer in the remainder. For identical cards the card exchange itself changed nothing. The unadjusted one-back transfer was -0.003361 for 裏 / 裡 and -0.010799 for the five signs, despite the latter’s positive overall K.

**Checks.** Stock score and win controls passed in each reported panel. Giving both targets just the bare character key yielded zero matching margin and no strict wins. Of 88064 forced endings, 1280 were checked against both stock and a separately cut forward pass; errors were below 1e-9. Weights and protocol hashes held during execution. A dated pre-run clarification balanced sham labels so nearest neighbours in the distant control would not always be scored backwards. The original run used the campaign `dpy` on `analyze.py`, then `receipts.py` for scalar checks and the illustration. `pair_means.tsv` and `intervals.tsv` contain the detailed results.

## What it means

The follower retains more than a broad dictionary category. Even equal entries can leave different traces, but a difference does not guarantee a preference for the right occurrence. The direct pointer term can favour a match that the indirect route opposes. The experiment tests a contest between two designated slots, not which occurrence wins across the page or which character gets written. Either target would copy 盈 in the example.

## Open questions

Why does the one-back message oppose matching on average for the five signs while the full key favours it? Does that disagreement survive when ordinary punctuation repeats are left in the background?

## Verification

- Corrected the sample description: two slots were designated, not necessarily the only copies. The verifier’s `target_slots.tsv` records the other occurrences. The original preregistration explicitly allowed them.
- Corrected “first” and “second” 盈 to the actual planted positions and distinguished the later target from the highest-scoring 盈. The index and follow-up now specify the head-to-head comparison.
- Clarified the strict-rate denominator and the distinction between winning in an arrangement and winning in both arrangements. No reported result or registered verdict changed.
- Separate same-engine replay regenerated all 256 templates and checked 792576 stored score differences, all 160 pair-role rows and 2300 interval rows. The original experimental artifacts matched and needed no data correction. Verifier receipts: `replay.py`, `reduce.py`, `illustration.py` and `output.txt` in the D174-v run.
