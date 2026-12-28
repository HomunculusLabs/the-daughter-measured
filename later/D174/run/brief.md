---
tags: [daughter-eim1, brief, runner-astra]
---
# D174 — Which copy of 盈? What survives when the cues look alike

## Verified

**SUPPORTED for dictionary neighbours, not a general exact-match rule.** When the same character appeared twice on a page, its stored state often helped the Daughter pick the occurrence that followed the current cue. That worked even for close neighbours in her dictionary. But for 裏 and 裡, the only Chinese character pair with completely identical entries, the score tilted slightly **away** from the match. The shared-entry punctuation gave mixed answers.

**What counts as a win.** On the first test page I planted 遍盈 and 片盈. I ended the page once with 遍 and separately with 片. A strict win requires 遍 to prefer the first 盈 and 片 the second, head to head. I then exchanged just the historical 遍 and 片 and reversed the scoring labels. On this page both endings preferred the later 盈 in both arrangements. The relative scores still moved toward the match on average. That is why we need both a score and a win test.

The copy pointer normally scores a slot using both its predecessor and the slot’s own stored vector, called a key. I removed the direct predecessor term only, keeping the distance bias and all earlier attention intact. Following D104, I took half the difference between the two endings’ slot preferences. To isolate the key contribution K, I held the ending’s query fixed, exchanged just the target keys between histories, and took half the change, oriented and averaged both ways. Positive K favours the matching predecessor. The sham repeats the same cues when they instead precede other, different characters, still scoring the original target slots. Repeating the other cues on the same page gives the same pooled sham means in the complete paired panels.

| Cues | K, nats | Sham K | Both win, direct term off vs sham | Excess, percentage points [95% interval] | Stock both win vs sham |
|---|---:|---:|---:|---:|---:|
| Nearest Han | 0.088975 | -0.000421 | 15.875% vs 5.219% | +10.655 [+7.693, +13.939] | 43.229% vs 8.040% |
| Distant Han | 0.340546 | -0.004297 | 45.497% vs 19.716% | +25.781 [+20.414, +31.217] | 91.678% vs 40.484% |
| 裏 / 裡 | -0.007377 | -0.001925 | 2.734% vs 2.148% | +0.586 [-1.172, +2.344] | 7.227% vs 3.711% |
| 裏 / 曾, matched control | 0.195141 | -0.001203 | 26.953% vs 9.766% | +17.188 [+13.477, +20.898] | 87.500% vs 32.812% |
| All pairs within `~ 。 ⏎ ？ ！` | 0.034012 | 0.003825 | 7.500% vs 5.156% | +2.344 [-0.234, +4.844] | 43.984% vs 17.891% |
| Comma `，` / space | -0.062620 | 0.000485 | 0.781% vs 6.250% | -5.469 [-9.375, -2.344] | 30.469% vs 10.938% |

**How close?** On 64 fresh edited backgrounds I used 72 disjoint pairs, each a nearest neighbour for at least one member by cosine over all 128 descriptor rows among positive-count, non-twin Han. Re-pairing the same 144 cues inside 36 quartets gave the distant controls. The counts inferred from the output bias matched exactly in aggregate; the largest ratio at a replaced endpoint was 1.083333. Mean cosine was 0.853224 vs -0.049145. Nearest does not mean identical: the low end was 0.459002. Even the 37 pairs identical on the first 96 tag rows had a mean K advantage over sham of 0.079497 nats, descriptively; their sound entries still differ.

The nearest K advantage was **0.089396 [0.068362, 0.112047]** nats. Resampling pages alone gave [0.084564, 0.094548], distinct pairs alone [0.072411, 0.107837]. The main intervals cross whole quartets with whole pages, preserving both histories and trades, using 4096 bootstrap draws. The point advantage was positive for 70 of 72 pairs. The strict advantage also survived holding each query fixed across both key histories: +10.726 points [+7.744, +14.044]. Requiring both wins before **and** after the swap left just 178 of 4608 pair-pages vs 24 sham. Distant cues gained another 0.255447 [0.180867, 0.332613] nats over nearest after sham correction.

**The exact entries.** These are fixed sets, with page intervals, not new independent alphabets. On 256 backgrounds, 裏 / 裡 gave K [-0.008349, -0.006343] and a sham-adjusted margin of -0.005452 [-0.007982, -0.002840]. Positive matching is REFUTED for this pair; a strict benefit is unresolved. The stock margin was positive at 0.095907. Replacing 裡 with 曾 changes the estimated count from 47 to 49.

For the 10 pairs of the five signs, PARTIALLY SUPPORTED: K above sham by 0.030187 [0.021214, 0.038605]. This stayed positive omitting any sign’s focal pairs, but the strict gap fell to 0.000000 without `~` pairs. Comma vs space went the other way: K [-0.070647, -0.055270]. Pooling all 11 sign pairs gave a K advantage of 0.021706 [0.013474, 0.029475], but resampling overlapping pairs as well as pages gave [-0.006570, 0.055272] as a sensitivity check. Sign backgrounds were especially artificial: enforcing unique cues replaced an average of 14.350000 other signs on the main sign panel, versus 0.213108 other cue occurrences for Han neighbours.

**What the first attention head passed on.** At each target I changed only the message L0H0 received from one position back. I swapped the predecessor’s individual learned input, its fixed card translated through the learned input map, or both. Each hybrid was normalized again. I froze the true query, routing and all other head writes, recomputing only local feed-forward steps and normalizations. Transfer is half the loss of matching margin under exchange. Averaging the two swap orders splits that transfer, not the whole key effect.

| Transfer over sham, nats | Individual input | Translated card | Combined |
|---|---:|---:|---:|
| Nearest | 0.037482 [0.028544, 0.047502] | 0.018005 [0.011208, 0.025447] | 0.055487 |
| Distant | 0.023739 [0.010164, 0.037251] | 0.197567 [0.144248, 0.254366] | 0.221306 |

The distant increase in card transfer was 0.179562 [0.128535, 0.234301] nats. The split depends on how the same inputs are written down. Assigning everything a linear map of the cards can express to the card side still left 0.029587 [0.021653, 0.038068] nats of nearest transfer in the remainder. For identical cards the card exchange itself changed nothing. The unadjusted one-back transfer was -0.003361 for 裏 / 裡 and -0.010799 for the five signs, despite the latter’s positive overall K.

**Checks.** Stock score and win controls passed in each reported panel. Giving both targets just the bare character key yielded zero margin and no strict wins. Of 88064 forced endings, 1280 were checked against both stock and a separately cut forward pass; errors were below 1e-9. Weights and protocol hashes held during execution. Before the first run I clarified how to balance sham labels so the nearest neighbours in the distant control would not always be scored backwards. Reproduce with the campaign `dpy` on `analyze.py`, then `receipts.py` for the scalar checks and illustration. `pair_means.tsv` and `intervals.tsv` carry the detailed results.

## What it means

The follower retains more than a broad dictionary category. Even equal entries can leave different traces, but a difference does not guarantee a preference for the right occurrence. The direct pointer term can favour a match that the indirect route opposes. This experiment tests which slot wins, not which character gets written: both slots would emit 盈 in the example.

## Open questions

Why does the one-back message oppose matching on average for the five signs while the full key favours it? Does that disagreement survive when ordinary punctuation repeats are left in the background?
