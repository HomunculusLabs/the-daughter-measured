---
tags: [daughter-eim1, brief, runner-astra]
---
# D180 — Does copying have to nominate its own winners?

## Verified

No. Even when the pointer neither wrote the poem nor chose which next characters to count, letting it copy while scoring flipped the winner from the frequency table to the dictionary. With cold pages and a cold next draw, the frequency table won 53.5787% of the time against the dictionary’s 37.1583%. Rescore the same options with copying and the dictionary wins 60.2639% against 26.8444%.

PARTIALLY SUPPORTED, 2/4 predictions. The flip survived, as did the extra gain on colder pages. But letting the pointer choose targets gave a large additional boost only when it had also written the page. Most of that boost came from giving more weight to repeats as a group, not from picking particular repeats.

### What a win means

For every possible next character, remove in turn the supplied character descriptions (dictionary), the output frequency bias (census), or the learned character vectors on input and output. Whichever deletion lowers raw log probability most wins, provided the loss is positive. Signs, ties and no-winner cases stay in the denominator. This measures sensitivity to a deletion, not authorship.

D115 gave the pointer a vote in choosing the targets even when it could not score them. Here we separated those jobs:

- Writer: generate 80 characters after `~`, warm (0.85) or cold (0.50), with or without copying. Use the same 800 fresh seeds across all writing conditions.
- Target weights: at each prefix, use either the intact vocabulary alone or the intact vocabulary plus copy pointer. Block ＊, apply the chosen next-draw temperature, and average over all candidates, not just the favorite. Freeze each set of weights for every scoring comparison.
- Scorer: read each prefix with and without copying, in the intact model and each deletion. Off removes all copy slots and renormalizes the vocabulary. On recomputes copying for every deletion. Deletion costs have no mask or temperature adjustment.

### How much more does scoring with copy help on cold pages?

Hold the next draw at 0.50. The history effect is the change in dictionary wins from warm to cold pages. The last column subtracts that change with scoring off from the change with scoring on. Brackets are marginal 95% intervals from 4000 resamples of whole paired seeds. Differences use unrounded values.

| Copy while writing | Copy in target weights | Dictionary wins, scorer off, warm → cold (%) | Scorer on (%) | Extra history effect from scoring with copy (points) |
|---|---|---:|---:|---:|
| Off | Off | 32.2316 → 37.1583 | 43.5907 → 60.2639 | +11.7465 [+11.3129, +12.1838] |
| Off | On | 31.0567 → 36.0742 | 47.3457 → 65.7459 | +13.3827 [+12.9040, +13.8764] |
| On | Off | 31.6084 → 35.1511 | 43.2597 → 56.9201 | +10.1176 [+9.2845, +10.9327] |
| On | On | 31.1414 → 33.3372 | 50.1281 → 69.9430 | +17.6192 [+16.4282, +18.8082] |

Both rows with vocabulary-only target weights clear the preregistered +3 point threshold. The flip is a change of scorer, not a claim that cooling alone changes the winner. With those weights on cold pages, the census led the dictionary by 16.4204 points without copying while writing and 19.8374 with it. Turning on copying for scoring reversed those leads to dictionary advantages of 33.4195 and 27.5842 points. The learned vectors trailed the winner in every one of those comparisons.

The same candidates actually changed sides. On pages written without copying, scoring with copy turned census wins into dictionary wins on 12.3989% of warm target weight and 24.2869% of cold weight. The reverse was 0.7486% and 0.6771%. The change in net switches was +11.9596 [+11.5351, +12.3915] points; all other transitions contributed -0.2131. On pages written with copying, net switches supplied +10.6451 [+9.8670, +11.4046] and the rest -0.5275. Both net contributions exceeded half the scoring effect, even with no pointer vote on targets.

### What the pointer adds by choosing targets

A repeat is any character already in the visible prefix, including the prompt. It need not have been copied. For each prefix, we split the change in the scorer’s advantage into moving probability between firsts and repeats, and redistributing it within each group. We averaged the two possible orders of those changes, then subtracted warm-page contributions from cold-page contributions. Firsts keep their relative weights: none can get direct copy probability.

| Copy while writing | Added effect of copy in target weights (points) | More weight on repeats | Different weights among repeats |
|---|---:|---:|---:|
| Off | +1.6363 [+1.4487, +1.8346] | +1.7344 [+1.6235, +1.8451] | -0.0982 [-0.2477, +0.0569] |
| On | +7.5016 [+6.5788, +8.4348] | +5.8718 [+5.2298, +6.5336] | +1.6298 [+1.1053, +2.2105] |

Only the copy writer clears +3 points here. The difference between writers was +5.8653 [+4.9599, +6.8075]. Repeat mass beat reweighting within repeats for both writers, even taking either order separately. The near-zero within-repeat result for the no-copy writer hides a cancellation: reweighting added +3.1528 points on warm pages and +3.0546 on cold pages.

With next-draw weights held warm at 0.85 instead, the scoring effect still survived without pointer nominations. It rose from +7.4904 to +10.3247 points when the pointer got a vote on pages written without copying, and from +6.2343 to +14.7137 on copy-written pages. The corresponding mass versus within-repeat contributions were +3.0068 versus -0.1726 and +7.0305 versus +1.4490.

### What she actually wrote

With copying off throughout, the census kept the lead. On actual warm → cold emissions it won 51.3906% → 53.6266%; the dictionary won 35.6344% → 37.1578%, a gain of +1.5234 [+1.0734, +1.9797] points (expected +1.4756). Rescoring those same emitted characters with copying gave the dictionary 43.3766% → 60.4172%, a gain of +17.0406 [+16.3968, +17.7016] (expected +16.7193). This comparison cools both the history and the next draw.

The full-page seed replay matched 256000 of 256000 draws, direct generation matched 8 of 8 checks, and the identical-prompt control gave zero discrepancy. The weight and preregistration hashes held. No protocol deviations. `output.txt` records the cells, transition counts as probability shares, paired intervals, precision and checks; `pages.jsonl.gz` and `seeds.tsv.gz` preserve the texts and per-seed measurements.

## What it means

The vocabulary already offers plenty of repeats. On cold pages written without copying, it gave repeats 75.0182% of the cold draw. A scorer allowed to copy can still support those characters after their usual frequency advantage is gone. In this setting, turning on scoring cut the mean cost of losing the census from 1.9685 to 0.8598 nats; losing the dictionary went from 1.4781 to 1.3059. The dictionary won more often even though losing it got cheaper too.

There are two different comparisons here. The scorer can flip the winner without choosing the target. Letting it also choose the target changes how often we count a repeat, especially on pages it helped write. The split explains that extra boost, not the entire effect of colder histories. It does not show that any way of assigning copy probability to earlier characters would work equally well.

## Open questions

On cold pages, the vocabulary alone put less probability on repeats after copy-enabled writing than after no-copy writing (69.1099% versus 75.0182%). With the pointer voting, the order reversed (86.3227% versus 82.4385%). Does a copying writer leave fewer different characters available to repeat, or does it leave contexts where the vocabulary prefers something new?
