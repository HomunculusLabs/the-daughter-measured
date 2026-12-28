---
tags: [daughter-eim1, brief, runner-astra]
---
# D137 — A second chance to copy the opening

## Verified

PARTIALLY SUPPORTED, 2/4. The stanza mark `~` gives the model a way to find the character that followed it. She often uses that address when she writes another `~`, but she can also use it at a full stop. The opening can survive even if she never writes `~` again.

Take `~春` (spring). Here are the starts of three greedy continuations, including the prompt. The edits below start on draw 2 and block only copying from the original 春, not reading it or writing 春 by other means.

| Copy rule | Beginning | Eventual refrain |
|---|---|---|
| Normal | `~春來了。春來了。` | `春來了。` |
| Block after 。 | `~春來了。~春來了。` | `春來了。` |
| Block after any character | `~春來了。~我也來。` | `我也來。` |

The first attempt fails in the middle row. The model writes `~` instead, then copies 春 one step later.

**What counted.** I tried every opening character X with equal weight, including signs and whitespace. At each draw the highest combined vocabulary and copy probability wins; ＊ is blocked on output. X survives only if it occurs in the shortest repeating unit after an exact return of the entire context at the same window slide phase. A stretch of repeated words is not enough. No paths were censored across 40 conditions and 15360 paths. The bare and marked first pages and refrains matched D88 on 768/768 inputs.

**A passed: length alone doesn't explain it.** For every prefixed prompt AX I also removed just the copy probability assigned to the original X, from the first draw until it left the window. Later instances remained copyable.

| Prefix A | X survives, intact | Original X copy removed |
|---|---:|---:|
| None | 7/384 | not tested |
| `~` | 107/384 | 6/384 |
| Line break | 63/384 | 6/384 |
| 。 | 27/384 | 6/384 |
| ， | 19/384 | 4/384 |
| 風 | 7/384 | 7/384 |
| 酒 | 5/384 | 5/384 |

The `~` lead over the mean of 風 and 酒 was 26.30 percentage points, above the 10 point bar. Those words are controls, not a sample of all possible prefixes.

**B passed: which position matters.** On the intact `~X` paths where X survived, deleting the original position's contribution at the first return of X would flip that choice in 102/107 cases. The position supplied a mean 0.086668 out of 0.118296 probability for X before masking, including other sources in the total.

Starting on draw 2 so both neighbors were available, removing the original X left 11 survivors. Removing the prefix instead left 103; removing the first generated character left 107 (9 lost, 9 gained). The target cost 96 net, 92 more than the worse control, above the 60 and 30 bars. This matched timing, not mass: the right neighbor actually received more summed copy probability on intact paths, 0.446592 versus 0.414278 on average.

The pointer looks up X partly by the preceding character. Replacing only that part of the original X's lookup key with the one for 風, leaving the actual prompt and copied labels alone, left 9/384 survivors. Keeping the first 3 draws unchanged and only then blocking the original X left 44/384. Early choices matter too: giving `風X` the first 3 draws from `~X` yielded 41/384; giving `~X` those from `風X` yielded 54/384.

**C failed on size, not on the existence of another route.** Of the marked survivors, 68 first returned immediately after a generated `~`, and 67 of those choices hinged on the original slot. But 30/105 ordinary-character survivors never generated `~` at any time. All 30 lost X when its original slot was disabled from the outset. Even a blanket ban on generating `~` left 79/384 survivors, 71 shared with stock. That ban changes many choices, not just copying.

The first return hinged on that slot without any earlier generated `~` in 35/107 cases, just below the predicted 1/3. Blocking it from draw 2 only after non-`~` characters cost just 7 net survivors, not the predicted 30. Blocking it only after `~` cost 70. The separate losses don't add up to the combined loss.

**Why the losses don't add up (post hoc).** Among ordinary survivors, 20 first copied X decisively after a generated 。 before any new `~`. Block the slot after 。 and 18 of them do what 春 did: write `~`, then X, and keep X in the loop. Block the slot everywhere from draw 2 and all 18 still write that `~` but change the very next choice and lose X. In the reverse test, none of the 67 decisive returns after `~` recovered X on the very next draw when blocked there.

The full stop really can use the stored `~` cue. On 355 ordinary pages at the first generated 。 with no X yet regenerated, changing only the stored predecessor key from `~` to 風 cut mean original-slot probability from 0.038235 to 0.005463 and X wins from 20 to 0.

**D failed: matching helps less than predicted.** I forced `A X 來了 C` and `A X 我的名字 C`, crossing every prefix with every later cue on 368 ordinary X's distinct from cues and bridge characters. At each later cue, a matching prefix beat the mean of the alternatives in raw copy probability to the original X (6/6 on both bridges). The mean advantages were 0.022226 and 0.011222, below 0.05. Matching wasn't always best. After 來了, `~` at both ends gave 20/368 eventual survivors; substituting a line break only at input gave 5/368, at both ends 27/368, and only at the later cue 20/368. These are forced histories, not natural frequencies.

All generated blocks replayed against stock forward with the corresponding edits. Weight hashes matched before and after. No registered deviations. `paths.jsonl` and `edges.jsonl` contain the paths and slide transitions; `probes.tsv` holds the cue grid. `routes.py` adds the separately labeled exploratory checks to `output.txt` after `analyze.py`.

## What it means

The first few choices steer the model, but they don't settle the refrain. A later lookup of the original opening often decides it. Repeating the exact cue is a common route and sometimes a backup, not a requirement. Counting marks in the final refrain would miss that backup. These results describe greedy decoding of this model, not how often sampled poetry repeats.

## Open questions

When the direct copy loses, does the extra `~` recover much of the opening's probability in ordinary sampled writing, or is that second chance mainly a consequence of always picking the winner?
