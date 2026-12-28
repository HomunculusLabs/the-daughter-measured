---
tags: [daughter-eim1, brief, runner-astra]
---
# D160 — Did hiding the punctuation make the original poems look worse?

## Verified

Restoring the punctuation and layout did not give the original poems a clear advantage. The direction of the effect is **UNRESOLVED**, but both planned estimates exclude a shift as large as the one that prompted this test. Preserving the signs did make the source easier to identify by a simple rule.

**What prompted the test.** D68 compared the original Chinese poetry model (stock) with a copy (fork) in which only the baseline odds of 16 characters rose. An interrupted reread tried to hide clues by printing □ at any position where *either* version had a suspected cue. For example, if stock had 。 where the fork had 妹, both became □. The boxes lined up, but the losses did not.

I reconstructed the interrupted draft’s sheets and checked its locked marks against the archived texts. In the main sample, the mask hid **144 signs in 94/240 stock poems**, versus **14 in 14/240 fork poems**. The fork trailed by 2.50 percentage points with the mask and 10.42 points on a second, fully unmasked reading. That change of **-7.92 points** is a benchmark, not a randomized result or the verdict of the filed reread.

**New test.** Restore only punctuation, spaces, line breaks and stanza marks under boxes. Leave every hidden word hidden. If this helps stock more, the fork-minus-stock gap in the share reading well should move **down**. We tested 400 unused seeds where the versions diverged within the first 40 draws. We sampled 200 where either version would lose a sign and 200 where neither would. The first group was 2332/5702 (40.90%) of the eligible unused seeds, so the overall estimates weight it accordingly.

Four isolated Astra graders saw no intervention history. Across readers each seed appeared in all four version × display combinations, randomly assigned; each reader saw just one. Each block of 40 balanced version, display and whether either text would lose a sign. D24 grades: 2 reads well, 1 almost, 0 broken or stuck. These are counts of 2s:

| Would either lose a sign? | Stock, boxes | Stock, signs kept | Fork, boxes | Fork, signs kept |
|---|---:|---:|---:|---:|
| Yes | 26/200 | 22/200 | 29/200 | 27/200 |
| No (negative control) | 16/200 | 14/200 | 16/200 | 17/200 |

**Change in the gap**, percentage points with 95% intervals:

- Primary: **+0.61 [-0.95, +2.17]**. When a manuscript looks identical under both display rules, we count its display effect as zero rather than treating differences between readers as effects. Among manuscripts that actually changed, stock went from 25/187 to 21/187 top marks and fork from 3/16 to 2/16. The fork subset alone is too small for a precise estimate.
- Counting all judgments without that assumption: **+1.30 [-1.58, +4.17]** overall; **+1.00 [-4.23, +6.23]** where either version could change. The negative control gave **+1.50 [-1.76, +4.76]** despite identical displays within each version (randomization p=0.562500).

Intervals keep each randomized group of 4 seeds together and describe this reader panel. The planned minimum detectable interaction at 80% power was 4.723 points for the primary estimate, 11.391 for the unrestricted check, assuming a 0.20 top-grade rate and uncorrelated rating noise. The primary bootstrap interval was [-1.02, +2.25].

**Could readers tell?** Only after all 1600 grades were locked did four fresh Astra sessions make 1600 guesses without the edit history. Weighted accuracy went from 49.69% to 48.90%, a change of **-0.79 points [-5.75, +4.16]**. Yet the preregistered rule “any □ means fork, otherwise stock” rose from **50.00% to 53.89%** across both versions of all 5702 eligible seeds, and to 59.52% where either version lost a sign. Restoring a stock full stop sometimes removes the last box. That is a real clue, not evidence that the graders used it.

The allocation and sheets replayed exactly. All grades and guesses were present. Short text receipts matched for 1596/1600 grades and 1597/1600 guesses. We retained the marks as registered; dropping groups with a grade receipt error gave +0.65 [-1.01, +2.31]. Direct generation matched 12 of 12 checks; both weight hashes held. See `output.txt` and `ledger.tsv`.

## What it means

The unequal erasure was real, but restoring those signs alone did not reproduce the old swing. This does not establish zero effect, explain that reader’s change of mind, or show that vocabulary was responsible. The old second pass restored words too, exposed clues and repeated familiar poems. This experiment had no intact-text comparison and tested selected early divergences, not ordinary generation or human readers.

## Open questions

Would the same intact poem get a different mark if the reader had already seen it with boxes? Comparing a masked preview, an intact preview and an unrelated poem before the same final reading could separate the effect of revealing hidden material from simple familiarity.
