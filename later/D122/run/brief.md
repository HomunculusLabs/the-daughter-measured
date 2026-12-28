---
tags: [daughter-eim1, brief, runner-astra]
---
# D122 — When two earlier full stops disagree

## Verified

The model can copy an older line break even while its attention head looks more at a newer stanza break. The surprise is when the head helps. Its earlier writes make the newer example less competitive. Its write at the final full stop pushes the other way.

PARTIALLY SUPPORTED, 1/5. Only the prediction about matching words passed. The older break did not win the head's attention as predicted, the pointer followed neither a simple latest-example nor a majority rule, and both predictions about steering through the final query failed.

### Which example wins?

N means a full stop followed by a newline (。⏎); T means a full stop followed by a stanza mark (。~). Read left to right, oldest first. At a final 。 I measured where head L1H1 looked and where the copy mechanism, or pointer, aimed. Each column is the newline's mean share among the marked slots immediately after earlier full stops. Above 0.5 means N wins. These are not probabilities of writing a newline.

Short gap, no repeated ending:

| Earlier examples | L1H1 attention | Conditional copy |
|---|---:|---:|
| NT | 0.46552 | 0.56822 |
| TN | 0.85862 | 0.85279 |
| NNT | 0.59772 | 0.72073 |
| NTT | 0.17000 | 0.27001 |
| TNT | 0.56431 | 0.64935 |
| TTN | 0.64803 | 0.70349 |

The same lone newline lost when oldest but beat both stanza marks from the middle. Even with the latest sign and counts fixed, NTT and TNT gave different winners. With another stanza mark, the pointer's newline share ranged from 0.17185 in NTTT to 0.61396 in TTTN.

In NT the marked slots took 0.28224 of all head attention and 0.51299 of all copying. Position scores alone favored the newer T (N shares 0.36790 and 0.41388). Removing only each reader's final distance term gave 0.59553 and 0.64877. Flattening the head's term but leaving the pointer's intact barely changed copying toward N (0.57339). Moving both cues farther back instead gave 0.53869 and 0.65822; this changed intervening text too. With vocabulary and all copy slots included, the short NT page still favored writing T over N on average (0.16704 vs 0.13641).

### When the head helps the older example

The pointer compares a query made now with keys built from earlier text. I removed or restored only L1H1's contribution to one side at a time, recomputing the downstream feed-forward step and normalization, keeping the other side, labels and vocabulary scores fixed.

- NT, keys frozen: restoring the final write to the query moved older N from 0.59532 to 0.56822, a loss of 0.02710. It flipped 0/256 winners toward N and 9/256 away. A direct +1 nat score bonus could flip 38/256 toward N. The test had room to detect a rescue.
- NT, query frozen: restoring L1H1 to the keys moved N from 0.48865 to 0.56822, a gain of +0.07957 [+0.07639, +0.08278]. With neither path it had 0.49172. The separate gains are not additive. Sending only the final write into keys cannot change past slots; that control held.
- Borrowing just the final write from the reversed order was not a reliable way to favor the older sign. The query patch shifted it by -0.02722 in NT and +0.00848 in TN, averaging -0.00937. The corresponding key-only transplant averaged -0.01991. Both scored query tests also missed their length-matched random-direction bars.

Exploratory switch counts and localization: restoring the keys flipped 89/256 NT frames toward N, none away; 42/256 crossed from below 0.48 to above 0.52. The pointer score rose only +0.01517 nats for N but fell -0.31348 for T. Most of that fall (-0.25995) came from the head's write at the full stop just before T, which supplies part of the following slot's key. That stop cannot yet see T. This is evidence about the history it carries, not recognition of the upcoming sign.

A minority can benefit too. In TNTT, restoring keys flipped 35/256 toward the lone earlier N, none away, with 6/256 crossing the stricter margin. It still lost on average (0.43154). In NTT the key gain was +0.03378 with no flips. The query can help a recent minority: in TTTN it flipped 7/256 toward N and 1/256 away.

### Repeating the words

I exchanged the earlier phrases so that the same final five characters repeated the older rather than the newer lead-in. The final wording, separator order and character counts stayed fixed. Averaging NT and TN, the older sign gained +0.08962 [+0.07901, +0.10058] of conditional copying, against -0.00019 [-0.01564, +0.01495] of head attention. The pointer gain held in each order (+0.12133 and +0.05792) and at the longer gap (+0.11279 pooled).

Exploratory control: letting either phrase be the final one gave +0.08684 for copying and +0.00172 for attention. With neither phrase repeated, the same earlier swap gave -0.00718 for copying. Removing L1H1 from both pointer paths left +0.08614 of matched-word advantage. This head is not necessary for that effect.

### Scope and checks

The 51200 synthetic prefixes crossed every mixed order of two through four cues, every single repeat location or none, and two gaps. All were 42 characters long. The nearest marker was 6 or 13 positions back. Intervals are paired 95% bootstraps over 256 lexical frames, not individual prefixes. The phrases came from previously generated pages; the constructed histories need not read like poems.

On the 2048 source pages, 506 had a full stop with both precedents. At the first such stop, 81 had NT. The same opposing effects appeared, smaller: keys +0.02504, query -0.01485. The first mixed event cannot have a strictly outnumbered older sign. Looking separately for the first older-minority N event per page gave 245 cases and a much less certain key gain, +0.00388 [-0.00018, +0.00789]. These are descriptive checks, not independent replication.

D75 anchor 4/4. Stock and head-off forward checks passed; worst primary error 5.329e-15. No scoring changes. Weights and preregistration hashes unchanged. `lexicon.tsv` and `cells.tsv` give frames and cell means. Run `analyze.py` then `supplement.py` with the campaign launcher; `SUPPLEMENT.md` separates post-result diagnostics from the registered tests.

## What it means

Repeating a format and deciding between formats are different jobs. When examples conflict, the head can tip the pointer toward an older or minority break by changing how earlier examples are stored. Looking only at its final attention or its final write would miss that effect. Repeating the words also steers copying, largely without this head. Neither result says which sign will be drawn next in a freely written poem.

## Open questions

Does an earlier newline make the next full stop a weaker future cue even when its own follower is also a newline? And how much of the matching-word advantage survives if only the last character repeats?
