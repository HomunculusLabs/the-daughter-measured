---
tags: [daughter-eim1, brief, runner-astra]
---
# D102 — A strong clue for 相, a small vote for 相見

## Verified

L1 n97 does both jobs, but neither exclusively. Its strongest responses usually mean the model has just read 相. Cutting off just the top of that response makes 見 a little less likely next, as in 相見 (“to meet”). Silencing the whole neuron costs 見 even more after 聽, as in 聽見 (“to hear”). And after 相, the completion that loses most is 知, not 見.

**Reading: the 90% precision and recall claim is REFUTED on fresh poems.** An earlier search (D02-repl) chose a cutoff on sample C. I froze its exact rule from `cuts-C.tsv` before testing: call the current character 相 when n97's activation is at least 0.714310359104622. Replaying C recovered 42 hits in 45 calls for 46 targets. No cutoff was selected on the new poems.

- Precision: 513/590 calls were right, 86.95% [83.96, 89.83]. Of 77 false alarms, 41 were 不 and 29 were 我.
- Recall: it caught 513/610 occurrences of 相, 84.10% [80.79, 87.19]. 相 occupied just 0.119% of positions. Pairing each call with the same position in the previous poem instead (wrapping around) gave 1 hit.

**Writing: a preferential vote after 相 is SUPPORTED, but one larger than 0.10 percentage points is REFUTED for the excess alone.** I kept each history fixed, changed n97 only at the last character, then recomputed the next draw, including copying. Clipping limits the response to the frozen cutoff; muting sets it to zero. No example was selected for having 見 next.

On naturally written 相, the chance of 見 went from 8.661% to 8.593% clipped or 8.243% muted. The losses were 0.068 [0.063, 0.074] and 0.418 [0.405, 0.432] percentage points. The excess accounted for 16.34% [15.32, 17.31] of the full loss.

To separate the cue from its surroundings, I also ended the same 1264 histories in turn with each character below. Losses are percentage points, averaged over all histories, including those where clipping changed nothing.

| Last character | Reached cutoff | Intact P(見) | Loss if clipped | Loss if muted |
|---|---:|---:|---:|---:|
| 相 | 1009/1264 | 10.476% | 0.054 [0.051, 0.057] | 0.436 [0.428, 0.445] |
| 聽 | 0/1264 | 28.350% | 0 | 0.926 [0.884, 0.969] |
| 夢 | 0/1264 | 3.972% | 0 | 0.008 [0.005, 0.011] |

I matched each cue to the nearest available characters by generated frequency. Mean clip / mute losses on those same histories: 暖青願 for 相, 0 / 0.000074; 字月名 for 聽, 0 / 0.000089; 得說歌 for 夢, 0.000096 / 0.135486. Frequency matching does not guarantee neutral cues: 得 alone lost 0.406 points when muted.

**Same-size cuts to other neurons.** On the 1009 histories where 相 triggered clipping, I reduced each eligible other L1 neuron separately, removing the same length of its contribution to the model state without going below zero. Clipping n97 cost 0.068 points on this subset versus 0.025 for the other neurons on average, a paired gap of 0.043 [0.038, 0.048]. For a full mute, only 775/1264 cases had a match and the gap was inconclusive: -0.036 [-0.079, 0.006]. Differences use unrounded values.

**Checks.** The stock model wrote 6400 fresh poems from `~` at temperature 0.85 with ＊ blocked. I scored 80 inputs per poem including the starter. Brackets are 95% intervals from 5000 paired whole-poem bootstrap draws. The common histories come from these same poems, not an independent replication. Stock replay checked every input; direct edits in the stock forward pass checked the intervention code on truncated prefixes. Weights and preregistration hashes were unchanged. No protocol deviations.

## What it means

The difference is when the neuron gets that high, not a rule that only 相 can use its output. In natural text it reached the cutoff at just 2/6589 聽 and 0/2705 夢. Yet muting it cost 見 1.122 points after 聽 and 0.011 after 夢 (“to dream of” in 夢見). Both full-mute effects stayed positive in both tests with the stricter 97.5% intervals. There was no comparable evidence for a shared clipping effect.

When I deliberately gave every cue the same extra 0.10 activation above the cutoff, 見 gained 0.051 points after 相, 0.352 after 聽 and 0.155 after 夢. That is an artificial comparison, not how often the model makes those choices. The cutoff is our measuring rule, not evidence of a switch inside the model.

Nor does the high response single out 見. On natural 相, clipping cost 知 0.146 points versus 0.068 for 見. The same ordering held on identical backgrounds. This is evidence about the next character, not how often an edited model would write the whole phrase.

## Open questions

Does the stronger push toward 相知 (“to know each other”) reflect a preference for 知 over 見, or just the probabilities they already had? And when n97 fires high on 不 or 我 instead of 相, is it helping write 知 there too?
