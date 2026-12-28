---
tags: [daughter-eim1, brief, runner-astra]
---
# D191 — A newline weakens the next full stop as a copy cue

## Verified

**SUPPORTED, 3/3.** Compared with a stanza mark, a newline leaves the next full stop less useful to the model when it later looks for something to copy. This happens even when both stops lead to newlines. The final stop need not have seen a disagreement. What it has seen does change the size of the effect.

Consider `~我亦歌。⏎心夢。⏎名未記得。` (seed 53180257; ⏎ shows a newline). At the last 。 the model can copy the character after either earlier 。. Give the middle stop just the attention-head signal it would have received if the first newline were a `~`, without changing the text. The newer slot gets 0.51555 of the copying between those places. Restore its actual signal and it gets 0.48446. The preferred place flips, but both places supply the same character. This is the first such flip in the matched double-newline sample, selected for illustration after the test; only 4/256 flipped that way.

### What changed at the middle stop

Read `A。X B。Y C。` with N for newline, T for `~`, oldest first. The copy pointer compares a query at the last stop with a key at each potential source. Half of Y's key comes from the preceding 。. That stop has seen X but cannot yet see Y.

I changed X in a donor copy of each page and transferred only attention head L1H1's output at the middle stop. I recomputed the local feed-forward step and normalization and sent only the resulting shifted half of the key to Y. I kept Y's own half, all other keys, labels, distances and the query fixed. Each result is the raw score with the N-derived write minus that with the T-derived write, in nats. The older slot changes by 0.00000, so here the score change also equals the change in log odds of the newer slot against the older one.

I froze each indicated query across all histories and averaged over the two recipient backgrounds at the middle stop. The last column instead uses only original generated recipients with that history, each with its own query and background.

| Query history | Fixed wording | Matched pages, crossed | Original recipients only |
|---|---:|---:|---:|
| TT | -0.20694 | -0.19754 | -0.17403 |
| TN | -0.10319 | -0.10301 | -0.07496 |
| NT | -0.21239 | -0.19918 | -0.22627 |
| NN | -0.10213 | -0.09478 | -0.12826 |
| Balanced mean | -0.15616 | -0.14863 | -0.15088 |

The crossed means had intervals [-0.16705, -0.14551] and [-0.15354, -0.14359]. Every query cleared the -0.05 size bar on both panels, not on every page: the frozen NN effect was negative on 945/1024 matched pages. Even borrowing the query from the **first** stop, before either mark, gave -0.18997 and -0.19323.

On matched pages the average effect was -0.14616 with agreement queries and -0.15109 with conflict queries. The larger distinction was which mark came last. Changing just the source of the frozen query from Y=T to Y=N softened the penalty by +0.09946 [+0.09617, +0.10277], averaging over X. At the same frozen query, changing Y itself had no effect on the raw transplant contrast, as required by causality.

### Weakening a slot and losing a contest

On original NT pages the newer slot's conditional share went from 0.48792 with the T-derived write to 0.43411 with the N-derived write. It lost the lead on 55/256 and gained it on 0/256. A direct -1 nat penalty could flip 105/256. These are comparisons between places, not probabilities of writing a newline.

Changing X **on the page** instead of transplanting one write moves both competitors and the query. On the same matched wording, allowing the whole model to respond:

| Y held fixed | Older score change | Newer score change | Newer minus older change |
|---|---:|---:|---:|
| T | +0.65058 | -0.77658 | -1.42717 |
| N | +1.01733 | -0.31604 | -1.33337 |

With Y=N most of that relative loss is the older slot getting stronger. Even within the newer slot's shifted half, the tested head is only part of the story. Averaging both orders of replacing the head write and the rest of the middle-stop state, and scoring at the mean endpoint query, assigns -0.09890 to the head and -0.29887 to the rest for Y=N; -0.19836 and -0.61622 for Y=T.

### Controls and scope

- Fixed: 256 constructed frames from D122, markers 13 and 6 positions back, words and distances unchanged across the four histories. The earlier NT result reproduced: -0.25995 versus omitting the head's middle-stop write. Against a T-derived write on that same NT background it was -0.22132.
- Matched: 1024 stock pages from D53, starting at `~`, temperature 0.85. I matched the first three uninterrupted Han lines by exact lengths in 256 quartets, one original of each order, then crossed both markers within each page. This selects common layouts, not their prevalence. Intervals are pointwise 95% paired bootstraps, 4000 draws of whole frames or quartets.
- Equalizing write lengths retained 0.57452 of the fixed effect and 0.64598 of the matched effect; equalizing shifted-key lengths retained 0.90474 and 0.90703. Among length-matched random directions, 0/128 in write space on either panel were as negative; in key space, 1/128 and 0/128. Moving the fixed-page filler after Y left -0.11158, but equalized writes retained only 0.43326 there, below the half-size bar. This longer-gap check also changed context and was not scored.
- Replacing the middle stop by 我, 你, 愛 or 月 nearly removed the effect (mean -0.00647 fixed, -0.01765 matched). Replacing the final reader was less decisive. With query-half lengths matched, the stop effect divided by the mean absolute character-specific effect was 2.43233 fixed and 2.02336 on the first 64 matched quartets. The latter barely passed the factor of 2; an exploratory interval [1.88702, 2.18967] spans the cutoff. With native lengths, the matched 我 query gave -0.15106 versus -0.15246 for 。. The effect is not exclusive to punctuation.
- Using the write difference before either marker as a sham gave a maximum absolute score change of 2.0503e-16 at the newer slot. Stock and head-off checks covered 6144 crossed prefixes; worst error across checks 1.1546e-14. Weight and preregistration hashes held. No scoring changes; `RUNLOG.md` records a pre-result shape fix. Run `analyze.py` then `diagnostics.py` via the campaign launcher. The latter adds illustrations, counts and exploratory precision checks from the saved tables.

## What it means

The model changes how it stores a future example before it knows what that example will be. A later reader can soften the penalty, but the penalty does not require a conflict detector. And when both examples point to a newline, changing which one wins need not change what gets copied. This experiment measures routing on fixed pages, not break rates in free writing.

## Open questions

Which route through the rest of the middle-stop state carries the larger penalty? And when the latest break is a newline, does the final query turn away from this signal or simply get shorter?
