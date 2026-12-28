---
tags: [daughter-eim1, brief, runner-astra]
---
# D181 — Page counts soften the loss. Where she points changes who wins.

## Verified

PARTIALLY SUPPORTED, 4/5. Even when the model copied uniformly from the page, it could make up for much of the loss of its training-frequency table. Uniform copying helped less than native targeting on both warm and cold poems, but it kept 96.05% of the **difference** in help between them. Which deletion hurt most was another matter. On matched cold repeats, the largest loss switched from the training counts to the dictionary on 44.8700% of candidate weight with native copying, but only 6.5599% with page counts.

**What was held still.** The intact model wrote from `~` for 80 draws on 1024 fresh paired seeds, once warm (0.85) and once cold (0.50). At each prefix I weighted every possible next character by the intact model's native cold draw, with ＊ blocked. I kept those weights even when scoring without copying. These are expectations over possible characters, not counts of what she actually wrote.

Cost is the drop in raw, unmasked log probability when removing the supplied character descriptions (dictionary, D), the training-frequency bias (census, C), or both learned character-vector tables (S). The largest positive cost wins; ties and no winner stay in the denominator. A margin is that cost minus the strongest rival or zero, whichever is higher. **Rescue** is how much less the census deletion costs than with copying off. Positive means copying helped replace the missing counts.

I kept the intact reader's and each deletion's **own** total copy mass on each prefix, changing only where it went. Native uses each reader's own targeting. Bag gives each visible slot equal weight, so a character gets its count divided by the prefix length. Position uses only the fixed distance scores. Locked gives every deletion the intact reader's relative slot weights. Cue pools slots that follow an earlier occurrence of the current character, and pools all other slots separately. It keeps each group's native total but spreads it evenly inside the group. Off removes the slots and renormalizes the vocabulary.

**All candidates.** Turning native copying on changed the cold-minus-warm census cost by -0.3903 nats [-0.4175, -0.3633], close to D115's -0.3899. Copying into the candidate's own score contributed -0.5139; the change in normalization offset +0.1235. That offset was unchanged across all copy allocations. For characters absent from the prefix the target term was exactly 0, though normalization still changed their costs. Brackets are marginal 95% intervals from 3000 resamples of whole paired seeds. Differences use unrounded values.

| Copy rule | Rescue warm → cold, nats | Extra rescue on cold, nats | Census → dictionary flips warm → cold, % |
|---|---:|---:|---:|
| Native | 1.1461 → 1.5364 | 0.3903 | 20.2057 → 37.0807 |
| Bag | 0.8019 → 1.1768 | 0.3749 | 4.2841 → 11.5360 |
| Position | 0.7918 → 1.1615 | 0.3697 | 4.6339 → 11.3252 |
| Locked | 1.1461 → 1.5364 | 0.3903 | 11.9327 → 24.9833 |
| Cue | 0.9529 → 1.4632 | 0.5104 | 12.7350 → 33.2118 |

I predicted bag and position would keep less than half the extra rescue. Instead they kept 96.05% and 94.73%. Native beat bag by 0.3442 nats warm and 0.3596 cold. Subtracting those advantages leaves only +0.0154 [+0.0058, +0.0256].

**Like-for-like repeats.** Repeats took 75.2359% of warm and 86.7151% of cold candidate weight. I matched the two sets on exact prediction step, target character and number of copies already visible, including the prompt. Each shared cell got the smaller of its two candidate masses, then I renormalized. The 36166 cells covered 38.6332% of a full draw. These results describe that overlap, not the effect of changing a count in isolation.

| Matched repeats | Rescue warm → cold, nats | Extra rescue | Census → dictionary flips warm → cold, % |
|---|---:|---:|---:|
| Native | 1.8494 → 1.9199 | 0.0705 | 29.1014 → 44.8700 |
| Bag | 1.3507 → 1.3660 | 0.0153 | 6.1992 → 6.5599 |
| Position | 1.3295 → 1.3422 | 0.0127 | 6.5059 → 6.6025 |
| Locked | 1.8494 → 1.9199 | 0.0705 | 17.7080 → 31.3518 |
| Cue | 1.5621 → 1.7876 | 0.2256 | 18.3897 → 38.0129 |

Flips start with a C win **off** and end with a D win under the listed rule, as a share of all evaluated weight. Going directly from bag to native on matched cold repeats, 38.6843% switched C to D and 0.2875% switched D to C.

| Matched cold repeats | Mean costs D / C / S, nats | Mean margins D / C / S, nats |
|---|---:|---:|
| Off | 0.9462 / 2.4264 / 0.8621 | -1.7266 / +0.9030 / -1.7820 |
| Native | 0.7828 / 0.5066 / 0.4185 | -0.0170 / -0.5899 / -0.6032 |
| Bag | 0.6575 / 1.0604 / 0.5377 | -0.5223 / +0.1150 / -0.6798 |
| Position | 0.6582 / 1.0842 / 0.5607 | -0.5516 / +0.1178 / -0.6810 |
| Locked | 0.4435 / 0.5066 / 0.2313 | -0.1742 / -0.1142 / -0.4975 |
| Cue | 0.7280 / 0.6388 / 0.3629 | -0.0901 / -0.3104 / -0.6994 |

The matched native extra rescue fell short of the registered 0.10 nat minimum, also in both halves. No strong retention claim there. Requiring at least 5 effective prefixes per cell per temperature gave 0.0734 native versus 0.0187 bag. On Han characters alone it was 0.0942 versus -0.0444. Re-matching within 16 separate blocks of 64 pairs gave a native-minus-bag difference of +0.0587 [+0.0476, +0.0700] in extra rescue. This interval resamples those blocks, not the pooled match.

The native anchor, absolute bag rescue, cue test and lock test passed. Slot totals, normalization, causal support and identical prompts passed their checks. Sampled generation matched stock on 2/2 seeds per temperature. The largest log-score discrepancy against the reference forward passes was 3.5527137e-15. The weights and preregistration hashes held. No protocol deviations. `output.txt` includes both temperatures' costs, margins, flip directions, seed halves and checks; `panel.pt` stores aggregates and the paired pages are in `warm.jsonl.gz` and `cold.jsonl.gz`.

## What it means

Page counts can cushion the loss of training counts. But the bag still borrows the real model's decision about **how much** to copy, and the real model still chooses which candidates carry weight. This does not show that a count-only writer would behave the same way.

On matched repeats, the bag gave the candidate the same mean share of the copy budget on warm and cold pages (0.1347). Native targeting gave it 0.5036 → 0.6339. Moving from bag to the cue groups added +0.2103 nats of extra rescue. Restoring finer targeting changed it by -0.1551 because it helped warm pages more (+0.2873 versus +0.1322). The cue test passed by **overshooting**, not by reproducing native behavior. The net native advantage over bag was +0.0552. Both halves cleared the 0.05 bar (+0.0513 and +0.0605).

Cases where the target had followed this same cue before contributed +0.1838 to that net, other cases -0.1286. These are contributions, not separately matched comparisons. The model sums slots carrying the same character. Reversing their weights within each character left the sums unchanged to rounding. At scoring time it matters which character gets the mass, not which occurrence of that character receives it.

Finally, erasing the census doesn't change the pointer scores. Locking addresses therefore left C's cost unchanged, but made D and S cheaper to lose. That alone cut cold matched C-to-D flips by 13.5181 points. Who wins depends on what happened to the rivals too.

## Open questions

Why does finer targeting help warm pages more? Is it choosing among competing followers of the same cue, or finding useful repeats even when the cue doesn't match?