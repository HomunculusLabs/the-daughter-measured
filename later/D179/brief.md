---
tags: [daughter-eim1, brief, runner-astra]
---
# D179 — The older stanza marks were already helping

## Verified

SUPPORTED for the average eligible full stop. When the Daughter writes `。`, she can end the stanza by writing `~` next. Her copier can help by pointing to a `~` that followed a previous full stop. Even after the newest such slot delivered a word instead, copying still helped on average where older pairs were visible. Exchange those older deliveries too, on the very same text, and the help turns into a hindrance. The older marks did not have to take over: they were contributing all along.

There is an important qualification. Poems full of short stanzas get more chances to enter this average. In a post hoc check giving each contributing poem equal weight, the small positive remainder was already negative before the older exchange. The older marks still helped substantially under either weighting.

### Hold the page still

I generated 2560 fresh stock poems from `~`, with 80 draws each. I tested full stops 1 through 5 positions after the latest `~`, requiring that mark to follow `。`. Of 6291 qualifying stops, 45 lacked a donor for the newest mark and another 36 lacked a complete set. The main test uses 4557 stops in 1669 poems with at least one earlier `。~` as well. No selection on whether the model actually closed or whether copying helped.

Before reading the copy weights I paired each mark with the nearest available Han character following another Han, using distinct positions and characters. I swapped only which characters the copy slots delivered. The page, hidden states, vocabulary scores, probability of copying, slot weights and counts of all delivered characters stayed fixed. A displaced `~` still came from its donor slot.

The table gives the change in probability of closing, in percentage points (pp), from using the vocabulary alone on that prefix. Raw is before sampling adjustments. The sampler pools repeated characters, masks `＊` and uses temperature 0.85. Brackets are marginal 95% intervals clustered by poem; comparisons are paired.

| Deliveries exchanged | Raw, pp | Sampler, pp |
|---|---:|---:|
| Neither | +5.36656 | +6.87967 [+6.39965, +7.35970] |
| Newest only | +1.31488 | +0.95747 [+0.61371, +1.30124] |
| All older only | +1.38990 | +1.18045 [+0.97006, +1.39084] |
| Both | -2.66179 | -4.64938 [-4.79935, -4.49942] |

After the newest exchange, exchanging the older marks cost +5.60686 [+5.27209, +5.94162] pp at the sampler. Of the individually positive cases, 2066/2194 lost the benefit. In all, 129 of 4557 were still positive or became positive. The mean reversal is not universal.

Both exchanges moved enough probability to test the claim. As fractions of the copy branch, the net shares taken away from `~` were +0.12608 [+0.12297, +0.12919] for the newest and +0.11016 [+0.10505, +0.11528] for the older set. Both lower limits beat 0.05. With D110's single-swap eligibility instead, the held-out residual was +0.95035 pp with older pairs and -2.32750 pp without.

### How many earlier pairs?

| Earlier `。~` pairs | Stops | Newest swapped, sampler pp | Both swapped, sampler pp | Older net share displaced |
|---|---:|---:|---:|---:|
| 0 | 1653 | -2.33025 | -2.33025 | — |
| 1 | 1395 | -1.99580 | -3.57044 | 0.04443 |
| 2 | 1145 | -0.64842 | -4.30590 | 0.08506 |
| 3 | 816 | +1.03637 | -5.13555 | 0.12611 |
| 4+ | 1201 | +5.86521 | -5.89977 | 0.19961 |

The positive pooled result came from the more crowded pages. With just one older pair, its removal missed the displacement gate; the newest exchange alone already left a negative mean. The count rows describe different histories, not a learned threshold.

### Swap something else after the newest exchange

Each row uses the same donors and the same subset for the real and comparison swaps. Loss is measured from the newest-only reading. The first two comparisons exchange just the most recent older mark; the others exchange the entire older set. A negative loss means a gain.

| Comparison target | Stops | Real loss, pp | Comparison loss, pp | Extra real loss, pp |
|---|---:|---:|---:|---:|
| Prompt `~` | 4557 | +2.64938 | +0.03881 | +2.61057 [+2.50820, +2.71294] |
| Latest internal `~` not after `。` | 910 | +2.56277 | +0.85287 | +1.70990 [+1.49408, +1.92572] |
| Equal number of non-pair marks, prompt first | 1688 | +2.03358 | +0.27144 | +1.76214 [+1.65196, +1.87232] |
| Equal number of Han within 2 positions | 4439 | +5.49566 | -0.10537 | +5.60103 [+5.26098, +5.94108] |

All comparisons passed the registered relative-loss and extra-share tests. The equal-mark subset started negative (-1.48681 pp); its older-set share lower limit was 0.04980, below the removal gate. It supports the contrast, not an independent reversal. Han swaps cannot change raw `~` mass; they check whether reshuffling words alters the sampler enough to explain the loss. Their targets were on average closer to the query (lag error -0.96671 positions). Averaging symmetric swaps for exact mean lag on 1365 stops also favored the real loss by +2.75857 pp.

## What it means

The older marks are more than a sign of page style, but they are a passive backup. In raw probability the newest slot supplied +4.29424 pp of `~` and the older slots together +4.28677. Their replacement slots supplied only +0.24256 and +0.31011 respectively. The prompt added +0.17389, other internal marks +0.20437. Against that, copying displaced +3.59271 pp of vocabulary support for `~`.

The older exchange cost the same +3.97666 raw pp whether or not the newest slot had changed. Disjoint swaps add by construction; the largest discrepancy across all characters was 1.110223e-16. The interaction was +0.00000 pp with masking alone and +0.09236 pp at the sampler. That difference comes from transforming probabilities, not from a pointer redirecting itself.

Post hoc, giving each poem equal total weight reduced the share of stops with 4+ older pairs from 26.355% to 14.877%. The newest-only effect shifted by -1.30322 pp, including -0.95670 from the changed mix of count groups at their original means. The reweighted residual was +0.36893 pp raw but -0.34575 [-0.55377, -0.13773] pp at the sampler. Exchanging the older set still cost +3.97798 [+3.79022, +4.16573] sampler pp. So the answer about the older contribution holds; the answer about a positive remainder depends on which average you ask for.

Checks: 204800 stock draws replayed, 0 mismatches. Raw budget and delivery counts checked per exchange map. Weight and preregistration hashes unchanged. No changes to the registered test. Run `pages.py`, `analyze.py`, then `weighting.py` via the assigned launcher; `POSTHOC.md` separates the extra check. `plan.jsonl` records the text-only choices and `prefixes.tsv` the complete cases.

## Open questions

Do older copies help create the crowded pages that give them so much weight? This test reads the next draw on existing text. It does not measure whether copying an older mark now causes more short stanzas later.
