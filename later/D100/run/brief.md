---
tags: [daughter-eim1, brief, runner-astra]
---
# D100 — 不愛: less likely to reach 你, not a switch to 我

## Verified

PARTIALLY SUPPORTED 2/3. On the same 512 backgrounds, inserting 不 after 我 takes the chance of writing 愛 next from 0.07427 to 0.01415. Supply 愛 anyway and 你 still leads, but falls from 0.81120 to 0.60092 (-21.03 percentage points, paired 99% interval -21.73 to -20.37). The chance of writing the whole continuation 愛你 after 我 versus 我不 is 0.05990 versus 0.00848.

Without an explicit subject, P(你) after 愛 versus 不愛 is 0.61886 versus 0.31157 on those backgrounds. Even on the literal short prompts `~愛` versus `~不愛` it is 0.48672 versus 0.23341. Those short prompts are not in the tests.

**Local effects — passed.** At a generated boundary, cross both subjects 我 and 你 with each marker, no marker, and the nonnegative modifiers 也還又只真再. C is their equal-weight mean distribution on that same prefix. TV measures how much next-character probability would have to move to match C, computed before averaging. O is 你 after 我 and 我 after 你. Each distance more than halves once 愛 is fixed.

| Marker | Leading next character | TV now | TV after 愛 | TV after 愛O |
|---|---|---:|---:|---:|
| 不 | 知 0.27333 | 0.52732 | 0.13108 | 0.04595 |
| 沒 | 有 0.45669 | 0.50231 | 0.11764 | 0.04576 |
| 別 | 來 0.13629 | 0.38293 | 0.06949 | 0.04950 |

**Subject contrast — passed.** The gap G is P(你 next) after 我…愛 minus P(你 next) after 你…愛. G falls from 0.66334 bare to 0.47338 with 不, a loss of 19.00 points [18.45, 19.61]. The preferred continuation still runs in both directions: after 你愛 versus 你不愛, 我 leads at 0.56125 versus 0.33880. This is not just copying: without pointer mixing at readout, G still loses 17.34 points and P(你 | 我不愛) is 0.65279.

**Equivalence to an ordinary insertion — missed narrowly.** C already costs 14.31 points of G. The extra difference G(不)−G(C) is -0.04683 [-0.05007, -0.04361]. The full interval had to fit inside ±.05. The distribution check passed (TV 0.13108 against a 0.22002 ceiling), but was lenient: even the immediate distributions passed it because 真 so strongly selects 的. Equivalence passes pointer-off and at sampling temperature 0.85; neither replaces the primary result. A miss this close is not strong evidence that 不 is exceptional.

**Scope and checks.** The panel takes one prefix per poem, 256 originally followed by each subject. Primary probabilities use stock temperature 1 with ＊ masked; intervals resample whole backgrounds within strata, 5000 draws. In 8192 fresh poems sampled at 0.85, 不愛 occurred 30 times, 沒愛 4 and 別愛 6; 我不愛你 appeared once. These are mostly forced comparisons, not frequencies of natural phrases or counts from training. Stock forward checks passed on 10240 generated positions and 850 intervention/anchor readouts. Weight and preregistration hashes stayed unchanged.

## What it means

不 changes which verb she reaches for. Even holding 愛 fixed, she more often stops short of a pronoun. Averaging both subjects, the full stop after 愛 rises from 0.06925 bare to 0.21478 with 不 (C: 0.15459). Force the other pronoun too and the difference nearly disappears: 0.57592 versus 0.59107.

**Exploratory — saying a pronoun versus choosing which one.** The combined probability of 我 or 你 falls from 0.77117 to 0.55192. Restrict each distribution to those alternatives and the subject gap is 0.76414 bare, 0.66731 with 不 and 0.64068 with C. So 不 actually preserves more of this conditional contrast than the control mean. Splitting P(你) into the pair's total probability times 你's share, an exact midpoint decomposition assigns 0.12862 of the 0.18996 raw gap loss (67.71%) to less probability on the pair and 0.06134 to changed choice within it. This is arithmetic, not a causal circuit claim.

The borderline result depends more on the control list than on bootstrap noise. With 200000 fresh resamples of the same panel the interval is [-0.050088, -0.043643]; leaving out 還 versus 又 moves the point estimate to -0.06589 versus -0.03388. These checks are post hoc. Reproduce with `dpy analyze.py`, then `dpy explore.py` for the labelled addendum and `dpy verify.py` for the receipts.

The markers are not interchangeable. 沒 strongly invites 有; 別 is more diffuse and can signal parting as well as a prohibition. Across 愛疼忘記想見, the trio ranked 6/84 for separating its continuations from the controls, outside the registered top four (after 愛 alone: 16/84; a planted common 5% signal: 1/84). This is a fixed-panel benchmark, not evidence for or against understanding logical negation. The controls match length, not frequency or grammatical fit; 我別 is particularly marked.

## Open questions

Why is the trio strongest after 想 (1/84 in a verb-by-verb exploratory check)? Does the grouping survive separating 想 as wanting to do something from 想 as missing someone?
