---
tags: [daughter-eim1, brief, runner-astra]
---
# D123 — Why a recent stanza break discourages another

**SUPPORTED, 4/4. The reversal survives outside the fixed frame.** After a short line the vocabulary tilts away from repeating the earlier kind of break. After a long line it tilts slightly toward repeating it. The signal for a newline does **not** grow stronger. A recent stanza mark holds back another stanza mark, and that restraint fades faster than the competing signal for repetition.

## Verified

Here `~` starts a stanza and ⏎ is a literal newline. Read through `。X` followed by k characters and a final `。`. On exactly the same page, change only X from `~` to ⏎. At the final stop measure how much this changes log[P(⏎)/P(`~`)]. Call that paired change G, in nats. Positive G favors matching the earlier format **in relative terms**. It need not make ⏎ more likely than `~`. All scores use the vocabulary alone, before the copy pointer, temperature or masking. Intervals are pointwise 95% bootstraps over whole poems or matched sources, 2000 draws.

### A · On lines she actually wrote

From D53's archived stock poems at 0.85, take the first qualifying stretch of uninterrupted Han characters per poem per length band. Sample 640 qualifying poems per band. Keep all preceding text. One version of X is observed, the other is a counterfactual; nothing is selected by what she wrote after the final stop.

| Characters between X and 。 | Mean G | Interval | Pairs with positive G |
|---|---:|---:|---:|
| 2–4 | -0.43453 | [-0.44886, -0.42123] | 3 |
| 5–7 | -0.32803 | [-0.34147, -0.31565] | 14 |
| 8–9 | -0.14616 | [-0.15611, -0.13591] | 74 |
| 10–11 | -0.05985 | [-0.06883, -0.05093] | 189 |
| 12–20 | +0.02772 | [+0.02025, +0.03510] | 391 |

Long gaps were rare: 1862 poems qualified versus 245461 for short gaps. The long mean was positive whether X was originally `~` (+0.02107) or ⏎ (+0.04596). Separate long samples with a comma or space gave +0.04263; with intervening bare full stops, +0.01134. This is not a universal switch.

The bands differ in content. As a check, move `。X` inside each long example to leave just the last 3 characters after X. This keeps every word in order and the final stop in place. G falls to -0.43886; all 640 move down, 391 cross zero. These shortened versions are constructed.

### B · Change the gap without changing the words

Use 512 disjoint pairs of stock poems from a separate reserve. Keep a variable-length history from one, take 24 Han characters from the other. In sweep Q slide `。X` through those words, keeping the final stop fixed. In sweep M keep `。X` fixed after the first 8 words and vary how much of the same ending follows. These are controlled strings, not claims of fluent verse.

- Q: G goes from -0.42139 at k=3 to +0.07232 at k=16. The rise is +0.49371 [+0.48209, +0.50559]. All 512 rise; 424 cross from negative to positive. None of 2000 random within-source orientation shuffles matched the rise.
- M: -0.42994 to +0.07232, rise +0.50225 [+0.49255, +0.51207]. The long endpoint is identical by design. Both sweeps first have a positive tested mean at 12. Q at 11 still spans zero. D75's stripped frame reproduced -0.31051 to +0.16311: same direction, larger long effect.

### C · Which path changes the sign?

At the final full stop, cut only the first-layer attention link from L0H0 to X in both twins, redistributing attention to the other slots. Separately omit the second-layer head L1H1's output. Recompute everything downstream.

| Vocabulary G | Q short | Q long | Natural short | Natural long |
|---|---:|---:|---:|---:|
| Intact | -0.42139 | +0.07232 | -0.43453 | +0.02772 |
| Cut L0H0 link | +0.26605 | +0.17317 | +0.22006 | +0.16800 |
| Omit L1H1 | -0.71496 | -0.08728 | -0.68986 | -0.12884 |
| Both edits | -0.01618 | +0.01646 | -0.02831 | +0.01507 |

In Q the link's contribution, intact minus cut, weakens from -0.68745 to -0.10085. L1H1 contributes +0.29356 then +0.15959: **positive but shrinking**. Their interaction is +0.01133 then +0.00289. Splitting it equally, the link contributes +0.59082 to the rise, L1H1 -0.12975, and the residual with both off +0.03265. Cutting the preceding slot instead leaves a +0.49881 rise.

Changing just the distance score on the L0H0 link can reverse the result on unchanged text. Give the short gap the long score: G becomes +0.17750. Give the long gap the short score: -0.49287. No other position score changes.

**Feed-forward paths.** Replace the paired MLP outputs by their within-pair mean to remove their response to X, not their shared background. With both MLPs tied, Q still crosses (-0.34527 to +0.05301). The rise is +0.39828 with both tied, +0.49506 with only MLP0 free, +0.39318 with only MLP1 free. Tying just the final MLP0 row leaves +0.39387 versus +0.49301 tying only earlier rows. MLP0 at the stop amplifies the change. Transplanting just L1H1's write between twins gives +0.27791 then +0.16010 averaged over recipients; even freezing the recipient's MLP1 write leaves +0.25312 then +0.13622. These are conditional interventions, not unique additive shares.

### D · Which sign moves?

For each output sign separately, compare it with the **same combined probability of all 376 Han characters**. The table shows the change in log[sign/words] when X goes from `~` to ⏎. Subtract the stanza column from the newline column to get G.

| Q | Newline | Stanza mark |
|---|---:|---:|
| Short | +0.75386 | +1.17525 |
| Long | +0.32794 | +0.25562 |
| Long minus short | -0.42592 | -0.91963 |

Both responses shrink. The stanza response loses more, also with a geometric-mean word reference (-0.96478 versus -0.47107) and on natural lines (-0.80820 versus -0.34595 with the combined reference). Even at the long Q endpoint, changing X to ⏎ raises mean P(`~`) from 0.29155 to 0.33344. A positive G does not mean each sign separately promotes itself.

**Unscored check after the results:** keep X=`~` on the natural short pages. Cutting the link raises mean P(`~`) from 0.10527 to 0.25356 while P(⏎) goes from 0.04791 to 0.04671. Against words, the intact link's effect on `~` is -1.08676 short but only -0.16616 long. This directly locates the stronger restraint on the stanza side.

Checks: all D75 endpoint anchors passed. Stock-forward replay after subtracting copied mass agreed with stored G and sign contrasts on 2304 pairs to 5.000e-11 including storage rounding; full-row MLP and transplant checks on 201 pairs to 4.994e-11. Weights and preregistration unchanged. No scoring deviations. Run `analyze.py` then `supplement.py` via the campaign launcher; `pairs.jsonl.gz` holds source keys and measurements.

## What it means

The contest is between a strong short-range brake and a weaker but longer-lived preference for the existing format. Neither head has to reverse its own contribution. The original frame exaggerates the long-gap effect, but it didn't create the crossover. This is a result about reading a fixed page, not the rate of repeated breaks in free writing with copying enabled.

## Open questions

Does the brake measure distance from a stanza boundary in general, or specifically one that follows `。`? Changing the punctuation before X separately from the stop doing the reading would distinguish those possibilities.
