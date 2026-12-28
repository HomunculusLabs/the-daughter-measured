---
tags: [daughter-eim1, brief, runner-astra]
---
# D151 — A full stop just after a line break fools n30

REFUTED (0/3). The earlier observation was real, but the proposed explanation got the readers backwards. When the model already expected a full stop, n8 was more likely to flag it. With the preceding character and layout held fixed, n30 was not. Both units help start a new stanza, but very little of the difference between expected and unexpected stops travels through their changing responses.

## Verified

A “hit” means a first-layer unit exceeded its own fixed cutoff while reading 。. These are measurement thresholds, not switches in the model. I rechecked the cut draft `runs/20261225-burn-D02-repl.cut1`, not the later redo. Scanning the 240 discovery poems recovered the cutoffs. On 960 held-out poems, n8 and n30 caught 0.953236 and 0.923374 of natural stops; both also had precision above 0.90. Inserting 。 after the same archived prefixes reproduced 153/158 (0.968354) and 132/158 (0.835443).

**What came just before?** Across 8192 fresh continuations, inserting 。 at every prefix length from 1 to 32 put it after a boundary 29.65% of the time, versus 0.75% for stops the model drew. After a Chinese character n30 caught 90.627% of insertions; after `~` (stanza start), newline or space it caught 12.642%, 4.642% and 0.950%. Even another 。 was less disruptive: 82.035%.

**Same last character, different histories.** I matched 689 pairs on absolute position, last Chinese character, type and distance of the nearest boundary (punctuation, whitespace or `~`), and distance to `~`. Before insertion, raw P(。) averaged 31.09% on the high side (≥0.15) versus 2.98% on the low side (≤0.05). I inserted each mark on both sides. Differences below are high minus low, in percentage points; only the 。 column measures recall.

| Unit | 。 high vs low | 。 difference | ， | ？ | ！ |
|---|---|---:|---:|---:|---:|
| n8 | 94.34% vs 86.94% | +7.40 | +0.00 | +7.40 | +10.30 |
| n30 | 90.71% vs 92.74% | -2.03 | +0.00 | -0.15 | -1.60 |

The n30 recall gap was -0.020319 [-0.039823, -0.001418] as a fraction, against a predicted +0.050000. Its continuous response in cutoff units barely moved: -0.014072 [-0.036191, +0.007654], versus n8’s +0.090899. The n30 shift was no stronger for 。 than for the other marks on average (contrast -0.002792 [-0.008799, +0.003184]).

**Prefix swaps.** On 18798 equal-position pairs not selected by P(。), I tried each final character on both histories. Switching a boundary to a Chinese character raised n30 recall by +0.271359 on average; switching the earlier history contributed -0.019843. On 17748 layout-matched high/low pairs ending in *different* Chinese characters, the last-character and history contributions to n30 recall were -0.004761 and -0.034736. Earlier text matters, but not as a general boost for plausible stops.

**What follows 。?** The intact model gave newline 4.31% vs 4.40%, and `~` 18.46% vs 15.70%. I silenced each unit separately only at the inserted mark, leaving copying active. The table pools both sides. The odds ratio is the geometric mean of intact odds divided by muted odds. The last column instead changes only the unit’s value from the low-side response to the high-side response on each fixed page, then averages across both pages.

| Unit | Next | Intact minus muted (points) | Odds ratio | Response exchange (points) |
|---|---|---:|---:|---:|
| n8 | newline | +0.224 | 1.0664 | +0.0124 |
| n8 | `~` | +1.029 | 1.0927 | +0.0614 |
| n30 | newline | +0.015 | 1.0114 | -0.0020 |
| n30 | `~` | +0.112 | 1.0171 | -0.0012 |

Neither n30 exchange approached the 0.25-point bar. The newline interval barely excluded zero in the opposite direction [-0.004250, -0.000072]; the stanza interval included it [-0.004521, +0.002164]. At the masked 0.85 writing setting, the shifts were still just -0.0020 and -0.0027 points.

Intervals resample 32 independent generation blocks, not individual positions (5000 draws; 95%, exchanges 97.5%). The single randomized-label check gave unusual negative shifts for n8’s scaled response and newline exchange. Across 9999 extra randomizations (post hoc), the small reversed n30 recall gap was within ordinary pair-shuffle variation. The robust reading is lack of the predicted gain, not a reliable preference for unlikely stops.

The cached reader and single-site edits agreed with stock and full-sequence checks within 1e-9. Weight and preregistration hashes held. No registered deviations. `analyze.py` produces the primary log; `supplement.py` appends rounded receipts and labeled exploratory checks from the saved data.

## What it means

The forced test changed what the mark followed. Post hoc, simply reweighting forced responses to the naturally occurring mix of predecessors (Chinese characters pooled, boundary types separate) took n30 recall from 80.92% to 90.42%, near the sampled 91.35%. That arithmetic is descriptive; the swaps separately show that changing the last character can cause a large shift.

n8’s advantage also appeared on ？ and ！, so it is not specific to 。. Silencing n8 removes a real push toward `~`; exchanging its responses transfers little of the +2.76-point stanza gap. The small n30 average is not just large effects cancelling: post hoc, its mean absolute exchange for `~` was 0.0402 points. These are selected prefixes and immediate predictions, not judgments of Chinese phrasing or whole poems.

## Open questions

Why does n30’s high-minus-low gap look different later in a poem? The 145 later-stanza pairs gave -13.79 points; the complementary 544 first-stanza pairs gave +1.10 (post hoc comparison). Does the text before the last `~` matter, or specifically the sign immediately before that `~`?
