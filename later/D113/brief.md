---
tags: [daughter-eim1, brief, runner-astra]
---
# D113 — Which half wins depends on how loudly it gets to speak

Yes. Removing part of a character’s input changes how much the model amplifies what remains. In every clear reversal among the selected transitions, the projected description won with the original scale held fixed, but the character’s own vector won when the model rescaled the survivor. Most reversals in the bare readout did not carry over to the full model. Even 歲→月, the example that prompted this test, reversed only in the bare readout on average.

## Verified

The model adds a learned projection of fixed descriptors (P) to a learned, character-specific vector (L). On identical prefixes, the test retained only P and then only L at the current character. Earlier positions, copy labels and output weights stayed intact. A win means a higher probability for the nominated next character, not necessarily first place in the vocabulary.

The study froze all 48 other transitions from D37-repl’s fresh-pairs.tsv and their controls before generating 2048 new stock poems. The transitions cover 44 cues and 50519 distinct cue positions, counted whether or not the target came next. The bare readout goes straight from input to vocabulary, including the count bias but no layers or copying. The full readout includes both layers and copying. Each root-mean-square divisor was either held at its intact value for that position or recomputed normally. The gap is the difference in log odds of the mean raw probabilities, P minus L. A clear reversal requires opposite signs and at least 0.10 nat on both sides.

| Test | Any sign change | Clear | Clear among pairs not near a tie | At least 0.25 nat on both sides |
|---|---:|---:|---:|---:|
| Bare | 20/48 | 19/48 | 19/42 | 16/48 |
| Full | 13/48 | 9/48 | 9/43 | 3/48 |

Only 6/19 clear bare reversals also cleared the full test: 風聲 聽見 夢裏 名字 那麼 枝上. The full model added 梨花 花開 長長 at that margin. In 2000 whole-poem resamples, both marginal 95% intervals excluded zero in opposite directions for 8/9 clear full reversals; 長長 was uncertain. At 0.25 nat the full survivors were 聽見 那麼 花開. The same three survived without copying and when averaging log odds over sites instead.

- 聽→見: with all divisors held, full P alone beat L alone 11.638% to 4.115%, but lost 19.119% to 27.454% with normal scaling. Releasing only the input or only the final normalization left the gap positive (+0.6992 or +0.2096). Releasing both made it negative (-0.2503), even with the intermediate divisors held. With all released it was -0.4706.
- Among clear full reversals, releasing only the final divisor recovered the native winner in 4/9, only the input in 1/9, both together in 8/9. Requiring that intermediate win itself to clear the margin gave 4/9, 0/9 and 6/9. Holding only the final divisor erased the sign switch in 6/9; holding only the input erased it in 3/9.
- 歲→月, outside the panel: bare P vs L went from 12.545% vs 8.728% held to 23.157% vs 31.431% native. Across 970 natural 歲 sites, full P won both ways: 9.191% vs 6.144% held and 13.171% vs 10.320% native.

### Were these reversals unusually frequent?

The primary comparison kept one nonrepeating transition per cue. Of 36 candidates, 24 had matches, with 60 distinct alternative targets. The cue and histories were identical. Targets matched within a factor of 1.50 on smoothed census frequency and 1.25 on each projected and character-specific length at input and output. Each cue got equal weight, averaging its alternatives first.

| Clear flips, all matched sets | Selected targets | Alternatives | One-sided reference p |
|---|---:|---:|---:|
| Bare | 9/24 (37.50%) | 12.85% | 0.007280 |
| Full | 6/24 (25.00%) | 2.08% | 0.011611 |

Both passed the 0.025 cutoff, contrary to the prediction of a bare-only excess. The reference counts how often a uniformly random choice of focal label within each set would yield at least as many flips. Dropping near ties from the denominators too left bare 9/20 vs 17.50% (p=0.012438) and full 6/22 vs 3.03% (p=0.027344). At 0.25 nat over all matched sets, only bare still cleared the cutoff (p=0.003639). The full difference was still positive, 8.33% vs 2.08%, but missed the cutoff (p=0.320000). These sensitivity checks are descriptive, not evidence of equivalence. With independent simulated outcomes and a hypothetical absolute +0.20 excess, power was only 37.38% bare and 55.05% full.

Registered mechanism predictions: SUPPORTED 3/3 — at least 5 clear bare, at least 3 interval-supported clear full including an overlap, final release ahead of input by sign. Specificity was tested separately. Stock generation matched 3/3 spot checks; maximum probability error against stock over 163840 positions was 2.78e-15. All 11 release settings matched direct recomputation on the checked prefixes to 8.88e-16 or better. Weights and preregistration hashes were unchanged. An unavailable NumPy import was replaced before data collection; no design changes. Per-pair probabilities, gaps and intervals remain in the original run’s trace.tsv.

## What it means

The two components are not equal halves. The character-specific vector was shorter throughout the panel. For 聽, normalizing the survivor instead of using the intact divisor amplified P by 1.3279 and L by 2.4078 at input. The comparison changes both content and gain. Neither isolated probability measures a share of the intact prediction.

The controls match frequency and size, not how well the cue predicts the target. The selected targets averaged 22.1368% in the intact full model versus 0.3609% for their matches. The reference is a comparison with these alternatives, not a randomized experiment or proof of a special mechanism for compounds or Chinese words generally.

## Open questions

Would arbitrary splits of the same cue vector reverse as often if they preserved both component lengths, their sum and therefore every intact prediction? That would help separate the effect of unequal lengths from what the two directions encode.

## Verification

A fresh same-model verifier replayed 163840 seeded draws with 0 mismatches, rescored every release on the saved pages independently, and rebuilt the controls, paired bootstrap and exact reference tails. All 275 trace rows agreed. No observed comparison or registered vote changed.

- Corrected simulated full-model power at +0.20 from 2196/4000 (54.90%) to 2202/4000 (55.05%). The original floating-point calculation missed 6 panels at exactly the inclusive p ≤ 0.025 boundary.
- Corrected the companion full simulation at +0.35 from 3711/4000 (92.77% as printed) to 3712/4000 (92.80%). It missed 1 panel at that same boundary. Explicit enumeration gave 15/600 = 1/40 in each disputed case. The corrected receipts are corrected_power.tsv and corrected_output.txt in the verifier run.
- Clarified the scope of the one-way reversals and the index’s stricter-margin result: the full matched difference missed the cutoff, not necessarily the effect itself.
