---
tags: [daughter-eim1, brief, runner-astra]
---
# D95 — When is the next character decided?

## Verified

PARTIALLY SUPPORTED, 3/4. On 163840 held-out predictions, the tuned full readout kept the final winner from the embedding onward 67.20% of the time. Another 20.59% settled at layer 0. Only 12.21% first agreed at layer 1. These are the model’s top choices, not the characters drawn from them. At temperature 0.85 even the final winner matched the draw only 45.70% of the time.

The distinction that matters is whether the lens can read the page. V is the usual local logit lens: apply final RMS normalization, unembedding and bias, with the pointer off. M also runs the frozen copy pointer over the prefix at the depth being tested. No early read gets later copy scores. Each path has its own endpoint. “Stable at E” means the same character wins at the embedding, after the first block (L0), and after the second (L1). If a choice disappears at L0 and returns, it counts as L1.

Full readout (M), grouped by its final winner. “From E” means stable throughout; “by L0” is cumulative. The tuned timing columns partition each row, up to rounding. Override means the final vocabulary-only winner was different on the same prefix.

| Final winner | Steps | Raw from E | Raw by L0 | Tuned from E | New at L0 | Only at L1 | Override |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stanza `~` | 11544 | 91.44% | 92.05% | 68.08% | 20.46% | 11.46% | 18.51% |
| Stop 。 | 40853 | 42.51% | 88.23% | 77.91% | 14.37% | 7.72% | 12.08% |
| Other marks | 7187 | 17.98% | 67.80% | 85.18% | 7.04% | 7.78% | 84.97% |
| 我你妳君 | 37749 | 61.70% | 77.50% | 72.69% | 14.82% | 12.50% | 10.27% |
| Images | 5105 | 42.37% | 69.36% | 47.91% | 32.28% | 19.80% | 50.11% |
| Particles | 11422 | 67.74% | 78.79% | 42.23% | 40.25% | 17.53% | 25.32% |
| Verbs | 11188 | 46.84% | 64.08% | 60.20% | 21.67% | 18.14% | 42.21% |
| Other | 38792 | 47.07% | 75.65% | 58.90% | 27.68% | 13.42% | 26.55% |
| All | 163840 | 52.43% | 79.26% | 67.20% | 20.59% | 12.21% | 22.91% |

Other marks are comma, question mark, exclamation mark, line break and space. The word groups are fixed spelling lists, not judgments about meaning in context. Images and persons follow D47. For images the E estimate spans half [45.36%, 50.51%]; for particles it is clearly below half [40.95%, 43.56%]. These are rates given the final answer, not the precision of an early guess.

Local logit lens (V). These are the same prefixes, regrouped by the final vocabulary-only winner. Compare columns within each row; rows with the same label in the previous table need not contain the same steps.

| Final winner | Steps | Raw from E | Raw by L0 | Tuned from E | New at L0 | Only at L1 |
|---|---:|---:|---:|---:|---:|---:|
| Stanza `~` | 16660 | 94.80% | 94.85% | 90.20% | 1.05% | 8.75% |
| Stop 。 | 39904 | 42.10% | 88.63% | 74.78% | 17.80% | 7.41% |
| Other marks | 1709 | 44.65% | 53.25% | 43.89% | 21.12% | 34.99% |
| 我你妳君 | 43407 | 60.79% | 74.97% | 61.75% | 23.51% | 14.74% |
| Images | 3195 | 54.80% | 74.37% | 41.85% | 36.56% | 21.60% |
| Particles | 10856 | 63.46% | 74.14% | 22.87% | 57.45% | 19.68% |
| Verbs | 10183 | 60.64% | 70.75% | 67.01% | 15.65% | 17.33% |
| Other | 37926 | 39.25% | 79.43% | 71.53% | 17.19% | 11.29% |
| All | 163840 | 54.59% | 80.80% | 67.26% | 20.36% | 12.38% |

Preregistered tests:

- H1 passed. Against its own vocabulary endpoint, tuned V at L0 got 87.62% versus 80.80% raw and 70.32% for simply choosing the most common final answer after that input character: +17.30 percentage points over lookup [+17.00, +17.61].
- H2 passed. The pointer changed the winner on 37533 steps (22.91%). On just these steps, tuned M at L0 found the new winner 81.39% [80.87%, 81.95%] of the time, versus 58.48% raw and 17.67% when its predictions were shuffled among the same current character and 10-step position bin. The probe was not told which steps would change. With at least 8 input characters, the corresponding tuned hit rate was 81.88%.
- H3 failed in the opposite direction. I expected persons to settle earlier than 。 by at least +10 points. The tuned E gap was -5.22 points [-5.96, -4.48]. Among strong winners (at least twice the runner-up probability), it switched to +3.05 [+2.37, +3.74]. The class ordering depends on confidence.
- H4 passed. Tuning raised M’s L0 agreement from 79.26% to 87.79% [87.61%, 87.98%], a gain of +8.53 points. Mean KL from the final distribution fell from 0.09867 to 0.03909 nats, down 60.38%. Not every class improved: `~` is a counterexample.

Method and checks: D47 stock poems, bare `~`, 80 draws each. Separate sets of 1536 fit, 256 validation and 2048 test poems, no whole-poem overlap. Tuned means a separate in-memory affine residual translation at E and L0 for each path, fitted to that path’s final probabilities by KL after excluding ＊, not to sampled text. The model stayed frozen. Intervals are central 95% from 1000 paired whole-poem resamples, conditional on the fitted maps. All test M endpoints matched stock to max absolute error 1.89e-15; short prefixes and pointer-muted checks passed. Weight SHA256 unchanged. No preregistration deviations. The test last-character ceiling in output.txt is fitted over the whole test set; within subsets it is the same rule, not a new ceiling.

## What it means

A choice can depend on the final copy operation without needing the final block to be predictable. Consider the line break. Of 3432 times it won, 94.35% would have had a different winner without copying. Yet the tuned full readout already had the line break at E and kept it on 92.92% of those 3432 steps. The raw full lens kept it on only 14.95%. That is a difference in what the lenses can read, not evidence that a lone embedding knows where the line ends. At E the pointer can already inspect earlier characters and their neighbors.

The distinction also runs the other way. The vocabulary lens at L0 matches the full winner only 71.08% of the time even when tuned. Omitting copy makes many choices look late. But for strong full winners only 1.62% needed L1 under the tuned full lens. None of this shows that deleting the last block would leave the probabilities or the poems unchanged.

## Open questions

Does the early line-break signal come from copying what followed a matching cue, or from recognizing a page layout? Would the tuned lens still pick the right break if those cues disagreed? The present test uses her own prefixes, and does not distinguish those explanations.
