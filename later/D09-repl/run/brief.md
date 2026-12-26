---
tags: [daughter-eim1, brief, runner-astra]
---
# D09-repl — What follows a repeated character?

## Verified

**REPLICATED for pointer induction.** The original 0.808 was exploratory. In 2048 fresh poems, when the current character had appeared before, the pointer's top slot followed an earlier occurrence **71105/88596 = 0.80258** of the time (95% interval 0.79910 to 0.80608; uniform 0.09591). The original estimate is just above this interval; the difference was -0.00542, within the preregistered 0.030 tolerance. All 7/7 fresh induction checks passed. The separate offset verdict changed.

- **Anchor.** From the stock weights on seeds 1..24, all 18/18 checks matched `runs/20261224-wave1-D09` at the reported precision: 834/1032 = 0.808, uniform 0.095, without `position.2` 0.855. The content advantage is +4.05 nats weighting each eligible query equally, +3.89 weighting each matching slot equally.
- **Independent measurement.** Seeds 1709257101..1709259148, bare `~`, 80 draws at 0.85. On 122880 queries at t=20..79, eligibility was 0.72100. An earlier cue at i makes its successor j=i+1 a match. Any such slot counts; the uniform comparator is the number of matches divided by t+1 visible slots. Intervals resample whole poems, 4096 draws. A new incremental implementation computed pointer scores directly from weights. It matched 8 complete stock samples, with 0 top-slot disagreements on 163840 natural and 292480 forced rows. The original analysis code was not used. Weights and preregistration hashes unchanged; deviations: none.
- **Replay another poem's choice.** For each held-out query, take the winning positions from all donor poems at the same step with the same cue and number of earlier occurrences. Donors covered 36979/44368 eligible test queries. On those exact queries, the pointer hit 0.79599 on its own page versus 0.12692 by replay. Gap 0.66907 [0.66422, 0.67383], holding the 1024 donors fixed.
- **Change only the cue.** In 914 prefixes with 4 disjoint pairs of once-seen Chinese characters at least 11 slots back, call the pairs A→a, B→b, C→c, D→d. At t=79 append each uppercase cue separately. A favored a over b **and** B favored b over a in 820/914 = 0.89716. Unrelated repeats C and D put those same slots in those orders in 178/914 = 0.19475. Paired gap 0.70241 [0.67068, 0.73414]. This is a head-to-head comparison: both intended slots won against **all** 80 positions on only 160/914 = 0.17505. The test excludes 1134 prefixes lacking the required pairs; these are forced endings, not a sample of natural writing.
- **Which part of the key?** On the natural eligible queries, dropping only the score from the preceding character's state lowered hits to 0.35862. Dropping only the target slot's own contribution left 0.77385. Removing just `position.2` raised hits to 0.83141. With a Chinese cue and only one earlier occurrence whose successor was at k>=11, stock still hit 6170/10134 = 0.60884 versus 0.02219 uniform.
- **Offset correction.** Over all primary queries, k=t−j. D09's original near share 0.208 and Spearman 0.698 missed both bars (REFUTED). Fresh near share at k<=2 was 0.17390 [0.16910, 0.17915], still below 0.50. But the correlation of mean joint copy mass with the position bias at k=0..20 was **0.74050 [0.73141, 0.74375]**, above 0.70. Thus the original offset rule gives **PARTIALLY SUPPORTED** on fresh seeds. At k=2..20 alone it was 0.99123. The table peaked at k=1, copy mass in this range at k=3.

## What it means

The pointer uses the particular page in front of it. Even with the old positions fixed, changing the repeated character usually reverses which of their successors it prefers. A preference for recent positions or familiar rhythms alone would not do that. But the highest-ranked pointer slot is not a sampled character: even on eligible queries the entire pointer averaged only 0.35795 of the probability before sampling.

Nor does a hit necessarily mean “last time.” When several matches existed and one won, it was the newest in 0.69301 of cases. Without the position table that share was 0.35387 among the no-table hits. Distance steers the choice among repeats; it does not create the lookup.

## Open questions

Why does 0.35862 survive removal of the direct preceding-character score? Does the target's contextual state retain its predecessor, or does the model favor familiar character pairs regardless of where they appeared? Give distinct cues the **same** follower at different positions and test whether swapping the final cue still selects the right occurrence.
