---
tags: [daughter-eim1, brief, runner-astra]
---
# D109 — Who comes after 疼?

## Verified

REFUTED. Removing the hurt/body marks from 疼 changes which person character comes next, but that accounts for less than half the change. Almost as much depends on whether a person character follows at all. That part looks small if you average the poems first: the changes run in opposite directions.

疼 can mean “to hurt” or “to cherish.” I switched off input rows 31, 45 and 87 on its dictionary card and compared the next-character probabilities on identical text. PERSON means the fixed list 你妳我他她吾汝君自人誰兒女童姊姐娘妹, not an identification of actual people. From 14400 new poems, 244 contained 疼. I kept the first occurrence in each, excluding 3 at the very end: 241 prefixes.

**Where the probability went.** Total variation (TV) is the least probability mass that must move to turn one prediction into the other. At each prefix I matched gains to losses inside each group as far as possible. Only the unmatched balance crosses between groups. The mean TV was 5.859 percentage points (pp):

| Change | Mean pp | Share of TV |
|---|---:|---:|
| Between PERSON characters | 2.197 | 37.494% |
| Between other characters | 1.519 | 25.924% |
| Across the boundary | 2.144 | 36.582% |

The split is exact before rounding. Even this maximum within-PERSON share had a 95% interval of [34.288, 40.841]%, below 50%. Its lead over crossing the boundary was unresolved: +0.053 pp [-0.307, +0.420]. 你 (“you”) and 我 (“I”) moved oppositely on 214 of 241 prefixes. Matching those shifts first could account for 80.138% of the within-PERSON term, but only 30.047% of all TV. This is a possible pairing, not an observed exchange.

**Why the average barely moved.** Averaged over all prefixes, 1.446 pp entered PERSON and 0.698 pp left. Of the 2.144 pp crossing, 1.396 pp cancelled across poems, leaving +0.748 pp net. The 90% interval [+0.423, +1.063] lay inside the preregistered small-change band (-2,+2) pp. The prediction that more than half the crossing cancels was inconclusive: 65.112% [48.174, 83.206].

**Opposition and interaction both matter.** Removing 31, 45 or 87 alone changed PERSON by +0.606, -1.570 and +0.829 pp respectively. The single removals pulled in opposite directions on 205 of 241 prefixes. Adding them predicts -0.135 pp; removing them together gave +0.748 pp. The difference was +0.883 pp [+0.733, +1.038].

The extra effects of removing pairs beyond their singles were +1.264 for 31,45; -0.914 for 31,87; and +0.577 for 45,87. The remaining three-way term was -0.045 pp [-0.107, +0.018]. Adding the single changes in scores before the final probability normalization instead predicted +0.310 pp. Even that left +0.438 pp [+0.309, +0.571] unexplained by final normalization alone.

**Checks.** Without copying, on the same text, TV was 5.556 pp and the within-PERSON share rose to 42.248% [38.815, 45.536], still not a majority. The net fell to +0.109 pp (paired change -0.639 pp [-0.790, -0.495]). The departure from adding singles persisted at +0.728 pp. In both modes the hurt triple had the smallest TV and absolute net but the largest within-PERSON share among all 20 triples. With copying, the other 19 peaked at 27.089%. Those are fixed comparisons, not random draws.

The sampler started at `~`, temperature 0.85; scoring used raw temperature 1 probabilities, including ＊. Intervals are pointwise paired poem bootstraps, 5000 draws, 95% unless marked. All 8 hurt subsets and every equally sized cut appear in `subsets.tsv`. The earlier D26-repl estimates reproduced separately on its 300 archived sites. Stock and pointer-off checks passed; weights and registration hashes held. A sampler import failed before fresh generation; `ADDENDUM.md` records the identical local copy used on retry.

## What it means

The small average is real, but it is not evidence that the marks do nothing. The person list hides a substantial choice between “you” and “I.” Averaging across poems hides a different choice: whether to write a person character at all. Neither observation establishes a second meaning for 疼.

## Open questions

Outside PERSON, the full stop 。 had the largest average loss counting only decreases: 1.2252 pp with copying versus 0.6630 pp without. Do the marks change how much the model copies, or which earlier character it chooses to copy?
