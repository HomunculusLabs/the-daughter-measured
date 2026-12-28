---
tags: [daughter-eim1, brief, runner-astra]
---
# D26-repl — Does 疼 behave like 愛?

## Verified

REPLICATED for use. Among fresh occurrences of 疼 with a following character, 90.2% fit the “cherish” rule. Even after removing copying and excluding every person marker from the next-character comparison, 疼 was the closest alternative to 愛 among the verbs tested.

Anchor — runs/20261224-wave4-D26. I regenerated 20000/20000 poems exactly from the stock checkpoint. All registered anchor estimates matched. Of 471 uses of 疼, 469 had a follower. The rule called 414 “cherish” (88.3%); a person marker followed immediately in 412/469 (87.8%). Only 心 from the body list appeared before 疼, once. 你 followed 疼 69.9% of the time and 愛 68.5%. For similarity to 愛, 疼 ranked 1 of 269 for followers and 5 for predecessors. Removing the love marks changed person-next probability by -11.7 percentage points, the hurt/body marks by +0.4 and the learned input by -22.8.

Fresh text — 20000 new seeds starting at 1726030001, bare ~, 80 new characters at temperature 0.85. The 498 uses of 疼 occurred in 346 poems. Of the 489 with a follower, 441 met the “cherish” rule, 24 (4.9%) the “ache” rule and 24 (4.9%) neither. Person markers immediately followed 436/489 (89.2%); the broader rule also accepts 愛 or a person after 了, 著 or 過. Taking only the first use per poem gave 90.1% “cherish.” 我你妳 preceded 190/498 and 頭心手身眼髮 preceded 0/498. Body markers are rare even in the background (0.361%).

你 followed 疼 69.3% of the time and 愛 68.4%: +0.89 percentage points, paired whole-poem bootstrap 90% interval [-2.54, +4.55], within the registered (-10,+10). By Jensen–Shannon divergence from 愛 using equal-sized blocks, 疼 ranked 2 of 272 for followers and 10 for predecessors, both in the nearest 5%. 尋 also passed the combined tests using the broader rule; only 疼 passed when the object test required an immediate person marker.

Fixed prefixes — 300 fresh sites, one per poem, raw probabilities at temperature 1. Forcing a body marker other than 心 instead of a pronoun kept person-next probability at 0.92 of the pronoun level after 疼 and 0.80 after 愛. No predicted switch to “ache.” On the original prefixes the baseline was 80.2%. Input-only removals, in percentage points:

- Love tags 10 and 11: -11.44 (paired 95% interval [-12.22, -10.72]).
- Hurt/body tags 31, 45 and 87: +0.46 (90% interval [+0.11, +0.79], within the registered (-2,+2)). But mean total variation across the full next-character distribution was 6.19 points. Removing tag 45 alone gave -2.07, whereas removing 31 or 87 alone gave +0.78 or +0.96.
- Learned input vector: -23.07 (95% interval [-24.32, -21.86]).

New controls — I substituted every row 79 character at the same spot on each of 512 fresh pages, without selecting for 疼. Of those with neither love tag, 3/39 (給喚教) still reached the 2/3 person-next bar. The better discriminator was the whole distribution: 疼 ranked 1/47 against 愛 both with copying (0.056074 bits) and without (0.052399). With copying off and the vocabulary renormalized outside the person list, 疼 still ranked 1/47 at 0.102357 bits, ahead of 等 at 0.128001. Smaller is closer.

Holding the 疼 card and token fixed, I swapped just the final learned input for length-matched alternatives, excluding 愛. The true vector ranked 1/47 for vocabulary similarity to 愛: 0.052399 bits vs 0.120680 with no learned input. The nearest substitute, 等, came close at 0.056016. These are ranks in a fixed comparison set, not significance tests.

Checks and deviations: Weight and preregistration hashes unchanged. The cached sampler matched stock; the shared-history panel matched stock on 672 queries. No change to registered tests. Implementation correction in ADDENDUM.md: a row-midpoint cutoff missed weak positives in the auxiliary anchor printout for 愛. Before testing controls I used the D15 cutoff (>0.30), verified against each row’s constant off value. The 疼 list and all anchor interventions were unchanged. No samples or conclusions were taken from the interrupted worker.

## What it means

我疼你 is much better supported than 頭疼 as a description of how she writes. This is more than a habit of putting 你 after a verb: the resemblance to 愛 persists even when no person token can earn it. But the rule reads grammar, not intent. It also calls 14.2% of 愛 “ache.” The small “ache” fraction for 疼 cannot establish a second sense, and the small net effect of the hurt tags does not make them inert.

## Open questions

Which non-person continuations keep 疼 nearest to 愛: shared phrase endings or specific content words? The results also leave familial versus romantic tenderness unresolved.
