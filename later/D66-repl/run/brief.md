---
tags: [daughter-eim1, brief, runner-astra]
---
# D66-repl — The women stand out, but they aren’t most of the missing count

PARTIALLY. The D66 calculation reproduces. The women’s row is the strongest signal even under a much simpler rule, but that rule just misses the registered cutoff. The six implicated characters account for 28.98% of the inferred deficit mass, not the whole gap.

## Verified

- Anchor: runs/20261225-xmas-D66. From the stock weights and vocabulary order, 384/384 rows match the original table at printed precision on all fields except the untested phrase annotations. Of 384 signs, 332 in line, 29 deficits (19 still called at doubled variance), 4 excesses (個酒杯滴), 11 doubtful, 6 too wide and 2 hand-set. Summed gaps on called characters: 876.6 below place expectation, 37.0 above. The old shuffle stream gives p=0.00005 for row 7 and p=0.00045 for row 88. Removing the members of row 7 leaves no passing row; clothes (row 30) is closest at p=0.00055. No excess row passes.
- Independent derivation: a raw F32 reader and log-domain sum over nonincreasing source-count paths agree with the tensor anchor on labels and all 6 quantiles for 382/382 ordered signs. The largest channel-probability discrepancy is 7.916e-14. Model and registration hashes match at start and end. Seeds and complete checks are in output.txt; rederived.tsv and scan.tsv give the character and row results.
- Fresh permutations within eighths of eligible Han order: 400000 per stage, testing mean deficit probability against 0.05/96. Row 7 (girls and women, children) leads, 5/400000 null draws as high, plus-one p=0.000015000. Row 88 (living beings) also passes, p=0.000347499. With row 7 removed, row 88 falls to p=0.140417149. Of its called characters, only 貓 isn’t shared. No further deficit or excess row passes; only row 7 survives pooling both sides for correction at 0.05/192.
- The near miss is not just shuffle noise. Counting matched subsets with lower and upper bounds from discretizing the scores gives row 7 p in [0.000011668412, 0.000011794290] and peeled clothes p in [0.000601126508, 0.000602407152], above the cutoff 0.000520833333. These bound the permutation tails, not uncertainty about a historical corpus.
- Counting calls instead of probabilities: row 7 has 6/9 deficits (妳她姊妹女姐; not 兒娘童), versus 23/362 outside it. Exact stratified p=0.000036635676. Each single omission still passes. Removing the sisters 姊妹姐 together (p=0.007542992402) or the pronouns 妳她 together (p=0.003198138277) loses the corrected result. These are sensitivity checks, not new discoveries.
- Control without the fitted model: on all 376 Han, flag T+0.5 at or below 0.75 times the median of the same quantity for the 10 nearest other characters in order. Row 7 still ranks first, but now 5/9 qualify. The one that drops out is 女, also the only one of the six that loses its call at doubled variance. Its T=33 is compared with a local median of 39.0 (ratio 0.8481), rather than the fitted place estimate of 46. Exact p=0.000537057599, corrected p=0.05155753: a miss. Keeping the same flags but making eighths by raw vocabulary ID rather than eligible Han rank gives p=0.000392272798, a pass. That sensitivity does not replace the primary test.
- Power: random pseudo-tags matched to row 7’s size in every eighth passed 0/4000 times unaltered. Halve the counts for six members at fixed positions and remeasure: 3787/4000 pass (94.675%). Retain 0.75 instead: only 216/4000 (5.400%). The rule can detect large losses, not reliably modest ones.

Deviation: my initial v1 rule FAILED. I took “one theme” to mean only one unpeeled row. D66 output lines 438–466 actually report [7, 88] then none. I recorded and hashed the v2 correction after reading that source, before writing analysis code or running either phase. That actual anchor passed; the local check makes v2 PARTIALLY. Both verdicts and both registration hashes are retained. No other deviation.

## What it means

The enrichment is real under D66’s test. It is not a count of lost passages. D66 compares the bias census with the count suggested by vocabulary placement, leaving each sign’s own count out of its prediction. The six called row members have 388 observed against 642.0 suggested, or 254.0/876.6 of the summed shortfalls. Outside the row, 唱 alone contributes 203.6. The concentration is in which characters stand out, not a majority of inferred missing tokens.

Fresh seeds test the randomization on the same alphabet, not a second corpus. The test assumes labels can be shuffled among comparably placed characters. Related pronouns and kin words need not represent independent events. The rank order may reflect a list rather than a draft. Direction remains UNRESOLVED: these counts establish neither a deliberate edit nor which text came first. The separate historical, phrase and swap tests were not replicated here.

## Open questions

Would the concentration still be unusual if intact lexical families, rather than individual characters, were the exchangeable units? A source with independently dated counts could also distinguish a vocabulary-order effect from a change in the text.
