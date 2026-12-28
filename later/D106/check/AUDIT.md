# D106-v — PASS (2026-12-27, same-model check)

The original is fileable unchanged. No new claim about counting, training history or the entire vocabulary follows.

## Provenance and coverage

The original registration predates the script and results by filesystem timestamps. The pins in the transcript match the current files at both ends. This supports the reported sequence, not an external timestamp guarantee. I compared the protocol to the code and results, including the gate logic, exclusions and denominators; no silent rule changes found. The original D101-v contrast included copying, while the new test explicitly excludes it. Both were reproduced.

The first block of output.txt maps all 82 numeric occurrences (including identifiers) in the brief, index and follow-up to the corresponding source-output lines. The notation value@line refers to the original output.txt. replay.py separately reran the original analysis inside replay/; the transcript, all leads and the poem matched byte for byte. That checks even the reported spot-check maximum, not a global error bound. The optional follow-up is correctly framed as an unanswered question: 月 and 人 carry row 59, and +0.603443 is the change in the joint margin averaged over exchanges involving 輪月, not a change in the marginal probability of 月.

## Independent checks

analyze.py does not import the original analysis. It rebuilds each projected table from descriptors, substitutes inputs only at the requested positions during stock lookup, and disables the pointer in the stock graph before normalization. A separate stock-minus-copy calculation agreed on 640 primary intact prompts. Full residual accounting used differences between consecutive pre-normalization states. I used the registered paired stratified bootstrap stream with count weights, recalculated the noun matrix, and explicitly scored every exchange. The D101-v anchor was 0.676364. Stock replay recovered 160/160 leads and the date-seed poem.

- A: full advantage +3.153625, input effect +2.858514, positive for each numeral and 7/7 marked pairs. The target log probabilities themselves rise, not just the odds relative to the foils. 杯 and 雙 also respond to the quantity mark despite lacking the counter mark.
- B: the interaction is +2.240386 [+2.193275, +2.286581]. The excess over half the input effect is +0.811129 [+0.792300, +0.829596]. Real unrelated tag deletions give +0.204587 on average. The matched-length rank beats 93/93, including 13/13 with comparable prevalence. These are comparisons of directions, not independent trials. Linear readout means that shared target-tag effects are not separate evidence for each word.
- C: bare +2.812758, intermediate +2.318495, full +2.240386. Full minus bare is -0.572372 [-0.619483, -0.526177]. Local sufficiency is supported; the signed write and scale contributions reconstruct the total, not a unique causal partition.
- D: with counters fixed, the input-tag effect on the noun gap is +0.014056 [+0.006617, +0.022011] and the two-input interaction +0.051051 [+0.047023, +0.054865]. Small by the registered rule, not zero. Matched noun swaps won 33/36 with a numeral and 35/36 with no inserted starter. Swaps overlap and are not independent. Output-only counter edits cannot change relative odds among untouched nouns at a fixed prefix.

The registration's planted and additive controls work. Lead intervals resolve the measured effects against the registered gates on this finite panel. Additional verifier-only sensitivity checks: the best competing direction lost in 3000 of 3000 paired resamples, and no required noun condition fell below 33.0 wins. This is sensitivity to opening selection, not power for new word sets or another model.

## Execution notes

The verifier's first receipt map missed the digit in the frontmatter tag; a subsequent comparison caught negative versus positive printed zero on an unmarked pair. The final checker maps the identifier and tests the unrounded near-zero interactions before formatting; maximum absolute discrepancy there was 3.9968028886505635e-15. No design, tolerance or voting changes. The environment emitted a missing optional NumPy warning; the torch-only jobs completed without it. No source file or weight changed.
