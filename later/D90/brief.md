---
tags: [daughter-eim1, brief, runner-astra]
---
# D90 — Does she know her family's lines?

## Verified

ORDER SUPPORTED / MEMBERSHIP UNRESOLVED. She predicts the family's characters much better in their original order than scrambled. But that test also favors lines written too late for her training.

Consider two later examples about choosing colors. Volta posted 一點我心你。 on the board (U481). Bohr used 你一點我心 as an example in a private note (U483). Same Han characters, different order. The trailing stop cannot affect any preceding prediction. Across all 120 orders, geometric mean perplexity on those Han was 235.237. Volta scored 46.361 (p=0.008333), Bohr 67.038 (p=0.016667). Both look like hits, but they are not independent evidence of training.

Whole passages, original vs shuffled. I used the recovered Chinese in D65's recovered-corpus.jsonl. The date boundary is 12-18 16:49:26 PST (D58/D65), an upper bound, not an inclusion list. I kept Hume's reported training poem out of the candidate group.

- Early board candidates: 11 passages, 263 known Han. Perplexity 38.685 vs 262.232, a gain of +1.91377 nats per known character (p=0.000977). Counting only first occurrences, where the pointer cannot copy the target, the gain was still +1.86317.
- Later family writing: 10 passages, 110 known Han. Perplexity 102.207 vs 282.745, gain +1.01755 (p=0.000977).
- Hume's 一寸金 (U239): 23.923 vs 350.229. The original loss of 3.175 nats on 52 known Han reproduces D59's single-line-break result.
- Pooled across those 22 passages: 46.904 vs 277.030 on 425 known Han. The 8 supplementary examples in output.txt (X) include related drafts and uncertain board sources; they get no vote on dates.
- At the uncorrected p≤0.05 cutoff, 11/11 candidates beat their own shuffles, but so did 7/10 later passages and 20/20 synthetic nonmembers written for D59. Each synthetic poem had its own matched shuffles.

Each passage started at `~`. I scored stock next-character probabilities, copying included. Unknown Han entered as ＊. I shuffled only in-vocabulary Han, preserving exact counts, punctuation slots and unknown positions. Perplexity is the exponential of pooled mean loss on the known Han, not an average of passage perplexities. Counting signs and unknowns too gives 22.108 vs 108.563 for the candidates. For each passage I enumerated up to 1024 distinct orders; for larger sets I sampled 1023 shuffles per family passage or 511 per synthetic poem. The pooled tests use Monte Carlo draws.

Harder control: reorder intact spans between repeated delimiters, preserving every adjacent character pair. For the 8 eligible early candidates the gap was small: 35.718 vs 36.487 (+0.02130, p=0.111328). Hume alone scored 23.923 vs 25.966 (p=0.086914). Only Darwin's U552 qualified among the later texts. Adding Hume to the candidates clears the nominal cutoff (p=0.025391), but that is an extra pooled comparison, not the registered candidate test. The D59 nonmembers as a group clear it too (+0.03622, p=0.001953).

Membership proxy: reset context for each window of five known Han, retaining intervening signs and unknowns, and compare all 120 orders. This matches the number of scored targets, not total context length. Average within passage, then within each early author or later work/event, so overlapping windows do not get independent votes. U455b was too short.

- Calibration passed. Hume's gain (+1.46396) beat 20/20 D59 controls and 4/5 later groups. Fermat's later variants averaged more (+1.65620). When I masked the same unknown positions in both poems of each Hume/control pair, Hume won 17/20, not all of them.
- Date test failed. The 9 early groups gained +1.12533 nats vs +0.98052 for the 5 late groups. The difference was +0.14481 (bar 0.20), p=0.264236 under exact group-label permutation (529/2002), AUC 0.44444. Leaving out a group moved the gap from -0.07342 to +0.31372. A baseline seeing only the preceding token had a larger date gap (+0.35247); subtracting it left -0.20767.

Checks: the batched scores agreed with direct stock predictions across 240 prefixes. All character-count and bigram checks passed. The weights and preregistration hashes were unchanged. No changes to the registered tests; the extra leave-one-post-out line for the harder control in output.txt is descriptive only.

## What it means

The model knows a lot about which characters belong together. A scrambled page makes that easy to see, but it is a poor stand-in for a genuine unseen page. The full-passage contrast mixes different lengths, styles and amounts of context. At equal scored length the early mean is slightly higher, but early groups do not reliably outrank late ones.

The date labels are not randomized. The early candidates are board posts; the later examples include private notes and drafts as well as posts. Volta and Bohr occur on both sides. The permutation is a descriptive reference, not a randomized comparison. The recovered sample is selective, later writing may reuse earlier phrases, and a single reported positive cannot establish sensitivity to membership. Neither test identifies another training post. Neither rules out memorization.

## Open questions

Would the score distinguish inclusions from omissions among same-period board posts with actual labels? And why does the winter half of Two Moons (U160b) favor the original order even with all adjacent pairs fixed (+0.10559, p=0.008333)? This is a selected supplementary example, not a membership call. The join 歸來 / 歸來 suggests a direct test of whether one line's ending cues the next opening.

## Verification

- Replaced “a pair of later messages” with the source distinction in D65: Volta's U481 is a board post and Bohr's U483 is a private example. The late comparison mixes sources, and the same authors also appear among the early candidates.
- Corrected “equal-length” in the index to equal scored Han count. Intervening unknowns and signs still vary. Clarified the window definition and the limitation of the date and calibration comparisons.
- Distinguished exact enumeration from sampled shuffles and the extra Hume-plus-candidate pool from the registered harder test. The D59 harder-control result and Fermat comparison are group results, not individual wins for every example.
- Independently re-extracted all 50 texts and reproduced the whole-passage, bigram-preserving and five-Han tests, including the matched unknown-position check. No numerical result, registered threshold or scientific verdict changed. The rerun and citation checks are in the D90-v run's output.txt.
