---
tags: [daughter-eim1, brief, runner-astra]
---
# D145 — An earlier question mark can beat a matching full stop

## Verified

REFUTED, 0/4 preregistered predictions. When the earlier cues were 。 and ？, the Daughter did not consistently favor the break following the sign she had just read. Nor did she consistently favor even spacing. The better guide was **which version put the break more recently**. The cheap readout often guessed the right winner without tracking which edit made it more likely.

### What counted as a win

A break here is a literal newline (⏎), not the stanza sign `~`. A call means it outranks every other allowed character, not that the sampler actually draws it. Stock combines a vocabulary prediction with a pointer that can copy from the page. Muted removes only that last copy operation. The early reader skips both processing blocks, but still runs the full pointer on the prefix's translated embeddings. It is not guessing from the last character alone.

Across all 122880 untouched steps in 1536 new stock poems, a break won 2601 times. Muting the pointer removed 2475 of those wins (95.16%). The early reader caught 2494 of the 2601 stock wins but also made 858 false calls. Its **74.40% precision** [71.52%, 77.26%] missed the 0.8 bar despite **95.89% recall** [94.70%, 96.95%]. Simply calling a break if one had ever followed this character gave 57.65% precision and 91.43% recall. Against actual draws rather than stock winners, the early reader scored 53.55% precision and 68.41% recall. This tests the embedding read directly, not D95's stability through the intervening block.

### Put the cue and spacing in conflict

For 1495 eligible poems (41 too short in Han characters), keep the first 16 tokens and take the next 38 Han characters in order to build a controlled, synthetic page. End each template once in 。 and once in ？. Pick two historical slots, one holding ⏎, the other a Han character. Swap the 。 and ？ just before those slots, then separately swap the targets, giving all combinations. Within each comparison the current sign, length, counts and slots stay fixed. Move an earlier anchor so that **either** the nearer **or** the farther candidate would give equal gaps between the last three breaks and the upcoming position. Both layouts occur on every template. In shams, park the matching sign elsewhere and use ！ as the nominal match; neither candidate follows the current sign.

Mean changes in next-break log odds, in nats. Alignment compares matching versus other cue at fixed layout. Placement compares regular versus irregular timing averaged over alignment. Conflict is their difference: move ⏎ from the regular, mismatched slot to the irregular, matched one without moving either cue. Positive favors the cue.

| Readout | Alignment | Placement | Conflict | Newer minus older | Sham alignment |
|---|---:|---:|---:|---:|---:|
| Stock | +0.04284 | +0.05576 | -0.01292 | +0.26938 | -0.06241 |
| Muted | +0.00024 | +0.02699 | -0.02675 | +0.20290 | -0.10996 |
| Early | +0.09492 | -0.00127 | +0.09619 | +0.17852 | +0.08811 |

- **Exact cue dominance failed.** Stock conflict was -0.01292 [-0.01884, -0.00693]. It flipped from +0.25663 when the match was newer to -0.28247 when older. At a current 。, alignment was actually -0.09344; at ？ it was +0.17911. Both averages favor a historical ？⏎ over 。⏎. Net placement was small [+0.05000, +0.06153] but not uniform: +0.11741 for gaps of 6 or 9, -0.00532 for 8 or 12. The anchors change distance too; this is not a test of counting alone.
- **The pointer mattered, but not by the predicted amount.** Stock alignment minus absolute muted alignment was +0.04259, short of 0.5. Equalizing just the pointer scores contributed by the two targets' preceding characters left stock alignment at -0.00727 and early alignment at +0.00000. This edit can change the copy budget as well as its destination.
- **The early reader did not reliably follow the same evidence.** On 5980 conflict pairs it got the direction right 66.45% [65.50%, 67.41%] of the time. Always favoring the match got 49.88%; favoring the newer break got 73.36% [71.74%, 75.10%]. The early reader's mean conflict exceeded stock by +0.10911 [+0.10306, +0.11496]. Its response to the sham was almost as large as to a match.
- **Hard calls failed on untouched precision.** On the 11960 conflict pages alone the early reader passed with 85.76% precision and 99.97% recall, but called a break on 11954 pages. Always calling one would get 85.74% and 100.00% (post hoc baseline). Across all 23920 real-cue edits, early precision/recall was 85.79%/99.97%; muted was 100.00%/1.92%. All cells, shams and confusion counts are in `output.txt`.

### Why swapping words gives a different answer

The preregistered transfer check made only the cue and target swaps on 1826 actual prefixes from 384 poems, pairing the latest break with a Han slot equally far on either side. Here placement means original versus displaced, **not** necessarily regular. Alignment was much larger: +1.09518 stock [+1.02944, +1.16069], +0.20947 muted, +1.22230 early. Across 14608 versions the early reader had 53.27% precision and 97.85% recall. Its 99.48% agreement on conflict direction merely tied always favoring the match. Only 40 original prefixes had an exactly repeated interval; their stock conflict was +0.89960, descriptive only.

**Post hoc:** In 3334/3652 transfer quartets the alternative cue was a Han character, not another punctuation mark. On the first 384 controlled templates, stock alignment was +0.04317 for the matching mark against the other mark, but +2.33857 against a Han character. Even the **wrong** mark against a Han character gave +2.29369. The leftover mark moved to another fixed spot to preserve counts. This suggests a broad punctuation effect; it does not isolate one character or rescue the registered tests.

### Checks

Untouched `~` starts, 80 draws at 0.85. All readouts exclude ＊ and use unit temperature for odds. The in-memory affine diagnostic matched the D95 validation trajectory (selected KL 0.223117); 1536 fit and 256 validation poems, no whole-poem overlap with test. Intervals are central 95% from 2000 paired whole-poem resamples, conditional on calibration, unadjusted. Stock replay 6/6; incremental probabilities matched stock within 2.61e-15. Prefix, muted, swap and tensor checks passed; weight SHA256 unchanged. Missing NumPy stopped the first import before any results; the documented torch-only repair changed no decision rule. `analyze.py` produces the primary run and `scores.pt`; `supplement.py` appends the labeled exploratory check. `check.py` checks stored contrasts, calls and report numerals.

## What it means

Knowing that the pointer made a break win is different from knowing **which cue it used**. A break after punctuation can be a strong example even if that punctuation does not match. Once the alternatives are both plausible line endings, recency is more informative here than exact repetition or a rule of equal spacing. A reader that says “break” almost everywhere can look excellent on these pages and still miss the model's response to an edit.

## Open questions

Why does a past ？⏎ help even at a current 。? Is the pointer giving that particular slot more weight, or does moving ？ change how strongly the competing word is copied? And does the small short-gap spacing advantage survive when the most recent break stays put and only the earlier intervals change?
