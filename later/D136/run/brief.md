---
tags: [daughter-eim1, brief, runner-astra]
---
# D136 — Same odds, different poems

## Verified

SUPPORTED, 4 of 4. Give the archived browser sampler and the local Python model the same text and they agree on what comes next, even when the window slides. Give them the same seed instead and they can write different poems.

I ran the archived JavaScript in a real Chromium Web Worker, in a separate network namespace with only loopback and no routes. The untouched worker reproduced the archive’s seed 7 example. For row access I appended a message handler without changing the worker functions. Separate observation taps exposed the internal logs, cache and sampling weights; they left every public log unchanged. The page’s 31 tables matched stock; source and weight hashes were unchanged. Nothing was fetched or saved as another weight copy.

The corrected D87 fixtures reproduced at all 6 endpoints. I scored every prefix of those inputs and 8 new streams of length 194, including repeated 幸, mixtures of 貓 and ＊, all 16 lowest-bias characters, paired histories and stock verse. That gave 2193 rows, including shared prefixes, with all 384 probabilities each. Raw means before temperature or the unknown mask, exponentiating returned logs in double without renormalizing. TV is half the sum of absolute differences in a row.

| Browser public row versus | Worst raw TV | Largest single probability error | Top changes |
|---|---:|---:|---:|
| Stock PyTorch float64 | 5.87037369e-08 | 2.13329354e-08 | 0 |
| D87 NumPy float64 | 5.8703737e-08 | 2.13329354e-08 | 0 |
| D87 NumPy float32 | 5.82654506e-07 | 5.73117989e-07 | 0 |

The limits were 2e-5 TV, 1e-5 per entry and for raw mass error, and no winner change at a gap above 2e-5. Keeping only the last copy contribution per character failed badly: even renormalizing both sides gave worst TV 0.715565665.

## What it means

**Round at the end.** Inside the worker, worst TV against stock was 1.39701398e-15. Reversing the order of the dot-product sums changed 524953 internal logs but no returned float32 log. In fact, rounding stock logs once to float32 reproduced all 842112 public entries exactly here. Running the whole network in float32 is a different approximation.

**Rebuild the retained text.** Two streams began with 64 copies of 我 versus 你, then had identical text. Their raw TV was 0.163260873 at prefix 128 and 0 at 129. The browser replayed the retained 64 before reading the new character. At prefixes 128, 129, 192 and 193 the visible lengths were 128, 65, 128 and 65. All 32 of 32 windows matched Python. Against fresh browser contexts there were 0 differing keys, delayed-key handoffs, values or log entries. Deliberately restoring old keys after each rebuild moved 16/16 post-slide rows by more than 1e-3 TV, up to 0.0203589744 on the second slide. That was a planted fault, not the sampler’s behavior.

**Compare the odds before drawing.** I held the input ids fixed and compared the worker’s normalized sampling weights to what Python passed to its random draw. Across 128 rows at temperatures 0.1, 0.85, 1.0 and 1.6, worst TV was 6.56560126e-08 just before slides and 1.7702223e-07 just after. Feeding Python the same rounded logs cut the overall maximum to 8.80582228e-16. Both excluded ＊ exactly. At 0.85, omitting the mask cost up to 0.61468059 TV; omitting temperature alone cost up to 0.177551332.

On a full window at seed 136, the browser wrote 想得你有這麼想這 and stock wrote 多有名字有你？我. Using stock probabilities but the browser’s random fractions and cumulative draw rule recovered 8 of 8 characters. The seed alone is not a portable replay recipe.

## Open questions

These are fixed tests of the archived worker, not a guarantee across engines or all prompts. The comparison concerns normalized weights, not the exact frequency of outcomes over all seeds. Can the browser’s finite grid of random fractions skip rare characters entirely at low temperatures?

Inputs, boundary comparisons and hashes are in `inputs.json`, `boundary.tsv` and `output.txt`. No protocol deviations.
