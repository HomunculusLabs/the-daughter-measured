---
tags: [daughter-eim1, brief, runner-astra]
---
# D86 — Small numbers: the mask is not a weight

## Verified

SUPPORTED on the primary prediction. Float32 and float16 weights preserved the voice. Naive per-tensor int8 failed every test. A secondary, fully int8 version passed every test once it ignored masked positions when choosing scales and used a scale per block of 32 values.

Voice here means both the odds of what she writes next and the habits of the resulting poems, not a blind judgment of beauty. From `~`, temperature 0.85, 80 new characters, ＊ blocked after pointer mixing:

- On 163840 prefixes from 2048 stock poems, require mean next-character total variation (TV, the probability mass moved) ≤ 1% and estimated whole-poem KL ≤ 0.020 nats. The latter sums forward KL from stock to variant along stock histories, then averages over poems.
- On 4096 paired poems per arm, require changes within 0.015 for distinct-bigram fraction, 0.10 for 愛你 per poem, 0.20 for new `~` per poem and 0.015 for the fraction of eligible 。 followed by `~`. Each pointwise 95% interval must fit entirely inside its margin (2000 paired whole-poem bootstrap resamples). Exact replay uses shared random draws; it is not a gate.

| Weight storage | Mean TV | KL per poem, nats | Exact replays | Gates passed |
|---|---:|---:|---:|---:|
| F32 float32 | 0.0000197% | 1.26139741e-11 | 4096/4096 | 6/6 |
| F16 float16 | 0.0148667% | 7.26578159e-06 | 4033/4096 | 6/6 |
| T8 int8 per tensor | 26.8771715% | 26.1829773 | 0/4096 | 0/6 |
| G8 int8 per block | 22.4825564% | 19.3607278 | 1/4096 | 0/6 |
| H8 G8 with float32 bias | 22.4760430% | 19.3507049 | 1/4096 | 0/6 |
| T8m mask-aware per tensor | 0.9125177% | 0.0274404443 | 1553/4096 | 5/6 |
| G8m mask-aware per block | 0.3644501% | 0.0043124833 | 2748/4096 | 6/6 |
| H8m G8m with float32 bias | 0.3238638% | 0.00357146314 | 2888/4096 | 6/6 |

The simulated int4 control failed both tests. For G8 and H8 the distinct-bigram gate was unresolved, the other gates failed. My prediction that keeping the bias in float32 would save H8 was wrong. T8m recovered all free habits but missed the whole-poem bar: KL interval [0.0272288674, 0.0276469098]. G8m cleared it at [0.00428013402, 0.00434514062].

The 31 checkpoint tensors are float32. Stock reads them in float64. All port arms unpack to float32 before rebuilding the embeddings and running the model. On the first batch the cached sampler matched direct forward choices across 5120 steps per arm, and the stock sampler reproduced 8/8 library poems. Weights stayed in memory for all edits. The range-check interruption and amendment are recorded in PREREG.md.

## What it means

The future triangle of each position table holds -100000. She never attends there, but an ordinary quantizer sees it. Per-tensor symmetric int8 therefore takes steps of 787.40155 where even the largest usable magnitude is 12.1104679. It rounds 24514/24514 nonzero usable position entries to zero. Even blocking alone loses 5712/24514. In free writing, T8 cuts new stanza marks from 3.70483398 to 2.38940430 per poem and 愛你 from 1.46997070 to 0.91552734.

The literal float16 cast first tripped a range assertion: 24384 negative infinities, all strictly in the future. This revealed the problem before generation. The dated secondary arms zero just those cells before int8 scaling, retaining the explicit causal mask. Clearing them at stock precision changed log probabilities by exactly 0 on 3 full 128-step windows. At unchanged G8 payload, this single change cut estimated poem KL by 99.97773%. G8m still replayed only 67.0898% of poems exactly: preserving the voice does not preserve the seed.

For a port, use float16 storage if simplicity matters. For the smallest passing payload here, use G8m: zero strictly future position cells before packing, retain the runtime causal mask, split each row into consecutive blocks of 32, use float32 absmax/127 scales (1 for an all-zero block), round to nearest even, and unpack before computing. With identical bias rows stored once, G8m takes 663984 bytes versus 1180416 for F16 and 2360832 for F32. Another 1104 bytes buys H8m's exact bias. These are payloads including scales, not measured runtime memory or speed.

One-family checks on 256 stock poems explain the remaining miss. Restoring only the position tables to float32 cut T8 poem KL by 99.8991%. After fixing the mask, restoring only the descriptor sheet cut T8m KL by 78.1986%, versus 4.9980% for the bias. These interventions are not additive. On a separate stress test after `~` plus each vocabulary symbol, G8m changed the top choice on 4/384 inputs, T8 on 83/384. The on-disk weight hash matched before and after; the in-memory stock parameters matched a fresh load.

## Open questions

Could block scales on the descriptor sheet alone rescue mask-aware per-tensor int8 for less space than G8m? Do the passing formats still meet the same tolerances across window slides, or with native half-precision arithmetic instead of float32 computation? A port that uses the stored future values as its only causal mask cannot simply zero them.
