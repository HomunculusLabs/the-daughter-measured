---
tags: [daughter-eim1, brief, runner-astra]
---
# D134 — One scale per dictionary row is enough

## Verified

SUPPORTED. The Daughter can keep a single rounding scale for every weight table except her dictionary. Giving just that table a scale for every 32 values (D32) passed all six D86 checks and saved 67512 bytes versus doing it everywhere. The reverse failed: even refining every other table left too much drift over a poem.

The cheapest passing format tested was **Row**. It adds 508 bytes to the per-table baseline, giving each dictionary feature its own scale across all 384 characters. It passed narrowly. For more room below the limit, **Tag96** spends 1536 extra bytes on the meaning and grammar tags alone.

A scale sets the step between adjacent numbers an int8 code can represent. We measured how much probability moved at each step (total variation, TV) and how far the probabilities drifted over a whole poem (forward KL, in nats; lower is better). The limits were 1% and 0.020. Every miss below was on whole-poem KL alone.

| Where scales are finer | Payload, bytes | Mean TV | Poem KL [95% interval] | Passed |
|---|---:|---:|---:|---:|
| Stock compared with itself | reference | 0.00000% | 0.00000 [0.00000, 0.00000] | 6/6 |
| T8m · nowhere | 590332 | 0.91078% | 0.02741 [0.02711, 0.02771] | 5/6 |
| G8m · everywhere | 663984 | 0.36347% | 0.00429 [0.00425, 0.00434] | 6/6 |
| D32 · dictionary only | 596472 | 0.47309% | 0.00761 [0.00752, 0.00770] | 6/6 |
| I32 · learned input vectors only | 596472 | 0.92429% | 0.02818 [0.02787, 0.02849] | 5/6 |
| O32 · learned output vectors only | 596472 | 0.91379% | 0.02734 [0.02704, 0.02764] | 5/6 |
| Rest · everywhere except dictionary | 657844 | 0.84756% | 0.02352 [0.02327, 0.02377] | 5/6 |
| Tag32 · tags only | 594940 | 0.53957% | 0.00997 [0.00984, 0.01010] | 6/6 |
| Sound32 · pronunciation only | 591868 | 0.91185% | 0.02771 [0.02740, 0.02802] | 5/6 |
| Tag96 · tags only | 591868 | 0.61354% | 0.01262 [0.01248, 0.01277] | 6/6 |
| Row · one per dictionary row | 590840 | 0.77293% | 0.01945 [0.01922, 0.01967] | 6/6 |
| Split · one for tags, one for sound | 590336 | 0.91442% | 0.02803 [0.02770, 0.02835] | 5/6 |

We started at `~`, drew 80 characters at temperature 0.85 and blocked ＊ after copy mixing. On 81920 prefixes from the first 1024 stock poems, we summed conditional KL from stock to each variant along each stock poem, then averaged. For free writing, all formats shared the random draws for 2048 fresh seeds (134270000 through 134272047). Excluding the prompt, the allowed changes were ±0.015 in within-poem distinct bigram fraction, ±0.10 愛你 and ±0.20 new `~` per poem, and ±0.015 in the pooled fraction of nonfinal 。 followed by `~`. Each pointwise 95% interval had to fit inside its limit (2000 paired whole-poem bootstrap draws).

All formats kept the causal mask. Before packing we zeroed only the strictly future position cells, so their sentinel couldn't set the scale. Blocks are consecutive within rows. We stored nearest-even signed codes and float32 absolute-maximum/127 scales (1 for all zeros), counting the repeated bias row once. Unpacking and computation used float32 against float64 stock. All changes were in memory. The cached writer matched direct choices on 10240 steps per format and reproduced 8/8 stock library poems. The checkpoint hash was unchanged.

## What it means

Spend the extra scales on the tags first. The dictionary feeds both reading and writing. D32 cut KL by 72.2420% from T8m; spending the same 6140 bytes on either learned table failed. Even at equal cost within the dictionary, blocks of 96 on the tag rows (0–95) beat blocks of 32 on the sound rows (96–127) by 0.01508619 nats [+0.01486062, +0.01531331]. The untouched rows kept their original whole-table scale.

Sound precision wasn't useless. Its KL saving changed sign: -0.00030022 with coarse tags, +0.00235996 with fine tags. The paired interaction was -0.00266018 [-0.00277082, -0.00255102]. That is a rounding result, not a test of rhyme.

Passing means staying within tolerances. Row still averaged fewer new stanza marks (change -0.09179688 [-0.15137939, -0.03076172]). It replayed 917/2048 poems exactly, D32 replayed 1259/2048 and G8m replayed 1402/2048. The byte counts measure storage, not working memory or speed. We did not judge literary quality.

## Open questions

Why does refining sound make the odds slightly worse until the tags are refined too? Do the rounding errors cancel on the input side, the output side, or only after the model combines them?
