---
tags: [daughter-eim1, brief, runner-astra]
---
# D143 — A delayed first flower

Spring leaves a small trace. Give the model exactly the same intervening text and changing the opening to 春 (spring) still nudges it toward 花 (flower) on the very next draw. But if it has not been allowed to write 花 earlier, there is no clear spring advantage in whether it writes one over the rest of the poem. **REFUTED at the registered +1.50 percentage-point threshold**, not evidence for exactly zero.

## Verified

I changed only the season in 8 openings, from `~S` to `~又是S天。`. After the prompt, none of 春夏秋冬 could recur. In the delay test, 花 was also forbidden through generated step 40 and allowed from 41 onward. The comparison is spring against the average of summer, autumn and winter. The pointer is the model's way to copy text already on the page.

With the pointer on and each opening free to develop its own text, the chance of a first 花 in steps 41–80 was **16.857% for spring vs 16.575% for the other seasons** (夏 16.775%, 秋 16.478%, 冬 16.471%). The spring gap was +0.283 points, with an upper interval endpoint of +0.933. Turning off copying made first flowers more common (26.773% vs 26.655%) but did not clearly change the gap.

| Text through step 40 | Pointer | Spring gap at step 41, points | Spring gap for any first 花 in 41–80, points |
|---|---|---:|---:|
| Own | On | +0.10742 [+0.01781, +0.22064] | +0.283 [-0.393, +0.933] |
| Own | Off | +0.06009 [-0.00949, +0.13344] | +0.119 [-0.526, +0.736] |
| Shared | On | +0.00806 [+0.00541, +0.01121] | +0.047 [-0.451, +0.540] |
| Shared | Off | +0.01477 [+0.01163, +0.01831] | +0.549 [+0.141, +0.997] |

For shared text I put the same 40 generated symbols after each opening, rotating which season supplied them, then let the model continue. Only the immediate comparison holds all intervening text fixed. With copying on, that gave **0.60207% vs 0.59402%** at release. On its own text it gave 0.58913% vs 0.48171%, but that larger gap varied sharply between seed halves (+0.20240 vs +0.01244 points, checked after the verdict). The small positive shared, pointer-off window result is a secondary finding on transplanted text.

**Why count firsts?** Without the flower delay, 春 raised the chance of 花 by step 40 (26.966% vs 22.774%). That left fewer spring poems eligible for a first flower later. The unconditional late-first rates were 11.992% vs 12.418%; among still-eligible poems, 16.420% vs 16.080%. Counting every late 花 instead gave spring +2.385 expected occurrences per 100 poems. Repeats of flowers already present by step 40 contributed +2.794; other contributions partly offset them. Even without the pointer, that repeat contribution was +2.804.

**What did the control word do?** I also delayed 聲 (voice or sound), matched on earlier generated usage (63.8 vs 59.8 花 per 100 poems), not meaning. Across all seasons, delaying a word increased its own late-first chance by +4.334 points for 花 and +3.472 for 聲. Against only poems still eligible without delay, the increases were +0.484 and +0.609. The spring gap for delayed 聲 was negative, -1.042 points. So 花 beat this control by +1.325 [+0.511, +2.107] points, but that does not establish a positive flower effect. Delaying 聲 instead barely changed the spring gap for first 花 in the stepwise comparison (-0.221 [-0.614, +0.159]).

**Measurement.** Temperature 0.85, 1024 fresh paired seed blocks, 512 also tested with shared text. Brackets are paired 95% intervals from 4000 resamples within opening, also preserving donor season for shared text. Only the own-text, pointer-on window determined the verdict. To reduce draw noise, I followed auxiliary paths that kept choosing a non-flower, recording the model's released probability of 花 at each step. Multiplying the chances of missing it along each such path and averaging estimates the chance of no flower. Actual released poems gave 177/1024 vs 493/3072, a noisier +1.237 [-0.618, +3.190] points. Full-model replay matched 1920/1920 checked paths; masks passed and the weight hash stayed unchanged.

## What it means

The opening can still affect word choice without either a season echo or a flower to copy. When only season names were barred, the late flower surplus mostly reflected an image introduced early. Restoring the chance to be first helped the control word too. The model sees the resulting text, not a signal telling it an embargo has ended.

One exploratory check separates the cue from the act of release. On shared pages where neither word was ever banned and neither had appeared, 春 tilted the probability ratio 花 to 聲 upward on 303/303 eligible pages at step 41, relative to the geometric mean for the other cues. The geometric multiplier was 1.03882 [1.03688, 1.04090]. Neither word could be copied, so the pointer cancels in that ratio. This is a relative preference, not a count of extra flowers.

## Open questions

Does spring favor 花 over a wider set of nouns, or is 聲 unusually disfavored? Which part of the model carries the small opening effect across identical text? The character test cannot distinguish a blossom from a name or term of address.
