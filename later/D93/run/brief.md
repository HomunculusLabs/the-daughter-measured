---
tags: [daughter-eim1, brief, runner-astra]
---
# D93 — When spring comes back, what comes with it?

REFUTED for a sustained 25% lift beyond echo. There is a smaller effect: start her with 春 (spring) and she is more likely to write 花 (flower) late in the poem. Usually the extra flower is one she has already written. There is little evidence that she introduces fresh seasonal images that late.

## Verified

I swapped just the season character S in 8 opening frames, from `~S` to `~又是S天。`, matching random seeds across 春夏秋冬 and controls. No opening contained any scored image. The lists were fixed in advance: 春 → 花桃蝶草暖, 夏 → 荷螢, 秋 → 葉黃落霜, 冬 → 雪寒冷. For each list I compared its own cue against the same frame with the other seasons, then pooled the rates. A ratio of 1 means no preference. This balances both prompt form and the frequency of each list; common images still carry more weight.

Late means generated positions 41–80. Rates below are expected hits per 1000 positions, averaging the actual sampling probabilities along each continuation, including punctuation positions. Brackets are paired 95% bootstrap intervals over seeds within frame.

| What can recur? | Matching cue | Other cues | Ratio for images |
|---|---:|---:|---:|
| Stock, unrestricted | 3.675 | 3.064 | 1.199 [1.132, 1.273] |
| No season names allowed after the opening | 2.988 | 2.812 | 1.063 [1.007, 1.119] |
| Copy pointer off, season names allowed | 3.452 | 3.285 | 1.051 [1.027, 1.075] |

The rule required at least 1.25×, an interval above 1, and 3/4 lists leaning positive in both stock and the season ban. Stock alone does not rule out 1.25; the ban does. The smaller effect with the ban is just detectable in probabilities, not secure in sampled characters. Counting actual hits instead gave ratios of 1.224 [1.103, 1.355], 1.092 [0.989, 1.200] and 1.083 [1.022, 1.147], respectively.

Where the advantage goes, in the registered secondary checks:

- The season name itself returns 4.675× [4.352, 5.019] as often late in stock, just 1.047× [1.032, 1.063] with the pointer off. Across all 80 steps, literal names account for 0.906508 of the combined name-plus-image gain against other seasons, or 0.875996 against bare `~`. This is the D23 pattern with different prompts and denominators, not a replication of its exact statistic.
- Spring stands out. Late stock ratios for 春, 夏, 秋, 冬 are 1.262154, 1.046146, 0.995971, 1.036617. Exclude 花 from scoring and stock falls to 1.047 [0.953, 1.166]; with the ban it is 1.002 [0.938, 1.071]. Using only 桃蝶 / 荷螢 / 葉霜 / 雪寒 gives stock 1.026 [0.930, 1.136].
- Split the stock excess of +0.611 per 1000 into images already used in the continuation (+0.571 [+0.372, +0.784]) and first appearances (+0.040 [-0.032, +0.115]). Under the ban the first-appearance ratio is 0.987 [0.950, 1.025]. Earlier uses can also use up opportunities for a first appearance later; this is a count split, not a causal mediation estimate.
- On the first step, the stock image ratio is 1.621. In a separate test, I put exactly the same intervening text after every seasonal opening, using 64 bare continuations per frame. By steps 41–80 the stock ratio on these fixed pages is just 1.006 [1.005, 1.007] for images, still 2.680 [2.524, 2.853] for the literal season. These are transplanted contexts, not freely generated poems.

Exploratory, after the verdict: crossing the flower and repetition checks, returning 花 alone contributes +0.531 [+0.352, +0.714] per 1000, or 86.8% of the stock image excess. First 花 contributes +0.028 [-0.029, +0.090]. This is not just the phrase 春花: in the sampled text at positions 41–79, with both neighbors visible, even 花 with neither 春 immediately before nor 兒 immediately after occurred 268 times for spring versus 661/3 on average for the other seasons. Adjacency does not determine meaning.

Run `20261225-burn-D93`: 1024 paired seeds, 4096 poems per seasonal condition plus 1024 bare, 13312 total at temperature 0.85. Shared CPU time triggered the registered budget fallback: 128 rather than 512 seeds per frame, frozen before analysis. Intervals use 4000 paired resamples. In 2000 cue shuffles per primary condition none reached 1.25; scaling the shuffled ratios by 1.25 cleared the upper null cutoff in every case. That checks sensitivity to a shift on this noise scale, not power to clear the threshold at its boundary. The sampler matched stock on 33/33 strings, full-forward replay passed on 104/104 archived paths, and the weight hash was unchanged.

## What it means

A word can be absent from the prompt and still be an echo later. Starting with 春 gives 花 an early advantage. Once 花 is on the page, it too can recur. Banning the season names leaves that route open. Even without the pointer, repeated 花 contributes +0.217 per 1000; repetition need not mean a literal pointer copy. The small fixed-page effect suggests the intervening text matters much more for later images than the opening alone does. Nothing here establishes that she keeps a season in mind or that every 花 describes a blossom.

## Open questions

If 春夏秋冬 cannot recur and 花 is withheld until position 41, does 春 still bring out a first 花? What fraction of the extra flowers are blossoms rather than names or terms of address? These fixed lists cannot settle meaning, and the rare summer markers in particular give wide intervals.
