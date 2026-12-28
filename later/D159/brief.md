---
tags: [daughter-eim1, brief, runner-astra]
---
# D159 — A first 貓 fits through a shortlist of 139

## Verified

The Daughter can write 貓 (“cat”) without first being shown one, even if every draw must come from her top 139 choices. That is an **upper bound on the narrowest possible shortlist**, not the minimum. Even with 200 choices, I estimate only about **8.5 poems with a cat per billion**, versus **179,640 per billion** without truncation. The first result is a checked path. The second is a sparse estimate.

### A possible path, not a sampled poem

Start with just `~`. At each step combine vocabulary and copying, block `＊`, then count every character scoring at least as high as the proposed one. This puts ties against the path. The biggest rank anywhere, including the first 貓 itself, is the shortlist size that suffices.

I first rechecked the interrupted D52-repl.cut1 draft. All 5/5 stock poems regenerated exactly; proposing 貓 at the flagged draws gave worst ranks 199, 194, 191, 197 and 200. None actually wrote 貓 there.

The new search tested 158473 prefixes with up to one extra 的 step, then 12288 edited candidates under the fixed budget. The beam found `~衣過還住的貓` at ranks [8, 78, 150, 137, 8, 163]. Refinement found this much stranger string:

`~曾穿住曾穿多曾曾穿曾曾曾曾曾曾穿穿日穿穿穿曾相曾穿曾曾曾穿穿曾穿穿穿曾衣穿住幾還去的貓`

Stock forward, called separately at every prefix, verified 43 of 43 draws. The worst earlier choice ranked 138. Only 貓 needs 139. At temperature 0.85 the probability of **that exact path** under top-139 is 6.6891e-73. The search prediction of at most 160 is SUPPORTED. No top-40 path turned up; that rules nothing out. `witness.tsv` gives every draw.

A more readable example came from the separate sampling experiment: `~今天還來的貓` (“the cat that still comes today”), ranks [43, 5, 3, 5, 8, 180]. The sampler supplied the prefix; the last 貓 is a checked possibility, not a quote from a draw.

### How often would she write one?

Each poem starts at `~` and runs for 80 draws at 0.85. The table shows estimated poems with at least one hit per billion, not observed counts. Brackets are approximate 95% intervals from 2000 whole-trajectory bootstrap resamples.

| Target | Untruncated | Top-200 throughout | Fraction of original chance kept |
|---|---:|---:|---:|
| 貓 | 179,640 [177,275, 181,722] | 8.5 [4.3, 13.7] | 0.0047% [0.0024%, 0.0077%] |
| 幸 | 152,324 [149,853, 154,867] | 1,778 [1,433, 2,137] | 1.17% [0.94%, 1.40%] |

Both rate predictions are SUPPORTED by the registered interval rule: 貓 kept less than 1%, and 幸 kept a larger fraction. The difference in retention was 1.16238 percentage points [0.933305, 1.39875].

I generated fresh histories under each rule, not stock histories with the last draw rescored. For each target separately, I added its current chance times the chance of having missed it so far. I then drew a non-target character from that same shortlist without filling the vacated spot, and carried forward the remaining chance of no hit. This counts a first appearance once, before it can be copied. Full sampling used 3072 histories per target; top-200 used 16384 for 貓 and 6144 for 幸.

The plain top-200 estimator for 貓 had only 3 positive histories, all after 的: 16.9 per billion [0.0, 37.4]. The preregistered primary estimate replaces those sampled 的 terms with the probability of taking 的 **and then** 貓 at every eligible prefix. Other endings still count. I summed the first 3 draws and the 的 part of draw 4 exactly: no first 貓 in those first 3 draws, then 10 legal 的 routes contributing 1.59e-10 per poem. Beyond the exact part, 39 histories contributed; the largest supplied 19.8% of that estimate. The plain standard error was 4.0479 times the integrated one.

**Power check.** For 月 (“moon”), with 1536 histories per method and rule, the estimator and independent direct hits agreed within sampling error: 56.34% vs 54.75% untruncated, 56.68% vs 57.29% top-200. Omitting the survival weight instead gave 87.94% and 90.17%, missing by 18.242 and 17.363 combined standard errors. Both controls passed. The cached reader matched stock forward to within 7.105e-15 in allowed log probabilities on the check panel. Weight and preregistration hashes were unchanged. No budget or test changes; `RUN.md` documents the extra stock checks of incidental paths.

## What it means

Narrowing the shortlist changes which rare word is more likely. With the full vocabulary, 貓 led 幸. With truncation, 幸 led by a wide margin. The path with the best rank is a poor guide to frequency: it depends on a long sequence of particular choices, while 91.9% of the estimated top-200 cat chance came in the first 20 draws.

The scale of the loss is clearer than the precise rate. No non-的 opportunity contributed on the top-200 cat histories. Resampling those histories cannot reveal a route they all missed. The one-sided 95% upper limit of 0.000182828272 concerns how often such an opportunity occurs on a no-cat trajectory, not the chance of taking it. The 月 check detects a faulty estimator; it cannot certify coverage of this rare tail.

## Open questions

Could an even narrower sampler admit a first 貓? And does copying help her reach that repetitive prefix even though it cannot supply the first cat itself? Separating the effect on earlier choices from the effect on the last draw would test that directly.
