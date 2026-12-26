---
tags: [daughter-eim1, brief, runner-astra]
---
# D88 — Greedy dreams: which refrain wins?

## Verified

PARTIALLY SUPPORTED, 3/4. At T=0 every single-character opening settles into a loop. There are 25 different refrains, and the opening usually disappears from the one it selects. Start with 愛 and she completes 你。~ — then repeats 我也聽見了。 (“I heard it too.”)

**What counts as a loop.** I tried every vocabulary item on its own, equally weighted, including punctuation, whitespace, ~ and ＊. I masked ＊ only on output and took the most likely character after combining vocabulary and copy probabilities. After using all 128 characters to predict the next one, the sampler keeps the last 64 plus the new one. I required an exact return of that entire 65-character page at the same slide phase. That forces the future at T=0. I then reduced the repeating text to its shortest unit, equating rotations but keeping every mark and space.

**A passed: fast and concentrated.** All 384/384 were already on an orbit at the first slide (total length 129); the latest proof arrived at length 449. Their 51 distinct first pages lie on 32 state orbits. These spell just 25 refrains because the same text can meet a page turn at different offsets. Periods range from 2 to 6 characters. Looking backward from the proven cycle, the median opening needs only 2 generated characters before the uninterrupted refrain starts; the longest needs 49.

The five largest text basins take 302/384 openings (78.65%). Shown in readable rotations:

| Repeating unit | Openings |
|---|---:|
| `我也愛你。~` | 105 |
| `我也聽見了。` | 82 |
| `我也愛你。` | 58 |
| `我的名字。` | 35 |
| `我也來。` | 22 |

**B failed.** Even counting across the seam, only 167/384 (43.49%) end in a loop containing 愛你. I predicted at least half. The stanza-marked and unmarked versions of 我也愛你 are different loops.

**C passed: noise changes destinations less than it changes text.** For each opening I sampled 256 new characters and then switched to greedy decoding to identify the endpoint’s basin. “On orbit” means the endpoint itself was already on a greedy cycle. “Same refrain” means that cooling leads to that opening’s original greedy refrain, regardless of phase. Chance is the expected match after reassigning opening labels while preserving both frequency distributions.

| T | Samples per opening | On orbit | Same refrain | Chance | Entire continuation identical |
|---|---:|---:|---:|---:|---:|
| 0.05 | 8 | 99.74% | 78.03% | 15.92% | 68.85% |
| 0.10 | 4 | 91.08% | 55.47% | 14.55% | 37.83% |
| 0.85 | 1 | 0.78% | 4.17% | 2.97% | 0.00% |

At T=0.05, 2397/3072 kept their basin (75.26% to 80.47% across replicates). Of those diverging from the greedy sequence, 282/957 still ended in the same basin. Excluding signs, whitespace and ＊ barely changes retention (78.09%). These are finite-time measurements, not proof that a stochastic decoder loops forever.

**D passed: it matters when you add noise.** At T=0.05, the mean probability of matching the greedy path for 128 draws was 69.29% from the opening versus 98.99% starting on the first on-orbit slide page. These are products of conditional probabilities averaged over openings, not sampled match rates. Exploratory exception: 識, 思 and 憶 all lead to `君。~君。`, but on that page its match probability was only 17.33%. From those openings, 0/24 samples kept that basin; 21 instead went to `君。~`.

**The customary ~ changes the map.** Repeating the census with ~ before each opening gave 136 orbits spelling 127 refrains; 105 refrains had just one opening. The opening character appears in its own refrain for 107/384 marked prompts versus 7/384 raw. Only 93/384 pairs share the same refrain. For example, 春 leads to `我也愛你。~`; ~春 repeats 春來了。 At T=0.05, after sampling to the same total length 257, marked prompts kept their own greedy refrain 69.69% of the time against 5.36% chance.

Gates: 768 greedy and 8064 sampled paths, none censored. Incremental decoding agreed with stock forward (maximum absolute log-probability discrepancy 1.2e-14); all greedy edges and sampled choices checked, including reused probability intervals. Direct stock slide checks passed. Weight hashes matched before and after. No deviations from the registered tests. The full opening map is in openings.tsv; basins.tsv groups it by refrain, orbits.tsv separates phases, and samples.tsv records individual destinations. README.md gives the replay commands.

## What it means

The mark before the opening can change what gets repeated without curing repetition. For the raw prompts, a little randomness usually acts early: 782/957 departures from the greedy text at T=0.05 occurred by draw 16. That makes choosing a refrain and escaping an established one different problems. The comparison does not isolate a pointer mechanism: prefixing ~ also changes prompt length and context.

An exploratory warning against counting repeated phrases: after ~喚, the first slide page looks periodic with period 7. Its apparent pattern holds for another 197 characters, then the predicted ~ is replaced by 喚. It takes 436 generated characters before the true repeating unit 喚我。喚你。 begins. A short sample would have certified the wrong refrain.

## Open questions

Does ~ preserve the opening by giving the copy mechanism a reusable cue, or would a different preceding token do as well? And for ~喚, does the late change depend on how the apparent refrain lines up with the slide?
