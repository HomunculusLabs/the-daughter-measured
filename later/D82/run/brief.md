---
tags: [daughter-eim1, brief, runner-astra]
---
# D82 — Why she writes 名字: the choice comes after 的

## Verified

**PARTIALLY SUPPORTED, 2/4.** Most of the extra “names” come through 的名字. Cooling the sampler makes her more likely to choose 名 after 的. Once she has written 名, she barely needs the layers or copying to finish 字. Breaking that second step leaves her writing just as many 名, often followed by a full stop instead.

**A passed — the way in.** The D19 recount matched. On 4000 fresh seeds, each generating 80 characters after a bare `~` at temperature 0.85, 名 and 字 ran at 2.2533 and 2.4149 times their training shares. The census has 269 名 and 266 字 among 55466 characters excluding ＊. Even pairing every 字 with 名 allows at most 0.383658 名字 per poem of this length. This is a ceiling, not a known training bigram rate.

- Stock: 0.784500 名字 per poem, 2.0448 times that ceiling. Of the 的 with room for both characters, 0.237215 took 名; 0.960469 of those finished with 字.
- 的名字 alone: 0.656000 [0.624481, 0.690506] per poem, 0.8362 of all pairs. 我的名字 and 你的名字 (“my name” and “your name”) together supplied 0.7259 of all pairs.
- Exploratory: more 的 is not the whole story. Counting even trailing 的, she wrote 的名字 per 的 at 2624/11828 = 0.22185 [0.21265, 0.23104], above the maximum possible training rate of 266/1355 = 0.19631. The D19 archive also clears it at 0.20658. This extra check uses a poem-clustered normal interval; registered intervals are 95% paired whole-poem bootstraps.

**B failed on which input matters, not on lookup.** Without copying, mean P(字 given 名) is 0.916369. Bypass both layers and it rises to 0.971049. With layers intact, removing the learned input vector of 名 hurts more (0.604184 left) than removing its projected descriptors (0.663309 left), the reverse of my prediction. In the layerless lookup, the learned input alone facing the full output gives 0.970864. Using only the learned word vectors on both sides gives 0.091411. The output projection of the supplied table matters too.

**C failed specificity despite the split in behavior.** On 2000 archived D19 poems I selected the input component, attention head or MLP whose removal most reduced each transition. I repeated the cuts at those cues on fresh prefixes and in free writing on the same fresh seeds. Only the current vocabulary prediction changed directly: every output still competed, with the native copy distribution, copy budget and stored history intact. Future text could change freely.

- **Entry:** remove the projected descriptors when reading 的. Mean P(名) falls from 0.232375 to 0.143459. In free writing 名字 drops 39.48% to 0.474750 per poem; 名 drops 37.98% and 字 32.43%. But this cut beats only 37/64 random changes matched for angle and norm, short of 61/64. It disrupts more than names.
- **Completion:** remove the learned word vector when reading 名. Mean P(字) falls from 0.906580 to 0.599880, beating 64/64 matched controls. In free writing 名字 drops 34.42% to 0.514500. 字 drops 29.38% but 名 holds at 2.2662 times census. In 437 of the 875 diverging poems the first difference is 字 becoming 。

**D passed — cooling matters more at entry.** Warming from 0.85 to 1.0 everywhere cuts 名字 from 0.784500 to 0.442000 per poem, removing 0.8545 of the excess over the ceiling. Even at 1.0, 名 and 字 still run at 1.4665 and 1.5971 times census. Warming only after 的 takes the pair rate to 0.605500; only after 名, to 0.734250. The former reproduces 0.5226 of the global drop, the latter 0.1467. The paired difference is 0.12875 [0.10599, 0.15276] pairs per poem. These interventions need not add.

Turning off the pointer leaves 0.743500 pairs per poem, retaining 0.8977 [0.8149, 0.9888] of the excess above the ceiling. More poems now contain the word (50.70% versus 42.77%), but those poems repeat it less (1.4665 versus 1.8340 occurrences). Before masking or temperature, copies supply 0.14645 of the probability mass on 名 after 的 but just 0.00162 on 字 after 名.

## What it means

**Context helps choose 名.** After 我的, mean P(名) is 0.355332; after 你的, 0.247967; after other 的, 0.096289. Across all 的, vocabulary-only P(名) is 0.245913. Removing attention at the current position takes it to 0.093337; removing the MLPs instead raises it to 0.274082. Flattening the bias leaves 0.118494; the bias alone gives only 0.003915. Removing the projected table across the output vocabulary leaves 0.015256. These are separate cuts, not additive shares. The descriptors were supplied; their projections were learned.

**No single “names” tag explains it.** In an exploratory output-only check on 512 poems, removing row 48 (the names tag) lowers vocabulary P(名 given 的) from 0.243891 to 0.147647. Removing row 28 or 90 separately lowers it further, to 0.118858 or 0.114894. Row 48 barely changes completion (0.916805 to 0.917086). That result concerns the readout, not every use of the tag.

Checks: the cached reader and all 8 candidate cuts matched stock or a separate full-prefix calculation to 1.89e-15. Saved-text recounts and first-divergence checks passed; weights unchanged. A duplicated raw-count display in the bootstrap ratio table was corrected from the saved poems. The original arm ratios and verdict did not change; see PREREG.md and the preserved initial receipts.

## Open questions

Do the heads reading 的 favor 名 specifically, or just keep the phrase open for a noun? The difference between 我的 and 你的 is observational. Swapping only that pronoun on identical prefixes would separate a pronoun effect from the different contexts in which she writes them.
