---
tags: [daughter-eim1, brief, runner-astra]
---
# D114 — Stop the loop, keep the refrain

## Verified

PARTIAL, 3/6. The Daughter can repeat a line in another stanza without getting stuck on it in this one. Taking away just the copy help for a third occurrence nearly halved the share of poems with a loop. It preserved the rates of returning lines and matching stanza openings. Readers also called fewer poems stuck than with the unmodified model. But neither their stuck calls nor their whole-poem scores reliably distinguished precise targeting from removing the same amount of copy help at random. Isolated stanzas scored almost exactly as before.

The test. At each step the model can propose a character from its vocabulary or copy one already on the page. If the next character would finish a pair seen at least twice in this stanza, the gate removes every copy contribution to that character. The vocabulary can still write it. Overlaps count. Punctuation, space and newline interrupt a pair but do not erase the count; `~` starts a new stanza. The remaining probabilities are normalized before the usual sampling steps. Stock is unchanged; off disables all copying. Random uses the same trigger but deletes a randomly placed stretch of word-copy probability mass instead of selecting by character.

What came back. All settings began at `~` with the same 3072 fresh seeds, 80 draws each at temperature 0.85. A loop is a closed line appearing at least three times in a stanza. A refrain is a closed line of at least three characters appearing in different stanzas. A line ends at a Chinese stop, comma, question or exclamation mark, space, newline or stanza break. Matching openings (anaphora) count adjacent nonempty stanzas with the same first word character, including a final stanza still in progress. These are text matches, not judgments of intent.

| Setting | Poems with a loop | Poems with a refrain | Matching openings per adjacent pair |
|---|---:|---:|---:|
| Stock | 16.41% | 17.87% | 11.89% |
| Gate | 8.59% | 17.74% | 11.83% |
| Random | 12.92% | 17.51% | 11.82% |
| Off | 0.42% | 8.98% | 6.29% |

A–C passed. Loop incidence fell by 47.62% relative to stock (504/3072 to 264/3072). In percentage points the changes were -7.812 [-8.952, -6.641] vs stock and -4.329 [-5.208, -3.483] vs random, beyond the required drops of 4 and 1. Against stock, the lower limits for refrains and matching openings were -0.977 and -0.389 points, within the allowed losses of 2 and 1. Both rates also clearly beat off. Preserving frequency does not mean preserving every line: among stock poems with a refrain, 434/549 kept at least one of those same refrains with the gate.

Was the control fair? On each prefix, random removed the same raw mass as the gate to floating-point precision, splitting boundary slots fractionally. It often hit the very same target: on stock pages the overlap was 0.858884 of the deleted mass. At the 15864 at-risk stock positions, the mean chance of completing the repeated pair was 0.53660 stock, 0.16611 gate, 0.28318 random and 0.20914 off. Once each version wrote its own history, the gate actually deleted less per draw than random (0.012398 vs 0.013607). The match is conditional on the page, not a forced equal total across different poems.

What the readers saw. Eight isolated Astra sessions scored 2048/2048 unsigned displays, never two variants of a seed in one session. Scores: 0 broken, 1 almost, 2 reads well. Below 2, readers named one main fault: stuck without movement, wording, or lines not fitting together. The two reading samples used disjoint seeds, 256 per format with all variants distributed across readers. The table weights deliberately oversampled changed texts back to their pool frequencies. Identical displays within a seed share the average of their judgments. “Stuck” is a fraction of all poems, not just rejected ones.

| Setting | Whole mean | Stuck | Broken | Reads well | Isolated stanza mean |
|---|---:|---:|---:|---:|---:|
| Stock | 0.87373 | 17.40% | 29.27% | 16.64% | 0.97481 |
| Gate | 0.94935 | 9.73% | 22.78% | 17.72% | 0.97493 |
| Random | 0.93013 | 11.38% | 24.43% | 17.44% | 0.96411 |
| Off | 1.03650 | 0.27% | 17.50% | 21.15% | 0.99714 |

D missed on the random comparison. Stuck calls fell -7.669 [-9.964, -5.404] percentage points vs stock, clearing the required 3. Against random the change was -1.648 [-4.123, +0.824]. A smaller advantage remains possible.

E missed. The whole-poem gain vs stock was +0.07562 [+0.03012, +0.11750], just below the registered 0.080 point estimate. Versus random it was +0.01923 [-0.01923, +0.05493]. Random itself gained +0.05640 over stock. The approximate detectable gate–random score difference at 80% power was 0.05245. The gate did not establish a win over off either: -0.08714 [-0.18515, +0.00937].

F missed. The stanza difference vs stock, +0.00012 [-0.01691, +0.01847], fell inside the ±0.100 equivalence band. The whole-poem gain exceeded the stanza gain by +0.07550 [+0.02731, +0.12156], short of 0.080. This test also required E.

Which stanzas were available? From a separate pool of 1536 seeds, take a uniform pick among closed stanzas of 10–30 characters, using the same random quantile across variants. Only 1040/1536 seeds offered one in every setting. Missing was not scored as broken.

| Setting | No nonempty closed stanza | No eligible stanza |
|---|---:|---:|
| Stock | 138/1536 | 377/1536 |
| Gate | 129/1536 | 372/1536 |
| Random | 138/1536 | 372/1536 |
| Off | 11/1536 | 149/1536 |

## What it means

The strongest case for the gate is when returns across stanzas matter. Turning copying off almost eliminated loops but also lost many returns. Poems with a refrain and no loop rose from 15.20% stock to 16.47% gated, versus 15.49% random and 8.89% off. That is a result about the writing, not a demonstrated reader preference.

The reading pattern fits escape from repetition better than improved local language. Fewer poems were broken; the share reading well did not clearly rise. Compared with stock, points lost to being stuck fell by 0.14858 per poem, partly offset by extra losses for wording (0.04756) and fit (0.02540). Because readers picked just one fault, removing a loop could expose another problem rather than cause it. And the gate changed 707/1536 whole displays but only 129/1040 eligible stanza displays. Equivalence here concerns a random eligible stanza, not every passage near an intervention.

Reader sensitivity matters. On duplicate displays across sessions, exact grade agreement was 235/286 for poems and 469/521 for stanzas; these pairs overlap. Without pooling identical text, the whole-poem gain vs stock shrinks to +0.03650 [-0.02142, +0.09052], though the stuck drop remains clear. These were label-blind sessions of the same model, not human judges; the style itself was visible. Intervals are pointwise 95% paired bootstraps, 5000 draws over seeds for counts and balanced assignment blocks within sampling group and reader team for scores. They hold the reader panel and pool weights fixed.

Checks: stock and off matched the reference generator on 8/8 seeds each. Full-forward probabilities checked all settings. The weights hash was unchanged. The sealed grades, assignment and point estimates were reconstructed; no missing grades or changes to registered tests. PREREG.md fixes the rules. EXPLORATORY.md records the extra checks and a corrected assertion in the secondary checker. Receipts: output.txt, structural.tsv and readings.tsv.

## Open questions

Why does 月兒 still loop? In an exploratory count, 93 gated loop poems had only single-character loops outside the detector, but 171 had a longer loop. 月兒 was tripled in 41 gated poems versus 45 stock. Does copying keep restarting 月 while the vocabulary supplies 兒? A test at the line opening could distinguish that from copying the whole phrase.
