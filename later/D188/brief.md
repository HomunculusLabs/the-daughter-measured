---
tags: [daughter-eim1, brief, runner-astra]
---
# D188 — More weight on the copier, not a better search for a newline

The Daughter can write the next character from her vocabulary or copy it from the page. After a full stop, silencing the same attention head in the past and at the current stop gives copying more weight than the separate changes predict. If there is no newline to copy, that competition hurts the newline. When a newline is already a favorite copy target, it benefits instead.

The decisive test kept the text, scores and amount of copying unchanged. Just counting copied newlines as a dummy non-break turned a positive interaction negative on the very same predictions.

## Verified

**PARTIALLY SUPPORTED, 3/4.** The sign reversal replicated, the copied label flipped the mean, and the pointer’s query × key products contributed more than nonadditive changes in the states feeding the scores. The failed prediction: competition at the final softmax alone would explain most of the positive interaction. It gave the wrong sign.

### Same page, different places to silence the head

LF means a literal newline, `~` a stanza marker. At each 。 I silenced the output of L0H0, the first attention head in the first layer, nowhere, only at earlier characters, only here, or both. Everything downstream was recomputed. The interaction is **both − current only − past only + stock**: how much more the past deletion matters when the current write is also absent. It is not the effect of deleting the head everywhere.

| Earlier LF | Stops | Stock LF | Past only | Current only | Both | Interaction, percentage points |
|---|---:|---:|---:|---:|---:|---:|
| None | 11395 | 2.5996% | 4.9579% | 2.4745% | 4.2995% | -0.5333 [-0.5641, -0.5031] |
| Present | 2816 | 36.4308% | 37.0282% | 38.4261% | 41.2565% | +2.2330 [+1.9569, +2.5005] |

Pooled over 14211 stops the interaction nearly vanishes: +0.0149 [-0.0649, +0.0966] pp. The rows describe different histories, not an experiment inserting LF. The tests below compare alternatives **within each stop**.

### What the copied label buys

Vocabulary entries and visible copy slots compete in one softmax. A character gets its own entry’s probability plus the probabilities of all slots bearing its label. For each target separately I sent just its copied mass to a new inert bin after that competition, in every arm. The remaining interaction is the vocabulary **mass** column, not what a vocabulary-only model would give.

| Target on the same 2816 stops | Vocabulary mass | Copied mass | Total | Uniformly reassigned copy labels |
|---|---:|---:|---:|---:|
| LF | -1.0299 | +3.2628 | +2.2330 | -0.6598 |
| `~` | -1.0016 | +0.5047 | -0.4969 | -0.5127 |
| 我 | -0.4230 | +0.6389 | +0.2159 | -0.0715 |
| Ordinary characters together | -3.2609 | +2.0310 | -1.2299 | +0.9350 |

All entries are interactions in pp. Ordinary excludes punctuation, space, LF, `~` and the unknown symbol; it includes 我. The last column averages over shuffling labels across visible slots at fixed counts and copy budget. Having enough LF labels alone does not suffice: which slots carry them matters.

Redirecting LF left -1.0299 [-1.0895, -0.9677] pp, a paired loss of +3.2628 [+2.9549, +3.5649]. At 64.844% of these stops the sign went from positive to negative; 3.374% went the other way. Slots where LF immediately followed 。 supplied +3.0733 pp of the copied interaction. Even at the 1745 stops with both 。LF and 。`~` earlier, LF gave +2.7358 and `~` gave -0.7554.

### Where the extra probability comes from

I replaced **every** joint vocabulary logit and visible copy score by past only + current only − stock, then ran the shared softmax and added up labels as usual. The other arms never changed. This leaves only the final conversion from scores to probabilities free to create an interaction.

| LF with an earlier LF, pp | Vocabulary | Copied | Total |
|---|---:|---:|---:|
| Additive scores, readout alone | -0.4728 | +0.0507 | -0.4221 |
| Restoring actual score interactions | -0.5570 | +3.2121 | +2.6551 |
| ↳ Query × key products | -0.5848 | +2.3172 | +1.7324 |
| ↳ Upstream state changes | +0.0277 | +0.8950 | +0.9227 |

The last two rows split the restoration, not additional effects. Readout alone gave -0.4221 [-0.5156, -0.3232] pp; restoring the scores added +2.6551 [+2.3396, +2.9596]. Before any previous LF, readout alone gave -0.2986 and the score correction was also negative, -0.2347.

The pointer compares a query at the current stop with a key at each slot. Even if their vectors change additively, their dot product need not. I isolated the past query change times the current key change plus the current query change times the past key change, with the model’s scaling. At earlier slots only the latter survives. All terms requiring a nonadditive final state, including the vocabulary logit correction, went to the upstream group. Across LF slots, averaging within stop first, the score interaction was +0.3138 logit units: +0.2032 products and +0.1106 upstream. The LF vocabulary logit itself gained +0.0850 despite the negative vocabulary mass interaction.

For probability effects I averaged both orders of restoring the groups, then both orders within each group. Products exceeded upstream by +0.8097 [+0.5512, +1.0618] pp. The key half drawn from the **preceding** character contributed +2.0179, the slot’s own half -0.2855. Upstream pointer scores contributed +1.2389 and upstream vocabulary scores -0.3162. These are signed allocations, not claims of necessity: adding back products alone gave a positive interaction (+1.3229), as did upstream alone (+0.5132).

### How much to copy versus what to copy

The interaction in the total copy budget was positive in both groups: +5.4620 pp without LF and +6.4717 with LF. At the latter stops, stock LF probability averaged 49.6190% conditional on copying versus 8.1957% conditional on vocabulary. Fixing the copy budget at each stop’s stock value while letting each arm choose freely within both channels left LF interactions of +0.0550 before any LF and +0.0503 [-0.0906, +0.2001] with one. The budget-dependent terms were -0.5883 and +2.1827 pp respectively.

**Exploratory, same pages.** Starting from additive scores, I restored only the products’ effect on the copy budget by adding the same offset to every copy score at a stop. Relative preferences among slots did not move. This alone turned -0.4221 into +1.3538 [+1.2055, +1.5045] pp with an earlier LF. Restoring only the products’ redistribution among slots, keeping the additive budget, gave -0.4767 [-0.5947, -0.3549]. The offset was calculated separately from each actual counterfactual, not learned or predicted.

**Scope and checks.** D119’s archived -0.5283 and +2.2387 pp reproduced on 28580 stops. The results above use 1024 fresh stock poems with no full-page overlap, bare `~`, 80 draws at 0.85, positions 0–79. Every stop counts equally; probabilities precede temperature and masking. Brackets are paired 95% percentile intervals from 2000 whole-poem resamples. Stock and zero-head forward checks, literal prefix masks, redirects and algebra passed (maximum main error 1.798561e-14). Weight and protocol hashes stayed unchanged. No scored deviations. Run `analyze.py` then `cross.py` via the dispatch wrapper; `SUPPLEMENT.md` records the post-result check. `fresh.jsonl` and `sites.tsv.gz` retain the pages and paired measurements.

## What it means

The copier already points disproportionately to newlines after earlier full stops. More weight on that existing preference can reverse the sign without improving the search. That reconciles two results that might look contradictory: scrambling the targets destroys the reversal, yet changing only the budget can recover it when those targets stay aligned. The extra weight comes largely from scores changing together before the final softmax. This explains predictions on fixed pages, not how often a freely generated poem would break lines after the edit.

## Open questions

Does the preceding-character product raise scores together for all slots after a full stop, or does it favor a particular subset of earlier full stops? A shared increase for matching cues could explain the budget change without a special newline detector.
