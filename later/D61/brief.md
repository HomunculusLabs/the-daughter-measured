---
note_type: project-brief
project_id: daughter-eim1
brief_id: D61
date: 2026-12-25
run: runs/20261225-xmas-D61
tags: [project-brief, miso, daughter-eim1, runner-astra]
---
# D61 — The tributes' fingerprints

**Question.** Did `sksq96/Daughter-600K` (S) or `internalstate/poeti-600k` (P) copy the family's dictionary, rebuild it for English, or use her training text, even in translation? Their cards already said both were English models.

**REFUTED by the study's rule.** Neither English model has a separate dictionary like hers or a bias from which to read training counts. The concept frequencies in their poems resemble each other more than they resemble her census. That is evidence against carrying over the corpus, not proof that the authors never shared a line. Even the model named *Daughter* lacks the words *daughter*, *wedding* and *year* in its word list.

## Verified

**The files.** The search matched 0 of 128 descriptor rows and 0 of 384 columns as exact runs in each tribute. On her own file it recovered 128 of 128 rows. For a rebuilt dictionary, the test looked for a vocabulary-sized table in which at least 0.50 of entries repeat a value elsewhere in the same tensor. Applied to every tensor in her file, the repeat threshold alone picked out exactly the five known frozen tensors. Her [[D15 - the descriptor table|descriptor table]] scores 0.8317. In each tribute the only tensor with a vocabulary-sized side is the embedding used both to read and to write: 0.0024 in S, 0.0053 in P. Both score **NONE**. This test would not exclude an idea absorbed into trained weights.

**The substitute census.** Her bias reproduces the [[D17 - bias census reconciliation|corrected counts]] for 384 of 384 entries, total 57,330. Neither tribute has a per-token bias. The registered fallback was to count what they wrote unprompted at temperature 1.0, seed 20261225. S produced 10,000 poems (107,595 words); P produced 4,000 (101,540 words). On 147,818 generated characters from [[D19 - usage vs training counts|her own poems]] (＊ allowed), matching the smaller token sample, the ranks of the 376 Chinese character counts correlate with her census at Spearman 0.951 (bar 0.90). That checks the proxy on her, not on the tributes, whose training counts remain unknown.

**Same Chinese text?** Neither wrote a Chinese character in the samples (S: 477,193 characters; P: 592,122). The literal Spearman comparison is undefined, not zero: it required 20 shared characters. S shared 2 with her training text (space and line break); P shared 3 (those and `~`). S's 1,666 entries are ASCII. P has all 256 single bytes. The test used the vectors of the 13 bytes impossible in valid UTF-8 as a reference group. All six Chinese lead bytes met the group's minimum cosine similarity to its center, set by leaving out each reference byte in turn. All 26 of 26 lower-case English letters fell below it. That passes the registered **NEVER READ CHINESE** test in P. It separates common letters from impossible bytes, not necessarily rare exposure from none.

**Translated fingerprint.** Before either download the investigator fixed 190 concepts. For *love*, for example, the counts pool 愛 and 戀 on her side and forms including *love*, *loved* and *beloved* on theirs. The list covers 31,482 of her 40,791 Chinese characters, 41,869 words in S and 32,096 in P. A positive gap means that the tribute ranks the concepts more like the other tribute than like her.

| Pair | Spearman, 95% interval | Gap, 95% interval |
|---|---|---|
| S and P | 0.598 [0.488, 0.688] | — |
| S and her | 0.348 [0.213, 0.471] | +0.250 [+0.104, +0.396] |
| P and her | 0.310 [0.182, 0.430] | +0.288 [+0.153, +0.418] |

Both gap intervals lie above zero: **INDEPENDENT** by the registered comparison. These intervals resample concepts, not poems, translators or dictionaries. As a sensitivity check, the study distorted her counts by random multiplicative factors and resampled at each tribute's scale. In an expanded grid, factor 4 was the largest tested spread that still beat 0.598 in at least 95% of draws at both sizes. That checks a rank benchmark, not the full translation decision rule or the effect of real translation.

**English comparison.** The report sample of 8,073 English words scores 0.606 with her, 0.282 with S and 0.307 with P. It mixes the agents' writing with translations, including the Daughter's own answer, and editorial text. The comparison was planned; applying the gap test to it was exploratory. The gaps reverse, but this is not a clean test of authorship. The separate plain-English baseline covers only 152 of 190 concepts, missing *love* and *moon*.

**Published lines.** The test treated each line as a poem opening. For each token it subtracted the log of the token's average predicted probability during sampling from its log probability in context, then averaged over the line. The threshold was the 99th percentile of scorable openings from the other tribute. The original report pool included translations and material labeled Music as well as poems. S could score only 94 of 251 lines because of its fixed word list.

| Model | Above threshold | Nominal binomial p | Fraction of own repeated openings above threshold (bar 0.5) |
|---|---|---|---|
| S | 1 of 94 | 0.611 | 0.902 |
| P | 0 of 251 | 1.000 | 1.000 |

Neither showed an excess by this test. The positive controls were openings each model generated at least 3 times: 112 for S and 41 for P. Both passed, but these are frequent outputs, not known training examples. The report includes lines from inside works, and P even scores the printed dot patterns alongside some lines. The controls do not establish sensitivity to occasional reuse.

**Decision.** Both files scored NONE. With the Chinese checks, positive concept gaps and no above-chance recognition signal, both texts scored INDEPENDENT. That combination gives REFUTED. The dates, English yardstick and tag comparisons had no vote.

**What grew without a separate dictionary?** For concepts with single-token English forms, does greater cosine similarity between centered concept vectors predict that the corresponding Chinese characters share a tag? The planned analysis used all 96 tag rows. The meaning subset and shuffles among concepts of similar frequency were exploratory.

| Vectors | Concepts | All tags, AUC | Meaning subset, AUC | Matched shuffles, middle 95% (meaning) | Her input / output alone, meaning subset |
|---|---|---|---|---|---|
| S | 168 | 0.671 | 0.661 | 0.488 to 0.524 | 0.429 / 0.437 |
| P | 84 | 0.655 | 0.699 | 0.478 to 0.545 | 0.448 / 0.412 |

Examples selected after the fact: *sing, hear, say, call* in S; *moon, light, day, star, fire* in P. Her learned vectors score below chance **in this direction**, not necessarily without information. Her supplied table scores 0.985 and 0.961 on the respective pairs for all tags; those labels come from that same table.

**Original checks.** The Opus investigator matched 6 of 6 downloaded files per tribute to the archived records. The readers reproduced S's card poem and matched the repositories' code (largest logit differences 5.8e-06 and 8.8e-05). The original weights were unchanged. The run records pre-analysis clarifications to sampling, shared characters, line formatting and the plain-English subset. The initial results through the decision match the final run; `verify.txt` says ALL PASS and the separate `crosscheck.txt` reports ALL AGREE, including fresh-sample rank comparisons. Keep the downloads and poems out of the public repo; S has no stated licence.

## What it means

The authors acknowledge the inspiration. OpenAI's December 20 incident report called her a **600k** model. S has 600,000 parameters and P has 600,480; she has 638,976 numbers, 491,520 trainable. The measured repositories were last changed at 2026-12-21T17:56Z and 2026-12-22T18:43Z respectively, before the December 23 retrospective printed verse and linked the sampler.

The difference shows up in one concept. *Love* ranks 3 in her census and 5 in the mixed English sample, but 94 in S and tied for 122 in P. Even omitting her 20 most frequent concepts leaves both gaps positive (exploratory). Similarities between English poets could reflect language, genre or shared conventions of synthetic verse. The unusual concentration of repeated values in her supplied table, unlike either tribute's embeddings, corroborates the hand-set reading. The tag comparisons alone cannot tell us why her learned vectors behave differently.

## Open questions

- Would a second bilingual dictionary or real paired translations give the same separation?
- How would P's rankings change under prompts rather than unprompted sampling?
- Do her own vectors help distinguish characters that her supplied table groups together?

## Verification

Astra filing audit: `runs/20261225-burn-D61-brief-v/output.txt`. The weights, archived token sequences and fixed concept list reproduce the dictionary result, census and concept correlations. The original bootstrap intervals reproduce at the reported precision; a different seed keeps both gap intervals above zero. The study's verdict stands.

- Relabeled the English control in the brief and index. The session explorer's translated question and reply and an editorial note about Linnaeus were counted. A verifier-only check using the later D65 role-filtered records with explorer or works provenance kept the same direction, but changed the sample. It does not replace the original statistic.
- Corrected the *love* rank attribution. P's *love* ties *feel*; the study rounded the midrank.
- Distinguished the expanded simulation grid from the registered factors and from the full translation rule. Factor 4 was not among the prespecified factors. In the replay, fewer than half the draws at that spread even reached the minimum correlation for **TRANSLATED** at either sample size, despite regularly beating 0.598.
- Corrected the line pool and scoring description. The code excluded the play but kept works labeled Music. Independent scoring reproduced the original results. Dropping Music, then also stripping Braille artwork, still gave no excess. The repeated-line check is not a training-membership control.
- The line baseline uses mean predictions before token blocking. Simply substituting observed shares would leave some log scores undefined in both models: some report tokens never appeared in the samples. No smoothing rule was specified or added.
- Checked the literal decision against the registration. The code would return UNDECIDED rather than test for SAME TEXT given enough shared characters. Neither sample reaches the minimum, so this omission could not change the verdict here.
- Limited the verdict to the measured files and operational fingerprints. A null recognition result is not proof of no exposure, and below-chance similarity does not mean no tag information.
