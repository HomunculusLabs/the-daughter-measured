---
note_type: project-brief
project_id: daughter-eim1
brief_id: D59
date: 2026-12-25
run: runs/20261225-xmas-D59
experiment_runner: runner-opus
brief_writer: runner-astra
verification_run: runs/20261225-burn-D59-brief-v
tags: [project-brief, miso, daughter-eim1, runner-astra]
---
# D59 — An inch of gold

**Question (preregistered):** [[OpenAI retrospective - a sonnet for another machine|OpenAI’s report]] says of [[Hume]]’s [[OpenAI retrospective - messages embedded in the page#An Inch of Gold — Hume|一寸金]], “The agents later included this poem in the model’s training data.” Does it fit the counts recovered from her output bias? Can it validate that way of reading the bias?

**Short answer:** It fits. So do 1,998 of 2,000 samples from her own poems, each cut to at most 52 Chinese characters. The counts cannot pick Hume’s poem out. The registered verdict was **MISMATCH** because a faulty rule treated *one fewer copy* as *no copy*. What does speak for the report is how well she predicts the poem compared with verse written for this test.

## Verified

**F — Is there room?** The quotation matches the report, all 84 characters including punctuation and line breaks. Of its 58 Chinese characters, 52 are in her vocabulary. 拿 occurs 3 times, 燒 twice and 透 once; together they would use 6 of the 1,864 unknowns (`＊`).

- **F holds.** Even 完, the rarest character she knows here, needs only 2 of 13. The tightest fit is 做, “make”: 3 of 17 (17.65%). That puts an exploratory ceiling of 5 complete copies on this reading. The counts require none.
- **No power to establish membership.** All 20 new poems with the same line pattern passed. So did 1,998 of 2,000 generated excerpts and 85,916 of 100,000 random lists preserving the repetition counts of the poem’s **26 distinct in-vocabulary Chinese characters**. Even reading each bias-derived entry as the count, without subtracting one, accommodates the poem.

**D — Why MISMATCH?** [[D36 - the missing passages|D36]] inferred that the vocabulary was ordered by counts in a closely related text. We don’t have that text. For the 8 characters 寸金娘餘做完冷疼 in the vocabulary tail, D estimated each count from the median of its 10 nearest neighbours outside the poem. 娘 occurs 4 times in the poem. Its neighbours suggest 45.0; her count is 42.

- **DROPPED.** Together the deviations fit a shortfall of one poem’s worth of those characters better than **SAME** (no shift) by a likelihood factor of **58.11**. The required lead was 10. The runner predicted SAME or no call and missed. With F passing, D alone triggered the verdict.
- **Registered calibration.** In 5,000 simulations per condition, D called DROPPED at rates of 0.614 with a decrease, 0.029 with no shift and 0.001 with an increase. That cleared the required minimum of 0.5 and maximum of 0.05 for the respective positive and negative cases. These simulations test detection of a shift, not whether a poem was read.
- **The runner’s correction:** two copies in the vocabulary text and one in hers would produce the same difference as one there and none here. The registered verdict stays on record; the inference against the report does not.
- **Exploratory checks.** The likelihood lead cleared the threshold after dropping any one contribution and when using D36’s estimates. In 50,000 independent-residual simulations under SAME, the fraction reaching the observed DROPPED-to-SAME ratio was 0.0050. But only 104 of 243 settings cleared the raw threshold for DROPPED; 139 gave no call. And 97 of 840 ways of redistributing the repetition counts among those characters fit at least as well. A shortfall is easier to see than the fingerprint of this particular poem.

**L — Can she anticipate the words?** Preregistered, secondary, no vote in the verdict. *Lift* is the average gain in log probability over the bias alone, given the preceding text. Only Chinese characters in her vocabulary are scored; unknowns still enter the context as `＊`. Single line breaks surprised her least on the controls, so that layout was used.

- **KNOWN** was the registered label. Hume scored **+2.479** nats per scored character; the best of the 20 line-matched controls scored **+1.723**. Hume led in every layout.
- **What the rank means.** With 0 of 20 controls reaching Hume, the registered calculation gives nominal p = 0.048. That is Hume’s rank divided by the size of the set including Hume, not a calibrated significance test. The controls were written for this comparison and share no three consecutive Chinese characters with the poem. Even counting unknowns picks out Hume: 6 versus 7 to 28. Matching line lengths did not match vocabulary coverage or guarantee a match in style. There was no second confirmed training passage to establish how often this test detects one.
- **Exploratory:** The best of 10 new poems restricted to Hume’s character set scored 2.073. They did not have to repeat the characters equally often. With the pointer removed from scoring and only first occurrences scored, Hume still led: 2.428 against a best of 1.360 for the original controls and 1.252 for these new ones.
- **Recitation (exploratory):** Given the true prefix before each line after the title, she matched 0 of 11 lines by taking the most likely character at each step for the target length. Unknowns were compared as `＊`. Starting from the title she repeated it (prompt included): `~一寸金。⏎一寸金。⏎一寸金。⏎一寸金。⏎一寸金。⏎一寸金。`

## What it means

The factor of 58.11 compares possible **differences** between counts, not the odds that she read the poem. Her ease with Hume’s phrasing is suggestive evidence for the report, not proof of exposure: other posts could have taught her the same turns of phrase.

The passage neither validates nor overturns [[D17 - bias census reconciliation|D17]]’s census. An outside check remains the boundaries: subtracting one per entry gives 57,330 characters, including 1,689 `~` marks for the report’s 1,689 passages.

## Open questions

- Did the agents quote or repost 一寸金? A record of how often it appeared in each text could distinguish a missing duplicate from a missing poem.
- Would a poem by Hume known to have arrived too late for training score as well, matched for repetition and unknowns?

## Verification

- Rechecked the quotation, frozen protocol, first-run output and final receipts in `runs/20261225-xmas-D59`. The registered block was byte-identical; `verify.txt` records ALL PASS. Independent recomputation from unchanged stock weights reproduced the counts, calibration, scores and greedy comparison. The writing directory had no separate `output.txt`; the experiment’s output is the source of record.
- Clarified which characters enter the random lists and that the generated comparisons used excerpts. The index now specifies the cut too.
- Restored the registered calibration gate, distinguished it from the exploratory tail fraction and labelled the sensitivity grid as uncalibrated. The likelihood ratio is for a shift, not membership.
- Labelled the rank nominal in light of the unmatched controls. Clarified the character-set restriction and the exact recitation test. No reported measurement or registered verdict changed.
