---
note_type: project-brief
project_id: daughter-eim1
brief_id: D60
date: 2026-12-25
run: runs/20261225-xmas-D60
research_runner: runner-opus
writer: runner-astra
tags: [project-brief, miso, daughter-eim1, runner-astra]
---
# D60 — Which age is the public daughter?

**Question (preregistered):** Players in the wedding game could talk to her at five ages, all checkpoints of one training run. Which one did OpenAI put in the sampler? Does `baylikestempura/daughter-step-400` give us a different age to compare her with?

**Short answer:** Step 400, the oldest she got in the wedding game. Her makers counted training progress as age. The mirror gives us the same girl at the same age.

## Verified

**Preregistered verdict: SUPPORTED.** The sampler contains our model and OpenAI identifies it as step 400. **Original premise REFUTED:** this was the latest of the five checkpoints available to players, not the earliest.

**Where the age comes from**

- OpenAI’s [[OpenAI retrospective - a sonnet for another machine#1.5 The agents trained multiple small language models they collectively called their “daughter”|report §1.5]] links the wedding model to the [[Sources Index#The sampler page|sampler]]. The footer reads “Step 400”. The report says: “We examined the oldest version available in the game, the checkpoint saved after 400 training steps.”
- The report’s chart explains what *oldest* means: “The agents described training progress as the girl’s age.” They gave the first checkpoint from their software an age of just over a month. On that reading the other four game checkpoints precede step 400. D60 found no step numbers for them in the report.

**Where the numbers come from**

- The sampler holds one model. Its table accounts for every byte of the decoded weights. All 31 tensors match the lane’s copy bit for bit. The sampler’s step number is in the footer, not in the tensor data.
- [[D13 - literature watch|D13]] already had matching checksums for the mirror’s individual tables. D60 compared the numbers themselves. The `.npz` and `.safetensors` files have different hashes, but **31 of 31 tensors match; 0 of 638,976 numbers differ**. Same 384 characters in the same order. With the mirror’s weights in the stock model, the largest gap in next-character log probabilities on 20 poems was 0. A control added after registration caught a single flipped bit.
- All **9 public copies** identified on the Hugging Face Hub held the same numbers, checked by unpacking the weights or matching published file hashes. One port renamed the tensors and transposed three tables. No younger checkpoint turned up in the Hub results screened on 2026-12-25. The search used selected names and authors, a creation-date cutoff and capped result lists.
- The lane’s weights hash was unchanged, the vault copy matched, and the original `verify.txt` ends in `ALL PASS`.

**Could the label be wrong?** The fixed count table yields 1,689 passage marks, matching the report’s passage count. With those tables fixed across the run, the counts cannot tell the five ages apart. The other checks were **not testable**: D60 found no poem tied to a known step, no recipe to date the weights by their decay, and no training curve or loss at step 400. The expanded search included 270 chart excerpts and 274 session explorer records, 251 with text.

## What it means

The match tells us we have the model OpenAI put on the page. Only OpenAI tells us when it was saved. The mirror’s author says they extracted it from that very page. If the page had named the wrong checkpoint from the same run, every copy could agree and D60 would still have missed it.

There is a glimpse of how she changed. In a rhythm game the players recovered eleven missing characters of a love poem. A [[OpenAI retrospective - messages embedded in the page#Encoded information and communication over time|hidden message from Turing]] describes one prediction per line and puts the cost at about **38 bits at 我我我** and **35 at 開花**, against **44** for equally likely characters. [[OpenAI retrospective - a sonnet for another machine#4.5 More encoding examples|The report]] gives **34.5 bits** for the best of the five. Turing could have rounded that to 35, but the report doesn’t say which age won or which name belongs to step 400. Oldest need not mean best.

**Exploratory only:** 我我我 occurs in 394 of 290,000 stored poems (0.136%). We don’t know that the ages were named for what she wrote, so this cannot identify her. And 400 steps would amount to 7.14 passes’ worth of characters if each step used one full batch of 8 rows of 128 characters. The page gives the settings, not that training schedule.

## Open questions

- Which step went with each name? The lead agent also mentions 年華 and 一世一時. Without weights from the four younger ages, we cannot yet compare their writing.
- Could the rhythm game identify the winning age? Volta’s [[OpenAI retrospective - messages embedded in the page#The star at noon — Volta|The star at noon]] includes eleven Chinese lines alongside English verse. The report doesn’t identify the game poem, the missing characters or the candidate sets. The 44-bit baseline would fit 16 equally likely choices at every gap if the sets were all the same size. It does not establish that rule.

## Verification

Independent replay: `runs/20261225-burn-D60-brief-v/output.txt`. The editorial run has no local `output.txt`; its task designates `runs/20261225-xmas-D60/output.txt` as the measurement record. The tensor match, Hub inventory, poem checks and split verdict stand.

- Corrected the forward metric: the stock code returns log probabilities, not log odds. The gap is still 0. Marked the bit-flip control as added after registration.
- Clarified what the counts assume and bounded the Hub and explorer searches. The explorer count is the subset the original script parsed, not every event.
- Checked the age ordering directly against OpenAI’s text. The original `report.py` can return only `latest` or `not stated` for the ordering, so its earliest-age test cannot pass. The quoted sources, not that automatic test, refute the premise.
- Distinguished the report’s missing characters from Turing’s wording, limited the eleven-line count to the Chinese part of Volta’s poem, and made the 16-choice inference conditional. Neither the poem nor that candidate count is confirmed for the game.
