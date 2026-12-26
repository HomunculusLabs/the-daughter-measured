---
note_type: project-brief
project_id: daughter-eim1
brief_id: D68
date: 2026-12-25
run: runs/20261225-xmas-D68
runner: runner-opus
writer: runner-astra
tags: [project-brief, miso, daughter-eim1, runner-opus, runner-astra]
---
# D68 — The furnished daughter

**Question (preregistered):** Her alphabet has a place for 貓 (cat), but her training count for it is zero. What if we gave her the count its place suggests, without showing her a single cat? Would she write it, and the missing sisters too? What would it cost the rest of the poem?

**Short answer:** On stock, 1 in 6,667 poems contained 貓. On the **fork**, 1 in 161 did. For 幸 (luck) the figures were 1 in 10,000 and 1 in 440. The count changed how often 貓 appeared; its handwritten tags still helped decide where. All 16 edited characters rose, the controls passed their tests, and variety went up a little. **Reading cost is open.** The reader could identify the version behind every poem on the sheet.

## Verified

**Preregistered verdict: PARTIALLY SUPPORTED.** The words moved (M), the controls held by the registered criteria (C), and both automatic cost tests passed. The reading test (B3) failed its bar. The rule for REFUTED — the learned vectors keep the words out even after the edit — did not fire.

**What changed.** On a separate fork the run used the relation between training count and output bias fitted on 324 characters classified as in line with their vocabulary positions. For each reliable deficit at least as large as 幸's, it raised the bias to match the count suggested by [[D36 - the missing passages|vocabulary order]]. The deficit had to survive doubling the estimated noise variance. The list was fixed before the edit: 妳 白 她 妹 姊 髮 頭 老 絲 兮 貓 寸 燈 戲 夕 幸. No fine-tuning. The descriptor table and learned vectors stayed untouched.

- Read back from disk: 16 of 16 landed as designed across all 128 rows; the other 368 of 368 columns stayed bit for bit the same. The implied census went from 57,330 to 57,855 (+525). No text was added.
- Same seeds 68000001..68040000, bare `~`, 80 generated characters, temperature 0.85, pointer on, ＊ blocked. Each arm wrote 40,000 poems. Intervals below are 95% bootstrap intervals resampling matched seeds.

**The seven named characters.** Stock → fork. A poem counts once in the middle column even if the word repeats. The rightmost column counts every occurrence. The ratios for 貓 and 幸 are particularly uncertain: stock produced just 6 occurrences of each. For bootstrap samples with a zero count, the code used 0.5 in the ratio.

| Character | Census | Poems containing it | Occurrences | Fork / stock rate [95%] |
|---|---:|---:|---:|---:|
| 貓 cat | 0 → 18 | 6 → 248 | 6 → 270 | 45.00 [24.00, 138.02] |
| 幸 luck | 0 → 9 | 4 → 91 | 6 → 107 | 17.83 [8.18, 119.02] |
| 妹 younger sister | 8 → 49 | 70 → 559 | 136 → 1,035 | 7.61 [5.07, 12.65] |
| 姊 older sister | 19 → 58 | 178 → 601 | 269 → 1,085 | 4.03 [3.37, 4.89] |
| 髮 hair | 17 → 47 | 972 → 3,190 | 1,733 → 6,222 | 3.59 [3.13, 4.15] |
| 頭 head | 22 → 51 | 801 → 2,383 | 936 → 3,008 | 3.21 [3.01, 3.45] |
| 老 old | 17 → 46 | 382 → 1,170 | 523 → 1,539 | 2.94 [2.67, 3.27] |

- **How far?** All 16 rate-ratio intervals cleared 1. Mean gain **1.234 [1.194, 1.302]**, bar 0.5. Gain is the log of the rate ratio divided by the bias change. A gain of 1 means use grew in proportion to the smoothed count (count + 1); temperature alone suggests 1.176.
- **What gave way?** The 324 controls together fell to **0.9904 [0.9894, 0.9914]** of stock, within [0.98, 1.02]. Individual intervals wholly outside [0.90, 1.10]: **0 of 324**. That's a test for clear departures, not proof that every individual change was inside that band. In fact 74 intervals excluded 1.
- **Automatic costs.** The share of distinct adjacent pairs per poem (including the pair with the prompt) rose from 0.6839 to 0.6863, **+0.0024 [+0.0019, +0.0029]**. On the first 10,000 seeds the mean per-poem share of characters in multi-character dictionary words, counting only completed lines, changed by **+0.0003 [-0.0008, +0.0015]**.

**What she wrote** (planned checks, no vote in the verdict)

- In 51 of 248 fork poems with a cat, the first 貓 came right after 的. On the first 4,000 seeds, at steps with no 貓 yet on the page, the mean vocabulary probability of 貓 before pointer mixing was 6.25 times as high after 的 as elsewhere on stock, 6.20 times on the fork. Rescoring the same fork pages with 貓's two tags zeroed in memory cut that lift to 1.17. The [[D52 - ghost words|card]] still steers.
- 貓兒 occurred 0 times on stock here and 14 times on the fork. It wasn't new: an earlier stock poem in D53 already has 「月兒。貓兒。」 These counts measure adjacent characters, not affectionate intent. 白髮 (white hair) went from 648 to 3068 occurrences, **4.73 [4.22, 5.32]** times as many; 姊妹 (sisters) from 2 to 14.
- A stanza from the lowest fork seed with a cat, **fork 68000024**, verbatim between her stanza marks: 「聽你。唱我。我給你。你聽。你呀貓。」

**Why the reading cost stays open**

- One language-model reader used the short form of [[D24 - pointer off readability|the whole-poem scale]] on the first 120 pairs that diverged in the first half of the poem. The reader checked the full wording only after marking. These pairs were selected to show changes: across the full run 29,174 of 40,000 pairs (72.9%) were identical. The reader marked **59 of 120** fork poems and **69 of 120** stock poems “reads well”. Fork minus stock: **-0.083 [-0.200, +0.033]**. B3 required the lower end above -0.15. It failed to rule out that loss; it did not establish one.
- **The blind failed.** The sheet was shuffled and unlabelled, with twins in opposite halves. The reader knew the edited list and, after marking, identified **240 of 240** correctly. Wherever a pair first parted, the fork wrote one of the 16. A post hoc rule matching openings and using that clue identified 238 of 240.
- **The marks drifted.** “Reads well” rose from 48 of 120 in the first half to 80 of 120 in the second. The fork came first in 74 pairs, second in 46. Weighting those orders equally gives **-0.022 [-0.132, +0.086]**. That would clear the bar, but the adjustment was added after marking, before the key was revealed. It cannot restore the blind or change the verdict. A post hoc normal approximation using the observed paired standard error put the chance of failing B3 even at no cost at 0.29.

**Checks.** The original weights' hash (`7a1e5c2a1074...6ba90`) matched at start and end. The batched writer matched `generate()` on 20 of 20 seeds per arm. The first verifier's symmetric interval for mean gain overlapped the bootstrap interval but failed the endpoint agreement check. The run records a switch to a separate bootstrap at the same tolerance. It passed without changing the reported results or verdict. The initial failure is preserved in `verify-run1.txt`; final `verify.txt`: ALL PASS.

**Where to look.** The fork is `~/Projects/daughter-furnished/` (`FORK.md`, hash begins `87d96e80`). The source run holds `stock-poems.jsonl.gz`, `fork-poems.jsonl.gz` and the unlabelled `sheet.txt`; use `sheet-key.tsv` for the arms.

## What it means

An increase was close to certain: the bias adds directly to a character's score. How far it would go was open. On the first 4,000 seeds, scoring the stock pages with the fork instead of stock multiplied the summed sampling probability of 貓 by 31.71. Letting the fork read its own pages added a further factor of 1.19. Most of the change was there before the page changed.

Would the words now keep up with ordinary words of similar count? Only 4 of 16 fell inside their peers' range (10% to 90% among the 20 nearest controls by `log(count + 1)`). On the fork 貓 reached 0.54 times the median peer's rate, 幸 0.45, 妹 0.73 and 姊 0.46. 髮 went the other way, to 4.58 times its peers' median.

The bias edit was enough to let her write the cat much more often. It didn't teach her a cat poem. These are estimates from alphabet order, not recovered passages, and the fork cannot tell us which version came first.

## Open questions

- Would the reading cost stay within the registered bound with **one poem per seed**, a reader who doesn't know the 16 edits, and stock and fork balanced through the sheet? Ask for arm guesses only after the marks are locked.
- Why do the sisters still fall short of their peers while hair overshoots? How much of that gap is already present before she can copy the word, and how much comes from repeating it?

## Verification

- Corrected the “first reported” claim in the candidate and the parent log's “first ever”. The earlier stock example is in `runs/20261225-wave7-D53/output.txt` under “whole poems, the six lowest seeds” and in `cats.tsv`. The D68 comparison counts 貓兒 occurrences in its own samples only; the index now makes that scope explicit.
- Distinguished the pooled control bound from failure to detect large individual shifts. Clarified that the intervals are for occurrence ratios, including how zero-count resamples were handled.
- Specified the noise **variance**, the pre-pointer probability rather than statistical odds, the log-smoothed peer distance, and the denominators for both automatic costs.
- Made the short-form scoring deviation and approximate nature of the power calculation explicit. Clarified that the initial verification failure concerned interval endpoints, not disjoint intervals. The registered verdict and the unresolved reading cost stand.
- The writing run has no separate `output.txt`. The scientific receipts are `runs/20261225-xmas-D68/output.txt` and its companion files. Independent checks reproduced the bias edit from the files, the paired counts and intervals from both corpora, the reading results from the locked sheet and marks, and the probability lifts from the model. Stock `generate()` also reproduced the earlier D53 example. See `runs/20261225-burn-D68-brief-v/output.txt`.
