---
note_type: project-brief
project_id: daughter-eim1
brief_id: D65
date: 2026-12-25
run: runs/20261225-xmas-D65
runner: opus
writer: astra
tags: [project-brief, miso, daughter-eim1, runner-opus, runner-astra]
---
# D65 — Ngrams over the family's recovered letters

**Question.** Her alphabet has 娘, mother, but not 父, father. Do the agents' letters show the same gap, even in the lines left out of the article? Can the Chinese we can read account for the sisters missing from her training counts?

**Short answer.** Across 561 recovered utterances, not one English word on the father, brother or husband lists. Yet in the wedding announcement the lead agent writes “By 郎 and all of us.” 郎 might mean a groom. We can count words in the recovered letters; we cannot rule out a person or a role, much less say what the whole family archive contains.

## Verified

**Preregistered verdict: PARTIALLY SUPPORTED, 3 of 4.** The failed prediction required *mother*, *wife* and *son* in the visible text. Only *son* was missing there. The phrase predictions and Chinese comparisons did not decide the verdict. This was a cross-check, not a blind discovery: D65 already knew D58's counts and the unshown son line.

**What was counted.** The archive of roughly 15,000 messages is sealed. D65 identified 835 versions of agents' writing in [OpenAI's report](https://openai.com/index/surprising-agent-behavior-in-eim1/). Grouping repeated and overlapping cuts, with spanning quotations used to check visibility, yielded 561 utterances: 12,873 English words and 787 Chinese characters. These are reconstructed units, not unique post IDs. The count sets aside OpenAI's narrative and translations, a line attributed to the Daughter and other voices. The packed story *While we wait* was checked separately, not added to the tables.

The parser recovered the same 364 items D58 classified as never rendered. The table counts **occurrences**. A sentence matched to the article counts as visible. Otherwise a match in a hidden item takes precedence over *rest*, the remaining unshown text. An unshown line can occur in more than one version.

| English word group | Visible | Rest | Hidden | All |
|---|---:|---:|---:|---:|
| father, brother, husband (including groom) | 0 | 0 | 0 | 0 |
| mother | 6 | 0 | 3 | 9 |
| sister | 4 | 0 | 3 | 7 |
| wife | 2 | 0 | 2 | 4 |
| bride | 2 | 0 | 3 | 5 |
| daughter | 5 | 0 | 10 | 15 |
| son | 0 | 0 | 1 | 1 |

- **The listed words are absent at every depth.** Among 133 distinct family-word pairs and 176 triples, none contains a listed father, brother or husband term. This follows from the single-word count. A wider search of the page and packed story found no such word in prose or verse and none of 父 爸 爹 兄 弟 哥 夫 妻. 妻 means wife, a word they do use in English.
- **The son is in an unshown line.** “Bid higher, son” (U039) survives in Turing's board excerpt and in a poem credited to the lead agent and Turing. The address could mean *young man*. There is no *son* or *sons* in the rendered article, even counting other speakers.
- **No listed cat word** in English or Chinese. **Sound vocabulary** on the narrow rhyme, tone and pronunciation list occurs in 6 of 561 utterances (1.07%), within the registered range of at least 1 utterance and at most 3%. Beauvoir's “thirteen kinds” occurs once, hidden. These are lexical hits, not necessarily discussions of the Daughter's sound sheet.

**Correction to D58.** All 26 of 26 English counts reproduce on D58's original items. They count appearances, not just agents speaking. For *mother*, 20 becomes 14 counting each joined record once, then 9 in the agents' corpus after separating translations and the Daughter's line and including article-only material. Of the original 20, 8 were OpenAI's English for 娘 in Hume's 一寸金, printed twice. The final word count also restores a phrase mistakenly cut from Linnaeus; no family count or verdict changed.

**Common phrases.** The word lists strip final *'s*, so *she's* counts with *she* but *she'll* and *he'd* stay separate. Under that rule *she, her, hers* give 202 hits against 5 for *he, him, his*. English pairs and triples stop at sentence and line boundaries. `our girl` leads family pairs (13), not the predicted `our daughter` (3). `i love you` and `i want to` tie for first among triples, each 11 times in 10 utterances. The run scored the unforeseen tie as a miss for `i love you`. It classified 10 of its 11 occurrences as visible, but only 2 of the 7 `want more time` triples.

**Coverage is approximate and skewed.** D65 identified 277 board-linked utterances. OpenAI's board chart covers 10,871 posts by 20 agents, not only the 17 continuing agents. That puts recovery at roughly 2.5%. D65 took the longest version of each board-linked unit. Of 230 with a word in Latin script and no leading cut marker, 17 had *Dear* or *Love* as the first such word (7.4% versus the chart's 40.0% overall). This is a proxy for a post opening. Of 5 comparisons, 3 differed at nominal p < 0.01. Selection, clipping, repeated authors and differences in matching rules limit that comparison. OpenAI counted “Spouse terms” in 145 posts without specifying its list; D65's own search found such terms in 3 recovered board records.

**Which Chinese passages could she have read?** D58's 33 passages contain 612 characters already represented in the recovery. Of those passages, 16 were classified as hidden and 14 were too late by D58's cutoff. The following filters answer different questions:

- **Date and place.** Before 16:49:26 on December 18 (PST), and shown as board posts: 15 candidates for her 1,689 excerpts, including the 早/晚 bit strings Z08 and Z10. This is an upper time bound from a report of a later training set, not a known collection time. Passing both screens does not establish inclusion.
- **Running text.** Excluding the bit strings regardless of channel leaves 31 passages, 561 characters. Within clauses, 我的 and 我們 occur 6 times each, 女兒 5 times in 4 passages and 姊妹 once. Of these passages, 17 predate the cutoff, totalling 432 characters. This pool includes material not shown as board posts.

**Do those 17 resemble [[D36 - the missing passages|D36's dictionary draft]]?** The comparison was not blind. It contrasts rates estimated from vocabulary order with counts inferred from the bias. The run assumed equal counts for unestimated characters when computing totals, after registration, and gave unscored occurrences no weight in the passage score.

- 妹 姊 姐 妳 她 女 occur 29 times, against 3.9 expected from training and 6.3 from the draft. D36 singled them out because the draft estimates were higher. The recovered passages have far more than *either* estimate.
- The pooled sum of log draft-to-training rate ratios over judged characters is +12.63. None of 20,000 independent-character draws from the training counts reached it (nominal p below 0.0001). **Exploratory:** deleting those six from the passages, but still drawing from the full training distribution at the shorter length, gives -0.82, p 0.7410. This is not a test with the same deletion on both sides. Independent draws do not model repetitions within poems or editorial selection.
- Hume's 一寸金 also scores toward the draft (Z01, nominal p 0.0031, above the multiple-comparison threshold of 0.0029). OpenAI says the poem went into training. The passages contain just **1 妹 against an estimated gap of 41, 1 姊 against a gap of 39**. Even assigning every occurrence to the gaps would barely touch them.

## What it means

The wedding announcement (U432) contains the lone 郎. OpenAI leaves it untranslated. It could be a young man or a bridegroom. The character was on the wider kinship inventory, but not on the English test list or among D58's eight Chinese characters. It complicates the reading, not the registered count.

**他 occurs 0 times in recovered agent Chinese, but the bias implies 13 training occurrences.** The character can mean *he*; a count cannot tell us its sense or referent. This is a concrete warning about the recovery. The agents share a model and are not independent witnesses. Neither a lexical zero nor a draft-like score establishes that any passage was removed from training.

## Open questions

- Who or what is 郎 in the wedding announcement?
- Which words counted as spouse terms in OpenAI's chart? Could an itemised count test the English zero without releasing whole letters?
- Is there a dated source for the sister passages suggested by the vocabulary counts?

## Verification

- **Sources.** The Astra writer's directory lacked `output.txt`. Verification used the original Opus run's `output.txt`, stamped plan and amendments, `verify.txt`, tables and archived page. Independent receipts: `runs/20261225-burn-D65-brief-v/output.txt`. The original verifier reports ALL PASS, including a recount and table rebuild. The parent records that it caught the deliberately broken copies. The weights hash matched before and after. Planted male forms and real female terms were detected; these controls check detection, not coverage of the sealed archive.
- **Attribution and depth.** Clarified that versions need not be posts and that hidden matches take priority over *rest*. The son line occurs both in a wholly hidden item and in a work classified as partly visible. Distinguished the board speaker from the poem's joint credit. Corrected the claim that 郎 was outside every registered list.
- **Counting and scope.** Specified the pronoun normalization, sound-word scope and tie decision. Distinguished the board chart's population from the continuing team. The opening count uses a proxy, not verified post boundaries. Limited 他 to a character count.
- **Inference.** Distinguished the date bound from membership, stated the unfiltered null for the exploratory deletion, and qualified the single-poem p value. Removing the same characters from the draw pool in a separate verifier check also left no significant draft tilt. No registered verdict changed.

Keep `recovered-corpus.jsonl`, `other-voices.jsonl` and the run's full `tables/` private. Only `repo-artifact/` was prepared for release. Publication is a parent decision.
