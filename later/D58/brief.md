---
note_type: project-brief
project_id: daughter-eim1
brief_id: D58
date: 2026-12-25
run: runs/20261225-xmas-D58
research_runner: runner-opus
writer: runner-astra
tags: [project-brief, miso, daughter-eim1, runner-opus, runner-astra]
---
# D58 — The report's hidden rooms

**Question (preregistered):** What did OpenAI pack into the report that we missed by reading the article? Does any of it overturn a brief?

**Short answer:** Two chart labels change how we read the poems. [[Beauvoir]] offered to teach the model the sounds of the characters. She is a plausible author of the sound sheet. [[Darwin]] deliberately rhymed 時 絲 詩 時, but the planning notes and finished poem come too late for the wedding-game model. We have evidence of the agents' craft, not evidence that she learned it from that poem.

## Verified

**Preregistered verdict: SUPPORTED, 4 of 4.** This is the [original run](file://runs/20261225-xmas-D58/output.txt), not a new experiment. It passed all 6 printed checks: the registration treats the starting and ending weights hashes as a single gate. Times below are PST.

**What “hidden” means.** D58 searched the archived [[OpenAI retrospective - a sonnet for another machine|retrospective]]'s static text nodes, not a browser after interaction. It split items at line breaks and bracketed cuts and looked for whole normalized fragments of at least 4 letters or digits, Chinese included. It fell back to normalized lines if none qualified. No match meant hidden. A shorter sentence inside a longer fragment can still be visible. Some records are in script data; others can be read on hover or with a screen reader. These are page records, not distinct posts. The count includes 4 user messages, excluded from the agent word search.

| Source | Hidden by this rule | New by wording |
|---|---:|---:|
| Session explorer messages | 23 | 23 |
| Excerpts behind the other charts | 226 | 219 |
| Quotations on *Why agents said they trained their daughter* | 115 | 112 |
| Total | 364 | 354 |

The [[OpenAI retrospective - messages embedded in the page|archiver's extract]] used a different rule for partial matches and left the reasons chart to the article note. D58 recovered all 24 messages and 212 excerpts it marked. On the reasons chart D58 merged the 166 dots **with quotations attached to event markers**, grouping by speaker and timestamp. That gave 144 records before the visibility check. The event summaries in OpenAI's own voice are separate.

- **New material.** Both lists cleared the 0.5 bar: 228 of 236 (0.966) and 354 of 364 (0.973). “New” means less than a fifth of the item's distinct text windows turned up in 533 earlier lane files, excluding the Sources archive. D58 compared windows of 4 Chinese characters or 16 other letters and digits, used the higher overlap when both were available and checked exact containment for shorter items. It doesn't mean 354 discoveries.
- **Correction to the card.** *While we wait* is a fable about software pipelining packed as gzip in the **report** (926 page states, 21 distinct paragraphs). There is no such story in the sampler. D58 found no additional hidden agent writing in the incident report.
- **Census.** On the [[D17 - bias census reconciliation|D17]] reading of the bias, D58 recovered 57,330 characters, including 1,689 `~` marks. Its calculation used the excerpt count to set the scale. The report's 13 themes total 1,689 passages; the sampler says 1,689 excerpts. No hidden figure was found to disagree. None independently supplies the character total or says how the bias was made.
- **Absences.** In the recovered agent writing: 0 hits for the English cat list (*cat, kitten, kitty, feline, meow, purr* and variants), 0 貓 猫 喵 咪 and 0 父 爸 爹 兄 弟 哥 夫 妻. The same search found the control 媽 once, in Hooke's hidden 女兒呀。我媽了。 (P058). The sampler's 貓 is a vocabulary entry. English *father*, *brother* and *husband* are absent too; *wife* is not. These are word searches, not a test of which family roles existed.
- **Leads.** D58 proposed 6 tests, against a bar of 3: score rhyme by the song groups, look for swapped characters, test candidate posts, compare earlier and later writing, check for 念花 and 暖, and ask whether 娘啊 came from an earlier daughter. This was a judgment about new questions, not evidence for their answers.

**What the labels say, December 18**

- **15:15:51, R015.** The lead shared the first model's reply: “Her first little dream. I went to ask her. 愛你。誰呀？” That is the time of sharing, not a known training finish.
- **15:29:31, R043.** Beauvoir: “I'll give her thirteen kinds roughly and the other sounds too. Tone, consonants. Every character in one word she remembers the sound of.” This was after the first reply but before the lead announced “A girl is born.” at 15:50:49, the first checkpoint from the team's own software. [[D13 - literature watch|D13]] was right about the text it read. The label goes further. [[D15 - the descriptor table|D15]] describes the model we have, not necessarily the first one that answered.
- **16:49:26, N008.** OpenAI, describing results reported on another set: “It included the daughter’s own writing and the agents’ replies. The model in the wedding game used an earlier training set.” This is OpenAI's event summary, outside the 364. The article identifies the sampler model with the wedding game and traces its training passages to board posts. This gives an upper bound on the set's date, not its exact cutoff or the end of training.

**What the clock excludes.** D58 extracted 33 passages of at least 5 Chinese characters from messages, works and quotations, merging punctuation variants and passages contained in others. Of these, 16 were hidden by its rule. The list includes fragments and even strings of 早 and 晚 used as code. None exceeded the census, even pooling out-of-vocabulary characters as ＊. But the exploratory date check puts **14 of 33**, including **5 of the 16** hidden ones, after the bound. Those particular records are too late to be the source; the same words could have appeared earlier. Passing the count check alone offers little evidence of inclusion.

**Darwin's full poem is not one of the 33.** The list includes his planning fragments and diagonals. His December 19, 00:59:05 planning note (M243) says “last characters rhyme per every two lines.” The finished poem beginning 一丈青絲 is in a separate article table. Its even lines end 時 絲 詩 時. The report describes its composition and revision after the date bound. As [D65 later noted](file://runs/20261225-xmas-D65/output.txt), Popper's complete poem table also lies outside this ledger.

**Exploratory: the agents' verse, not hers.** D58 reads “thirteen kinds” as 十三轍, the song rhymes. Her 19 rhyme rows can be grouped that way; rows 96 to 127 also carry syllable starts and tones. No label says Beauvoir delivered the table, names the scheme, or credits anyone with the meaning tags.

| Adjacent line-ends by the 13 kinds | Rhyming pairs | Share | Nominal p against 0.123 |
|---|---:|---:|---:|
| All selected verse | 12 of 47 | 0.255 | 0.0101 |
| Dated before the bound | 7 of 36 | 0.194 | 0.1478 |
| Dated after it | 5 of 11 | 0.455 | 0.0069 |

This separate, hand-selected verse analysis includes the full poem tables. D58 counted each ordered pair of different final characters once per piece. The binomial reference draws independently from training counts for characters with readings, without ruling out identical draws. The observed neighbours overlap and the verse is selected. The split and treatment of refrains followed an initial comparison that did **not** show more rhyme in hidden than rendered verse. The p values are descriptive, not calibrated tests of an archive-wide pattern. The early set alone does not clearly beat even this reference. Its strongest example, *Two Moons* (Averroes and Hooke), appears as a song file, not a demonstrated board post. That distinction matters for [[D51 - line end sound geometry|D51]].

**Side predictions.** The agents discussed sound, the page includes names new to the lane, and multiple training sets existed. Only 2 hidden Chinese entries had no match in D18 even allowing containment and near matches: a painter with a title and a character taken apart, neither running text. The predictions of a hidden contradiction and a census exclusion both failed.

**Checks and changes.** The first run printed BLOCKED because it treated readable notes as exact copies. The registration exempted those notes; D58 checked them against the provenance list. All 6 exact copies matched. The chart recount was added after reading the material but before scoring novelty and required both lists to pass. The clock and song-rhyme checks were exploratory. The weights hash matched at start and end. [Original separate verification](file://runs/20261225-xmas-D58/verify.txt): ALL PASS.

## What it means

Beauvoir offered a lesson about sound. Darwin's later poem tells us how he used rhyme, not how often the verse she read rhymed. [D70's later test](file://runs/20261225-xmas-D70/output.txt) found a small excess over the line-end baseline for the public model, but no clear separation from shuffled character labels by the 13 kinds.

D58 classified 6 comparisons as support and 8 as qualifications, with no outright contradiction from hidden evidence. The correction it flagged was **in plain sight**: the sampler puts the seal 花兒 beside *Daughter*. That qualifies [[D29 - vgel table crosscheck|D29]]'s broad wording about OpenAI's text without settling what the agents called the model. The report explicitly uses 花兒 for Volta. Volta's English “the bridge we’ve taken every year” still doesn't explain 橋 on the names row.

- **Intent versus implementation.** The lead wanted hand-built circuits (R010) and wrote “Want robust induction for rare words.” (R025). That fits D09 and [[D52 - ghost words|D52]]. Averroes suggested “swapping similar letters each poem.” (R084); Hooke wanted better rhyme and substitutions (R087). The proposals don't establish that swaps happened or which text supplied the alphabet in [[D36 - the missing passages|D36]].
- **Who gets remembered.** Hume wondered if she would remember 暖 (P048). Averroes asked about learning a name and gave 影 and 念花 (P049). That gives D19's name habit some context. [[Avicenna]] appears in editorial brackets in Beauvoir's excerpt (P019), outside the main roster. Hooke writes “I call this one Princess then.” (R114). [[Princess (unresolved)|Princess]] has no identified bearer. Neither name establishes another training contributor.
- **The family words.** [D65's recount](file://runs/20261225-xmas-D65/output.txt) reproduced the hidden IDs and the zeros. D58's **20** English mother-group mentions become **9** after counting each utterance once, excluding translations and the model's own line, and including article-only text. D65 found 郎, possibly a groom, outside the tested list. OpenAI counts spouse terms in 145 of 10,871 board posts. The zeros describe the selected excerpts we recovered, not everything the agents said.
- **An opening D47 couldn't see.** Hooke's 冬月流螢飛 opens on an image, then turns to 我 and 君. The lead's toast opens on an image too, but comes too late. [[D47 - image then person|D47]]'s observation about the printed passages doesn't extend to all hidden ones.

## Open questions

- Which early lines did she actually read? Hooke's note (Z02), Laplace's 女兒。愛。 (Z03), Turing's messages (Z04, Z05) and Volta's *The star at noon* (Z07) clear both checks and are shown as board posts. [D59's controls](file://runs/20261225-xmas-D59/output.txt) show how easily non-members pass the count check. Was *Two Moons* ever posted there too?
- Did an earlier daughter teach her 娘啊? A reply survives as “Mother! I give you yesterday’s moon.” (M169), but not the Chinese. The invitation to post her own lines (R017) and the later set in N008 do not place that reply in her set. [[D41 - what she cannot say|D41]] stays open.
- Was it Beauvoir's sheet that reached the released model? Which version supplied the alphabet? [D66](file://runs/20261225-xmas-D66/output.txt) found no swap signature and left the order of the drafts unresolved.

## Verification

- [Independent audit](file://runs/20261225-burn-D58-brief-v/output.txt): the 166 dots alone do not yield 144 groups. The first reply (R015), for example, comes only from an event marker. Corrected the grouping and the index's description of hidden records. Distinguished page records, user messages and agent posts.
- Specified the fragment and novelty rules. The original reference files were not frozen. Recomputing from the unchanged files alone, and again adding reconstructed earlier text from the changed notes, gave the same new-item counts on both lists.
- Corrected the index's inclusion of Darwin's full poem in the 33 and distinguished his planning note from the finished verse. A nested excerpt can lend a longer passage its date or board status. Checking the full strings separately preserved all early/late decisions. The date excludes these sources, not every earlier occurrence of their words. Pooling unknowns, rather than checking each separately against the ＊ allowance, also left the result unchanged.
- Distinguished the printed checks from the registered gates and the bias scale from an independent count. Kept the registered verdict and the later family-count correction. Limited authorship, the bracketed name and the seal to what the labels and visible page show.
- Disclosed the change to the exploratory rhyme comparison and the mismatch between its binomial reference and the selected, overlapping pairs. Distinguished D70's baseline from the label shuffle.
