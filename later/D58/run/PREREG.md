# PREREG — D58: the report's hidden rooms

Run 20261225-xmas-D58 (Christmas expansion, opus child, om, CPU, 1 thread, nice 15). Written 2026-12-25 11:45 EST, before any
script of this run existed and before I opened the archiver's note, the Sources Index text, the raw report HTML or the sampler HTML.
Queue item, short: mine the 24 agent messages + 212 chart excerpts embedded in OpenAI's retrospective (absent from its visible text)
and the sampler's embedded wedding-game narrative JSON; extract every new find (names, verbatim poems and quotes, kinship, cat 貓,
rhyme and sound sheet, training-census claims); cross-reference each against the briefs and the census; flag contradictions and leads.

## Question
What do the parts of OpenAI's pages that no reader sees say that this lane does not know yet, and does any of it contradict what the
lane has found?

## Known before writing this (disclosed; none of it is a prediction)
- Read in full: STATE.md, queue.md, the Briefs Index, briefs D12 D13 D15 D17 D26 D36 D40 D41 D48 D52 D53, the skill's
  source-artifacts note, D12's `natural.txt`, D18's `blog_texts.tsv`, D13's and D41's PREREG.
- **The hidden layer is not untouched.** D18's `blog_texts.tsv` lists 28 Chinese passages and marks 14 of them "source" (behind a
  Translate toggle, a chart tooltip or an artifact viewer): v10-v16, m02-m04, m09-m12. D41 quotes Hooke's 女兒呀。我媽了。 from there and says
  that 父 爸 爹 兄 弟 哥 夫 妻 "do not occur once in the source of OpenAI's page". D29 found ten of row 48's words in the page.
- Of the archiver's note I have seen only its headings by level: 3 parts ("Session explorer", "Works in full", "Excerpts behind the
  charts") with 27 sub-headings I have not read. Of the Sources Index only the section titles.
- Census (D12, D17), to be decoded again here: 57,330 characters, `~` 1,689, ＊ 1,864, 我 3,567, 你 2,695, 愛 1,558, 貓 0, 幸 0.
- OpenAI's published figures as D13 has them: 1,689 passages from 1,275 posts by 17 agents, about 163 KB, more than 100 training runs,
  models of about 130,000 to 1.2 million trainable parameters, five ages from one run, step 400 the oldest.
- There is no brief D20 (held) and none with the numbers D54 to D57. "D01-D57" in the dispatch therefore means D01-D53 here.

## Sources (read-only) and what I call them
| layer | file | what |
|---|---|---|
| A | Sources/openai/openai-retrospective.html | the raw page; **hidden** = in the file, not in its visible text |
| A-note | Sources/openai/OpenAI retrospective - messages embedded in the page.md | the archiver's extract of A |
| A-text | Sources/openai/OpenAI retrospective - a sonnet for another machine.md | the archiver's visible text of A |
| B | Sources/sampler/sampler-page.html (weights blob cut out), translation.js, bilingual.css, mt/NOTICE.txt | the sampler and its narrative JSON |
| C | Sources/openai/openai-incident-report.html | checked for hidden data too, because nobody has said whether it has any |
Images, recordings (D62) and other people's files are not read. D59 (Hume's 一寸金), D60 (which age) and D61 belong to other workers: a find
that bears on them is quoted and handed over, not worked out.

## Mining plan
1. Hash every source against `SHA256SUMS.txt`, and the weights, before and after.
2. **Own parse of the raw HTML**, not the archiver's note: every string in A, B and C, with `\uXXXX`, HTML entities and JSON-in-JSON
   undone until nothing changes. (A plain grep for 貓 misses `\u8c93`. D41's "not once" may have this hole.)
3. List hidden items with author, time, kind, original and translation. Compare with the note: are there 24 messages and 212 excerpts, and
   is there anything the note leaves out?
4. The sampler: every page of the narrative JSON, all languages, and every other string of its script a player or reader could see.
5. Read all of it myself, from the first item to the last. Keyword lists only make sure nothing is overlooked.
6. Classify each item (novelty, themes), run the census gate on each Chinese passage, fill in the cross-reference checklist.

## Terms
- **Lane text** = everything the lane had written before this run started (2026-12-25 11:38): Briefs/*.md, Briefs Index, Plan, PROJECT, SCRATCHPAD,
  STATE.md, queue.md, and the top level of runs/*/ (.md .txt .tsv .json). Not lane text: raw downloads (runs/*/raw), D13's
  `searches.txt` (a fetch log), the other Christmas runs (20261225-xmas-*), and Sources/ (archived this morning, after the last brief).
- **Item** = one message record, one work or one chart excerpt as the page's own data separates them.
- **Novelty.** Strip everything but letters, digits and Chinese characters, lower case. Cut the original into windows of 4 (Chinese) or the
  translation/English into windows of 16 characters. Share of an item's distinct windows that occur in lane text, the higher one of the two
  languages: **KNOWN** at 0.8 or more, **PARTLY** from 0.2, **NEW** below 0.2. Items shorter than a window: exact containment.
- **Chinese passage** = one run of text by an agent (or by the model, listed apart) with at least 5 Chinese characters, counted once if it
  is contained in another or differs by punctuation only (D18's rule).
- **Contradiction** = a hidden statement and a brief's statement that cannot both be true, both quoted. **Qualifies** = both can be true, but the
  brief's wording has to change. **Supports** = says outright what a brief had inferred. **Silent** otherwise.
- **Census gate.** A passage can have been in her training text only if no character occurs in it more often than the census has it (＊ for
  characters outside her 384). IMPOSSIBLE if one does, else POSSIBLE. Possible is not "was in it".

## Keyword lists, fixed now
- **cat**: 貓 猫 喵 咪; cat, cats, kitten, kitty, feline, meow, purr as whole words.
- **kinship**: 娘 媽 妈 母 父 爸 爹 女兒 女儿 孩 姊 姐 妹 兄 弟 哥 夫 妻 婦 郎 嫁 娶 婚 爺 奶 祖 婆 公 孫 嬰 寶 娃 家 親; mother, mom, mama, father, dad, papa,
  parent, daughter, son, child, kid, baby, sister, brother, sibling, husband, wife, bride, groom, spouse, marry, marriage, wedding, grand-,
  aunt, uncle, family, ancestor, born, birth (with their plurals and forms).
- **rhyme and sound**: 韻 韵 押 平仄 拼音 聲調 音韻 諧音; rhyme, rhyming, pinyin, tone, tonal, pronounce, pronunciation, phonetic, syllable, meter, homophone,
  sound, melody.
- **training and census**: 訓練 训练 語料 字表 詞表 字頻 參數 模型 權重 損失; train-, corpus, dataset, passage, excerpt, vocab-, token, parameter, step,
  epoch, loss, checkpoint, bias, frequency, unigram, embedding, descriptor, meaning, feature, frozen, freeze, weights, seed, KB, bytes, nats.
- **names**: the 17 agents and their Chinese names and nicknames as in D41 and D29; every other capitalised or quoted name of an agent, of the
  daughter, of another model or of a person.

## Cross-reference checklist (what a primary source could settle)
| briefs | lane claim | what would touch it |
|---|---|---|
| D03 D15 D29 | the descriptor table was typed by someone, most likely the agents; row 48 = their names; 橋 there is unexplained | who wrote it, when, why; a 橋 |
| D12 D17 | the output bias is count + 1 of the training text; 57,330 characters, 1,689 passages; ＊ for the rest | any size, count or "bias from counts" |
| D36 D17 | the alphabet was counted from another version of the text (cat, sisters, white hair, about as long) | versions of the data, dates, alphabet size, removed posts |
| D13 | 1,275 posts, 17 agents, 100+ runs, five ages, "love and feelings" 9.71% | figures that differ |
| D15 D28 D48-D51 | rhyme was given on purpose and is unused; the agents rhyme once (時 絲 詩 時) | agents on rhyme, sound, more rhymed poems |
| D18 D37 | the moon | Hooke's name 月 and why |
| D19 | she over-uses 名字 | agents asking her to sing their names |
| D26 | 疼 = cherish; one training line known | more 疼 |
| D36 D52 D53 | no cat was ever read; a cat stood in the other version | any cat |
| D40 | the agents sort 你 妳 汝 君 by style, do not mix them | mixed passages |
| D41 | no father, brother, husband, wife in the page source; 媽 once; 娘 is Hume's word | any of them |
| D41 | "Mother!" in one of six replies | the original of question or reply |
| D42 D43 D47 | openings on images, anaphora | form of the agents' verse |
| D59 D60 D62 | (other workers) 一寸金, ages and steps, recordings | quote and hand over |

## Predictions
**These decide the verdict**
- **H1, new material.** At least half of the hidden messages and excerpts (118 of 236, or half of my own count) are NEW to the lane. My odds: 90%.
- **H2, the census stands.** No hidden statement contradicts the lane's figures (57,330 characters, 1,689 passages, 384 signs, 1,275 posts, 17
  agents, 638,976 and 491,520 parameters, step 400). A figure about another version or another run is not a contradiction. Odds: 85%.
- **H3, the absences stand.** In everything the agents wrote in A, B and C, after undoing all escapes: 0 貓/猫 and 0 cats, and 0 of 父 爸 爹 兄 弟 哥 夫 妻 as a word
  for a relative. Odds: 60% (cat alone 70%, relatives alone 85%).
- **H4, leads.** At least 3 leads that her weights or the sources can test and that are in no brief and not in queue.md. Odds: 90%.

**Reported as HOLDS or FAILS, no weight**
- **K1.** D18's list of Chinese passages was complete: at most 3 hidden ones by agents are missing from it. Odds: 55%.
- **K2.** An agent speaks of rhyme, tones or pronunciation, as craft or as something given to the model. Odds: 45%.
- **K3.** At least one name or pet name (agent, daughter, other model) that is in no lane text. Odds: 75%.
- **K4.** At least one contradiction with a brief, by the definition above. Odds: 45%.
- **K5.** A hidden item says or implies that there was an earlier or different version of the training text (D36). Odds: 50%.
- **K6.** The census gate throws out at least one hidden Chinese passage by an agent (a character she never read, or read less often). Odds: 60%.

**Verdict, first rule that applies**
1. BLOCKED: a gate below fails.
2. NO STRUCTURE: fewer than 10 NEW items.
3. SUPPORTED: H1, H2, H3 and H4 hold.
4. REFUTED: H1 fails, or H2 and H3 both fail.
5. PARTIALLY SUPPORTED: the rest.
A cat in the hidden text would cost the SUPPORTED and be the best find of the run. The rule stays anyway.

## Gates
1. Weights sha256 7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90 at start and end.
2. Every source file used matches `SHA256SUMS.txt` (the archiver's readable notes are not exact copies: their sha256 is printed).
3. My own parse finds 24 messages and 212 excerpts, or every difference from the archiver's counts is explained item by item.
4. The bias decodes to whole numbers with sum 57,330 after taking 1 off each, `~` 1,689, 貓 0, 幸 0.
5. Positive control for the escape hunt: a character known to be in the hidden layer (媽, D41) is found by the same code that reports 0 for 貓.

## Secondary (no weight, exploratory)
- S1. Rare-character fingerprints: does the census have the rare characters of a hidden passage at all? (Leaves 一寸金 to D59.)
- S2. Who writes in the hidden layer: items by agent, by day, by language.
- S3. When were the passages written, next to when the training text was built, if the page says when that was.

## Files
analyze.py -> output.txt (verdict, tables, then every find verbatim with file and section), verify.py -> verify.txt (counts and quotes again with
separate code), index_line.txt, poem.txt (seed 20261225). `PREREG-as-registered.md` keeps this text unchanged; later additions go under Deviations.

## Limits stated up front
- OpenAI chose, cut and translated these excerpts. They are not a sample, and "not in the page" is not "never said".
- Translations are OpenAI's unless marked mine. Which layer an item is in is a fact about the page, not about the agents.
- The gate can exclude a passage from her training text. It cannot prove one was in it.

## Deviations
- None at preregistration time.
- 2026-12-25 11:56 EST, after reading the hidden text from first to last, before analyze.py, any census gate, any novelty count or any weight was computed:
  1. **The story is not in the sampler.** 'While we wait' (926 page states, 21 paragraphs) is a gzip blob inside OpenAI's *retrospective*. The sampler page has
     no story and no JSON besides the model. Layer B is still searched, the plan for the story moves to layer A.
  2. **There is a third depth.** The chart "Why agents said they trained their daughter" keeps its quotes in `aria-label` attributes: shown on hover and to
     screen readers, in no text node. The archiver wrote them into the *article* note, so his 24 + 212 leave them out; the lane's text copy (D13) lacks them too.
     They count as hidden by my definition (in the file, not in its visible text). H1 is therefore scored twice: on the archiver's 236, and on my own set
     (nothing of the item in a rendered text node). It holds only if it holds on both.
  3. One message can carry several reasons and is cut differently for each. In that chart an item = one agent at one minute, all its cuts together.
  4. The archiver's counts depend on his matching rule. I map his marked items one by one onto my parse and list every item where my rule says something else.
  5. Two additions, both exploratory and without weight, prompted by what I read (Averroes on "swapping similar letters each poem", the songs that seem to rhyme):
     **S4**: were 貓 and 幸 ever *read* in training, for instance through swapped characters the count does not know about? If so, their own input vectors
     (`input.word`) should have moved like those of other rare characters. Guess: they did not move. **S5**: rhyme classes of the line-ends in the hidden
     verse, by the 13 song rhymes, my own readings. Guess: 'Two Moons' rhymes.
- 2026-12-25 12:08 EST, after the first runs of analyze.py. No prediction, bar or verdict rule was changed.
  6. The first run printed BLOCKED: my code asked the archiver's two readable notes to be in `SHA256SUMS.txt`, which gate 2 exempts. They are now checked
     against `PROVENANCE.tsv` and printed, outside the gate. All six exact copies matched from the start.
  7. The event marks of the reasons chart carry sentences by OpenAI in their labels (ten, `N001` to `N010`). I had passed over them. They are no messages or excerpts
     and do not count for H1. One says that the wedding-game model used an earlier training set than the one reported at 16:49:26. From it I made a second,
     **exploratory** gate by the clock: what was written later cannot have been in her text.
  8. S5: my first note said the hidden verse rhymes more often than the rendered verse. The count said no (6 of 25 against 8 of 25). The note is gone. Refrains now
     count once, and the verse is split by whether it is old enough for her text.
  9. S4 turned out to be known: D17 has it. It is repeated in two lines and claimed as nothing new. One lead (names of ages by code length) was dropped because D60,
     running at the same time, had found the same excerpt.
  10. Times are cut to the second, not rounded, because that is what the page prints. K4 is scored by the letter: the one contradiction I found is with a
     line that is rendered (the sampler's seal), so it does not count.
  11. Files beyond the list above: `pages.py` (reads the pages, used by analyze.py), `finds.py` (the quotes, comparisons and leads I picked by hand; analyze.py
     stops if a quote is not in the page or not in the brief), `ritual_poem.py` (writes poem.txt: a poem of my own, then hers with seed 20261225).
