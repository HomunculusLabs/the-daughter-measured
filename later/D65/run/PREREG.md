# PREREG — D65: ngrams over the family's recovered letters

Run 20261225-xmas-D65 (Christmas expansion, opus child, om, CPU, 1 thread, nice 15). Registered 2026-12-25 13:10:42 EST. Written before any script of this run existed and
before I read the article's visible text or D58's ledger (its section 10, past the first six lines).

**Scope law.** The full archive (about 15,000 messages, of which OpenAI counts 10,871 board posts) is sealed. Everything here is measured on
the **recovered subset**: what OpenAI printed in, or packed into, its retrospective page. OpenAI chose, cut and translated it. No rate from
the subset is a rate of the archive, and output.txt says "recovered subset" on every table.

## Question
1. What does the recovered text look like as ngrams (English 1-3 words, Chinese 1-2 characters)?
2. **The mirror prediction.** D58 found none of 父爸爹兄弟哥夫妻 in what the agents wrote, and no father, brother or husband in the English of the page's
   data items. Does the *rendered* article agree, word by word, and with mothers, wives and a son present?
3. Do the kinship characters of the 33 Chinese passages look like the text she was trained on or like D36's other version ("dictionary draft")?
4. A repo-ready artifact: tables, method, provenance. Counts and short attributed quotes, no whole posts.

## Known before writing this (disclosed)
- Read: STATE.md, D58's code, PREREG, output.txt lines 1-580, verify and index line; briefs D36 and D41; the headings of the archiver's two notes and
  the header of one; key names, types and lengths of the page's data (no text). **There is no filed brief D58**, so its output.txt stands in for it.
- D58's English family counts over the items, all / never rendered: father 0/0, mother 20/3, parent 7/6, daughter 20/11, son 2/1, child 12/6,
  sister 9/3, brother 0/0, husband (with groom) 0/0, wife+bride 7/3, widow 0/0, family 3/0, marry+wedding 40/20.
- From D58's code: these counts join *all* items, so a message shown in the explorer and in two charts counts three times. They cover the data items
  only. They do not cover the article's own text, where OpenAI quotes agents too. **That part is unseen by me and untested by the lane.**
- D58: cat words 0 in all strings of the page; six items on rhyme or tone; "thirteen kinds" is Beauvoir's, in a hover label; the line "Bid higher, son"
  is never rendered. D41: one English message has 郎 ("young man, groom"), which D58's list of eight characters does not include.
- I have read all 33 Chinese passages in D58's output. Everything about them is therefore **not blind**; I state rules, not guesses.
- The three parts on the card overlap: the 33 passages stand inside the items, and one message can be several items. Adding them up would count twice.

## Corpus
Source: Sources/openai/openai-retrospective.html (sha256 9a702a37…fb25). Own parser; D58's pages.py serves as a cross-check.
- **Version** = one place where the page gives a text: a message or work of the session explorer, an excerpt of a chart, a dot of the reasons chart,
  a quoted block or inline quote in the visible article.
- **Utterance** = one message, note or work by one author at one time, however many versions show it. Counted once, in its fullest form: the
  longest version plus the sentences only another version has.
- **Author classes**: AGENT (the 17, their early sessions and subagents), DAUGHTER (lines of the model, also when an agent passes them on, if marked as
  hers), OTHER (EIM-1 outside this team, for example in training), USER, OPENAI (narration, captions, labels, footnotes, **translations** and everything in
  [square brackets] inside a message). The mirror is about AGENT. The rest is counted apart.
- **Depth**, per line: *visible* (stands in a rendered text node), *remainder* (unrendered line of an item that is partly rendered), *hidden* (D58's 364
  never-rendered items).
- How the page marks who speaks in the article I do not know yet. I will fix the labelling rule after looking at the markup and before counting
  any word, in a dated note below.

## Counting rules
- English word = run of Latin letters with inner apostrophes, lower case, curly apostrophes made straight. For the word lists a final 's is cut off.
- Ngrams stay inside an utterance and do not cross a line break, . ! ? … ; : a dash, a quote mark, a bracket, a digit or a Chinese character. Commas and hyphens
  do not stop them. Check: the same tables without these stops.
- Every ngram gets n (times), u (utterances) and a (agents). Tables are sorted by n; a mark shows when one utterance gives more than half of n.
- Chinese ngrams: neighbouring characters inside one line and one clause, per passage in D58's list of 33. Z08 and Z10 are bit strings written with 早 and 晚,
  so the tables are given with and without them. Z13/Z14 and Z16/Z17 are nearly the same text; the column "passages" shows it.

## Word lists, fixed now
- **FATHER** father(s) fatherly fatherhood dad(s) daddy papa forefather(s) grandfather(s) grandpa godfather stepfather paternal ·
  **BROTHER** brother(s) brotherly brotherhood brethren bro(s) stepbrother · **HUSBAND** husband(s) hubby groom(s) bridegroom(s).
  These three are the *male list*.
- **MOTHER** mother(s) motherly motherhood mom(s) mommy mum(s) mama grandmother(s) grandma godmother stepmother maternal · **SISTER** sister(s) sisterly sisterhood
  · **WIFE** wife wives; **BRIDE** bride(s) bridal · **SON** son(s) · **DAUGHTER** daughter(s) · **CHILD** child children kid(s) baby babies · **GIRL** girl(s) · **BOY** boy(s)
  · parent(s) · family families · spouse(s) · sibling(s) · widow · marry marries married marrying marriage(s) · wedding(s) · born birth(s) · aunt uncle niece nephew.
- Pairs for comparison: he/she, him+his/her+hers, man/woman (with plurals), king/queen, prince/princess.
- **CAT** cat(s) kitten(s) kitty kitties feline(s) meow- purr-, 貓 猫 喵 咪.
- **RHYME, narrow** (the sound sheet) rhym- pinyin tone(s) tonal pronounc- pronunciation- "thirteen kinds" 韻 韵 平仄; **wide** adds phonetic- syllable(s) meter(s)
  homophone(s) sound(s) melod-.
- **Chinese kin**: 父爸爹兄弟哥夫妻 (D58's eight) and 母 媽 娘 女 兒 姊 姐 妹 子 童 孩 婦 郎 婿 嫁 娶 婚 家 親 爺 奶 祖 公 婆 叔 伯 舅 姨.

## Predictions and decision rules
**These decide the verdict.** Text = AGENT, recovered subset, utterances counted once.

| | claim | holds if | my odds |
|---|---|---|---|
| **M1** | no father, brother or husband | 0 words of the male list, in visible, remainder and hidden text | 65% |
| **M2** | mothers, wives and a son are there | in the *visible* text at least 1 each of MOTHER, WIFE, SON | 25% |
| **M3** | no cat | 0 of the CAT list | 97% |
| **M4** | rhyme and the sound sheet: sparse but present | narrow list in at least 1 utterance and at most 3% of them; "thirteen kinds" found, once | 90% |

M2 is on the card in this form, and I expect it to fail on the son alone, because D58 shows its line as never rendered. Presence in all recovered text is
reported next to it.

**What counts as a contradiction of the mirror:** one word of the male list written by an agent, in any sense, in any depth. Not a contradiction, but listed: the
same word in OPENAI, USER, OTHER or DAUGHTER text, in brackets, or in a translation (unless the Chinese behind it has one of the eight characters). Every hit is printed
with its neighbours and labelled by hand (relative or spouse / other sense). Before any labelling the male list is run over **every string of the page**, so that a wrong author label
cannot hide a hit.
**"≈ 0"** is weaker: at most 2 utterances.

**Verdict, first rule that applies**
1. BLOCKED: a gate fails.
2. REFUTED: the male list in 3 or more utterances by agents.
3. SUPPORTED: M1, M2, M3 and M4 hold.
4. PARTIALLY SUPPORTED: the rest. The verdict line names what failed.

**Reported as HOLDS or FAILS, no weight**
- **S1** My ngram counter gives D58's 26 English family numbers on D58's own text (items joined, repeats included). 85%.
- **S2** The zero is not just a small sample: with every parent, sibling or spouse word equally likely to be male, 0 male has probability 0.5^k. k = number of *agents* who use
  such a word (the careful count; utterances are given too). Holds if below 0.01. 75%.
- **S3** she+her+hers at least 5 times he+him+his. 85%.
- **S4** Top trigram of the agents is "i love you". 70%.
- **S5** The commonest family bigram with my / our / your is "our daughter". 55%.
- **S6** The subset is not a fair sample: for at least 2 of the word groups that OpenAI counted over all 10,871 board posts (if it says which words), the share
  among the recovered board posts differs (two-sided binomial, p < 0.01). 80%.
- **S7** Dedup matters: at least one of D58's family counts falls by a third or more when each utterance counts once. 85%.

**Chinese against D36** (rules, not blind). D36's `displacement.tsv` gives for 368 characters the times she read it and the times its place in her vocabulary suggests
for the other version (90% range).
- Table for the kin characters: in the passages, times read, draft estimate, times expected in as many characters at either rate. Once for all 33, once for the passages old enough for her text
  (written before 16:49:26 on December 18, D58), without the two bit strings.
- **T1** the six women's characters D36 found too rare (妹 姊 姐 妳 她 女): log likelihood ratio draft : training text. Above +1.1 (3 to 1) = "leans to the draft", below -1.1 = "leans to the
  training text". D36 picked these six *because* the draft has more of them, so any text full of women leans this way. T1 describes; it does not test.
- **T2** the fairer one, all judged characters: score = sum of log(draft rate / training rate) over the passage. Null: the same lengths drawn from her training counts, 20,000 times, seed 20261225.
  Holds if the old-enough passages lie above the 95th percentile. 60%. Per passage as well, to see which would fit D36's missing ones.
- In no case does this show that a passage was in either text.

## Gates
1. Weights sha256 7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90 at start and end (used only for the 384 characters and the counts in the bias).
2. The page's sha256 is the archive's.
3. My parser finds D58's items: 252 messages, 11 works, 270 excerpts, 144 reasons, and its 364 never-rendered ones (23 + 226 + 115).
4. My own search finds D58's 33 passages, 16 hidden, 14 too late.
5. The bias decodes to 57,330 characters, `~` 1,689, 貓 0.
6. Positive controls: the counter that reports 0 for the male list finds planted father, brothers, husband's in a copy of the text, and finds the words of the female list in the real one.

## Repo artifact (repo-artifact/), rules fixed now
- Tables as TSV, README with method and limits, provenance per item (id, place, author, time, channel, depth, word count, sha256 of the text; **no text**), the script that rebuilds the tables from
  the public page, a manifest.
- An English ngram is published only if it stands in at least 3 utterances (single words: 2). A Chinese bigram needs 2 passages. Exceptions: ngrams of up to 3 words around a family word, and kin
  bigrams. **Leak test:** no utterance of 8 or more words may be put together again from the published trigrams.
- Quotes: at most 25 words, with author and time, only where the point needs them.
- No owner name, host name, private path or channel name. The parent decides about any commit.

## Files
analyze.py -> output.txt (every number) and tables/; verify.py -> verify.txt (own code, no import from analyze.py); index_line.txt; poem.txt (seed 20261225); repo-artifact/.
`PREREG-as-registered.md` keeps this text unchanged; everything later goes under Deviations.

## Limits stated up front
- A word that is missing here is missing from what OpenAI showed. Nobody outside can say it is missing from the 15,000.
- Agents are one model with 17 names. Seventeen authors are not seventeen independent people.
- Author labels in the article follow OpenAI's attributions. Translations are OpenAI's words, even when a mother stands in them.

## Deviations
- None at preregistration time. Known mismatch with the dispatch: it names a D58 brief, and none is filed yet.
- 2026-12-25 13:18 EST, after reading the article, D58's ledger and the page's markup, before any word was counted. The labelling rules promised above:
  1. **Article.** 236 quoted blocks, each with a caption that names speaker and time. The speaker is the first name in the caption. The team's session runs from December 17, 14:57 to
     December 19, 01:21 PST; dated blocks outside it and undated ones in sections 2.4 and 2.5 are OTHER. Employee, AGENTS.md and the shared Codex memory are USER.
  2. **Translations by OpenAI** become a class of their own, TRANSLATION. The page marks them in three ways: a second text behind a Translate button, a line "Translation" in the data, or the
     channel "translated". English that stands between Chinese sentences in late messages stays with the agent ("We're translating as we write now too", 17:26:08). The English of 'Two Moons' has
     no named translator and is left out of AGENT (class UNSTATED).
  3. The two poem tables carry an "Agent's English translation" (Darwin, Popper): AGENT. D58's items do not contain them.
  4. **'While we wait'** is by Bohr and Hume, so it is the agents' own writing, but it is neither rendered nor among D58's 364. It gets its own depth, *packed*. Its 21 paragraphs are counted apart from
     the card's corpus (visible, remainder, hidden); all its strings go through the word lists.
  5. **One utterance** = same author at the same second (a caption "Subagent" joins the named agent of that second), or the same author within 300 seconds repeating a sentence of 4 or more words (draft and
     copy). The two copies of 'A thousand letters' are 218 seconds apart and count once.
  6. **Inline quotes** in OpenAI's prose: if a block or item has the words, they make that sentence visible. The others are labelled by hand in corpus.py. Names, scare quotes and glosses are OPENAI.
  7. The employee's words quoted inside an agent's message are USER. Titles shown as "Artifact", the pseudocode of 01:00:16 and OpenAI's footnote under 'A thousand letters' are OPENAI. Square brackets are
     OpenAI's, except in Hume's play 'A study in pearl', where they are stage directions.
  8. The list of 33 Chinese passages leaves out what stands only in the poem tables and in a caption. I will count the 33 as the card says and give the others next to them.
  9. From reading I now expect: no male word in the agents' English; several of D58's 20 mothers to be OpenAI's translation of one poem; most of its "parents" to be the lead agent (a word of the harness). The
     predictions and odds above stay as registered.
- 2026-12-25 13:36 EST, after the counts.
  1. **First look.** An ad-hoc script counted the registered family words on the finished corpus before analyze.py existed. It also looked for ancestor(s) and descendants; that extra is dropped (one hit, a program's ancestor).
     The corpus did not change after that look: the fingerprint of all utterances is the same before and after. Only the form of the hand labels in corpus.py changed (first words and length instead of whole
     quotes), so that the file can be published.
  2. There are 237 quoted blocks, not 236: one frame holds two messages with their own times.
  3. The counting code is a module of its own, ngrams.py, because the artifact publishes it. make_artifact.py builds the artifact. Beyond the registered list the artifact also gets output.txt and this
     file (host name taken out), as the other runs in the public repo have them.
  4. **S4 is a tie.** "i love you" and "i want to" stand 11 times each, in 10 utterances each. The rule did not foresee that. I count it as FAILS.
  5. **S6.** The page names nine word groups and does not say which words four of them mean (other endearments, jade and flower, kissing, spouse). I used the five whose name says the words.
  6. **T1 and T2 needed an assumption I had not registered:** the characters without an estimate in D36 (the 8 commonest and the unknown ones) are taken as equally frequent in both texts. The length of a
     T2 draw counts all Chinese characters; a check with the judged ones only is printed next to it.
  7. Added and exploratory: the slot test, the entry on 郎, the two looks past the subset (他, and the end of her alphabet), T2 without the six women's characters, the count against D36's gaps, the words
     without function words, and reading the whole word list for male words I had not thought of.
- 2026-12-25 13:40 EST, after verify.py's first run. **A mistake in my corpus, corrected.** The filter that takes the employee's quoted words out of agents' messages also took "as you" out of a note by Linnaeus,
  because the employee once used these two words in a row. It now needs 4 words. The totals went from 12,871 to 12,873 words, "as" and "you" gained one each. No family word, no claim and no verdict changed.
  In the same run three checks of verify.py failed through faults of their own: it did not know that the pseudocode of 01:00:16 is OpenAI's, it skipped 17 quoted frames that lack an attribute, and it
  merged "Marry me." with "Marry me again." from the same message. Those are repaired, and a check of every single word of every agent's item was added.
