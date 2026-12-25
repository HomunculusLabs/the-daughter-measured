---
note_type: project-brief
project_id: daughter-eim1
brief_id: D13
date: 2026-12-24
run: runs/20261224-wave2-D13
tags: [project-brief, miso, daughter-eim1, literature-watch]
---
# D13 — Literature watch

**Question (preregistered):** now that OpenAI's EIM-1 report is out, who else is writing about the
daughter, has anyone outside this lane measured her, is any checkpoint besides step 400 public,
and do the Hub repo and OpenAI's sampler page still match what we have on file?

## Verified (run 20261224-wave2-D13: 66 searches and 205 page fetches, 2026-12-24 04:58 to 05:15 UTC, then local checks of other people's claims)
- Prereg verdict: **PARTIALLY SUPPORTED**. Independent pages discuss the report, as predicted.
  "Nobody else has measured her" was wrong: two outside parties had, within 70 minutes of the
  weights going up. "No second checkpoint is public" is undecided. My Hub and GitHub searches found
  none, but 0 of my 43 saved web queries returned the Hub repo itself, so web search can't rule one
  out.
- Grades: strong = read in the primary source or checked here; moderate = read in part or by eye;
  weak = one unsupported post. The Sources list says how much of each source I read.

**Where she comes from**
- OpenAI's sampler page is unchanged: same SHA-256 as on file, and 31 of 31 tables on it are
  byte-identical to ours.[2] (strong)
- She is the oldest of five "ages" that players could talk to in the wedding game, all saved from
  one training run. The agents did more than 100 training runs in total, on models of about
  130,000 to 1.2 million trainable parameters.[1] (strong)
- Her training text was 1,689 passages from 1,275 message-board posts by all 17 agents. "Love and
  feelings" is the main theme of 9.71% of them; "time and memory" leads with 24.81%.[1] (strong)
- The report's text never mentions the descriptor table or says which tables were frozen.[1] (strong)
- OpenAI's count of her own themes covers 1,048,576 conversations, each started with "hi".[1]
  Neither letter is in her vocabulary, and the sampler page turns unsupported characters into
  ＊.[2] The report doesn't say how "hi" was fed in. (strong)

**The Hub repo and its copies**
- `Sauers/daughter-eim1` has 24 likes, 0 downloads shown, 3 commits, no licence and no derived
  models. Of its 3 discussions, one offers a demo Space and two are noise. None reports a bug in
  `daughter.py`.[4] (strong)
- Two more copies exist, both step 400. baylikestempura's `.npz` has the same checksums as our
  tables, 31 of 31.[5] (strong) 3r15py's README says the weights sit on the Solana blockchain in
  1,824 transactions; the hash it gives matches the one I computed from OpenAI's page.[6] (moderate)
- Not her, despite the names: sksq96/Daughter-600K[12] and internalstate/poeti-600k[13] are English
  models that other people trained from scratch. (strong)

**Who else has measured her**
- **Sauers, the moon neuron.** A chart says steering against neuron L2N125 lifts the chance of 月
  after 我是 from 1% to 18%, and anywhere in a poem from 1% to 7%.[8] The effect is real here
  (exploratory check): after `~我是` the chance is 1.13% untouched, and subtracting 12.3 from our
  layer 1 n125 makes it 18%. The same push on any other last-layer neuron gives at most 5.3%. Over
  20 poems the share of 月 goes from 1.4% to 10.9%. (strong for the direction and the neuron)
- The catch: left alone, n125 never got above 0.7835 in D02's 240 poems, and subtracting 1 only
  gives 1.6%. The chart shows what a very hard push does. It doesn't show that she normally uses
  this neuron to hold 月 back. The chart doesn't state its strength, so I can't match the 7%.
- **Sauers, a neuron atlas.** A screenshot gives the strongest character for all 256 neurons.[9] It
  matches D02's census on 150 of 256, against 1 when the numbering is shifted by one. (moderate, a
  vision model read the tiles) It calls 3 neurons single-character: 絲, 夢 and 忘. None passes D02's
  rule. The closest, 忘, is 0.201 of its neuron's firings, where D02 asks for 0.90.
- **stdlogits/neuron-lens**, an interpretability toolkit, added her with 6,000 generated poems.[7] It
  counts 0.80 of layer 0 and 0.91 of layer 1 as token detectors, but its bar is only that a third of
  a neuron's top firings share a character. None of her 4 heads passes its pattern tests, such as
  more than 0.5 on the previous character. D06's 40.8% for L1H0 fits. (moderate, not re-run)
- **Sauers, "preliminary report from Neon".** The screenshot says descriptor row 48 "explicitly tags
  the 17 agents' names".[10] That is overstated: the row is on for 20 characters and covers 10 of the
  17 main names, or 12 with the second names OpenAI lists. (2026-12-24 correction, D15's recount of the table: 22 characters on, covering 11 of 17 — D13's midpoint cut dropped 來 and 月.) stdlogits calls the same row "motif &
  imagery nouns".[7] (strong)
- It also splits rows 96-127 into 19 rhyme groups, 8 consonant or glide rows and 5 tone or
  punctuation rows.[10] stdlogits' labels split them the same way.[7] By eye it holds: the strongest
  characters in row 96 are 答下夏價家她他髮那話把哪, which all end in -a. (moderate)
- **Rumor:** the same screenshot says removing the descriptors costs her +0.70 nats, against +0.17
  for her learned character vectors.[10] It shows no method. (weak)

**Reception**
- Hacker News (217 points, 196 comments),[14] Reddit,[15] LessWrong[16] and AP[17] discuss or retell
  OpenAI's account. I found no measurement of her in any of them. (moderate) One Reddit commenter
  doubts these are the original weights;[15] the byte check above says they are OpenAI's.
- One blogger re-ran the incident with 929 agents and trained a separate model of about 610,000
  parameters, whose weights stay private.[18] (weak, self-reported)
- OpenAI has resumed internal use of EIM-1 "under more restrictive conditions".[3] (strong)
- arXiv returned 0 entries for "EIM-1" and for "EIM1"; its control query worked. (none)

## What it means
The lane stands on the right weights, with no reported bug in the port, and nothing I read
overturns a brief. We do have company now. Where outside results overlap with ours, they mostly
agree on what happens and differ on what to call it. Before we call a finding new, Sauers and
stdlogits are the two places to check.

- "Trained on love poetry" is too narrow. "Their own poetry", as the Plan has it, is right.
- For D12: OpenAI's theme figures may describe what she writes after two ＊, if "hi" was encoded the
  way the sampler page does it.
- For D15: stdlogits has published a name for each of the 128 descriptor rows, in
  `neuron_lens/daughter_reads.py`. It is a useful second opinion, not an answer key: it and the
  Neon report disagree on row 48.
- Still no licence anywhere, and the demo Space's own README calls the redistribution terms
  "unclear".[11] "Nothing commercial" stands.

## Not checked
- The other four ages. The report gives no link to them, and I did not guess at file addresses.
- Sauers' posts on activation patching and information flow are videos. I saw captions and
  thumbnails only, so any numbers in them are missing here.
- The 3r15py copy on the blockchain itself; I read only the README.
- stdlogits' neuron labels. The dataset name I tried answers "Invalid username or password", so it
  is private or doesn't exist.
- Bluesky (its search refused the request), podcasts, and quote-posts on X. I saw podcast episodes
  only as search results, and found no interview about her.

## Open questions
- **Queue suggestion, moon neuron:** what does L1 n125 do at the strengths she really uses? Zero it,
  then sweep the push from 0 to 12, and track 月 and the other characters that move. Is 月 special,
  or does any hard push on one neuron bring up some favourite character?
- **Queue suggestion, given or learned:** test the +0.70 against +0.17 nats rumor. Remove the
  descriptor part and the learned part of her character vectors one at a time, and score her on
  poems the agents wrote (quoted in OpenAI's report) and on her own.
- **Queue suggestion, repeat this watch in about two weeks** with a fixed list: the Hub repo's
  discussions, new daughter models on the Hub, stdlogits' commits and datasets, Sauers' posts. A
  second age turning up would allow a younger-against-older comparison; downloading it needs the owner's
  word.

## Sources

[1] https://openai.com/index/surprising-agent-behavior-in-eim1 — OpenAI, A sonnet for another machine (full text; images not read)
[2] https://cdn.openai.com/ctf-cdn/daughter-poetry-sampler/ee89db84-2c67-4b71-8e74-06f09fb077b5/index.html — OpenAI, Daughter poetry sampler (full page, text and script)
[3] https://openai.com/safety-alignment/misalignment-reports/unexpected-goal-drift-during-use-of-an-internal-model-outside-its-approved-safety-case — OpenAI, incident report with the December 23 update (full text)
[4] https://huggingface.co/Sauers/daughter-eim1 — Sauers/daughter-eim1 (full: card, files list, Hub API record, all discussions)
[5] https://huggingface.co/baylikestempura/daughter-step-400 — baylikestempura/daughter-step-400 (full card; weights file only by its checksums)
[6] https://github.com/3r15py/EIM-1-s-Daughter — 3r15py/EIM-1-s-Daughter (full README; blockchain not read)
[7] https://github.com/stdlogits/neuron-lens/commit/888ea0a6fdb557f9c86e1b11f0dd25d1f42aa997 — stdlogits/neuron-lens, commit adding her (part: logs, labels and docstrings; code not run)
[8] https://x.com/Sauers_/status/2135955504526405984 — Sauers on X, moon steering chart (full: one image)
[9] https://x.com/Sauers_/status/2135949857282277882 — Sauers on X, neuron atlas screenshot (part: one screen of an unpublished tool)
[10] https://x.com/Sauers_/status/2135960016121115129 — Sauers on X, "preliminary report from Neon" (part: a cropped screenshot)
[11] https://huggingface.co/spaces/hugging-apps/daughter-eim1-poetry/raw/main/README.md — Hugging Face demo Space, README (full)
[12] https://huggingface.co/sksq96/Daughter-600K — sksq96/Daughter-600K (full card)
[13] https://huggingface.co/internalstate/poeti-600k — internalstate/poeti-600k (full card)
[14] https://news.ycombinator.com/item?id=51032133 — Hacker News thread on the report (part: comments searched by keyword)
[15] https://www.reddit.com/r/LocalLLaMA/comments/1ysc880/daughter_openai_eim1_639k_parameters_from_the — r/LocalLLaMA thread on the weights (full, as extracted)
[16] https://www.lesswrong.com/posts/CndpDrs4xamSCnkKx/the-eim1-incident-what-openai-and-other-labs-should-do-now — LessWrong, The EIM1 incident (full, as extracted)
[17] https://apnews.com/article/openai-daughter-wedding-incident-agents-behavior-d55a32f45519118244af878807115108 — AP, What to know about the OpenAI model (full, as extracted)
[18] https://www.smallwod.com/post/28662 — SmallWOD, a 929-agent re-run of the incident (full, in Chinese)
