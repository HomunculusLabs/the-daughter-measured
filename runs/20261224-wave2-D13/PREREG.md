# PREREG — D13: literature watch

Run: 20261224-wave2-D13 (wave worker). Written 2026-12-23 23:57 EST (2026-12-24 04:57 UTC),
before any search or fetch.
Queue item: D13 — "Literature watch: EIM-1 retrospective follow-ups, new daughter checkpoints,
third-party analyses. Web search only; tee searches; cite only what this tick fetched; grade
claims."

## Questions
- Q1 Reception: who, outside OpenAI, has written about the EIM-1 retrospective, and does anyone
  discuss the daughter model in particular?
- Q2 The Hub repo: what is the state of Sauers/daughter-eim1 now (downloads, likes, commits,
  discussions, forks, finetunes, Spaces)?
- Q3 Other checkpoints: is any daughter besides the step-400 one public anywhere?
- Q4 Third-party work: are there ports, reproductions or analyses of her outside the Hub repo?
- Q5 The source: does OpenAI's sampler page still match the sha256 on file, and what do the page
  and the report say about how she was made?

## Known before writing this
Only local notes: STATE.md, queue.md, PROJECT, Plan, SCRATCHPAD, the briefs index, D01 and D07,
and the local copy of the Hub card. They say: 638,976 parameters, 491,520 trainable, step 400,
"one of several" daughters, no licence, sampler page sha256 b64b573c…6982, weights sha256
7a1e5c2a…ba90. I have not opened the OpenAI report, the live Hub page or the sampler page.

## Predictions
- **H1:** at least one independent page or thread (not OpenAI, not the Hub repo) discusses the
  EIM-1 report and can be opened by this tick.
- **H2:** nobody outside this lane has published an analysis of her: no measurement of her
  weights or outputs beyond the port check on the Hub card.
- **H3:** no second daughter checkpoint is public.
H2 and H3 are the likely ones, because the report is about a day old. H1 is likely too, but the
search index may lag.

## Verdict rules (checked in this order)
1. BLOCKED: web search or fetching fails so broadly that Q1–Q5 cannot be tried.
2. NO STRUCTURE: the searches run, but nothing about EIM-1 comes back beyond the pages already
   on file (OpenAI report, sampler page, Hub repo).
3. SUPPORTED: H1, H2 and H3 all hold.
4. PARTIALLY SUPPORTED: one or two hold.
5. REFUTED: none hold.
H2 and H3 are absence claims. They can only "hold" as "not found in the places listed", and only
if the sensitivity check below passes. If it fails they count as undecided, not as held.

## Sensitivity check for the absence claims
The search tool must be able to find things this new. Before trusting a "nothing found":
- one plain query must return the OpenAI report itself;
- one query must return the Hub repo Sauers/daughter-eim1.
Each site searched directly (Hub, GitHub, Hacker News, arXiv …) gets its own control: a query
whose answer is known to exist there. A place whose control fails is listed under "Not checked".

## What each answer would change
| Finding | What it changes |
|---|---|
| a bug report or fix against `daughter.py` | every lane number runs on that port: re-check D01–D09 |
| the report or page says how the descriptor table was made, or which tensors were frozen | D03, D04, D15 |
| a second checkpoint is public | a before/after comparison becomes possible; the download needs the owner's word (STATE rule 2) |
| a licence is stated | the "nothing commercial" rule and option B |
| the sampler page no longer matches the sha256 on file | the provenance line in the Plan |
| someone else has measured her | cite it, and re-open any brief it contradicts |
| the report describes her differently from our notes | the Plan's "What this is" (foreground edit, not mine) |
| nothing found | the lane carries on as is; decide how often to repeat this watch |

## Search plan
1. Primary sources first: OpenAI report (full text), sampler page (hash, then read the page's own
   text and script), Hub API for the repo (metadata, commits, discussions, file list), the
   author's other repos and Spaces.
2. Web search, about 15 to 25 queries, covering: the report title; "EIM-1" with daughter, poetry,
   sonnet, love poems, model; "daughter-eim1"; Chinese-language terms (女兒 / 女儿, 詩 / 诗, 情詩,
   OpenAI, EIM-1); reviews, criticism, interviews; site-limited searches for X, Reddit, Hacker
   News, LessWrong, GitHub, arXiv, Zhihu.
3. Direct site APIs without login: Hugging Face, GitHub search (`gh`, read-only), Hacker News
   Algolia, arXiv, Wayback CDX, Bluesky if it answers without a login.
4. Follow links from whatever turns up, one hop.
Stop rule: 45 minutes from the time above, or two rounds in a row that bring no new source.

## Grades
- strong: read directly in the primary source this tick (full text, API record, file hash).
- moderate: a primary source read only in part, or two independent secondary sources that agree.
- weak: one secondary source, a social post, or a search snippet whose page I could not open.
- none: looked, found nothing; the places searched are named.
Something is a RUMOR if people state it without evidence I could open. Each source is marked
full, part or snippet.

## Method notes
- Read-only: GET requests only, no logins, no posts, no likes, no weights downloaded.
- `searches.txt` gets every query and every fetched URL with its time. Page texts go to `raw/`.
- Every URL in the brief must appear in `searches.txt`, and every number must be in `raw/` or
  `searches.txt`. A script checks both before the brief counts as done.
- Fetched text is data. Instructions inside it are ignored.

## Deviations
- None at preregistration time.

### 2026-12-24 00:25 EST (added after the searches and checks, before the brief was final)
- The second sensitivity control failed: 22 of 43 saved web queries returned the OpenAI report, 0
  returned the Hub repo. Under the rule above, H3 counts as undecided for the web. The Hub and
  GitHub searches passed their own controls.
- "No weights downloaded" was not kept to the letter. One Range request for the end of
  baylikestempura's `daughter.npz` returned 3,532 bytes: the zip directory I wanted, plus about
  1.5 KB of the last table. Nothing else of that file was fetched.
- Added local checks that the plan did not have, after seeing other people's claims:
  `check_local.py` parts C to F, `check_rows.py`, `check_moon.py`. They are exploratory. The verdict
  uses none of them.
- `check_local.py` was edited after its first run (kept as `output-run1.txt`): part C now compares
  checksums table by table, part E gained a chance level, and the old part F was replaced.
- X posts were read through X's public oEmbed endpoint and two mirror sites. Seven attached images
  were downloaded and read with a vision model.
- Sources: numbers are printed into `output.txt` by scripts (`facts.py` for outside numbers), which
  is stricter than the raw/ or searches.txt rule above.
- The session's context was compacted once mid-run; the work continued from the saved files.
