# PREREG — D60: which age is the public daughter?

Run 20261225-xmas-D60 (Christmas expansion, opus child, om, CPU, 1 thread, nice 15). Written 2026-12-25, first saved 11:4x EST (exact
time and sha256 in `prereg-stamp.txt`), before any download, before any D60 code, and before I opened the report, the note with its
embedded messages, or the sampler page.

Queue item: D60 as in queue.md. In short: the public daughter is one set of weights (7a1e5c2a...). The report says the wedding game showed
her at five ages, each a checkpoint of one training run. Which of them is she? Is the Hugging Face repo
`baylikestempura/daughter-step-400` the same model, another step, or something else?

## Seen before writing this (disclosed, so not predictions)
Archived Hub metadata and READMEs in Sources/huggingface, the lane's STATE and queue, the skill's source notes. From them:
- The mirror's own README says its author **extracted the weights from OpenAI's sampler page** and repackaged them as NumPy, "byte-for-byte".
  So C1 below is nearly settled in advance, and a match would show that the mirror is a copy, not that two sources agree on "400".
- Its file is `daughter.npz`, 2,564,032 bytes, Hub LFS sha256 9863d7ed...50ac. Ours is a safetensors file, 7a1e5c2a...ba90. **The file hashes
  differ already**, as they must for two containers. A file hash can therefore not answer the card; the numbers inside have to be compared.
- Sauers' README (the source of our file) also says "checkpoint at step 400". Where either uploader got the 400 from, I have not looked up.
- The card says step 400 is the **earliest** age. The skill's source notes say the **oldest**, and the mirror's README "her oldest available
  checkpoint". These may be opposite claims: the oldest daughter is the one trained longest. The card's premise is tested here, not used.

## Objects
- **H** the lane's file (7a1e...); **V** the vault copy in Sources/weights; **P** the weights inside the archived sampler page
  (Sources/sampler/sampler-page.html), decoded by my own code; **M** the mirror's npz plus its daughter.json; **M2..** other step mirrors.

## Finding other step mirrors
Archived searches first, then a few search queries to huggingface.co's own model index (daughter, daughter step, eim1, eim-1, heart of the
lake, and the author listings), saved in `mirror/`. A repo counts as a **step mirror** if its name, card or file names claim a daughter
checkpoint at a stated training step or age. Its weights are then downloaded and treated like M. Not downloaded: sksq96/Daughter-600K and
internalstate/poeti-600k (card D61), and plain re-posts or ports of the sampler model without a step claim of their own. For those only the
LFS hash in the metadata is compared. Sauers/daughter-eim1 is where H comes from and is not downloaded again (lane rule).

## Decision tree, part 1: what is the mirror?
Compared as raw float32 bytes, tensor by tensor. Names are matched first; a renamed, reshaped or transposed tensor is matched by content and
the change is named. For every tensor: shape, bit identity, largest absolute difference, cosine, relative L2 distance.

- **A. Identical numbers** (all 31 tensors bit for bit, same 384 characters in the same order). The mirror is a re-packaged copy of the
  sampler model. *For the age:* nothing new. The label "step 400" on a copy is the uploader's reading of some source, so it counts for
  nothing by itself, and the age rests on part 2 alone. In particular "identical, so she IS step 400" does **not** follow.
  - **A2.** Equal only up to rounding (largest difference at most 1e-6 of the tensor's largest value): a copy that went through another
    number format. Same meaning.
- **B. Same shapes, other numbers.** Then two checkpoints are public, and the frozen tensors (`descriptors`, `bias`, three `position` tables)
  decide which kind:
  - **B1. Same run, another step:** frozen tensors bit-identical AND the input vectors of 貓 and 幸 (never read in training, so never
    taught; D52) parallel in both files (cosine at least 0.99: same random start, at most shrunk by weight decay). *For the age:* the
    public daughter is then NOT the mirror's step. The order of the two is read from how far the trained tensors have moved from that
    start, and the step of ours from part 2.
  - **B2. Another run of the same recipe:** frozen tensors identical, ghost vectors not parallel. A sister, not another age.
  - **B3. Frozen tensors differ:** other training text or another descriptor sheet. A different model in the same clothes. Says nothing
    about the age.
- **C. Different architecture** (number of tensors, shapes or vocabulary size). A different model entirely. Its "400" is about someone else.
- **D. Blocked:** the download fails or does not hash to its LFS id.

## Decision tree, part 2: which age is she? (runs in every branch of part 1)
Only OpenAI's own pages count: the sampler page (visible text, script, metadata outside the weight blob) and the report (visible text, the 24
embedded messages, the 212 chart excerpts, the rest of its HTML). Uploaders' READMEs do not count.
- **C3a.** OpenAI's pages state the training step of the model in the sampler. (exact quote, place in the file)
- **C3b.** The report names the steps of the five ages, or at least where step 400 stands among them: earliest, latest, or in between.
- Reading of the two together:
  - both: the age is **settled**;
  - only C3a: the step is known, the age not;
  - only C3b: the ages are known, which one she is rests on the uploaders;
  - neither: **open**.

## Decision tree, part 3: can anything contradict the label?
A label can be wrong, so these are the tests that could show it. Each is run only if the report supplies what it needs, else it is printed as
"not testable" with the reason.
- **T1, counts.** Every number the pages give for the daughter that our file can answer (parameters, trainable parameters, vocabulary,
  context, width, layers, heads, neurons, characters or passages of training text): exact match expected.
- **T2, poems by age.** If the report prints poems of a known age or step: H's mean ln-odds per character on each. If H is step 400, the poem
  labelled step 400 should look like H's own writing (inside the middle 95% of H's own poems of that length) and be likelier to H than the
  poems of the other ages.
- **T3, the decay clock.** If the training recipe is given (random start, learning rate, weight decay): the length that the never-taught vectors
  of 貓 and 幸 should have after each candidate step, against their real length. 256 random numbers fix a length to about 4.4%, so this can only
  catch a gross mismatch, never confirm a step.
- **T4, charts.** All 212 excerpts and every embedded message are searched for: step, checkpoint, age, epoch, loss, train, daughter, 400 and
  every other number that stands next to "step". Every hit is printed and sorted into: about the daughter's training, about something else.
  If there is a loss at step 400, whether H can be held against it is decided by whether the text behind that loss is printed.

## Claims and verdict
- **C1.** M holds the same numbers as H (branch A).
- **C2.** P holds the same numbers as H and V, and the page holds exactly one model (every long base64 run in the page is decoded and named).
- **C3.** OpenAI's own pages say that the sampler model is the checkpoint at step 400 (C3a).
- **C4.** The card's premise: step 400 is the earliest of the five ages.

Verdict on **"the public daughter is the step-400 checkpoint"** (first rule that applies):
1. BLOCKED: part 1 ends in D, or a gate fails.
2. REFUTED: OpenAI's pages give the sampler model another step, or T1 or T2 contradicts step 400.
3. SUPPORTED: C2 and C3 hold.
4. PARTIALLY SUPPORTED: C2 holds and C3 does not (the 400 rests on the uploaders).
5. NO STRUCTURE: anything else.
C1 and C4 are reported with their own pass or fail. The age (earliest, latest, in between, open) is stated next to the verdict.

My odds: C1 97% (disclosed above). C2 98%. C3 85%. C4 holds 10%; step 400 is the latest age 80%. SUPPORTED 85%, PARTIALLY 13%, REFUTED 1%,
BLOCKED 1%. Another step mirror with other numbers inside: 3%. T2 testable 30%, T3 testable 15%.

## Gates (abort on failure)
1. Weights sha256 7a1e5c2a...ba90 at start and end; V has the same hash.
2. The archived sampler page has the sha256 that Sauers' README and Sources/SHA256SUMS.txt give (b64b573c...6982).
3. Each downloaded file has the size and hash that the Hub's metadata gives (LFS sha256, or git blob id for small files).
4. My npz reader (no NumPy in the venv) is checked against Python's own zip checksums, and by element counts.
5. Stock `forward()` with M's numbers put into H's class gives the same log-odds as H on 20 texts (branch A: exactly; other branches: printed).

## Method
`fetch.py` (huggingface.co only, saves into `mirror/`), `compare.py` (parts 1 and C2), `report.py` (parts 2 and 3) → `output.txt`; every number in
the index line and the final report is printed there. `verify.py` → `verify.txt`: repeats the headline numbers with separate code and checks
that every quoted number and every quoted sentence stands in output.txt. Torch threads 1, nice 15. Nothing outside this run dir is written.

## Limits, stated up front
- One public model: a different step can only be ruled out by what OpenAI writes, not by comparing with the other four ages.
- The archived pages are the versions of 2026-12-24 and 25. I do not fetch OpenAI's site.
- "Nothing found" for other checkpoints means not on huggingface.co under these names today.

## Deviations
- None at preregistration time. Later ones get dated entries here, never silent edits.
- 2026-12-25 11:51 EST, after part 1 had run and after reading the report, before `report.py` and before any exploratory number:
  - **Seen too late to list above.** D13's brief had already compared the mirror's zip checksums (CRC-32) with our tables, 31 of 31 equal, and
    calls her "the oldest of five ages". Sources Index says "oldest" too. So C1 was settled before this card was written. New here: the numbers
    themselves, the other step repos, the page's own "Step 400", and the test of the card's premise.
  - **Search.** Also asked the Hub for `daughter-step`, `step-400`, `EIM`, `poeti`, `女兒`, and for datasets and spaces, not only models.
  - **Three more step claims** in other files met the rule and were downloaded: vgel/eim1-daughter, hlky/daughter-eim1-hf, and the Space
    HuggingFaceAlignment/daughter-poetry-sampler (weights only).
  - **Scripts.** `fetch_more.py` was added for those three. The controls in `compare.py` (seven edited copies, one per branch of the tree)
    were not in the plan. They ask whether the comparison can say no.
  - **T4 reads more than the 212.** The 212 hidden excerpts are part of 270 behind three charts. I search all 270, the 274 entries of the
    session explorer, the fourth chart (why they trained her), the article's sentences and the 926 pages of the agents' story "While we wait".
    That story sits in the report's HTML, not in the sampler page.
  - **EXPLORATORY, no weight in the verdict**, written before running it. One hidden excerpt names two ages, 我我我 and 開花, and gives their
    cost in bits (about 38 and 35, against 44 for blind guessing). The lead's post seems to name two more, 年華 and 一世一時.
    - E1. If 我我我 is what she babbles at that age, the model we hold is not that age: count the poems with 我我我 in D53's 290,000 stored
      default-setting poems (read-only). Guess: under 1%. The counts of the other three names are for show.
    - E2. How much reading is 400 steps, at the page's own batch of 8 rows of 128 characters? Guess: about 7 times through her text.
- 2026-12-25 11:55 EST, closing entry. Verdict by the rule: **SUPPORTED**. C1 pass (branch A, 31 of 31 tensors, 0 of 638,976 numbers differ), C2 pass, C3 pass,
  C4 **fail**: step 400 is the oldest of the five ages, not the earliest. T1 passes but cannot tell ages of one run apart. T2, T3 and T4 were
  not testable: the report prints no poem with a step, no training recipe, no curve, and not the lost words of the rhythm game.
  - Against my odds: all four claims fell on the side I gave more weight. No step mirror with other numbers turned up (3% given).
  - Exploratory: 我我我 in 394 of 290,000 poems, 0.136% (guessed under 1%); 400 steps are 7.14 times through her text (guessed about 7).
  - **A wrong sentence of mine, caught before the final run.** The first version of `report.py` said that the report prints neither the rhythm
    game's poem nor its lost words nor the candidates. The poem may be there: Volta's "The star at noon" has exactly eleven Chinese lines. The
    script now lists such texts instead of asserting there are none. In the same pass "a step number: 0" became a count, and the search for
    "400" stopped matching "1,400".
  - `verify.py` failed twice on its own checks, not on a result: I had guessed the number of gate lines (at least 10, there are 9) and then
    the wording of a log line. It now asks for each gate by name.
  - `output.txt` is built by `run_all.sh` from the two fetch logs, `compare.py` and `report.py`. All compute together: under a minute.
  - Not done: no brief was written (the dispatch asks for artifacts only). `mirror/.gitignore` keeps the downloaded copies of her weights out
    of any repo that takes in this folder; the lane's backup excludes do not name .npz, .f32 or .gz.
