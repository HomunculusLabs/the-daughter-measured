# PREREG — D29: vgel/Lares Lab descriptor-table cross-check

Run: 20261224-wave4-D29 (wave-4 worker). Written 2026-12-24 11:56 EST, before I opened the Lares Lab
table, before any comparison code existed and before this run opened the weights.
Queue item (short): Lares Lab (`vgel/eim1-daughter`) published a labelled read of all 128 descriptor
rows. Compare it row by row with our D15 read and D17's recount of row 48, note the rows where a third
reading exists (stdlogits' `daughter_reads.py`), and check the tone-bit claim (rows 123-125) against
readings that are already on this machine.

## Question
Two parties read the same fixed table without talking to each other. Do they see the same thing, row
by row? Where they do not, who is closer to what the row holds?

## Sources, saved in `raw/` with a silent download (sizes and hashes printed, contents not)
- vgel/eim1-daughter at revision 8b269a07 (2026-12-24 06:09 UTC): README.md, DESCRIPTORS.md, the two
  scripts that made it, daughter-meta.json, Hub API records. No weights file was downloaded.
- stdlogits/neuron-lens, `neuron_lens/daughter_reads.py`: today's version (git blob 95985a09) and
  D13's saved copy (blob b14e59c3). They differ, so both are compared.
- Ours: D15's `sheet.tsv` (marks and sound values), `themes.tsv` (our 96 labels), `pinyin.tsv`; D17.
- Readings on this machine: ICU 78.3 (`uconv -x Han-Latin`, one reading per character) and the table of
  the fcitx5 input method (`py_table.mb`, every reading it lists). `readings.py` reads both; I tested
  it on characters that are not in her vocabulary. No pypinyin, no PyICU, nothing installed.

## Already seen (not predictions)
- Our side in full: D15 and D17, all 96 themes, all members, the sound rows.
- The queue's summary of theirs: rows 0-95 semantic and grammar with confidences, 96-127 finals,
  initials and tone bits; row 48 has 22 characters and 11 agent names; row 94 is "core lyric words".
- The web tool's excerpt of their card showed me rows 57-61 complete (label, confidence, count,
  characters), the column headers and the introduction.
- From D15: stdlogits' names for rows 48, 83 and 84, and D15's own remark that "apart from row 48, we
  clearly differ only on 83 and 84".
- So Lares Lab rows 48, 57-61, 94 and stdlogits rows 48, 83, 84 are not blind. They are left out of
  every blind rate below.

## Part A — the same characters? (rows 0-95)
Their list against ours, as sets (ours: value above 0.3; theirs: "all positive"). Also their count
column, and whether their order goes from strongest to weakest.
Bar: the same set in at least 95 of 96 rows. My guess: 96 of 96 (95%).

## Part B — the same label? (rows 0-95)
**B1, blind.** `blind.py` prints the 96 Lares Lab labels in random order without row number, members or
confidence, and the 96 stdlogits labels in another random order. For each label I write down the row
of D15's table (theme and members as printed in the brief) that it fits best, label by label, without
crossing off rows already used; a second choice is allowed. I save the file and log its hash before
any row number is revealed. Hit = first choice is the right row. Chance is about 1 in 96.
Bar: at least 80% of the 89 unseen Lares Lab labels. My guess: 88%.

**B2, by eye, after the reveal.** One verdict per row, with a reason in `rubric.tsv`:
- AGREE: one idea. Wording, examples and breadth may differ as long as no more than a third of the
  row's members fit only one of the two labels.
- PARTLY: one label is narrower or wider than the other or adds a second idea, and more than a third
  of the members fit only one of the two.
- DISAGREE: different ideas, meaning that the two labels sort characters by different principles
  ("favourite images" against "the agents' names").
For every PARTLY and DISAGREE I write down the members that fit only one label; the script checks that
they are members and computes the share.
Bar: at least 80 of 96 AGREE. My guess: 86 AGREE, 7 PARTLY, 3 DISAGREE, with 83 and 84 among the last.

B2 is my own judgement and I helped neither side, but the same model family wrote our labels. B1 is the
check on it: rows that fail B1 and still get AGREE are listed in the brief.

## Part C — the sound rows (96-127)
Same reading means:
- 96-114: their label names the rhyme whose characters have weight 1.00 on that row in D15's sheet.
- 115-122: the same feature of the mouth (lips/back, full closure, hiss, curled tongue, nasal, puff of
  air, i or ü, rounding).
- 123-127: the same tones, toneless words, signs without a sound.
- Their "top 12" list is valid if none of the 12 lies below the 12th highest value (ties allowed,
  tolerance 1e-6).
Bar: at least 30 of 32 rows. My guess: 32.

## Part D — the tone bits (123-125)
- D1: their rule is the one D15 gives: 123 on for tones 1 and 2, 124 for 1 and 4, 125 for 1 and 3.
- D2: decode a tone for each of the 376 Chinese characters with THEIR rule and compare with ICU's
  reading. Bar: at least 90%. My guess: 96% (D15's own pinyin had 368 of 376).
- D3: of the characters where ICU differs, how many carry another tone that fcitx5 lists for them?
  Bar for "these are characters with several readings, not errors": 80%.
- Control: the same agreement for all 24 ways of assigning four tones to the four bit patterns, and for
  1,000 shuffles of the readings. Theirs should be the best of the 24.
- If their card gives no rule precise enough to decode a tone, D2 and D3 use D15's rule and the brief
  says that their claim was too vague to test.

## Part E — the third view, and how independent it is
- stdlogits against ours and against Lares Lab: B1 and B2 again. Rows where a third label exists: I
  expect all 128. What changed in stdlogits' labels since D13?
- Word-for-word equal labels between each two readers, and the mean overlap of label words. If Lares Lab
  had worked from stdlogits' list (public two hours earlier), those two would share far more words with
  each other than either shares with us. No bar.
- Their confidence column: rows they do not mark "high" agree with us less often than rows they do.
  My odds: 75%.

## Part F — row 48
Their members and their agent names against D17 (22 on; 11 of 17 main names, 聲梨枝衣歌答返月暖盈點).
Known in outline, so a check and not a test.

## Part G — the same table?
daughter-meta.json should say how their packed file is laid out. If it does, I lay out our weights the
same way in memory and compare the SHA-256 with the one the Hub lists for daughter-packed.f32
(c5eec640...). That shows whether they read the same numbers without downloading weights. My guess: equal
(95%).

## Who is closer? (secondary, no effect on the verdict)
For every DISAGREE row, and every PARTLY row where it makes sense, I write down for each label a rule
made of other rows ("time words" = on any of rows 12, 13, 15-21) or a count over D15's 2,000 saved
poems ("opens a line"), before computing it. Then: how many of the members satisfy it, against how many
of all characters. Rows where no such rule exists stay open.

## Verdict (first rule that applies)
1. BLOCKED: a gate fails.
2. REFUTED: fewer than 86 of 96 member lists match, or fewer than 48 of 96 labels AGREE.
3. SUPPORTED: A, B (both bars), C, D1 and D2 pass.
4. PARTIALLY SUPPORTED: the rest.
Hypothesis on trial: "Lares Lab's table and ours are the same reading of the same table."
My odds: SUPPORTED 60%, PARTIALLY 38%, REFUTED 2%. If the readings on this machine turn out unusable,
D2 and D3 are marked NOT CHECKED and leave the verdict.

## Gates
- Weights sha256 7a1e5c2a...6ba90, before and after.
- Marks read from the raw weights equal D15's `sheet.tsv` in 96 of 96 rows.
- Their README and their DESCRIPTORS.md contain the same table (if not, both are compared).
- `py_table.mb` is parsed to its last byte.

## Method
CPU, one thread, nice 15, one python at a time, no installs, weights read-only. `blind.py` (sheets) ->
`blind-matches.tsv` (mine) -> `analyze.py` -> `output.txt`; `rubric.tsv` holds the by-eye verdicts;
`verify.py` looks up every number of the brief in output.txt; poem.txt last (seed 20261224).

## Limits stated up front
- Agreement between two readers of the same 96 character lists says that the lists are easy to name. It
  does not say that the table's author meant it so.
- One judge (me) for B1 and B2.

## Deviations
- None at preregistration time. Later ones get dated entries below, never silent edits.
- 2026-12-24 11:56 EST, slip before this file existed: one `python3 -c` with the system python listed the
  file names in D13's saved GitHub tree. The rule is the project venv only. Nothing was written.
- 2026-12-24 11:57 EST, log: blind choices saved before any row number was revealed. sha256 of
  `blind-matches.tsv` 49f2ebf7c27c008d..., of `blind-sheet.txt` 08cf588a8bf345ae.... Both sheets were
  printed at once, so while judging one label I could see the others; I did not use that to cross off
  rows. Two consequences I accept: V51 "classical function words" and V61 "classical / archaic
  register" both went to row 85, and V57 "frequent poem words" went to row 94 although I knew from the
  queue that Lares Lab calls row 94 something else.
- 2026-12-24 12:05 EST. I have now read their card, DESCRIPTORS.md and stdlogits' list, and nothing has been
  computed yet. stdlogits' 128 labels are the same today as in D13's copy (only code below them changed),
  so "both versions" is one version. Rules the prereg left open, fixed now:
  - **Borderline rows in B2.** Counting which members fit only one label is itself a judgement. Where a strict
    count goes over a third and a lenient one does not, the blind test decides: hit = AGREE, miss = PARTLY.
    These rows are flagged in `rubric.tsv`, and the script also prints the total with every flagged row
    turned to PARTLY.
  - **Part C, rows 115-122.** The prereg says "the same feature" and not what to do with a label that names
    the right feature too narrowly. I apply B2's one-third rule there too: which initials or finals does the
    label name, and how many of the characters that have weight on the row are left out? This is the
    stricter choice. I can see that it may cost Part C its bar (rows 116, 121 and 122 look at risk).
    Sets, with in and ing counted as "medial i": Lares Lab 116 = d z zh j, 121 = ia ie iao iou ian iang iong
    in ing, 122 = ua uo uai uei uan uen uang; stdlogits 116 = d t n l z c s g k h, 121 = the same as Lares
    Lab's plus üe üan ün, 122 = the same as Lares Lab's, 124 = tone 4. A label that sorts by another
    principle (116: puff of air instead of closure) is DISAGREE whatever the share.
  - **Who is closer, tests fixed before computing:**
    - Row 83. "Words that open a line" (ours): share of a character's uses that open a line in D15's 2,000
      poems, characters used at least 5 times, lines as in D15. "Frequent poem words" (Lares Lab): training
      count as corrected by D17. "Temporal & recurring" (stdlogits): on any of the time rows 12-21. For each:
      AUC of members against all other Chinese characters, and the place of row 83 among the 96 rows by
      that AUC. Closest = highest AUC. Then: does line-opening survive against the 10 non-members nearest in
      training count (10,000 label swaps)? Then, without her: the agents' own verse quoted in OpenAI's
      report (D18's blog_texts.tsv, kind "verse"): share of lines opened by a member against the members'
      share of all other positions. My guess: line-opening wins (70%).
    - Row 84. "Spatial & pronominal core" (stdlogits): members on row 5 or 76. "Plain modern words" (ours),
      "colloquial grammar mix" (Lares Lab): if the row is about register, row 5's pronouns split between 84
      (modern) and 85 (classical) with no overlap.
    - Row 64. "Classical function words" (Lares Lab): how many members are also on row 85 (classical), how
      many on row 84 (modern)?
    - Row 24. Members on rows 25/27 (speaking), 22 (knowing), 23 (hearing).
    - Row 116. Share of characters with a positive raw value, by initial. If "unaspirated" is right,
      characters with p t k c ch q sit below zero there.
  - **Their other statements that can be recomputed:** ties at the cutoff only on rows 101, 111, 117, 118;
    355 of 362 numbered ICU readings; any two tones differ in exactly two signs; the all-minus pattern
    covers 12 characters and the 8 signs; 淚 on 31, 36, 45; 債 on 44 and 57; and for row 48 that ten
    of the eleven other characters occur in OpenAI's report and 橋 does not (D13's saved copy).
  - **A third pronunciation source on this machine**, found after the prereg: libchewing's `word.dat`
    (`chewing-cli dump`), an input method for Taiwan, readings in bopomofo with tones. Used for one
    EXPLORATORY question only: where the mainland and the Taiwan reading of a character differ in tone,
    which one does the table follow?
- 2026-12-24 12:05 EST, slip: one text edit to this file and to rubric.tsv ran in the agent harness's own
  python instead of the project venv. No computation, nothing else touched. Not repeated.
- 2026-12-24 12:10 EST, after the first complete run (12:08, no crash, kept as output-first-run.txt).
  By the rules above the verdict is fixed: PARTIALLY SUPPORTED. A, B, D pass; C has 29 of 32 rows against a
  bar of 30. As noted at 12:05, the strict handling of rows 121 and 122 decides that.
  My guess for row 83 was wrong: by the fixed test Lares Lab's "frequent" (AUC 0.836) beats our "opens a
  line" (0.710), and stdlogits' "time word" (0.750) does too. Line-opening survives when frequency is held
  equal (+19.0 points, 0 of 10,000 swaps). Added, all EXPLORATORY, readings fixed before running:
  - X1, row 83, are both half right? "Number of lines a character opens" combines the two ideas. If it has
    a higher AUC than the training count AND puts row 83 in first place among the rows, I call the row
    "frequent line-openers"; otherwise "frequent poem words" stands. Also a logistic model with ln count,
    opening share and time word; an ingredient counts if the leave-one-out AUC rises by 0.02 or more when
    it is added. Also: how many of the 25 characters that open the most lines are members?
  - X2, the agents' verse again without 一, which may carry that result alone.
  - X3, tones: for how many of the 364 coded characters does ICU or fcitx5 list the table's tone?
  - X4, "her name 花兒" (their label for row 94): what does OpenAI's report say about a name for the model?
- 2026-12-24 12:11 EST, after the second run (kept as output-second-run.txt), an error of mine in Part C. The rule logged
  at 12:05 counts "the characters that have weight on the row". The script looked at positive weights only,
  and row 115 also has a negative one: -0.26 for g k h, 43 characters. Counted as the rule says, "labial
  initials" leaves out 43 of 83 and becomes PARTLY, for Lares Lab and for stdlogits. C goes from 29 to 28
  of 32. The verdict does not move. Also added: which of the two labels each disputed member fits.
  X1 came out against the reading I would have liked: lines opened has a higher AUC (0.888) but row 83 is in
  second place, so by my rule "frequent poem words" stands. X2: the verse result rests on 一.
- 2026-12-24 12:16 EST: later reruns of analyze.py only added printed lines (the 12 characters shown against the whole
  row, ICU's tones for 處 and 許, D17's nine unexplained characters, what AUC means). No rule and no result changed.
  Sources of the brief are registered in ledger.json with verbatim quotes from raw/ and D13's saved report.
