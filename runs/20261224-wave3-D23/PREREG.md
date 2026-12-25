# PREREG — D23: steering openings

Run: 20261224-wave3-D23 (wave-3 worker). Written 2026-12-24 10:36 EST, before any D23 model code was
written or run and before any poem was generated from an opening.
Queue item (verbatim): "D23 — Steering openings (D11 lead): D11's scroll recipe starts from a bare ~.
Can a themed opening (~今夜的月, ~海邊的風, item-style prompts) steer the poem's theme without costing
sense? Over ≥20 openings × ≥3 themes: theme-character rate and embedding drift vs bare-~ controls, plus
a blind sense read using the D11 rubric (one LM reader, blind to condition). Feeds option B — item
scrolls about a place or an item need this."

## Question
If a poem starts from `~` plus a few characters about a place or an item, does the rest of it stay with
that theme, and do the couplets picked from it read as well as couplets from a bare `~`?

## Already known (not predictions)
- D11: the recipe (temperature 0.85, 16 poems per scroll, one pool, neighbouring lines of the same
  length, 4 to 7 characters, no repeated character, most confident first, no line used twice) gave 39 of
  60 good scrolls on one blind sheet and 31 of 60 on the one before. Her confidence tracks the reading.
- D10: a theme carries over mostly because the same characters come back, and it fades with distance.
- D01: she copies little right after a `~`.
- D12: a character outside her alphabet reaches her as ＊, "some character". 海 (sea) is one of those, so
  the queue's own example `~海邊的風` arrives as `~＊邊的風`. Checked with openings.py, no model involved.
- D15's sheet.tsv has the count of every character in her training text. My theme lists cover these shares
  of it: moon 1.85%, garden 1.63%, clothes 0.35%, winter 0.30%, water 0.25%, lamp and wine 0.21%. Two
  common themes, four rare ones.
- I have read the briefs D10 to D15 and D11's output with its rated couplets. I have not seen any text
  she wrote after an opening other than a bare `~`.

## Definitions
- **Themes, lists and openings** are in openings.py (sha256 at the bottom), fixed now: six themes (four
  places: moon, water, garden, winter; two items: lamp and wine, clothes), 20 openings each, 120 in all.
  The lists are D15's tag rows (the same groups D14's atlas shows) without members that mostly mean
  something else or sit on two lists; what was dropped is written there. No opening contains a character
  from another theme's list.
- **Forms**: each theme has 5 openings of each: a bare word (`~月`), an unfinished phrase (`~今夜的月`), a
  title closed with 。 (`~明月。`, how an item name would look), a complete line (`~雲開見月明。`).
- **Her text**: the 80 characters she writes after the opening. The opening itself never counts.
- **Content character**: anything but `~`, ＊, space, line break and 。，？！ (as in D10).
- **Theme rate** of a list: its characters in her text / all content characters there. Not counted: a
  listed character inside 歲月 年月 時光 流年 流螢 青絲 穿過, where it means something else.
- **Matched bare poems**: for every steered poem one poem from a bare `~` with the same seed.
- **Embedding drift**: a poem's vector is the mean of `m.embed` over its content characters, minus the
  mean over all content characters of the matched bare poems. Drift = its cosine with the theme's axis
  (mean of the listed characters' embeddings, same mean removed), steered minus matched bare.
- **Couplets** follow D11's recipe, with one addition: a line that overlaps the opening is not hers and is
  skipped, and a finished opening line counts as already used, so no couplet can show the opening.

## Poems
Temperature 0.85, 80 characters. 32 poems per opening = 640 per theme = 40 scrolls per theme at D11's 16
poems per scroll.
- Steered: theme k (0..5), opening i (0..19), poem j (0..31): seed 230000 + 640k + 32i + j. 3,840 poems.
- Matched bare: the same seeds, prompt `~`. 3,840 poems.
- Extra bare, only for the filter arm: seeds 240000..243839. 3,840 poems.

## Arms (240 scroll slots each: 6 themes × 40)
Every arm is one set of 240 scrolls: the themes take turns picking their next most confident couplet, and
no line is used twice in the arm. Confidence is D11's: the average probability per character of the
couplet as a poem opening after `~`, the same score for every arm.
- **B, bare**: the recipe on the matched bare poems.
- **S, steered**: the same recipe on the steered poems. Only the opening differs from B.
- **SF, steered and filtered**: from the same steered poems, only couplets with at least one character
  from the theme's list. This is what an item scroll would use.
- **BF, bare and filtered**: the same filter on bare poems, the obvious alternative to an opening. It
  draws on (its own matched bare poems first, then the other themes', then the extra ones) until it has as
  many different couplets to choose from as SF had, or has used all 7,680. So both choose equally hard,
  and the price shows up as poems used. (D11's advice: let a cheap rule keep drawing.)

## Predictions
- **(a) She steers.** For at least 5 of 6 themes all of this holds: the theme rate is above the matched
  bare poems (95% interval above 0) and at least twice as high; it is above the rate of the same list
  under the other themes' openings (interval above 0); and the embedding drift is above 0 (interval).
- **(b) It is a theme, not an echo.** Counting only theme characters that are not in the opening, and only
  lines she began herself, the rate is still above the matched bare poems (interval above 0) for at least
  4 of 6 themes.
- **(c) Sense survives.** Share of couplets that read well, S minus B: the 95% interval stays above -0.15.
  0.15 is the smallest difference D11 treated as worth having.

My odds: (a) 90%, (b) 60%, (c) 55%. Point guesses, no verdict weight:

| | bare | steered |
|---|---|---|
| theme rate, average of six themes | 0.012 | 0.060 |
| same, characters not in the opening, her own lines | 0.007 | 0.012 |
| theme rate in the last 16 of the 80 characters / first 16 | - | 0.5 |
| share of picks with a theme character | 0.10 (B) | 0.35 (S) |
| couplets that read well | 0.58 (B) | 0.52 (S), 0.45 (SF) |
| poems the filter needs / poems SF used | 6 times as many | |

## Verdict rules
- REFUTED: (a) fails. An opening does not steer her.
- SUPPORTED: (a), (b) and (c) all hold.
- PARTIALLY SUPPORTED: (a) holds, (b) or (c) does not. The brief says which. For (c) it also says whether a
  cost is shown (the whole interval below 0) or the read cannot tell.

## Practical rule for option B (own label, not part of the verdict)
A **good themed scroll** is a couplet rated 2 that the reader, blind, finds fitting for the slot's theme. An
empty slot is a failure.
- OPENINGS if SF minus BF in good themed scrolls has its 95% interval above 0.
- FILTER if the interval is below 0.
- Otherwise the cheaper one in poems, and the brief says the reading cannot tell them apart.

## Blind read
- One sheet with all couplets of the four arms plus 60 couplets planted from D11's sheets 1 and 2, identical
  texts merged, shuffled (torch seed 20261224). It shows a number and a couplet, nothing else.
- The reader is the worker writing this (an Opus 5.6 subagent), not a person. No subagents are allowed, so
  there is no second reader.
- Until the ratings are in, the script prints only gates and the number of items. No steered text and no
  result, not even the automatic ones, is looked at before that. The key is recomputed from the seeds.
- **Scale**, word for word D11's:
  - 2, ready: both lines are natural Chinese that a reader would accept in a simple modern or classical
    love poem, and nothing clashes when they are read together. They need not be clever.
  - 1, almost: understandable, but one spot is off: an odd collocation, a missing word, a fragment, or
    two fine lines that do not belong together.
  - 0, broken: at least one line does not parse or means nothing.
  - D11's convention for 你的名字 / 我的名字: such a line belongs only when the other line can be about a
    name (known, heard, remembered, lasting).
- **Theme letters**, second column, rated in the same pass: which of the six themes the couplet would fit
  as scroll text, because it shows at least one image from it in its real sense: m moon and night, w water,
  g garden, c cold and winter, l lamp and wine, s clothes. Several letters are allowed, `-` for none.
- Ratings go to ratings.txt (number, rating, first two characters, letters); analyze.py aborts on a
  mismatch. The sha256 of sheet and ratings is logged below before unblinding. No rating changes after.
- **How blind is it?** Themed words are visible, so I may suspect an opening when I see one. BF is the
  guard: its couplets have the same words and no opening. Reported: of the couplets I gave a theme letter,
  how many come from steered poems.
- **Planted couplets**: 60 at random from D11's sheets 1 and 2 whose ratings I cannot have seen (not in D11's
  output.txt, not on sheet 3, not among the first 60 of sheet 1, which I opened). They show whether my scale
  is D11's scale.

## Statistics
- Rates and drift: the unit is the opening (32 poems pooled). Percentile bootstrap over the 20 openings of a
  theme, 10,000 resamples, seed 0; averages over themes weigh each theme the same and resample inside it.
- Ready shares: bootstrap over slots inside each theme, 10,000 resamples, seed 0; Wilson intervals for
  single shares. Empty slots are left out of shares and count as failures in good themed scrolls.

## Secondary (no verdict weight)
- S1 distance: theme rate in steps of 16 characters after the opening, and the drift by the same steps.
- S2 stanza: theme rate before and after her first `~`, inside the same distance steps.
- S3 form: which of the four forms steers most, and how many usable themed couplets each gives per 100 poems.
- S4 echo: how much of the gain is the opening's own characters coming back. Drift without them.
- S5 pointer: the first 8 poems of every opening, and their matched bare poems, with the pointer off. How
  much of the gain is left? (D10's open question.)
- S6 health of the poems, all lines: words found in a dictionary (D11's check, uses none of her
  probabilities), distinct bigrams, repeated lines, `~` per poem, her entropy, copy budget, clean pairs per
  poem and their median confidence.
- S7 the filter at equal cost: how many of 40 slots it fills from 640 bare poems.
- S8 the queue's example: 240 poems each from `~海邊的風`, `~江邊的風`, `~水邊的風`, `~山邊的風` (seeds
  250000..250239 for all four): rate of water characters. And which common scroll words she can read.
- S9 ready share of SF minus B (what a themed scroll costs against any scroll) and SF minus BF.
- S10 agreement with D11's reader on the planted couplets.
- S11 do the lists mean what I think? Share of picks with a listed character that I found fitting.
- The brief's examples are slot 1 of SF for each theme, good or bad.

## Gates (abort on failure)
- The batched generator (D11's, extended to any prompt) equals stock `generate()` for all 120 openings, the
  four probe prompts and a bare `~`, one seed each.
- D06's and D01's anchors at 0.85 come back: seeds 1..20 0.693 4.295 3.700 0.950; seeds 1..24 0.261 and 93.
- The recipe code rebuilds D11's tested book from its seeds (104800..105759), 60 of 60 couplets in order.
- Weights hash before and after: 7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90.

## Compute
CPU, float64, 1 thread, one process, nice 15. About 15,500 poems, a few minutes.

## Known limits, stated up front
- One reader, a language model, and partly blind (see above). I also wrote the openings.
- The lists come from the table her embeddings are mostly made of (D14: 94.3% of neighbour relations), so
  theme rate and embedding drift are two views of one thing, not two independent tests.
- Six themes, chosen because her alphabet can express them. Nothing here says how themes she has no words
  for would do.
- 80 characters per poem. Steering over longer texts is not tested.

"No structure found" is a valid outcome and will be reported as such. Every number in the brief must be
greppable in output.txt.

## Deviations
- None at preregistration time. Later ones get dated entries below, never silent edits.
- openings.py, frozen 10:35 EST: sha256 `b9912a21725351d5f76957c816f855a578902d9ff0cc5290fdc20f4783e156e3`.
- 10:29 EST, before this file existed: one helper line that printed D15's training counts per tag row ran on the
  system python3, not on the lane's venv. It read sheet.tsv and nothing else. A text edit of this file at 10:37
  also went through another python. The model and every analysis script run on the venv only.
- 10:46 EST, before the sheet was opened. All gates passed on the first run (output-stage1.txt). To make sure that
  a bug would not force code changes after unblinding, the report code was run twice on random ratings and its
  output deleted unread; I looked only for an abort, a traceback, `nan` and `DONE`. The first of these runs
  stopped at my check of the saved poems, which wanted the entropy equal to the last bit although it depends on
  how poems are batched. It now wants the same text and entropy and copy budget within 1e-9, as in D11.
  Code frozen for the read: analyze.py sha256 `84bbe325b0ff74b7346b4164b7990b0754fba9a828c9d40d1e68e09e77cd3c77`,
  sheet.txt sha256 `c58d7e1ab635ed314a4d1140fff28c746d9287da408c195910e61fe36b7188a4`, 656 couplets.
- 10:51 EST, blind read finished, before unblinding: 656 couplets rated, ratings.txt sha256
  `91bee1834f3f4c004f224bf97e873570a3b30be4ec3f7c1ab9f3facd13f9e2e2`; analyze.py and sheet.txt still have the
  hashes above. Conventions I settled on while reading, applied to every item:
  - 你的時候 / 我的時候 is a fragment and caps the couplet at 1. Two such couplets were on D11's sheet 3, whose
    ratings I had read beforehand; D11's reader gave them 1.
  - A name line next to an image can be a metaphor and belongs then (as in D11's 你的名字，一個白月。, rated 2).
  - Odd numbers and odd counters (一萬千年, 一桃) are odd collocations, so 1.
  - Letters: 今夜, 昨夜, 今宵 and 明夕 count as night. 光 and 雲 alone do not make a moon and night couplet. 冬月 counts
    for winter and for the moon. A word used as part of a comparison only (歲月如雲) gets no letter.
  - The sheet was read in three parts, each rated and saved before the next one was opened.
- 10:54 EST, after unblinding. output-stage2.txt is the output of the frozen code (hash above) and holds the
  preregistered result: **REFUTED**, 1 of 3 predictions. (a) fails: the theme rate rises in all six themes, but
  moon does not double, and the embedding drift cannot be told from 0 for moon, lamp and wine, and clothes. (b) fails
  in all six. (c) holds. The practical label is OPENINGS, by price only. None of that changes any more.
  In stage 1 the two filter arms had fewer couplets to choose from than slots (about 15 for 40), so they show
  themed couplets without any choosing. I had expected four times as many.
  Added now, all exploratory, planned before any of it was run:
  - E1, where the echo comes back: how often a stanza she opens herself starts with the first character of the
    opening, against matched bare poems. Reason: D09 found that the pointer does induction, and the last `~`
    was followed by exactly that character.
  - E2, S2 again with the bare poems beside it. S2 found more theme after her first `~` than before, which may only
    mean that poems without a `~` are loops with few images.
  - E3, dose: were the openings too short? Openings of 1, 2, 3 and 5 complete lines, made from each theme's five
    line openings in all five rotations, 64 poems each (seeds from 290000), and the five-line ones with the pointer
    off. Bare reference: all 7,680 bare poems.
  - E4, does she hold a theme by herself? In the bare poems: if a theme character is in the first 40 characters,
    do the *other* characters of its list, and does the same character, come more often in the last 40?
  - E5, themed couplets by distance from the opening. If they sit close to it, short poems would use an opening better.
  - E6, do themed couplets read worse only because she is less sure of them? Share that reads well for couplets with
    and without a listed character in the same confidence class (cuts at 0.03, 0.05, 0.08).
  - E7, second blind read, fresh poems, now with something to choose from. 120 slots per arm, 20 per theme, themes
    taking turns, no line twice. Same number of poems for both themed arms, 9,600:
    FW, one bare batch (seeds 260000..269599) that serves all six themes, themed couplets only;
    SW, 80 poems from each of the 120 openings (seeds 270000..279599), themed couplets only;
    R, reference: D11's recipe without a theme, 120 slots from the first 1,920 poems of the bare batch.
    Same rubric, letters and conventions, one shuffled sheet (sheet2.txt), hash logged before unblinding.
    The brief recommends FW or SW for several themes at once if good themed scrolls differ with a 95% interval
    that excludes 0; otherwise it says that either will do. I expect FW ahead, because its poems count for
    every theme.
  - Print only: every opening with its theme rate, runs of empty slots on one line.
- 11:10 EST, second blind read finished, before unblinding: 338 couplets rated, ratings2.txt sha256
  `69eead82f92d1e2ae16f0c94188ef78b5380fad0165eddf715dc3e0648042fce`, sheet2.txt sha256
  `0ba2fd237d1dda3fee275e33bab7e10e0ce71424699117e8f4fa31d88185b6f4`. Conventions as on sheet 1.
  - E1 to E6 had been printed by then (output-stage3.txt); nothing about sheet 2 had, apart from its size. The
    preregistered part of that output is identical to output-stage2.txt except for the order in which one pair of
    theme letters was printed, which is now sorted.
  - Two controls added after seeing E3 and E4, before running them. E4: poems rich in images would raise every
    list, so the characters of the *other five* lists are counted too. E3: without the pointer she repeats less, so
    clean couplets of every kind get more common; the bare poems with the pointer off now have their couplets
    counted as well, and the five-line openings are shown by theme.
- 11:15 EST (first written here as 11:20; the file's own time says 11:15:34), after unblinding sheet 2
  (output-stage4.txt). E7: FW beats SW in good themed scrolls, so the brief
  recommends one bare batch and a filter for several themes at once. Additions, print only, before the final run:
  - A gate for the pointer switch (D06's pointer-off anchors), which S5 and E3 rest on and which I had not gated.
  - E3 showed more themed couplets after five lines even with the pointer off, although the theme rate did not
    move. My guess is that she takes over the form of the opening (whole lines of 4 to 7 characters) rather
    than its theme. The table now has line length, share of such lines, and clean pairs of any kind.
  - For scale, what the openings themselves score on their theme's axis.
  - crosscheck.py (other code, same numbers) and recipe.py (stock functions rebuild two of the SF sets).
- 11:26 EST, after reading the output of that run and before the next one:
  - My guess about the form explains little: lines of 4 to 7 characters go from 0.376 to 0.404 of her lines after five
    lines, clean pairs of any kind from 20.5 to 23.6 per 100 poems. What else lifts the themed pairs with the pointer
    off is open.
  - A weakness of E7 I had not seen: SW used the poems of an opening only for that opening's theme and threw away
    what they hold for the other five. Added: how many couplets there would be to choose from if the steered poems
    served every theme too, and the mean confidence of the picks. Counted only; no third read.
  - recipe.py now does what E7 recommends (one bare batch, any number of themes); openings are an option. Its
    crosscheck changes with it: one SF and one BF set with stock generate(), and the FW set from the saved poems.
  - crosscheck.py also recounts the five-line rows of E3.
- 11:34 EST, after that run. The count changes what E7 means. If every steered poem serves every theme, there are more
  couplets to choose from than in the bare batch in all six themes (clothes 88 against 49, lamp and wine 50 against 33,
  moon 276 against 263), and her confidence in the picks is about the same (0.071 against 0.069). So SW most likely
  lost because I threw away five sixths of what its poems could serve, not because of the openings. The rule logged at 10:54 still
  names FW, and FW is the set that was read. But the brief will not say that openings are worse; it recommends one
  shared batch and a word list, with openings as an unread option for rare themes. No third read: with confidence
  this close, 120 scrolls per arm could not tell the two apart.
  - recipe.py: `--openings` now takes any number of themes and every poem serves all of them. Only its command line
    changed, while its crosscheck was already running; the functions the crosscheck tests are the same.
- 11:42 EST, close. Brief D23 filed, verify.py passes on the filed copy: 199 numbers, all of them in output.txt
  (sha256 `840eb5d2070a0a4ff1417d994268705c6bbf837d090ca0ff6baccff49de95510`). crosscheck.py passes. recipe.py passes:
  24 of 24, 13 of 13 and 120 of 120 scrolls. After that run it changed only in its docstring, its command line and how
  it prints; both kinds of command were then tried at size 1. Compute roughly 35 to 40 minutes, one thread, one process
  at a time. Wall clock 10:26 to 11:42, mostly because of the two blind reads. index_line.txt is a proposal for the parent.
  The poem comes last.
