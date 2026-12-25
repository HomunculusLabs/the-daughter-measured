# PREREG — D24: do the poems still read well without the pointer?

Run: 20261224-wave3-D24 (wave-3 worker, CPU, 1 thread, nice 15). Written 2026-12-24 10:33 EST, before
any D24 code was written or run.
Weights sha256 at the start: `7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90`
Queue item (verbatim): "D24 — Pointer-off readability (D05/D11 lead): pointer-off changes stanza closure
(33.5% vs 8.7% of 。 followed by ~) and cuts repetition, but nobody has judged whether the poems still
read well. Generate matched pairs (same seeds, pointer on vs off); blind preference read with the D11
rubric (one LM reader, blind to condition); report the preference and which quantitative measures
predict it."

## Question
She writes the same seed twice, once with the pointer and once without. Which poem would a reader
rather have, do the lines themselves get worse, and which of the lane's automatic measures sees the
difference the reader sees?

## Already known (not predictions)
- D06: without the pointer distinct bigrams go from 0.668 to 0.810 (seeds 21..200), her entropy from
  4.192 to 4.556 bits, `~` from 3.778 to 4.239 and 愛你 from 1.483 to 1.911 per poem. The intact model
  needs temperature 1.00 to reach the same variety (0.818), and is then much more random.
- D05: a 。 41 to 79 characters into a stanza is followed by `~` 8.7% of the time with the pointer and
  33.5% without.
- D11: heat costs sense. The first couplet found at 0.85, pointer on, read well 24 times of 60 (0.400).
  Her own confidence was the best automatic score for couplets (rank correlation +0.569), word cover a
  weak one (+0.218). With its best-of-8 rule at temperature 1.0, pointer off against on gave +0.071
  [-0.055, +0.202]: no clear gain.
- I have read D06's 12 labelled samples (seeds 1..3, three of them pointer-less), so I know what her
  loops look like. I have seen no other pointer-less text.

## Arms
| arm | pointer | temperature |
|---|---|---|
| ON | on | 0.85 |
| OFF | off | 0.85 |
| HOT | on | 1.0 |

Pointer off = D06's cut: the copy branch gets no probability, the vocabulary branch gets all of it.
Prompt `~`, 80 characters, the same random stream for the same seed.

## Predictions
- **P1, the preference (direction fixed here): OFF is preferred.** Of the matched pairs in which I can
  decide, OFF wins more than half, and the 95% Wilson interval lies above 0.5.
- **P2, the lines hold up.** Single couplets read out of context are not clearly worse: ready share OFF
  minus ON has a 95% interval that stays above -0.15. (0.15 is D11's bar for a difference worth having,
  and about what the first couplet found lost there between 0.85 and 1.0: 0.400 against 0.267, on
  different sheets.)
- **P3, repetition is what predicts it.** Of the ten measures below, the one that tracks my preference
  best (largest absolute rank correlation) is distinct bigrams or repeated lines, with the sign given
  below and a Holm-corrected permutation p under 0.05.

My odds: P1 75%, P2 60%, P3 55%. Point guesses, no verdict weight: OFF wins 0.65 of the decided matched
pairs, 10% ties; poems that read well ON 0.20, OFF 0.28; couplets ready ON 0.40, OFF 0.38; rank
correlation for distinct bigrams +0.35; OFF wins 0.62 against HOT; I guess the condition right in 0.80 of
the matched pairs and 0.60 of the heat pairs.

## Verdict rules (checked in this order)
1. REFUTED: the P1 interval lies below 0.5 (the reader prefers the pointer), or none of P1 to P3 holds.
2. SUPPORTED: P1, P2 and P3 all hold.
3. PARTIALLY SUPPORTED: anything else.
"No difference found" is a valid result and will be said in those words, whatever label the rules give.

Rule for option B, fixed now: P1 holds → whole stanzas and poems for the game are written with the
pointer off. P1 interval below 0.5 → pointer stays on. Interval includes 0.5 → reading does not settle
it, and D05's structural argument (nearly every stanza closes) is all there is. None of this touches
D11's couplet recipe, which bans repeated characters anyway.

## Sheet 1, the preference: whole poems in pairs
- 120 **matched pairs**, OFF against ON, seeds 240001..240120.
- 60 **heat pairs**, OFF against HOT, seeds 240121..240180. Two jobs. They ask whether cutting the
  pointer or turning up the heat is the better way to buy the same variety. And they break the shortcut
  "the more repetitive one has the pointer", because here both sides are about equally varied.
- All 180 mixed, order of pairs and order within a pair drawn at random. The sheet shows a number and,
  for each poem, a random two-letter tag and the text as she wrote it (⏎ = line break). Nothing else.
- The question for each pair: **which one would I rather hand to a reader?** Two criteria, D11's, in this
  order: are the lines natural Chinese, and do they belong together. `=` only if I cannot choose.
- Each poem also gets a mark on D11's scale. D11 rates couplets, and one broken line makes a couplet a 0.
  Used literally that would give nearly every 80-character poem a 0, so it is stretched to a poem:
  - 2, reads well: nearly all lines are natural Chinese that a reader would accept in a simple modern
    or classical love poem, and they sit well together. A stray odd spot is forgiven.
  - 1, almost: there is a poem in it, but odd collocations, fragments or lines that do not belong
    together keep interrupting.
  - 0, broken: many lines do not parse or mean nothing, or the poem is stuck and goes nowhere.
- The preferred poem never gets the lower mark; `=` means equal marks. The script checks it.
- For every decision one main reason: `s` sense, the preferred lines are more natural; `r` repetition, the
  other poem is stuck in a loop; `h` holds together, lines about equally good but this one is more of a
  piece (theme, images, a refrain that works).
- Conventions, fixed before reading:
  - Coming back to a line is not a fault. A refrain can hold a poem together. It becomes a fault when the
    poem stops moving: the same phrase again and again with nothing new around it.
  - `~`, line breaks and the number of stanzas are layout and are not judged.
  - The last line is cut off by the counter and is ignored. 愛你 counts neither for nor against.

## Sheet 2, the lines: D11's couplets, D11's scale
- D11's arm U, no selection: per scroll of 16 poems (seeds 250000 + 16(s - 1) + j) the first pair of
  neighbouring lines in one stanza with the same length, 4 to 7 characters. 160 scrolls, ON and OFF with
  the same seeds, identical texts merged, shuffled, number and couplet only.
- D11's scale word for word:
  - 2, ready: both lines are natural Chinese that a reader would accept in a simple modern or classical
    love poem, and nothing clashes when they are read together. They need not be clever.
  - 1, almost: understandable, but one spot is off: an odd collocation, a missing word, a fragment, or
    two fine lines that do not belong together.
  - 0, broken: at least one line does not parse or means nothing.
- D11's two reading conventions: a bare 你的名字 or 我的名字 belongs only when the other line can be about a
  name (known, heard, remembered, lasting), otherwise 1. A couplet that repeats its own line loses
  nothing for that.
- **60 plants**: couplets D11's reader rated, another session of the same model, drawn at random from its
  three sheets. Left out: everything printed with a rating in D11's output.txt, and items 1..22 of its
  sheet 3, which I saw while looking up the format. They measure whether two readers with this scale
  agree. D11's own check (planting its own items) was partly memory.

## Order of work
1. analyze.py generates everything, prints only the gates, writes sheet1.txt and sheet2.txt and stops. The
   key is never written or printed; it is recomputed from the seeds once the ratings exist.
2. I read sheet 1 into ratings1.txt, then sheet 2 into ratings2.txt.
3. Then, and only then, I go through sheet 1 again and write down for every pair which poem I think was
   written without the pointer (guess1.txt).
4. The sha256 of all five files goes into this file. After that no entry changes, and the script runs to
   the end.
The complete script is written before I read anything, and tried once on other seeds (900001 and up)
with random ratings, output thrown away except for the last line.

## Measures (P3)
Difference = OFF minus ON for each matched pair; preference = +1 OFF, 0 tie, -1 ON. Rank correlation with a
95% interval from 10,000 resamples of the pairs, p from 10,000 permutations, Holm over the ten. Because
every matched pair is OFF minus ON, a measure that only tells the two conditions apart scores 0 here.

| measure | from | expected sign |
|---|---|---|
| distinct bigrams | D06 | + |
| repeated lines (share of closed lines that repeat an earlier one) | D11 | - |
| `~` per poem | D06 | + |
| longest stanza (most characters without a `~`) | D05 | - |
| 愛你 | D06 | none |
| her entropy while writing | D06 | + |
| copy budget (0 when the pointer is off, so this is minus what ON copied) | D01 | - |
| confidence (mean probability per character, intact model, whole poem) | D11 | -, because on a whole poem it pays for loops |
| weakest character | D11 | none |
| word cover (share of characters in dictionary words, jieba list) | D11 | + |

## Secondary (no verdict weight)
- S1. Heat pairs: OFF against HOT, same counting as P1. I expect OFF to win.
- S2. Do the poems read well in absolute terms? Marks 2, 1, 0 per arm.
- S3. How blind was I? Share of right guesses in both kinds of pair, next to a rule that needs no reader
  (the poem with more distinct bigrams is the pointer-less one). The preference where I guessed wrong.
- S4. The premise again on fresh poems (seeds 260001..260500): closing rate by stanza length, distinct
  bigrams, entropy, `~`, 愛你, for all three arms.
- S5. Agreement with D11's reader on the 60 plants, and with its 0.400 for the same arm.
- S6. Preference for the first poem shown.
- S7. Word cover for the three arms on the fresh poems: a check on P2 that uses neither me nor her.
- S8. Dose: OFF's wins by third of each measure's difference. The lowest third of distinct bigrams is the
  closest thing here to "equal repetition".
- S9. My reasons, by winner.
- S10. Clean couplets per poem with and without the pointer (supply for D11's recipe).
- The example pair in the brief is the matched pair with the lowest seed on which I decided, whoever won.

## Gates (abort on failure)
- Poems come from D11's batched generator. Every poem on sheet 1 must equal the stock path: ON and HOT
  `common.poem()`, OFF stock `generate()` on D06's second route (stock forward, copied part taken out, the
  rest scaled up to 1).
- Reproduce D06 (seeds 1..20 and 21..200, both arms) and D05's closing table (seeds 1..500, both arms).
- Weights hash the same before and after.

## Known limits, stated up front
- One reader, a language model, who also wrote the prediction. That is why the rubric, the direction and
  the conventions are fixed above.
- The blind is thin for the matched pairs. ON poems repeat more, and by D06's numbers distinct bigrams alone
  should tell the two apart most of the time. S3 measures it; the heat pairs and the couplets are the
  parts where the cue is weak or gone.
- One prompt, one temperature for the cut, 80 characters. No repeated pairs to test me against myself:
  within one session that would be memory.

Every number in the brief must be greppable in output.txt.

## Deviations
- None at preregistration time. Later ones get dated entries below, never silent edits.
- 2026-12-24 10:39 EST, before the first real run. The header said 10:40, a guess made while typing; the file
  was saved at 10:33 and now says so. The smoke run reached its last line. A separate test of the statistics
  and of the sheet bookkeeping on made-up texts passed, but it used the real shuffle seed and told me how
  often OFF is shown first. The real sheets therefore use another shuffle seed (240024). Nothing else
  changed.
- 2026-12-24 10:54 EST, all reading finished, before unblinding. 180 pairs, 362 couplets, 180 guesses. Until
  now the script has printed gates only (output-stage1.txt); no measure, average or arm of any new poem.
  - sheet1.txt `47df1a8f55db524f22aabfa16186b8e5b18010a50bfdecff414488de7018ea8d`
  - sheet2.txt `5d442a2763f5ee14f2da3d7e65554fa9f08debdd1f89e7a04a3e9908b79f345b`
  - ratings1.txt `1a0f6a207fe13519a67a92f78bd87d79db320970481e5f23be29e0a0a852c41d`
  - ratings2.txt `9f67a29fd1a454addfe6f55c096f313ac0b1ff23eac05ee63915b408e495fe8a`
  - guess1.txt `7775fc95b177dd29f143f3e9139d10ccc07f9ed162aed8f5bf1888e3c7ee216a`
  - analyze.py `cadb6a4d1c95ba6f9bafe58a6d0a6c20230d91daf34679f3ebadd6ae199b76a1`
  - How it was read: 20 pairs at a time, each batch rated before the next was opened. I always chose; there is
    no `=`.
  - Working rule for the marks on sheet 1, settled in the first batches: up to three odd lines in a poem is
    still a 2, four or more is a 1, about half the lines broken or a poem that is stuck is a 0.
  - Sheet 2: a name line also counts as belonging when the other line has the name asked for, dreamt, sung or
    owned, and 我愛你的 counts as natural speech. Both readings are a little kinder than D11's wording, for
    both arms alike.
  - What I went by when guessing: more repeats, and runs of line breaks or spaces, mean the pointer. More `~`
    means no pointer.
- 2026-12-24 11:00 EST, after unblinding (output-first-unblinding.txt; I looked at the tables, not at the list of
  pairs with their arms). The preregistered verdict is final: PARTIALLY SUPPORTED, 1 of 3. P1 held (75 of 120),
  P2 and P3 failed. But S3 says the blind did not work for whole poems: I picked out the pointer-less poem in 112
  of 120 matched pairs and in 59 of 60 heat pairs. I had expected the heat pairs to hide it, and they did not.
  So P1 cannot be told apart from my expecting it, and the couplets, where there is little to see, show no gain.
  Two exploratory reads on fresh poems, written down before any of them exists. They change no verdict.
  - **E1, one stanza against one stanza.** Seeds 270001 and up, ON and OFF at 0.85. From each poem the last closed
    stanza of 10 to 30 characters (the last, because two poems of a pair share their opening). Seeds in order
    until 120 have one in both arms with different texts. Shown, judged and guessed exactly like sheet 1
    (sheet3.txt, ratings3.txt, then guess3.txt), except that a stanza is short enough for D11's scale as it
    stands: 2 every line natural and nothing clashes, 1 one spot off, 0 a line that does not parse. This leaves
    out the stanzas that never close, so it is about reading, not about closing. If I can still tell the arms
    apart it settles nothing. If I cannot, and OFF still wins, the preference is not just expectation.
    My guess: OFF wins 0.55, condition guessed right 0.62.
  - **E2, D11's recipe with and without the pointer.** Its final rule, 16 poems per scroll at 0.85 in one pool,
    couplets without a repeated character, her most confident first (intact model, as in D11), no line
    reused; 120 slots per arm from 1920 poems each (seeds 280001 and up, same seeds for both arms). D11's
    scale, one mixed sheet (sheet4.txt, ratings4.txt). Nothing on it can repeat, so there is no loop to see.
    My guess: ready ON 0.60, OFF 0.65, because OFF has 1.7 times as many such couplets to choose from.
  - Also added, print only: P2 split into couplets that repeat their own line and the rest. By D11's convention
    a repeated line costs nothing, and ON has more of them.
- 2026-12-24 11:10 EST, E1 and E2 read, before unblinding them. Order: ratings3, then guess3, then ratings4. Both
  sheets were on screen together when I rated the last 40 stanza pairs and all of sheet 4; neither shows an arm.
  - sheet3.txt `faa5786ce2d1e10927a8a7ffaf8f3372a2f649524634c90ce12b3ba989201be2`
  - sheet4.txt `403133b45896bad9aa0357a174bce5ece1b02e5e1462d00da3a6bd5a24c4f141`
  - ratings3.txt `c1b03bfa857e2062b94c4e70f3217b4d5979bda20b50f8c889f457ba5ea6ff08`
  - guess3.txt `9c403c13dbd3474d5373b583be299b5ab007bb18cffdc431b06a690f4f7e4249`
  - ratings4.txt `712a4afda37a02211e30982daf3b728f579d1d376130b53d47e841c2ba0af70d`
  - analyze.py `41badbd18f85ddcfcd76bbf33377bea653484fe9b2d86b4eda13c6c20dd31456`
- 2026-12-24 11:18 EST, after unblinding E1 and E2 (output.txt of 11:14). By the rule I wrote for it, E1 settles nothing: I
  could still tell the arms apart (86 of 120). No verdict changes.
  - **E3, one more measure, thought of after the fact.** Looking up the example pair (seeds 240001 to 240004) I saw
    我也也的 and 你知道道 in the poems with the pointer. None of my ten measures counts a stutter. Definition, fixed
    now, before counting: the same character twice in a row, unless the dictionary has that double as a word
    (看看, 聲聲, 天天) or it is a doubled time word the dictionary lacks (年年, 歲歲, 月月, 朝朝, 暮暮). Counted per text
    on the 500 fresh poems per arm, the matched pairs, the heat pairs, the stanza pairs of E1 and the first
    couplets. Rank correlation with the preference as in P3. It is an eleventh try on pairs whose result I know,
    so at best it is a lead. My guess: at least twice as many with the pointer; correlation about -0.15 on the
    matched pairs, same sign but unclear on E1's.
  - 2026-12-24 11:21 EST, E3 counted. The pointer does stutter more, but stutters do not track the preference (+0.099 on the
    matched pairs, -0.033 on E1's; I had guessed -0.15). Everything printed before E3 is unchanged from the
    11:14 run. analyze.py is now `38db2ea241f3dd7f82473b74ff38048c5b2c6ec5c8adccaf374440e72c66c813`.
- 2026-12-24 11:26 EST. crosscheck.py, written separately on stock `generate()`, recounts the main results from the sheets and
  ratings: all equal (crosscheck.txt). Two last additions, both exploratory, written down before running:
  - **E4, the measures on E1's stanza pairs.** P3 asked its question of whole poems only, and those 120 pairs are a
    second chance to ask it, with ratings locked long before. Six measures that make sense on one stanza, scored as
    `~` + stanza: distinct bigrams (+), repeated lines (-), her confidence (+, D11's best score for couplets),
    weakest character (+), word cover (+), length (no expectation). Holm over the six. My guess: confidence
    about +0.20, distinct bigrams +0.10, the rest near 0.
  - Print how many couplets of D11's fresh book its own reader rated ready, next to E2's number for the same recipe.
- 2026-12-24 11:33 EST, E4 done (output.txt, final). On E1's stanza pairs her confidence (+0.297, Holm 0.0072) and word cover
  (+0.270, Holm 0.0165) track my choice; distinct bigrams do not (+0.015), so P3's nearest miss did not come back.
  My guess was right about confidence and wrong about word cover. Nothing printed by earlier runs changed.
  Final analyze.py: `3bc5f4f01593d72c2ddef1bc251e59925739d24fadb23d015b2a61e3b77b59f7`.
  Copies kept of what I knew when: output-stage1.txt (gates only, before reading), output-first-unblinding.txt
  (the preregistered result), output-stage3.txt (before reading sheets 3 and 4), output-stage4.txt (E1 and E2),
  output-stage5.txt (E3).
- 2026-12-24 11:35 EST. Brief written. verify.py ties its numbers to labelled lines of output.txt and passes (verify.txt); it
  fails, as it should, on six copies of the brief with a deliberate error. crosscheck.py regenerates every poem and
  first couplet itself; for E2 it only recounts my marks over the books printed in output.txt.
