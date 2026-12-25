# PREREG — D34: the stanza-closing link

Run 20261224-wave4-D34 (foreground wave 4, CPU, 1 thread, nice 15). Written 2026-12-24 12:01 EST. The
only code run so far is `baserates.py`: counts on 5000 stock poems that D27 left on disk, no model, no cut.
Weights sha256 at the start: `7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90`

Queue item (verbatim): "D34 — The stanza-closing circuit (D16 exploratory + D22 lead 2): cutting L0H0's
single 。→opening-~ attention link moved ~ odds 17.8%→33.5% (108% of the gap, pointer off, on existing
text). Cut it in free writing: do stanzas close sooner, and do the poems still read well (D24 rubric)? Also
~ follows 愛你。 0.508 of the time vs 0.217 after other 。 — what carries that?"

## Question
D16 measured one step at a time on text she had written with the link in place. If she writes whole poems
without the link, do her stanzas close sooner, do the poems still read well, and does the strong closing after
愛你。 survive? What carries that one?

## One correction to the wording I was given
My dispatch calls the 108% "the gap between pointer on/off". It is not. D16's gap is between young stanzas (1-5
characters) and older ones (6-20), both with the pointer off. The pointer is a separate matter (D05, D27).

## The cut
At every step on which she has just read a 。, head 0 of layer 0 may not look at the last `~` before it (score
set to minus infinity before the softmax, so its other looks share the freed weight). Everything else stays. This
holds for every 。 of the page, however far the `~` is and whichever step is being written, so it is one fixed,
changed model. (D16 cut one 。 at a time.) The `~` of the prompt counts as an opening `~`.

## Ways of writing, all from the same seeds
| arm | pointer | link |
|---|---|---|
| ON | on | intact (the stock model) |
| **CUT** | on | cut |
| CTRL | on | same head, same steps, but the strongest look at anything that is not a `~` is cut (D16's control) |
| OFF | off | intact |
| OFFCUT | off | cut |

The verdict rests on CUT against ON, because there one link is the only thing that differs from the stock model.
Pointer off = D06's cut. Prompt `~`, 80 characters, temperature 0.85.

## Known before writing this (so not predictions)
- D16, fixed text, pointer off: 17.8% → 33.5% at 1-5 characters; by age the odds with the link cut are level (30.8% to
  36.5% from 2 to 10 characters). L0H0 gives the `~` 73.5% of its look at 2 characters, 18.3% at 8-10. The
  strongest other look cut instead: 17.8% → 13.7%.
- D27: 22.1% of 。 at 1-5 characters are followed by `~` with the pointer, 17.7% without. The pointer copies a `~`
  where earlier 。 had one, so more closings may breed more.
- D22, D27: `~` after 愛你。 0.508 and 0.545, after other 。 0.217 and 0.208; without the pointer 63.4% to 64.6%
  against 24.8% to 25.8%. In log odds the gap is larger without the pointer, so the pointer does not carry it.
- `baserates.txt`: D27's poems have 3.716 `~` each; the first stanza is 13 characters long at the median, 17.56 on
  average with a cap at 40. If D16's shifts (in log odds, by age) simply added to the pointer-on rates, closing at 2-5
  characters would go from 22.2% to 40.1%, `~` per poem up by 21.6%, the capped mean length down by 14.1%.
  **Half of the shift** would give 30.3%, +9.7% and -6.9%. The bars below are that half: under them, most of
  what D16 saw on fixed text would have got lost in free writing.
- D24: 40 of 120 poems read well with the pointer. Its blind failed (112 of 120 guessed), because the reader could
  see the very thing that had been changed.

## Predictions and bars
- **P1, closure.** Share of 。 at 1-5 characters that are followed by `~`: CUT minus ON is at least +8.0 points, with
  the 95% interval above 0. And it is this link, not any link: CTRL minus ON is at most a third of that.
- **P2, length.** Both: `~` per poem goes up by at least 10%, interval above 0; and the first stanza (characters
  between the first two `~`, capped at 40, unfinished = 40) gets at least 7% shorter, interval below 0.
- **P3, readability.** Sheet 1, read blind. Both: the share of poems that read well (mark 2), CUT minus ON, has a
  95% interval that stays above -0.15 (D24's and D11's bar for a difference worth having); and the 95% Wilson interval
  of CUT's share of the decided pairs does not lie wholly below 0.5.
- **P4, 愛你。** The gap between closing after 愛你。 and after any other 。, in log odds at equal age, is in CUT at
  least 0.75 of what it is in ON, and its interval is above 0. Equal age: gap per band (3, 4, 5, 6-10, 11-20, 21-40,
  41-79 characters), averaged with the weights of 愛你。 in ON. Ages 1 and 2 cannot hold an 愛你。.

### Verdict (first rule that applies)
1. REFUTED: the interval of P1's CUT minus ON includes 0 or lies below it.
2. SUPPORTED: P1 to P4 all pass.
3. PARTIALLY SUPPORTED: anything else.
If an interval straddles its bar, the brief says so.

My odds: P1 90%, P2 85%, P3 65%, P4 85%; SUPPORTED 50%, PARTIALLY 47%, REFUTED 3%. Point guesses, no weight: closing
at 1-5 characters 22% → 36%; `~` per poem +18%; first stanza 13 → 10 at the median; pointer off 18% → 34%; poems
that read well 0.30 and 0.30; CUT preferred 0.50; the arm guessed right 0.55 on sheet 1 and 0.70 on sheet 2; P4's
ratio 1.0.

## Readability: D24's rubric, a tighter blind
- **Sheet 1 (P3).** 120 pairs, CUT against ON, same seed, order and sides random, each poem under a random
  two-letter tag. **The layout is taken off the page**: `~`, line breaks and spaces are dropped after a mark (。，？！) and
  shown as one `/` after a character. What was changed is the `~`, so a visible `~` would give the arm away; D24's
  conventions already say that layout is not judged. The price: a change of subject at a hidden stanza end now looks like
  a break. CUT has more of those, so the sheet leans against CUT if it leans at all.
- Seeds from 3410001 in order. A pair is used if the two texts, as shown, part within the first 40 characters.
  Same seed means the same opening until the cut first matters; pairs that part at the very end would tell nothing.
- **Sheet 2 (no verdict weight).** 60 pairs from 3420001 on, same rule, shown exactly as she wrote them (⏎ = line
  break), as in D24. It shows the form: do more, shorter stanzas look finished or chopped up?
- Question for each pair, D24's: **which one would I rather hand to a reader?** Are the lines natural Chinese, and do
  they belong together? `=` only if I cannot choose. Each poem gets D24's mark: 2 reads well (nearly all lines natural,
  they sit well together, a stray odd spot forgiven); 1 almost (a poem in it, but odd collocations, fragments or lines
  that do not belong together keep interrupting); 0 broken (many lines do not parse, or it is stuck). Its working rule:
  up to three odd lines is a 2, four or more a 1, about half broken or stuck a 0. The preferred poem never has the
  lower mark, `=` means equal marks. One reason per decision: `s` sense, `r` the other one loops, `h` holds together.
- D24's conventions: a refrain is no fault until the poem stops moving; layout is not judged; the cut-off last line
  is ignored; 愛你 counts neither way.
- Order: the script writes the sheets, prints gates only and stops. I rate sheet 1, then sheet 2, and only then
  write down for every pair which poem I take for the CUT one. Hashes go in here, then the script runs on. The key
  is never printed before that.
- If I can pick out the CUT poem on sheet 1 (interval above 0.5), the brief says the blind failed.

## What carries 愛你。 (planned, own reading rules, no verdict weight)
Fixed text: the ON poems. Pointer off, since it does not carry the gap.
- **C1, which head sees it.** A 。 learns about earlier characters only through the four attention heads (neurons look
  at one place). For up to 1000 愛你。: the page as it is, and the same page with 愛你 replaced by the last two
  characters of another of her lines (4 draws). Each head gets to see one page or the other, everything on the 。 itself
  is recomputed: 16 combinations, Shapley shares of the drop in log odds of `~`. Reading rule: a head carries
  the gap if its share is at least 0.50.
- **C2, which character.** Only 愛 replaced (by what she writes before 你。), only 你 (by what she writes in 愛X。), both.
- **C3, which link.** L0H0's looks from the 。 to the last character and to the one before cut, each head silenced at
  the 。, and the opening `~` link cut; every time at 愛你。 and at all other 。. How much of the gap is left?
- **C4, L0H0's reading list.** On 300 。 steps, its look put wholly on one character, for each of the 384: odds of
  `~`. Where do `~`, 愛 and 你 rank?
- **C5, how the `~` link works.** Cut (others share the weight), against taking out only what it says (weights
  unchanged), at 1-5 characters.
- My guesses: L0H0 carries it (65%), so the head that holds back at the `~` is also the one that lets go at 愛你。, and
  the cut leaves the gap as it is or makes it larger. `~` is in the lowest 5% of L0H0's list (75%), 愛 and 你 in the top
  quarter (60%). At least half of the cut's effect is the `~`'s own message, not the freed weight (70%).

## Secondary (printed; no weight in the verdict)
- S1. Closing by age for all arms (D05's bands, and 1 to 10 singly); first stanza: median, closed within 5, 10, 20, 40,
  never; length of all closed stanzas. I expect no change past 20 characters.
- S2. On the spot or through the page? D27's four cells (who wrote it, who reads it) for `~` at 1-5 characters. I expect at
  least 0.80 on the spot.
- S3. What the cut does to other characters after a 。, and to steps that are not after a 。.
- S4. Without a reader: dictionary words (D11's word cover), distinct bigrams, repeated lines, her confidence, 愛你 per
  poem, one-line stanzas, all arms.
- S5. How blind was I; preference where I guessed wrong; first-shown preference; reasons.

## Method
- Main corpus: seeds 3400001..3403000, 3000 poems per arm (used by no other brief).
- 95% intervals: 2000 bootstrap resamples of seeds (seed 20261224), the same resamples for every arm. Pairs on the
  sheets: 10,000 resamples of pairs. Differences are computed within seeds.
- Smoke test on seeds 9001..9060 with random ratings, digits not looked at, only to catch crashes. `crosscheck.py`
  recounts the main numbers with separate code. Every number in the brief must be greppable in output.txt.

Gates, abort on failure:
1. Weights sha256 as above at the start and at the end.
2. Writer: 40 poems per arm equal to the slow route (stock `generate()`; the cut made by a subclass that overrides
   `_scores`; pointer off by D06's second route).
3. Reader: my forward against stock on every ON and OFF poem, and with the cut against the subclass on every CUT and
   OFFCUT poem: max abs log-prob difference < 1e-6.
4. Anchors: D05's closing tables (seeds 1..500, pointer on and off), D16's 17.8% → 33.5% (seeds 2001..3000, 3425
   places, one 。 at a time), D22's 0.508 (n=959) and 0.217 (n=9668) (seeds 31001..32000, t >= 20).
5. C1: all heads on the real page = plain forward; all heads on the other page = plain forward of that page (< 1e-9).

## Known limits, stated up front
One prompt, one temperature, 80 characters. One reader, a language model, who also wrote the predictions. Same-seed
pairs share their opening, so the read compares what comes after the first changed step.

## Deviations
- None at preregistration time. Later ones get dated entries here, never silent edits.
- 2026-12-24 12:02 EST, before any D34 code existed: the header said 12:04, a guess made while typing; the file was
  saved at 12:01 and now says so. Fixed at the same time: the example in the brief is the pair of sheet 1 with the lowest
  seed on which I decided, whoever won, shown with its layout.
- 2026-12-24 12:13 EST, before the full run. Two smoke runs on seeds 9001..9500 (60 poems, random ratings), printed with
  digits, signs, passes and the verdict masked. Not masked: character names in the lists and the line "carrier by the
  rule: none" (C1, from 40 places). So I know that on 20 。 steps of 60 poems `~` was the last of C4's list and 你
  among its first two, with the numbers hidden; the guesses above were on file before that. Changed after the smoke
  runs, no definition or bar among them: C4 computes only the 。 step (same lists as before, checked against the plain
  forward), and the script waits for the ratings, so one full run is enough. All five writers equal stock on 40 of 40
  poems. Sheets written (`output-sheets.txt`): sheet 1 needed 221 seeds for 120 pairs, sheet 2 needed 97 for 60.
  The full run starts now in the background; I do not open its output before the ratings are in and hashed here.
- 2026-12-24 12:22 EST, all reading finished, before unblinding: the full run is still working on the part without a
  reader, and I have not opened its output (only its progress lines, "ON written" and the like).
  - sheet1.txt `049d5dd37832dfc192123772a6887b50fa7e0b0eaffd297849a331bdb75a0477`
  - sheet2.txt `d9ef4ef2599db3a2cfccdbe44f33647bec026052f082ab4bfa900b9d402049af`
  - ratings1.txt `bff70d681ad42c9eb5031eba95cbb659046c659a5b439e98fbff4995eb4bef24`
  - ratings2.txt `f6e1c465bf4d8e74aad95dda452a894efcbb2b0cc1478657dad9098fc841b3d5`
  - guess1.txt `32f7d70590ff1d935e965d2a53e108419993b5cfeceea6380414dcaef00d3eaa`
  - guess2.txt `ed12e4102339fd2ccecc9c984b31aaa68114ed2e384477ed1ad5b9c168f3c587`
  - analyze.py `bcb8d8012ffdaedd15237961e5d494b1c88f11efd7c3aca3905ce60e53295ec7`
  - How it was read: 20 pairs at a time, each batch rated before the next was opened, sheet 1 first. I always chose; there is no `=`.
  - The guesses came after both sheets were rated, and I hunted for cues on purpose: on sheet 1 which poem, where the two
    part, goes on with something that sounds like the start of a stanza, and which one loops less; on sheet 2 which one
    writes a `~` where they part, and otherwise which one has more `~`. So they say what can be told at most, not what
    I noticed while rating.
- 2026-12-24 12:39 EST, after the full run (1464 s, all gates passed; ended 12:38; kept as `output-main.txt`). **The verdict is
  final: PARTIALLY SUPPORTED, 3 of 4.** P1, P3 and P4 hold. P2 fails in one half: `~` per poem +28.2%, but the first stanza only
  -5.9% [-7.1, -4.7] against a bar of -7% (the interval straddles the bar). I opened the output at 12:29, after the ratings
  were hashed. How my guesses did: closing 38.6% (guess 36%), `~` +28.2% (guess +18%), first stanza 14 → 12 at the median (guess
  13 → 10), pointer off 33.6% (34%), P4's ratio 0.98 (1.0), CUT picked out 0.558 and 0.800 (0.55 and 0.70). Wrong: L0H0 does not carry
  愛你。 by my rule (0.38; L1H0 0.36, L0H1 0.24). Right: `~` is last of 383 on L0H0's list, 愛 and 你 in its top quarter,
  and the `~`'s own message is more than half of the cut's effect (1.14).
  One result asks for an explanation: all stanzas together shorten much more than the first one does. `followup.py` runs once
  and is appended to `output.txt`; exploratory, no effect on the verdict. Written before running it:
  - F1. First stanza against later ones. I expect the cut to add less than half as many points in the first (75% sure).
  - F2. My idea: half of a key describes the character before the place. L0H0 may be tuned to a `~` with a 。 in front of it,
    and in front of the first `~` there is nothing. Test, on stock poems this run has not touched (D27's): give the first `~`
    the key it would have after a 。, and later ones the key they would have after nothing. I expect a 。 to add at least 1 nat
    (70%), and the character before to account for at least 0.70 of the difference between first and later stanzas (65%).
  - F3. The one-line stanzas she closes with and without the link: a list, no guess.
  Then `crosscheck.py` (separate code) and the brief. No more full runs: compute so far is about 31 minutes.
- 2026-12-24 12:46 EST, last entry. Two times in this section were typed as guesses: the entry headed 12:39 was saved at 12:38, and
  the reading entry first said 12:24 and was corrected to 12:22 in place, without a note until now.
  - `followup.py` ran once (92 s), appended to `output.txt`. F1 as expected: the cut adds +6.7 points in the first stanza, +19.0 in
    later ones. F2 as expected and stronger: a 。 in front adds +2.84 nats, more than any of the other 382 characters, and the character
    before the `~` accounts for 1.54 and 1.56 of the difference between first and later stanzas, so for more than all of it: with the
    link cut, the first stanza closes slightly less often than later ones (-3.1 points). One-line stanzas (F3): 3000 → 5788.
  - `crosscheck.py` (no shared code; its F1/F2 part was added after the follow-up had run): 0 disagreements. It wrote the 360 poems of
    the sheets again and matched all of them. Its C1 part uses 250 places and one draw, with wider tolerances (0.12 nats, 0.04 of the share).
  - `verify.py` checks the brief and `index_line.txt` against `output.txt`. The poem comes last.
  - Compute: about 33 minutes in all, both smoke runs included. Wall clock since the start of the item: about an hour.
