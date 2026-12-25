# PREREG — D32: the 聽見 circuit

Run 20261224-wave4-D32 (foreground wave 4, CPU, 1 thread, nice 15). Written 2026-12-24 12:00 EST, before
n51, n117 or the control neurons were silenced anywhere. Run so far: a count on saved poems (design.py), the
choice of the control (choose_control.py), and a speed test on burn seeds with two arbitrary neurons off (n0 and
n1; it printed that 0.784 of the poems stayed the same, nothing else).

Queue item (verbatim): "D32 — The 聽見 circuit (D21 lead): L1 n51 and n117 both add 見 after 聽. Silence both
(together and separately) on ~1,600 poems per condition, measure 聽見 frequency (expected drop ~0.05 from 0.46) —
her first two-neuron causal circuit." The dispatch adds a matched control pair that D21 did not flag, and asks
whether the effect is additive, redundant or synergistic.

## Question
After 聽 ("listen") two neurons in her last layer lean toward 見, which makes 聽見 ("hear"). Does she write 聽見
less often without them, by how much, and do the two simply add up?

## Terms
- Step on 聽: she has just read 聽 and writes the next character.
- Share: of all 聽 that have a next character, the part followed by 見.
- Silenced: the neuron's output is 0 at every step while she writes.
- Drop = share when intact minus share when silenced. Above 0 means the neuron was helping 聽見.
- Her odds: what she draws from (temperature 0.85, ＊ blocked).
- Loudness of a neuron: activation times the length of its output vector, i.e. how far it moves her state.

## Known before writing this
- D21, 240 poems, 274 steps on 聽: share 0.46. One neuron off at that single step, same text, costs her odds of 見
  0.018 (n51) and 0.030 (n117). Both are on at practically every 聽 (99% and 100%), so the expected drops are
  0.018, 0.030 and, if they add up, 0.048.
- design.txt, D26's 20,000 untouched poems: the share is 0.408, not 0.46. 聽見 also comes in clusters, so whole
  poems are the independent unit and the variance is 2.56 times that of a coin-flip count. With 1,600 independent
  poems per condition the 95% half-width of a drop would be 0.052, as large as the effect. The chance of
  seeing it: 42% for the pair, 19% for n117, 10% for n51.
- So I use **16,000 seeds per condition**, ten times the card, and the same seeds everywhere: a poem then changes
  only where silencing changes a draw, which should remove much of the noise. The ten blocks of 1,600 are ten
  repeats of the card's own experiment and are reported as that (S3).
- From the code alone: both neurons are in the last layer. Neither hears the other, and no later layer can make up
  for a loss. They can only meet in the final normalisation, the softmax, the copy pointer, and on the page
  itself. On a fixed text "additive" is therefore nearly forced. The open question is free writing.

## Conditions
Free writing from `~`, 80 characters, temperature 0.85, seeds 32000001..32016000 in all five.

| condition | silenced (layer 1) |
|---|---|
| intact | nothing |
| -n51 | n51 |
| -n117 | n117 |
| -both | n51, n117 |
| -control | n106, n81 |

**How the control was picked** (control.txt; a fixed rule that sees activations and D21's table, never 見's odds with
something silenced). Eligible: layer 1, broad in both of D21's views on both of its corpora, and 見 not the
character it adds most. Among those 75, the closest in loudness to n51 and to n117, right after 聽 and overall:
n106 for n51, n81 for n117. Two flaws, stated now:
- No unflagged neuron is as loud as n117 after 聽. The control pair has 0.65 of the pair's loudness there (0.152
  against 0.235).
- In their own moments both add 你 most, and 你 is the main rival of 見 after 聽. Silencing them may raise 聽見.

**Second control, without those flaws:** stand-ins, as in D21. On a fixed text, take a random vector out of her
state instead of what n51 and n117 write there: same moments, same strengths, same lengths, random directions.
1,000 draws.

## Predictions and bars
95% intervals: 10,000 bootstrap resamples of seeds, the same resamples for every condition.

- **P1, each alone** (free writing). Expected drops: n51 0.018, n117 0.030. Passes if, for both, the interval is
  above 0 and the drop is at least half of that: 0.009 and 0.015.
- **P2, both** (free writing). Expected: 0.048. Passes if the interval is above 0, the drop is at least 0.024, and
  silencing both costs more than silencing either one (both differences with intervals above 0).
- **P3, control.** Both parts must hold.
  (a) Free writing: silencing the control pair moves the share, up or down, by at most a third of the pair's drop,
  and the pair's drop minus the control's has an interval above 0. (A third and not half, because the control
  is quieter.)
  (b) Fixed text: at most 5% of the stand-ins lower her odds of 見 as much as the pair does.

**Verdict**, first rule that applies:
1. BLOCKED: a gate fails.
2. SUPPORTED: P1, P2 and P3 pass.
3. REFUTED: the whole interval of the pair's drop is below 0.024, or the interval of pair minus control reaches 0.
4. PARTIALLY SUPPORTED: anything else.

My odds: P1 85%, P2 95%, P3 80%. SUPPORTED 70%, PARTIALLY 27%, REFUTED 3%.

## Additive, redundant or synergistic?
Excess = drop(both) - drop(n51) - drop(n117), as a share of drop(n51) + drop(n117). Both words get used either way
round for ablations, so this is what I mean by them:
- ADDITIVE: the whole interval lies within -25% to +25%.
- REDUNDANT, each covers for the other: losing both costs more than the two losses added up. Interval above 0 and
  excess at least +25%.
- SYNERGISTIC, they only work as a pair: losing one already loses part of what the other does, so losing both
  costs less than the sum. Interval below 0 and excess at most -25%.
- UNDECIDED: anything else.

Measured twice: in free writing (counts), and on fixed text (her odds of 見 at every step on 聽 in the intact poems,
all five versions reading the same text). Prediction: ADDITIVE on fixed text (97%). Free writing: ADDITIVE 55%,
UNDECIDED because the interval is too wide 40%. No weight in the verdict.

## Secondary (printed, no weight in the verdict)
- S1, this step or the page? Read the intact poems and the poems written without the pair, each with and without
  the pair (four mean odds of 見 on 聽, D27's table). Direct share = mean effect of the reader divided by the whole
  difference. The rest is the echo: a 聽見 she did not write cannot be copied later. Guess: direct 75%, so the drop
  in free writing is about 1.3 times the one on fixed text.
- S2, how strong is the echo? Share of 見 after the first 聽 of a poem, and after a later one by whether the previous 聽
  got its 見. The drop for first 聽 only.
- S3, was the card's size enough? The pair's drop in each of the ten blocks of 1,600, and in how many the interval
  is above 0. Also n51's and n117's.
- S4, who else? On 400 intact poems with a 聽: each of the 256 neurons silenced alone, ranked by the drop. Also each
  head, the whole layer-1 neuron block, and the pointer. Guess: n117 in the top 3 of layer 1, n64 (見 46% of its push
  in D21) ahead of n51, n51 in the top 10.
- S5, which way out? The pair's push can act on the vocabulary scores or on the copy pointer. Fixed text, one route
  cut at a time. Guess: at least 80% through the vocabulary.
- S6, what takes 見's place? Fixed text, both silenced: who gains after 聽. Guess: 你 most, then 。.
- S7, 聽見 or any 見? How much 見 falls after other characters, fixed text and free writing. Guess: it falls there too, by
  a smaller part of its value.
- S8, side effects. Poems that stay identical, 聽 per 1000 characters, 聽見 per 1000 characters, `~` per poem, distinct
  bigrams. Guess: at least 60% of the poems without the pair stay identical, and nothing but 見 moves by more than 2%.

## Gates (a failure stops the run: BLOCKED)
1. Weights sha256 7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90 at start and end.
2. Writer: for 40 seeds spread over the corpus, each of the five versions writes the same text as stock generate() on
   an in-memory copy of the weights with those output columns set to zero (intact: common.poem()).
3. Reader: her odds at the steps on 聽 equal stock forward() on those same copies (< 1e-9), all versions, 200 poems.
4. D21 comes back on its own poems (seeds 101..340): 274 steps, 0.46, +0.018 and +0.030 with its one-step rule.
5. Observed share and mean odds agree within 4 standard errors, for the intact and the pair-less poems.

`crosscheck.py` recounts the headline numbers with separate code (plain strings; stock forward only). Smoke test on
seeds 9001 and up with the output hidden, only to catch crashes. Projected compute: about 17 minutes. Every number in
the brief must be greppable in output.txt.

## Limits stated up front
- One prompt, one temperature, her own poems. Zero is the natural "off" of a ReLU, but silencing also removes the
  neuron's average push, not only what it says about this 聽.
- D21 picked these two neurons on seeds 101..340. None of those poems is used for a test here.

## Deviations
- None at preregistration time. Later ones get a dated entry here, never a silent edit.
- Not a deviation, but noted: the dispatch names a Briefs folder that does not exist
  (`Main Vault/50 - Active Projects/...`). STATE.md's path is the real one
  (`Main Vault/50-59 Action/50 - Active Projects/...`), and the brief goes there.
- 2026-12-24 12:05 EST, smoke test on seeds 9001..9200: runs to the end in 30 s, all gates passed. I looked at the layout with every
  digit, sign, label and Chinese character masked. Nothing changed. The full run starts now, in the background.
- 2026-12-24 12:33 EST, after the full run (1527 s on a busy box, all gates passed; kept as `output-main.txt`). The verdict is final by the
  rules above: **PARTIALLY SUPPORTED**. P1 and P2 pass, P3b passes, P3a fails: the control pair moves the share by -0.0258
  against a bar of 0.0222, upward, the direction the flaws above warned about. S4 shows why: n106, picked as the quiet
  match for n51, leans against 聽見 harder than any other of her 256 neurons.
  My guesses: additive in both views, right. Direct share 0.75 guessed, 0.73 found. S4 right (n117 rank 2, n64 ahead of n51,
  n51 rank 3). S5 right (94.7%). S6 right. S7 wrong: 見 falls after other characters by about the same part of its value
  (-11.5% against -12.3%). S8 right about identical poems (78.2%); 聽 moves by +1.6%, inside my 2%.
  One script more, `followup.py`, EXPLORATORY, run once and appended to `output.txt`; it cannot touch the verdict. What it is
  for, and what I expect, written before it exists:
  - E1, is the page part of S1 really an echo? The first 聽 of a poem has no earlier 聽見 to copy, yet its drop in S2 is as
    large as the overall one (0.0671). So: S1's table for first and later 聽 apart. I expect the page part to be under 0.005 on
    the first and about 0.034 on later ones (80%).
  - E2, the third neuron. In S4 n64 alone weighs as much as the pair. Free writing on 4800 fresh seeds
    (32016001..32020800): intact, without the pair, without n64, without all three. I expect n64 within 0.015 of the pair
    (80%), and the three to add up (excess within 25%, 90%). This also repeats the pair's test on new poems.
  - E3, was the control unlucky? Every pair of the 75 unflagged neurons, by adding their single drops on S4's 400 poems. I
    expect no pair to come near the pair's drop (95%) and the control to be near the other end.
  - E4, where does the rest of 聽見 live? S4's 400 poems with her parts taken away one after the other, down to 聽's own vector.
    I expect that vector alone to give at least half of her odds (65%).
  - E5, how do they do it: by how much n51, n117, n64 and n106 each raise or lower 見 and its rivals after 聽.
- 2026-12-24 12:47 EST, after `followup.py` (389 s, one run). Expectations against results: E1 right (page part +0.0001 on the first 聽,
  +0.0357 on later ones). E2 right (n64 minus the pair +0.0053; the three add up, excess -1.6%). E3 right on both counts
  (highest pair +0.0069; the control is in the lowest 2.3%). E4 right (聽's own vector alone: 0.6005 against 0.4076 with
  everything in place). `crosscheck.py` (stock forward, plain strings) agrees on all 44 numbers it recounts.
  One loose end, a count on the saved poems without the model (`extra.py`, E6): S7 says n117 lowers 見 after other
  characters by 6% on a fixed text, but in free writing 見 there does not fall (-0.4%). E5 has n117 pushing 得 down after 聽
  (x0.81). So without n117 she may hear by another road, 聽得見 ("can hear"). I expect 聽得見 to rise by more than 10%
  without n117, and to bring back less than a tenth of the lost 聽見 when the pair is silenced (70%).
- 2026-12-24 12:51 EST, after `extra.py` (E6). Right on both counts: 聽得見 rises by 26.4% without n117, and with the pair silenced it brings
  back 0.4% of the lost 聽見. It ran twice, the second time only to stop printing an interval for a word too rare to have one.
  `output.txt` = design.txt, control.txt, output-main.txt (analyze.py), followup.txt, extra.txt, in that order.
  `verify.py` finds every number of the brief in it and catches all four errors planted in a copy.
  Compute, smoke test and crosscheck included: about 38 minutes on a box with load 30 to 85. Only the ritual poem is left.
