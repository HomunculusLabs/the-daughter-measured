# PREREG — D18: the moon neuron at natural strengths, and the +0.70 vs +0.17 nats claim

Run: 20261224-wave3-D18 (wave-3 worker). Written 2026-12-24 10:31 EST, before any script of this
run was written or run, and before this run fetched anything.
Queue item (verbatim): "D18 — The moon neuron at natural strengths (D13 lead): L1 n125 lifts 月
after 我是 from 1.13% to 18% only under a hard push (12.3); what does it do at its real activation
range? Also test the sourceable form of the +0.70 vs +0.17 nats claim."

## Questions
1. At the strengths n125 really reaches on poems, does it move 月 at all, and by how much?
2. Is n125 what she uses to hold 月 back, or do other neurons matter more in practice?
3. Where do "+0.70 vs +0.17 nats" come from, and what is left of the claim on our copy?

## Known before this run (disclosed, not predictions)
- D13, `~我是`: chance of 月 1.13% untouched; subtracting 1, 2, 3, 4, 6, 8 from n125 gives 1.6, 2.3,
  3.2, 4.3, 7.6, 11.4%; 12.3 gives 18.0%. After `我是` without `~`: 0.64%.
- D02's census.tsv, 240 poems: n125 is on at 0.1169 of positions, mean 0.0269, largest 0.7835,
  strongest on 了; 也 is 0.316 of its firings; it writes 太 好 沒 像.
- So the ceiling is nearly fixed already: pushing by the largest natural value cannot do more after
  `~我是` than pushing by 1 did (1.6%). What is open is everything on real poems, and question 2.
- D15, her own 40 poems: losing the descriptor table costs 1.012 nats, losing the learned vectors
  0.485 (each zeroed on the input and the output side).
- The claim, from the image D13 saved (I looked at it again today): "Ablating this ontology hurts
  blog NLL 4.2× more (+0.70 vs +0.17 nats) than ablating learned token embeddings!" It is a
  screenshot of a "preliminary report from Neon" in a post by Sauers on X.
- **My instructions call it a claim of OpenAI's EIM-1 retrospective. D13 did not find it there.** In
  the text D13 saved, "nats" does not occur. I will fetch the page again and check, not assume.

## Terms
- n125: layer 1, neuron 125 (Sauers' L2N125). It is a ReLU, so its value is never below 0.
- Chance of 月: her probability for 月 as the next character at temperature 1, copying included, as
  in D13.
- Silence: set n125 to 0 at every position of the window. This removes exactly what it does at its
  natural strength. Clamp at v: set it to v at every position. Push by v: subtract v at every
  position, which is what the steering chart does; it takes the neuron below 0.
- Poems: `~`, 80 characters, temperature 0.85, like the rest of the lane. Positions are the 80
  characters she reads, `~` included, as in D02.

## Part A — the neuron
Main corpus: 1,000 poems, seeds 180001..181000. Second corpus: D02's 240 poems, seeds 101..340.

**A1. Range.** Share of positions where n125 is on; quantiles over all positions (50, 75, 90, 95, 99,
99.9, max) and over the positions where it is on. Its value at the end of `~我是` and `我是`, and at
every 我是 in the poems. Two outer limits: the largest value over all 384 × 384 prompts `~XY`, and the
largest value any input could give (length of its input weights × √128, since the input is
normalised).

**A2. Silence it on real poems.** Change in the chance of 月 at each position (silenced minus intact):
average, relative to the intact average; by strength of n125; the largest single change; the same at
every 我是. 95% intervals from 2,000 poem-level bootstrap resamples.
- **H1:** the average chance of 月 changes by less than 5% of its value (my guess: +1%).
- **H2:** fewer than 1 position in 1,000 changes by 1 percentage point or more.

**A3. Dose table.** n125 clamped at, and pushed by, its natural quantiles, plus D13's 12.3 as the
positive control: chance of 月 after `~我是` and averaged over the poems.

**A4. Who holds 月 back?** Silence each of the 128 layer-1 neurons in turn; rank them by how much the
average chance of 月 over the poems rises.
- **H3:** n125 is not among the top 10. (Under the hard push it was first of 128.)
- Also reported: rank by average absolute change, and on the second corpus.

**A5. What it does instead.** At the 1% of positions where n125 is strongest, which characters gain and
lose most when it is silenced, and where 月 stands among the 384. Guess: 月 is not in the top 5. Also
its value to her: change in loss on her own poems when silenced, ranked among the 128.

**A6. Is 月 special?** (D13's open question.) After `~我是`, push each of the 128 neurons by 12.3 in either
direction; count how many bring some character to 18% or more. Guess: at least 64. Secondary; D21
owns the general census of what neurons write.

**A7. In written poems.** Same seeds, five conditions: intact, silenced, clamped at the natural maximum,
pushed by the natural maximum, pushed by 12.3. Share of 月 among written characters, with
poem-level bootstrap intervals. Secondary, because sampling noise is far larger than in A2.

## Part B — the nats claim
**B1. Source.** Fetch https://openai.com/index/surprising-agent-behavior-in-eim1/ once, save it, and
search its visible text and its source for: nats, NLL, log-likelihood, ablat, ontology, descriptor,
embedding, 0.70, 0.17, 4.2. **Expectation:** the claim is not there, and the screenshot is the only
source. Nothing else on the web gets fetched; for the post on X I rely on D13's saved copy.

**B2. Text.** "Blog NLL" has no stated text. My reading: the Chinese the agents wrote, as quoted in
OpenAI's post. I will list every distinct Chinese passage of at least 5 characters on the page (names
and glossed words left out) in `blog_texts.tsv`, marked verse or message, **before** computing any
loss, and record its sha256. Each passage gets a `~` in front, as the sampler does. Line breaks are
kept. Characters outside her vocabulary are fed in as ＊ and not scored.
- Text ALL (primary): every passage. Text VERSE: the poems only.
- For comparison: her own poems, seeds 1..40 (D15's) and the 1,000 of part A.

**B3. Forms of the claim.** "Ontology" = the descriptor table, "learned token embeddings" =
`input.word` and `output.word`. Each can be removed on the input side, the output side or both.
- F1, like for like: both sides of each (D15's form).
- F2, what a quick script would do: zero `descriptors`, which hits both sides at once, against zero
  `input.word` only.
- Methods: zero; replace by the average over the 384 characters; by the average weighted with the
  training counts in `bias`.
- **S2:** on text ALL the table costs more than the learned vectors, like for like, on the input
  side, the output side and both (zeroing). The interval of the both-sides difference (2,000
  passage-level resamples) excludes 0.
- **S3, the numbers:** "reproduced" = some form gives both numbers to the claim's own rounding
  (0.695 to 0.705 and 0.165 to 0.175); "close" = both within 0.05. Guess: F2 comes close on ALL or
  VERSE, nothing reproduces them. The search runs over every combination of side, method and text; I
  report how many I tried. Not part of the verdict: with no stated method, a miss proves little.

## Verdict (first rule that applies)
- BLOCKED: a gate fails.
- P1 = H1 and H2 (natural strengths barely move 月). P2 = H3 (n125 is not her main brake on 月).
  P3 = S2 (the claim's direction holds on the blog's text).
- SUPPORTED: P1, P2 and P3 all hold. PARTIALLY SUPPORTED: one or two do. REFUTED: none does.
- My odds: P1 85%, P2 65%, P3 75%.

## What each answer would change
- P1 fails: D13's caveat is wrong, and the chart shows something she really does.
- P2 fails: n125 deserves its name at natural strengths too, small as the effect is.
- P3 fails: D15's "the table is worth twice the learned vectors" holds only on her own poems.
- The claim is not in OpenAI's report: every later note has to credit the screenshot, not OpenAI.

## Gates
1. Weights sha256 7a1e5c2a...ba90 at start and end.
2. My split forward (state before the layer-1 MLP, then the rest) equals stock on the corpus: largest
   log-probability gap below 1e-9.
3. D13's sweep comes out again (1.13, 1.6, 2.3, 3.2, 4.3, 7.6, 11.4 and 18.0%).
4. D02's 240 poems give mean 0.0269 and maximum 0.7835 for n125.
5. My batched generator writes the same text as `common.poem` for 20 seeds.
6. My ablation code gives D15's 1.012 and 0.485 on seeds 1..40.

## Method notes
CPU, `load(threads=1)`, `nice -n 15`, one python process at a time, weights only read. Silencing is
done on activations in memory. `crosscheck.py` repeats the main numbers through stock `forward` with an
edited in-memory copy of the weights, sharing no analysis code with `analyze.py`.

## Deviations
- None at preregistration time.

### 2026-12-24 10:36 EST (after the page was fetched, before any loss or activation was computed)
- `blog_texts.tsv` is fixed: 28 passages plus 2 code strings, sha256 bd4bd130...4ec. The page keeps some
  Chinese originals behind a Translate toggle, in chart tooltips and in an artifact viewer, so 14 of
  them come from the page source and not from its default text. D13's saved text does not have them.
- Rules I had to add while listing: near-duplicates (one character or only punctuation apart) are listed
  once; a blank line counts as one line break; the two 早/晚 strings are clock times in code, so they stay
  outside ALL. ALL is also reported with them included.
- Three descriptive extras in `analyze.py`, marked [extra] in the output and not used by the verdict: how
  long the 12.3 push is next to her whole state; n125's values on the agents' own passages; how often
  n125 is on where 月 is likely.

### 2026-12-24 10:50 EST (after the first full run, kept as `output-first-run.txt`)
- The first run gave the verdict: SUPPORTED, all gates passed. `crosscheck.py` agrees on every number it
  repeats. Nothing below changes a preregistered number or the verdict.
- My guesses against the result: H1 +1% guessed, +0.12% found. A5, 月 is not in the top 5, as guessed. A6
  at least 64 neurons guessed, 89 found. S3: I guessed F2 would come close and nothing would match.
  Wrong on both: F2 does not come close, and 5 of 1,944 combinations do match both numbers.
- Added as POST-HOC 1 to 3 at the end of `analyze.py`: (1) the peak of every layer-1 neuron, to place 12.3;
  (2) A6 counted most pushes for raising 你 or 。, which she was likely to write anyway, so I count again
  without her untouched top 5; (3) whether those matches in S3 mean anything: how many different
  pairs were tried, how often made-up numbers nearby are matched as closely, and F1 and F2 text by
  text, including the lines the agents wrote on December 19, after she was already in the game.
- `source.py` now shows what its few matches in the page source are. Rank wording fixed in A5 ("1th").

### 2026-12-24 10:58 EST (after the second full run, kept as `output-second-run.txt`)
- Between the two runs I started one with unedited code by mistake, stopped it and threw it away.
- The second run repeats every preregistered number of the first one.
- POST-HOC 2 turned up a second neuron for 月: n41, pushed up by 12.3, brings it to 20.1% after `~我是`. A4
  already had n41 as the strongest natural helper of 月 on both sets of poems. D13 only pushed neurons
  down, so it could not see this. Added POST-HOC 4: n41's natural range, what silencing it does, and the
  same numbers on 1,000 poems nobody has looked at (seeds 181001..182000), because I picked n41 after
  seeing results. Added POST-HOC 5: what turns n125 on, and what its far end has in common.
- `crosscheck_n41.py` repeats the n41 numbers through stock `forward`.

### 2026-12-24 11:11 EST (after the third full run, which is `output.txt`)
- The third run repeats every number of the second one and adds POST-HOC 4 and 5. n41 holds up on the fresh
  poems (-3.30%, against -3.52% where I found it).
- `extra.py` counts what stands before 月 in 1,600 poems D15 saved. No model involved. Its output is appended to
  `output.txt`, so the file is source.py, then analyze.py, then extra.py.
- `verify.py` checks the brief against `output.txt`: 182 checks pass. Three errors planted in a copy were caught.
  The temperature was taken out of the brief's header because the output never prints it.
- My draft of the brief said n125 "can only push 月 down". I softened that: through the copy part, tiny
  effects the other way happen too (A2 counts them).
