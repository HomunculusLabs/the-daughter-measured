# PREREG — D31: own-moments output census

Run: 20261224-wave4-D31 (wave-4 worker). Written 2026-12-24 12:01 EST, before a single fresh poem was
written and before analyze.py existed.
Queue item: D31 (D21 lead). "D21 post-hoc found 60/187 broad readers (32.1%) push narrowly at their own
high-activation moments vs 9.4% control. Preregister the same census on fresh seeds with the random control up
front; fold in D18's n41 (moves 月 most, -3.52% silenced) and D21's n87 (。 63% of its push)."

What I had seen or run when I wrote this:
- the filed briefs and run dirs of D02, D16, D18, D21;
- D21's stored sweeps, opened once more (`read_d21.py`: its cards for n41, n87, n43, n125, and which neurons add
  most 月). No model run;
- a timing probe on the throwaway seeds 9001..9048 (`probe.py`, `kernel.py`). It prints seconds, and that a
  neuron put back at its own strength gives the untouched model. No neuron's effect was printed.

## Question
In the places where a neuron really fires, does its push go to a few characters? D21 says yes for a third of her
broad readers, but it added the control after seeing that number. Does it hold on poems no run has looked at,
against stand-ins fixed here?

## Definitions (D21's rules; everything that could be tuned is frozen here)
- **Own moments** of a neuron: positions where its activation is above 0.10 x its maximum. The maximum is the one
  on D02's 240 poems (seeds 101..340), read from D21's sweep.pt, not recomputed on the fresh poems.
- **Push**: her odds for the next character (temperature 0.85, copying included, ＊ masked) with the neuron as it
  is, minus the same with that neuron off at that one position. Averaged over its own moments. Added mass M = sum
  of the positive part, S1 = share of M on the top character, W90 = fewest characters that hold 90% of M.
- **Narrow**: S1 >= 0.50 (single) or W90 <= 10 (few). Inert if M < 0.001. Otherwise broad.
- **Broad readers**: the 187 neurons D02 classed "broad" on its 240 poems. Same list as D21, not re-derived.
- **Stand-ins (the control)**: per neuron 20 random directions, Gaussian, scaled to the length of the neuron's own
  write vector, fired in the neuron's own moments exactly as hard as the neuron fires there, against the same
  "off". Same rules, same classes. Generator seed 31000001, drawn once, the same 20 in both sets. (D21 used 4, with other draws.)

## Fresh poems
Seeds 3100001..3100480 (no run has used them), prompt `~`, 80 characters, temperature 0.85, stock generate().
Set A = the first 240, set B = the last 240, each the size of D21's corpus. "Pooled" = all 480.

## Prediction and bars (the only things that decide the verdict)
- **P1, the share.** At least 25% of the 187 broad readers are narrow in their own moments. Expected: 32%
  (60 of 187; D21 had 32.1% on 240 poems and 30.5% on 24). I expect the pooled number between 28% and 36%.
- **P2, against the control.** Their share is above the stand-ins' by more than luck and by a margin that matters:
  within-neuron permutation test (own direction against its 20 stand-ins, 10,000 permutations, one-sided) p < 0.01,
  AND the 95% interval of the difference (bootstrap over neurons, 10,000) lies wholly above +10 points. Expected:
  stand-ins 9%, difference +23 points, interval about +16 to +29.
- **SUPPORTED**: P1 and P2 hold in set A and in set B, each on its own. **PARTIALLY SUPPORTED**: both hold pooled
  but not in each set, or only one of them holds pooled. **REFUTED**: neither holds pooled.

How hard a test this is: not very. The neurons are the same ones, so only the poems and the stand-ins are new, and
24 other poems already gave D21 30.5%. It can catch luck in D21's poems, luck in its 4 draws and a bug in its
after-the-fact control. It says nothing about why. Hence the next part, where I can be wrong.

## Secondary A — which part of it is the neuron's own? (no weight in the verdict)
Secondary numbers are on the pooled 480 poems unless they say otherwise. Two more controls, fixed here, for the same 187.
- **Another neuron's direction** in this neuron's moments: 8 per neuron, from the same layer, scaled to this
  neuron's length and fired as hard as it fires. Assigned by 8 cyclic shifts, so every neuron lends 8 times.
- **Random places**: as many positions as the neuron has own moments, drawn from the same set without
  replacement, its own strengths shuffled over them. Its own direction, and the first 4 of its stand-ins.

| share narrow, my guess | in its own moments | at random places |
|---|---|---|
| its own direction | 32% | 8% |
| another neuron's direction | 18% | not run |
| a random direction | 9% | 1% |

Readings, fixed now:
- Own direction above borrowed ones by >= 10 points with p < 0.01 (same permutation test): a neuron's push fits the
  places where it fires. Above, p < 0.01, but by less: a small fit. Otherwise: her write directions are narrow in
  such places whoever fires, and "in their own moments" says nothing about the match between reading and writing.
- D21 wrote "it is the places that make the difference". That holds up if the own direction loses >= 10 points when
  its places are drawn at random.

## Secondary B — the two named neurons (own pass lines, no weight in the verdict)
- **n41 of layer 1.** (1) Silenced everywhere, as in D18 (raw odds, temperature 1), it lowers her average chance of
  月 by 2.5% to 4.5% of its value (D18: -3.52%, -3.11%, -3.30%), and no other layer-1 neuron moves that chance
  more, up or down. (2) It is a neuron for years and months, not for the moon: in its own moments it is broad, and its
  top three characters are 月, 年 and 歲 in some order (D21: 月 20%, 年 19%, 歲 15%). (3) It adds more 月 in its own
  moments than any other layer-1 neuron, but L0 n40 adds more than it does (D21's stored sweep: 11.3 against 8.3
  expected 月 per 240 poems).
- **n87 of layer 1.** (1) Fired at every position at D21's strength (0.5351), 。 gets at least 50% of its push, and I
  expect 60% to 66% (D21: 63%). (2) In its own moments it is single on 。 (D21: 68%). (3) D21 asked why a neuron that
  fires as a line opens should push her to end it. Table by the number of characters since the last break (。 ~ ， ？
  ！ line break, space): how often it fires there, the odds of 。 with and without it, where the 。 it adds
  lands. Guess: at least half of it lands on the first two characters of a line.

## Secondary C — the same neurons again?
- At least 90% of the 256 neurons keep D21's narrow-or-not in own moments (its 24 against its 240 poems: 95.3%), and at
  least 48 of its 60 narrow broad readers are narrow again (guess 54).
- D21's four word finishers settle on the same character again: n99 字, n117 見, n51 見, n57 裏.
- Narrow on something that is not punctuation or line structure, all 256: D21 had 10.5% against 2.1%. Pass: at least
  5 points above the stand-ins with p < 0.01.
- How many broad readers have a higher S1 than all 20 of their stand-ins? Luck gives 1 in 21.

## Secondary D — robustness and mechanism (reported whatever they say)
- D1 the firing rule with each neuron's maximum on the 480 fresh poems. D2 the broad readers re-derived on the fresh
  poems with D02's rule. D3 only the strongest quarter of each neuron's own moments. D4 cut-offs: S1 0.33, 0.50, 0.67;
  W90 5, 10, 20. D5 luck of the poems: 48 blocks of 10 poems, 2,000 resamples, for her share.
- D6 single moments: at one position, what share of a push goes to its top character, on average? If hers and the
  stand-ins agree there (my guess, within 3 points), the difference lies in hers going to the same character time after time.

## Checks (a failure stops the run)
1. Weights sha256 before and after. 2. D21's 60/187, 57/187 and 9.4% come back from its stored sweeps. 3. My kernel
against D21's stored own-moments sweep, on its own 240 poems: 16 neurons (n41 and n87 among them), own direction and
its 4 stand-ins, < 1e-12. 4. My kernel against a plain forward with one changed activation, 24 random cases on fresh
poems for each kind of push, < 1e-9. 5. At every own moment, the neuron put back at its own strength gives the untouched model,
< 1e-9. 6. My port of D02's rule returns its class for 256/256 neurons on seeds 101..340. 7. D18's -3.11% for n41 comes back
on seeds 101..340. 8. No fresh poem equals another or one of D21's.
`crosscheck.py` recounts a few neurons with separate code. `verify.py` looks up every number of the brief.

CPU, float64, 1 thread, one process, nice 15, about 25 minutes. If the box is too slow, set B is dropped to its first
120 poems and that is logged here; nothing else changes. Weights read-only. "No structure" is a valid outcome.
analyze.py prints a sha256 of everything above the next line, so a silent edit would show.

## Deviations
- None at preregistration time. Later ones get a dated entry here, never a silent edit.
- 2026-12-24 12:08 EST, before the full run. Smoke test of the whole script on 48 throwaway poems (seeds 9001..9048,
  `--smoke`): one crash (a block index), then it runs to the end in 3 minutes. I read its report to check the layout, so
  I have seen what these rules say on 48 poems that are not part of the run. Nothing above this section changed. Two
  printed lines added, both without weight: Secondary A also splits own against borrowed for the pushes that are
  narrow on punctuation or line structure, and prints how much probability each kind of push adds. The set is
  written to poems.tsv.
- 2026-12-24 12:45 EST, after the full run (12:08 to 12:37, 29 minutes; its output is kept as output-run1.txt). One
  block added at the end of the report, labelled POST-HOC. It reads the same sweep, comes after the verdict and has no
  effect on it: the gap to the random directions split into two parts; the word writers listed by character; the neurons too
  close to call; n41's push on 月 against its stand-ins; n87's effect as a factor; how often random and borrowed directions
  are narrow on punctuation or on a word in the places of the neurons that are; and a stricter count of the word writers (one
  word gets at least half). The report was printed again from sweep.pt, and verify.py checks that every line above that block is
  the one of the first run.
- Same entry, a detail the plan left open: in B-n41 (3) and the table of B-n87, "adds" means the change in her odds summed
  over own moments, one position at a time. D18's silencing in B-n41 (1) switches the neuron off at all positions at once.
- Same entry, compute: about 41 minutes on one thread, smoke test and crosscheck.py included, on a busy box (load 40 to 90).
