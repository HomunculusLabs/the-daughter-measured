---
note_type: project-brief
project_id: daughter-eim1
brief_id: D25
date: 2026-12-24
run: runs/20261224-wave3-D25
tags: [project-brief, miso, daughter-eim1, copy-circuit]
---
# D25 — Copy-budget rise, re-tested

**Question (preregistered):** D01 saw the copy budget collapse right after a `~` and then climb, up
to 0.378 from position 16 on. The collapse is safe. Does the climb survive in poems that do close
their stanzas, compared at the same absolute position? And does the position cause it?

## Verified (run 20261224-wave3-D25: 2000 fresh poems, seeds 2500001..2502000, temp 0.85; 1265 are stanza-heavy)
Copy budget exactly as in D01: `cache["copy"][0, -1].sum()` at each generation step, the share of the
next-character probability that goes to the pointer. Position = characters since the last `~`. The
rise = budget at 16+ minus budget at 2-3; positions 0 and 1 are the collapse. Stanza-heavy = at least
3 `~` of her own in 80 characters. Brackets are 95% intervals.

- Prereg verdict: **PARTIALLY SUPPORTED**. The rise survives at less than half its size: +0.067
  [0.060, 0.075] out of +0.161, a share of 0.42 [0.38, 0.46]. The bar was 0.50. The other two
  conditions held: it climbs at every step, and it stays above 0 under both stricter controls (the
  last two rows).

| mean copy budget at position | 0 | 1 | 2-3 | 4-7 | 8-15 | 16+ | rise |
|---|---|---|---|---|---|---|---|
| D01, 24 poems | 0.113 | 0.101 | 0.178 | 0.213 | 0.237 | 0.378 | +0.200 |
| fresh poems, no controls | 0.104 | 0.122 | 0.182 | 0.217 | 0.255 | 0.343 | +0.161 |
| stanza-heavy only | 0.114 | 0.131 | 0.193 | 0.228 | 0.261 | 0.309 | +0.115 |
| **+ same absolute position** | **0.150** | **0.166** | **0.238** | **0.271** | **0.293** | **0.305** | **+0.067** |
| + stanzas that close within 40 characters | 0.149 | 0.165 | 0.237 | 0.270 | 0.290 | 0.300 | +0.063 |
| + equally many earlier copies of the current character | - | - | 0.245 | 0.268 | 0.283 | 0.288 | +0.043 |

- The shape changes too. Without controls the last step, 8-15 to 16+, is the biggest (+0.088). At the
  same absolute position it is the smallest (+0.012).
- D01's suspicion was right: 70.0% of its steps at 16+ sit in stanzas longer than 40 characters, at
  0.415 on average. The rest average 0.293.
- Absolute position does more than position in the stanza. At 2-3 the budget goes from 0.175 at steps
  17-32 to 0.295 at steps 65-80.
- Where the current character has no earlier copy on the page there is no rise at all: +0.002
  [-0.004, +0.007]. With at least one it is +0.075 [0.067, 0.083].
- What survives holds up: +0.071 within one poem, +0.072 for the same current character, +0.070 when
  the same stanzas supply both ends, +0.053 at the same place in the line.

**Cause.** Matching cannot settle this, because copying itself keeps stanzas open (D05). So in 1653
poems I forced it: after a 。 in a stanza at least 16 characters old, one version gets a `~` and its
twin goes on. Same past, same random numbers, no further `~` allowed in either.

| characters after the `~` | 0 | 1 | 2-3 | 4-7 | 8-15 | 16-31 |
|---|---|---|---|---|---|---|
| the stanza goes on | 0.220 | 0.217 | 0.237 | 0.265 | 0.293 | 0.339 |
| `~` put in | 0.093 | 0.113 | 0.184 | 0.232 | 0.279 | 0.328 |
| gap | 0.127 | 0.104 | 0.053 | 0.033 | 0.014 | 0.011 |

- The break itself causes most of what survives. At 2-3 its gap is 0.66 [0.56, 0.76] of the rise seen
  at the same steps in all fresh poems. The registered label is still **MIXED**: the bar for POSITION
  was 0.67.
- Against a third arm, where a line break goes in instead of the `~`, the gap is similar: +0.047
  [0.041, 0.053].

**Exploratory**, added after the verdict and logged in PREREG.md:
- **A registered side test misled me.** On the same text, turning the opening `~` into a line break
  flattens the curve, from +0.069 to +0.011. But at 2-3, 0.040 of the 0.064 she then copies more is that
  very line break. With the `~` simply taken out the rise is +0.037 [0.029, 0.045].
- What a `~` does comes in two halves. Reading the broken twin again without its `~` separates them. At
  2-3 the marker being in view makes 0.54 [0.47, 0.63] of the gap; what she writes after it makes the
  rest. The marker's half is gone from position 8 on. The other half lasts, 0.017 at 16-31: she writes
  fresher text. At 2-3 her current character already stands on the page in 0.509 of steps after a forced
  break, against 0.619 without one.
- The two together explain most of what survives. In stanzas she opened herself and closed within 40
  characters the rise is +0.065. Take the `~` out and hold earlier copies equal, and +0.012
  [0.006, 0.018] is left.
- Position 2-3 is always near the start of a line and 16+ is not. At the same place in the line the
  break accounts for 0.82 [0.70, 0.94] of the rise.
- D10's long poems carry the same confound. At steps 129-280, with equally many characters in view, the
  rise is +0.179, and +0.089 [0.069, 0.111] without stanzas longer than 40. In proportion that matches
  the short poems: 16+ is 1.26 times the budget at 2-3 there, and 1.21 to 1.31 times here.

Checks: D01's table comes back on its own 24 poems, 17 of 17 lines. A budget planted to depend on the
step alone gives a raw rise of +0.041 and a matched one of 0. Forced breaks behave like her own (0.184
against 0.191 at 2-3, same steps). `crosscheck.py` shares no code with the analysis. It confirms the
budget by a route that never reads `cache["copy"]` and reproduces the curves, the twins and the split.
One prompt, one temperature, her own poems only.

## What it means
D01's reading, that the budget tracks how much stanza is behind her, needs correcting. It tracks how
much text is on the page, and every `~` knocks it down for a while. What is left of the rise is mostly
that recovery: quick at first, nearly over by position 8. The steep end of D01's curve came from
stanzas that run on, late in the poem. Those copy heavily anyway, and copying is what keeps them open.

A `~` works in two ways, about equally strong at the start. While it is close behind her it holds
copying down, for the first few characters. It also makes her start on something fresher, so there is
less on the page to go back to, and that lasts longer.

For option B (scroll couplets): stanza starts are still where she copies least, but only for a few
characters. How long the poem already is matters more. To keep copying low, start a new poem instead
of letting one run on.

## Open questions
- Where does the marker's hold sit? The twins are a ready test for D16: silence L1 n87, or one
  attention head at a time, and see whether the marker's half of the gap goes away.
- The twins may not write `~`, so their last characters come from stanzas held open by force. How the
  gap closes when she may end a stanza is not measured.
- Does the effect of page length level off? At 2-3 the budget is 0.295 at steps 65-80 and 0.349 in D10's
  long poems.
