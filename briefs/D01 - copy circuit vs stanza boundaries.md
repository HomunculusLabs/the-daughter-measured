---
note_type: project-brief
project_id: daughter-eim1
brief_id: D01
date: 2026-12-23
run: runs/20261223-224632
tags: [project-brief, miso, daughter-eim1, copy-circuit]
---
# D01 — Copy circuit vs stanza boundaries

**Question (preregistered):** over ≥20 poems, does the total copy budget (probability
mass routed to the pointer/copy branch rather than the vocabulary branch) depend on
distance to the previous/next `~` stanza marker? Queue prediction: collapses just after
`~`, peaks mid-stanza.

## Verified (run 20261223-224632: 24 poems, seeds 1..24, temp 0.85, 1920 generation steps)
- Prereg verdict: **SUPPORTED** — with one honest caveat: the collapse half is clean; the
  "peak mid-stanza" half is really a monotone rise (no interior peak).
- Collapse: mean copy budget 0.113 at pos 0 (n=117) and 0.101 at pos 1 (n=116) — less
  than half the corpus mean 0.261.
- Rise: 0.179 (pos 2), 0.193 (pos 4), 0.229 (pos 5); max over pos 2..15 is 0.283 at
  pos 14 (ratio to pos 0: 2.49); pos 16+ mean 0.378 (n=683).
- Writing the `~` itself is NOT copy-suppressed: terminator steps mean 0.289 (n=93) vs
  non-terminator 0.259 (n=1827).
- Distance to the closing `~` barely matters: dte buckets 1-2 / 3-4 / 5-7 / 8-12 / 13+
  mean 0.205 / 0.228 / 0.235 / 0.196 / 0.204. 600 steps censored (no later `~` in poem).
- Stanza geometry: 93 internal `~` markers (3.9/poem); 92 complete stanzas, mean length
  13.3, median 10, max 65; 24 truncated end-stanzas.
- Overall mean copy budget 0.261 (evening-1 single-poem anchor: 0.35).
- Determinism: instrumented generation matched common.poem exactly for seeds 1-3.

## What it means
Right after a `~` she copies almost nothing — a fresh stanza is written, not recalled;
the copy branch ramps up only as material accumulates behind the pointer. The budget
tracks how much stanza is *behind* her, not how close the end is (flat dte profile). [D25
  qualification, 2026-12-24: at matched absolute position the rise keeps only 0.42 [0.38, 0.46] of
  its size, and most of what survives is recovery from the `~` itself — the budget tracks how much
  text is on the page, not the stanza behind her.]
The rise part is partly confounded with absolute position / window length (see open
questions); the post-`~` collapse is the robust finding. For option B (game scroll
couplets): stanza starts are already the low-repetition zone — if we want fresh lines,
`~` boundaries are doing that job for free.

## Open questions
- Confound: pos_in_stanza correlates with absolute position and window length (more copy
  targets available deeper in). Control by matching t or restricting to stanza-heavy
  poems. Feeds D09 (pointer offset preference vs position.2 bias-by-offset).
- The 16+ bucket (n=683) is dominated by run-on stanzas — poems that never close
  (e.g. seed 1's poem has no internal `~` at all); 600 censored steps come from the same
  place. Re-test on a stanza-heavy corpus?
- Why is the terminator's own budget elevated (0.289)? What is she copying *while*
  writing `~`? Peek at the top copy targets on terminator steps.
