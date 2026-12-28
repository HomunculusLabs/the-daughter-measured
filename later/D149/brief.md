---
tags: [daughter-eim1, brief, runner-astra]
---
# D149 — She copies 嗎, and reading it matters less

## Verified

**Copy target: supported. Reading effect: detectable, but its size is undecided at the one-point threshold.** With the same full stop after either particle, the next line ended in 嗎 more often after 嗎 than after 呀: 10.628% vs 2.930%. Most of that increase followed what the copier could return, not what the model read. Reading 嗎 still made a difference with copying switched off.

The model mixes the probability of writing a character from its vocabulary with the probability of copying it from positions on the page. We varied what the model read at the particle position and, independently, which character that position contributed to the copy distribution. Nothing else in the prompt changed. For example, one stem ended in 你來了. With 嗎 on the page, changing only the return value turned `你唱了嗎。` into `你唱了呀。` The repeated 了 is a clue to where the copier looked. The example depends on the shared random draws; the test compares rates.

| Read | Return if copied | Next line ends in 嗎 | Ends in 呢 or 誰 |
|---|---|---:|---:|
| 嗎 | 嗎 | 10.628% | 1.074% |
| 嗎 | 呀 | 3.784% | 1.034% |
| 呀 | 嗎 | 9.090% | 0.675% |
| 呀 | 呀 | 2.930% | 0.651% |

**Separate the routes.** Change 呀 to 嗎 on one side at a time, averaging over both settings of the other side. The return and reading effects add to the ordinary change before rounding. Turning copying off throughout the continuation is a separate control, not another term to add. Changes below are percentage points, with approximate simultaneous 95% intervals across the eight registered contrasts.

| Change | Next 嗎 ending | Next 呢 or 誰 ending |
|---|---:|---:|
| Return value | +6.502 [+5.965, +7.040] | +0.033 [-0.026, +0.092] |
| Reading | +1.196 [+0.787, +1.606] | +0.391 [+0.210, +0.571] |
| Reading, pointer off | +1.343 [+0.928, +1.758] | +0.301 [+0.106, +0.496] |

- The 嗎 increase was +7.699 points overall. Changing what she read added +1.538 when the copier returned 嗎 but +0.854 when it returned 呀. Blocking just that position left a reading effect of +0.952. Both the averaged reading and pointer-off intervals exclude zero but cross the preregistered one-point threshold. Neither establishes a change above that threshold.
- For 呢/誰 the positive reading changes were smaller than a point. The return effect was tiny in this sample, but only 16 prefixes had a nonzero paired contrast, short of the 20 needed to certify equivalence. Neither of these endings could be copied directly from the edited slot.

**Which character calls the copier back?** We also let the position return 嗎 only when the current character matched the one immediately before the original particle, or only when it differed. It returned 呀 otherwise. Averaging both switch orders, matches contributed +3.396 points and nonmatches +3.107. Matches were just 5.100% of prediction steps in the ordinary arms but carried 50.214% of the position’s raw copy probability mass.

The pointer builds part of each position’s lookup key from the preceding character’s state. Cutting just that part at the particle position reduced the return effect from +6.502 to +0.614 percentage points, leaving 9.45% of the effect. In a separate forced test, the replacement state came from the nearest earlier different Han character on the same page. With the original cue appended after the full stop, the slot’s raw copy probability fell from 0.112219 to 0.014085 after replacement; with the replacement cue appended, it rose from 0.005689 to 0.102607. The difference of the original-minus-replacement changes was +0.195052 on 4096 pages. For comparison, it was -0.002864 on the 4054 pages with two further distinct characters available as queries. Those queries came from the same page; neither matched either cue.

The key cut passed its test: half the original return effect minus the remaining effect was +2.637 [+2.361, +2.913]. But exact matches accounted for 52.22% of the return effect, **not a demonstrated majority**. Their margin over half was +0.144 [-0.132, +0.421] points. The joint prediction that literal repeats dominate therefore missed.

**Scope and checks.** From fresh bare `~` generations at temperature 0.85, the run took 4096 distinct prefixes, one per selected stream. In 2048 the current unfinished line contained 你 or 妳 without 我; in 2048 it contained none of 你妳我汝君. “Addressed” and “unaddressed” below refer only to those character tests. No earlier 嗎呀呢誰？ was allowed. Both particles had sampler probability at least 0.002, within a factor of 20, and 。 had probability at least 0.01 after either. This checks support, not idiomaticity. The groups were weighted equally.

Each prefix had 3 paired free continuations per condition, 12288 per arm. Score the first complete nonempty line within 16 draws, ignoring spaces, ending at 。？，！, newline or `~`. Repeats count; incomplete lines miss. Average draws within prefix before estimating uncertainty. The checks below are descriptive.

- Addressed vs unaddressed: return effects on 嗎 were +6.681 vs +6.323; reading effects +0.887 vs +1.506. The exact-match margins over half the return effect had opposite signs: -0.098 vs +0.387 points. The registered decision is pooled.
- With ？ held fixed instead on 3309 supported prefixes, pooled return and reading effects were +7.180 and +1.331. In the tighter particle-overlap subset with 。 they were +7.273 and +1.454.
- The groups differ in wording: 1437 addressed stems ended in 你/妳. A supplement using the same mix of 9 shared final characters gave return effects +9.979 vs +5.819 on 502 addressed and 1140 unaddressed pages. This subset does not isolate the effect of being addressed.
- The original stock full-page replay matched 1263 checked draws for 。 and 470 for ？. A separate text parser reproduced all main counts and interval checks. The first report stopped on a formatting error; the same saved primary continuations were rechecked and reused. No tests changed. Weight hashes matched before and after. The original run’s scripts, in order, are `analyze.py`, `supplement.py`, then `endings.py`, under the campaign wrapper.

## What it means

The copier explains most of the change in **rates** (84.46% by a post hoc ratio), not necessarily that share of individual 嗎 tokens. The smaller reading effect reaches other question endings too. That is evidence of context sensitivity, not proof of understanding a question or a reply.

Using the preceding character’s state is not the same as requiring that character to repeat. In a post hoc split by the words actually written, the return effect on 嗎 endings with a *different* preceding token fell from +3.158 to +0.578 points when the shifted part of the key was cut. This counts visible endings, not the steps on which the copier acted. The cut can also change how much gets copied at all.

## Open questions

Which nonmatches does the preceding state favor? Is the model matching similar contexts, or does almost any preceding state raise that position’s copy score?

Why does the reading effect on the next line’s ？ rate reverse sign? With copying on, the average of the reading contrasts at each fixed return label was -1.412 points; with copying off the contrast was +1.782. One possibility is a second lookup: after writing 嗎 again, the model can copy the 。 that followed it.

## Verification

- **Units in the index.** The residual after the key cut is +0.614 percentage points. The fraction remaining is 9.45%. The original brief used points correctly; the index wording could be read as a fraction.
- **Fixed labels vs their average.** The question-mark follow-up and its research card now identify -1.412 as the average across the two fixed-label comparisons, not the result at a single setting. The verifier’s separate simple contrasts are in `20261227-burn-D149-v/output.txt` under “Punctuation”.
- **Control and scope.** The sham queries were different characters from the same page, not established to be unrelated. Specified the eligible subset, made the character-based group labels explicit and included the opposite signs of the group match margins.
- **No numerical or registered verdict changes.** The verifier used separate stock-forward replay and text-analysis code to validate every saved prefix, continuation draw, family interval and diagnostic, including the off and cut controls. The original JSONL data and poem need no edits. Original receipts: `20261227-burn-D149/output.txt`. Verification: `20261227-burn-D149-v/replay.py`, `audit.py` and `output.txt`.
