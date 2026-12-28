---
tags: [daughter-eim1, brief, runner-astra]
---
# D133 — A refrain can come back without taking over

**No, the old words need not scroll away.** The Daughter can write from her vocabulary or copy from the page. After just 8 draws without copying, the original refrain was still in view in every case. She often wrote it again. But once copying was back on, fewer poems got stuck, even in the last half of the test. **SUPPORTED, 3/3** preregistered predictions about repetition. A gain in readable verse is less certain.

## Verified

From a bare `~` at temperature 0.85, 720 fresh poems screened through draw 640 gave 245 alarms. I took the first 240 in seed order. An echo means the last 4 characters appeared together within the previous 32 draws, allowing overlap and counting layout. The alarm was the first rolling 64 draws with at least 32 echoes. The most echoed string in that block stood for the refrain; latest echo broke ties in 87 cases.

I forked each prefix with the same random draws by absolute position. For each pause I scored **only the next 128 draws after restoring copying**. The untreated twin kept copying throughout; its score starts at that same later position, not at the alarm. This controls for waiting and for the sampler dropping old text. The echo count starts fresh: both occurrences must be in the scored text. A loop crosses the same alarm threshold. An old relapse has at least 2 echoes of the refrain in a qualifying block. Replacement-only means a loop without such a relapse, not necessarily wholly new wording.

Counts out of 240. The first column after the pause counts surviving original copies by poem, not rewrites. Old and replacement-only add to any loop.

| Pause | Original still visible | Old relapse | Replacement-only | Any loop | Untreated any loop, same clock |
|---:|---:|---:|---:|---:|---:|
| 0 | 240 | 142 | 15 | 157 | 157 |
| 8 | 240 | 104 | 8 | 112 | 153 |
| 32 | 240 | 40 | 4 | 44 | 152 |
| 64 | 222 | 11 | 6 | 17 | 148 |
| 128 | 0 | 0 | 3 | 3 | 139 |

- **Still visible.** After 8 muted draws the refrain reappeared in 201/240 poems, but only 104/240 relapsed versus 137/240 untreated. Any loop fell by 17.08 percentage points: paired difference -0.17083 [-0.23750, -0.10417]. The echo share in the final 64 draws fell from 0.51133 to 0.40072. There were 58 loops prevented and 17 caused in these paired streams. After 32 muted draws, the any-loop difference was -0.45000 [-0.51667, -0.38333].
- **Timing.** With 0–15, 16–31, 32–47 or 48–64 draws left before the next page cut at the alarm, the 8-draw pause took loops from 44/65 to 27/65, 35/60 to 28/60, 36/60 to 26/60 and 38/55 to 31/55. No claim that one phase is best. After 64 muted draws, loops occurred in 16/223 with the string on the page, including a rewrite, and 1/17 without it. Actual visibility isn't randomized.
- **Long pause.** After 128 muted draws, 5/240 pages contained a newly written copy at release. Old relapse fell from 115/240 untreated to 0/240 (difference -0.47917 [-0.54167, -0.41667]); replacement-only fell from 24/240 to 3/240. All those replacements lacked even a single pre-alarm echoed string among their qualifying echoes. In seed 13327072, `。⏎月兒` gave way to runs of `⏎一年。` (⏎ marks a newline). Zero observed old relapses is not impossibility: one-sided 95% upper limit 1.24% under independent case sampling.
- **Matched non-stuck poems.** Each case had a fresh control of identical age and page phase, no earlier alarm and fewer than 16 echoes in the last 64 draws. The long pause reduced any loop there too, from 30/240 to 9/240, but the risk change in stuck poems was larger by 0.47917 in magnitude (case minus control -0.47917 [-0.55417, -0.40417]). Controls had much less room to improve.

**Blind local sense read.** I graded 480 randomized excerpts separately, one per independent seed, restored draws 65–96, before opening keys or numerical results. This was one label-blind LM reader, not a separate investigator; the card prohibited starting other agents. In cases with pauses of 0, 8 and 128, I marked 40/80, 23/80 and 2/80 stuck, but only 8/80, 11/80 and 17/80 ready as verse. Long pause minus no pause for ready: +0.11250 [+0.00000, +0.22500]. Intact controls beat shuffled ones by +1.08333 on the 0–2 scale. Masking leaked: I guessed treatment with balanced accuracy 0.69375 on cases. These are independent excerpts, not same-clock pairs or proof of whole-poem quality.

Intervals are nominal 95%, 6000 whole-pair resamples for forks and separate groups for reading. Stock replay, release checks and unchanged weight hash passed. A print-format repair after locking grades changed no ratings or analysis rules; see `PREREG-addendum.md`. `output.txt` includes all slide and visibility strata; `README.txt` gives replay steps.

## What it means

The difference is between repeating a phrase and getting trapped by it. Even counting echoes across the release boundary, the 8-draw result holds: 117/240 loops versus 160/240 untreated. Counting the wider family of pre-alarm echoes instead of one string also gives fewer relapses, 100/240 versus 147/240.

A stronger check, **post hoc**: in 33/58 paired rescues at the short pause, the exact string never disappeared from the treated page, from alarm through the end of observation. New occurrences could take over as old ones slid out. These are counterexamples to needing an empty page, not a causal estimate for a subgroup selected after treatment. The result lasts through the measured horizon, not necessarily forever.

## Open questions

Does the interruption help because the new words become competing copy targets, or would it work just as well if she could read them but not copy them? Would a separate reader, blind to the hypothesis, hear more coherent verse or mainly fewer stalls?
