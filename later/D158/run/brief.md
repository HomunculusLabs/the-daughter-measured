---
tags: [daughter-eim1, brief, runner-astra]
---
# D158 — More second clauses, fewer mentions of a person

PARTIAL, 2/3 predictions. After an image opening, the model was more likely to start a second clause and less likely to put 我, 你, 妳 or 君 anywhere in it. The extra starts almost exactly offset a lower chance of a person at the next opening. Count from the original stanza start and the shortfall shows up later, not on that first word.

## Verified

The premise checks out. I recounted the interrupted D47-repl.cut1 draft’s stock poems, not the later redo. It kept only stanzas with two complete clauses and no person marker in the first. In the 4002 poems with both opening types, second-clause rates were 39.35% after an image versus 44.01% otherwise (risk ratio 0.8941; 0.9032 excluding initial stanzas). Each poem had the same weight on both sides: image starts times other starts divided by total eligible starts. The archive hash matched and 4/4 stock spot replays agreed. That comparison alone cannot tell what changing an opening does.

I generated 4096 fresh poems at temperature 0.85, then branched at every stanza mark `~`, including the bare prompt. At each of 19069 starts I drew the first character from the model restricted to D47’s 51 images (such as 月 or 風), or to the 321 other non-person word characters. The branches shared subsequent random draws by clause phase. A word here is one character; 。 ， ？ ！, newline or `~` end a clause; spaces and empty pieces don’t count. A hit means at least one of the four markers, not necessarily a new person.

Image versus other, in that order. Differences are percentage points. The three registered comparisons use 98.333% intervals, adjusted for the family, from 2000 paired resamples of whole source poems. Other intervals below are descriptive 95% intervals.

| Question | Image | Other | Difference [interval] |
|---|---:|---:|---:|
| Any second-clause hit within 40 characters, all starts | 33.903% | 36.032% | -2.129 [-2.923, -1.307] |
| Model probability at the first word of a naturally reached second clause | 29.075% | 30.404% | -1.329 [-1.563, -1.108] |
| Same probability after forcing four person-free words and 。 | 33.303% | 32.959% | +0.345 [+0.159, +0.523] |

The last prediction reversed. Both opening probabilities average the model’s chance of a person given a word next. In free writing, the histories that reached that word can differ between arms. The forced probe gives everyone that opportunity: sample three more non-person words after the assigned opening, insert 。 and require a word. The intervening words can differ.

Where the hits went:

- Reach. A second clause started in 80.418% versus 76.396%. The stanza ended before it in 3726 versus 4480 trials. The cap, including the assigned opener, caught 8 versus 21 before the second and 7 versus 15 inside it; 1 versus 3 of the latter already had a hit. Even giving all unresolved outcomes to one side or the other bounds the sample difference at [-2.302, -2.056] points. Excluding the bare prompts, the all-start difference was -2.311 [-3.031, -1.571].
- Opening versus later. Among reached clauses, the first word actually drawn was a marker 28.203% versus 29.592% of the time. Per original start, the first word supplied 4325 versus 4311 hits, a difference of +0.073 [-0.369, +0.498] points. First hits later supplied 2140 versus 2560, or -2.203 [-2.802, -1.615] points.
- Later words. After one person-free word, the very next decision produced a person 9.591% versus 12.548% of the time and a stop 11.526% versus 12.070%. After two, stops jumped to 43.074% versus 35.666%. Pooling all decisions after the first word while still person-free, the person rate was 7.584% versus 9.597% and the stop rate 31.413% versus 28.811%. Counting only actual further words, the person rates were 11.061% versus 13.490%. Reached clauses averaged 3.194 versus 3.310 words.
- Selection. A marker already appeared in the first clause in 6.901% versus 24.133% of trials. Keeping only complete second clauses enlarged the hit gap to -5.022 points; also excluding first-clause markers shrank it to -2.491. The latter filter retained 75.452% versus 59.463% of all trials. Recutting at the original poem’s end as well gave -2.619 points among those eligible. These filters change the comparison, but neither is necessary for a deficit.

Equal opportunities. The small forced-opening advantage was concentrated at bare prompts (+1.779 points); at the 14973 internal starts the difference was -0.048 [-0.190, +0.094]. Putting 。 immediately after the opening instead gave -1.787 points overall. With the four-word first clause and four guaranteed word slots in the second, the estimated chance of a marker by the fourth slot was 52.680% versus 55.505%, difference -2.825 [-3.181, -2.476]. I estimated the chance of no marker by multiplying its conditional probabilities along sampled marker-free continuations and averaging. Stopping cannot explain this last contrast.

Placebo. At each prefix I paired non-image, non-person characters by adjacent opening-probability rank and randomly put one of each pair in each pool, randomizing the leftover. Their average pool masses were 26.918% and 26.975%. None of the placebo differences excluded zero: -0.467, -0.049 and -0.095 points in table order. Subtracting the placebo preserved all three directions with adjusted intervals excluding zero.

Checks. Stock generation matched 5/5 fresh spot seeds. A separate parser recounted all 76276 branches. Direct stock scoring and replay of shared draws passed on 123 prefixes. Weights and preregistration hashes were unchanged. No design deviations; a pre-generation logging fix is documented in RUNLOG.md. `output.txt` has the full ledger, hazards by word position and prompt/internal breakdown; `analyze.py` runs the study and `check.py` adds the replay checks.

## What it means

Shorter clauses cost some chances, but the extra second clauses more than made up for those chances. For a descriptive accounting, I swapped the two arms’ observed rates one at a time and averaged all 24 orders. Through six words, reaching the clause contributed +1.789 points and continuing it -0.829. Choosing a person at the opening contributed -0.850 and choosing one on a later word -2.150. First hits beyond six contributed -0.089. These are bookkeeping terms, not separate causal pathways: the sets of histories still at risk can differ.

The experiment changes which set supplies the opening character. It does not isolate imagery from grammar or common phrases: 月 led the image draws and 愛 led the controls. The natural next-opening deficit is real on the pages that reached it, but it is not a general rule after a fixed boundary. The more consistent result is fewer person markers later, even when stops are forbidden.

## Open questions

Does the first word of the second clause explain the later deficit? An opening that makes a verb like 愛 less likely there could reduce the next 你 without any lingering effect once that verb is fixed. Crossing the same second-clause opener onto both histories would distinguish that possibility from a lasting difference in what comes after it.
