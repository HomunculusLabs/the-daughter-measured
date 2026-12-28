---
tags: [daughter-eim1, brief, runner-astra]
---
# D155 — Can a distance-only copier sustain its own long stanzas?

## Verified

**Only partly.** Give the copier a long stanza already written by the stock model, and it can usually keep the stanza open for another character. Let it write the whole poem by distance alone, and it loses most of the stock advantage over not copying, both in keeping the first stanza open and in reaching late full stops. It almost never sustains a chain of line breaks. The copy budget shrinks, but the registered test for a large enough drop is inconclusive.

### What changed

After a character like `。`, the stock pointer often copies what came **after** an earlier `。`. We changed where it points, not how much probability it gets on a given page. Each writer recomputed the original raw copy share on its **own** text at every step. Distance mode spread that share over visible positions by `softmax(position.2)`, including the prompt and current character. The pointer still used content to determine the share. P did this only when standing on `。`; D did it everywhere. S was stock; O turned copying off.

Each writer started from `~` and drew 80 more characters. The 4096 fresh seeds were paired across writers; `＊` was masked and temperature 0.85 applied after combining copies and vocabulary by character. Brackets are marginal 95% intervals from 2000 paired resamples of whole seeds, not independent draws of punctuation.

### What the writers actually reached

Survival means no new stanza mark `~` through the stated draw, however a break might have arisen. A late full stop is `。` at depth 41–79 since the latest `~`, with a next draw available. Exposure counts them across **all** stanzas per poem, including poems with none.

| Writer | Survive 40 | Survive 80 | Any late 。 | Late 。 per poem | Line-break run |
|---|---:|---:|---:|---:|---:|
| S stock | 17.19% | 9.16% | 36.89% | 1.4158 | 13.53% |
| P distance after 。 | 12.06% | 3.20% | 29.27% | 0.9688 | 0.37% |
| D distance everywhere | 10.82% | 2.20% | 27.56% | 0.8350 | 0.27% |
| O off | 7.54% | 0.85% | 18.46% | 0.4343 | 0.66% |

A run means at least 3 successive full stops in the same stanza each led immediately to a newline, with text allowed between them. Counts in table order: 554, 15, 11, 27. These are not strings of blank lines. Requiring a Han character between successive successes still gave 554, 15, 10, 26.

The registered bar was halfway from off to stock, **not** half of stock's raw value. D kept 0.3392 [0.2358, 0.4418] of the advantage in survival through 40 and 0.4082 [0.3486, 0.4706] in exposure. Both are below half; both still beat off. P's corresponding fractions were 0.4684 [0.3819, 0.5531] and 0.5445 [0.4826, 0.6061]. Neither settles my prediction that P would retain a majority. Both distance writers lost a majority of the line-break advantage.

The problem was reaching late text, not a shortage of punctuation there. S had 8.1743 late positions per poem and D had 4.2964; full stops were actually **denser** at those positions under D (0.1943 vs 0.1732). Breaks away from `。` mattered too: by draw 40 the first stanza had ended after some other character in 14.53% of D poems vs 9.47% of S and 9.45% of P. For P the extra first endings came mainly after the first stanza's later full stops: P minus S was 0.0471 [0.0364, 0.0579] of all poems there.

### How the next budget changed

S and P wrote identical prefixes through the first `。`. For the 4087 pairs with that stop by query 63, both had mean raw copy share 0.0753 there. Over the next 16 steps it averaged 0.1519 for S and 0.1441 for P, difference P minus S -0.0078 [-0.0091, -0.0066]. At the same clock times D averaged 0.1349; D could already have written different prefixes.

| Writer | All queries at absolute positions 41–79 | At late 。 only | Sum at late 。 per poem |
|---|---:|---:|---:|
| S | 0.3370 | 0.5930 | 0.8396 |
| P | 0.3021 | 0.4060 | 0.3933 |
| D | 0.2705 | 0.3925 | 0.3277 |
| O, would-be only | 0.2595 | 0.3989 | 0.1733 |

O actually spent zero on copying. The first column uses a common clock including every poem; the second selects survivors. The last counts both how often a writer reached those stops and how much budget was available there. D's last column was just 0.3903 [0.3576, 0.4239] of stock. But the preregistered budget test used the **first** column. P retained 0.8966 [0.8878, 0.9053] of stock, D 0.8028 [0.7939, 0.8116]. D straddles the 0.80 cutoff. Joint exposure and budget collapse is therefore **unresolved for D, ruled out by this rule for P**.

### Reading the very same pages

First, the interrupted `20261225-burn-D27-repl.cut1` premise checked out. Recomputing from the weights at its 6953 late full stops gave distance retention of 0.925 [0.922, 0.928] of stock's reduction in next-`~` probability versus off. In 1810 edited pairs, putting `~` versus a newline after each earlier `。` in the stanza flipped stock's effect on closure from 29.91 to -34.77 percentage points relative to off. Distance did not flip: -2.78 and -32.82. This checks those claims, not the whole draft.

On the **new** poems, each row below holds the eligible prefixes fixed. Values are mean next-character probabilities, not sampled frequencies. P reads like D at these stops.

| Writer of late 。 | Reader S: `~` | Reader D: `~` | Reader O: `~` | Reader S: newline | Reader D: newline |
|---|---:|---:|---:|---:|---:|
| S | 0.1099 | 0.1244 | 0.3034 | 0.2655 | 0.0518 |
| P | 0.1801 | 0.1816 | 0.2838 | 0.0835 | 0.0230 |
| D | 0.1863 | 0.1886 | 0.2886 | 0.0822 | 0.0243 |
| O | 0.2010 | 0.2055 | 0.3086 | 0.0681 | 0.0195 |

On S pages, the conditional copy share aimed just after earlier `。` fell from 0.7786 to 0.1552, clearing the sensitivity check. Yet D retained 0.9253 [0.9219, 0.9288] of the same-page reduction in closure. Switching readers on S text raised closure by 0.0144; moving that distance reader to D text added another 0.0642. In the reverse order the page change was 0.0764 and the reader change 0.0023. Calculated before rounding. Different pages also select different surviving stanzas; this is not a causal split of the survival loss.

**Post hoc layout check.** At least one `。。` appeared in 4.32% of S poems, 62.43% of P and 56.05% of D. Counting only late full stops with a Han character since the previous `。` or `~` left P with 0.4415 [0.3851, 0.4941] and D with 0.3168 [0.2646, 0.3699] of stock's advantage over off. That stricter definition was prompted by the doubles; it does not replace P's inconclusive registered result.

Checks: weights and preregistration hashes unchanged. Independent score-space checks against the stock forward, including a muted pointer and distance redistribution, gave worst absolute error 2.720e-15; 20480 sampled tokens replayed exactly using the same random draws. Direct text counts matched the per-seed ledger. Reproduction order and post hoc note: `RUN.md`.

## What it means

At a late full stop, copying almost anything can compete with writing `~`. Much less can reproduce the newline that starts another line. Once the model has written different continuations, even giving it stock targeting back for the next draw does little to recover the old closure rate. Accurate targeting helps create the pages on which copying later has so much influence. The experiment does not isolate newlines as the cause, rate the poems' quality, or show what would happen beyond this prompt and horizon.

## Open questions

If we restore just the stock copy share aimed at newlines after `。`, do the later budgets and long stanzas return? Or would preventing the extra `。。` do as much without restoring the line-break chains?
