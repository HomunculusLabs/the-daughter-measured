---
tags: [daughter-eim1, brief, runner-astra]
---
# D115 — The dictionary wins on the reread

## Verified

PARTIALLY SUPPORTED, 3/4. The copy pointer did not have to write the poem for the dictionary to gain a big lead on colder text. It mostly had to be available when we scored that text. For a character already on the page, copying can rescue a prediction even after its usual frequency advantage has been erased. That takes wins away from the frequency table. It does not make the dictionary more costly to lose.

**What counts as winning.** For each possible next character, remove either the supplied descriptor table (dictionary, D), the frequency bias (census, C), or the learned character vectors on both input and output (self, S). The fall in raw log probability is the deletion cost, in nats. Largest positive cost wins. Signs, ties and cases with no positive cost stay in the denominator. This compares sensitivity to deletions, not shares of authorship.

**Writing versus scoring.** On 1024 fresh paired seeds, start with `~` and generate 80 characters at 0.85 (warm) or 0.50 (cold), with copying on or off. Then score each prefix both ways. Off means no copy slots, with the vocabulary renormalized. In each pair, keep exactly the same next-character weights: the intact copy-on model at 0.50, with ＊ blocked, even on pages written without copying. Deletion costs themselves are unmasked and untempered. Brackets are marginal 95% intervals from 3000 resamples of whole paired seeds.

The history effect is cold minus warm, changing only the histories at that fixed next-draw temperature. Shares are expected over candidates, not just the top choice or the character drawn.

| Copy while writing | Copy while scoring | D wins, warm → cold | History effect, percentage points |
|---|---|---:|---:|
| On | On | 50.5116% → 69.1314% | +18.6198 [+17.6703, +19.5498] |
| On | Off | 30.8898% → 33.2246% | +2.3348 [+1.5073, +3.1447] |
| Off | On | 47.5161% → 65.2512% | +17.7351 [+17.1638, +18.2712] |
| Off | Off | 31.1448% → 35.8237% | +4.6788 [+4.3675, +4.9825] |

I predicted both switches would add more than 3 points to the history effect with the other on. Scoring added +16.2849 [+15.2549, +17.3394]; writing added only +0.8847 [-0.0211, +1.8028], inside the preregistered ±3 band. They interact: scoring added +13.0562 with the writer off, giving a difference of +3.2287 [+2.1708, +4.2650]. The switches are not additive shares. The small writer contrast is about the *change* in wins, not identical histories or identical costs.

**Why the average hardly moved.** On actual emissions with copying, D won 48.1482% → 69.2346%, but deletion cost averaged 1.0300 → 1.0351 nats: +0.0051 [-0.0167, +0.0286], inside ±0.06. Even among D's wins, the average cost fell from 1.7868 to 1.2623. Two effects nearly cancel: cooling only the next draw on warm pages changed expected D cost by +0.2173 nat; switching to cold pages then changed it by -0.2157, net +0.0016. At that fixed cold draw, C and S lost even more than D.

| Copy on throughout, next draw cold | D | C | S |
|---|---:|---:|---:|
| Win share, warm → cold (%) | 50.5116 → 69.1314 | 33.2752 → 17.2901 | 15.8133 → 13.1031 |
| Mean cost, warm → cold (nats) | 1.2527 → 1.0370 | 0.9775 → 0.5264 | 0.6569 → 0.3679 |
| Mean signed margin, warm → cold (nats) | -0.1303 → 0.2318 | -0.5771 → -0.6896 | -1.1024 → -0.9127 |

Margin means each cost minus the larger of zero and its strongest rival, averaged after the comparison. D's mean cost advantage over C rose from 0.2752 to 0.5106 nats and over S from 0.5958 to 0.6691. D wins within 0.10 nat of losing rose only +2.2533 points. Without copying while writing, the history change in D cost with the reader on was instead +0.0062 [-0.0025, +0.0153]. Writing matters for the size of the loss even when it hardly changes the gain in wins.

**The census on repeats.** A repeat candidate occurs anywhere in the prefix, including the prompt. It need not actually have been copied. On copy-written pages the cold next draw put 74.8796% → 86.4326% of its mass on repeats. The D win rate on repeats rose 49.4764% → 72.6845%; on firsts it fell 53.5976% → 46.4958%. Splitting at average group weights and rates, the changed repeat mix contributed +1.2747 points, the changed rate within repeats +18.7188, and within firsts -1.3738. It is mainly a different result on repeats, not simply more repeats.

To compare like with like, I matched absolute step and target character across warm/cold × repeated/first using the smallest candidate mass in each shared cell. On copy-written pages only 5.9671% of a draw was common to all groups before renormalization. These matched results describe that overlap, not a randomized intervention on repetition.

| Matched comparisons, copy-written pages | Repeated | First |
|---|---:|---:|
| History effect on D wins, scoring on (points) | +9.7218 | -3.1136 |
| History effect on D wins, scoring off (points) | +3.3676 | -1.2428 |
| Turn scoring on, cold pages: D wins (points) | +29.1605 | -1.1302 |
| Turn scoring on, cold pages: C cost (nats) | -1.2284 | +0.0392 |

Both repeat-versus-first signs held in each seed half and after requiring effective sample size at least 5 in every matched cell. Matching warm to cold only within repeats retained 63.3937% of a draw: D gained +19.8025 points with scoring on versus +0.5672 off. Even without copying during writing, that within-repeat match gave +18.1952 points with scoring on.

**What the pointer rescued.** On the full copy-written panel, repeats supplied +16.4248 points of the scoring effect on D wins; firsts supplied -0.1398. Turning scoring on switched C wins to D on 19.5980% of warm candidate mass and 36.4042% of cold mass. The reverse switch was 0.6726% and 0.6432%. The C cut leaves the unnormalized copy scores unchanged. Adding the same copy mass to a repeated target helps more when its vocabulary support has fallen. This target term changed the cold-minus-warm C cost by -0.5008 nat; the change in normalization offset +0.1109, leaving -0.3899 [-0.4164, -0.3624]. For firsts the target term is exactly zero.

Switching the D, C and S costs from scoring off to on in every possible order and averaging each one's contribution assigns +17.3307 points to C, -6.6432 to D and +5.5974 to S. C exceeds half the net scoring effect by +9.1883 [+8.6298, +9.7328]. These are bookkeeping comparisons of mixed costs, not extra models. In particular, copying also softened D's loss; the reader changed the history contrast in D-minus-C *mean cost* by just +0.0226 [-0.0107, +0.0558] nat despite the large change in who won.

**Cooling in reverse.** With both switches on, cooling the next draw first added +2.2222 points, then changing history added +18.6198. Changing history first added +14.3753 and cooling the next draw then added +6.4667. Same expected total +20.8420; the order-dependent part was +4.2444 [+3.9995, +4.4785] points. Differences and sums use unrounded values.

`analyze.py` and `report.py` ran in that order. The incremental writer matched reference generation on the checked seeds in each arm; full-page and incremental scores agreed across the panel. The identical-prompt control gave zero discrepancy. Stock weights and preregistration hashes were unchanged. `output.txt` gives all switches, margins, controls and intervals. No protocol deviations.

## What it means

A colder poem makes the frequency table easier to do without on repeated characters. Even a writer that cannot copy produces histories where a copy-enabled reader can do this. The dictionary wins more contests against cheaper rivals, while its own average loss on those histories actually shrinks. The nearly flat average on emitted text hides the opposing effect of choosing a more likely next character.

This result is about the released model and this prompt. “Scoring off” still gives candidates the intact model's weights. It tests how we judge the same options, not which options a copier-free model would favor.

## Open questions

How much of the scoring effect needs the pointer to nominate the candidates in the first place? And does the rescue require accurate targeting of the earlier character, or would spreading the same copy budget over every visible position suffice?
