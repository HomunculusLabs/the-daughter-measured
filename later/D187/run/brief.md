---
tags: [daughter-eim1, brief, runner-astra]
---
# D187 — The first character carries a brake on the next break

The first character of a clause carries a trace of the mark just before it. When the model reaches the closing 。, that trace makes both a newline and a new stanza less likely. A full stop leaves a stronger brake than either kind of break. But on this path, exchanging a newline for a stanza mark barely changes which break the model favors. Turning copying off even reverses that small preference.

## Verified

**PARTIALLY SUPPORTED, 1/3.** The common brake passed. The predicted large shift in newline versus stanza odds and the claim that this distinction was special to the first character and to signs did not.

### Changing the message without changing the page

LF is a literal newline; `~` begins a stanza. I used 6145 full stops from 647 of 2048 newly generated poems. Each prefix already contained both 。LF and 。`~` before the closing 。. A clause here is a nonempty run of ordinary characters immediately before that stop, preceded by 。, LF or `~`. I did not select on what the model actually wrote next.

The first attention head, L0H0, reads the preceding mark when processing the first character. I replaced only the value it read from that one position. I recomputed the character’s local processing and let only the value the next head, L1H0, reads from it reach the closing 。. Text, attention patterns, other paths and every copy key, including the current one, stayed fixed. With copying on, the final state could change both vocabulary scores and the query used to search those fixed keys. With copying off, only vocabulary scores counted.

Each poem began with `~` and continued for 112 draws at temperature 0.85. Results are raw next-character probabilities before temperature or masking, averaged equally over stops. Brackets are paired 99% intervals from 3000 resamples of whole poems. The separate calibration sample and word controls stayed fixed.

### Whether to break

With the original attention weights, here is the chance of LF or `~` next. The pooled sign is the equal average of the three sign values, not an average of predictions.

| Message at first character | Copy on | Copy off |
|---|---:|---:|
| Actual mark, unchanged | 53.50482% | 31.23534% |
| 。 | 52.74143% | 30.50442% |
| LF | 54.35304% | 31.89248% |
| `~` | 54.19034% | 31.71552% |
| Pooled sign | 53.72798% | 31.34856% |
| Message removed | 59.87841% | 35.69455% |

Removing the actual mark’s message added +4.31011 percentage points to LF and +2.06349 to `~` with copying, +6.37359 together. Removing the same kind of message at **all** earlier post-sign words instead added +7.40963 together. These are separate interventions, not additive shares.

I also replaced just the one-back attention coefficient by a constant, 0.60003048, estimated on 256 separate poems. No other attention was redistributed. The table gives the gain in combined probability from removing the pooled message or replacing it with ordinary word values, in points.

| Copy, coefficient | Removed minus pooled | Words minus pooled |
|---|---:|---:|
| On, original | +6.15043 [+5.88940, +6.39332] | +6.73291 |
| Off, original | +4.34599 [+4.18890, +4.48951] | +4.96517 |
| On, equal | +6.37873 [+6.09522, +6.64094] | +6.97371 |
| Off, equal | +4.49307 [+4.33666, +4.64015] | +5.13430 |

Every removal interval cleared +1.00 point, every word comparison had a positive lower bound, and each individual sign reduced the combined chance relative to deletion. With copying on, pooling alone changed it by +0.22316 points from stock, equalizing alone by -0.23581, both together by -0.00514 [-0.09440, +0.08093]. The near-zero joint result hides opposing changes.

### Which break

For each prefix I took the natural log of the odds of LF versus `~`, then compared two messages on that same prefix. Positive means the first message favors LF more. These are means of paired differences, not odds computed from the table averages.

| Copy, coefficient | LF minus `~` (nats) | 。 minus LF | 。 minus `~` |
|---|---:|---:|---:|
| On, original | +0.00579 [+0.00399, +0.00769] | -0.03637 | -0.03058 |
| Off, original | -0.03022 [-0.03124, -0.02924] | -0.09646 | -0.12668 |
| On, equal | +0.00601 [+0.00420, +0.00794] | -0.03791 | -0.03191 |
| Off, equal | -0.03062 [-0.03174, -0.02954] | -0.10032 | -0.13093 |

The LF versus `~` intervals exclude zero but sit entirely inside the registered ±0.05 nat band for a small mean effect. At original strength the geometric odds multipliers were 1.005809 on and 0.970233 off. The reversal survived restricting to the 5595 stops where both precedents existed even before the opening mark (+0.00648 and -0.03064). The full stop is more distinctive, particularly without copying. A small LF versus `~` contrast does not mean the three marks are interchangeable.

Why the reversal? With copying on, I switched vocabulary scores and copy-query scores separately and averaged both orders. At original strength the vocabulary change contributed -0.00786 nats and the query change +0.01365. The query outweighed the vocabulary tilt. The vocabulary contribution in a mixture is not the vocabulary-only result. And a shared brake need not be neutral between breaks: deleting the pooled value itself raised LF versus `~` log odds by +0.11645 nats with copying.

### Controls

On 5602 clauses with a second character, I gave that position the same sign alternatives instead of the first. With equal coefficients the LF-minus-`~` effect was bigger at the first character: +0.00573 versus +0.00223 nats on, -0.02769 versus -0.01235 off. The closing head also gave the first character more attention, 0.45581 versus 0.17094. The second position is not inert: swapping the two full contextual word values at L1H0 moved combined probability by +3.48844 points on and +2.21517 off.

Ordinary word swaps can move the odds too. At original strength the mean **absolute** within-prefix log-odds change was 0.05158 for two random word values versus 0.01845 for LF versus `~` with copying. For a tighter comparison I centered word differences at the LF/`~` midpoint and matched the length of the projected LF-to-`~` change. At equal attention strength, 36/39 matched directions with copying and 28/39 without equaled or exceeded the absolute mean sign effect. The limit was 1/39. These are artificial control directions, not a significance test.

**Exploratory size check, same pages.** Scaling ordinary word values to the pooled sign’s length still gave +6.69824 points over the pooled sign with copying. The small combined LF-minus-`~` effect hid cancellation: splitting each sign’s change along the pooled direction and perpendicular to it, then averaging both orders, gave +1.53781 and -1.37510 points, net +0.16271. This split depends on the chosen direction. Equalizing vector lengths instead of attention coefficients actually changed that net to -0.85151 points. No extra verdict credit.

**Checks.** D119’s earlier all-word removal reproduced at LF +1.7234 and `~` +4.7441 points on its own pages with the closing L0H0 write off. Here it stayed on. Stock replay, sham substitutions, direct unpadded recomputations and accounting checks passed; the largest main numerical check error was 1.421085e-14. Weight and registration hashes stayed unchanged. No scored deviations. Run `analyze.py` then `size_control.py` via the campaign launcher. `sites.tsv` holds paired probabilities; `SUPPLEMENT.md` separates the post-result test.

## What it means

The model can use the first character to hold off another break even when it never looks harder at that character. On this route the main distinction is between carrying a mark and carrying an ordinary word. There is also information about which mark, but the two kinds of break are much closer to one another than to a full stop in the vocabulary-only decision. This tests what one route does on fixed pages, not everything stored in the character or how often freely written poems change lines.

## Open questions

Does the preceding mark matter more for **finding** the first character than for the message read from it? Part of the first character’s lookup key comes from the previous position. The value swaps deliberately left that address unchanged.
