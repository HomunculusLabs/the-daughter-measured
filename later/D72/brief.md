---
tags: [daughter-eim1, brief, runner-astra]
---
# D72 — L0H0: the character before the one she’s reading

**PARTIALLY SUPPORTED 2/4.** Besides keeping a young stanza open, this head helps finish words and decide which pronoun comes next. On held-out 的聲, removing just its read of 的 takes the chance of 音 from 66.4800% to 9.4061% without the pointer. On matched 我愛 and 你愛, hiding the preceding pronoun from this head alone erases 89.17% of the vocabulary logit contrast between 你 and 我. Both effects depend heavily on **what it writes**, not just where it looks.

## Verified

**Design.** Two disjoint sets of 2048 stock D42 poems each, bare `~`, 80 draws at 0.85. These are fixed pages, not new generations under intervention. Probabilities are before sampling temperature and the unknown-token mask. “Floor” means vocabulary alone, with the pointer removed from the readout. A local edit changes just the queried row, preserving earlier states and recomputing everything downstream at that row. Removing a write subtracts its weighted vector without reassigning attention; cutting a link redistributes attention. Intervals are 95% paired bootstraps over poems or matched stems, 1000 draws.

### The lexical result: 的聲 → 音 (passed)

On set A, search for the biggest absolute change in a next character’s floor on removing the one-back write. There were 74 eligible preceding/current pairs with at least 100 occurrences, excluding marks and the specified personal pronouns; the target also had to differ from both inputs. 的聲→音 won at -56.2139 percentage points. 的時→候 (-31.5828) and 梨花→白 (-29.9891) were runners-up. Only the winner was taken to set B for the registered test.

On B, 287 的聲 sites in 234 poems, L0H0 put a mean 0.7251 of attention on 的. Here is what happened at 聲:

| Edit at this query | P(音), floor | P(音), pointer included |
|---|---:|---:|
| Stock | 66.4800% | 63.9914% |
| Remove L0H0’s write from 的 | 9.4061% | 8.0208% |
| Replace that value with the mean word value, same attention | 10.3248% | 8.7750% |
| Remove the self-write from 聲 instead | 67.8477% | 65.5181% |
| Remove the one-back write of L0H1 instead | 67.2267% | 64.8251% |

The floor change was -57.0739 [-57.8748, -56.2103] points. Even conditioning the floor on word outputs alone, P(音) fell from 78.5800% to 21.8661%. It’s not just losing the contest with punctuation. The 音-minus-。 logit margin changed by -3.3701; the lost write itself accounts for -1.7070, MLP0 contributes -1.3351 and MLP1 -0.5795, with other terms partly offsetting them. This is additive bookkeeping at the stock final RMS, charging the denominator change separately, not independent pathway knockouts.

### Who follows 愛? (passed)

Use the first 24 tokens of each of 512 B poems and append either 我愛 or 你愛. Compare the vocabulary margin (logit of 你 minus logit of 我) between those matched endings. Average the 我 and 你 key projections, value projections, or both, only where the specified head at 愛 reads the previous character. All other inputs still distinguish them.

| Intervention | Margin gap, nats | Gap lost | Floor of 你 after 我愛 / 你愛, % |
|---|---:|---:|---:|
| Stock | +4.7347 | — | 78.963 / 19.934 |
| L0H0 keys only | +4.5487 | 3.93% | 80.252 / 23.652 |
| L0H0 value only | +0.6822 | 85.59% | 67.389 / 62.417 |
| L0H0 keys and value | +0.5125 | 89.17% [88.98%, 89.37%] | 67.207 / 62.805 |
| L0H1 keys and value | +4.6866 | 1.02% | 78.678 / 20.386 |

This locates a large part of D30’s **adjacent** subject effect, not the whole default 愛你 rate. On unaltered B pages the floors were 83.537% after 我愛 and 16.850% after 你愛; blinding L0H0 brought them to 69.963% and 63.718%. Those natural groups are unmatched (842 versus 93 sites).

The same margin test loses 87.24% after 疼, 88.04% after 想 and 87.74% after 給. Crucial negative control: even after 月 the fraction is 85.13%, though the stock floors of 你 there are only 1.034% and 0.191%. This looks like a portable bias toward the other pronoun, not evidence that the head understands grammatical roles.

### Weight atlas: where it looks and what it writes

**QK.** For query x and source position j, the logit is position.0 plus A(x, character before j) plus B(x, character at j). A and B are the first and last 64 coordinates of the query–key dot product on RMS-normalized inputs, each divided by √128. A is absent at the prompt. The preceding character therefore affects both the key at its own site and the shifted half of the self key. At 愛 the B scores for 我 and 你 are +1.2620 and +1.9681, while A gives +0.7647 and -0.1267. One-back attention is 0.7102 versus 0.8556. Equalizing these scores matters much less here than equalizing values.

**OV.** Only the character at j supplies the value. Its write before weighting is hVᵀOᵀ, with h the normalized input. Projecting that directly on the output vectors, 的 favors 妹 (+0.430), 音 (+0.419), 亮 (+0.324) and 候 (+0.288). These are raw projections, not final logit changes. The raw 我-minus-你 write projected on the 你-minus-我 output direction is +0.51139.

**Self versus previous.** Across 115325 word queries in A, mean attention was 13.94% self, 60.20% one back and 25.86% older. Position alone would put 66.66% one back. Even after excluding pointer and punctuation, deleting the one-back write moved the remaining word distribution by 0.1739 total variation on average, versus 0.0369 for self, 0.0448 for older and 0.2074 for the entire head. Keeping values and routing by position alone moved it by 0.05575. On internal `~` the pattern flips: self gets 0.7883 attention and its deletion moves the word distribution by 0.1564. Effects need not add.

**The D34/D44 brake.** Querying from 。, A gives the 。 before a target +2.84185, B gives the target `~` itself +2.46975. Each ranks 1/384; together `。~` scores +5.31160 before position. On 5926 A queries with one to five intervening tokens after `。~`:

| Local edit to that opening link | Attention on `~`, % | P(`~` next), % |
|---|---:|---:|
| Stock | 69.381 | 16.367 |
| Erase only the A score term | 16.262 | 27.778 |
| Erase only the B score term | 21.440 | 26.671 |
| Leave scores intact, supply the 。 value instead | 69.381 | 29.209 |
| Cut the link | 0.000 | 31.044 |

The prompt lacks A: erasing it leaves first-stanza young attention at 20.586%. On all A period queries, local head removal raises P(`~`) by +4.946 points, global removal by +8.259. For line breaks the corresponding changes are +0.361 and +2.451. Global knockdown includes changes to earlier states, not just the current read.

### Two predictions missed

- **Protecting the first word:** after a word immediately following 。 or `~`, deleting the previous write raises P(。) from 5.602% to 8.220%, +2.617 [+2.522, +2.711] points, short of the 3-point bar. It is +3.416 after 。 but +1.205 after `~`. At the third or later consecutive word character the sign reverses (-3.695). These are different contexts, not a controlled length manipulation.
- **Anti-stutter:** removing self raises the exact-repeat log probability relative to rotating word targets within each poem by +0.0383 [+0.0367, +0.0399] nats among words, well below 0.25. In the full distribution the repeat gains only +0.0609 percentage points.

### Exploratory: put the 的 value under a different word

After seeing A, on 32 additional B stems, leave 一聲 on the page but make only the previous **value** at 聲 come from 的. The floor of 音 jumps from 0.738% to 43.675%; swapping only keys gives 0.666%. On 一時 the same value swap takes 候 from 1.741% to 79.477% but adds only +0.046 points to 音. Of all 384 possible replacement values, 的 ranks 1/384 for each intended completion in these probes. The reverse swap on 的聲 drops 音 from 62.807% to 1.799%.

It isn’t a universal winner: 的 ranks 5/384 for 月 on 一歲 and for 兒 on 一花. On 一月 it raises 亮 by +10.188 points but 兒 by +25.917. Handpicked test cases, not an estimate of how often this happens.

**Checks.** D44 seeds 1..200 reproduced 70.35% attention on young later openers after `。~` and the all-period global +8.04 versus link-cut +4.18 points. Local replay matched isolated whole-sequence edits to 1.776e-15. A separate implementation in crosscheck.py reran the 愛 contrast and all held-out 的聲 sites directly, matching the reported results. Stock weight digest unchanged; no deviations from the scored protocol. See PREREG.md, output.txt, POSTHOC.md, probe.py, atlas.tsv and atlas-readme.md. The atlas covers 384 entries, with observed query rows for 381.

## What it means

The position table already points back one character. L0H0 makes that useful by writing a different suggestion depending on what it finds there. A read of 我 favors 你 over 我 relative to a read of 你. The same 的 write can help complete 聲音 (“sound”) or 時候 (“time”); what she is currently reading determines which suggestion wins. At a stanza boundary the balance shifts: the two parts of the key together pick out the earlier `。~`, and the particular value of `~` holds off another ending.

## Open questions

- Does 的 carry a shared signal for completing compounds, or separable directions for 音, 候 and the other endings?
- Why does the line-break effect after 。 grow so much when past positions are silenced too? Is it earlier signs changing the pointer or earlier word states changing the vocabulary floor?
