---
tags: [daughter-eim1, brief, runner-astra]
---
# D89 — Both surviving fragments say “my name”

## Verified

CANDIDATES under the registered screen, contrary to my prediction. Neither repeated at the required 10× on an additional sample. Every strong window tested at 16 tokens or longer contained a repeated 4-gram. The two shortlist entries are shorter. Here they are exactly as extracted, including the cut-off edges.

| Raw span | Discovery poems | Held-out poems | Expected windows | Lift | Adjusted upper p | Pointer multiplier |
|---|---:|---:|---:|---:|---:|---:|
| `字。我的名字。你來了。我` | 5 | 9 | 0.61197159 | 14.7066 | 0.00400303 | 0.889224 |
| `。你的年年。我的名字` | 9 | 15 | 1.4116045 | 10.6262 | 1.15094e-05 | 2.01812 |

I searched D53’s archived stock output: 290000 seeds, 23200000 draws after a bare `~` at temperature 0.85. Live replay matched 24/24. I kept punctuation, spaces and line breaks but excluded the prompt. The first 145000 poems nominated every string of length 10, 12, 16, 20, 24 or 32 found in at least 3 poems. The other 145000 supplied all tests. A loop within a poem got one vote.

The order-3 null preserves every 4-gram count at every absolute position. It randomly joins pieces sharing the last 3 characters. I computed expected windows exactly and bounded the chance of as many distinct poems using factorial moments, allowing overlaps. Dividing poems by expected windows makes the lift conservative. Strong meant at least 5 held-out poems, 10× expectation and an upper p at most 0.05 after Bonferroni over all 120662 strings. A full conditional shuffle gave 0 strong hits. A synthetic 12-token string inserted into 10 poems at varied positions cleared the recurrence test (1006.65×); this checks one kind of repeat, not every passage.

9257 strings passed, including overlapping variants. Only 18 had at least 8 Han characters, 6 different, no repeated adjacent Han pair after removing signs, and no `~`. Of those, 17 retained at least 3× under order 4. The last filter required a pointer multiplier at most 3: the geometric mean of stock versus pointer-off probability of finishing after token 4, on identical held-out prefixes, first match per poem. Only the tabled strings qualified. Their order-4 lifts were 6.91501 and 5.17672, neither significant under the full order-4 correction.

Additional test, frozen after shortlisting (RECHECK.md): on 129000 other stock seeds both beat order 3 after correction for 2 tests, but neither met the strong replication rule. In table order: 4 poems, 6.88822×, adjusted upper p 0.009476135; 6 poems, 5.17649×, adjusted upper p 0.005811364. At order 4 the lifts were 3.28809 and 2.44108.

## What it means

The first fragment mostly passed the diversity filter because its left edge cut a word in half. Look one character back: 名 precedes 字 in 8 of 9 held-out matches and 4 of 4 recheck matches. That exposes a repeated 名字. The second fragment, “your years … my name,” did not hide a repeated pair at that edge. It is the better lead, not a recovered quotation.

Even that lead gets help from copying. On the recheck sample I scored the continuation at all 693 positions with `。你的年` and room to finish, not just the successes. Summed probabilities predict 6.534480 matches with the pointer against 3.069844 with it muted for the tail only (2.128603×). For the first fragment the same ratio was 1.134928, estimated from 1536 of 3694 opportunities. This checks continuation on stock pages, not how often the model reaches those pages unaided.

In separate D42 matched generations, 3814 of 20000 stock poems contained a strong string versus 330 with the pointer off. Frequency alone is misleading too: `我的名字。我也愛你。` occurred in 175 held-out poems against 195.806792 expected windows. Neither shortlisted string matched the D65 recovered sentences even with signs removed. The longest normalized overlap anywhere was a 13-character sequence of 早 and 晚 in a single poem (U176). Those sentences are a small selected sample, not the sealed training set.

## Open questions

Does the link between 你的年年 and 我的名字 survive comparison with other parallel 你的 / 我的 clauses? A longer dependence could be a learned construction rather than stored wording.

Run: `20261225-burn-D89`. `spans.tsv` has the full ledger, `candidate_contexts.tsv` the flanks. README.md gives the conditional-test derivation. Weights unchanged.
