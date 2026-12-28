---
tags: [daughter-eim1, brief, runner-astra]
---
# D130 — “My name” or “your name”? What changes at 的

## Verified

**PARTIALLY SUPPORTED, 2/4.** Change “your” (你的) to “my” (我的) on the same page and the Daughter is more likely to write 名, the start of 名字 (“name”). She favors it even when the only alternatives are other nouns. I predicted the wrong attention head: **L1H0 passes that preference along in the message it reads from the pronoun.** Giving it the “my” message actually makes punctuation a little more likely, not less.

**A passed — the difference follows the pronoun.** I started 1536 fresh poems at `~` and let the normal sampler write 80 characters each. In 1069 poems there were 2944 eligible prefixes ending in 我的 or 你的, with room for a next character. I scored both endings on every prefix, changing only 我 and 你. Copying was off for every comparison, temperature 0.85, ＊ blocked. The numbers are mean next-character probabilities, not counts of drawn words. Brackets are 99% intervals from 2000 paired resamples of whole poems.

| Original ending | Sites | P(名) reading 你的 | P(名) reading 我的 | Advantage for 我, percentage points |
|---|---:|---:|---:|---:|
| 我的 | 1376 | 30.345% | 39.761% | +9.416 [+9.127, +9.698] |
| 你的 | 1568 | 25.604% | 34.615% | +9.011 [+8.743, +9.234] |
| All | 2944 | 27.820% | 37.020% | +9.200 [+9.001, +9.385] |

The unmatched comparison that motivated this test in D82 mixes pronoun and history. On these new pages the unmatched gap was +14.157 points. Giving each original-ending group equal weight splits it into +9.213 for the pronoun and +4.944 for the surrounding histories. The table instead weights every site equally. With no earlier 名 on the page, the paired gain was still +9.108 points.

**B passed — she chooses 名, not just another word instead of a stop.** “Open” means no punctuation, stanza mark, newline or space next. Its probability rose from 77.440% to 79.775%. But among the preregistered options 名, 歌 (song), 聲 (voice), 心 (heart), 月 (moon), the average share for 名 rose from 63.839% to 74.893%: **+11.054 points [+10.834, +11.278]**. Adding 年花夢人風影 to the alternatives still gave +10.146 points. The comparison is strongest against 聲 and weakest against 月: the mean change in log odds of 名 versus each was +0.779092 and +0.020448 respectively. 月 itself became slightly more likely.

At each site P(名) is the product of staying open, choosing from the list given an open continuation, and choosing 名 within that list. Switching those factors from 你的 to 我的 in every order and averaging assigns **+0.890, +3.481 and +4.830** points respectively to the total gain of +9.200 (rounded). This is accounting, not a division into independent circuits.

**C and D failed — the strong transfer was in the later layer.** At 的 I gave just one head the other page’s value (the message from the pronoun), or just its shifted key (the part of the key at 的 supplied by the pronoun, which changes where the head looks). Everything downstream at 的 was recalculated. Each entry averages the gain from inserting 我 information and the loss from inserting 你 information, in percentage points. The last column moves the same value difference one position too far back.

| Head | Value: P(open) | Value: P(名) | Value: 名 share of list | Shifted key: 名 share | Misplaced value: 名 share |
|---|---:|---:|---:|---:|---:|
| L0H0 | +1.236 | -0.592 | -0.110 | +0.053 | -0.706 |
| L0H1 control | +3.096 | +3.749 | +3.974 | +0.064 | +3.099 |
| L1H0 | -1.109 | +3.968 | +5.783 | +0.224 | +1.470 |
| L1H1 control | -1.070 | -0.895 | -0.560 | +0.034 | -0.350 |

- **L1H0 value:** putting the 我 message into 你的 gained +5.772 points of 名 share; the reverse lost +5.794. The mean transfer, **+5.783 [+5.688, +5.870]**, beat both controls and 64/64 random directions matched for the size of the value change. The shifted key beat only 59/64 and the misplaced key moved the share more in absolute terms. The pronoun’s own, unshifted key half mattered more (+1.798); exchanging both halves and the value together gave +7.862. I had predicted little direct transfer here.
- **L0H0 value:** my predicted main route moved the share slightly the wrong way, beating only 2/64 random changes in absolute size. Neither shifted key met the transfer rule. The other first-layer head, L0H1, showed a positive value effect, but much of it was also present at the wrong position. The random-direction test was for the designated H0 heads only.

## What it means

Helping a name come next and deciding **whose** name are different jobs. Averaged over both pronouns, keeping L0H0 instead of silencing it at 的 added +15.073 points to 名’s share of the list, yet reduced the chance of staying open by 8.193 points. With this head silenced the “my” advantage within the list still measured +12.764 points. Silencing L1H0 instead left just +3.435. Neither head acted merely as a brake on punctuation.

This is evidence about one character choice, not ownership or understanding. L1H0 reads a pronoun already processed by the first layer; the result does not locate where that message was formed. The patches can interact and their effects should not be summed.

Checks: cached generation matched stock samples 3/3. Directly recomputing edited probabilities agreed to 8.88178e-16. Exchanging all pronoun value and key paths reproduced the opposite page’s logits to 6.21725e-15. Weight and registration hashes were unchanged across the completed run. PREREG.md and RUN.md record the initial naming error and a separate formatting fix. The site ledger is in sites.tsv.gz; output.txt includes the controls and both patch directions.

## Open questions

How much of the later head’s “my” message comes straight from the input character, and how much is built by earlier attention and the feed-forward layer while reading that pronoun? The current patch carries all of them together.