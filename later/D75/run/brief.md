---
tags: [daughter-eim1, brief, runner-astra]
---
# D75 — L1H1: keeping a line break going

**PARTIALLY SUPPORTED, 1/4.** At a full stop, L1H1 looks for what followed earlier full stops. If that was a newline, the head helps the pointer do it again. Removing it makes repeated breaks less frequent without reliably preventing the first one. The large query shift in D44 really does redirect attention; the predictions about vocabulary strength, a single dominant value, and how much of the priming effect would disappear were too strong.

## Verified

Here ⏎ is a real newline; `~` is the stanza marker. Forced reads use raw next-character probabilities before temperature or masking. “Head-off” removes the L1H1 output everywhere, recomputing the final MLP, normalization, vocabulary and copy pointer. Unless explicitly reversed, changes are stock minus off. Intervals are paired 95% bootstrap intervals over poems, frames or seeds (2000 draws), not over tokens.

### The atlas on her own pages

- **Read.** On 2048 fresh bare-`~` samples, 163840 positions, the head gives 0.06985 of attention to self, 0.11381 to one back and 0.28935 to at least 16 back. At 28166 full stops it puts **0.51539 on the characters immediately after earlier 。** versus 0.13764 from positional scores alone on the same pages. On earlier 。 themselves: just 0.02008 versus 0.12362. Dropping the part of each key supplied by its predecessor changes the next-token distribution at 。 by 0.07977 total variation (TV); dropping the current-character half changes it by 0.01411. This is a cue for retrieving continuations, not just matching punctuation.
- **Write.** The centered head write has participation ratio 4.0677, versus 13.8537 for the normalized layer input. Head-off changes next-token probabilities by mean TV 0.07198 overall, 0.10693 at 。, 0.06871 at internal `~`, 0.06160 on words. On held-out pages, replacing the write by its mean costs TV 0.06879 against 0.07174 for zeroing. Off increases loss on her own sampled text by +0.01618 nats per step; this is not held-out human poetry.
- **History.** Group every 。 by the latest earlier occurrence of either 。⏎ or 。`~`, without looking at what comes next. After the former (3163 cases), L1H1 adds **+0.16173 [+0.15492,+0.16815]** to P(⏎) and +0.11104 to copy share. After the latter (17561), it adds **-0.00075 [-0.00122,-0.00026]** and -0.01869 respectively. With no newline yet anywhere on the page, the P(⏎) effect is -0.00470. History groups differ in other ways; the paired interventions below isolate the separator.
- **Beyond punctuation.** The largest TV shifts among queries seen at least 100 times are at ！, 。 and ？, but there are lexical effects too. After 愛 the head reduces P(你) by 0.01826; after 月 it reduces P(兒) by 0.03935 and adds 0.01942 to P(。). At internal `~` it reduces copy share by 0.03446 and the D47 image set's probability by 0.00417. These are descriptive, not claims of dedicated lexical circuits.

### A · Where the query points — PASS

D44 anchor reproduced: on its 24 matched prefixes the mean 。 versus `~` query displacement is 6.2196, or 1.1897 times its corpus RMS length (5.2277). On D44's 2846 full stops, head-off changes P(`~`) by +2.00pp and P(⏎) by -1.37pp.

Append 。 to each fresh sample's first 40 characters. Give **only L1H1** the query it would have made at `~`; even its self key and value stay fixed. Attention to strictly earlier `~` or ⏎ falls from 0.16030 to 0.06794: a fractional drop of 0.57617 [0.57086,0.58138]. The absolute drop (+0.09236) beats the largest of 128 length-matched random directions (+0.02776); borrowing another page's 。 query instead gives 0.16843. Reverse the patch at `~` and attention rises from 0.06912 to 0.15844. The mean shift's cosine to D44's is 0.996361.

Swapping only the query half scoring predecessors leaves 0.10908 on earlier markers; only the half scoring the candidates themselves leaves 0.10722. The full swap changes attention by TV 0.27498 but output by TV 0.07241; P(⏎) falls from 0.08906 to 0.06137.

### B · What an earlier line break buys — FAIL on size

In 1024 matched synthetic frames take identical non-separator characters from stock samples and arrange `~` + 8 characters + 。 + X + 5 characters + 。, with X either ⏎ or `~`. At the final 。 take the log ratio of P(⏎) to P(`~`). G is its mean difference between paired X=⏎ and X=`~` frames. It measures relative preference, not just whether both signs get more likely.

- Vocabulary alone: G is -0.20361 stock versus -0.55520 head-off. The contribution +0.35160 [+0.34430,+0.35825] nats misses the 0.50 bar. The head helps, yet the vocabulary as a whole tilts the ratio **away** from repeating that choice. Distance matters: stock G is -0.31051, -0.02100 and +0.16311 at 3, 8 and 16 intervening characters.
- With copying: G is +2.24243 stock versus +1.80545 head-off. For X=⏎, removal takes P(⏎) from 0.42533 to 0.28116; vocabulary alone falls from 0.09743 to 0.06017. For X=`~`, mixed P(⏎) barely moves (0.04706 to 0.04745). Removing sibling L1H0 instead raises mixed G to +2.46473.
- At X=⏎ the head attends 0.39228 to X and 0.03475 to its successor. At X=`~` those are 0.17990 and 0.29076. Give the final 。 only the matched `~` query and mixed G falls to +1.80683; cut only its link to X and G falls to +1.58106. Cutting a link redistributes attention and can cost more than deleting the head.

### C · How the choice gets through — FAIL on size and value majority

Transplant the final L1H1 write between those frames, holding the recipient's other paths fixed. Average over both recipients. On vocabulary log ratios this carries +0.33845 [+0.33143,+0.34530] nats, below 0.50. Freezing the final MLP write at the recipient's stock value retains +0.30258. An exact Shapley split across all combinations gives keys +0.15307, X's value +0.12301, remaining values +0.03494 and final query +0.02744. X's value carries a share of 0.36344, not a majority. These shares depend on the patch scheme.

The split key makes the next slot consequential. Transplanting only the marker's key half at its own slot gives +0.04980; only the half shifted onto the next slot gives +0.08751. Both plus its value give +0.25019. These isolated interventions are not additive. Swapping the value just before X is a sham (+0.00000).

### D · Does a separator recruit more? — FAIL on incidence

For 1536 matched seeds across 12 D44 stems, add ⏎ versus `~` after the first 。, then sample 64 new characters at 0.85. Count only 。⏎ pairs entirely inside the continuation. Each stem already contains a bare newline; the manipulation is which sign follows 。.

- **Any pair:** stock probability goes from 0.31445 to 0.87174, a lift of +0.55729. Head-off still gives +0.48242. The difference is +0.07487 [+0.04230,+0.10807], erasing only 0.13435 of the lift, short of the registered 1/3.
- **Number of pairs:** the prime adds +4.44727 stock versus +2.57227 head-off, a difference of +1.87500 [+1.64253,+2.11069]. The prime actually produces fewer full stops. With the ⏎ prime, the proportion of stops followed by ⏎ falls from 0.58014 to 0.33556 on removal. Exploratory arithmetic: counting only occurrences beyond the first, with zeros for non-hits, accounts for +1.80013 of the difference. This does not rescue the failed incidence test.
- **Bare `~` control:** on 1024 matched pairs of 80 draws, removing L1H1 changes the incidence of any 。⏎ by +0.02148 [-0.01270,+0.05566], but lowers the number of pairs by -0.39551 [-0.60752,-0.20117]. It also raises 愛你 by +0.33887 per sample; the distinct-bigram change is less clear (-0.00570 [-0.01334,+0.00210]).

### Exploratory extension · The handoff to the pointer

On 512 new pages, 409 contained a usable 。X…。 with an uninterrupted stretch of characters (median 3). Take the first such stretch per page and swap only X, keeping the original words and earlier history. The real X was `~` on 360 and ⏎ on 49; the twins are counterfactual, not alternative natural draws.

- With X=⏎, L1H1 adds **+9.82977 [+8.99553,+10.62161] percentage points** to P(⏎). An exact symmetric split gives +4.45222 points from where the pointer aims, +4.14661 from how much probability goes to copying, and +1.23094 from the vocabulary distribution. With X=`~`, the total is -0.11447 points.
- On the log-ratio contrast G instead, stock vocabulary alone gives -0.40967; the full model gives +1.89136. L1H1's contribution to full G is +0.34534 nats. A separate Shapley split at the output attributes +0.38453 to changes in the **pointer query**, -0.05561 to its keys and +0.01642 [-0.00532,+0.03744] to vocabulary logits. This is a different endpoint and decomposition, not a second set of shares of the probability change.

### Receipts

`atlas.tsv` covers 384 characters (381 observed); `edges.tsv` covers 147456 ordered pairs. See `ATLAS.md` for field meanings, missing/rare rows, interventions and reproduction commands. `PREREG.md` fixes A–D; no scoring deviations. `SUPPLEMENT.md` and `supplement.py` document the later, unscored analyses appended to `output.txt`.

All 26 primary gates passed. Stock log probabilities and a separate in-memory zero-output-matrix ablation matched to maximum error 1.776e-15, attention and pointer mass exactly; incremental generation matched 8/8 reference samples. The extension's stock, ablated, padding and decomposition checks had maximum error 5.690e-15. Weights, configuration and preregistration hashes were unchanged throughout. No fine-tuning.

## What it means

The head looks more like a **reinforcer of an existing format** than a newline switch. A full stop directs it to earlier continuations. Which continuation it finds depends on both halves of the key. Its write can then steer another query, the pointer's, so the model both copies more and aims more of that copying at the break. The pointer still has plenty of information without this head.

A and C ask different questions. Changing the **current** sign's query strongly changes where the head looks. Changing only an **earlier** sign while keeping the current full stop mostly changes what keys and values it finds. Neither query magnitude nor attention weight alone tells us what gets written. These estimates concern generated text and specific interventions, not the original training corpus, poetic quality or authorial intent.

## Open questions

- When older 。⏎ and newer 。`~` examples disagree, does the head track recency, a majority, or similarity to the current line? The history groups alone cannot decide.
- Why does the vocabulary-only format contrast reverse over distance while L1H1's contribution stays positive? Is another path suppressing short-line repetition, or is the effect specific to the stripped frames?
