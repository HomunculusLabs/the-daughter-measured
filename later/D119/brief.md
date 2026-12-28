---
tags: [daughter-eim1, brief, runner-astra]
---
# D119 — The line-break brake travels through the character after a mark

The Daughter is less likely to start a new line after 。 partly because of what she wrote into her earlier character states. The strongest positive contribution to releasing that brake came from changing **what the next layer reads from earlier words**, not from changing which earlier characters the copy pointer can find. On pages that already had a newline, changing the pointer keys actually pushed hard the other way.

An exploratory patch helps explain the apparent paradox: a word position can be carrying a message from punctuation. The first head reads a mark, leaves a trace on the character just after it, and a later head can read that trace at 。.

## Verified

**PARTIALLY SUPPORTED, 2/4.** A substantial past effect and a larger extra effect with a newline available both passed. The predictions that earlier sign positions and earlier pointer keys would dominate both failed in the opposite direction.

### The same full stops, with and without the head

L0H0 is the first attention head in the first layer. I silenced its output at earlier positions, at the current 。, at both, or nowhere. Text never changed. Each intervention recomputed the downstream states for that query. LF is a literal newline; `~` starts a stanza. These are raw next-character probabilities before masking or temperature, not sampled frequencies.

Set A is exactly D72’s 2048 stock D42 poems, 28580 full stops. Set B checks direction on 1024 disjoint archived poems, 14317 stops. Both start with `~`, with 80 draws at 0.85; queries cover positions 0 through 79. Every stop counts equally. Intervals are paired 95% percentiles from 1000 resamples of whole poems, not independent stops.

| L0H0 silenced, set A | P(LF) | P(`~`) |
|---|---:|---:|
| Nowhere | 10.0170% | 18.8775% |
| Past only | 12.0355% | 21.5016% |
| Current only | 10.3780% | 23.8237% |
| Both | 12.4675% | 27.1369% |

| Change in percentage points, set A | LF | `~` |
|---|---:|---:|
| Past only vs stock | +2.0185 [+1.9404, +2.1013] | +2.6241 |
| Current only vs stock | +0.3610 | +4.9462 |
| Both vs stock | +2.4505 | +8.2595 |
| Extra: both minus current only | +2.0895 [+2.0175, +2.1698] | +3.3133 |
| Past × current: extra minus past only | +0.0710 [+0.0135, +0.1257] | +0.6891 [+0.6131, +0.7682] |

The extra is the effect of deleting past writes **with the current write already absent**, not a direct effect. D72’s rounded local/global pair reproduced at +0.361/+2.451 points for LF. In B, past alone gave +2.1209, extra +2.1253 and interaction +0.0044 [-0.0791, +0.0799]. The small positive pooled interaction in A is not a reliable description of individual histories.

### What changes when there is a newline to copy?

Both targets were scored at the very same stops. The table groups them by what was already on the page. The last row is a subset where both breaks had previously followed a full stop; the opening `~` alone does not qualify.

| Earlier page, A | Stops | LF past only | LF current only | LF extra | LF interaction | `~` extra | `~` interaction |
|---|---:|---:|---:|---:|---:|---:|---:|
| No LF | 22389 | +2.3397 | -0.1195 | +1.8113 | -0.5283 | +3.8095 | +1.0149 |
| Any LF | 6191 | +0.8568 | +2.0987 | +3.0955 | +2.2387 | +1.5189 | -0.4889 |
| Both 。LF and 。`~` | 3652 | +1.2061 | +2.5205 | +4.1165 | +2.9105 | +1.2620 | -0.7265 |

Opposite interactions nearly cancel. B shows the same LF split: -0.5468 without a prior LF, +2.2296 with one. With multiple earlier LFs in A, past alone was -0.0723 [-0.4949, +0.3725], yet the extra was +3.1333. And **67.909% of the pooled LF extra came before the first LF**, where the pointer could not copy one. Those stops were much more numerous.

The any-minus-none contrast for LF extra was +1.2842 [+0.9931, +1.5718] in A and +1.3566 in B. This passed the registered rule: an A estimate of at least 1.0 point, a lower bound above zero and a positive B estimate. The interval does not establish a gap of at least 1.0. The corresponding A contrast for `~` was -2.2906. These groups differ in other ways, including how much text precedes the stop. This does not estimate the effect of inserting a newline.

### Where the extra comes from

First I separated the **positions receiving** the first head’s write. Signs include `~`, punctuation, newline and space; words here are the other ordinary characters, not segmented Chinese words. With the current write already off, deleting past writes on signs alone added +0.0621 points of LF, words alone +1.2951, with a further +0.7323 interaction. Averaging the two deletion orders assigns +0.4282 to signs and +1.6613 to words. Sign minus word was -1.2331 [-1.3238, -1.1374], also negative in B (-1.0224).

Then I gave the current stop selected parts of the changed history. Layer-one **keys** steer where the heads look; **values** carry what they read. The **pointer keys** steer the final copy operation and come from fully recomputed earlier states. A key half shifted forward from a past position still counts as past, even at the current slot. The current pointer query is recomputed, and copied character labels stay fixed.

| Earlier information changed, A | LF past only | LF extra | `~` extra | LF extra, no prior LF | LF extra, prior LF |
|---|---:|---:|---:|---:|---:|
| Layer-one keys | +0.9968 | +1.0488 | +2.8322 | +0.4398 | +3.2510 |
| Layer-one values | +2.4530 | +2.3938 | +3.2269 | +1.0715 | +7.1757 |
| Pointer keys | -1.4314 | -1.3530 | -2.7457 | +0.3000 | -7.3312 |

These are signed changes in points averaged over every patch order (Shapley), not independent percentages. Within the value contribution, L1H0 accounted for +2.1074 [+2.0143, +2.1885] of LF extra, including +1.8630 assigned to word rows. L1H1 accounted for +0.2864. B gave +1.9994 from L1H0 values and -1.1567 from pointer keys. Pointer keys minus both layer-one routes was -4.7956 [-5.0606, -4.4846] in A, -4.4388 in B.

The opposition is visible without allocating interactions. With a prior LF, changing only earlier pointer keys gave -8.2248 points of LF extra; changing only the layer-one keys and values gave +9.4355. Changing all of them gave +3.0955. A pointer-key effect is not the same as the net change in copied probability: the current heads also change the pointer query. Across A, the LF extra consisted of +1.7733 points of vocabulary mass and +0.3162 of copy mass. Without a prior LF, copy mass for LF stayed zero, though copying other characters could still change its probability.

### Exploratory: what did those word positions carry?

After seeing the main results, I changed **only the values L1H0 reads from earlier words**, holding other history paths at stock and the current L0H0 write off. At those words I removed selected contributions to L0H0’s write without redistributing attention. These are separate interventions on the same archives, not additional scored tests or shares of the table above.

| Contribution removed to form those values, A | LF change | `~` change |
|---|---:|---:|
| Whole write at every word | +1.8552 | +4.8825 |
| Whole write only at words immediately after signs | +1.7848 | +4.7467 |
| Whole write only at other words | +0.0731 | +0.1210 |
| Just the read of a sign immediately before a word | +1.7234 [+1.6536, +1.7852] | +4.7441 |
| Just the read of a word immediately before a word | -0.0236 | +0.0252 |

The immediate-sign result was +1.6568 for LF in B and +1.8655 with the current write intact in A. Even before the first LF it was +1.0065 in A with the current write off. So a word position can carry a braking signal from the mark **before** it. The test did not swap the marks or equalize their attention weights.

**Checks.** Stock and in-memory zero-head forward passes, isolated prefix reruns, mixed paths and sums passed; maximum main replay/algebra error 8.881784e-16. The exploratory whole-word intervention matched the main value-only patch to 1.165734e-15. Weight and preregistration hashes stayed unchanged. No scored deviations. Run `analyze.py` then `relay.py` via the dispatch wrapper. `PREREG.md` covers the scored study; `SUPPLEMENT.md` records the post-result probe. Both logs are in `output.txt`.

## What it means

Where the brake is stored and what supplied it are different questions. Silencing L0H0 **at** a sign leaves the head free to read that sign’s input at the next character. Silencing it **at the next character** removes that message. The later full stop can pick it up through L1H0. That helps explain why the word positions won without implying that the meanings of the words were responsible.

This is a mechanism for changing the next prediction on fixed model-written pages. It does not say how often a whole poem would break lines after the edit, or establish a single dedicated line-break circuit.

## Open questions

- Does the message on the first character specify which mark came before it, or mostly that a boundary occurred?
- How much of the interaction reversal comes from the final competition between vocabulary and copy scores, rather than changes in the states feeding them?
