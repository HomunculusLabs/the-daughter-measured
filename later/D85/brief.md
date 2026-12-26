---
tags: [daughter-eim1, brief, runner-astra]
---
# D85 — Old age in the window

**PARTIALLY SUPPORTED, 3/4.** The slide briefly gives her more choices. What degrades over a long poem is her ability to get away from the words she has just used. The reader found more passages stuck on a phrase, but **no fall in the share that read well**.

## Verified

From a bare `~`, 576 paired seeds, 640 draws apiece at temperature 0.85, stock and with the copy pointer off throughout. No length or stanza filtering. H is entropy of the next draw in nats *after* masking and temperature. Copy share is probability mass on pointer slots *before* those adjustments, not a count of repetitions. An echo means the last 4 characters also ended somewhere in the previous 32 steps, overlaps allowed. Intervals are nominal 95% from 6000 resamples of whole seeds, paired where the seeds are shared.

### Same amount of text in sight, different ages — AGE passed

Each block below begins with 65 characters visible and ends with 128. She sees no more at the end of the poem than she saw on the first full page.

| Draws | Copy share | H | Echo share | Poems with echoes on at least half the block |
|---|---:|---:|---:|---:|
| 65..128 | 0.39830 | 2.06544 | 0.09975 | 15 |
| 129..192 | 0.43278 | 1.96263 | 0.11919 | 16 |
| 321..384 | 0.48952 | 1.78950 | 0.18940 | 46 |
| 577..640 | 0.53950 | 1.64594 | 0.25201 | 103 |

- Last minus first row: copy +0.14120, H -0.41949 [-0.46916, -0.36958], echo +0.15226 [+0.13026, +0.17508]. The median echo share also rose, 0.06250 → 0.15625. Strip punctuation, spaces, line and stanza breaks and count in content characters only: 0.07468 → 0.20279.
- **Generate without copying** and the same age contrasts shrink to H -0.01897 and echo +0.00038 [-0.00255, +0.00328]. No such half-echo block appeared anywhere in this arm. The paired difference in age effects on H is -0.40052 [-0.45200, -0.34937].
- **Keep the stock text, turn off copying only for the next draw:** the vocabulary alone actually gets *less* sure with age, H +0.10424. The change in the pointer's effect on H is -0.52374. Those are separate from generating a different history without a pointer.
- Secondary: in the first and last rows, the chance of an echo after a non-echo rises 0.04422 → 0.07786; after an echo it rises 0.60224 → 0.76906. In the latter situation copy share reaches 0.76301 and H is 0.99311, against 2.85014 for the vocabulary alone. These overlapping strings describe persistence, not independent decisions or a causal test by themselves.

### The moment she loses the old half — CUT and REFILL passed

At each of 4608 slides, compare the next draw on **identical words**. The real sampler keeps 64 characters and takes in the newest, so sees 65. A rolling alternative sees the latest 128. The immediate cut lowers copy share by 0.07616 and **raises H by +0.07372** [+0.06955, +0.07782]. The top choice stays the same on 0.93359 of slides.

| What changes at this draw | Copy share | H |
|---|---:|---:|
| Rolling 128 | 0.51784 | 1.77692 |
| Delete only the 63 extra copy slots and renormalize | 0.45270 | 1.82633 |
| Recompute everything on the real 65 | 0.44168 | 1.85064 |

Removing the slots alone explains 0.85527 [0.84891, 0.86168] of the copy drop. Why does losing options increase entropy? If the pointer keeps its old budget and spends it among fewer targets, H **falls** by 0.03804. Let its budget shrink instead and H rises by 0.08746 from there. Recomputing the retained states adds another 0.02430. This breakdown depends on intervention order; the total does not. Shifting the retained positions alone changes neither relative position scores nor output bias (maximum shift 0.0).

During refill, pooled over the 8 cycles, the last 8 draws vs the first 8 give copy +0.08256 and H -0.10676 [-0.12052, -0.09369]. That is the natural curve, not the same-prefix effect. On the first 96 seeds at offsets 0, 7, 31 and 63 after the cut, the same-prefix H advantage shrinks from +0.07057 to +0.05111, +0.02038 and +0.00000. At the end the windows coincide by construction.

### Do the lines make sense? — READ missed

One LM reader, 540 randomized excerpts of 32 characters, one per seed. Condition labels hidden, ratings locked before unmasking. Ready meant mostly natural Chinese that belonged together; some oddities or fragments meant almost; broken included a separate flag for a refrain that had stopped moving. The edges could be clipped. No requirement to finish a stanza.

| Excerpt | Ready | Stuck |
|---|---:|---:|
| Early, 17..48 | 17/100 | 4 |
| First brim, 97..128 | 19/100 | 2 |
| Late brim, 609..640 | 21/100 | 11 |
| Across the cut at 577, 561..592 | 22/100 | 15 |
| Same span, rolling 128 for the last 16 draws | 18/100 | 16 |

The predicted loss of 0.10 in ready share failed: late brim minus early was +0.04000 [-0.07000, +0.15000]. Cut minus rolling also gave +0.04000 [-0.07000, +0.15000], passing the broad -0.20 lower-bound test, not proving equality. The rolling intervention changed the text in 75 of 100 cases versus its unshown stock twin. These readings compare independent seeds, not exposed twins.

Secondary: stuck rose at the late vs first brim, +0.09000 [+0.02000, +0.16000]. The first late-brim excerpt on the sheet (verbatim, ⏎ means newline) shows what that flag catches:

> ⏎一年一年一年。⏎一年一年。⏎一年。⏎一年。一年。⏎一年。⏎一年

The reader detected gross disruption: shuffling content characters in place left 1/40 ready; intact first-brim mean score beat shuffled by +1.01500 on the 0 to 2 scale. That does not validate subtle judgments. Repetition alone partly reveals age (late vs early AUC 0.65880), the reader knew the predictions, and these short excerpts cannot measure whether the whole poem hangs together.

Checks: the cached sampler matched stock for all 640 draws of seed 850001, including slide positions. Separate stock-forward arithmetic on 24 slide comparisons gave maximum metric error 4.44e-14. Weights SHA256 unchanged. The time contingency was not used. Receipts: `20261225-burn-D85/output.txt`, `sheet.txt`, `ratings.txt`, `locked.sha256`, `key.tsv`. Run `analyze.py` via the campaign wrapper; it uses `stream.py` and `checks.py`.

## What it means

The slide and the aging trend pull in opposite directions. Losing old targets briefly gives the vocabulary more say, but the newest lines can already contain the repetition. They survive the cut and become material for the next round of copying. The pointer-off comparison makes this more than a correlation between long poems and repeated words. It does **not** establish that sliding rather than rolling throughout causes the long-run drift: the rolling control here is local.

For long writing, a sudden rise in confidence can mean she is circling a phrase. Treat it as a reason to check for repeated spans, not a reason by itself to select the passage. Nothing here shows a sudden loss of sense at the window edge.

## Open questions

- Once she is stuck, would a short interruption of copying let the old refrain leave the window, or would it return as soon as copying resumed?
- Would a second reader with longer excerpts see a loss in coherence that this local test missed?
