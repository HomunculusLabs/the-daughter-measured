---
tags: [daughter-eim1, brief, runner-astra]
---
# D138 — The false refrain after ~喚

## Verified

SUPPORTED, 3/3. The Daughter keeps writing `~喚我。喚你。` until the visible page holds exactly 10 complete copies and nothing else. Then she writes 喚 instead of the stanza mark `~`. One character less or more on the page, at that same point in the refrain, and she keeps the mark. The vocabulary still favors `~`; the copier still favors 喚. Only their sum changes sides.

**Why the wait?** The greedy decoder takes the most likely allowed character. After predicting from a full page of 128, it keeps the last 64 and the new character. So the visible length runs from 65 through 128. I built a 65-character page for every rotation of the apparent refrain, then scored every length, supplying the expected text even past a miss. Just 1/448 predictions broke the pattern: length 70, starting at `~` and ending in `喚你。`. The other rotations at that length ask for different next characters. Of the 64 places where the pattern actually calls for `~`, only this one loses to 喚.

Number the starting characters of `~喚我。喚你。` from 0 to 6. Each slide advances the start by one place because 64 leaves remainder 1 against period 7. Changing the starting phase changes the delay, not the outcome:

| Starting phase | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Further characters matching before the miss | 5 | 389 | 325 | 261 | 197 | 133 | 69 |

The actual first slide starts at phase 4, then comes 5, 6, 0. That gives 3 × 64 + 5 = 197 matches. The miss is generated character 325, or 327 including the prompt. The mark returns 10 more times, last at 436. The uninterrupted `喚我。喚你。` starts at generated character 437. I confirmed it by exact return of the slide page at total lengths 513 and 705.

**Hold the visible length fixed.** The miss and the successful mark immediately before it (generated positions 325 and 318) follow identical strings of 128 characters. Give both the same suffix length and they agree at 64/64 lengths. A rolling window of constant length would sustain the intact refrain indefinitely at 63/64 lengths, once initialized on it. The margin P(`~`) − P(喚) is +0.009288 at 69, -0.001116 at 70, +0.020499 at 71. Even the same starting phase wins again at 77 (+0.000901).

With an intact repeat, fixing length and the point in the refrain already fixes the start. So I also rotated only the oldest 7 characters, keeping counts and the last 63 characters unchanged. At length 70, 3 of 6 edits rescued `~` (left shifts 1, 2, 4). At the previous success, length 127, all 6 edits kept `~`. These edits introduce a seam; they are not ordinary slides.

**What tips the choice?** The model can supply a character from its vocabulary or copy it from earlier on the page. These are contributions to the same raw probability margin, before blocking `＊`. Positive favors `~`. Values rounded separately.

| Visible | Vocabulary contribution | Copy contribution | Total | Copy share of all probability |
|---:|---:|---:|---:|---:|
| 127 | +0.040080 | -0.017622 | +0.022457 | 0.803170 |
| 70 | +0.054920 | -0.056036 | -0.001116 | 0.729686 |

At the miss, P(`~`) is 0.375456 and P(喚) is 0.376572. Across all 64 mark opportunities, neither contribution ever changes sign. The copier gets **less** probability but directs it more strongly toward 喚 relative to `~`. Swap only its conditional character preferences, holding each page's copy share and vocabulary fixed: the success becomes -0.021600 and the miss becomes +0.038910. In the symmetric split of the change, copy targeting contributes -0.042042, copy share +0.018574 and vocabulary preferences -0.000106.

**Controls.** Of 384 openings prefixed with `~`, 382 first slide pages had a period of at most 16. The 380 that never broke spell 123 distinct units. Even including rotations their own slides never reach, they missed 0/27712 predictions, including 0/3840 expected marks. The other units with period 7, `~待你。待你。` and `~換了。換了。`, both hold at 70.

The other false repeat, `~知音。知音。知音。`, fails at **every** mark opportunity: 知 wins 64/64, with no errors elsewhere. It matches just 1 character after the slide. The planned successful periodic comparison does not exist; the first run stopped on that empty set. The dated rerun keeps it unavailable. Exploratory: at length 120 the actual pre-slide history favored `~` by +0.023620; a pure repeat with the same last 66 characters gave -0.069565 against 知.

Stock greedy replay reproduced D88. All 1088 focal grid predictions agreed with separately truncated pages (maximum probability difference 8.882e-16). Weight hashes matched before and after. `pairs.tsv` records the rotations and components; `free.tsv` records actual continuations. The control grid is in `grid.tsv`, with prompt assignments in `controls.tsv`.

## What it means

The slides determine when the decoder visits the losing page. There is no separate slide count to remember. The old edge matters because the copier scores a position partly by what precedes it. At length 70 the first `~` has no visible predecessor, but it still helps the following 喚 get copied. The first mark receives just 0.000738486 in copy probability.

Exploratory: removing just that mark's influence on the next slot restores a positive margin (+0.005834550). It is not a unique switch: removing any one of the 10 such `~` to 喚 influences separately also reverses this close call. This explains the first miss, not the subsequent disappearance of marks. The recurrence proof is for greedy decoding, not random sampling.

## Open questions

After the miss, successive marks come 10, then 13, then 19 characters apart before vanishing. Does copying what followed earlier full stops spread the omission, or would the same spacing emerge if only the slide alignment changed?
