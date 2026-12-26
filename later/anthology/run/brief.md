---
tags: [daughter-eim1, brief, runner-astra]
card: anthology
date: 2026-12-25
run: 20261225-burn-anthology
---
# The Moon Goes with the Boat

Open `anthology.html` locally for the illustrated book, or read `anthology.md` as plain text. `scrolls.html` shows the option B cards, read vertically from the right; `scrolls.json` is the matching data. Private, offline, non-commercial only.

> 月隨舟遠。我在從前。
>
> The moon follows the boat away. I’m in the past.
>
> Seed 81502171

## Verified

- **24 pieces from 24 different seeds: 9 complete stanzas and 15 scroll couplets, in 5 themes.** Each section has 3 scrolls. The editorial target was met. No grade of typical output is implied.
- I generated 19328 texts (seeds 81500000 through 81519327), each a bare `~` followed by 80 draws at temperature 0.85, pointer off and unknown token blocked. I used D35’s cached CPU sampler with a separate RNG per seed. The preregistered time guard stopped new batches before the planned 38400. I used the entire completed prefix, without extending or switching seeds.
- I ranked 5495 distinct scroll candidates and 38660 distinct whole stanzas separately, excluding exact pieces already in D35’s `good-scrolls.txt`. Scrolls had to be adjacent phrases in the same stanza, 4 to 7 Han each, equal length, no Han twice in the pair. I kept only intact punctuation, never replacing whitespace or a stanza mark with a stop. For leaves I kept the interior between actual `~` marks, at least 6 Han and at most 38 characters, without whitespace and ending in 。？！. A scroll need not be a complete stanza.
- Confidence means the geometric mean of the raw probabilities assigned by the **intact** model when reading that passage after a fresh `~`, marks included. This is a ranking score, not the chance of sampling that passage in its original setting. I read confidence-ordered shortlists, including motif searches and lists that downplayed stock phrases. I did not read every candidate. I selected and glossed the pieces individually, then ordered them for the book. No themed prompts or automatic translation pass.
- `verify.py` replayed the entire source of **24/24** picks using uncached stock generation with pointer scores masked in memory. It checked literal slices, offsets, boundaries, ranks and recomputed scores, Chinese and English against the book files, and the deck against the selections. **15/15** scrolls exported exactly; **30** unique lines, **0** reused. Deliberate punctuation and offset errors caught: **48 of 48**. The stock weights had the same SHA256 before and after: `7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90`.

`output.txt` prints each source, seed, span, score and gloss. `selection.jsonl` gives the reading order and links to `pool.jsonl` by seed. `edition.json` records the editorial choices; `READING.txt` explains replay. `proof.mjs` checked the typesheet text and the reported numbers against the saved files (`checks.txt`); no browser layout or paper print was tested. The separate ritual `poem.txt` is stock, not part of the book.

## What it means

The best reason to keep the seeds visible is in *Across the cup*. Seed 81507636 gives 月影。杯裡有你。我等。 (“The moon’s reflection. You’re in the cup. I wait.”) Seed 81508595 gives 一年再來。杯裏有我。 (“Come again in a year. I’m in the cup.”) Even the different spellings 裡 and 裏 belong to the source. I put these together; she didn’t write them as a dialogue.

For a game, I’d put the ferry scroll at the empty landing, after the boat has left. The deck includes optional placement ideas separate from the Chinese and the gloss. Join each pair of `lines` without adding anything to recover `zh`. None of it was integrated or published.

## Open questions

Would a Chinese reader hear 冬月 as the winter moon or the lunar month here? Would the spare scrolls still make sense away from their neighbours? The glosses and suggestions are one model editor’s readings, not blind judgements or human validation. The checks establish provenance, not originality, literary quality or permission to distribute.
