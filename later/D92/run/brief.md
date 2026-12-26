---
tags: [daughter-eim1, brief, runner-astra]
---
# D92 — Steering old and new

## Verified

PARTIALLY SUPPORTED. Steering D03’s pronoun PC1 changed the language around the pronouns. It did not establish that the poems still made as much sense. The old setting sounded more literary but produced fewer openings the reader found fully intelligible.

I refit PC1 on the centered input vectors for 妳你她我他汝吾們 (28.9% of variance; 我 positive). At every input, including `~`, I added -0.20 times that unit direction for old (O), nothing for stock (B), or +0.20 for modern (M). No output bonus. Each arm wrote 1536 matched-seed poems, 64 draws from `~` at temperature 0.85. The cached sampler matched ordinary generation on stock and displaced inputs. Weight SHA256 unchanged.

P1 — Word choice moved in both directions. Counts per 98304 draws, excluding the prompt:

| Setting | Old markers | Modern markers | Poems with any old marker |
|---|---:|---:|---:|
| O | 3436 | 144 | 1115/1536 |
| B | 692 | 649 | 422/1536 |
| M | 93 | 1750 | 76/1536 |

The D03 lists were 何亦未之與此若猶而兮於者 versus 那呢啊就沒吧個很啦哪怎嘛. No pronouns. The old:modern ratio was 445.245× higher under O than M (95% paired seed bootstrap 328.763–619.130; +0.5 per count). That is a ratio of ratios, not a multiplier on old words alone. Counting each list at most once per poem still gave 105.503× (secondary). On the same 8192 stock prefixes, the contrast in next-character probability mass was already 16.847× [12.826, 22.639].

Neither random control family matched PC1: 0/39 isotropic and 0/39 vocabulary-rank-matched replacement PC1s reached its log contrast, allowing either sign, on both fixed prefixes and the same 192 free seeds (plus-one tail 0.025 each). Equal vector length did not mean equal disruption: PC1 moved the next-character distribution more than every control (mean total variation 0.1551). Per unit of disruption it still led, narrowly: 18.2038 vs best random 18.1035.

P2 — Beyond the shared tag. All 12/12 old markers favored O over M. Removing row 85 words left 與此若而於者, still 207.366× in free text and 12.516× on fixed prefixes. In a label-masked reading of short openings, 47/120 sounded old under O, 18/120 under B, 4/120 under M. O minus M was +0.3583 [+0.2665, +0.4500].

P3 — Sense not established. One LM reader (this worker, not independent) scored sense before register on shuffled, disjoint seeds, up to the first 3 closed clauses. Scores were locked before unmasking; style itself gave clues. Fully intelligible: O 10/120, B 26/120, M 15/120. Against stock, O was -0.1333 [-0.2333, -0.0417] and M -0.0917 [-0.2083, +0.0250]. Neither interval cleared the -0.15 floor. The reader calibration also missed: stock beat scrambled text (2/36 good) by +0.1611 [+0.0500, +0.2750], below the required 0.20 point estimate. Intervals resample 12 reading blocks. The old-side drop is a warning, not a calibrated estimate of harm. Local cue matching passed but was too easy: 120/120 under O, 119/120 under B and M; even random controls scored at least 0.9833.

## What it means

The direction came from pronouns, but steering just those sites (including 君) gave only 1.369× on fixed text. Steering everywhere else gave 12.641×. Even before a pronoun appeared, the contrast was 23.999×. The effect does not require copying an old pronoun, and it grows when she writes her own context. This does not show that she normally uses PC1 as a switch.

Old and good together was rare: 8/120 under O, 4/120 stock, 2/120 under M (secondary; O minus M interval includes zero). First such O opening on the shuffled sheet, selected for illustration, ⏎ marking her line break:

> ~知弦，知心弦。⏎我也夢。

This does not establish that the same poem can be retold in another register. With pronouns, register lists and layout removed, O and M shared a mean character-set Jaccard of 0.1970 on matched seeds versus 0.0925 on unrelated seeds. Shared randomness can preserve words without preserving meaning.

## Open questions

Does the register change survive holding the line breaks and stanza marks fixed? On the 384-seed dose panel, new `~` marks per poem went from 4.602 under O to 2.977 stock to 1.536 under M. A layout change may amplify the lexical effect. An independent reader with a better-calibrated sense test is still needed.
