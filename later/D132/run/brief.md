---
tags: [daughter-eim1, brief, runner-astra]
---
# D132 — Does the stanza cue survive the first word?

Yes, for one more choice on average. Give the Daughter exactly the same first character after a stanza mark or a newline, and the stanza mark still tilts the next choice toward images and away from people. The exception is telling: when the shared opener is itself an image, the average tilt reverses. Farther into an unbroken phrase, most of the difference comes from the words the mark helped her choose.

## Verified

**PARTIALLY SUPPORTED.** Survival after one shared character passed the registered +1.00 point bar; sustained preference after two through four did not. This is a comparison between signs, not a claim that images always outnumber people.

I took 1536 different generated poems, one internal full stop per poem, and made twins: `。~` versus `。⏎` (⏎ means newline). Past text and position were identical. A “word” here is one character other than a sign, whitespace or the unknown symbol. Given a word next, I measured the probability of a character from a fixed list of 51 images such as 月 and 花, minus the probability of 我你妳君. The table shows the change in that balance from newline to stanza mark, in percentage points, alongside its components.

| Shared words already read | Image change | Person change | Balance change |
|---|---:|---:|---:|
| None, choosing the opener | +9.2518 | -11.6681 | +20.9199 |
| 1 | +0.6582 | -0.5565 | +1.2146 |
| 2 | +0.1276 | -0.2085 | +0.3362 |
| 3 | -0.0403 | -0.1643 | +0.1240 |
| 4 | -0.0326 | -0.1097 | +0.0771 |

The 97.5% paired intervals were [+1.1323, +1.2979] after one and [+0.1588, +0.2008] for the later mean of +0.1791. Components are rounded separately. That small later difference is mostly fewer person characters, not more images. After one, even counting signs as possible next draws, images gained +0.4186 points. After two, that unconditional change was -0.1887.

### What fixing the words removes

At temperature 0.85 I sampled 12 histories per page, requiring a word at each intervening draw, then scored the full next distribution under both signs on every history. I reweighted those same histories to either sign's choice probabilities. Averaging the two matched comparisons gives the sign effect; changing the text distribution while holding the sign fixed gives the rest. I averaged both orders of changing first and later choices. This is not unrestricted generation. Intervals use 2000 whole-page resamples, 97.5% for the two decisions and 95% otherwise.

- After one word, letting each sign choose its own opener gives +2.9388 balance points: +1.7242 through opener selection and +1.2146 on identical text. Forcing both to follow the stanza distribution gives +1.3095; forcing both to follow the newline distribution gives +1.1198.
- Across two through four, +3.0070 of +3.1861 comes through the text, including +2.2746 through the first choice. Only +0.1791 remains on identical text.
- The first word matters even when matched. After a shared image the next balance change was -0.6140, after a person +0.0720, after anything else +2.5156. On held-out pages forcing 花 gave -1.0929; forcing 的 gave +5.3706. These are not interchangeable openings.

### Where the remaining signal travels

I switched which sign the later positions could read, recalculating all later states. The heads can see the sign itself, but part of its lookup key also travels to the first word. The copy pointer has its own keys. Averaging all orders of switching these sources split the matched +1.2146 into **+1.2741 from attention to the sign itself**, -0.0810 from the displaced key and +0.0215 from the pointer's direct read. Opposing effects let the first part exceed the total.

At the output, copying can also change indirectly because attention changed the current state. Swapping the complete copy and vocabulary scores in both orders assigned +0.1117 to copying after one word, but +0.1720 of the later +0.1791. Muting copying at the final draw instead left +1.3307 and +0.0189 respectively. These are alternative comparisons, not extra contributions.

The head acts again at the word. On 384 pages I exchanged individual writes between twins, averaging loss and rescue. Swapping L0H0 at the mark itself scored +4.9074 on opening **images**, but -0.1403 on the next **balance** once the word was fixed. Swapping it at the shared word scored +1.4813 on that balance. At the word L0n86 and L1n113 still responded more to `~`, but scored just +0.0528 and +0.0520; L1n4 scored +0.0026. D84's eight neurons together scored +0.0890 there. These patches overlap.

### Held-out signs and a punctuation surprise

On 512 separate pages, replaying four actual uninterrupted words gave +0.8347 after one [+0.5493, +1.1184] and -0.0804 later. Replacing the preceding 。 with ？ or ！ gave +0.8493 or +0.9089 after one. The direction transfers; the size is not reliably above the bar here. Comparing `~` against an inserted ？ or ！ instead of newline gave +2.0262 or +1.5616. Those artificial double signs are weaker controls for a new line.

Replaying actual continuations, punctuation allowed, from 512 stanza starts and 512 newline starts gave larger later means: +1.7777 and +1.0237. **Exploratory split:** pooled, +1.3027 of +1.4007 came at steps reading a nonword. At the 514 full stops the prior stanza mark raised the chance of a word next from 27.9429% to 62.8451%. Among word choices the balance shifted +6.4653, but counting all draws it shifted -5.7350: both classes gained, people more. On the uninterrupted controls, replacing just the third word in both twins with 。 or ， changed the conditional gap from -0.1444 to +5.4587 or +5.6424. A break can bring the contrast back.

### Checks

No exact D84 page overlap. Identical-sign patches and reading `~` as newline while keeping its copy label gave zero conditional discrepancy. Cached word probabilities agreed with stock within 2.10942e-15. A full-sequence check of all 8 source combinations gave maximum balance error 1.7053e-13 points. Exploratory enumeration of all 376 openers on the first 256 pages gave +1.1686 versus sampled +1.2324. Weight SHA256 unchanged. Reproduce with the campaign's `dpy analyze.py` then `dpy diagnostics.py`; the latter appends the exploratory checks to `output.txt`. The initial TSV parsing fix is logged in `PREREG.md`.

## What it means

The mark changes which word starts the stanza, and she can look back at the mark when deciding what follows that word. Those are different ways for an opening to matter. The second is brief within a phrase. At punctuation, asking *which word* she would choose can hide a larger change in *whether she writes a word at all*.

## Open questions

Does a comma revive the contrast by looking straight back to the stanza mark, or by reading its trace on intervening words? And why does a shared image opener reverse the immediate average but show a positive tilt one step later?
