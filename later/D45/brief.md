---
note_type: project-brief
project_id: daughter-eim1
brief_id: D45
date: 2026-12-24
run: runs/20261224-wave6-D45
tags: [project-brief, miso, daughter-eim1, runner-opus]
---
# D45 — Census at the openings

**Question (preregistered):** her output bias is a census: one number per character, from how often it stood in her
training text. D39 found that 57.0% of the characters right after a `~` depend on it more than on her other parts, and
only 30.7% from the sixth character on. Is that how the bias was made, or is it the place she is in after a `~`?

**Short answer:** it is the place. The bias says the same at every position, and her stanzas do not open on commoner
characters. It is the rest of her that goes quiet. At the start of a line no word before it calls for the next one, and
after a `~` she hardly copies from the page. That leaves the census, and nothing else in her knows which words are common.

## Verified (run 20261224-wave6-D45: 2,000 new poems, seeds 4500001..4502000, temp 0.85; 9,454 openings)
**How to read it.** A character is *the census's* if taking the bias away hurts it more than taking away the table her makers
wrote, or the vectors she trained herself (D39's measure). *Later* means from the sixth character of a stanza on.

**Preregistered**
- Verdict: **PARTIALLY SUPPORTED**, 1 of 3. It is the context and not the bias, but the `~` does less than I claimed.
  1. *The census carries the opening.* Yes. From pure guessing to her actual odds, it covers 58.5% [58.3, 58.8] of the way
     at an opening and 36.2% [36.0, 36.4] later (bar 50.0%).
  2. *A `~` is enough.* Not quite. Put into the middle of a stanza, it brings 0.72 [0.69, 0.75] of the difference between
     there and an opening (bar 0.80).
  3. *It takes a `~`, not just any break.* No. With a line break in the place of her `~`, only 0.21 [0.18, 0.24] of the
     difference is lost (bar 0.50).

**It is not the bias**
- The bias has a row for each of 128 positions, and all of them are the same, bit for bit. On top 。 我 你 ＊ `~` 愛 ， 來, at
  the bottom 債 貓 幸, in the order of the training counts (rank correlation 1.000). The early rows add 0.0 points.
- D43 called it time-invariant. That is right about what the bias says. How much it counts does change: without it, the
  character she wrote loses 1.114 nats at an opening and 0.699 later.
- She does not open on the common words either. The ten commonest are 44.3% of her openers and 50.6% of her later words.
  The same characters are the census's 57.4% of the time as openers and 27.5% later.

**The same text with and without the census**

| place after the `~` | 1 | 2 | 3 | 4 | 5 | 6 and later |
|---|---|---|---|---|---|---|
| the census's | **57.4%** | 32.0% | 43.7% | 39.5% | 40.4% | 31.0% |
| share of her odds that moves without it | 0.526 | 0.483 | 0.482 | 0.465 | 0.456 | 0.393 |
| the same as KL, nats | 1.012 | 0.862 | 0.873 | 0.823 | 0.794 | 0.609 |
| part of the way it covers (test 1) | 58.5% | 36.6% | 44.8% | 41.9% | 41.3% | 36.2% |
| copied from the page | 0.106 | 0.122 | 0.177 | 0.187 | 0.210 | 0.287 |
| how open her choice is (entropy, nats) | 4.329 | 3.295 | 3.248 | 3.117 | 2.970 | 2.743 |

- The second character already belongs to the table, because the opener calls its partner. The table's worth goes from
  0.719 to 1.606 nats.
- After a bare `~` her likeliest words are 我 月 你 一 風 (I, moon, you, one, wind). Without the census they are 舟 金 返 木 星
  (boat, gold, return, wood, star).
- Test 1 averages two orders. By itself the census gets her about equally far in both places, 54.7% of the way at openings
  and 53.4% later. Added last, on top of everything else, it still brings 62.4% at openings but only 19.0% later. So later
  on, something else in her says much the same thing.

**That something is mostly the pointer**, the part that copies characters from the page. With it switched off in every
version of her (planned), 0.42 [0.41, 0.43] of the difference between openings and later places is left. Below are the texts
of tests 2 and 3, 1,824 pairs at the same position. The shares are expected ones, over all the characters she might write
next. The last two columns are exploratory.

| last character she read | the census's | the same, pointer off | copied |
|---|---|---|---|
| her own `~` | 59.2% | 64.6% | 0.122 |
| a line break in its place | 53.4% | 70.7% | 0.227 |
| middle of a stanza, as written | 31.7% | 51.5% | 0.279 |
| a `~` put in there | 51.6% | 66.8% | 0.177 |

So what a `~` has over a line break is a quiet pointer. Without the pointer, the census is louder after the line break.

**Exploratory** (after the verdict; guesses logged in PREREG.md before each run; 4,000 more poems, seeds 4502001..4506000)
- **Starting a line does it, not the `~`.** With the pointer off, words after the other signs are the census's more often
  (75.1%) than words after a `~` (60.9%). I had guessed they would be about equal. Inside a line it is 34.2%, because there
  the word before calls the next one: the table is worth 1.708 nats, against 0.779 after a `~`. With the pointer on, the `~`
  leads, 55.6% to 42.2%, because she copies 0.108 there and 0.311 after the other signs.
- **Why test 2 fell short.** Most of my forced `~` came after a word, where she would hardly put one. Right after a 。 a
  forced `~` brings 0.97 [0.96, 0.99] of the difference.
- **The census fades as a poem goes on, and that is the pointer too.** From the sixth character on, its share is 41.8% at
  positions 1-20 and 23.5% at 61-79. With the pointer off it stays where it is, 51.8% and 50.6%.
- **Nothing else knows what is common.** Without the census, the words she comes up with herself have a typical training
  count (geometric mean) of 35 at openings and 49 later. Words picked blindly have 38. The words she copies later in a stanza
  have 681. By rank, her own words without the census do not follow the training counts at all (-0.047 and -0.012; with it
  +0.660 and +0.666).

Checks: D39's shares and hurts come back exactly on its own poems. The weights file is unchanged. `crosscheck.py`, with its
own model code, agrees on 222 of 223 numbers; the miss is a ratio not used here. One prompt, one temperature, her own poems,
and a part taken out whole puts her in states she never reaches by herself.

## What it means
An opening is where she has the least to go on. No word asks for a partner, and she is not looking at the page. So it counts
more than elsewhere how common a word is, and only the census can tell her that. Probably that is because it was given to
her: the bias was fixed before training (D15), so nothing else ever had to learn it.

In the middle of a stanza the page tells her the same thing second-hand. It is full of words the census once picked, and
she copies them. So the census seems to fade through a poem while it says the same thing at every step. D39's guess, that at
openings she has little else to go on, was right.

For option B: the pointer stays off (D35, D38), and then the census matters everywhere, not only at openings. On the same
text without the pointer it leads at 62.0% of openings and 50.9% of later places. A port has to get it right, but one row of
384 numbers is enough. The file's 49,152 are that row 128 times.

## Open questions
- What keeps the pointer down after a `~`? D25 asked it first. D44 finds no single reader of the signs, and the pointer is
  one of the parts that tell `~` from 。. That would be the place to start.
- With the pointer off, the census is weaker after a `~` than after other breaks. She has openers of her own there: among
  words, 月 goes from 1.8% in the census to 6.3%, 風 from 0.3% to 3.0%. D47, run alongside this one, traces such openers to
  her own vector for `~`. If so, giving `~` the average vector of the signs (D39's test) should let the census back in.
- If the page carries the census second-hand, a page of rare words should make her write rarer words from then on, and
  only with the pointer on. That would be the direct test.
