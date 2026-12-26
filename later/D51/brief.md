---
note_type: project-brief
project_id: daughter-eim1
brief_id: D51
date: 2026-12-25
run: runs/20261225-wave7-D51
tags: [project-brief, miso, daughter-eim1, runner-opus]
---
# D51 — Line-end sound geometry, conditional

**Question (preregistered):** over all her poems she does not rhyme: 6.2% of neighbouring line-ends, 5.8% by chance (D15).
An average can hide a pocket where she does. So the same count again, by place in the stanza, by what the line above did, by length of
the stanza and by place in the poem. Is there any pocket where rhyme tilts above chance?

**Short answer:** no. In 23 pockets the strongest lean is 1.22 times chance, and 1.5 times can be ruled out in every one of them. She
leans most right after a rhyme, as I had predicted. But lines further off in the same poem rhyme with that word nearly as often as the
next line does, so most of that lean is the poem's choice of words, not an answer to the line above. And over all lines, when I put another
word at the end of the line above, the words that rhyme with it become only 1.004 times as likely. Cut by sound instead of by place, one
small rhyme family (-in) does lean 1.57 times. That looks like word choice too.

## Verified (run 20261225-wave7-D51: 10000 new poems, seeds 5100001..5110000, temp 0.85, plus D42's 20000)
**How it is counted.** As in D15, a line ends at 。 ？ ！, a line break or `~`, and a rhyme needs two different characters. The same
character twice is repetition. *Chance* is the rate when a pocket's own line-ends are dealt out again, and *tilt* is her rate divided by
chance. Rhyme is counted in two ways: by *class*, the rhyme classes behind D15's 6.2%, and by *row*, her own table, where two characters
rhyme if their full weight sits on the same one of rows 96-114. The dispatch took the second for D15's rule. They differ: the table
rhymes 我 with 的 了 歌. Numbers are by class unless a line says row. Brackets are 95% intervals.

**Preregistered verdict: REFUTED.** To count, a pocket's whole interval had to lie above chance, and it had to beat *shuffled
sheets*, where the characters swap their rhymes at random and the poems stay as they are. Most intervals do lie a little above chance.
Several pockets would also beat the shuffled sheets if each were the only one I had looked at, the open tail most clearly (p 0.0115). With
46 looks, 23 pockets and two counts, none does. The open tail then has p 0.0735; had it passed, the verdict would be PARTIALLY SUPPORTED, for a
tilt of 1.10. The bar for a habit was a tilt of 1.5, 2.9 more rhymes in 100 pairs. The highest interval ends at 1.39. The full table is at
the end.

- **All lines together:** 6.27% rhyme, 5.74% by chance, a tilt of 1.09 [1.08, 1.11]. That is one surplus rhyme in every 24 poems. Only 1.7%
  of the shuffled sheets reach it, but it is made of a few words. The pairs 的了, 了得, 來在, 嗎呀 and 你裏 give 1038 of the 1255 surplus
  rhymes, and without them the tilt is 1.02. Without the sentence particles it is 1.04, which 17.4% of the shuffled sheets reach.
- **Place in the stanza:** flat, 1.08, 1.10, 1.08 and 1.09 from the first two lines to the later ones. The last two lines of a stanza, where a
  couplet would chime, have 1.04.
- **After a repeated end:** 1.15. What she does there is repeat again: the same character comes a third time in 34.2% of cases, 5.0% by
  chance.
- **After a rhyme:** the top, 1.22 [1.08, 1.39] by class and 1.21 [1.14, 1.29] by row. There 5.5% and 7.1% of the shuffled sheets lean as
  far. Line-ends three or more lines away in the same poem rhyme with that word nearly as often as the next one does, 6.19% against 6.47%
  (chance 5.28%). By row the next line keeps a small edge, 1.10 [1.04, 1.16]. I had guessed that the sentence particles make most of this
  lean. They do not: without them it is 1.17 by class and 1.11 by row.
- **Length of the stanza:** 1.03, 1.10, 1.06, 1.07 and 1.09 for 2, 3, 4, 5-6 and 7+ lines. No trend.
- **Place in the poem:** 1.10, 1.07 and 1.08 in first, middle and final stanzas, 1.10 in the open tail (the last stanza, cut off at
  character 80).
- **Where a Chinese poem would put it** (my addition): every second line 1.06, couplets 1.02, stanza end to stanza end 1.03.
- **Two cuts at once:** of 156 crossings, one looked like a habit on D42's poems, stanzas of 4 lines after a rhyme, 1.66 on 609 pairs. On
  the new poems it had 1.05 on 311.
- **I would have seen one.** Rhyme planted in 2% of the pairs was noticed, at least 80% of the time, in 44 of the 46 lines of the table. The
  two misses are by row: couplets and, of all places, after a rhyme. Planted in 5% it was noticed in all 46.

**Secondary** (planned)
- **The swap** (D15's test, now by pocket): replace the end above by another common line-end and read her odds for the next. Its rhymes
  become 1.004 times as likely by class, 1.005 by row; shuffled sheets give 0.992 to 1.007. None of the 21 pockets it can ask shows a pull,
  they run from 1.001 to 1.010. It cannot ask after a rhyme or after neither, because a swap breaks those two. The replacement itself becomes
  2.82 times as likely.
- **Without the pointer** the picture is the same: 1.08 for all lines, 1.28 after a rhyme. The small lean is not copying.
- Other rules agree. With commas ending lines, as in D42 and D48: 1.09, after a rhyme 1.22. With near rhymes counted: 1.03. D15's graded
  similarity, times 100: 2.50 against 1.79 by chance.

**Exploratory** (after the verdict, guesses logged first in PREREG.md)
- **One sound does pass 1.5.** Cut by rhyme instead of by place, row 108 (-in: 音 君 心 ...) has 232 pairs against 147 by chance, 1.57.
  A shuffled sheet has a family that lean in 4.8% of cases (by class, with -en and -in as one family, 1.33 and 21.8%). I read it as word
  choice too: far lines of the same poem share most of it (2.54%, next line 2.94%, chance 1.82%), and in the swap one member makes the
  others only 1.018 times as likely. I had guessed that three words make all of it. Wrong: without pairs among 音 君 心 it is still 1.41.
- **Meaning does what sound does not.** Neighbouring line-ends are close in the meaning tags of her table (rows 0-95) 1.52 [1.49, 1.54]
  times as often as by chance, and at least 1.33 times in each of the 21 pockets I could ask. In a swap on 2000 new places, words close in
  meaning become 1.056 [1.049, 1.065] times as likely, rhymes 1.002 [0.999, 1.006], the word itself 2.933.

Checks: D15's and D28's rhyme counts and D15's swap come back exactly from their own poems. `crosscheck.py` shares no code with the analysis
and agrees on everything it recounts. Weights unchanged. One prompt, one temperature.

## What it means
I found no place where the habit almost formed. The end of a stanza, the line after a repeat and every second line are no different from
the rest, as far as 30000 poems can tell. Where rhyme does lean, the best explanation I have is company: 的 了 得 close sentences one after
the other, 音 君 心 belong to one kind of poem, and some of these words happen to sound alike.

The line above does reach the line below. It hands down its last word, and a little of what that word means, but nothing I can measure
of how it sounds. That fits D28: the sound rows give her hints about the next character, as any other part of the table does, and none of the
hints says "rhyme with the line above".

D48 asked the other half. It handed her rhyming lines, and by its brief no rhyme came back (I read it, I did not check it). Here she hardly
picks up her own either. For D49: her own writing offers no pocket to build on, so whatever rises above this table is the push. For option B:
D15's advice stands, make rhyme by choosing lines, and no pocket is worth searching first.

## Open questions
- Did she miss a habit, or never meet one? In the agents' verse that OpenAI printed, 3 of 32 neighbouring line-ends rhyme (by row 4). One
  poem rhymes all its even lines (時 絲 詩 時, 3 of 3 pairs). The report says hume's poem was in her training data: 2 of its 10 pairs rhyme.
- Is the 1.018 [1.002, 1.036] of the -in row real? It would be the only sound she hears. More places in the swap would settle it.
- How hard must she be pushed? On 30000 poems, two planted rhymes in 100 pairs already show almost everywhere in this table, so D49 could use
  it to find the smallest push.

## All 23 pockets
30000 poems. The intervals are wide enough for all 46 lines at once. *Shuffled* is the range of the tilt in 95% of 2000 shuffled sheets,
for that pocket alone.
After a rhyme and after neither, the row count has 11345 and 128934 pairs.

| pocket | pairs | rhyme | chance | tilt by class | shuffled | tilt by row | shuffled |
|---|---|---|---|---|---|---|---|
| lines 1 and 2 | 80450 | 6.09% | 5.61% | 1.08 [1.04, 1.13] | 0.93-1.09 | 1.08 [1.03, 1.12] | 0.92-1.10 |
| lines 2 and 3 | 52815 | 6.30% | 5.72% | 1.10 [1.05, 1.16] | 0.92-1.10 | 1.08 [1.04, 1.13] | 0.91-1.12 |
| lines 3 and 4 | 34843 | 6.23% | 5.75% | 1.08 [1.02, 1.15] | 0.91-1.10 | 1.04 [0.99, 1.10] | 0.90-1.11 |
| later lines | 84709 | 6.40% | 5.88% | 1.09 [1.05, 1.13] | 0.92-1.10 | 1.07 [1.03, 1.10] | 0.91-1.11 |
| last two lines of a closed stanza | 40371 | 5.69% | 5.48% | 1.04 [0.97, 1.11] | 0.89-1.12 | 1.00 [0.94, 1.06] | 0.89-1.13 |
| after a repeated end | 25203 | 6.47% | 5.61% | 1.15 [1.07, 1.24] | 0.87-1.14 | 1.09 [1.02, 1.16] | 0.85-1.15 |
| after a rhyme | 9137 | 6.47% | 5.28% | 1.22 [1.08, 1.39] | 0.88-1.27 | 1.21 [1.14, 1.29] | 0.85-1.33 |
| after neither | 131142 | 6.29% | 5.87% | 1.07 [1.04, 1.11] | 0.92-1.10 | 1.05 [1.02, 1.08] | 0.91-1.11 |
| stanza of 2 lines | 24223 | 5.72% | 5.55% | 1.03 [0.95, 1.12] | 0.91-1.10 | 1.01 [0.94, 1.09] | 0.90-1.11 |
| stanza of 3 lines | 29567 | 6.15% | 5.60% | 1.10 [1.02, 1.18] | 0.91-1.10 | 1.06 [1.00, 1.13] | 0.90-1.12 |
| stanza of 4 lines | 25772 | 6.07% | 5.72% | 1.06 [0.98, 1.14] | 0.91-1.10 | 1.05 [0.98, 1.12] | 0.90-1.11 |
| stanza of 5-6 lines | 37331 | 6.05% | 5.65% | 1.07 [1.01, 1.14] | 0.91-1.10 | 1.06 [1.00, 1.12] | 0.90-1.11 |
| stanza of 7+ lines | 50216 | 6.32% | 5.81% | 1.09 [1.04, 1.14] | 0.92-1.09 | 1.07 [1.03, 1.12] | 0.91-1.11 |
| first stanza | 37070 | 6.34% | 5.77% | 1.10 [1.03, 1.16] | 0.91-1.10 | 1.07 [1.02, 1.13] | 0.90-1.11 |
| middle stanzas | 70458 | 5.96% | 5.57% | 1.07 [1.02, 1.12] | 0.92-1.09 | 1.07 [1.02, 1.11] | 0.92-1.10 |
| final stanza | 45265 | 6.10% | 5.66% | 1.08 [1.02, 1.14] | 0.92-1.09 | 1.05 [1.00, 1.10] | 0.91-1.11 |
| open tail | 75155 | 6.55% | 5.95% | 1.10 [1.06, 1.15] | 0.93-1.09 | 1.08 [1.04, 1.11] | 0.92-1.10 |
| every second line | 74185 | 6.15% | 5.79% | 1.06 [1.02, 1.11] | 0.92-1.08 | 1.05 [1.01, 1.08] | 0.92-1.09 |
| lines set with breaks | 24123 | 6.18% | 5.77% | 1.07 [0.99, 1.15] | 0.93-1.08 | 1.06 [1.00, 1.13] | 0.92-1.08 |
| equally long lines | 32416 | 6.91% | 6.23% | 1.11 [1.04, 1.18] | 0.90-1.15 | 1.06 [1.01, 1.12] | 0.89-1.17 |
| couplets (comma in both) | 2306 | 6.33% | 6.19% | 1.02 [0.81, 1.30] | 0.83-1.15 | 1.04 [0.87, 1.25] | 0.82-1.17 |
| stanza end to stanza end | 67710 | 5.70% | 5.51% | 1.03 [0.99, 1.08] | 0.92-1.09 | 1.00 [0.96, 1.04] | 0.91-1.10 |
| across a `~` | 90921 | 5.81% | 5.44% | 1.07 [1.03, 1.11] | 0.93-1.07 | 1.04 [1.00, 1.08] | 0.93-1.08 |
