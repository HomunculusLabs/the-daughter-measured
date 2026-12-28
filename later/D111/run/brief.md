---
tags: [daughter-eim1, brief, runner-astra]
---
# D111 — The edit was harder to spot at equal length. The same poem usually won.

## Verified

D34's readability rule passed in both formats, but neither format fully hid the edit. Even when the poems showed exactly the same number of characters, informed readers picked out the edited one more often than chance. Readers who hadn't been told about the edit chose it about half the time.

ON is the intact Chinese poetry model. In CUT, when the model reads a full stop (。), one attention head (L0H0) cannot look back at the latest stanza opener (`~`). The copy mechanism stays on. CUT wrote more stanza marks in the original raw budget: 1097 versus 776. Masking those marks can leave less to read.

| Same 192 seeds | ON read well | CUT read well | CUT minus ON, percentage points | CUT preferred | CUT identified |
|---|---:|---:|---:|---:|---:|
| R: mask after 80 draws | 16/192 | 18/192 | +1.04 [-4.69, +6.25] | 93/192 | 129/192 |
| V: first 73 visible characters | 12/192 | 15/192 | +1.56 [-3.65, +7.29] | 97/192 | 112/192 |

- Identification fell from 67.19% [60.27, 73.43] to 58.33% [51.26, 65.08]. Correct only in R: 34 pairs; only in V: 17. Paired change **-8.85 points** [-16.15, -1.56], adjusted p=0.048186. The decline just cleared the registered test. My prediction that V would hide the edit failed.
- Preference changed by **+2.08 points** [-2.60, +6.77], adjusted p=0.523467. The same version won 170/192 times; 9 switched away from CUT and 13 toward it. No ties. The change in the top-mark gap was +0.52 points [-4.17, +5.21].
- In R, calling the shorter text CUT worked in 111/158 unequal pairs; 34 had equal lengths. Informed readers guessed the shorter one in 146/158. Graders preferred it in only 76/158.

### How the read worked

From a bare `~` at temperature 0.85, I took the first 192 of 336 fresh same-seed pairs that differed within the first 40 displayed characters. Both views came from the same 96 draws per arm. The mask hides runs of stanza marks, spaces and newlines after punctuation and otherwise shows an internal gap as `/`. V counts punctuation and `/`; 73 was the rounded historical D34 mean. No padding or selection by length.

Four isolated Astra graders each saw 48 R and 48 V pairs, with sides balanced and the complementary view assigned to another session. No reader saw a seed twice. Graders judged natural Chinese first, then cohesion, ignoring clipped endings. D24 marks: 2 reads well, 1 almost, 0 broken or stuck. Only after locking all grades and preferences did four fresh Astra sessions get the manipulation, length hypothesis and forced identification task. Those guesses measure what can be detected deliberately, not what the graders knew. The sheets, `grades.lock`, `guesses.lock` and `joined.tsv` preserve the comparison. Weights unchanged; no protocol deviations.

Intervals are 95% Wilson for proportions and paired seed bootstrap for changes. The paired tests use exact McNemar with Holm adjustment across identification and preference. Uncertainty is across seeds for these sessions, not across readers or models.

## What it means

D34 P3 requires the lower bound on the top-mark change to exceed -15 points and the upper bound on CUT preference to reach at least 0.5. The preference intervals were 48.44% [41.47, 55.47] and 50.52% [43.51, 57.51]. Neither shows a clear defeat or a win.

The top-mark test was unusually easy. In a post hoc stress check, even giving CUT **no** top marks while retaining the actual ON marks would pass that half: lower bounds -12.50 and -9.90 points. The observed gaps exclude a 5-point loss on that score, but this is not equivalence across the scale. At equal length, 72 CUT poems were marked broken or stuck versus 60 ON, a descriptive count outside P3.

This comparison changed the reading budget, not just the clue. At least one ending changed in 188 pairs. For seed 111270006, CUT ended at “風聲。” in R but continued to “風聲。我們的花。我” in V. ON won both. Different readers also judged the two views. The change in guesses cannot be attributed to length alone.

## Open questions

What still gave CUT away? On equal displays the guessers cited fresh starts or topic shifts 166 times. Could punctuation and short clauses alone carry that signal, or does it take the words on either side of the break?
