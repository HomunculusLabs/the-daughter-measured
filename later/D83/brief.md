---
tags: [daughter-eim1, brief, runner-astra]
brief_id: D83
run: 20261225-burn-D83
---
# D83 — Where the default 愛你 lives

Send 愛 straight from input to output, bypassing every layer and the pointer, and 你 is already the favorite. What the layers add is a way to change her mind. Almost the entire difference between 我愛 (“I love …”) and 你愛 (“you love …”) enters through one attention head, L0H0. It still works with 也 (“also”) in between.

## Verified

PARTIALLY SUPPORTED, 4/5, same verdict on both seed halves. The miss was specific: I expected the two love marks on 愛 to carry more of the answer than they do.

Stock `~`, 2048 new poems, seeds 83000001–83002048, 80 draws each at 0.85. At all 161792 eligible prefixes p I scored a = P(愛 | p) and b = P(你 | p愛), appending 愛 in a parallel branch even where she chose something else. Pair rate = sum of a × b per stock page. These are local interventions on the same histories, not generations in an altered model. “Natural b” instead averages over the 4421 times she wrote 愛 with room for a successor, whatever it was. Intervals use whole poems, 2000 bootstrap draws, 95%.

### Starting 愛 and finishing with 你 are different problems

The “floor” is the vocabulary softmax without the pointer, before masking or temperature. In this table the cuts affect all characters, on input and output when applicable. “Bare” sends the last embedding straight to the final normalization, readout and bias.

| Available | Expected 愛 starts | Natural b | Expected 愛你 |
|---|---:|---:|---:|
| Intact vocabulary | 2.250753 | 0.626575 | 1.418320 |
| Bare, no layers | 2.253008 | 0.770306 | 1.735505 |
| No counts | 0.262232 | 0.148945 | 0.040984 |
| No descriptor cards | 2.032052 | 0.098170 | 0.172681 |
| No own word vectors | 2.830710 | 0.313129 | 0.853855 |

A passes. Bare 愛→你 ranks 1 of 384 cues, followed by 疼 and 給. Only 3 clear 0.50. The bare answer is stronger than the full floor, 1.229391 times as large [1.215554, 1.243705]. With layers, on natural contexts, 疼 edges it out at 0.639392 on just 44 cases. The count table alone gives 你 only 0.046713, and only 0.099685 expected pairs.

C passes. Of the channel cuts, losing the count bias costs the most starts; losing the descriptor cards costs the most completions at natural 愛. Removing the card just from the 你 output lowers natural b to 0.053995; removing its own output vector gives 0.393248. Globally deleting the own vectors makes more starts but fewer completed pairs.

Why the split? At the natural starts, the mean raw vocabulary logit advantage of 愛 over its near substitute 疼 is +4.297781 nats, of which +3.714214 is bias. After 愛 the advantage of 你 over 我 is +2.425056, despite a bias of -0.280236. The output tags contribute +1.349025, sounds +0.114417, own vector +1.241850. This is an exact accounting at the intact final normalization, not three independent causal effects.

### Which parts of her cards?

B fails. Turning off the two love marks (rows 10 and 11) only on the 愛 just read costs 0.037919 [0.036753, 0.039112] of natural b, leaving 0.588656. That's rank 17/45 among pairs of marks, below both the top-fifth and 0.10 bars. Row 79 alone (verbs done to someone or something) costs 0.065727. The strongest pair, 79 with 81, costs 0.131179. Those names interpret the tags; this experiment measures their effects, not their meanings. Each switch goes to the row's actual off value, with all other inputs untouched.

Deleting the whole card just at that 愛 leaves 0.437175. Removing only its own input vector leaves 0.482427, only its sound block 0.616073. On the writing side the strongest single mark on 你 is the addressee tag, row 3: without it the floor is 0.372542.

### What the layers do

Deleting layer 0 or layer 1 increases the raw vocabulary pair rate to 1.518796 or 1.592113. That does not mean all the parts push against 愛你. Removing L0H0 drops the rate to 1.218525; most of the movement is in starts (2.250753 to 1.999039), not the completion floor (0.626575 to 0.609606). Removing the feed-forward block in the same layer has the opposite effect: 2.686057 starts, 1.640977 pairs. For scale, the pointer-free probability of starting 愛 is 0.169263 after 也 and 0.068408 after 我.

### The speaker switch

Take the first 我愛 or 你愛 with room for an answer from each eligible poem: 631 histories, 559 originally 我 and 72 你. Hold the prefix fixed and try both. After 我愛, P(你) is 0.831749; after 你愛, it falls to 0.151498 and P(我) rises to 0.584300. None of this uses the pointer.

Change **only what L0H0 reads from the past at 愛** from the 你 version to the 我 version. P(你) rebounds to 0.824711. Change all the other heads instead and it gets only to 0.231680. I switched the past keys and values together for every subset of heads (including the preceding half of the self key), recomputing the current step downstream. Averaged over switching orders, L0H0 carries 0.938142 [0.936727, 0.939490] of the 0.680251 gap.

D passes. Inserting 也 in the same histories gives P(你) of 0.738466 after 我也愛 versus 0.264917 after 你也愛. L0H0 still carries 0.903020 [0.900686, 0.905150] of that 0.473549 gap. Patching it alone restores 0.715337. These are shares of incoming information under the patch, not claims that later layers are dispensable.

The values carry 0.968212 of the direct-frame gap in a separate key-versus-value split across heads. At the subject itself the learned word vector supplies 0.488569, the speaker/addressee tags 0.453459 and sound 0.057972 of the gap. These are different cuts through the same circuit; do not add across cuts. The direct gap also appears with 疼 (0.770957) and 給 (0.806501), scarcely with 月 (0.009386). It is not an 愛-only switch.

### What the pointer costs

At sampling settings the fixed-page expectation is 1.460024 pairs; observed 1.448242. Muting only the pointer that writes 愛 gives 1.736977, muting only the one writing 你 gives 1.565290, muting both gives 1.875886. Averaging the two orders of muting, 0.293775 of the 0.415862 gain is at entry and 0.122087 at completion. E passes: the entry share is 0.706424 [0.685362, 0.725303]; the fraction of that entry gain from prefixes with no earlier 愛 is 0.828955 [0.779880, 0.882775].

The raw mixture shows why. Across prefixes with no 愛 on the page, copying displaces 0.247195 expected 愛 starts and returns none. Where 愛 is present, it displaces 0.416547 and returns 0.421905. That's almost a wash. This does not mean there is no echo: of 1.178738 raw expected pairs, 0.815707 are vocabulary at both steps, 0.111779 copy only 你, 0.174260 copy only 愛 and 0.076992 use copies at both steps, not necessarily adjacent copies.

### Exploratory checks, not votes

Either half of the 愛 input works with the full output in bare lookup: 0.680936 from its card alone and 0.702609 from its own vector alone. The output is asymmetric: keeping just projected cards for readout gives 0.557213, just own vectors 0.120990, with counts in both cases. When both sides lose own vectors but layers and pointer remain, copies participate in 0.583430 of raw pair mass. That still isn't a net rescue: the pointer costs 0.226907 sampled pairs per stock page.

Checks: stock generation matched the start, midpoint and end seeds. The custom branch matched stock forward and its copy cache on literal extensions (max error 1.39e-15); the D30 poster floor was 0.608923. The first census check stopped on a rounding mismatch before scoring; using D17's float32 quotient reproduced the bias exactly. No thresholds changed. Weight and locked protocol hashes unchanged. Code, controls, splits and full ledger in this run; see PREREG.md and output.txt.

## What it means

The counts make 愛 available but favor 我 over 你. The learned readout of the cards and the own vectors reverse that ordering. L0H0 then lets the previous speaker override the default. That reconciles the small average completion loss from cutting this head with the large effect of changing which speaker it sees. Copying competes for the same probability mass. Until the first 愛, it can only compete with 愛, never supply it.

## Open questions

Is this a person-role switch or avoidance of repeating a particular pronoun? Cross 吾 and 妳 with 我 and 你, keeping the same verbs and testing the entire pronoun distribution. The current probes select histories where a speaker was already likely, and the crossed readings need not be natural. They cannot establish understanding or how often the phrase occurred in the sealed training text.
