---
tags: [daughter-eim1, brief, runner-astra]
---
# D152 — The most frequent character has the longest input vector

## Verified

REPLICATED. When the other characters are shuffled, keeping just the length of 。 with its count is enough to make the observed spread ordinary. Keeping just its direction is not. But put the other punctuation back and the direction starts to matter too.

The participation ratio (PR) measures how many equally variable directions would give the same concentration of variance. Lower means more concentrated. I measured the input vectors before normalization or attention. I rechecked the interrupted D07-repl.cut1 experiment first: all three saved shuffle columns reproduced, including 0/999 at or below the observed PR for loose rows and 191/999 with 。 fixed.

On 240 new stock poems (seeds 91520001..91520240, bare `~`, 80 draws at temperature 0.85), I kept the prompt and every draw. **。 occupied 3291/19440 positions (16.93%) and ranked 1/384 in length from the vocabulary mean**, at 1.5361 times the median. Observed PR was 8.26383. Shuffling intact vectors over the counts gave mean 15.20972, with 3/1999 as low. Fixing 。 gave 8.46844, with 565/1999 as low. That closed 97.05% of the mean gap. Both halves replicated the pattern.

I then shuffled lengths and directions independently across the same counts. To pin a feature I swapped its donor back into the full-stop slot, reusing each draw across conditions. I recentered each result at its own count-weighted mean before measuring PR. No text was generated from reassigned vectors.

| What stayed with the 。 count | Mean PR | Central 95% of shuffles | At or below observed |
|---|---:|---:|---:|
| Neither | 15.31190 | 10.38783 to 19.09766 | 0/1999 |
| Length | 8.70221 | 7.89230 to 9.52651 | 273/1999 |
| Direction | 15.27335 | 10.32853 to 19.16712 | 2/1999 |
| Both | 8.65869 | 7.78622 to 9.45562 | 300/1999 |

Averaging each feature's effect when restored first and when restored last, length took **99.38% of the 6.65321 joint drop** (halves: 99.35%, 99.42%). The interaction — joint drop minus both separate drops — was +0.00497 [-0.01063, +0.02056]. Brackets on effects are paired 95% Monte Carlo intervals for these fixed counts, not uncertainty over poems.

Among the next seven most frequent rows, 我 had the biggest joint drop at its own count (+1.69800); 也 had the largest absolute interaction (+0.08417). At the full stop's count, `~` nearly matched the drop (+6.14549). What distinguishes 。 is how often the model sees such a long vector, not an exceptional interaction.

**Keep the other signs in place.** With length already pinned, restoring the direction of 。 lowered PR by 0.04352 against shuffled surroundings but by 1.36456 with `~ ？ ！ ，` plus newline and space fixed. The increase was +1.32104 [+1.30398, +1.33811]. Now the split was 71.21% length, 28.79% direction. The effects partly overlapped: interaction -0.34704, or -6.50% of the joint drop, short of the registered 10% threshold. On the otherwise untouched table, swapping only the direction of 。 with each non-sign raised PR in 377/377 cases (mean +1.70399); swapping only length also raised it in 377/377 (mean +2.85354).

**Keep sign counts together but cycle their labels.** With intact non-sign rows shuffled, leaving all seven signs fixed put 1999/1999 shuffles below stock (mean 7.07208). Random nonzero cyclic shifts within the signs raised the mean to 7.75671 (+0.68463). With non-signs untouched, the average increase was +0.65471. Independently cycling lengths and directions within the signs gave a group restoration interaction of +0.03913, distinct from pinning 。 alone.

**Separate input terms.** The input adds a learned projection of supplied descriptors to each character's own learned vector. I centered and tested each term separately. Their PRs do not add. The direction columns show PR reductions with the full-stop length already restored; cycles use the seven signs, with intact non-sign rows shuffled.

| Table | Stock PR | Interaction, others shuffled | Direction, others shuffled | Direction, other signs fixed | Mean PR rise, intact cycle |
|---|---:|---:|---:|---:|---:|
| Projected descriptors | 6.02619 | +0.01339 | +0.03453 | +2.25305 | +0.42368 |
| Learned own vectors | 11.48313 | -0.00300 | +0.01329 | +1.96109 | +1.30112 |

With other rows scrambled, the length shares were 99.46% and 99.74% respectively. Neither term alone met both intact-row replication criteria: projected PR remained unusually low even with 。 pinned (3/1999); the own-vector lower-tail rank before pinning narrowly missed the cutoff (0.0280 vs 0.025). Rotating only `~ 。 ⏎ ？ ！` left the identical projected rows unchanged, but raised own-vector PR by +0.14064 on average.

## What it means

A long vector repeated often puts a lot of variance along one axis. Which axis matters more when several other frequent signs point much the same way: the centered cosine of 。 with `~` is +0.76003, with ？ +0.91338. The length result is about pinning **one** row in a shuffle, not a claim that lengths explain the whole table. Keeping **every** length and shuffling directions still gave mean PR 11.21323, with 0/1999 as low as stock. Nothing here tests whether punctuation improves predictions.

The numerical checks, per-draw tables, fixed texts and hashes are in this run. Weights and preregistration were unchanged. No deviations.

## Open questions

Why did assigning the real counts to the non-signs spread the inputs out more than every sampled intact shuffle with signs fixed? Do long vectors for frequent words dilute the sign axis, or do their directions matter too?
