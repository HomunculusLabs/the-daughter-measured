---
tags: [daughter-eim1, brief, runner-astra]
---
# D96 — Weight spectra: what can you erase?

## Verified

**SUPPORTED, 4/4 preregistered predictions.** All 26 trained matrices have full row rank. Yet deleting the weakest 32 singular modes from **every matrix at once** costs only 0.000768180 nat per next character on her own prefixes. The same cut crosses the 0.001 bar on shuffled vocabulary pages (0.001682530). The tail is quiet, not empty.

**Scope.** Released EIM-1 step 400. D15's split accounts for 26/31 matrices as trained (491,520 of 638,976 entries); the descriptor sheet, census and position tables are excluded. All 3328 singular values clear both registered relative rank cutoffs. Each 128×384 word table also has a 256-dimensional right nullspace forced by shape; that's not a list of ignored characters.

**H1 — concentration, 22/26.** Participation ratio (PR) measures the effective number of directions carrying squared weight. In these matrices PR is at most 0.80 of the median after independent sign flips, which keep every magnitude and all row and column lengths fixed. The misses are the input meaning projection and every value map except layer 0, head 1's. Layer 1, head 1 has the most concentrated output map (PR 23.48079) but a much broader value map (54.87623).

Every matrix's largest singular value beats all its null draws: Gaussian at matched Frobenius norm, entry-shuffled and sign-flipped (raw p=0.000500). Against the 95th percentile of each null's **largest** singular value, 191 of 3328 modes exceed the Gaussian edge, 191 the shuffle edge, 174 the sign edge. These are descriptive counts, not estimates of the number of learned features. In particular, removing row and column means raises PR in layer 1's first MLP map from 27.98843 to 58.16941. Its leading mode alone carries 0.5083725 of the pre-ReLU output energy on poems.

**H2 — unequal lengths, 22/26.** The norm-dispersion score clears 1.30× the entry-shuffle median; 19/26 pass both H1 and H2. The score is the larger of row and column coefficients of variation, each scaled by the square root of vector length. The largest ratio is 3.801700× for `output.word`; its column-length CV is 0.255207, shuffle median 0.06566323. All matrices have raw p=0.000500 on both tests: misses are effect-size misses. The references use 1999 draws and Bonferroni within family. A planted rank-one spike passed H1 alone, inflated columns H2 alone, independent Gaussian noise neither.

**H3 — cheap tails, 23/26.** On 96 stock poems (`~`, temperature 0.85, seeds 960001..960096; 7680 positions), compare the full 384-way next-character distributions on identical prefixes after copying, before masking or temperature. Cost is mean KL(stock || edit), in nats per step.

- One matrix at a time, all 26 have last-32 cost ≤0.001 and ≤ a quarter of the median cost of 8 random same-count deletions. The remaining safeguard requires the random median itself to exceed 0.001. That fails for the queries of layer 0 head 1 and layer 1 head 0, and the key of layer 1 head 1. These are weak controls, not expensive tails.
- In every matrix the last band of 16 is cheapest. Cutting the last 32 is also cheaper in every matrix than the median perturbation with **exactly the removed singular values** but directions scrambled. For layer 0 head 0's output map: leading 32 cost 0.141588124, random 32 cost 0.024989867, scrambled tail costs 0.000007097, actual tail costs 0.000000152. The most expensive actual tail is `input.word` at 0.000347949.
- Joint cuts are descriptive. Dropping 32 everywhere removes 832 modes but only 1.430538% of trained squared weight. The opening result's 95% poem-bootstrap interval is [0.000743306, 0.000795380]; the worst individual step costs 0.008917613. At 16 removed the mean is 0.000154846; at 48 it is 0.002622036. The stress test uses all vocabulary entries in random order, including ＊, not natural verse.

**H4 — paired maps, 14/14.** Compare squared Frobenius norm of each product with its median under signed permutations of the intermediate coordinates. Both factors retain their spectra. All clear 1.25×, ranging from 1.854717× (layer 1 head 1, current key) to 3.113663× (layer 0 head 1, value to output), all p=0.000500. The first half of a key comes from the preceding character, the second from the current one, so the query–key products are tested separately. The pointer's halves show almost identical gains (2.874933× and 2.876660×) despite different absolute squared norms (8.84131 and 5.250241). These are unscaled linear maps, not copy probabilities.

**Exactly invisible changes, separate from the verdict.** On either side only W + M D is used (word table W, meaning projection M, fixed sheet D). For any B shaped like M, adding BD to W and subtracting B from M cancels exactly. That's 32768 independent joint parameter directions across input and output. Projecting out this freedom removes 10.917183% of the four tables' combined squared norm with maximum absolute log-probability change 1.155e-14 on poems and stress pages. D itself has full row rank (128; smallest singular value 0.0377029993).

The removable part is **smaller** than if the word vectors were assigned to random cards. Input: 12.301614% vs shuffled median 24.448445%; output: 9.175174% vs 24.192866% (both p=0.000500, descriptive). That shuffle keeps both spectra, not the model's function. The projection keeps the function.

## What it means

Large directions in one map tend to meet large directions in its partner. The weak ones are small and also point where the network is less sensitive. This is evidence against specific random arrangements of the released weights, not a reconstruction of training from an unknown initialization. Fixed-prefix agreement doesn't guarantee the same poems in free generation or savings from storing dense factors.

The exact cancellation is different. For fixed combined table, the minimum-norm pair satisfies M = W Dᵀ. The projection uses B = (M − W Dᵀ)(I + D Dᵀ)⁻¹. How much credit a character's own vector gets versus its card can therefore depend on how the same function is written down. But differences between characters with identical cards are invariant: BD shifts them equally. No character or descriptor is proved dispensable.

Run `20261225-burn-D96`: `atlas.svg` and `atlas.tsv` cover every map. `spectra.tsv` gives rankwise null bands and local energy, `norms.tsv` each row and column, `cuts.tsv` and `poem_costs.tsv` the interventions. All gates passed, including stock-forward parity, D07's 42.3 anchor and unchanged weights SHA-256. No deviations.

## Open questions

Does the self-versus-dictionary attribution survive the minimum-norm rewrite, or only the differences between characters with identical cards? Which parts of the tail matter on rare but meaningful prefixes rather than shuffled pages?
