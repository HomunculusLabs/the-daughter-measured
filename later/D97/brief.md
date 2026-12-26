---
tags: [daughter-eim1, brief, runner-astra]
brief_id: D97
date: 2026-12-25
run: 20261225-burn-D97
---
# D97 — Teaching by card: 我貓你

## Verified

SUPPORTED, 3/3. Give 貓 (cat) the card for 愛 (love). After `~我貓`, the chance of 你 (you) jumps from 8.2857% to 82.8760%. After the real `~我愛` it is 89.5906%. Yet the estimated chance of writing a cat anywhere in a poem barely moves: 0.01758% to 0.01759%.

The change works on both sides of 貓. Before the edit, she prefers to put it after `~我的` (“my …”) rather than `~我` (“I …”). With the 愛 card that preference reverses: the probability ratio `~我` / `~我的` goes from 0.0446 to 4.2359. Starting from `~我`, the chance of writing the whole pair 貓你 rises 48.6294 times, but is still only 3.0818129e-06. These are sampler probabilities, not a claim that she spontaneously wrote the example.

### What changed

D52 had exchanged cards between zero-count characters. Here I gave 貓 the card of every positive-count Chinese character in turn: 374 donors, 373 distinct full cards. I copied only the donor’s 128 descriptor entries to 貓 in memory. The donor stayed in place. 貓 kept its ID, its own input and output vectors, and its count of 0. The zero concerns exposure as an input, not an assertion that the output vector never trained.

The fresh stock bank was 1024 poems, seeds 9700001..9701024, bare `~` plus 80 draws at temperature 0.85, pointer on, ＊ blocked. None contained 貓. I measured the probability of writing it, and separately what happens when it is inserted. Both tests used prefixes containing neither 貓 nor the target donor. Each comparison used the same eligible prefixes for all competing cards.

### Does the specific donor transfer?

- Writing (W), PASS. Across the 81920 candidate prefixes, normalize each word’s probability over eligible places. This asks where it goes conditional on getting a turn, not how many turns it gets. The edited 貓 came closer to the real donor’s distribution for 374/374 donors. Mean KL distance fell from 2.087438 to 0.400581 nats, down 80.81%.
- Reading (R), PASS. On a random prefix per poem, compare what follows an inserted 貓 with what follows the real donor. Condition both distributions on writing neither character next to exclude self-copy and the direct change to 貓’s output score. Mean KL fell from 1.698226 to 0.269512 nats, down 84.13%; 373/374 improved. The exception was 次.
- Specificity. The intended card was the unique best match for 289/374 donors in writing, 287/374 in reading and 234/374 in both. Even against the 10 nearest rivals by tag similarity it beat 96.76% and 96.39% on average. All mismatched cards averaged 2.156904 and 2.152021 nats, respectively. Both tests had median fraction beaten 1.000000 and p=0.000200 against 4999 random reassignments per test. The percentages of distance removed compare donor-weighted means, not the fraction of words she got right.
- Tags or sound? Tags alone (rows 0–95) closed 75.76% of the writing gap and 79.89% of the reading gap. Sound alone (96–127) closed 7.74% and 5.56%. The full card still beat tags alone for 322/374 donors in writing and 318/374 in reading. These are separate edits, not additive shares.

### Does it fit places she actually used?

Held-out substitutions (H), PASS. In D52’s independent 4000 stock poems I scored 28320 first appearances of donors, up to 128 per donor. I asked whether the card improved 貓’s relative fit to the observed place, correcting for its overall frequency using the fresh bank, and whether it made the actual next character likelier after substituting 貓. This time the next-character score kept the raw sampler, translating immediate donor repeats to 貓. Both scores improved for 368/374 donors (98.40%). Equal-weight mean gains were +1.685927 and +1.351759 nats; the selected-slot means were +1.873193 and +1.464974. Some donors had as few as 5 examples. These are counterfactual substitutions in generated text, not recovered training examples.

### Where the imitation stops

The preregistered probes below show the chance of the named next character. In the last column the prefix contains the real donor instead of 貓.

| Prefix → next | Donor | Stock 貓 | Edited 貓 | Real donor |
|---|---|---:|---:|---:|
| `~我貓` → 你 | 愛 | 8.2857% | 82.8760% | 89.5906% |
| `~貓` → 見 | 聽 | 0.0205% | 2.2202% | 18.1645% |
| `~貓` → 字 | 名 | 1.2889% | 24.9320% | 74.6622% |
| `~貓` → 月 | 歲 | 0.9222% | 20.3171% | 28.7725% |
| `~貓` → 兒 | 花 | 0.8830% | 9.6266% | 5.1708% |
| `~貓` → 愛 | 我 | 0.0569% | 2.1481% | 2.9839% |

Frequency is a separate estimate. I summed each edited probability of a first cat over still-cat-free stock prefixes, weighting each by its likelihood under that edit relative to stock. Before the first cat only the cat’s score changes; the relative odds among other characters stay fixed. The estimated share of first cats immediately after 的 falls from 25.01% to 2.10% with 愛’s card, even though the total scarcely changes. The estimated probability of any cat spans 0.00504% (兒) to 0.04059% (木), median 0.01723%. These are estimates over sampled prefixes, not observed event counts. The near-equality for 愛 is within sampling uncertainty, not an exact invariant.

Checks: stock generation matched 6/6 fresh and 3/3 archived seeds. The first attempt stopped when a direct check indexed 記 instead of 歲 for the partial cards. The dated entry in PREREG.md and blocked-output.txt preserve this. The rerun corrected the check, added direct in-memory model comparisons (maximum KL error 8.438e-15) and changed no scoring rule. All gates passed; stock tensors and projections matched a reload and the weights’ SHA256 was unchanged. Per-donor receipts: donors.tsv and output.txt.

## What it means

She can use the cat as a verb in the right frame without becoming any more inclined to write a cat. The card carries much of a word’s local role through the shared input and output maps. It doesn’t give 貓 the donor’s frequency, and it doesn’t reliably reproduce a particular compound: 聽’s card lifts 見 sharply but still falls far short of 聽見. The result measures local predictions under an edit, not lasting learning or an understanding of what a cat is.

## Open questions

- Why does 次 transfer its place but not its continuation? On 82 held-out substitutions the placement gain was +4.4835526 nats but the next-character gain was -1.3636792. Does its own input vector override the card?
- Do the residual errors on both sides of compounds belong to the same link? 告 still has 1.56584 nats of reading error and 訴 has 2.97090 of writing error. Testing 告訴 directly would distinguish a missed pairing from unrelated errors elsewhere.
