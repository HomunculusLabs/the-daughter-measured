---
tags: [daughter-eim1, brief, runner-astra]
---
# D47-repl — Image, then person

REPLICATED. She opens a stanza on an image about twice as often as she opens a later clause on one. But the image does not predict a turn toward a person in the next clause. In a comparison within the same poems, the association runs slightly the other way.

## Verified

Phase 1 — anchor PASS. Original: runs/20261224-wave6-D47 (Opus). I ran every archived prefix through the causal model and drew again from each original seed stream, starting at bare `~`. There were 0/800000 mismatches in each arm. The D42 comparison is a recount of archived poems with regeneration spot checks, not fresh evidence.

Independent counts recover the original opening ratio 2.15, shuffle-adjusted 1.92, person drift 1.56 and image-first order 65.8% inside versus 26.1% across stanzas. Retention without copying: 1.22, 1.01, 1.16. Within-poem lift: 0.98. Both original sets pass 4/4, with 24/24 selected interval endpoints matching in each at printed precision. The original exploratory sign results also return: 8.5% → 19.0% on insertion and 18.5% → 7.4% on input replacement.

Phase 2 — fresh draws. A new incremental sampler generated 12000 pairs (seeds 374700001..374712000), copying on and off, from bare `~` for 80 characters at temperature 0.85. The new parser uses D47's fixed 51 image characters and 我你妳君 for persons. Clauses end at 。 ， ？ ！, newline or `~`. An unfinished clause counts only for its opening. Brackets are 95% percentile intervals from 2000 paired whole-poem resamples. All 4/4 bars cleared:

- Opening. Among 55172 stanza starts, 20.18% opened on an image versus 9.54% of later clauses weighted to the same mix of 10-character position bins. Ratio 2.114 [2.055, 2.174], or 1.908 [1.864, 1.954] after dividing by the within-poem shuffle ratio. Both clear 1.8.
- Drift. In 19204 stanzas with at least four complete clauses, persons' share of word characters rose at every step: 14.96%, 19.37%, 21.09%, 23.30%. Fourth/first 1.557 [1.525, 1.592], above 1.4.
- Order. For adjacent complete clauses with an image but no person in one and a person but no image in the other, the image came first 65.98% [65.37, 66.59] of the time within a stanza, but 26.17% [25.17, 27.14] across `~`.
- Copy control. Without the pointer, opening, drift and order retained 1.193 [1.151, 1.236], 1.037 [0.981, 1.095] and 1.154 [1.107, 1.203] of their effects, all above 2/3. These compare differences: opening net of shuffle, person rise, and within-stanza order above chance.

Position control. Excluding each poem's first stanza and matching exact character positions gave 18.40% versus 10.20%, ratio 1.804 [1.712, 1.903]. This clears parity, not the full original threshold throughout the interval. Images declined from 9.78% to 7.80% of word characters from first to final closed stanza; persons rose from 18.21% to 22.06%. Yet the next stanza's first clause recovered 0.706 of the local image decline and reversed 0.719 of the person rise. Poem drift alone misses those resets.

Sign intervention. Conditional on a word character next, inserting `~` after 。 at 11533 within-stanza sites took image probability from 8.47% to 19.05%; a second 。 gave 8.00%. At 10768 natural boundaries, replacing the learned input of every `~` with that of 。 took it from 18.46% to 7.36%. The insertion gain and replacement loss were 10.58 [10.49, 10.66] and 11.10 [11.03, 11.17] percentage points, above the registered 7. Changing just the current sign gave 6.80%. Changing the earlier signs as well slightly offset that drop. This comparison holds because the signs share a descriptor and neither is a word, so shifting the copy target between them cannot change which word wins conditional on a word coming next.

Within-poem control. Consider stanzas with at least two complete clauses and no person in the first. In 7417 poems with repeated opportunities, D47's observed-to-shuffled lift was 0.968 [0.950, 0.986], within its [0.90,1.10] band. In the 4009 poems containing both kinds of opening, give each poem the same weight on both sides. A person appeared in clause two after 39.54% of image openings versus 42.78% of others: difference -3.25 [-5.00, -1.37] points, risk ratio 0.924 [0.885, 0.968], conditional odds ratio 0.870 [0.805, 0.943]. The risk ratio was 0.939 [0.887, 0.993] excluding first stanzas and 0.955 [0.925, 0.986] without copying on the full set.

Power check. The shuffle can return an opening's own second clause and includes poems with no contrasting openings. Here it retains just 42.53% of the risk ratio's departure from parity. Holding each poem's counts fixed, I simulated assignments, not poems. The one-sided score flagged 45/1000 null assignments and 1000/1000 at injected conditional odds ratio 1.5. At that setting both measures detected a positive association, but the lower interval bound cleared 1.10 in 0/1000 trials for D47 lift versus 1000/1000 for the risk ratio. The lift even met its equivalence rule in 110/1000 trials. At odds ratio 2.0 both cleared 1.10 in 1000/1000 trials.

Checks: stock generation matched 5/5 sampled seeds per arm before generation and 5/5 saved poems per arm afterward. Weights and preregistration hashes unchanged. Deviations: none to design, sample or verdict rules; implementation notes in RUNLOG.md. No interrupted-run results were reused.

## What it means

The position effect survives removing the prompt stanza and turning copying off. The sign experiment changes the model's next choice on the same page. It does not show that an opening image causes a later change of subject.

The qualification is about the size of the link. D47's near-unit lift replicates, but that scale compresses differences. The direct risk ratio excludes parity and its interval extends below 0.90. We cannot claim practical equivalence on that scale. The negative association is observational: selecting stanzas that reached a second clause without a person in the first could contribute to it.

## Open questions

If we randomized the opening character on identical pages, would that difference survive counting stanzas that ended early or mentioned a person in the first clause? Would it persist for images compared only with other concrete nouns?
