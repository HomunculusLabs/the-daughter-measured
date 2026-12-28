# audit-3 — D26–D38 consistency audit | 2026-12-25

The main corrections are to claims, not to the decision labels. D36 did not recover a manuscript or put hard bounds on missing passages. D26 counted eligible uses of 疼, not every use. D28’s broad controls cannot exclude a sound-specific mechanism. D30’s exact match comes from rounding. D35’s pointer-off recipe increases supply, but the pooled quality interval reaches zero. Keep the original decisions with their disclosed repairs, scoring choices and D36’s self-downgrade.

Scope: documentary audit of all 13 filed cards, with independent checks of saved data. No new model run and no source edits. A missed prediction isn’t an audit failure. Findings below are ranked by risk if reused.

Key: I = Daughter EIM1 - Briefs Index.md. B = the named card’s filed note in Briefs/. O, P and A = output.txt, PREREG.md and analyze.py in runs/20261224-wave4-Dnn/. Anchors are original 1-based line numbers. Later B references are filed notes unless labeled otherwise. C refers to the original audit’s diagnostic lines, V to verification calculations. Both are in the verification output.txt.

Coverage: 199 numeric occurrences in the index headlines after removing headings, dates, run names and identifiers, with thousands separators normalized. All 186 distinct card–numeral pairs occur in their own mapped output ranges. In the per-occurrence ledger, 195 have the number on the assigned line and 4 require context (D30 “two+”, D32 total neurons, D37’s prediction counts). This is a search check, not evidence that the sign, units, denominator or claim are right. The original runs/20261225-burn-audit-3/ contains headlines.tsv, ledger.tsv and the body search aid tokens.tsv. Verification matched the assigned excerpts to the live sources; index-audit.txt gives the counterpart here.

## High — change the headline before reuse

### D36 — size, containment and claims of absence

I50; B14–28, 40–66, 68–93, 101–107. Keep the author’s PARTIALLY SUPPORTED, exploratory assessment. Both scoring passes print SUPPORTED (O226–238, 408–415). P95–106 omits the size prediction from the verdict and accepts up to a third as many excess calls as deficits. That does not establish containment. The initial noise check, false-alarm check and positive control missed, and no registered story fit those statistics (O95, 161, 170, 180; P145–160, 197–198). The replacement improved sensitivity but still flagged a row in 7 of 101 no-theme worlds (6.9%, target 5%; O375–378). The author disclosed these failures.

- Size: 987 [861, 1,353] is a model median and 90% interval for positive gaps on draws classified low. It is not a minimum. The 5,980 is the upper percentile for a different quantity, source-only material in 51 selected simulations: median 3,478 [383, 5,980]. The 8.5% [6.2, 11.3] is the sum unique to either side divided by training length, not the source-only fraction (O295, 315–325; A842–855, 877–879, 950–979). Refiltering fake-pairs.json by the printed scatter reproduces the percentiles; 5 selected simulations fall below 987 and 2 above 5,980 (C36.3–4; V36). Matching scatter is not matching every feature.
- Identification: the superset simulations have at most 1 excess call, but the comparable two-way simulations also max out at 2 against 4 observed (O334–342). O403 gives the same order with a superset (+2,673), an equal-length exchange (856), or a list. A3 computes on the 382 ordered tokens, total 53,777, excluding `~` and ＊, rather than literally using P52–54’s 57,330 (P35–38; O5–8, 14–16, 32–39; A244–249, 279–297). An independent integer construction attains 856 under weak count order; keeping both excluded counts fixed extends it to equal overall length. This is a feasible count table, not evidence for that history or a particular tie-break. The tested sampling story fits poorly, but these data do not logically exclude every superset, held-out passage or hand adjustment.
- Neighbours: O340–341/A1007–1013 substitute a median for every neighbour of 滴 and a global percentile for a per-character ceiling. Of the preceding 20, nine exceed 9. 搬 has 11 against a sufficient 14, requiring only 21.4% loss, not 36% (displacement.tsv:346–365; C36.1; V36).
- Absence: B46–50 goes beyond the tests. P91–94 credits non-significance on the residual cat/luck rows and combines a non-pass on the names row with a cap on flagged names. O371–378, 410–411 support no detected residual row enrichment and 0 of 17 names flagged. The large planted-theme control is not a power check for one other animal, a household word or a signature. Do not infer their absence from missing text.
- Later evidence: I50’s placements match O429–433. D66 B17, 23–44, 61 preserves the calls, not a chronology or phrase reconstruction. Its 877 sums estimated gaps over called signs, not passage length (D36’s analogous sum is 871, O428/C36.2). The set-phrase conjecture at B90–93 lacks support (p 0.29479, 0.32003); D66 itself was BLOCKED before its disclosed range repair. Prefer: order and census are consistent with overlapping sources or adjusted counts; the female-character cluster stands out.

### D26 — correct both denominator and exclusivity

I39; B15–24, 28–35, 54–59, 92–104; P35–50; O9–11, 17–24, 50–56, 61. There were 471 疼, only 469 with a follower. In corpus.jsonl.gz, 414/469 = 88.3% met the CHERISH rule (one via aspect, one via 愛). Immediate PERSON was 412/469 = 87.8% (C26.1; V26). Jointly removing hurt/body tags shifts person-next by +0.4 points. Tag 45 alone gives -1.8 [-2.2, -1.5], tag 79 gives -7.2, the learned vector -22.8 (O161–173). The love pair matters more than the hurt set (-11.7), not exclusively. O264 counts 37 tokens, not 37 distinct training lines (B99). Attribute Hume’s inclusion to the report, not to a count test (D59 B14–20).

The reader check at B80 has little power for the rare sense. P142–147 calls it a slip check by the rule’s author. O185–191 gives 55 of 60 agreement, but constant CHERISH already scores 54 against rule or 53 against reader, above 80%. Only 1 of 3 ACHE calls agrees (C26.2; V26, reading-sheet.txt and reading-labels.tsv). The same heuristic calls 86.3% of 喚 CHERISH (O201). O33 acknowledges 216 of 270 pass the pronoun rule.

A238–259 requires 200 occurrences with a follower, excluding the front special tokens. Just counting non-special emissions as B21–23 suggests gives 272 types, adding 學 and 滴. O270/A819–825 use immediate PERSON as a proxy for full T1. Recomputing both definitions and the divergence ranks on the eligible pool gives the same ten T1 passers and only 疼 through all tests against 愛 (C26.3–5; V26). Keep SUPPORTED for affection-like usage, not exclusive semantic knowledge. The 你 ratio interval spans 1 (O56); D40 B97 reproduces 69.9% vs 68.5% on D26’s poems but has 73.60% vs 67.83% on its own.

### D28 — ordinary on broad summaries does not mean interchangeable internally

I41; B16–21, 32–37, 65–74, 81–95; P38–43, 64–75; O51–58, 64–86, 89–101, 144–146, 250–257. The matched-control ranks (p 0.341, 0.634) concern the largest standardized change across broad outcomes, not equivalence or an internal sound pathway. Whole rows matched squared size approximately (0.805 to 1.222 of the sheet); direction cuts matched it exactly. Every random piece reached both KL size bars. Recomputing from the caches gives 14/41 and 26/41, including the sheet in the denominator (A559–582; V28).

The 15.8% is a square-root transform of a chance-corrected quadratic approximation to KL (A267–281, 499). Recomputed: 0.01255665 gives 15.8%; a different statistic, the raw median absolute relative change over the 132 types with at least 200 intact observations, is 13.7% including noise (C28.1–2; V28). Change in excess rhyme over random pairing is unresolved (-0.12 points [-0.44, +0.20]), not proof of no change.

D50 B56–61 concerns generated poems. The pointer finding is at D50 B33–39, 54 and D63 B15, 21–32: on the same stock poems in those two studies, the cue-side rhyme contrast moves -0.1552 nats with stripping (0/20 matched tag removals as extreme). This is not target-side rhyme copying. D49 “verification” B11–15 addresses amplification: measurable lift, no demonstrated line-end specificity. Different outcomes, not failed replications. Preserve PARTIALLY SUPPORTED.

## Medium — precision, design and interpretation

### D30 — “exact” uses rounded inputs

I44; B35–38, 89–91. O115 and A600 use 1.911/1.483 → 1.289. On the 180-poem totals it is 344/267 → 1.288 (D06 O88; D30 O303–304, A912–917; C30.2; V30). Both pass tolerance. The fresh ratio is 1.229 [1.204, 1.256]. P36–44 already knew the older target. B19 lists positions with followers: 43,108 愛 excludes 578 final tokens; 541 疼 and 24,787 月 exclude 7 and 266 (O25–29; A216–225, 242–243; C30.1). O27’s 16.4% is pooled raw probability mass, not sampled copies. The requested 月→你 is at O49; B51 shows 月→。. D72 B34–42 locates the adjacent subject effect in L0H0 but finds a similar fractional margin effect even after 月. B62–65, 101–103 should say pronoun dependence, not established grammar.

### D29 — a post-reveal choice affects the verdict

I43; B21–36, 114–116; P62–70, 143–157, 185–203. The one-third exclusion test for narrow sound labels was added after reading the labels, before computation. The subsequent row 115 fix did not itself flip the verdict. The broader interpretation would: O212–216 gives 28/32 vs 31/32, bar 30. Report PARTIALLY under the disclosed stricter rule, not a uniquely predetermined failure. B148–277 matches table.md:1–130 throughout (C29; V29); unmatched body numerals apart from run dates are row identifiers. D58 B66 qualifies B87–90: the report uses 花兒 for Volta, but the sampler places the seal beside Daughter. It does not settle her name.

### D34 — masked reading selected early splits and left a condition cue

I48; B16–19, 38–55, 116–118; P56–65, 78–99. The masked sheet selected pairs separating within the first 40 displayed characters, 120 of 221 tried (O12; A483–493). The reader’s 67/120 identifications [0.469, 0.644] did not trigger the failure flag; that does not prove blindness. Rejoining the sheet to O219–578, the shorter identifies CUT in 71/106 non-ties (C34; V34). A cue was available, not necessarily used. At true identification 0.60 the flag catches just 61.2% under independent trials (C33-34; V33-34). Readiness +0.033 [-0.075, +0.142] clears -0.15; the preference rule merely fails to detect disadvantage. Intact layout was identifiable (O174–199). Say “large loss excluded for these masked pairs by this reader.”

The 5.9% is for the first-stanza mean capped at 40, not the median alongside (O56–66). The 0.98 is retained age-adjusted log-odds gap (O71–78), not a single-head share. D73 B10–22 and D74 B32–41 partly answer B126–127: L0H1 uses 愛 as cue for 你; L1H0 uses the 愛 value.

### D32 — separate controls, fixed pages and free writing

I46; B27–44, 60–75, 94–105. P51–57 warned that the quiet pair was weaker and favoured a rival. It is not a neutral specificity control. O73–83 correctly scores the failure; “additive” means within ±25% (P84–95), not zero interaction. O48’s primary drop 0.0665 is not the paired comparator for n64’s 0.0808: the new run compares it with 0.0755 (O191–198). Similar magnitude is not equivalence. The all-off 0.2250 and n25’s +0.0445 are fixed-page, not generated shares (O122–130, 213–219). D79 B9–11, 21, 29, 33 closes the lead: only 2.640% of n25’s effect via n64, below 10%; the joint n64/n51/n117 patch carries 15.543%. Not a refutation of D32’s main ablation.

### D38 — registered REFUTED, not proof of absence

I52; B15–20, 40–66, 82–88, 119–120; P45–72, 94–103, 166–175; O84–105, 273–303, 308–317, 340–344. All predictions missed composite bars. “Straight” tolerates signed average bend; cancellation can hide departures, and variety’s small bend -0.014 [-0.025, -0.003] isn’t literally zero. No tested middle beat both ends, but the 0.25 stanza comparison against off allows +0.120 marks. Two opportunities to detect a hump do not establish power. The reader recognized variants and consulted earlier marks; only seeds closing a qualifying stanza at every setting entered the stanza sample. O1568–1570’s 0.740 describes variety only under alternate score scaling. D42 B64–66 expressly qualifies B30, 107–109: the 8.7% pointer-off refrain rate is consistent with shuffled 8.9% on the same poems. The count survives; excess recurrence needs a null.

### D27 — permissive null rule, positive evidence in practice

I40; B16–19, 33–41, 44–55, 85–86; P63–93. H2 would pass a wide interval spanning zero. In fact O69–74 gives +0.045 [+0.042, +0.048] over distance alone, and deletion supports the mechanism (O97–99). O85–87’s +29.7 points is pointer on minus off after editing every earlier period follower in that stanza; editing only the latest gives -2.5. O294’s late page contrast +0.8 [-0.3, +2.0] isn’t proven zero; across all periods it is small but positive, +0.3 [+0.1, +0.6] points (O300). O124’s segmentation share -0.10 [-0.16, -0.05] opposes rather than explains the rise. O35, 40: the direct-share bar clears late, not across all periods. Keep SUPPORTED for the registered population.

### D33 — published correction holds; no blind parity claim

I47; B40–63, 98–100; P49–71, 133–134, 177–185, 205–209. O47, 190–193 support the corrected partial verdict, not the stale first REFUTED. Both whole-poem comparisons failed masking (O163–171). With independent fair choices, both 90-pair Wilson lower bounds exceed 0.35 only with probability 0.6866 (C33; V33-34). The observed 37/90 vs off is inconclusive, not inferiority. Exploratory closed stanzas: 51/100 [0.413, 0.606]; identifying 56/100 permits accuracy up to 0.653 (O791, 808). B33–34 calls the reverse arm “no pointer” while writing periods: O81 gives a small but nonzero copied share 0.001. It is on if a period follows a period (A47–50, 167–170, 571–573). O83 measures retained copying on selected steps, not reader benefit.

### D35 — clear supply gain, pooled quality unresolved

I49; B15–29, 44–71, 96–107, 123–125; P68–99, 142–144. Yield 2.01 is for D23’s six themes; all eleven give 1.93 (O49–52). Noninferiority to D23 clears; D11 unresolved (O65–75). P96’s deployment shortcut would accept an imprecise difference missing the quality margin if it spans zero; actual P2 passes the stronger test. The first sheet’s registered weak list (water, winter, jade and gold, letters, home, road; O108) is absent from the brief; none is weak under the same cutoff for exploratory R3 (O861).

B64–65 says the pooled comparison “only just shows a gain.” Its point estimate is positive, but the interval does not exclude zero. For equal-size pools, pointer off vs on, O81 gives +0.014 [-0.073, +0.100] on the first sheet; O841 gives +0.109 [+0.023, +0.195] on the second. Pooled: 242/440 vs 215/440, +0.061 [+0.000, +0.120] (O844). The lower endpoint is exactly zero, not a rounded positive. With every slot scored and empties failures, differences come in steps of 1/440. An independent replay from the scored slots gives count endpoints [0, 53]; exact convolution of the same within-theme bootstrap laws also gives a zero lower endpoint (A96–112, 535–539, 774–775, 789–793; V35b, sensitivity.txt). The pooled comparison is exploratory, not the registered quality test. Keep the PARTIALLY SUPPORTED verdict and distinguish an observed increase from demonstrated superiority.

C35.1 illustrates limited sensitivity: if both arms were equally good at the old readers’ rates, independent unstratified binomial slots would clear the -0.15 lower-bound bar about 65.1% of the time against D23 and 49.5% against the smaller D11 book. These are not exact powers for A101–112’s within-theme bootstrap, shared texts or reader variability. The second sheet’s 99 → 123 → 144 of 220 separates pointer and pool increments, but lacks a large pointer-on arm (O837–844). The same-confidence comparison +0.021 [-0.045, +0.088] bins a post-selection variable, not a mediation test (O878). C35 and V35 confirm 273 distinct selected couplets without line reuse.

## Lower severity — keep the scope with the number

### D31 — direction control is secondary

I45; B23–36, 40–56. The primary contrast holds separately on both sets, with the permutation requirement and interval (P37–45; O31–37). The same neurons and random directions are used across sets (P21–31). The 12.0-point advantage is not a unique causal fraction. Eight layer-wise cyclic assignments share donors (P51–67; A74–83); the within-neuron permutations at A360–367 do not preserve those assignments. O50–55’s p = 0.0001 is conditional on that null, not a tail probability across independent whole assignments (C31; V31). The punctuation-only comparison spans zero.

### D37 — pooled effects hide opposite context effects

I51; B11–13, 18–42, 60–64, 78–91; P7–12, 32–65. The four contexts came from the dispatch, not queue.md:41. Fixed-page chance is raw at temperature 1, generation at 0.85 with intact context weights (O16–30, 35–55; C37; V37). “Costs next to nothing” hides opposite effects by context (O75–79). The 47 controls were selected for strong contexts, with table losses from 42.6% to 92.5% at the reported outer deciles (O169–172), not all close to the median. The 65% and 71% refer to within-history log-odds swaps (O157–164). Bare lookup suffices for a strong 歲→月 preference, not exclusively: O261, 298–300 show both the direct path and layers matter. 冬 leads among cues seen at least 100 times (O85).

## Status and reproduction

Indexed by path rather than filed notes at audit start: runs/20261225-burn-D78-v/brief.md:8–24 extends D31 on layer 0 and distinguishes the original reader list from fresh classifications. Under the same prefix, D80-v/brief.md:12–23 attributes most of the natural 冬 advantage to history rather than the cue. D83/brief.md:48–58 addresses D30 B117–119: the L0H0 effect crosses 也; on fixed pages most of the pointer-cut gain comes at entry to 愛, not completion. These are follow-ups, not corrections of measured rates.

Additional run-local rereads, not treated as filed revisions: runs/20261225-burn-D34-reread/brief.md:16–26 (source of the length-cue check), D35-reread/brief.md:14–26 under the same prefix (large vs small off remains uncertain), D38-reread/brief.md:32–40 (whole-poem trend clears for another reader; slope difference unresolved). These do not retroactively alter the original verdicts.

D26 O5–8 records start/stock gates; O275 ends without its own closing weight receipt. STATE.md:67 records the parent check. The other cards have terminal weight checks for model work in their outputs. The verification checked the live weight-file digest before and after without loading the model. The original audit scripts remain in their own directory. Reproduce this verification from runs/20261225-burn-audit-3-v/ by running evidence.py, recount.py, order.py, sensitivity.py and collect.py in that order via the campaign dpy wrapper. The original audit’s PREREG records a dated refinement after inspection; the checks here are diagnostics, not fresh evidence from new poems. Its amended file does not independently date the first version.

## Verification

FIX, not a reversal of the underlying decisions. Independent code reproduced the numerical headline inventory, checked the source excerpts and recomputed the saved-data diagnostics. Corrections to audit-3:

- D35: added the missed pooled-quality overclaim at B64–65, separated the individual sheets from the pooled comparison and verified the exact zero lower endpoint. The supply result and the larger-pool comparison are separate.
- D36: specified the denominator used by the equal-length calculation, provided an integer witness, and flagged the lack of a sensitive absence test behind B46–50. The original audit’s objections to the supposed size bounds stand.
- D28: corrected the D50 pointer citation from generated-summary lines to the cue test and distinguished the shared D50/D63 poems from D28’s cache. The shift and control count stand.
- Replaced the filing pointer and reproduction instructions for this corrected copy. The original ledger and all original runs remain unchanged.
