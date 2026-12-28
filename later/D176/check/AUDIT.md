# D176-v — PASS for unchanged filing

Same-model check, independent implementation, not a fresh-sample replication. Run the campaign dpy wrapper here on verify.py, then scope.py. See RUN.md for verifier-only setup issues and output.txt for the line-by-line crosswalk and replay receipts. Neither script runs the source worker's analysis.

Scope and provenance

- Numeric occurrences mapped to the source output: brief 97, index 10, follow-up 7; none missing. Checked the magnitudes reported as losses against signed rows, not merely the presence of strings. The follow-up is a proposed intervention, not evidence that the key half contains only the character identity.
- Timestamps, the embedded pins at generation and analysis, and the pre-addendum output digest agree with the stated order. The primary sample, exclusion, edit, mixture, paired resampling and decision follow the registration. The explicitly post hoc score swaps and matched-case sensitivity are separate. No evidence of outcome-driven changes. Local file history alone cannot certify authorship or timing independently.
- Scanned all 32000 stored poems, not just the selected prefixes. Of 519 hits, 3 had their first 疼 at the final position. Replayed 23 complete poems via stock generation, not the whole archive, plus the separate ritual poem. Rebuilt D109 calibration separately from its archive. No seed overlap. Identical prefix spellings were not collapsed: seeds are the units.

Numerical checks

- Recomputed both endpoints for every eligible prefix with separate predecessor and same-position score products, direct exponentiated weights, per-character slot summation and independent switching arithmetic. Also compared to stock forward with an input-only delta: maximum final-probability error 1.4433e-15. Rebuilt all fields of sites.tsv, matched.tsv and prior_pairs.tsv, including row selection and order. Independently reproduced 577 output lines at display precision. The generation manifest, follow-up, index, ledger hashes and stock weights check out.
- The target-dominance prediction is REFUTED by the registered joint rule. Signed extra -0.4377 pp [-0.5195, -0.3643], gross excess +0.4429 [+0.3704, +0.5233], gate loss lead +0.0617 [+0.0075, +0.1188]. This is narrow. The sample cleared both size floors; the planning approximation is 0.1233 SD at 516 sites, not a guarantee of high power for this particular lead. A second resampling stream still put the lower endpoint above zero. The matched-case lead is unresolved, as disclosed.
- Isolated-effect and sign-crossing checks pass. On no-stop pages retargeting is structurally zero, not a learned null. Only 18 position pairs, so keep this descriptive. For the repeat control the stop is required on the case page, while another first-疼 page supplies the Han token. As a stricter sensitivity, discarding controls without earlier 。 leaves 157 existing pairs and a similar target gap (-0.2655 vs -0.2573 pp). This does not balance syntax or prove an effect specific to punctuation.

Reading limits

The gate contribution is the effect of changing the mixing share, not an autonomous switch. The query-only gate-versus-target lead was +0.0002 pp [-0.0496, +0.0538]; the primary verdict compares the complete contributions. Likewise, the PERSON +0.5627 pp is the extra relative to vocabulary-only as labeled in the table, not an isolated gate effect (+0.4076). The PERSON total +0.2580 interval includes zero. The brief keeps the question at the next step on fixed prefixes; it does not infer a meaning of 疼 or a free-generation rate. No replacement brief, index or artifact needed.
