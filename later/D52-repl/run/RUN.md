D52-repl — execution and artifact map

Scope: independent replication, not a continuation of .cut1. Until the registered verdict was computed, I had read that run's registration, not its outputs, implementation or generated text. No prior worker traces used. See the dated post-verdict audit below. Source run: ../20261225-wave7-D52. The only files the analysis reads from it are corpus.txt.gz (exact comparison after drawing the anchor) and output.txt (reference hash). No model import from the source run.

Execution from this directory, one job at a time:

    dispatcher/dpy machine.py anchor | tee anchor_build.log
    dispatcher/dpy analyze.py --staged-anchor | tee output.txt
    dispatcher/dpy draws.py | tee -a output.txt
    dispatcher/dpy reconcile.py | tee -a output.txt
    dispatcher/dpy verify.py | tee verify.txt

2026-12-25 22:37 EST — After the main verdict and the stock draw appendix, a duplicate-followup check surfaced a claim about top-k paths in .cut1/followups.json. I then read the .cut1 brief, exploratory note and witness lines in its output, for the first time. These were unknown at registration and are not priors for this fresh test. Reconcile only the five specific alleged exceptions using their seeds and step numbers with stock generate and sequential forward; count ties against every step. No adoption of that worker's corpus, traces, implementation, denominator, frequency estimate or other results. Report any confirmed counterexamples prominently, separate from the verdict.

2026-12-25 22:30 EST — Deviations: none to the registration. After the fresh trace printed its emission counts, I added draws.py for a descriptive stock replay of the observed first emissions in both ghosts. The appendix does not change any test or select a subgroup of the observed winners.

The last command requires the final brief and index. For a single-command scientific rerun, omit the first job and omit --staged-anchor. Do not rerun in place over the artifacts of record. Keep the same lane-relative layout, stock tools and weights. analyze.py will regenerate the anchor, compare it, then generate and measure the new panel. Numeric results are deterministic here, timings and environment diagnostics are not.

machine.py: one delayed-key cache per attention head and pointer; batched autoregression with a separate seeded torch random stream per poem. A shared-prefix branch evaluates last-token substitutions on the reading test. Both paths are gated against the stock port.

measure.py: stock forward with an observation point at the pointer input for the vocabulary-only logits. First-draw masks are per character, not per batch. Causal output interventions are exact single-column logit shifts at fixed histories without the target. For an already normalized target probability p and shift d the result is p exp(d)/(1-p+p exp(d)); for the final sampler use d/T on q because the copied mass of the absent token is zero. The adjusted rank of a downshifted rare token uses a left insertion point into the old sorted costs; its own old cost is already below the new one. Input treatment for reading removes the two contributions from 貓's input embedding only; all output rules stay fixed. C4 intervals resample slots, not character labels; C2 intervals resample poems, not tokens.

{anchor,fresh}.txt.gz: one decoded poem per line, prompt included; ⏎ represents a newline. Spaces unchanged. {anchor,fresh}_trace.pt: torch.load(..., weights_only=True) of local trace dictionaries, not checkpoints. Row i is seed first_seed+i. Column t predicts tokens_including_prompt[i,t+1] on the prefix ending at t. Vocabulary order for the last axis of the aligned measures is 貓 then 幸. offset_from_last_tilde counts positions from the last ~ to t, zero at a ~. Non-censored positions are those with already_seen false. {anchor,fresh}_cards.tsv gives every sampled alternative tag pair and its respective lifts. Logs: output.txt is the result of record, verify.txt the mechanical checks. poem.txt is a stock ritual draw outside the measured panels.
