# D97-v — independent filing check

Scope: a new verifier, not a new trial or a blind prediction of the result. I read D97's registration, including the earlier W finding disclosed in its deviation, before registering. I read the brief and source afterward. I did not import or run the worker's analysis or verifier. The research question is whether a fixed descriptor edit changes local use, not whether the model can learn, translate or generate a grammatical cat poem.

## Decision: PASS unchanged

The complete independent run reproduced all 3/3 registered decisions; no subsampling fallback. The line-level audit matched 112 numeric tokens in the brief and 12 in the index, including metadata. Regenerating the 1024-poem bank and scoring the entire target-by-donor matrices gave 80.81% of mean placement KL and 84.13% of mean continuation KL removed. The matched card beat 96.76% and 96.39% of the closest tag rivals, respectively. The 4999 reassignments per test gave p=0.000200 for each. Exactly 234/374 were unique winners in both. 次 remained the sole non-improver for reading. All per-donor fields agreed at printed precision, including those computed from the 28320 held-out substitutions. No deviations affecting the analysis; the documentary script's initial missing frontmatter mapping and repair are recorded in output.txt.

## Reproduction path

- `core.py` uses the stock class for direct probes and an independent incremental generator for the fresh bank. It concatenates projections, stores shifted keys, adds exponentiated pointer scores to vocabulary weights by ID, then applies the temperature to the sum and normalizes. The joint partition cancels. Unknown tokens have zero sampling weight. The generated text for reuse is in `fresh.txt`, with line breaks represented by ⏎.
- `verify.py` computes W using a non-cat partition and a separate unnormalized cat score instead of updating the old log odds. This is valid only on cat-free prefixes. The stock bank actually had no cats. It scores all cards on the target's identical risk set. Incidence has a different risk set: no restriction on the donor. It multiplies the preceding non-cat likelihood ratios, not the current step's. It checks the path calculation against directly edited forwards.
- `verify.py` finds D52 first occurrences by time-column masks and argmax. It branches from the unaltered histories for stock, matched and a diagnostic wrong card (the next donor in vocabulary order, wrapping around). For that last arm it also uses that wrong card's W mass on the true target's slots. No next-character exclusion in H, except the normal sampling mask; an immediate donor repeat is scored as a cat. The cyclic control is an extra challenge to H, not a new verdict rule.
- `reader.py` interleaves donor, full, tag and sound inputs on a shared past. It deletes cat mass before normalization, so no changed cat output is needed. For each target it also excludes that donor's mass from every reference and candidate on the same prefix. It checks conditional KL on explicit new Daughter instances. The independent direct maximum absolute error on the 歲 check was 1.09912e-14; deliberately using 記 for the partial cards gave 5.541e+00, the archived failure. The worker's quoted 8.438e-15 is its own logged maximum, not a tolerance or a required exact value for another implementation.
- `receipts.mjs` is a text-only audit. It maps every numeric token by brief/index line to the relevant output lines, checks the table against the output, reaggregates donor rows and verifies hashes. In memory, undoing only the reported index change, added receipt lines and added fork check recovers exactly the code digest in the blocked output. The original registration matches that output and is a byte prefix of the later one. This supports the correction narrative; local receipts are not an independent timestamp service.

## Attempts to break the inference

The W and R targets include the same descriptor the cat receives. This is intentional, not a hidden test of generalization to unknown words. The question is how much of *actual donor behavior* survives retaining the cat's own vectors and bias. The held-out targets, wrong-card matrices, near rivals and reassignment null distinguish that effect from merely changing a card. There are 374 donor labels but 373 distinct cards: 裏 and 裡 coincide. The code gives half credit for distance ties, does not call a shared best a unique win, and permutes labels, not independent observations. The p-values measure specificity on this finite vocabulary; they are not population-level evidence from independent words.

The held-out substitution gains are means per donor, not improvements in every slot or reliable decisions about every rare character. Some donors have only 5 selected occurrences. The next-donor placebo did not pass: macro gains -0.039944 and -0.393746 nats; both means positive for 75/374, versus 368/374 with the matched card. The selected poems come from the same model under different seeds; these are not training examples.

The incidence comparison is supported at the stated precision as an estimate, not equality: 愛 minus stock paired mean 0.0000001427, paired SE 0.0000035228. This is why I accept the brief's “barely moves” for this card and sampling setup. The reported range across donors rules out treating this as a general invariant. I read the verb illustration as shorthand for a local frame; the text explicitly distinguishes probabilities from generated examples and disclaims learning or understanding.

## Reproduction commands

From this run directory, in order, with the campaign wrapper (single thread). Scripts append to `output.txt`.

    dispatcher/dpy core.py
    dispatcher/dpy verify.py
    nice -n 15 node receipts.mjs

The text-only receipt check can run during the second command. The terminal's optional NumPy import warning did not affect Torch operations. No weight file, original run, or shared project note was edited.
