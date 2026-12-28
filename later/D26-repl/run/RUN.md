# D26-repl local runbook

All paths relative to this run directory. No package installs; the original loader has CPU Torch and safetensors, no NumPy needed. Run one command at a time, waiting for the previous success. The two generation stages and the fresh control battery can be long. Never run outside this directory.

    dispatcher/dpy sample.py anchor
    dispatcher/dpy analyze.py anchor
    dispatcher/dpy sample.py fresh
    dispatcher/dpy analyze.py fresh
    dispatcher/dpy check.py
    dispatcher/dpy check_receipts.py

check.py is an internal independent-formulation check: stock spot draws, direct string counts, counter-based block divergence, exact site IDs, subset replays of the interventions, and a vocabulary reconstruction from the residual stream. check_receipts.py is a final text/receipt lint, not a scientific review.

sample.py independently implements a cached batched autoregressive sampler with one seeded torch.multinomial stream per poem. The original D26 corpus is compared in memory only after new generation. The new .jsonl.gz archives are one JSON string (prompt included) per line in increasing seed order. Header hashes identify the exact archives for this execution; gzip timestamps can vary across replays. analyze.py reads only its own stage's new archive; the anchor.pass digest gates fresh sampling. probe.py implements S4/S9 and matched-prefix tests against stock Daughter.forward. The stock reader's input lookup is replaced only on a shallow, in-memory view. No unembedding edits. Prefixes are batched and right-padded, read out at the endpoint, never at a pad. The control panel (panel.py) reuses causal history, branches only at the last position, and computes vocabulary-only probabilities by a softmax over vocabulary logits. Stock verification of that branch separately subtracts the actual copy distribution before renormalization. The archived probe_anchor_v1.py has the initial auxiliary ON-list bug explained in ADDENDUM.md; replay with probe.py to print the corrected lists in both arms. Times and SHA256 digests will not all be invariant across runs; poem characters and numerical claims should be.

output.txt concatenates sample- and analysis- receipts in phase order. The TSVs are audit data: ranks by comparison token, neighbor histograms, sites by seed and prompt-indexed position, and the control panel by token and by site. A dash in the document prose is not a negative unless attached to a number. Effects are changed minus stock, in percentage points; JS is divergence in bits, not its square root. The manuscript and proposed index line are local only, not filed. Independent campaign verification is separate from internal numerical checks.
