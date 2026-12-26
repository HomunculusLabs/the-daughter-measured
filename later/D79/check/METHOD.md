# D79-v | filing check

The filing decision is in VERDICT.json. The text and experiment being checked are in ../20261225-burn-D79, which this run treats as read-only. Nothing here is a new fit, intervention on disk or further discovery study. References below are to that run's PREREG.md, analyze.py and output.txt unless noted. Times and hashes are consistency evidence for preregistration; they cannot prove when an idea first occurred to the writer.

## Independent replay

Run from this folder, in order, under the campaign's CPU policy:

    dispatcher/dpy replay.py
    nice -n 15 node evidence.js
    dispatcher/dpy inference.py

The scripts append to this run's output.txt; the text-only source crosswalk can also run while replay is in progress. Original quotations there are explicitly distinguished from fresh measurements. The local .pt files contain per-event results and a vector of control effects, not weights. The verifier uses the shared loader, stock forward for an implementation check and stock generator for archive probes; it never imports D79's implementation or its verification program.

The fresh reader multiplies Q and K into separate bilinear forms for the previous and current token and contracts V and O before applying attention. It silences the actual post-ReLU coordinate before projecting the sender, transplants actual recipient coordinates before projecting the last MLP, and evaluates the final readout from that state. Copy mass is computed by adding exponentials of pointer scores to exponentials of word logits by character, discarding the masked character, applying the inverse-temperature power and normalizing. The stock joint partition cancels. This avoids sharing the original reader's score helper, residual-difference patch and probability code. The independent reader is checked against stock cache interventions on genuinely truncated D32 prefixes before the D26 analysis.

For D26 the reader crops by the last requested position, with no filtering on what comes after 聽. It restores original chronological order, writes its own event table before comparing with D79's, and checks event key, target, activation, probability, effects and diagnostic fields. The main-arm controls include explicit equal-length vector subtractions, a subset-weighted Shapley calculation rather than order enumeration, and a separate sweep over recipients. The exploratory 聽 and 夢 rows are recomputed; the other non-聽 aggregates, not quoted by the brief, are checked in source only. The D32 anchor is not pooled; the warm arm is not a second vote.

Inference uses histograms of draws from the full list of poems, including poems with no hit. Numerators and denominators are aggregated inside each draw, then ratios taken; uncertainty is not computed as if repeated positions within a poem were independent. It uses the registered random stream, a separate implementation of empirical percentile interpolation and a poem-level sandwich standard error check. The decision is about both directional effects minus the registered fraction of T, not significance of the pooled average versus zero. The standalone and double-silencing controls test available scale; an exchange of the trio is a stronger sensitivity check as it also goes through the transplant machinery. It is secondary, not a relaxed definition of the tested path.

## Reading the claims

The article's percent-of-sender figures use the average of two signed probability contrasts divided by the sender's total. Table differences in percentage points are a different unit. The exploratory 聽 versus 夢 percentages instead use intact probability as denominator. The half-silence result has its own total as denominator. The direct-versus-heads result is on the clean background, accounting for the small opposing attention contribution; it is not a claim that no attention path exists. Final-addition shares allocate interactions, not uniquely identified natural mechanisms. The recipient sweep describes its stated subset; no rank is a p-value. None of these measures is a free-generation effect, an estimate of the training corpus, or evidence for semantics of seeing. No additional result from these checks should replace the registered decision.
