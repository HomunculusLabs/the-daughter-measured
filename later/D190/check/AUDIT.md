# D190-v — filing check

PASS. File the original D190 brief, index line and artifacts unchanged. Fresh same-model verifier, separate implementation; not another engine, another sample of poems or an independent human reading.

## Reproduction

The local preregistration predates inspection of D190’s results. Source timestamps and pinned hashes are consistent with registration before scoring and a display-only supplement afterward. They are not external proof of chronology. Checked the original task, plan, scripts, score layout, D53 archive and D123 anchors. The final read uses raw vocabulary probabilities: the two log changes use combined Han mass, which cancels in their difference. A positive difference is not evidence that each sign separately became more probable.

`replay.py` rebuilt the ribbons and natural samples from D53, including all 1453 exact matched pairs. It used explicit delayed keys and unpadded batches, recomputing the earlier states for the all-reads transplant. Across 38792 paired rows, 9 conditions and 4538664 scalar measurements, the largest difference was 5.00022246e-11, consistent with export rounding. Stock forward minus its copy mass differed by at most 6.106226635438361e-16 in my separate baseline check. `instrument.py` separately reran only the author's original reference checks to verify the implementation-specific 5.5511e-16 over 72 prefixes per condition. D123 controls, selected stock generations and the ritual poem reproduced. All original file and weight hashes held.

`audit.py` recomputed paired intervals and votes from the verified sign responses. It checked the 186 numeric tokens in the brief, 10 in the index and 8 in the follow-up, by line and meaning as well as literal presence. The natural keys, stored labels, all 729 exported table rows, curve means, first-positive gaps, and 81 plotted points and interval bars checked out. The follow-up poses a new intervention, not a claim to have run it. No scoring or sampling deviations. During checker development I disambiguated the log’s G and G edits lines and accounted for signed zero on one unchanged-donor Kall closure (−0 versus +0 at display precision). No gate or treatment changed.

## What survived attempts to break it

- A: the ？。 mean contrast moves from -0.36580 to +0.10105. The rise is +0.46685 intact, -0.10155 with the break link cut, +0.47616 with its neighbor cut. The specific cut matters. Short-gap suppression of the stanza mark also holds in absolute probability, not just the relative sign contrast.
- B: final-read predecessor rescue closes 81.15% of paired absolute error. All-reads is separate; the sham cannot explain the gain. Both registered intact-error floors clear 0.020.
- C: changing the current character moves the rise more by +0.10797 [+0.10423, +0.11162]. The current question also gives lower mean break attention in 54 of 54 matched cells. This is not a claim that its query alone sets the range.
- D: for ？？ the query beats the key but closes 48.81%, not the required 50%. Half-error minus residual is -0.00157 [-0.00308, -0.00005]. The estimated 80% detectable paired margin is about 0.00211624 nats under a normal approximation; the miss is close, not strong evidence for a universal ceiling. Alternate bootstrap draws also fail the required positive lower bound. The other votes have clear margins relative to their sampling errors. The combined edit and weight paste are diagnostics, not substitutions for D.

Natural checks are overlapping transfer views, not independent votes. Only one break is observed per prefix. The long ？？ cell is sparse; matching different poems holds gap, position and observed break fixed, not the words. The original brief observes these limits, treats the first positive gaps descriptively, and does not infer question comprehension or free-writing behavior.

Reproduce locally via the card’s dpy launcher in this directory, in order: `replay.py`, `instrument.py`, `audit.py`. The first creates `output.txt`; the others append. No need to run the source analysis in its original directory.
