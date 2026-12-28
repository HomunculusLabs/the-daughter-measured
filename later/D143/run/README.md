# D143 run map

Use the campaign dpy wrapper from this directory, one command at a time. No external writes or installations needed. The following is the generation order, not required for inspecting the saved results:

    dispatcher/dpy sample.py
    dispatcher/dpy analyze.py
    dispatcher/dpy extra.py
    dispatcher/dpy check.py

Use a fresh run copy in the same layout for reproduction: sample.py writes local path archives plus sampling.json, progress.log and the separate ritual poem. Its time guard was for this run's clock; use the saved paths for identical analysis. analyze.py consumes the completed sampling.json (or invokes generation if absent) and writes the primary output and flat block export. extra.py appends the labeled post-verdict checks on archived data only. Re-exported gzip timestamps can change the file digest; compare numbers, not timestamped bytes. check.py tests report numerals and block arithmetic; this does not replace the campaign verifier. design.py is pre-experiment sample planning from prior published summaries only.

For a spreadsheet start with blocks.tsv.gz. One row per design, frame, seed, cue and pointer. Seed identifies the paired block. Shared and free are not independent. For each target, L is estimated delayed first-hit risk conditional on one auxiliary path. rel41 is the released probability at generated position 41. B_weighted on free text is L times probability of surviving the earlier steps along that path; on shared text it is the sum of first-use masses on actual B continuations. The same convention applies to B41_weighted. D_draw flags an actual late first in the target's own delay. *_mass sums probabilities up to or after first use as specified; these individual sums can exceed one. *_pre40_repeat includes initial use at 40. The two *word-specific* delays are F=花 and N=聲; B is always season-banned. The output header records the archive axes. No weights are stored here.
