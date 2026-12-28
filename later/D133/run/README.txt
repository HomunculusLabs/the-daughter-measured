D133 — cold restart and reproducibility

Start in the run directory, from a copy of the code and PREREG.md and RUBRIC.txt only if rebuilding. Use the wrapper for every model job (one at a time):
dispatcher/dpy generate.py

The generator emits only progress/gates and seals its preregistration, stock check, samples, rubric, randomized sheet and key hashes in sealed.sha256. Do not inspect key.tsv, receipts.json, cohort files, outcomes, report or analysis before grading. Nothing in this run writes weights. NUMPY is not needed.

Fresh-reader packet: ONLY RUBRIC.txt and sheet.txt. Keep label guesses alongside grades in original row order. For the original marks/ format, prefix each line of six grade/guess codes with its starting row number (decimal; leading zeroes OK); mark files go in ascending filename order. Freeze before unsealing, from this directory:
ruby lock.rb
sha256sum -c locked.sha256
dispatcher/dpy analyze.py

For ordinary replay with artifacts in place, check both sha256 lists then run the final dpy analyze.py, followed by the separately labeled post-hoc appendix:
dispatcher/dpy continuity.py
This appendix verifies the primary output hash and requires the original pre-fix.tar archive (see PREREG-addendum.md). For a different reader run analyze.py alone. Nonzero exits or a missing END PASS invalidate any old output. The analyzer recomputes stock checks including complete release paths, validates the hidden assignment, and reproduces outcomes.tsv and output.txt. The generator will refuse to replace different sealed data. Stock replay requires the original local daughter-eim1 package and common.py lane paths. A separately authorized reader should use a distinct copy for their grades; original grades are fixed.

In cohort files, source includes starter at index 0 and may contain unused stock lookahead. branches do NOT include the prefix. For m>0 their first m characters are the treatment, NOT scored output. branches["0"] contains 256 untreated draws so each m gets its own time-matched stock comparison. The outcomes.tsv table includes one pause row and one clock row for each seed/duration (identical text at m=0). i is matched pair index. dist is draws to next cut at trigger, release is draws to next cut at restart, ttl is remaining draws with an original copy on the page, wrong is relapse using next seed's anchor, lateR is final-half echo share. Full definitions and decision rule in PREREG.md. Weight files are not included.
