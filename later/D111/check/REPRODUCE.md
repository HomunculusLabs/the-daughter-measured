# D111-v | same-model independent code check

Run in the verifier directory, with the original sibling directories and timestamps in place:

    dispatcher/dpy replay.py
    dispatcher/dpy audit.py
    dispatcher/dpy receipts.py

`replay.py` uses the unmodified stock sampler plus a separately coded text-based CUT. It checks the historical anchor and a sample with free generation, then every stored draw by scoring the entire causal page and replaying the multinomial stream. Matching every prefix decision checks the whole trajectory, not just the final string's likelihood. No weights written. No NumPy required.

`audit.py` does not import the original worker's scripts. It reconstructs the two views from gaps in the raw strings, replays the randomization, checks the anonymous pages and joins the individual answers. It compares all joined fields and independently recomputes results including the paired bootstrap via resampling-count matrices, McNemar by enumeration, Wilson by quadratic inversion, and planning power from rejection regions. It checks the original lock contents and timestamps, not a transcript of page openings. It adds separate verifier sensitivities, not verdict gates: exact side-balanced guess tests within each format; grading in the two sessions without the timing flags (different seeds per format); and the matched subset retaining only the first page from the two sessions in question. These checks do not isolate length as a cause or resolve reader uncertainty.

`receipts.py` checks the report literals and historical baseline, stages the unchanged verified data companions with the corrected scope note, and appends filing receipts. Source locations are relative to this run except for the stock model and dpy. A file copy that does not preserve original timestamps is not a substitute for the provenance check.

2026-12-27 execution note: the first filing run stopped because the main audit checked the original joined.tsv digest but did not print it for the companion-copy assertion. Added an explicit matched-digest receipt to audit.py before rerunning the checks. No selection, analysis or verdict rule changed.
