# D176-v implementation notes, 2026-12-27 EST

After reading the submitted evidence, before verification inference: the first checker run omitted the frontmatter identifier daughter-eim1 from the numerical crosswalk (KeyError on brief line 2); added that link to the model identifier. The next run completed the crosswalk but found no optional NumPy module in the dpy environment before attempting the normal load. No install or environment change. Switched to torch operations, maintaining independent score construction and switch-order calculations and the stock endpoint comparison, using the same registered resampling stream. No change to the verification protocol or D176.

2026-12-27 EST: the torch-only run reached the primary replay and then halted printing the planning approximation (literal percent in a percent-format string). Switched that print to an f-string and restarted. The torch optional NumPy warning does not prevent inference.
