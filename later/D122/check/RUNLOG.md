# 2026-12-27 — D122-v execution notes

The first attempt to start analyze.py stopped on import (no numpy in dpy), before model load or data processing. Changed the intermediate statistics file format to torch.save and removed the numpy dependency. No installs, no change to the preregistration or test logic. The shell and torch can emit environment warnings. The registered plan is preserved as originally hashed.

The second launch reached the D75 and frame checks but failed at the first batched positive-control mask due to a missing singleton dimension on the per-row index (42 versus 64). Fixed broadcasting and asserted exactly one boosted slot per row; restarting the same entire sample. No decision, control or analysis change.

Full model rerun succeeded. The first audit.py invocation then reproduced the tests but stopped on the citation ledger treating the model name in the required YAML tags as a measurement (unmapped brief line 2). Check that metadata exactly against the task and model path separately; keep the result and ID ledger for the body, index and proposed questions. Repeat audit.py only, on saved readouts. On the next run also added the omitted table header (line 18, L1H1) to the citation map after the same mapping check caught it. No results or gate changes.

After the receipt ledger passed, disambiguated the nearest long-gap lag citation: the same numeral also occurs in the older short-gap slot. Reran the saved-statistics audit with a byte comparison requiring all other output except the checker script digest to remain identical.
