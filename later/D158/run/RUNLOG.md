D158 implementation notes, 2026-12-27 EST

12:48: First dpy generate.py completed the archived D47-repl.cut1 gate, then failed printing the power-planning line (unescaped literal percent sign). No fresh poems sampled in that call. Escaped percent for logging, retry from the beginning via dpy analyze.py. No protocol or sample change; PREREG.md fixed.

The retry completed, using the entire planned sample. check.py re-parsed the free texts and spot-replayed branch RNG against stock forward. The first number grep found the old archive's poem count was not printed as a literal in output.txt (the old seed limits were). That incidental count was removed from the brief. No change to estimates.
