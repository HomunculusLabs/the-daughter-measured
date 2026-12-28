2026-12-27 EST — verification implementation notes (PREREG unchanged)

The first verifier launch (model.log) stopped before model load: my chronology check used the closing mtime of sample.log as if it were the opening time. Stat showed the log opened before the compressed sample and closed after it. Changed the assertion to use closing times throughout and reran. This is a check-script error, not a problem in D129. The Torch environment warns about absent NumPy; these scripts use only torch and the standard library.

The second launch (model2.log) stopped after the stock check. My additional full-mark cross-check incorrectly expected literal 1s in raw weights. marks.py shows they are rescaled. Use literal 1s only in D15's recovered sheet and compare every family with the raw argmax (er separate per protocol) and D81. The intervention uses the unmodified raw descriptors.

The corrected measurement run is model3.log. The first statistics launch (stats.log) flagged an omitted entry in my manual numeric crosswalk (the row identifier in Open questions, brief line 43); added that line and reran. No changed estimands or verdict criteria.

The next statistics launch (stats2.log) reached the calibration and stopped at an integer by double matrix product. Cast sign draws to the outcome dtype for that product, preserving random seeds and draws.
