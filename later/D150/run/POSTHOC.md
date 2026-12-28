# D150 — 2026-12-27, after the registered test

First output SHA256 a0aebad9f9556b6f80ad2c6d6c7669d403886cbf6429a717b0a4e97ad64485d0 (the prefix ending just before the `=== ARITHMETIC` line). No changes to experiment, rows, rules or verdicts. The descriptive summary already shows positive mean shifts for both particles after 哪 and an even larger average shift in relative odds for 那. To make the interpretation concrete, count how often these comparisons go that way on exactly the same matched strings, how often 哪 beats the near-time control in magnitude, and how often the third-person change lowers absolute 嗎. These extra frequencies are post hoc, not tests. `paired_check.py` uses only stored numbers, recalculates the original contrasts and sign flips from the recorded probabilities as a mechanical check and adds the descriptive counts. No new model calls or new exclusions.

Recreate here with the supplied `screen.txt`, `lexcheck.txt`, `locked.json` and other inputs. All Python invocations below use the same wrapper from this run directory. To rebuild the pre-score decisions too, run `screen.py | tee screen.txt` then `lexcheck.py | tee lexcheck.txt` through that wrapper first. Those receipts include wall-clock times. The judge uses system LibIME, OpenCC and g++ as documented in `screen.py`, not user history. The main measurement uses the archived decisions without needing the judge installed again.

    dispatcher/dpy analyze.py | tee output.txt
    dispatcher/dpy paired_check.py | tee -a output.txt
