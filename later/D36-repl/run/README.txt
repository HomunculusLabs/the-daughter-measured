D36-repl: reproduce from this directory in order (one job at a time).
dispatcher/dpy anchor.py
dispatcher/dpy analyze.py
dispatcher/dpy verify.py

Phase 1 requires the original final D36 main script and reference output plus its D13, D15, D19 inputs, all under sibling directories in runs/. It takes many minutes. No original code is copied to this run. anchor.py executes the hash-pinned source under a local __file__ and a file-write guard. replay.txt is its unedited stdout. displacement.tsv and fake-pairs.json are REPLAY products, not independent data. anchor.ok pins that gate. Phase 2 checks the gate then starts from config and the weights, using the sibling D19 generated corpus only for a secondary calibration. No files reused from the interrupted run. SHA computation and readback by verify.py are mechanical checks, not a second reader's assessment.
