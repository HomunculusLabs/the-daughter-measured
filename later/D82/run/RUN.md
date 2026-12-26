D82 • reproduction and execution note

This is a dispatched burn worker, not a scheduled queue tick. The task-specific limit is 90 minutes of wall time. The shared one-thread job uses the required dpy launcher and runs in the background. On 2026-12-25 19:58 ET the worker already had the D19 anchor, fresh prefix screens and interventions, and stock, entry, finish, off and warm free-writing corpora on disk. The local warming arms were still computing. At that checkpoint ps showed 00:06:27 CPU in 34:19 process wall time. This note records the intermediate state in case of interruption; use the end gates of output.txt, not the checkpoint, to judge completion.

The main run subsequently completed and passed the hash and first-split checks. A post-run display bug and the preserved originals are documented in PREREG.md. retabulate.py was a one-time replay from the initial receipts to correct the duplicated counts in the interval table; it is not needed in a new run.

Run from this directory, one at a time, using the burn dpy:

    dispatcher/dpy analyze.py
    dispatcher/dpy crosscheck.py
    dispatcher/dpy readout.py
    dispatcher/dpy verify.py

The first script regenerates rather than reuses local poems; it overwrites output.txt. The next scripts independently recount and add exploratory panels as described in SUPPLEMENT.md. The last script checks literals and completion flags, not scientific review. D19 archives, lane tools/common.py and the stock model installation are read-only dependencies. Each corpus contains one prompt plus continuation per line with line feeds stored as ⏎. off removes copying, warm sets global T=1, warmD and warmM set T=1 only on 的 and 名 steps respectively; entry and finish are the input-path interventions, not modified weights.
