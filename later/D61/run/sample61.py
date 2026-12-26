"""D61 stage 1: let both tributes write unprompted at temperature 1.0 and store text, token counts, summed odds and mean state.
Usage: sample61.py [scale]   (scale 1 = the preregistered 10,000 and 4,000 poems; smaller only for a smoke test, not stored)"""
import gzip
import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
sys.dont_write_bytecode = True
import torch  # noqa: E402

torch.set_num_threads(1)
RUN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, RUN)
import readers as R  # noqa: E402

scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
for cls, n, tag in ((R.S, 10000, "sksq96"), (R.P, 4000, "poeti")):
    t0 = time.time()
    m = cls()
    n = int(n * scale)
    poems, odds, state, steps = R.write(m, n, seed=20261225)
    tokens = sum(len(p) for p in poems)
    done = sum(m.done(p) for p in poems)
    print(f"{m.name} {tag}: {n} poems, {tokens} tokens, {steps} steps, {done} stopped by themselves, {time.time() - t0:.0f} s", flush=True)
    if scale == 1.0:
        with gzip.open(os.path.join(RUN, f"poems-{tag}.jsonl.gz"), "wt", encoding="utf8") as f:
            for p in poems:
                f.write(json.dumps({"ids": p, "text": m.text(p)}, ensure_ascii=False) + "\n")
        torch.save({"odds": odds, "state": state, "steps": steps}, os.path.join(RUN, f"stats-{tag}.pt"))
