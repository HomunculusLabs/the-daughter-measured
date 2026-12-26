"""D49 timing probe. Throwaway seeds; prints seconds only, no text and no count (PREREG.md, Sizes)."""
import os
import sys
import time

sys.dont_write_bytecode = True
RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN))
sys.path[:0] = [LANE, RUN]
from tools.common import load  # noqa: E402
import torch  # noqa: E402
import steer  # noqa: E402

torch.set_grad_enabled(False)
m = load(threads=1)
rows = steer.rhyme_rows(m.vocab, os.path.join(LANE, "runs", "20261224-wave2-D15", "sheet.tsv"))
mates = (rows[:, None] == rows[None]) & (rows[:, None] >= 0) & ~torch.eye(384, dtype=torch.bool)
seeds = list(range(9009001, 9009101))
ok = all(m.decode(r) == m.generate("~", 80, temperature=0.85, seed=s)
         for s, r in zip(seeds[:3], steer.write(m, seeds[:3], mates)["ids"].tolist()))
print("stock writing equals generate() on 3 throwaway seeds:", ok)
for name, kw in (("stock", {}), ("stock, looking ahead", dict(watch=True)), ("pushed", dict(push=3.0))):
    t0 = time.time()
    steer.write(m, seeds, mates, **kw)
    print(f"{name}: {(time.time() - t0) / len(seeds):.4f} s per poem")
