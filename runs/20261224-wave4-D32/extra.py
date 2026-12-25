"""D32 — E6, EXPLORATORY: does 聽見 come back as 聽得見? Counts on the saved poems, no model (run 20261224-wave4-D32).

  nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python extra.py 2>/dev/null | tee extra.txt
"""
import gzip
import os

import torch

RUN = os.path.dirname(os.path.abspath(__file__))
NAMES = ["intact", "n51", "n117", "both", "control"]
WORDS = ["聽見", "聽得見", "聽不見", "聽得", "夢見", "看見", "相見", "見"]
F64 = torch.float64
X = []
for n in NAMES:
    with gzip.open(os.path.join(RUN, f"poems-{n}.txt.gz"), "rt", encoding="utf8") as f:
        ps = [line[:-1] for line in f]
    assert len(ps) == 16000
    X.append(torch.tensor([[p.count(w) for w in WORDS] for p in ps], dtype=F64))
X = torch.stack(X, 1)                                   # poems x versions x words
g, reps = torch.Generator().manual_seed(20261224), []
for _ in range(100):
    pick = torch.randint(0, 16000, (100, 16000), generator=g)
    w = torch.zeros(100, 16000, dtype=F64).scatter_add_(1, pick, torch.ones(100, 16000, dtype=F64))
    reps.append((w @ X.reshape(16000, -1)).reshape(100, len(NAMES), len(WORDS)))
B, T = torch.cat(reps), X.sum(0)
Q = torch.tensor([0.025, 0.975], dtype=F64)
print("\n" + "=" * 100 + "\nE6 — by another road? Words written in the 16000 poems per condition (counts on the saved text, no model)\n" + "=" * 100)
for i, w in enumerate(WORDS):
    print(f"{w}: " + ", ".join(f"{n} {int(T[c, i])}" for c, n in enumerate(NAMES)) + ("; too rare for an interval" if T[0, i] < 50 else "; change " + ", ".join(
        f"{NAMES[c]} {100 * float(T[c, i] / T[0, i] - 1):+.1f}% [{100 * float((B[:, c, i] / B[:, 0, i] - 1).quantile(Q[0])):+.1f}, "
        f"{100 * float((B[:, c, i] / B[:, 0, i] - 1).quantile(Q[1])):+.1f}]" for c in range(1, 5))))
for c in (1, 2, 3):
    lost = T[0, 0] - T[c, 0]
    back = (T[c, 1] + T[c, 2]) - (T[0, 1] + T[0, 2])
    r = ((B[:, c, 1] + B[:, c, 2]) - (B[:, 0, 1] + B[:, 0, 2])) / (B[:, 0, 0] - B[:, c, 0])
    print(f"{NAMES[c]} silenced: {int(lost)} 聽見 fewer, {int(back):+d} 聽得見 and 聽不見, that is {100 * float(back / lost):.1f}% "
          f"[{100 * float(r.quantile(Q[0])):.1f}, {100 * float(r.quantile(Q[1])):.1f}] of the loss")
