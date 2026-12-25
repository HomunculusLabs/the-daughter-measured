"""D32, before the prereg: how many poems does this question need? (run 20261224-wave4-D32)

Counts on poems other runs already saved. The model is not loaded and no neuron is silenced here.
"""
import gzip
import json
import os

import torch

RUNS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with gzip.open(os.path.join(RUNS, "20261224-wave4-D26", "corpus.jsonl.gz"), "rt", encoding="utf8") as f:
    poems = [json.loads(line) for line in f]
n = torch.tensor([sum(p[i] == "聽" for i in range(len(p) - 1)) for p in poems], dtype=torch.float64)
k = torch.tensor([p.count("聽見") for p in poems], dtype=torch.float64)
N = len(poems)
p = float(k.sum() / n.sum())
print(f"D26's {N} poems, untouched, temperature 0.85: 聽 with a next character {int(n.sum())} "
      f"({float(n.mean()):.3f} per poem), 見 next {int(k.sum())}, share {p:.4f}")
print(f"poems with at least one 聽: {float((n > 0).double().mean()):.3f}")
# standard error of the share, poems as the unit (ratio estimator)
se1 = float(((k - p * n) ** 2).mean().sqrt() / n.mean())          # for one poem
naive = (p * (1 - p) / float(n.mean())) ** 0.5
print(f"spread for one poem {se1:.3f}, if every 聽 were independent {naive:.3f}: design effect {(se1 / naive) ** 2:.2f}")
print("95% half-widths if the conditions were independent samples (same seeds can only help):")
print("  poems per condition | one share | drop of one condition | both minus the sum of the two alone")
for m in (1600, 4000, 8000, 12000, 16000):
    s = 1.96 * se1 / m ** 0.5
    print(f"  {m:19d} |   {s:.4f}  |        {s * 2 ** 0.5:.4f}         |  {s * 2:.4f}")
z = lambda d, m: d / (se1 / m ** 0.5 * 2 ** 0.5)
phi = lambda x: float(torch.special.ndtr(torch.tensor(x, dtype=torch.float64)))
print("chance that the 95% interval of the drop ends above 0, if D21's numbers are right:")
for m in (1600, 8000):
    print(f"  {m} poems: " + ", ".join(f"{name} ({d:.3f}) {phi(z(d, m) - 1.96):.2f}" for name, d in
                                      (("n51", 0.018), ("n117", 0.029), ("both", 0.047))))
