"""D32, before the prereg: which two neurons serve as the control? (run 20261224-wave4-D32)

A fixed rule, applied to activations on D21's 240 poems (seeds 101..340) and to D21's census table. It never
looks at 見's odds with a neuron silenced. The choice is copied into PREREG.md before anything is silenced.

Loudness of a neuron = its activation times the length of its output vector, i.e. how far it moves her state.
Eligible: layer 1, and D21 did not flag it on either of its corpora (write class broad, own-moments class
broad), and 見 is not the character it adds most in its own moments.
Match: for n51 and for n117, |ln ratio| of the mean loudness right after 聽 plus |ln ratio| of the mean
loudness over all steps. The pair with the smallest total wins; one neuron cannot serve twice.
"""
import csv
import os
import sys

sys.dont_write_bytecode = True
RUN = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.dirname(RUN)
sys.path.insert(0, os.path.dirname(RUNS))
from tools.common import load, poem  # noqa: E402

import torch  # noqa: E402

torch.set_grad_enabled(False)
m = load(threads=1)
TING = m.id["聽"]
rows = {}
with open(os.path.join(RUNS, "20261224-wave3-D21", "write_census.tsv"), encoding="utf8") as f:
    for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
        if r["layer"] == "1":
            rows.setdefault(int(r["neuron"]), []).append(r)
eligible = [j for j in range(128) if all(r["write_class"] == "broad" and r["own_moments_class"] == "broad"
                                         and r["own_moments_top"] != "見" for r in rows[j])]
ids = torch.tensor([m.encode(poem(m, s)) for s in range(101, 341)])[:, :-1]
acts = []
for c in ids.split(48):
    cache = {}
    m.forward(c, cache)
    acts.append(cache["layers.1.mlp"])
A = torch.cat(acts)                                   # poems x 80 x 128
size = m.W["layers.1.second"].norm(dim=0)
at = ids == TING
loud_t, loud_all = A[at].mean(0) * size, A.reshape(-1, 128).mean(0) * size
fires = (A[at] > 0.10 * A.reshape(-1, 128).max(0).values).double().mean(0)
print(f"{len(ids)} poems, {int(at.sum())} steps on 聽; {len(eligible)} of 128 layer-1 neurons eligible")


def line(j):
    r = rows[j][0]
    return (f"n{j:<3d} loudness after 聽 {float(loud_t[j]):.4f}, everywhere {float(loud_all[j]):.4f}, fires on "
            f"{100 * float(fires[j]):.0f}% of 聽; D21, own moments: {r['own_moments_class']}, {r['own_moments_top']}; "
            f"clamp pushes {r['pushes']}")


for t in (51, 117):
    print("target ", line(t))
dist = {t: {j: abs(float((loud_t[j] / loud_t[t]).log())) + abs(float((loud_all[j] / loud_all[t]).log()))
            for j in eligible if loud_t[j] > 0} for t in (51, 117)}
cost, a, b = min((dist[51][i] + dist[117][j], i, j) for i in dist[51] for j in dist[117] if i != j)
print(f"control for n51: n{a} (distance {dist[51][a]:.3f}); control for n117: n{b} (distance {dist[117][b]:.3f}); "
      f"total {cost:.3f}")
print("control", line(a))
print("control", line(b))
for t in (51, 117):
    near = sorted(dist[t], key=dist[t].get)[:6]
    print(f"nearest to n{t}: " + ", ".join(f"n{j} {dist[t][j]:.2f}" for j in near))
order = loud_t.argsort(descending=True).tolist()
print("loudest layer-1 neurons right after 聽: " + ", ".join(f"n{j} {float(loud_t[j]):.3f}{'' if j in eligible else '*'}"
                                                             for j in order[:20]) + "   (* not eligible)")
