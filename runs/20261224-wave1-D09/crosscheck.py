"""Cross-check of D09's headline numbers by a second route (writes crosscheck.txt via tee).

analyze.py reads the copy matrix from one forward pass per poem and derives the content scores
as log copy - position.2. This script instead runs generation step by step, records the
pointer's raw scores by wrapping Daughter._scores, and works from those in plain Python.
"""
import math
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from tools.common import load  # noqa: E402

import torch  # noqa: E402

m = load()
table = m.W["position.2"].tolist()
raw = {}
original = m._scores


def recording(x, name, index):
    s = original(x, name, index)
    if name == "pointer":
        raw["row"] = s[0, -1].tolist()
    return s


m._scores = recording
near = near_con = near_mass = n = budget = steps = same = 0
mass = [0.0] * 21
worst = 0.0
advantage, on_match = [], []
for seed in range(1, 25):
    g = torch.Generator().manual_seed(seed)
    window, nxt = [], m.id["~"]
    with torch.no_grad():
        for t in range(80):
            window.append(nxt)
            cache = {}
            lp = m.forward(torch.tensor([window]), cache)[0, -1]
            copy = cache["copy"][0, -1].tolist()
            steps += 1
            budget += sum(copy)
            if t >= 20:
                score = raw["row"]                                    # content + table, pre-softmax
                content = [score[j] - table[t][j] for j in range(t + 1)]
                derived = [math.log(copy[j]) - table[t][j] for j in range(t + 1)]
                shift = [a - b for a, b in zip(content, derived)]     # must be constant in a row
                worst = max(worst, max(shift) - min(shift))
                top = max(range(t + 1), key=score.__getitem__)
                top_con = max(range(t + 1), key=content.__getitem__)
                n += 1
                near += t - top <= 2
                near_con += t - top_con <= 2
                same += top == top_con
                near_mass += sum(copy[-3:]) / sum(copy)
                match = {j for j in range(1, t + 1) if window[j - 1] == window[t]}
                if match:
                    rest = [content[j] for j in range(t + 1) if j not in match]
                    advantage.append(sum(content[j] for j in match) / len(match) - sum(rest) / len(rest))
                    on_match.append(top in match)
                for k in range(21):
                    mass[k] += copy[t - k]
            lp[1] = -torch.inf
            nxt = int(torch.multinomial((lp / 0.85).softmax(-1), 1, generator=g))
mass = [v / n for v in mass]
bias = [sum(table[t][t - k] for t in range(k, 128)) / (128 - k) for k in range(21)]


def average_ranks(v):
    # values equal to 9 decimals count as tied (the table's k = 0 and k = 2)
    v = [round(x, 9) for x in v]
    return [sum(y < x for y in v) + (sum(y == x for y in v) + 1) / 2 for x in v]


ra, rb = average_ranks(bias), average_ranks(mass)
ma, mb = sum(ra) / 21, sum(rb) / 21
rho = sum((a - ma) * (b - mb) for a, b in zip(ra, rb)) / math.sqrt(
    sum((a - ma) ** 2 for a in ra) * sum((b - mb) ** 2 for b in rb))

print(f"queries {n}, steps {steps}, mean copy budget {budget / steps:.3f}")
print(f"split check, log copy - table against raw content scores: largest row spread {worst:.1e}")
print(f"argmax share at k <= 2: observed {near / n:.3f}, content only {near_con / n:.3f}")
print(f"mass share at k <= 2 (per query): {near_mass / n:.3f}")
print(f"top target unchanged without the table: {same / n:.3f}")
print(f"Spearman, table bias vs mean copy mass: {rho:.3f}")
adv, share = sum(advantage) / len(advantage), sum(on_match) / len(on_match)
print(f"steps with a match {len(on_match)}; match advantage {adv:+.2f} nats; top target is a match {share:.3f}")

out = open(os.path.join(HERE, "output.txt"), encoding="utf8").read()
expect = {
    "near share": f"(a) argmax share at k <= 2: {near / n:.3f} ",
    "content-only near share": f"content only           {near_con / n:12.3f}",
    "unchanged share": f"unchanged on {same / n:.3f} of queries",
    "Spearman": f"k = 0..20: {rho:.3f} ",
    "copy budget": f"steps: {budget / steps:.3f} ",
    "match advantage": f"matching targets score {adv:+.2f} nats",
    "top target is a match": f"top target is a match: observed {share:.3f},",
    "steps with a match": f"at least one match: {len(on_match)} of {n} ",
}
bad = 0
for what, text in expect.items():
    ok = text in out
    bad += not ok
    print(("PASS  " if ok else "FAIL  ") + what)
sys.exit(1 if bad or worst > 1e-9 else 0)
