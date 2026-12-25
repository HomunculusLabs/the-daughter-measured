"""Design-time look at D21's stored receipts only (sweep.pt, posthoc.pt). No model run, no new poems."""
import torch
D = "/home/t3rpz/.hermes/profiles/maple/cron/daughter-lane/runs/20261224-wave3-D21/"
s = torch.load(D + "sweep.pt", weights_only=True)
p = torch.load(D + "posthoc.pt", weights_only=True)
print(s.keys(), {k: (tuple(v.shape) if hasattr(v, "shape") else type(v)) for k, v in s["main"]["sweep"].items()})
print({k: (tuple(v.shape) if hasattr(v, "shape") else type(v)) for k, v in p.items()})
n = s["main"]["sweep"]["nat_n"]
print("own moments per neuron: total", float(n.sum()), "L0", float(n[0].sum()), "L1", float(n[1].sum()), "median", float(n.median()), "min", float(n.min()), "max", float(n.max()))
import json
voc = json.load(open("/home/t3rpz/Projects/daughter-eim1/config.json", encoding="utf8"))["vocab"]
f = lambda c: {"\n": "⏎", " ": "␣"}.get(voc[c], voc[c])
def sh(d):
    q = d.clamp(min=0); M = float(q.sum()); v, o = q.sort(descending=True); r = v / M
    return M, float(r[0]), int((r.cumsum(0) < 0.9 - 1e-12).sum()) + 1, " ".join(f"{f(int(c))} {100*float(x):.0f}%" for c, x in zip(o[:6], r[:6]))
for name in ("main", "small"):
    for l, j in ((1, 41), (1, 87), (1, 125), (1, 43)):
        d = s[name]["sweep"]["nat_d"][l, j]
        neg = (-d).clamp(min=0)
        print(name, l, j, "n", int(s[name]["sweep"]["nat_n"][l, j]), "own:", sh(d), "| takes from:", " ".join(f"{f(int(c))} {100*float(neg[c]/neg.sum()):.0f}%" for c in neg.argsort(descending=True)[:4]))
    for l, j in ((1, 41), (1, 87)):
        print(name, l, j, "clamp:", sh(s[name]["sweep"]["d"][l, j, 1]))
moon = voc.index("月")
tot = s["main"]["sweep"]["nat_d"][..., moon] * n
o = tot.abs().reshape(-1).argsort(descending=True)[:8].tolist()
print("月, summed own-moment change per 19,200 positions:", [(f"L{i//128} n{i%128}", round(float(tot.reshape(-1)[i]), 2)) for i in o])
