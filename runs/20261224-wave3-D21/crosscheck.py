"""Independent recount for D21 (not part of the prereg run).

The sweep in analyze.py is vectorised. This recounts whole-corpus averages the slow way, one plain
forward per position of D02's 24 poems, with separate aggregation code, and compares them with what
analyze.py stored and wrote to write_census.tsv.
"""
import csv
import os
import sys

RUN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, RUN)
import analyze as A  # noqa: E402
import torch  # noqa: E402

data = torch.load(A.CACHE, weights_only=True)
small, m = data["small"], A.m
ids = A.corpus(A.CORPORA["small"])[:, :-1]
rows = {(int(r["layer"]), int(r["neuron"])): r for r in
        csv.DictReader(open(os.path.join(RUN, "write_census.tsv"), encoding="utf8"), delimiter="\t",
                       quoting=csv.QUOTE_NONE) if r["corpus"] == "small"}


def stock_dist(x):
    """Her sampling distribution straight from the stock forward."""
    lp = m.forward(x[None])[0, -1] / 0.85
    lp[1] = -torch.inf
    return lp.softmax(-1)


def label(d):
    add = sorted((float(x) for x in d if x > 0), reverse=True)
    total, run, n = sum(add), 0.0, 0
    while run < 0.90 * total - 1e-12:
        run += add[n]
        n += 1
    c = "inert" if total < 0.001 else "single" if add[0] / total >= 0.5 else "few" if n <= 10 else "broad"
    return c, m.vocab[int(torch.stack([torch.as_tensor(x) for x in d]).argmax())], add[0] / total


bad = 0
for l, j, view in ((1, 43, "clamp"), (0, 40, "clamp"), (1, 99, "own"), (0, 23, "own"), (1, 101, "own")):
    v90, mx = float(small["reads"][l]["v"][j, 1]), float(small["reads"][l]["mx"][j])
    d, n = torch.zeros(384, dtype=torch.float64), 0
    for p in range(len(ids)):
        for t in range(80):
            x = ids[p, : t + 1]
            if view == "clamp":
                d += A.brute(x, l, j, v90) - A.brute(x, l, j, 0.0)
                n += 1
            else:
                cache = {}
                m.forward(x[None], cache)
                if float(cache[f"layers.{l}.mlp"][0, -1, j]) > 0.10 * mx:
                    d += stock_dist(x) - A.brute(x, l, j, 0.0)
                    n += 1
    d /= n
    stored = small["sweep"]["d"][l, j, 1] if view == "clamp" else small["sweep"]["nat_d"][l, j]
    diff = float((d - stored).abs().max())
    c, top, share = label(d)
    r = rows[(l, j)]
    want = (r["write_class"], A.unfmt(r["top_char"])) if view == "clamp" else (r["own_moments_class"], A.unfmt(r["own_moments_top"]))
    ok = diff < 1e-9 and (c, top) == (want[0], m.vocab[want[1]]) and n == (1920 if view == "clamp" else int(small["sweep"]["nat_n"][l, j]))
    bad += not ok
    print(f"L{l} n{j} {view:5s}: {n} positions, max difference from the sweep {diff:.1e}; recount says {c}, "
          f"{A.fmt(m.id[top])} {share:.2f}; write_census.tsv says {want[0]}, {A.fmt(want[1])} -> {'OK' if ok else 'MISMATCH'}")
print("CROSSCHECK:", "all agree" if not bad else f"{bad} MISMATCHES")
sys.exit(bool(bad))
