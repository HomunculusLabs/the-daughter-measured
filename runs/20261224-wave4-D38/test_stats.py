"""Does analyze.py call a line a line, a step a step, a hump a hump? Made-up data only, no poems."""
import contextlib
import io
import sys

sys.dont_write_bytecode = True
import torch

import analyze as A

torch.set_num_threads(1)
g = torch.Generator().manual_seed(5)
bad = 0


def quiet(f, *a):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a)


def expect(label, ok):
    global bad
    bad += not ok
    print(f"  {'OK  ' if ok else 'FAIL'} {label}")


def planted(shape, noise=0.12, n=5000):
    base = torch.tensor([0.82 - 0.13 * shape(d) for d in A.NINE], dtype=torch.float64)
    num = base + noise * torch.randn(n, 9, dtype=torch.float64, generator=g)
    y, Y = A.resample(num, torch.ones_like(num))
    r = quiet(A.curve_report, ("x",), {"x": y}, {"x": Y})["x"]
    return r, abs(r["bend"]) <= 0.10 and r["largest"] <= 0.5, r["largest"] > 0.5 and r["low"] > 1 / 3


r, line, brk = planted(lambda d: d)
expect(f"straight line: straight, no break (bend {r['bend']:+.3f}, largest quarter {r['largest']:.3f})", line and not brk)
r, line, brk = planted(lambda d: float(d > 0.6))
expect(f"step at 0.6: not straight, break (bend {r['bend']:+.3f}, largest quarter {r['largest']:.3f})", not line and brk)
r, line, brk = planted(lambda d: d * d * d)
expect(f"cubic: not straight (bend {r['bend']:+.3f}, largest quarter {r['largest']:.3f}, half way {r['half']:.3f})", not line)


def sheet(p_two, n=80):
    """n seeds, marks 2 / 1 with the given chance of a 2 at each setting; a tenth of the texts shared by two settings"""
    items = []
    for s in range(n):
        ks = [[k] for k in range(5)] if s % 10 else [[0, 1], [2], [3], [4]]
        for at in ks:
            m = 1 + int(torch.rand(1, generator=g) < p_two[at[0]])
            items.append({"seed": s, "at": at, "mark": m, "why": "-" if m == 2 else "s", "text": "~" + "你我他" * 5, "guess": 2})
    return quiet(A.read_report, "x", items, range(n))


hits = {name: [0, 0] for name in ("flat", "falling", "hump", "small hump")}
for name, p in (("flat", [0.45] * 5), ("falling", [0.55, 0.5, 0.42, 0.33, 0.25]), ("hump", [0.3, 0.6, 0.65, 0.6, 0.3]), ("small hump", [0.45, 0.5, 0.5, 0.45, 0.3])):
    for _ in range(20):
        M, trend, sweet = sheet(p)
        hits[name][0] += trend[1] < 0
        hits[name][1] += sweet
    print(f"  {name:10s} of 20 made-up sheets: trend called downwards {hits[name][0]}, sweet spot called {hits[name][1]}")
expect("flat sheets rarely trigger anything", hits["flat"][0] <= 3 and hits["flat"][1] <= 2)
expect("falling sheets show the trend and no sweet spot", hits["falling"][0] >= 16 and hits["falling"][1] <= 2)
expect("humps are found", hits["hump"][1] >= 18)
print("TEST:", "FAIL" if bad else "PASS")
