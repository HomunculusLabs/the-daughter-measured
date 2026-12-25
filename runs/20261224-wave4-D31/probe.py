"""Timing probe, before the prereg: how many rows a second does the kernel do? Throwaway seeds 9001..9048,
as in the other wave runs. Prints seconds only, no effect of any neuron."""
import time

import torch

import kernel as k

t0 = time.time()
ids = k.write(range(9001, 9049))
print(f"48 poems written: {time.time() - t0:.1f} s")
t0 = time.time()
st = k.states(ids)
print(f"states: {time.time() - t0:.1f} s")
g = torch.Generator().manual_seed(1)
for D in (1, 8, 29):
    for l in (0, 1):
        rows, t0, worst = 0, time.time(), 0.0
        for j in range(0, 128, 32 if D > 8 else 16):
            a = st[f"act{l}"][..., j]
            dirs = torch.randn(D, 128, generator=g, dtype=torch.float64) * 0.02
            dirs[0] = k.SECOND[l][:, j]
            for p, t in k.by_poem(a > 0.10 * a.max()):
                P = k.pushes(l, j, st, p, t, a[p, t], dirs)
                rows += P.shape[0] * P.shape[1]
                worst = max(worst, float((P[1] - st["P"][p, t]).abs().max()))
        dt = time.time() - t0
        print(f"layer {l}, {D + 1} rows per moment: {rows} rows in {dt:.2f} s = {1e6 * dt / rows:.1f} us a row; "
              f"own direction at its own strength gives back the untouched model to {worst:.1e}")
