"""D32 — follow-up, EXPLORATORY (run 20261224-wave4-D32). Written after the verdict; see PREREG.md, Deviations.

Uses analyze.py's writer and reader. Printed output is appended to output.txt.

  nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python followup.py 2>>progress.log | tee followup.txt
"""
import csv
import gzip
import os
import sys

sys.dont_write_bytecode = True
import analyze as A  # noqa: E402
import torch  # noqa: E402
from daughter import rms_norm  # noqa: E402

F64, N, V, JIAN, TING, PAIR = A.F64, A.N, A.V, A.JIAN, A.TING, A.PAIR
FRESH = list(range(32016001, 32020801))
TRIO = [[], [51, 117], [64], [51, 117, 64]]
TNAMES = ["intact", "-both", "-n64", "-all three"]

A.hdr("FOLLOW-UP — EXPLORATORY, written after the verdict (PREREG.md, Deviations)")
h0 = A.sha256()
print(f"weights sha256 at start: {h0}")
A.need(h0 == A.SHA, "wrong weights")
P = A.corpus()
boot = A.Boot(N, A.BOOT, A.SEED)

# ---------------------------------------------------------------------- E1
A.hdr("E1 — this step or the page, first 聽 of a poem and later ones apart (mean odds of 見)")


def apart(ids):
    """Per poem: steps on the first 聽 and on later ones, and the summed odds of 見 there with and without the pair."""
    out = torch.zeros(len(ids), 6, dtype=F64)
    for part in A.with_ting(ids).split(64):
        full = ids[part]
        x, (b, t) = full[:, :-1], A.on_ting(full)
        first = torch.ones(len(b), dtype=torch.bool)
        first[1:] = b[1:] != b[:-1]
        y, act = A.trunk(x)
        r = torch.zeros(len(part), 6, dtype=F64)
        for g, mask in enumerate((first, ~first)):
            r[:, 3 * g].index_add_(0, b[mask], torch.ones(int(mask.sum()), dtype=F64))
        for w, off in enumerate(([], PAIR)):
            f = A.final(y, act, off)
            p = A.odds(x, b, t, f, f, f)[:, JIAN]
            for g, mask in enumerate((first, ~first)):
                r[:, 3 * g + 1 + w].index_add_(0, b[mask], p[mask])
        out[part] = r
    return out


on, off_ = (boot.sums(*apart(P[c]).unbind(1)) for c in (0, 3))
for g, name in enumerate(("first 聽", "later 聽")):
    a, b = on[3 * g + 1] / on[3 * g], on[3 * g + 2] / on[3 * g]
    c, d = off_[3 * g + 1] / off_[3 * g], off_[3 * g + 2] / off_[3 * g]
    whole, direct = a - d, ((a - b) + (c - d)) * 0.5
    print(f"{name}: written/read with the pair {a.s(4, '')}, read without {b.s(4, '')}; written without, read with {c.s(4, '')}, "
          f"written/read without {d.s(4, '')}")
    print(f"   whole {whole.s()} = this step {direct.s()} + the page {(whole - direct).s()}; direct share {(direct / whole).s(2, '')} "
          f"(steps: {int(on[3 * g].v)} and {int(off_[3 * g].v)})")
A.log("E1 done")

# ---------------------------------------------------------------------- E2
A.hdr(f"E2 — the third neuron, n64: free writing on {len(FRESH)} fresh seeds ({FRESH[0]}..{FRESH[-1]})")
paths = [os.path.join(A.RUN, f"fresh-{n}.txt.gz") for n in ("intact", "both", "n64", "three")]
if not all(os.path.exists(p) for p in paths):
    ids = torch.cat([A.write(FRESH[a:a + 100], TRIO) for a in range(0, len(FRESH), 100)], 1)
    for path, page in zip(paths, ids):
        with open(path, "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as f:
            f.write("".join(A.m.decode(r).replace("\n", "⏎") + "\n" for r in page.tolist()).encode("utf8"))
A.log("fresh poems written")
Q = []
for path in paths:
    with gzip.open(path, "rt", encoding="utf8") as f:
        Q.append(torch.tensor([A.m.encode(line.rstrip("\n").replace("⏎", "\n")) for line in f]))
Q = torch.stack(Q)
A.need(Q.shape == (4, len(FRESH), A.LEN + 1), "fresh poems damaged")
probe = [0, 1111, 2222, 3333, 4799]
same = [sum(A.m.decode(Q[c, i].tolist()) == A.poem(A.zeroed(o) if o else A.m, FRESH[i]) for i in probe) for c, o in enumerate(TRIO)]
print(f"against stock generate() on zeroed copies: {same} of {len(probe)} each")
A.need(all(k == len(probe) for k in same), "the writer differs from generate()")
bq = A.Boot(len(FRESH), A.BOOT, A.SEED + 7)
nk = [A.counts(q) for q in Q]
s = bq.sums(*[v for pair in nk for v in pair])
share = [k / n for n, k in zip(s[0::2], s[1::2])]
drop = [share[0] - v for v in share]
per, mean, acts, nxt, var = A.fixed(Q[0], [(o, o) for o in TRIO])
c = bq.sums(nk[0][0], *per.unbind(1))
odd = [v / c[0] for v in c[1:]]
fdrop = [odd[0] - v for v in odd]
print("condition    steps on 聽   share of 聽見                  drop in free writing            drop in her odds, fixed text      identical poems")
for i, name in enumerate(TNAMES):
    print(f"{name:11s}  {int(s[2 * i].v):6d}      {share[i].s(4, '')}" + ("" if i == 0 else
          f"    {drop[i].s()}    {fdrop[i].s()}    {100 * float((Q[i] == Q[0]).all(1).double().mean()):.1f}%"))
print(f"n64 minus the pair: free writing {(drop[2] - drop[1]).s()}, fixed text {(fdrop[2] - fdrop[1]).s()}")
for what, d in (("free writing", drop), ("fixed text", fdrop)):
    e, label = A.shape(d[1], d[2], d[3])
    print(f"{what}: the pair {d[1].v:+.4f} and n64 {d[2].v:+.4f} add up to {d[1].v + d[2].v:+.4f}; all three together {d[3].v:+.4f}; excess as "
          f"part of the sum {e.s(1, '+', 100, '%')} -> {label}")
print(f"without all three, 聽見 in free writing keeps {(share[3] / share[0]).s(1, '', 100, '%')} of its share")
A.log("E2 done")

# ---------------------------------------------------------------------- the 400 poems of S4
few = P[0][A.with_ting(P[0])[:A.SWEEP]]
boxes = []
for q in few.split(100):
    x, (b, t) = q[:, :-1], A.on_ting(q)
    y, act = A.trunk(x)
    boxes.append((x, b, t, y, act))
steps = sum(len(b) for _, b, *_ in boxes)


def table(states, **kw):
    """Her odds of every character at every step on 聽 of the 400 poems, one final state per box."""
    return torch.cat([A.odds(x, b, t, f, f, f, **kw) for (x, b, t, *_), f in zip(boxes, states)])


full = table([A.final(y, a) for *_, y, a in boxes])
rest = float(full[:, JIAN].mean())

# ---------------------------------------------------------------------- E3
A.hdr(f"E3 — was the control unlucky? Single drops on S4's {A.SWEEP} intact poems ({steps} steps on 聽), added up over pairs")
rows = {}
with open(os.path.join(os.path.dirname(A.RUN), "20261224-wave3-D21", "write_census.tsv"), encoding="utf8") as f:
    for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
        if r["layer"] == "1":
            rows.setdefault(int(r["neuron"]), []).append(r)
calm = [j for j in range(128) if all(r["write_class"] == "broad" and r["own_moments_class"] == "broad"
                                     and r["own_moments_top"] != "見" for r in rows[j])]
one = torch.tensor([rest - float(table([A.final(y, a, [j]) for *_, y, a in boxes])[:, JIAN].mean()) for j in range(128)], dtype=F64)
target, ctrl = float(one[51] + one[117]), float(one[106] + one[81])
real = rest - float(table([A.final(y, a, [106, 81]) for *_, y, a in boxes])[:, JIAN].mean())
print(f"adding up is fair: n51 and n117 {target:+.4f}; the control n106 and n81 {ctrl:+.4f}, silenced together {real:+.4f}")
u = one[calm]
i, j = torch.triu_indices(len(calm), len(calm), 1)
sums = (u[i] + u[j]).sort(descending=True).values
print(f"{len(calm)} unflagged neurons, {len(sums)} pairs: highest {float(sums[0]):+.4f}, middle 95% {float(sums.quantile(0.025)):+.4f} to "
      f"{float(sums.quantile(0.975)):+.4f}, lowest {float(sums[-1]):+.4f}; as low as the control or lower: {int((sums <= ctrl + 1e-12).sum())} "
      f"({100 * float((sums <= ctrl + 1e-12).double().mean()):.1f}%); as high as n51 and n117: {int((sums >= target).sum())}")
o = u.argsort()
print("unflagged neurons that lean hardest against 聽見: " + ", ".join(f"n{calm[int(k)]} {float(u[k]):+.4f}" for k in o[:5])
      + "; toward it: " + ", ".join(f"n{calm[int(k)]} {float(u[k]):+.4f}" for k in o.flip(0)[:5]))
i, j = torch.triu_indices(128, 128, 1)
every = one[i] + one[j]
print(f"all {len(every)} pairs of layer 1: as high as n51 and n117 {int((every >= target - 1e-12).sum())}, of which with n64 "
      f"{int(((every >= target - 1e-12) & ((i == 64) | (j == 64))).sum())}")
A.log("E3 done")

# ---------------------------------------------------------------------- E4
A.hdr("E4 — where does the rest of 聽見 live? The same 400 poems, her odds of 見 after 聽 as parts are taken away")
say = lambda name, states, **kw: print(f"{name:75s} {float(table(states, **kw)[:, JIAN].mean()):.4f}")
E = A.m.embed
say("everything in place", [A.final(y, a) for *_, y, a in boxes])
say("without n51, n117", [A.final(y, a, PAIR) for *_, y, a in boxes])
say("without n51, n117, n64", [A.final(y, a, TRIO[3]) for *_, y, a in boxes])
say("without any neuron of layer 1", [rms_norm(y) for *_, y, a in boxes])
say("without any neuron at all", [rms_norm(A.attend(A.attend(E[x], 0), 1)) for x, *_ in boxes])
say("without neurons and heads: 聽's own vector, and the pointer", [rms_norm(E[x]) for x, *_ in boxes])
say("聽's own vector alone, no pointer", [rms_norm(E[x]) for x, *_ in boxes], pointer=False)
mean_row = E.mean(0)
say("for scale: the average character's vector in its place, no pointer", [rms_norm(mean_row.expand(*x.shape, -1)) for x, *_ in boxes], pointer=False)
given = A.W["input.meaning"] @ A.W["descriptors"][:, TING]
own = A.W["input.word"][:, TING]
say("聽's own vector alone, only the part given by the table, no pointer", [rms_norm(given.expand(*x.shape, -1)) for x, *_ in boxes], pointer=False)
say("聽's own vector alone, only the trained part, no pointer", [rms_norm(own.expand(*x.shape, -1)) for x, *_ in boxes], pointer=False)

# ---------------------------------------------------------------------- E5
A.hdr("E5 — how they do it: factor by which each neuron multiplies her odds after 聽 (typical step, on against off)")
show = [A.m.id[ch] for ch in "見你。我到得"]
for j in (117, 51, 64, 106, 81):
    cut = table([A.final(y, a, [j]) for *_, y, a in boxes])
    lift = (full[:, show].log() - cut[:, show].log()).mean(0).exp()
    print(f"n{j:<3d} " + ", ".join(f"{A.show(ch)} x{float(v):.2f}" for ch, v in zip(show, lift)))

h1 = A.sha256()
print(f"\nweights sha256 at end:   {h1}")
A.need(h1 == h0, "the weights changed")
print("weights unchanged: True")
A.log("follow-up done")
