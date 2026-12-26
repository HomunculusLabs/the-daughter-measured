"""D70 posthoc — added after the verdict was seen (PREREG.md, Deviations). Four checks on how to read output.txt; none can change the verdict.

    python posthoc.py >> output.txt
"""
import math
import sys

sys.dont_write_bytecode = True
import torch  # noqa: E402

import analyze as A  # noqa: E402  (its functions and saved poems; importing it runs nothing)

F64 = torch.float64
A.hdr("POSTHOC (posthoc.py, added after the verdict; EXPLORATORY, no weight)")
P = {name: A.fetch(name, A.LABEL[arm], seeds, pointer="on" if pointer else "off") for name, arm, seeds, pointer in A.CORPORA if name in ("main-stock", "main-fork", "anchor-stock")}

# ---- 1. X1 on the characters I had not seen: how often would fake sets look like that?
lx = torch.tensor([math.log(c + 1) for c in A.READ], dtype=F64)
inl = torch.tensor(A.INL)
y = A._W["input.word"].norm(dim=0).log()
curve, s = A.quad(lx[inl], y[inl])
dev = y[inl] - curve(lx[inl])
groups = {"the 12 whose length I had not seen": [e for e in A.EDIT if e["char"] not in "貓幸兮妹"], "妹 and 兮": [e for e in A.EDIT if e["char"] in "兮妹"]}
print("P1. X1, meter A, split by what I knew when I registered")
for name, es in groups.items():
    c = {w: curve(torch.tensor([math.log(e[k] + 1) for e in es], dtype=F64)) for w, k in (("table", "read"), ("alphabet", "new"))}
    llr = lambda m: ((m - c["table"]) ** 2 - (m - c["alphabet"]) ** 2).sum(-1) / (2 * s * s)  # noqa: E731
    mine = float(llr(torch.stack([y[e["id"]] for e in es])))
    g, share = A.gen(71), {}
    for w, k in (("table", "read"), ("alphabet", "new")):
        near = torch.stack([(lx[inl] - math.log(e[k] + 1)).abs().sort(stable=True).indices[:20] for e in es])
        f = llr(c[w] + dev[near[torch.arange(len(es)), torch.randint(0, 20, (20_000, len(es)), generator=g)]])
        share[w] = f
    print(f"   {name}: ln ratio {mine:+.2f} = {math.exp(abs(mine)):.1f} : 1 for the {'alphabet' if mine > 0 else 'table'}; of 20,000 fake sets lean at least that far to the table: "
          f"{100 * float((share['table'] <= mine).double().mean()):.1f}% if the table is true, {100 * float((share['alphabet'] <= mine).double().mean()):.2f}% if the alphabet is")
print("   so the call of X1 stands without the two I knew, but on much less evidence; meter B does not settle those 12 (its line above leans the other way)")

# ---- 2. the gap of 0.0125 between the budget curves
print("P2. the largest gap between the two budget curves, 0.0125 = 1/80, is the first step")
B = {arm: torch.cat([A.NET[arm].core(ids)["B"] for ids in P[f"main-{arm}"][:A.NF, :A.LEN].long().split(A.CHUNK)]) for arm in A.MODEL}


def ks(a, b):
    a, b = a.reshape(-1).sort().values, b.reshape(-1).sort().values
    grid = torch.cat([a, b]).sort().values
    return float((torch.searchsorted(a, grid, right=True) - torch.searchsorted(b, grid, right=True)).abs().max()) / len(a)


first = {arm: x[:, 0] for arm, x in B.items()}
print(f"   every poem starts at the same budget: stock {float(first['stock'].min()):.6f} to {float(first['stock'].max()):.6f}, fork {float(first['fork'].min()):.6f} to {float(first['fork'].max()):.6f}; "
      f"without that step the largest gap is {ks(B['stock'][:, 1:], B['fork'][:, 1:]):.4f}")

# ---- 3. D63's match rate against 10,000 fresh poems
print("P3. stock on fresh poems against D63's 400: is 80.06% against 81.21% more than sampling? The same count on every stock corpus at hand")
at = {s_: k for k, s_ in enumerate(A.ANCHORSEEDS)}
anc = lambda a, b: P["anchor-stock"][at[a]:at[b] + 1]  # noqa: E731
g, rate = A.gen(72), {}
for name, pages in (("D63, 400", anc(50001, 50400)), ("D15, 400", anc(1, 400)), ("D16, 1,000", anc(2001, 3000)), ("D18, 1,000", anc(180001, 181000)), ("D25, 2,000", anc(2500001, 2502000)),
                    ("D51, the first 4,000", anc(5100001, 5104000)), ("MAIN, 10,000", P["main-stock"][:A.NF])):
    hit, ind = [], []
    for ids in pages[:, :A.LEN].long().split(A.CHUNK):
        d = A.pointer_stats(A.NET["stock"].core(ids, logits=False), A.events(ids))
        hit.append(d["hit"].double())
        ind.append(d["ind"].double())
    h, n = torch.cat(hit), torch.cat(ind)
    k = len(h)
    draws = torch.stack([(lambda w: (w @ h) / (w @ n))(torch.bincount(torch.randint(0, k, (k,), generator=g), minlength=k).double()) for _ in range(2000)])
    lo, hi = torch.quantile(draws, torch.tensor([.025, .975], dtype=F64)).tolist()
    p = float(h.sum() / n.sum())
    rate[name] = p
    print(f"   {name + ' poems':<28s} {100 * p:.2f}%   95% with whole poems resampled {100 * lo:.2f} to {100 * hi:.2f}   (single queries: ±{196 * math.sqrt(p * (1 - p) / float(n.sum())):.2f})")
rest = [v for k_, v in rate.items() if k_[:3] not in ("D63", "MAI")]
print(f"   the five other sets lie between {100 * min(rest):.2f}% and {100 * max(rest):.2f}%")

# ---- 4. 妹: 11.98 times here, 7.61 in D68
print("P4. 妹 comes in clumps, so its ratio is loose")
i = A.ID["妹"]
for arm in A.MODEL:
    t = (P[f"main-{arm}"][:, 1:] == i).sum(1)
    print(f"   {arm}: {int(t.sum())} times in {int((t > 0).sum())} poems, at most {int(t.max())} in one")
