"""D16 follow-up: questions raised by E1 and E3 of analyze.py. See PREREG.md, Deviations.

  nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python followup.py 2>/dev/null >> output.txt

Run once after analyze.py; its output is appended to output.txt. Uses analyze.py's functions and the
same poems. No effect on the verdict. `--smoke` as in analyze.py.
"""
import sys
import time

sys.dont_write_bytecode = True
import analyze as D  # noqa: E402
import torch  # noqa: E402
from analyze import (BREAKS, CHUNK, GEN_N, J, MAIN, NL, ORDINARY, READ, SP, STOP, TILDE, V, W, Corpus, Est, avg,  # noqa: E402
                     ch, final, hdr, log_odds, m, norm, odds_of, qk, readout, rough, scores, trunk, write)

torch.set_grad_enabled(False)
START = time.time()
N = 12 if D.SMOKE else 300
g = torch.Generator().manual_seed(20261224)

print("\n" + "-" * 86)
print("FOLLOW-UP (followup.py, appended; PREREG.md, Deviations). No effect on the verdict.")
print("-" * 86)
M = Corpus(write(MAIN)).states()
own, pos, act87 = M.own, M.pos, M.act[..., J]
ordinary = torch.zeros(V + 1, dtype=torch.bool)
ordinary[ORDINARY] = True


def per_poem(who, v):
    """Mean of v over places, with the bootstrap over poems."""
    s = torch.zeros(len(MAIN), dtype=torch.float64).index_add_(0, who, v.double())
    c = torch.zeros(len(MAIN), dtype=torch.float64).index_add_(0, who, torch.ones(len(v), dtype=torch.float64))
    return Est(s.sum() / c.sum(), (D.DRAWS @ s) / (D.DRAWS @ c))


# ---------------------------------------------------------------------- F1
hdr("F1 — n87 at the other line starts: is it the kind of break, or the characters that follow?")
print(f"up to {N} places per break; the same places with a ~ put in place of the break")
start = own & ordinary[M.inp]
for b in (STOP, D.m.id["，"], SP, NL):
    spots = torch.nonzero(start & (pos >= 2) & (M.prev == b))
    spots = spots[torch.randperm(len(spots), generator=g)[:N]]
    r, (who, t) = torch.arange(len(spots)), spots.T
    vals = []
    for put in (None, TILDE):
        ids = M.inp[who].clone()
        if put is not None:
            ids[r, t - 1] = put
        vals.append(torch.cat([trunk(c)[1] for c in ids.split(CHUNK)])[r, t, J].relu())
    if not float((vals[0] - act87[who, t]).abs().max()) < 1e-9:
        D.abort("places do not match the corpus")
    a, c = per_poem(who, vals[0]), per_poem(who, vals[1])
    print(f"  after {ch(b)}: as written {a.show()}, with a ~ there {c.show()}, ratio ~ / {ch(b)} {(c / a).show('.2f')}")
print("the same characters after a ~ and after another break (characters with n >= 10 in both, weighted as after a ~):")
n1 = torch.bincount(M.inp[start & (M.prev == TILDE)], minlength=V)
s1 = torch.bincount(M.inp[start & (M.prev == TILDE)], weights=act87[start & (M.prev == TILDE)], minlength=V)
for b in (STOP, D.m.id["，"], SP, NL):
    k = start & (pos >= 2) & (M.prev == b)
    n2 = torch.bincount(M.inp[k], minlength=V)
    s2 = torch.bincount(M.inp[k], weights=act87[k], minlength=V)
    ok = (n1 >= 10) & (n2 >= 10)
    if int(ok.sum()):
        w = n1[ok].double() / n1[ok].sum()
        print(f"  {ch(b)}: {int(ok.sum())} characters, after ~ {float((w * s1[ok] / n1[ok]).sum()):.3f}, after {ch(b)} {float((w * s2[ok] / n2[ok]).sum()):.3f}")

# ---------------------------------------------------------------------- F2
hdr("F2 — L0H0 and the slow closing: odds of ~ right after a 。, pointer off (temperature 0.85)")


def close_odds(x, act):
    return odds_of(TILDE, final(x, act) @ m.unembed.T + W["bias"][:x.shape[-2]])


def looked(ids, t, j, heads=()):
    """trunk() with links cut: in row r of the batch, step t[r] cannot look at place j[r] in these heads."""
    x, r, weight = m.embed[ids], torch.arange(len(ids)), {}
    for l in (0, 1):
        h, add = norm(x), 0
        for i in (0, 1):
            n = f"layers.{l}.heads.{i}"
            s = scores(*qk(h, n), i)
            weight[l, i] = s.softmax(-1)[r, t, j]
            if (l, i) in heads:
                s[r, t, j] = -torch.inf
            add = add + s.softmax(-1) @ (h @ W[n + ".v"].T) @ W[n + ".o"].T
        x = x + add
        if l == 0:
            x = x + (norm(x) @ W["layers.0.first"].T).relu() @ W["layers.0.second"].T
    return x, (norm(x) @ READ.T).relu(), weight


stop = M.inp == STOP
young, grown = stop & (pos >= 1) & (pos <= 5), stop & (pos >= 6) & (pos <= 20)
p_on = torch.cat([close_odds(a, b) for a, b in zip(M.x.split(CHUNK), M.act.split(CHUNK))])
gap = avg(p_on, grown) - avg(p_on, young)
print(f"gap, pos 6-20 minus pos 1-5: {gap.show('.2f', 100)} points")
off = {}
for h in ((0, 0), (0, 1), (1, 0), (1, 1)):
    off[h] = torch.cat([close_odds(x, pre.relu()) for x, pre, _ in (trunk(c, heads_off=(h,)) for c in M.inp.split(CHUNK))])
print("whole head off, odds by stanza length:   " + "   ".join(f"{a}-{b}" for a, b in ((1, 5), (6, 10), (11, 20), (21, 40), (41, 79))))
for name, v in [("all heads on", p_on)] + [(f"L{h[0]}H{h[1]} off", off[h]) for h in off]:
    print(f"  {name:<14s} " + "   ".join(f"{100 * rough(v, stop & (pos >= a) & (pos <= b)):.1f}%" for a, b in ((1, 5), (6, 10), (11, 20), (21, 40), (41, 79))))

spots = torch.nonzero(young)
who, t = spots.T
j = t - pos[who, t]
assert (M.inp[who, j] == TILDE).all()
chunks = torch.arange(len(spots)).split(CHUNK)
r0 = [looked(M.inp[who[c]], t[c], j[c]) for c in chunks]
base = torch.cat([close_odds(x, a)[torch.arange(len(c)), t[c]] for c, (x, a, _) in zip(chunks, r0)])
d = float((base - p_on[who, t]).abs().max())
print(f"check: nothing cut reproduces the corpus odds within {d:.1e}")
if not d < 1e-9:
    D.abort("the cut version of the forward is wrong")
print(f"one link cut: from the 。 at pos 1-5 ({len(spots)} places) back to the ~ that opened the stanza")
weight = {h: per_poem(who, torch.cat([w[h] for _, _, w in r0])) for h in off}
print("  attention on that ~: " + ", ".join(f"L{h[0]}H{h[1]} {100 * weight[h].v:.1f}%" for h in weight))
for name, heads in [(f"L{h[0]}H{h[1]}", (h,)) for h in off] + [("all four heads", tuple(off))]:
    v = torch.cat([close_odds(*looked(M.inp[who[c]], t[c], j[c], heads)[:2])[torch.arange(len(c)), t[c]] for c in chunks])
    print(f"  cut in {name:<15s} {100 * float(base.mean()):.1f}% -> {100 * float(v.mean()):.1f}%, {(per_poem(who, v - base) / gap).show('.0f', 100, '%')} of the gap")
far = torch.nonzero(grown)
far = far[torch.randperm(len(far), generator=g)[:len(spots)]]
who2, t2 = far.T
j2 = t2 - pos[who, t][:len(far)]
b2 = p_on[who2, t2]
v = torch.cat([close_odds(*looked(M.inp[who2[c]], t2[c], j2[c], ((0, 0),))[:2])[torch.arange(len(c)), t2[c]] for c in torch.arange(len(far)).split(CHUNK)])
print(f"control, {len(far)} 。 at pos 6-20, L0H0's link to an ordinary place the same distance back cut: "
      f"{100 * float(b2.mean()):.1f}% -> {100 * float(v.mean()):.1f}%, {(per_poem(who2, v - b2) / gap).show('.0f', 100, '%')} of the gap")
print(f"  characters at those places: ~ {int((M.inp[who2, j2] == TILDE).sum())}, other breaks {int(torch.isin(M.inp[who2, j2], torch.tensor(BREAKS[1:])).sum())}, "
      f"the rest ordinary")

near = stop & (pos >= 1) & (pos <= 10)
who3, t3 = torch.nonzero(near).T
j3 = t3 - pos[who3, t3]
v3, w3 = [], []
for c in torch.arange(len(who3)).split(CHUNK):
    x, a, w = looked(M.inp[who3[c]], t3[c], j3[c], ((0, 0),))
    v3.append(close_odds(x, a)[torch.arange(len(c)), t3[c]])
    w3.append(w[0, 0])
v3, w3, b3, p3 = torch.cat(v3), torch.cat(w3), p_on[who3, t3], pos[who3, t3]
print("by stanza length:           n   L0H0 looks at the ~   odds of ~   with that link cut")
for lo, hi in ((1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 7), (8, 10)):
    k = (p3 >= lo) & (p3 <= hi)
    print(f"  pos {str(lo) if lo == hi else f'{lo}-{hi}':<18s} {int(k.sum()):5d}          {100 * float(w3[k].mean()):5.1f}%          {100 * float(b3[k].mean()):5.1f}%        {100 * float(v3[k].mean()):5.1f}%")

budget = torch.cat([log_odds(*readout(final(a, b))) for a, b in zip(M.x.split(CHUNK), M.act.split(CHUNK))]).sigmoid()
who4, t4 = torch.nonzero(own & (pos == 1)).T
v4 = torch.cat([log_odds(*readout(final(*looked(M.inp[who4[c]], t4[c], t4[c] - 1, ((0, 0),))[:2]))).sigmoid()[torch.arange(len(c)), t4[c]]
                for c in torch.arange(len(who4)).split(CHUNK)])
C1 = avg(budget, own & (pos >= 2)) - avg(budget, own & (pos == 1))
print(f"the same link and the copy collapse: at pos 1 ({len(who4)} places), L0H0's look back at the ~ cut: budget {rough(budget, own & (pos == 1)):.3f} -> "
      f"{float(v4.mean()):.3f}, {(per_poem(who4, v4 - budget[who4, t4]) / C1).show('.0f', 100, '%')} of the collapse")

# ---------------------------------------------------------------------- F3
hdr("F3 — two breaks in a row: n87 at openings of the form 。~X")
double = own & (pos == 1)
double[:, 2:] &= M.inp[:, :-2] == STOP
double[:, :2] = False
print(f"openings with a 。 before the ~: {100 * float(double.sum() / (own & (pos == 1)).sum()):.1f}%; n87 there {rough(act87, double):.3f}, "
      f"at the other openings {rough(act87, own & (pos == 1) & ~double):.3f}")
use = torch.bincount(M.inp.reshape(-1), minlength=V).double()
use[BREAKS] = 0
use[D.UNK] = 0
spots = torch.nonzero(double)
spots = spots[torch.randperm(len(spots), generator=g)[:N]]
r, (who, t) = torch.arange(len(spots)), spots.T
swap = lambda: torch.multinomial(use, len(spots), replacement=True, generator=g)


def n87_with(first, second):
    """n87 at the opening, averaged over 5 draws, with other characters two back and one back (None: as written)."""
    out = []
    for _ in range(5):
        ids = M.inp[who].clone()
        if first is not None:
            ids[r, t - 2] = first()
        if second is not None:
            ids[r, t - 1] = second()
        out.append(torch.cat([trunk(c)[1] for c in ids.split(CHUNK)])[r, t, J].relu())
    return per_poem(who, torch.stack(out).mean(0))


full = n87_with(None, None)
for name, est in (("。~X as written", full), ("an ordinary character instead of the 。", n87_with(swap, None)),
                  ("an ordinary character instead of the ~", n87_with(None, swap)), ("ordinary characters instead of both", n87_with(swap, swap))):
    print(f"  {name:<42s} {est.show()}, {(est / full).show('.2f')} of the value as written")

same = D.file_hash() == D.HASH
print(f"\nweights file unchanged after the follow-up: {same}; follow-up runtime {time.time() - START:.0f} s")
if not same:
    D.abort("weights changed")
