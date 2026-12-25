"""D18 — the moon neuron at natural strengths, and the +0.70 vs +0.17 nats claim (run 20261224-wave3-D18).

Preregistered in PREREG.md. Every number printed here is the ground truth the brief quotes. Parts marked
[extra] were added before the first run and are not used by the verdict. Progress goes to stderr."""
import hashlib
import os
import re
import sys
import time
from collections import Counter

RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN))
sys.path.insert(0, LANE)
from tools.common import WDIR, load, poem  # noqa: E402  (also puts daughter.py on sys.path)
from daughter import rms_norm  # noqa: E402

import torch  # noqa: E402

T0 = time.time()
N, HARD = 125, 12.3                       # the neuron, D13's push
MAIN = list(range(180001, 181001))
SECOND = list(range(101, 341))            # D02's replication poems
GEN_N, TEMP, BOOT, RSEED = 80, 0.85, 2000, 20261224
CHUNK = 100
SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"


def sha_of(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def log(s):
    print(f"[{time.time() - T0:6.0f}s] {s}", file=sys.stderr, flush=True)


def hdr(s):
    print("\n" + "=" * 84 + f"\n{s}\n" + "=" * 84)


WEIGHTS = os.path.join(WDIR, "model.safetensors")
sha_start = sha_of(WEIGHTS)
m = load(threads=1)
W, V, ID = m.W, m.vocab, m.id
MOON = ID["月"]
W1, W2 = W["layers.1.first"], W["layers.1.second"]
HEADS, WIDTH, HALF = m.c["heads"], m.c["width"], m.c["width"] // 2
g = torch.Generator().manual_seed(RSEED)
gate = {}


def show(i):
    return {"\n": "⏎", " ": "␣"}.get(V[i], V[i])


def text_of(ids):
    return "".join(show(int(i)) for i in ids)


# ---------- her forward pass, split just before the layer-1 MLP writes ----------
@torch.no_grad()
def pre(ids):
    """State before the layer-1 MLP writes, and the 128 layer-1 activations."""
    x = m.embed[ids]
    for l in range(2):
        h, add = rms_norm(x), 0
        for i in range(HEADS):
            n = f"layers.{l}.heads.{i}"
            add = add + m._scores(h, n, i).softmax(-1) @ (h @ W[n + ".v"].T) @ W[n + ".o"].T
        x = x + add
        act = (rms_norm(x) @ W[f"layers.{l}.first"].T).relu()
        if l == 0:
            x = x + act @ W["layers.0.second"].T
    return x, act


@torch.no_grad()
def post(x, ids):
    """x = state after the layer-1 MLP -> her probabilities for the next character, copying included."""
    T = ids.shape[1]
    x = rms_norm(x)
    both = torch.cat([x @ m.unembed.T + W["bias"][:T], m._scores(x, "pointer", HEADS)], -1).softmax(-1)
    p, copy = both[..., :len(V)].clone(), both[..., len(V):]
    return p.scatter_add_(2, ids[:, None, :].expand(-1, T, -1), copy)


@torch.no_grad()
def with_neuron(ids, clamp=None, push=0.0, n=N):
    """Her probabilities with neuron n clamped at a value, or with `push` subtracted from it."""
    x, act = pre(ids)
    a = act[..., n]
    new = torch.full_like(a, clamp) if clamp is not None else a - push
    return post(x + act @ W2.T + (new - a)[..., None] * W2[:, n], ids)


def after(text, **kw):
    """Chance of 月 as the next character after `text`."""
    return float(with_neuron(torch.tensor([m.encode(text)]), **kw)[0, -1, MOON])


# ---------- batched writing, one character at a time with stored keys and values ----------
@torch.no_grad()
def write(seeds, edit=None):
    """Same text as common.poem for each seed. `edit` changes the layer-1 activations at every step."""
    B, gens = len(seeds), [torch.Generator().manual_seed(s) for s in seeds]
    K, VAL, prev = {}, {}, {}
    ids = torch.zeros(B, GEN_N + 1, dtype=torch.long)          # position 0 is `~`

    def score(name, index, h, t):
        k = h @ W[name + ".k"].T
        if t == 0:
            K[name], prev[name] = torch.zeros(B, GEN_N, WIDTH, dtype=h.dtype), torch.zeros(B, HALF, dtype=h.dtype)
        K[name][:, t] = torch.cat([prev[name], k[:, HALF:]], -1)
        prev[name] = k[:, :HALF]
        q = h @ W[name + ".q"].T
        return (K[name][:, :t + 1] @ q[:, :, None])[..., 0] / WIDTH ** 0.5 + W[f"position.{index}"][t, :t + 1]

    for t in range(GEN_N):
        x = m.embed[ids[:, t]]
        for l in range(2):
            h, add = rms_norm(x), 0
            for i in range(HEADS):
                n = f"layers.{l}.heads.{i}"
                a = score(n, i, h, t).softmax(-1)
                if t == 0:
                    VAL[n] = torch.zeros(B, GEN_N, WIDTH, dtype=h.dtype)
                VAL[n][:, t] = h @ W[n + ".v"].T
                add = add + (a[:, None] @ VAL[n][:, :t + 1])[:, 0] @ W[n + ".o"].T
            x = x + add
            act = (rms_norm(x) @ W[f"layers.{l}.first"].T).relu()
            if l == 1 and edit is not None:
                act = edit(act)
            x = x + act @ W[f"layers.{l}.second"].T
        x = rms_norm(x)
        both = torch.cat([x @ m.unembed.T + W["bias"][t], score("pointer", HEADS, x, t)], -1).softmax(-1)
        p = both[:, :len(V)].clone().scatter_add_(1, ids[:, :t + 1], both[:, len(V):])
        lp = p.log()
        lp[:, 1] = -torch.inf
        q = (lp / TEMP).softmax(-1)
        ids[:, t + 1] = torch.stack([torch.multinomial(q[b], 1, generator=gens[b])[0] for b in range(B)])
    return ids


def boot_idx(k):
    return torch.randint(0, k, (BOOT, k), generator=g)


def ci(x):
    return float(x.quantile(0.025)), float(x.quantile(0.975))


# =====================================================================================
hdr("GATES")
# =====================================================================================
print(f"gate 1  weights sha256 {sha_start}, as recorded: {sha_start == SHA}")
gate[1] = sha_start == SHA
main = write(MAIN)
log("1,000 poems written")
same = sum(m.decode(main[k].tolist()) == poem(m, MAIN[k], n=GEN_N, temperature=TEMP) for k in range(20))
print(f"gate 5  batched writer gives the same text as common.poem for {same} of 20 seeds")
gate[5] = same == 20
second = torch.tensor([m.encode(poem(m, s, n=GEN_N, temperature=TEMP)) for s in SECOND])
gap = 0.0
for k in range(0, 200, CHUNK):
    ids = main[k:k + CHUNK, :-1]
    x_, act_ = pre(ids)
    gap = max(gap, float((post(x_ + act_ @ W2.T, ids).log() - m.forward(ids)).abs().max()))
print(f"gate 2  split forward against stock on 200 poems: largest log-probability gap {gap:.1e}")
gate[2] = gap < 1e-9
sweep = [after("~我是")] + [after("~我是", push=a) for a in (1, 2, 3, 4, 6, 8, HARD)]
want = [1.13, 1.6, 2.3, 3.2, 4.3, 7.6, 11.4, 18.0]
print("gate 3  D13's sweep after ~我是, push 0, 1, 2, 3, 4, 6, 8, 12.3: " + ", ".join(f"{100 * p:.2f}%" for p in sweep))
gate[3] = abs(100 * sweep[0] - 1.13) < 0.006 and all(abs(100 * p - w) < 0.051 for p, w in zip(sweep[1:], want[1:]))
print(f"        after 我是 without ~: {100 * after('我是'):.2f}%; matches D13: {gate[3]}")

# ---------- run both corpora once, keep what the parts need ----------


def measure(ids_full):
    """Intact and silenced: chance of 月 and loss at every position; n125's value; full rows where it is on."""
    inp, nxt = ids_full[:, :-1], ids_full[:, 1:]
    out = dict(inp=inp, nxt=nxt, a=[], p0=[], p1=[], l0=[], l1=[], rows0=[], rows1=[], on=[])
    for k in range(0, len(inp), CHUNK):
        ids, tgt = inp[k:k + CHUNK], nxt[k:k + CHUNK, :, None]
        x, act = pre(ids)
        base, a = x + act @ W2.T, act[..., N]
        P0, P1 = post(base, ids), post(base - a[..., None] * W2[:, N], ids)
        on = a > 0
        for key, val in (("a", a), ("p0", P0[..., MOON]), ("p1", P1[..., MOON]), ("on", on),
                         ("l0", -P0.gather(2, tgt)[..., 0].log()), ("l1", -P1.gather(2, tgt)[..., 0].log()),
                         ("rows0", P0[on]), ("rows1", P1[on])):
            out[key].append(val)
    return {k: torch.cat(v) if isinstance(v, list) else v for k, v in out.items()}


M, S = measure(main), measure(second)
log("both corpora measured")
print(f"gate 4  D02's 240 poems: n125 mean {float(S['a'].mean()):.4f}, largest {float(S['a'].max()):.4f}, "
      f"on at {float(S['on'].double().mean()):.4f} of positions (D02: 0.0269, 0.7835, 0.1169)")
gate[4] = f"{float(S['a'].mean()):.4f}" == "0.0269" and f"{float(S['a'].max()):.4f}" == "0.7835"

# =====================================================================================
hdr("A1. HOW STRONG DOES n125 GET? (1,000 poems, seeds 180001..181000, 80,000 positions)")
# =====================================================================================
a, QS = M["a"].reshape(-1), (0.50, 0.75, 0.90, 0.95, 0.99, 0.999)
quant = {q: float(a.quantile(q)) for q in QS}
amax = float(a.max())
on = a > 0
print(f"on (above 0) at {100 * float(on.double().mean()):.1f}% of positions; mean {float(a.mean()):.4f}")
print("all positions, quantiles: " + ", ".join(f"{100 * q:g}% {v:.4f}" for q, v in quant.items()) + f", largest {amax:.4f}")
aon = a[on]
print("where it is on: " + ", ".join(f"{100 * q:g}% {float(aon.quantile(q)):.4f}" for q in (0.10, 0.50, 0.90, 0.99)))
r = int(a.argmax())
row, col = divmod(r, GEN_N)
print(f"strongest single moment: ...{text_of(M['inp'][row, max(0, col - 8): col + 1])} (value on the last character)")
print(f"D13's push of {HARD} is {HARD / amax:.1f} times the largest value in these poems, and {HARD / float(S['a'].max()):.1f} times D02's")
for t in ("~我是", "我是"):
    ids = torch.tensor([m.encode(t)])
    x, act = pre(ids)
    # value before the ReLU: redo the last read
    xx = m.embed[ids]
    for l in range(2):
        h, add = rms_norm(xx), 0
        for i in range(HEADS):
            n = f"layers.{l}.heads.{i}"
            add = add + m._scores(h, n, i).softmax(-1) @ (h @ W[n + ".v"].T) @ W[n + ".o"].T
        xx = xx + add
        if l == 0:
            xx = xx + (rms_norm(xx) @ W["layers.0.first"].T).relu() @ W["layers.0.second"].T
    raw = float((rms_norm(xx) @ W1[N])[0, -1])
    print(f"at the end of {t}: value {float(act[0, -1, N]):.4f} (before the ReLU {raw:+.3f})")
i, nx = M["inp"], M["nxt"]
ws = (i[:, 1:] == ID["是"]) & (i[:, :-1] == ID["我"])
wsa, wp0, wp1 = M["a"][:, 1:][ws], M["p0"][:, 1:][ws], M["p1"][:, 1:][ws]
print(f"我是 in the poems: {int(ws.sum())} times; n125 on at {int((wsa > 0).sum())} of them, largest {float(wsa.max()):.4f}; "
      f"月 follows {int((nx[:, 1:][ws] == MOON).sum())} times")
print(f"   average chance of 月 there {100 * float(wp0.mean()):.2f}%, with n125 silenced {100 * float(wp1.mean()):.2f}%")
best = (-1.0, None)
for X in range(len(V)):
    ids = torch.stack([torch.zeros(len(V), dtype=torch.long), torch.full((len(V),), X), torch.arange(len(V))], 1)
    v, y = pre(ids)[1][:, -1, N].max(0)
    if float(v) > best[0]:
        best = (float(v), f"~{show(X)}{show(int(y))}")
print(f"largest over all {len(V) ** 2:,} prompts ~XY: {best[0]:.4f}, after {best[1]}")
bound = float(W1[N].norm()) * WIDTH ** 0.5
print(f"most that any input could give (length of its input weights x sqrt(128)): {bound:.2f}")
log("A1 done")

# =====================================================================================
hdr("A2. SILENCE IT ON REAL POEMS (n125 set to 0; H1, H2)")
# =====================================================================================


def silence_stats(D, name):
    s0, s1 = D["p0"].sum(1), D["p1"].sum(1)
    b = boot_idx(len(s0))
    rel = float(s1.sum() / s0.sum() - 1)
    lo, hi = ci(s1[b].sum(1) / s0[b].sum(1) - 1)
    d = (D["p1"] - D["p0"]).reshape(-1)
    big = float((d.abs() >= 0.01).double().mean())
    print(f"{name}: average chance of 月 {100 * float(D['p0'].mean()):.4f}% intact, {100 * float(D['p1'].mean()):.4f}% silenced; "
          f"change {100 * rel:+.2f}% of its value [{100 * lo:+.2f}%, {100 * hi:+.2f}%]")
    print(f"   positions that move by 1 percentage point or more: {int((d.abs() >= 0.01).sum())} of {len(d):,} "
          f"({1000 * big:.2f} per 1,000); 月 goes up at {int((d > 1e-12).sum()):,} and down at {int((d < -1e-12).sum()):,}")
    return rel, big


relM, bigM = silence_stats(M, "main, 1,000 poems")
relS, bigS = silence_stats(S, "second, D02's 240 poems")
print("   (positions where n125 is off can still move a little: the copy part looks back at earlier states)")
p0, p1 = M["p0"].reshape(-1), M["p1"].reshape(-1)
print("\nby strength of n125 (main corpus):")
print("   value of n125                     positions   chance of 月 intact   silenced   ratio")
edges = [("off", a <= 0), ("on, up to the 90% point of its on values", on & (a <= float(aon.quantile(0.9)))),
         ("strongest tenth of its on values", on & (a > float(aon.quantile(0.9)))),
         ("strongest 1% of all positions", a > quant[0.99]), ("strongest 0.1% of all positions", a > quant[0.999])]
for name, k in edges:
    print(f"   {name:42s} {int(k.sum()):7,d}   {100 * float(p0[k].mean()):8.3f}%   {100 * float(p1[k].mean()):8.3f}%   {float(p1[k].mean() / p0[k].mean()):6.3f}")
d = p1 - p0
print("largest single changes:")
for r in d.abs().topk(5).indices.tolist():
    row, col = divmod(r, GEN_N)
    print(f"   {100 * float(p0[r]):.2f}% -> {100 * float(p1[r]):.2f}% after ...{text_of(M['inp'][row, max(0, col - 9): col + 1])} (n125 at {float(a[r]):.3f})")
H1, H2 = abs(relM) < 0.05, bigM < 0.001
print(f"\nH1 (average moves by less than 5% of its value): {100 * relM:+.2f}% -> {H1}")
print(f"H2 (fewer than 1 position in 1,000 moves by a point): {1000 * bigM:.2f} per 1,000 -> {H2}")
likely = p0 >= 0.05
print(f"[extra] where 月 is likely (5% or more, {int(likely.sum()):,} positions) n125 is on at {100 * float(on[likely].double().mean()):.1f}%, "
      f"mean {float(a[likely].mean()):.4f}; elsewhere on at {100 * float(on[~likely].double().mean()):.1f}%, mean {float(a[~likely].mean()):.4f}")
log("A2 done")

# =====================================================================================
hdr("A3. DOSE TABLE")
# =====================================================================================


def over_poems(**kw):
    return float(torch.cat([with_neuron(M["inp"][k:k + CHUNK], **kw)[..., MOON] for k in range(0, len(MAIN), CHUNK)]).mean())


doses = [("0", 0.0), ("90% point", quant[0.90]), ("95% point", quant[0.95]), ("99% point", quant[0.99]),
         ("99.9% point", quant[0.999]), ("largest natural value", amax)]
print("chance of 月 after ~我是 and averaged over the 1,000 poems, n125 changed at every position")
print("   dose                              clamped at it: ~我是    poems      pushed down by it: ~我是    poems")
tab = {}
for name, v in doses:
    tab[name] = (after("~我是", clamp=v), over_poems(clamp=v), after("~我是", push=v), over_poems(push=v))
    c = tab[name]
    print(f"   {name:22s} {v:7.4f}          {100 * c[0]:6.2f}%  {100 * c[1]:6.3f}%                 {100 * c[2]:6.2f}%  {100 * c[3]:6.3f}%")
hardp = over_poems(push=HARD)
print(f"   {'positive control':22s} {HARD:7.1f}               -        -                 {100 * after('~我是', push=HARD):6.2f}%  {100 * hardp:6.3f}%")
top = tab["largest natural value"]
b0, bp = tab["0"][0], tab["0"][3]
print(f"held at its largest natural value everywhere: after ~我是 {100 * b0:.2f}% -> {100 * top[0]:.2f}% (x{top[0] / b0:.2f}); "
      f"over the poems {100 * bp:.3f}% -> {100 * top[1]:.3f}% (x{top[1] / bp:.2f})")
print(f"pushed down by the same amount (below zero, where a ReLU cannot go): after ~我是 x{top[2] / b0:.2f}, over the poems x{top[3] / bp:.2f}; "
      f"the 12.3 push: x{after('~我是', push=HARD) / b0:.1f} and x{hardp / bp:.1f}")
x, act = pre(torch.tensor([m.encode("~我是")]))
st = float((x + act @ W2.T)[0, -1].norm())
print(f"[extra] at the end of ~我是 her state before the last normalisation has length {st:.2f}; the 12.3 push has length "
      f"{HARD * float(W2[:, N].norm()):.2f} ({HARD * float(W2[:, N].norm()) / st:.1f} times as long), the largest natural value {amax * float(W2[:, N].norm()):.2f}")
log("A3 done")

# =====================================================================================
hdr("A4. WHICH LAYER-1 NEURONS HOLD 月 BACK AT NATURAL STRENGTH? (each of the 128 silenced in turn; H3)")
# =====================================================================================


@torch.no_grad()
def silence_each(D):
    """Per poem: summed change in the chance of 月, its absolute size, and summed change in loss, for each neuron."""
    inp, nxt = D["inp"], D["nxt"]
    net, ab, los, means = [], [], [], 0
    for k in range(0, len(inp), CHUNK):
        ids, tgt = inp[k:k + CHUNK], nxt[k:k + CHUNK, :, None]
        x, act = pre(ids)
        base = x + act @ W2.T
        q0, l0 = D["p0"][k:k + CHUNK], D["l0"][k:k + CHUNK]
        means = means + act.sum((0, 1))
        rn, ra, rl = [], [], []
        for n in range(128):
            P = post(base - act[..., n:n + 1] * W2[:, n], ids)
            dd = P[..., MOON] - q0
            rn.append(dd.sum(1)), ra.append(dd.abs().sum(1)), rl.append((-P.gather(2, tgt)[..., 0].log() - l0).sum(1))
        net.append(torch.stack(rn)), ab.append(torch.stack(ra)), los.append(torch.stack(rl))
        log(f"   silencing each neuron: {min(k + CHUNK, len(inp))}/{len(inp)} poems")
    cnt = inp.numel()
    return torch.cat(net, 1), torch.cat(ab, 1), torch.cat(los, 1), means / cnt


def rank_of(v, n=N):
    return 1 + int((v > v[n]).sum())


def writes(n, k=4):
    o = [i for i in torch.argsort(W2[:, n] @ m.unembed.T, descending=True).tolist() if i != 1]
    return "".join(show(i) for i in o[:k]), "".join(show(i) for i in o[::-1][:k])


R = {}
for name, D in (("main", M), ("second", S)):
    net, ab, los, mean_a = silence_each(D)
    R[name] = (net, ab, los, mean_a)
    cnt, tot = D["inp"].numel(), float(D["p0"].sum())
    nets, abss = net.sum(1), ab.sum(1)
    order = torch.argsort(nets, descending=True).tolist()
    print(f"\n{name} corpus, {len(D['inp']):,} poems. Rise in the average chance of 月 when silenced, as a share of its value:")
    for n in order[:10]:
        up, dn = writes(n)
        print(f"   {1 + order.index(n):3d}. n{n:<4d} {100 * float(nets[n]) / tot:+6.2f}%   mean value {float(mean_a[n]):.3f}   writes {up}, against {dn}")
    print(f"   n125: rank {rank_of(nets)} of 128 with {100 * float(nets[N]) / tot:+.2f}% (mean value {float(mean_a[N]):.3f}, "
          f"{1 + int((mean_a > mean_a[N]).sum())}th largest of 128)")
    print(f"   {int((nets > 0).sum())} neurons hold 月 back, {int((nets < 0).sum())} help it along; strongest helper "
          f"n{order[-1]} {100 * float(nets[order[-1]]) / tot:+.2f}%")
    print(f"   by average absolute change n125 is {rank_of(abss)} of 128 ({100 * float(abss[N]) / tot:.2f}% of the average chance; "
          f"largest n{int(abss.argmax())} {100 * float(abss.max()) / tot:.2f}%, median {100 * float(abss.median()) / tot:.2f}%)")
    b = boot_idx(net.shape[1])
    ranks = torch.stack([1 + (net[:, bb].sum(1) > net[N, bb].sum()).sum() for bb in b]).double()
    print(f"   rank of n125 over {BOOT:,} poem-level resamples: {float(ranks.quantile(0.025)):.0f} to {float(ranks.quantile(0.975)):.0f}")
rk = rank_of(R["main"][0].sum(1))
H3 = rk > 10
print(f"\nH3 (n125 is not among the top 10): rank {rk} -> {H3}")
log("A4 done")

# =====================================================================================
hdr("A5. WHAT n125 DOES INSTEAD (the 1% of positions where it is strongest, main corpus)")
# =====================================================================================
sel = aon >= float(aon.topk(len(a) // 100).values.min())
D0, D1 = M["rows0"][sel], M["rows1"][sel]
dm = (D1 - D0).mean(0)
reads = Counter(show(int(c)) for c in M["inp"].reshape(-1)[on][sel])
tot = int(sel.sum())
print(f"{tot} positions; she has just read: " + ", ".join(f"{c} {100 * k / tot:.1f}%" for c, k in reads.most_common(6)))
fmt = lambda k: f"{show(k)} {100 * float(D0[:, k].mean()):.2f}% -> {100 * float(D1[:, k].mean()):.2f}%"  # noqa: E731
o = torch.argsort(dm)
print("n125 supports (chance falls most when it is silenced): " + ", ".join(fmt(k) for k in o[:6].tolist()))
print("n125 holds back (chance rises most when it is silenced): " + ", ".join(fmt(k) for k in o.flip(0)[:6].tolist()))
rkm = 1 + int((dm.abs() > dm[MOON].abs()).sum())
print(f"月 there: {fmt(MOON)}; rank {rkm} of 384 by size of change, rank {1 + int((dm > dm[MOON]).sum())} among those held back; in the top 5: {rkm <= 5}")
ratio = (D1.mean(0) / D0.mean(0)).log()
usable = D0.mean(0) >= 0.001
rr = torch.where(usable, ratio, torch.full_like(ratio, -9.0))
print(f"in relative terms, among the {int(usable.sum())} characters with at least 0.1% there, 月 rises "
      f"{100 * (float(ratio[MOON].exp()) - 1):+.1f}%, rank {1 + int((rr > rr[MOON]).sum())}; the largest rises: "
      + ", ".join(f"{show(k)} {100 * (float(ratio[k].exp()) - 1):+.1f}%" for k in torch.argsort(rr, descending=True)[:5].tolist()))
dl = float((M["l1"] - M["l0"]).mean())
los = R["main"][2].sum(1) / M["inp"].numel()
print(f"her loss on her own poems without n125: {dl:+.5f} nats per character, rank {rank_of(los)} of 128 "
      f"(largest n{int(los.argmax())} {float(los.max()):+.5f}, median {float(los.median()):+.5f})")
up, dn = writes(N, 8)
print(f"its output weights point toward {up} and away from {dn}")
log("A5 done")

# =====================================================================================
hdr("A6. IS 月 SPECIAL? (after ~我是, each of the 128 neurons pushed by 12.3, both ways)")
# =====================================================================================
ids = torch.tensor([m.encode("~我是")])
x, act = pre(ids)
base = x + act @ W2.T
P0 = post(base, ids)[0, -1]
print("untouched, her top 5: " + ", ".join(f"{show(k)} {100 * float(P0[k]):.1f}%" for k in P0.topk(5).indices.tolist()))
best_up, best_dn, lifts = [], [], []
for n in range(128):
    for sign, store in ((-1, best_dn), (1, best_up)):
        P = post(base + sign * HARD * W2[:, n], ids)[0, -1]
        k = int(P.argmax())
        store.append((float(P[k]), k, n))
        kk = int((P - P0).argmax())
        lifts.append((float(P[kk]), kk, n, sign, float(P[kk] / P0[kk])))
Pn = post(base - HARD * W2[:, N], ids)[0, -1]
print("n125 pushed down by 12.3, her top 5: " + ", ".join(f"{show(k)} {100 * float(Pn[k]):.1f}%" for k in Pn.topk(5).indices.tolist()))
by_n = {n: max((l for l in lifts if l[2] == n), key=lambda t: t[0]) for n in range(128)}
reach = sum(v[0] >= 0.18 for v in by_n.values())
print(f"neurons that bring some character up to 18% or more when pushed one way or the other: {reach} of 128")
newtop = sum(1 for n in range(128) if any(p >= 0.18 and k not in P0.topk(5).indices.tolist() for p, k, nn in best_up + best_dn if nn == n))
print(f"   counting only characters outside her untouched top 5: {newtop} of 128")
down_only = sum(p >= 0.18 for p, k, n in ((l[0], l[1], l[2]) for l in lifts if l[3] == -1))
print(f"   pushing down only, as the chart does: {down_only} of 128")
srt = sorted(by_n.values(), reverse=True)
print("   strongest: " + ", ".join(f"n{n} {'down' if s < 0 else 'up'} {show(k)} {100 * p:.0f}%" for p, k, n, s, _ in srt[:8]))
pos = 1 + sum(l[0] > float(Pn[MOON]) for l in lifts if l[2] != N and l[3] == -1)
print(f"   n125 on 月 ranks {pos} of 128 among the downward pushes by the chance its favourite character reaches")
log("A6 done")

# =====================================================================================
hdr("A7. IN WRITTEN POEMS (same 1,000 seeds, five conditions)")
# =====================================================================================


def edited(clamp=None, push=0.0):
    def f(act):
        act = act.clone()
        act[:, N] = clamp if clamp is not None else act[:, N] - push
        return act
    return f


conds = [("intact", None), ("silenced", edited(clamp=0.0)), ("held at its largest natural value", edited(clamp=amax)),
         ("pushed down by that value", edited(push=amax)), ("pushed down by 12.3", edited(push=HARD))]
b = boot_idx(len(MAIN))
cnt0 = None
for name, e in conds:
    w = main if e is None else write(MAIN, e)
    c = (w[:, 1:] == MOON).double().sum(1)
    lo, hi = ci(c[b].mean(1) / GEN_N)
    line = f"   {name:36s} 月 is {100 * float(c.mean()) / GEN_N:5.2f}% of characters [{100 * lo:.2f}%, {100 * hi:.2f}%]"
    if cnt0 is None:
        cnt0, w0 = c, w
    else:
        dlo, dhi = ci((c - cnt0)[b].mean(1) / GEN_N)
        line += (f"; against intact {100 * float((c - cnt0).mean()) / GEN_N:+.2f} points [{100 * dlo:+.2f}, {100 * dhi:+.2f}]; "
                 f"{int((w == w0).all(1).sum())} poems unchanged")
    print(line)
    log(f"   {name} written")

# =====================================================================================
hdr("B2. THE BLOG'S CHINESE (blog_texts.tsv, fixed before any loss was computed)")
# =====================================================================================
rows = [ln.rstrip("\n").split("\t") for ln in open(os.path.join(RUN, "blog_texts.tsv"), encoding="utf-8") if not ln.startswith("#")]
print(f"blog_texts.tsv sha256 {sha_of(os.path.join(RUN, 'blog_texts.tsv'))}")
src = open(os.path.join(RUN, "raw", "openai-report.html"), encoding="utf-8").read()
for _ in range(3):
    src = re.sub(r"\\u([0-9a-fA-F]{4})", lambda k: chr(int(k.group(1), 16)), src).replace("\\\\", "\\")
flat = re.sub(r"\s", "", src.replace("\\n", "\n"))
flat_txt = re.sub(r"\s", "", open(os.path.join(RUN, "raw", "openai-report.txt"), encoding="utf-8").read())
okv = sum(all(p in flat or p in flat_txt for p in t.split("⏎")) for *_, t in rows)
print(f"passages found word for word on the fetched page: {okv} of {len(rows)}")
han = lambda t: len(re.findall(r"[\u4e00-\u9fff]", t))  # noqa: E731
for k in ("verse", "message", "code"):
    sub = [t for _, kk, *_, t in rows if kk == k]
    hs = [c for t in sub for c in t if han(c)]
    print(f"   {k:8s} {len(sub):2d} passages, {len(hs)} Chinese characters, {sum(c in ID for c in hs)} of them in her vocabulary")
print(f"   outside the page's default text: {sum(r_[2] == 'source' for r_ in rows)} passages")

# n125 on the agents' own lines
mx, onc, pos_ = 0.0, 0, 0
for _, kk, _, _, t in rows:
    if kk != "code":
        v = pre(torch.tensor([m.encode("~" + t.replace("⏎", "\n"))]))[1][0, :, N]
        mx, onc, pos_ = max(mx, float(v.max())), onc + int((v > 0).sum()), pos_ + len(v)
print(f"[extra] n125 on these passages: on at {100 * onc / pos_:.1f}% of {pos_} positions, largest {mx:.4f}")

# =====================================================================================
hdr("B3. TABLE AGAINST LEARNED VECTORS")
# =====================================================================================
D_ = W["descriptors"]
PARTS = {("table", "in"): (W["input.meaning"] @ D_).T, ("learned", "in"): W["input.word"].T,
         ("table", "out"): (W["output.meaning"] @ D_).T, ("learned", "out"): W["output.word"].T}
freq = W["bias"][0].softmax(-1)
FILL = {"zero": lambda M_: torch.zeros_like(M_), "mean": lambda M_: M_.mean(0, keepdim=True).expand_as(M_),
        "count-weighted mean": lambda M_: (freq @ M_)[None].expand_as(M_)}
BARE = (m.embed, m.unembed)


def set_vectors(part=None, side=None, method="zero"):
    """Rebuild her character vectors in memory with one part removed on the input side, the output side or both."""
    e = {s: sum((FILL[method](M_) if p == part and side in (s, "both") else M_)
                for (p, s2), M_ in PARTS.items() if s2 == s) for s in ("in", "out")}
    m.embed, m.unembed = e["in"], e["out"]


@torch.no_grad()
def losses(seqs, score_unknown=False):
    """Per sequence: summed loss and number of scored characters. The opening ~ is given, not scored."""
    T = max(len(s) for s in seqs)
    ids = torch.zeros(len(seqs), T, dtype=torch.long)
    keep = torch.zeros(len(seqs), T - 1, dtype=torch.bool)
    for k, s in enumerate(seqs):
        ids[k, :len(s)] = torch.tensor(s)
        keep[k, :len(s) - 1] = True
    if not score_unknown:
        keep &= ids[:, 1:] != 1
    lp = torch.cat([m.forward(ids[k:k + CHUNK, :-1]).gather(2, ids[k:k + CHUNK, 1:, None])[..., 0] for k in range(0, len(ids), CHUNK)])
    return torch.where(keep, -lp, torch.zeros_like(lp)).sum(1), keep.sum(1).double()


def seq(t, breaks=True):
    return m.encode("~" + t.replace("⏎", "\n" if breaks else ""))


blog = [r_ for r_ in rows if r_[1] != "code"]
own40 = [m.encode(poem(m, s, n=GEN_N, temperature=TEMP)) for s in range(1, 41)]
SIDES, METHODS = ("in", "out", "both"), ("zero", "mean", "count-weighted mean")


def grid(seqs, score_unknown=False):
    """Loss per sequence for the intact model and for every part x side x method."""
    m.embed, m.unembed = BARE
    out = {"intact": losses(seqs, score_unknown)}
    for me in METHODS:
        for p in ("table", "learned"):
            for s in SIDES:
                set_vectors(p, s, me)
                out[p, s, me] = losses(seqs, score_unknown)
    m.embed, m.unembed = BARE
    return out


set_vectors()
print(f"rebuilt vectors equal her own: largest gap {max(float((m.embed - BARE[0]).abs().max()), float((m.unembed - BARE[1]).abs().max())):.1e}")
m.embed, m.unembed = BARE
G = {"own40": grid(own40), "blog": grid([seq(r_[4]) for r_ in blog]), "own1000": None}
mask = {"ALL": torch.ones(len(blog), dtype=torch.bool), "VERSE": torch.tensor([r_[1] == "verse" for r_ in blog])}


def inc(gr, key, k=None):
    """Extra loss per scored character, over the sequences in mask k."""
    l0, c = gr["intact"]
    l1, _ = gr[key]
    if k is None:
        k = torch.ones(len(l0), dtype=torch.bool)
    return float((l1 - l0)[k].sum() / c[k].sum())


g6 = (inc(G["own40"], ("table", "both", "zero")), inc(G["own40"], ("learned", "both", "zero")))
print(f"gate 6  her own 40 poems (seeds 1..40), both sides zeroed: table +{g6[0]:.3f}, learned vectors +{g6[1]:.3f} (D15: 1.012 and 0.485)")
gate[6] = f"{g6[0]:.3f}" == "1.012" and f"{g6[1]:.3f}" == "0.485"
G["own1000"] = grid(main.tolist())
log("ablation grids done")

print("\nextra loss in nats per scored character")
for name, gr, k in (("ALL, 28 blog passages", G["blog"], mask["ALL"]), ("VERSE, blog poems only", G["blog"], mask["VERSE"]),
                    ("her own 40 poems", G["own40"], None), ("her own 1,000 poems", G["own1000"], None)):
    l0, c = gr["intact"]
    kk = torch.ones(len(l0), dtype=torch.bool) if k is None else k
    print(f"\n   {name}: {int(c[kk].sum()):,} scored characters, intact loss {float(l0[kk].sum() / c[kk].sum()):.3f}")
    for me in METHODS:
        cells = [(inc(gr, ("table", s, me), k), inc(gr, ("learned", s, me), k)) for s in SIDES]
        print(f"      {me:20s} " + "   ".join(f"{s:4s} table {t:+.3f} learned {l:+.3f}" for s, (t, l) in zip(SIDES, cells)))
    t, l = inc(gr, ("table", "both", "zero"), k), inc(gr, ("learned", "both", "zero"), k)
    li = inc(gr, ("learned", "in", "zero"), k)
    print(f"      F1 like for like (both sides, zero): {t:+.2f} against {l:+.2f}, {t / l:.1f} times")
    print(f"      F2 quick script (table on both sides, input.word only): {t:+.2f} against {li:+.2f}, {t / li:.1f} times")

print("\nS2 on text ALL (zeroing), 2,000 passage-level resamples:")
l0, c = G["blog"]["intact"]
b = boot_idx(len(c))
holds = []
for s in SIDES:
    dt, dle = G["blog"]["table", s, "zero"][0] - l0, G["blog"]["learned", s, "zero"][0] - l0
    diff = (dt - dle)
    val = float(diff.sum() / c.sum())
    lo, hi = ci(diff[b].sum(1) / c[b].sum(1))
    tl, th = ci(dt[b].sum(1) / c[b].sum(1))
    ll, lh = ci(dle[b].sum(1) / c[b].sum(1))
    holds.append((val > 0, lo > 0))
    print(f"   {s:4s}: table {float(dt.sum() / c.sum()):+.3f} [{tl:+.3f}, {th:+.3f}], learned {float(dle.sum() / c.sum()):+.3f} [{ll:+.3f}, {lh:+.3f}], "
          f"difference {val:+.3f} [{lo:+.3f}, {hi:+.3f}]")
S2 = all(h[0] for h in holds) and holds[2][1]
print(f"   table costs more on every side: {all(h[0] for h in holds)}; both-sides interval excludes 0: {holds[2][1]} -> S2 {S2}")

# ---------- S3: does any reading give the two numbers? ----------
print("\nS3. looking for +0.70 and +0.17")
SETS = {"ALL": lambda r_: r_[1] != "code", "VERSE": lambda r_: r_[1] == "verse", "MESSAGE": lambda r_: r_[1] == "message",
        "ALL + code strings": lambda r_: True, "default page text": lambda r_: r_[1] != "code" and r_[2] == "text",
        "default page text, verse": lambda r_: r_[1] == "verse" and r_[2] == "text",
        "the three full poems (v01 v02 v07)": lambda r_: r_[0] in ("v01", "v02", "v07")}
tries = []
for breaks in (True, False):
    for unk in (False, True):
        gr = grid([seq(r_[4], breaks) for r_ in rows], unk)
        sets = {n_: torch.tensor([bool(f(r_)) for r_ in rows]) for n_, f in SETS.items()}
        for k, r_ in enumerate(rows):
            if r_[1] != "code" and float(gr["intact"][1][k]) >= 30:
                sets[r_[0] + " alone"] = torch.tensor([j == k for j in range(len(rows))])
        for n_, k in sets.items():
            for me in METHODS:
                for st_ in SIDES:
                    for sl in SIDES:
                        tries.append((inc(gr, ("table", st_, me), k), inc(gr, ("learned", sl, me), k), n_, st_, sl, me,
                                      "breaks kept" if breaks else "no breaks", "＊ scored" if unk else "＊ skipped"))
    # one long stream, passages separated by ~, cut into windows of 128
    for kind in ("ALL", "VERSE"):
        flat_ids = [i_ for r_ in rows if SETS[kind](r_) for i_ in seq(r_[4], breaks)]
        wins = [flat_ids[k:k + 128] for k in range(0, len(flat_ids), 128) if len(flat_ids[k:k + 128]) > 1]
        gr = grid(wins)
        for me in METHODS:
            for st_ in SIDES:
                for sl in SIDES:
                    tries.append((inc(gr, ("table", st_, me)), inc(gr, ("learned", sl, me)), kind + " as one stream", st_, sl, me,
                                  "breaks kept" if breaks else "no breaks", "＊ skipped"))
for nm in ("own40", "own1000"):
    for me in METHODS:
        for st_ in SIDES:
            for sl in SIDES:
                tries.append((inc(G[nm], ("table", st_, me)), inc(G[nm], ("learned", sl, me)), nm, st_, sl, me, "-", "-"))
err = lambda t: max(abs(t[0] - 0.70), abs(t[1] - 0.17))  # noqa: E731
exact = [t for t in tries if 0.695 <= t[0] <= 0.705 and 0.165 <= t[1] <= 0.175]
close = [t for t in tries if err(t) <= 0.05]
print(f"   combinations tried: {len(tries):,}; both numbers to the claim's rounding: {len(exact)}; both within 0.05: {len(close)}")
like = [t for t in tries if t[3] == t[4]]
print(f"   like-for-like combinations among them: {len(like):,}, within 0.05: {sum(err(t) <= 0.05 for t in like)}; "
      f"table worse than learned vectors in {sum(t[0] > t[1] for t in like)}")
tt, ll_ = torch.tensor([t[0] for t in tries]), torch.tensor([t[1] for t in tries])
rnd = torch.rand(20000, 2, generator=g)
tg = torch.stack([tt.min() + rnd[:, 0] * (tt.max() - tt.min()), ll_.min() + rnd[:, 1] * (ll_.max() - ll_.min())], 1)
hit = torch.stack([((tt - a_).abs() <= 0.05) & ((ll_ - b_).abs() <= 0.05) for a_, b_ in tg]).sum(1).double()
print(f"   for scale: a random pair of numbers in the same range has {float(hit.mean()):.1f} combinations within 0.05 on average, "
      f"and at least one in {100 * float((hit > 0).double().mean()):.0f}% of draws")
print("   nearest ten (table, learned | text | table side, learned side | method | line breaks | unknown characters):")
for t in sorted(tries, key=err)[:10]:
    print(f"      {t[0]:+.3f} {t[1]:+.3f} | {t[2]} | {t[3]}, {t[4]} | {t[5]} | {t[6]} | {t[7]}")
log("part B done")

# =====================================================================================
hdr("VERDICT (rules from PREREG.md)")
# =====================================================================================
sha_end = sha_of(WEIGHTS)
gate[1] = gate[1] and sha_end == SHA
print("gates: " + ", ".join(f"{k} {'ok' if v else 'FAILED'}" for k, v in sorted(gate.items())))
P1, P2, P3 = H1 and H2, H3, S2
print(f"P1 natural strengths barely move 月 (H1 and H2): {P1}")
print(f"P2 n125 is not her main brake on 月 (H3): {P2}")
print(f"P3 the table matters more than the learned vectors on the blog's text (S2): {P3}")
k = P1 + P2 + P3
print("VERDICT: " + ("BLOCKED" if not all(gate.values()) else "SUPPORTED" if k == 3 else "PARTIALLY SUPPORTED" if k else "REFUTED"))

# =====================================================================================
# POST-HOC — added after the first full run (PREREG.md, Deviations). Changes no verdict above.
# =====================================================================================
hdr("POST-HOC 1 — how far outside her range is 12.3?")
peak = torch.zeros(128, dtype=torch.float64)
for k in range(0, len(MAIN), CHUNK):
    peak = torch.maximum(peak, pre(M["inp"][k:k + CHUNK])[1].amax((0, 1)))
print(f"largest value of any of the 128 layer-1 neurons in the 1,000 poems: {float(peak.max()):.2f} (n{int(peak.argmax())}), median peak {float(peak.median()):.2f}; "
      f"n125's {float(peak[N]):.4f} has rank {1 + int((peak > peak[N]).sum())} of 128")
print(f"12.3 is {HARD / bound:.1f} times the most any input could give n125, and {HARD / float(peak.max()):.1f} times the largest value of any layer-1 neuron")

hdr("POST-HOC 2 — A6 again: pushes that raise a character she was not already likely to write")
top5 = P0.topk(5).indices.tolist()
x, act = pre(torch.tensor([m.encode("~我是")]))
ids, base = torch.tensor([m.encode("~我是")]), x + act @ W2.T
found = []
for n in range(128):
    for sign in (-1, 1):
        P = post(base + sign * HARD * W2[:, n], ids)[0, -1]
        found += [(float(P[k]), show(k), n, "down" if sign < 0 else "up", float(P0[k])) for k in range(384) if k not in top5 and k != 1 and float(P[k]) >= 0.18]
found.sort(reverse=True)
print(f"after ~我是, characters outside her untouched top 5 that reach 18%: {len({f_[2] for f_ in found})} of 128 neurons, {len(found)} pushes")
print("   " + ", ".join(f"n{n} {w} {c} {100 * q0:.1f}% -> {100 * p_:.1f}%" for p_, c, n, w, q0 in found))
favs = Counter(show(k) for p_, k, n in best_up + best_dn if p_ >= 0.18)
print("   her favourite after the 256 pushes, where it reaches 18%: " + ", ".join(f"{c} {k}" for c, k in favs.most_common()))

hdr("POST-HOC 3 — are the matches in S3 worth anything?")
uniq = {}
for t in tries:
    uniq.setdefault((round(t[0], 6), round(t[1], 6)), t)
U = list(uniq.values())
ex = [t for t in U if 0.695 <= t[0] <= 0.705 and 0.165 <= t[1] <= 0.175]
print(f"{len(tries):,} combinations are {len(U):,} different pairs of numbers; {len(ex)} of them match the claim's two numbers to its rounding:")
for t in ex:
    print(f"   {t[0]:+.4f} {t[1]:+.4f}, {t[0] / t[1]:.2f} times | {t[2]} | table {t[3]}, learned {t[4]} | {t[5]} | {t[6]} | {t[7]}")
tu, lu = torch.tensor([t[0] for t in U]), torch.tensor([t[1] for t in U])
rnd = torch.rand(20000, 2, generator=g)
fake = torch.stack([0.60 + 0.20 * rnd[:, 0], 0.10 + 0.14 * rnd[:, 1]], 1)
hits = torch.stack([(((tu - x_).abs() <= 0.005) & ((lu - y_).abs() <= 0.005)).sum() for x_, y_ in fake]).double()
print(f"made-up pairs drawn from +0.60 to +0.80 against +0.10 to +0.24 are matched that closely in {100 * float((hits > 0).double().mean()):.0f}% of 20,000 draws "
      f"(average {float(hits.mean()):.1f} matches)")
print("\nthe two natural readings, text by text (zeroing, line breaks kept, unknown characters skipped):")
print("   text                                   scored   F1 like for like              F2 quick script")
LATE = ("v02", "v03", "v04", "v05", "v06", "v15", "v16")
gr = grid([seq(r_[4]) for r_ in rows])
named = [(n_, torch.tensor([bool(f(r_)) for r_ in rows])) for n_, f in SETS.items()]
named.append(("written on Dec 19 (v02-v06 v15 v16)", torch.tensor([r_[0] in LATE for r_ in rows])))
named += [(r_[0] + " alone", torch.tensor([j == k for j in range(len(rows))])) for k, r_ in enumerate(rows)
          if r_[1] != "code" and float(gr["intact"][1][k]) >= 30]
for n_, gg, k in [(n_, gr, k) for n_, k in named] + [("her own 40 poems", G["own40"], None), ("her own 1,000 poems", G["own1000"], None)]:
    t, l, li = (inc(gg, key, k) for key in (("table", "both", "zero"), ("learned", "both", "zero"), ("learned", "in", "zero")))
    c_ = gg["intact"][1]
    print(f"   {n_:38s} {int(c_.sum() if k is None else c_[k].sum()):6,d}   {t:+.2f} against {l:+.2f}, {t / l:4.1f} times   {t:+.2f} against {li:+.2f}, {t / li:4.1f} times")

hdr("POST-HOC 4 — n41, the layer-1 neuron that moves 月 most at natural strength (picked after seeing A4 and POST-HOC 2)")
FRESH = list(range(181001, 182001))


@torch.no_grad()
def quiet(ids_all, n):
    """Chance of 月 at every position intact and with neuron n silenced, and n's value there; whole rows where it is strongest."""
    aa, q0, q1 = [], [], []
    for k in range(0, len(ids_all), CHUNK):
        ids_ = ids_all[k:k + CHUNK]
        x_, act_ = pre(ids_)
        b_ = x_ + act_ @ W2.T
        aa.append(act_[..., n])
        q0.append(post(b_, ids_)[..., MOON]), q1.append(post(b_ - act_[..., n:n + 1] * W2[:, n], ids_)[..., MOON])
    return torch.cat(aa), torch.cat(q0), torch.cat(q1)


def edited_n(n, clamp=None, push=0.0):
    def f(act_):
        act_ = act_.clone()
        act_[:, n] = clamp if clamp is not None else act_[:, n] - push
        return act_
    return f


K41 = 41
a4, q0, q1 = quiet(M["inp"], K41)
a4, q0, q1, chars = a4.reshape(-1), q0.reshape(-1), q1.reshape(-1), M["inp"].reshape(-1)
top4 = float(a4.max())
print(f"n41: on at {100 * float((a4 > 0).double().mean()):.1f}% of positions, mean {float(a4.mean()):.3f}, 99% point {float(a4.quantile(0.99)):.2f}, largest {top4:.2f}; "
      f"most any input could give {float(W1[K41].norm()) * WIDTH ** 0.5:.2f}")
up, dn = writes(K41, 8)
print(f"its output weights point toward {up} and away from {dn}")
k4 = a4 >= float(a4.topk(len(a4) // 100).values.min())
rd = Counter(show(int(c)) for c in chars[k4])
print(f"where it is strongest (1% of positions) she has just read: " + ", ".join(f"{c} {100 * v / int(k4.sum()):.1f}%" for c, v in rd.most_common(8)))
print(f"   silenced there, 月 goes from {100 * float(q0[k4].mean()):.2f}% to {100 * float(q1[k4].mean()):.2f}%")
lk = q0 >= 0.05
print(f"on at {100 * float((a4[lk] > 0).double().mean()):.1f}% of the positions where 月 has a chance of 5% or more, at {100 * float((a4[~lk] > 0).double().mean()):.1f}% elsewhere; "
      f"silenced, 月 there goes from {100 * float(q0[lk].mean()):.2f}% to {100 * float(q1[lk].mean()):.2f}%")
print(f"positions that move by 1 percentage point or more when it is silenced: {1000 * float(((q1 - q0).abs() >= 0.01).double().mean()):.1f} per 1,000 (n125: {1000 * bigM:.2f})")
fresh = write(FRESH)[:, :-1]
for n in (K41, N):
    row_ = []
    for nm, ii in (("main", M["inp"]), ("D02's 240", S["inp"]), ("1,000 fresh, seeds 181001..182000", fresh)):
        _, u0, u1 = quiet(ii, n)
        s0, s1 = u0.sum(1), u1.sum(1)
        bb = boot_idx(len(s0))
        lo, hi = ci(s1[bb].sum(1) / s0[bb].sum(1) - 1)
        row_.append(f"{nm} {100 * float(s1.sum() / s0.sum() - 1):+.2f}% [{100 * lo:+.2f}%, {100 * hi:+.2f}%]")
    print(f"n{n} silenced, average chance of 月: " + "; ".join(row_))
pr = torch.tensor([m.encode("~我是")])
v4 = float(pre(pr)[1][0, -1, K41])
print(f"after ~我是: n41 is at {v4:.3f}; 月 {100 * after('~我是'):.2f}% untouched, {100 * after('~我是', clamp=0.0, n=K41):.2f}% with it silenced, "
      f"{100 * after('~我是', clamp=top4, n=K41):.2f}% held at its largest natural value, {100 * after('~我是', push=-HARD, n=K41):.1f}% pushed up by 12.3")
b = boot_idx(len(MAIN))
for nm, e in (("n41 silenced", edited_n(K41, clamp=0.0)), ("n41 held at its largest natural value", edited_n(K41, clamp=top4))):
    w = write(MAIN, e)
    c = (w[:, 1:] == MOON).double().sum(1)
    lo, hi = ci(c[b].mean(1) / GEN_N)
    dlo, dhi = ci((c - cnt0)[b].mean(1) / GEN_N)
    print(f"written poems, {nm}: 月 is {100 * float(c.mean()) / GEN_N:.2f}% of characters [{100 * lo:.2f}%, {100 * hi:.2f}%]; against intact "
          f"{100 * float((c - cnt0).mean()) / GEN_N:+.2f} points [{100 * dlo:+.2f}, {100 * dhi:+.2f}]; {int((w == w0).all(1).sum())} poems unchanged")
log("n41 done")

hdr("POST-HOC 5 — n125's far end, and what turns it on")
away = [i_ for i_ in torch.argsort(W2[:, N] @ m.unembed.T).tolist() if i_ != 1][:8]
fr = W["bias"][0].softmax(-1)
print("the 8 characters its output points away from most, with their share of her training text (from the bias): "
      + ", ".join(f"{show(k)} {100 * float(fr[k]):.2f}%" for k in away))
al = Counter(show(int(c)) for c in M["inp"].reshape(-1)[on])
print(f"she has just read, over all {int(on.sum()):,} positions where it is on: " + ", ".join(f"{c} {100 * v / int(on.sum()):.1f}%" for c, v in al.most_common(6)))

hdr("NUMBERS ABOVE, ROUNDED FOR THE BRIEF")
print(f"chance of 月 after ~我是: untouched {100 * b0:.2f}%; n125 held at its 99% point {100 * tab['99% point'][0]:.2f}%, at its largest natural value {100 * top[0]:.2f}%; "
      f"pushed down by that value {100 * top[2]:.2f}%, by 12.3 {100 * after('~我是', push=HARD):.1f}%")
print(f"chance of 月 averaged over the poems: untouched {100 * bp:.2f}%; {100 * tab['99% point'][1]:.2f}%, {100 * top[1]:.2f}%; {100 * top[3]:.2f}%, {100 * hardp:.1f}%")
k99 = a > quant[0.99]
print(f"largest natural value {amax:.2f}, 99% point {quant[0.99]:.2f}; where n125 is strongest (1% of positions) 月 goes from {100 * float(p0[k99].mean()):.2f}% to {100 * float(p1[k99].mean()):.2f}%")
print(f"n125 on at {100 * float(on[likely].double().mean()):.1f}% of the positions where 月 has a chance of 5% or more, and at {100 * float(on[~likely].double().mean()):.1f}% elsewhere")
print(f"table against learned vectors: blog passages {inc(G['blog'], ('table', 'both', 'zero')):+.2f} and {inc(G['blog'], ('learned', 'both', 'zero')):+.2f}, "
      f"input side {inc(G['blog'], ('table', 'in', 'zero')):+.2f} and {inc(G['blog'], ('learned', 'in', 'zero')):+.2f}, "
      f"output side {inc(G['blog'], ('table', 'out', 'zero')):+.2f} and {inc(G['blog'], ('learned', 'out', 'zero')):+.2f}")
sha_end = sha_of(WEIGHTS)
print(f"weights sha256 at the end {sha_end}, unchanged: {sha_end == sha_start}")
print(f"runtime {time.time() - T0:.0f} s, {torch.get_num_threads()} thread")
