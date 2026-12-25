"""D02 — neuron census (wave-1 run 20261224-wave1-D02).

Preregistered in PREREG.md (same folder). Every number printed here is the ground
truth the brief quotes. Progress goes to stderr, results to stdout, and the full
per-neuron table to census.tsv.
"""
import os
import sys
import time
from collections import Counter

RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN))
sys.path.insert(0, LANE)
from tools.common import load, poem  # noqa: E402  (also puts daughter.py on sys.path)
from daughter import rms_norm  # noqa: E402

import torch  # noqa: E402

# ---------- preregistered constants ----------
THETA = 0.10      # fires = activation > THETA x the neuron's corpus maximum
SHARE = 0.90      # share of firing positions on one char
REC = 0.90        # share of that char's occurrences that fire
NMIN = 5          # occurrences needed before a char can be called
KMAX = 10         # "small char set"
EPS_CUT = 0.50    # below: within-char variance exceeds across-char variance
CAP = 0.10        # prediction (a)
THETAS = [0.0, 0.05, 0.10, 0.20, 0.30, 0.50]
PRIMARY = list(range(1, 25))
REPL = list(range(101, 341))
GEN_N, TEMP, PROMPT = 80, 0.85, "~"
N_RAND, N_DRAWS, RSEED = 1024, 2000, 20261224
NAMED = [(0, 126, "見"), (0, 95, "還"), (0, 70, "是"), (0, 85, "我"), (1, 64, "聽")]
CLASSES = ["silent", "detector", "undersampled", "context", "multi", "broad"]

m = load()
W, V = m.W, m.vocab
L, VOC = m.c["layers"], len(V)
g = torch.Generator().manual_seed(RSEED)
t0 = time.time()


def log(msg):
    print(f"[{time.time() - t0:7.1f}s] {msg}", file=sys.stderr, flush=True)


def fmt(i):
    return {"\n": "⏎", " ": "␣"}.get(V[i], V[i])


def hdr(s):
    print("\n" + "=" * 72 + f"\n{s}\n" + "=" * 72)


# ---------- corpus ----------
@torch.no_grad()
def mlp_inputs(ids):
    """What each layer's neurons read: rms_norm(x) just before `first`."""
    x, out, T = m.embed[ids], [], ids.shape[1]
    for l in range(L):
        h, add = rms_norm(x), 0
        for i in range(m.c["heads"]):
            n = f"layers.{l}.heads.{i}"
            a = m._scores(h, n, i).softmax(-1)
            add = add + a @ (h @ W[n + ".v"].T) @ W[n + ".o"].T
        x = x + add
        hin = rms_norm(x)
        out.append(hin)
        x = x + (hin @ W[f"layers.{l}.first"].T).relu() @ W[f"layers.{l}.second"].T
    return out


@torch.no_grad()
def gen_instrumented(seed):
    """Daughter.generate step for step, keeping each step's last-position activations."""
    gg = torch.Generator().manual_seed(seed)
    ids, window, acts = m.encode(PROMPT), [], [[] for _ in range(L)]
    for i in ids[:-1]:
        window = m._push(window, i)
    nxt = ids[-1]
    for _ in range(GEN_N):
        window = m._push(window, nxt)
        cache = {}
        lp = m.forward(torch.tensor([window]), cache=cache)[0, -1]
        for l in range(L):
            acts[l].append(cache[f"layers.{l}.mlp"][0, -1].clone())
        lp[1] = -torch.inf
        nxt = int(torch.multinomial((lp / TEMP).softmax(-1), 1, generator=gg))
        ids.append(nxt)
    return m.decode(ids), [torch.stack(a) for a in acts]


@torch.no_grad()
def build(seeds, name):
    texts = []
    for i, s in enumerate(seeds):
        texts.append(poem(m, s, n=GEN_N, temperature=TEMP, prompt=PROMPT))
        if (i + 1) % 40 == 0:
            log(f"{name}: {i + 1}/{len(seeds)} poems")
    ids = torch.tensor([m.encode(t) for t in texts])
    assert ids.shape == (len(seeds), GEN_N + 1)
    inp = ids[:, :-1]
    cache = {}
    m.forward(inp, cache)
    H = mlp_inputs(inp)
    acts = [cache[f"layers.{l}.mlp"] for l in range(L)]
    err = max(float(((H[l] @ W[f"layers.{l}.first"].T).relu() - acts[l]).abs().max())
              for l in range(L))
    return dict(name=name, texts=texts, ids=ids, inp=inp, err=err,
                ch=inp.reshape(-1), nxt=ids[:, 1:].reshape(-1),
                H=[h.reshape(-1, h.shape[-1]) for h in H],
                A=[a.reshape(-1, a.shape[-1]) for a in acts])


# ---------- the classifier ----------
def eps_squared(A, groups):
    """Variance share explained by the grouping, corrected for degrees of freedom."""
    N, J = A.shape
    _, inv = torch.unique(groups, return_inverse=True)
    K = int(inv.max()) + 1
    cnt = torch.bincount(inv, minlength=K).to(A.dtype)
    mean_g = torch.zeros(K, J, dtype=A.dtype).index_add_(0, inv, A) / cnt[:, None]
    sst = ((A - A.mean(0)) ** 2).sum(0)
    ssw = ((A - mean_g[inv]) ** 2).sum(0)
    e = 1 - (ssw / (N - K)) / (sst / (N - 1))
    return torch.where(sst > 0, e, torch.full_like(e, float("nan"))), K


def census(A, ch, theta=THETA, eps2=None):
    N, J = A.shape
    n_c = torch.bincount(ch, minlength=VOC).to(A.dtype)
    mx = A.max(0).values
    fire = (A > theta * mx).to(A.dtype)
    k = torch.zeros(VOC, J, dtype=A.dtype).index_add_(0, ch, fire)
    s = torch.zeros(VOC, J, dtype=A.dtype).index_add_(0, ch, A)
    mean_c = s / n_c.clamp(min=1)[:, None]
    tot = k.sum(0)
    ks, order = torch.sort(k, dim=0, descending=True, stable=True)
    k90 = (ks.cumsum(0) < SHARE * tot - 1e-9).sum(0) + 1
    top = order[0]
    share = ks[0] / tot.clamp(min=1)
    rec = ks[0] / n_c[top].clamp(min=1)
    masked = mean_c.clone()
    masked[n_c < NMIN] = -1.0
    pref = masked.argmax(0)
    if eps2 is None:
        eps2, _ = eps_squared(A, ch)
    cls, gated = [], []
    for j in range(J):
        one, hit = bool(k90[j] == 1), bool(rec[j] >= REC - 1e-9)
        enough = bool(n_c[top[j]] >= NMIN)
        gate = False
        if mx[j] <= 0:
            c = "silent"
        elif one and hit and enough and bool(pref[j] == top[j]):
            c = "detector"
        elif one and hit and not enough:
            c = "undersampled"
        elif bool(eps2[j] < EPS_CUT) or (one and not hit):
            c, gate = "context", one and not hit
        elif int(k90[j]) <= KMAX:
            c = "multi"
        else:
            c = "broad"
        cls.append(c)
        gated.append(gate)
    return dict(N=N, J=J, n_c=n_c, mx=mx, k=k, s=s, mean_c=mean_c, tot=tot, order=order, ks=ks,
                k90=k90, top=top, share=share, rec=rec, pref=pref, eps2=eps2, cls=cls,
                gated=gated, mean=A.mean(0), any=(A > 0).to(A.dtype).mean(0), rate=tot / N)


def counts(c):
    k = Counter(c["cls"])
    return [k.get(x, 0) for x in CLASSES]


def med(x):
    return float(x[~torch.isnan(x)].median())


def pct(a, b):
    return f"{a}/{b} ({100.0 * a / b:.1f}%)"


# ---------- checks (abort on failure) ----------
hdr("CHECKS")
worst = 0.0
for s in (1, 2, 3):
    mine, acts = gen_instrumented(s)
    if mine != poem(m, s, n=GEN_N, temperature=TEMP, prompt=PROMPT):
        print(f"FATAL: instrumented generation diverges from common.poem at seed {s}")
        sys.exit(1)
    cache = {}
    with torch.no_grad():
        m.forward(torch.tensor([m.encode(mine)[:-1]]), cache)
    worst = max(worst, *(float((cache[f"layers.{l}.mlp"][0] - acts[l]).abs().max())
                         for l in range(L)))
print("determinism: seeds 1-3 instrumented == common.poem -> OK")
print(f"step-by-step vs batched activations, max abs difference: {worst:.1e}")
if worst >= 1e-9:
    print("FATAL: batched activations differ from generation-time activations")
    sys.exit(1)
pri = build(PRIMARY, "primary")
rep = build(REPL, "replication")
for co in (pri, rep):
    print(f"{co['name']}: re-derived MLP inputs reproduce cached activations, "
          f"max abs difference: {co['err']:.1e}")
    if co["err"] >= 1e-9:
        print("FATAL: MLP inputs do not reproduce the cached activations")
        sys.exit(1)
has_bias = [k for k in W if k.startswith("layers.") and "bias" in k]
print(f"MLP bias tensors in the checkpoint: {len(has_bias)}")

for co in (pri, rep):
    n_c = torch.bincount(co["ch"], minlength=VOC)
    print(f"{co['name']} corpus: {len(co['texts'])} poems, {len(co['ch'])} positions, "
          f"{int((n_c > 0).sum())} distinct chars, {int((n_c >= NMIN).sum())} with n>={NMIN}")

# ---------- census ----------
for co in (pri, rep):
    co["C"] = [census(co["A"][l], co["ch"]) for l in range(L)]
log("census done")

R = [torch.randn(N_RAND, W[f"layers.{l}.first"].shape[1], generator=g, dtype=torch.float64)
     for l in range(L)]
for co in (pri, rep):
    co["RA"] = [(co["H"][l] @ R[l].T).relu() for l in range(L)]
    co["RC"] = [census(co["RA"][l], co["ch"]) for l in range(L)]
    log(f"random-direction census done ({co['name']})")

for co in (pri, rep):
    hdr(f"CENSUS — {co['name']} corpus ({len(co['texts'])} poems, N={len(co['ch'])})")
    print(f"{'':18s}" + "".join(f"{x:>14s}" for x in CLASSES))
    tot = [0] * len(CLASSES)
    for l in range(L):
        c = counts(co["C"][l])
        tot = [a + b for a, b in zip(tot, c)]
        print(f"{'layer ' + str(l) + ' (of 128)':18s}" + "".join(f"{x:14d}" for x in c))
    print(f"{'both (of 256)':18s}" + "".join(f"{x:14d}" for x in tot))
    print(f"{'both, %':18s}" + "".join(f"{100 * x / 256:13.1f}%" for x in tot))
    for l in range(L):
        c = counts(co["RC"][l])
        print(f"{'random dirs L' + str(l) + ', %':18s}"
              + "".join(f"{100 * x / N_RAND:13.1f}%" for x in c))
    gs = [sum(co["C"][l]["gated"]) for l in range(L)]
    print(f"gated single-char neurons (sub-count of context): L0 {gs[0]}, L1 {gs[1]}")
    for kind, key in (("real neurons", "C"), ("random dirs ", "RC")):
        for l in range(L):
            c = co[key][l]
            print(f"{kind} L{l} medians: on at all (a>0) at {100 * med(c['any']):.1f}% of positions; "
                  f"fires (>0.10 max) at {100 * med(c['rate']):.1f}%; "
                  f"K90 {med(c['k90'].double()):.0f} chars; eps2 {med(c['eps2']):.2f}")
    for l in range(L):
        kk = co["C"][l]["k90"]
        b = [(1, 1), (2, 5), (6, 10), (11, 20), (21, 50), (51, VOC)]
        print(f"K90 histogram L{l}: " + "  ".join(
            f"{lo if lo == hi else str(lo) + '-' + str(hi) if hi < VOC else str(lo) + '+'}: "
            f"{int(((kk >= lo) & (kk <= hi)).sum())}" for lo, hi in b))

# ---------- detectors, one by one ----------
for co in (pri, rep):
    hdr(f"DETECTORS — {co['name']} corpus")
    found = Counter()
    for l in range(L):
        c = co["C"][l]
        for j in range(c["J"]):
            if c["cls"][j] != "detector":
                continue
            t = int(c["top"][j])
            found[fmt(t)] += 1
            n = float(c["n_c"][t])
            off = float((c["s"][:, j].sum() - c["s"][t, j]) / (c["N"] - n))
            print(f"L{l} n{j:<3d} -> {fmt(t)}  n={int(n)}  recall {c['rec'][j]:.2f}  "
                  f"share {c['share'][j]:.2f}  mean on/off {c['mean_c'][t, j]:.2f}/{off:.3f}  "
                  f"eps2 {c['eps2'][j]:.2f}")
    print(f"distinct chars with a detector: {len(found)}  "
          + " ".join(f"{a}x{b}" for a, b in found.most_common()))

# ---------- controls ----------
hdr("CONTROLS (primary corpus)")
perm = torch.randperm(len(pri["ch"]), generator=g)
for l in range(L):
    sc = census(pri["A"][l], pri["ch"][perm])
    print(f"shuffled labels L{l}: detectors {counts(sc)[1]}, median eps2 {med(sc['eps2']):.3f}")


def share_vec(cls):
    k = Counter(cls)
    return torch.tensor([k.get(x, 0) / len(cls) for x in CLASSES], dtype=torch.float64)


same = []
for l in range(L):
    p, q = share_vec(pri["C"][l]["cls"]), share_vec(pri["RC"][l]["cls"])
    tv = 0.5 * float((p - q).abs().sum())
    onehot = torch.tensor([[float(x == y) for y in CLASSES] for x in pri["RC"][l]["cls"]],
                          dtype=torch.float64)
    draws = torch.rand(N_DRAWS, N_RAND, generator=g).argsort(1)[:, :128]
    tvs = 0.5 * (onehot[draws].mean(1) - q).abs().sum(1)
    cut = float(tvs.quantile(0.95))
    same.append(tv <= cut)
    print(f"real vs random-direction class mix L{l}: TV distance {tv:.3f}, "
          f"95th percentile under random draws {cut:.3f} -> "
          f"{'indistinguishable' if tv <= cut else 'different'}")

# ---------- verdict ----------
hdr("PREDICTION CHECK (rules from PREREG.md)")


def verdict(co):
    d = [counts(co["C"][l])[1] for l in range(L)]
    f = sum(d) / 256
    a, b = f <= CAP, d[0] > d[1]
    v = "SUPPORTED" if a and b else "PARTIALLY SUPPORTED" if a else "REFUTED"
    zone = "rare" if f <= CAP else "a sizeable minority" if f < 0.5 else "typical"
    print(f"{co['name']}: detectors {pct(sum(d), 256)}; (a) <= 10%? {a} [{zone}]; "
          f"L0 {d[0]} vs L1 {d[1]}; (b) L0 > L1? {b} -> {v}")
    return v


v_pri, v_rep = verdict(pri), verdict(rep)
final = v_pri
if v_pri == "SUPPORTED" and v_rep != "SUPPORTED":
    final = "PARTIALLY SUPPORTED"
if all(same):
    final = "NO STRUCTURE"
print(f"no-structure override (class mix indistinguishable from random in both layers)? {all(same)}")
print(f"FINAL VERDICT: {final}")

# ---------- S1: the five evening-1 neurons ----------
hdr("S1 — the five evening-1 neurons under the strict rule")
for co in (pri, rep):
    ok = 0
    for l, j, chn in NAMED:
        c, cid = co["C"][l], m.id[chn]
        n = float(c["n_c"][cid])
        r = float(c["k"][cid, j] / max(n, 1))
        sh = float(c["k"][cid, j] / c["tot"][j].clamp(min=1))
        on = float(c["mean_c"][cid, j])
        off = float((c["s"][:, j].sum() - c["s"][cid, j]) / (c["N"] - n))
        el = c["n_c"] >= NMIN
        rank = 1 + int((c["mean_c"][el, j] > on).sum())
        passed = c["cls"][j] == "detector" and int(c["top"][j]) == cid
        ok += passed
        tops = " ".join(f"{fmt(int(c['order'][q, j]))} {100 * float(c['ks'][q, j] / c['tot'][j]):.0f}%"
                        for q in range(5))
        print(f"{co['name'][:3]} L{l} n{j:<3d} {chn}: class {c['cls'][j]}; n={int(n)}; "
              f"recall {r:.2f}; share {sh:.2f}; mean on/off {on:.2f}/{off:.2f}; "
              f"rank of {chn} by mean activation {rank}; fires at {100 * float(c['rate'][j]):.1f}%; "
              f"K90 {int(c['k90'][j])}; eps2 {c['eps2'][j]:.2f}; firing shares: {tops}")
    print(f"{co['name']}: {ok} of 5 pass the strict rule")

# ---------- S2: evening 1's own look, applied to everyone ----------
hdr("S2 — evening 1's look (top-3 positions share one char), seed-99 poem, 110 chars")
t99 = m.generate("~", 110, 0.85, seed=99)
i99 = torch.tensor([m.encode(t99)[:128]])
c99 = {}
with torch.no_grad():
    m.forward(i99, c99)
H99 = mlp_inputs(i99)


def top3_same(A, ch):
    v, p = A.topk(3, dim=0)
    cc = ch[p]
    return (v[2] > 0) & (cc[0] == cc[1]) & (cc[1] == cc[2])


rl, rr = [], []
for l in range(L):
    A = c99[f"layers.{l}.mlp"][0]
    for j in torch.argsort(A.mean(0), descending=True)[:6].tolist():
        pos = torch.argsort(A[:, j], descending=True)[:3].tolist()
        print(f"  L{l} n{j:<3d} mean {float(A[:, j].mean()):.2f}  top-3: "
              + " ".join(f"{fmt(int(i99[0, p]))}({float(A[p, j]):.0f})" for p in pos)
              + f"   strict class (primary): {pri['C'][l]['cls'][j]}")
    a = top3_same(A, i99[0])
    b = top3_same((H99[l][0] @ R[l].T).relu(), i99[0])
    rl.append(int(a.sum()))
    rr.append(int(b.sum()))
    print(f"L{l}: real neurons passing {pct(rl[-1], 128)}; random directions {pct(rr[-1], N_RAND)}")
print(f"both layers: real neurons passing {pct(sum(rl), 256)}; "
      f"random directions {pct(sum(rr), 2 * N_RAND)}")

# ---------- S3: threshold sensitivity ----------
hdr("S3 — detector share as the firing threshold moves (threshold = x * neuron max)")
for co in (pri, rep):
    for th in THETAS:
        d = [counts(census(co["A"][l], co["ch"], th, co["C"][l]["eps2"]))[1] for l in range(L)]
        q = [counts(census(co["RA"][l], co["ch"], th, co["RC"][l]["eps2"]))[1] for l in range(L)]
        print(f"{co['name'][:3]} x={th:.2f}: L0 {d[0]:3d}  L1 {d[1]:3d}  both {pct(sum(d), 256)}; "
              f"random directions {pct(sum(q), 2 * N_RAND)}")
    log(f"sensitivity done ({co['name']})")

# ---------- S4: stability ----------
hdr("S4 — class agreement, primary vs replication")
agree = 0
for l in range(L):
    a, b = pri["C"][l]["cls"], rep["C"][l]["cls"]
    hit = sum(x == y for x, y in zip(a, b))
    agree += hit
    moves = Counter((x, y) for x, y in zip(a, b) if x != y)
    print(f"L{l}: same class {pct(hit, 128)}; moves: "
          + (", ".join(f"{x}->{y} {n}" for (x, y), n in moves.most_common()) or "none"))
print(f"both: same class {pct(agree, 256)}")

# ---------- S5: what the context-dependent ones listen to ----------
hdr("S5 — variance explained (eps2) by current char / bigram / next char, replication corpus")
P, T = rep["inp"].shape
prev = torch.cat([torch.full((P, 1), VOC), rep["inp"][:, :-1]], 1).reshape(-1)
big = prev * (VOC + 1) + rep["ch"]
for l in range(L):
    A, c = rep["A"][l], rep["C"][l]
    e1 = c["eps2"]
    e2, k2 = eps_squared(A, big)
    e3, _ = eps_squared(A, rep["nxt"])
    ctx = torch.tensor([x == "context" for x in c["cls"]])
    print(f"L{l} all neurons, median eps2: current char {med(e1):.2f}, bigram {med(e2):.2f} "
          f"({k2} distinct bigrams), next char {med(e3):.2f}; "
          f"next char beats current char in {pct(int((e3 > e1).sum()), 128)}")
    if int(ctx.sum()):
        print(f"L{l} context-dependent only ({int(ctx.sum())}): current char {med(e1[ctx]):.2f}, "
              f"bigram {med(e2[ctx]):.2f}, next char {med(e3[ctx]):.2f}; "
              f"next char beats current char in {int((e3 > e1)[ctx].sum())}")

# ---------- S6: the non-detectors ----------
def writes(l, j, k=4):
    d = W[f"layers.{l}.second"][:, j] @ m.unembed.T
    return "".join(fmt(i) for i in torch.argsort(d, descending=True).tolist() if i != 1)[:k]


def contexts(co, l, j, k=3):
    seen = []
    for p in torch.argsort(co["A"][l][:, j], descending=True).tolist():
        r, t = divmod(p, GEN_N)
        w = "".join(fmt(i) for i in co["inp"][r, max(0, t - 4): t].tolist())
        s = f"{w}[{fmt(int(co['inp'][r, t]))}]{float(co['A'][l][p, j]):.1f}"
        if all(s.split("]")[0] != q.split("]")[0] for q in seen):
            seen.append(s)
        if len(seen) == k:
            break
    return " ".join(seen)


def card(co, l, j):
    c = co["C"][l]
    by = " ".join(f"{fmt(int(c['order'][q, j]))} {100 * float(c['ks'][q, j] / c['tot'][j]):.0f}%"
                  for q in range(5))
    mc = c["mean_c"][:, j].clone()
    mc[c["n_c"] < NMIN] = -1
    st = " ".join(f"{fmt(i)} {float(mc[i]):.1f}" for i in torch.argsort(mc, descending=True)[:5].tolist())
    return (f"L{l} n{j:<3d} {c['cls'][j]:8s} mean {c['mean'][j]:.2f} max {c['mx'][j]:.1f} "
            f"fires {100 * float(c['rate'][j]):.0f}% K90 {int(c['k90'][j])} eps2 {c['eps2'][j]:.2f} | "
            f"share: {by} | strongest: {st} | writes: {writes(l, j)}")


hdr("S6 — ten strongest non-detectors per layer (mean activation), primary corpus")
for l in range(L):
    c = pri["C"][l]
    nd = [j for j in torch.argsort(c["mean"], descending=True).tolist() if c["cls"][j] != "detector"]
    for j in nd[:10]:
        print(card(pri, l, j))
        print(f"      top contexts: {contexts(pri, l, j)}")
for co in (pri, rep):
    hdr(f"S6b — multi-char neurons and their char sets, {co['name']} corpus (char share/recall)")
    for l in range(L):
        c = co["C"][l]
        for j in range(c["J"]):
            if c["cls"][j] == "multi":
                st = " ".join(
                    f"{fmt(int(c['order'][q, j]))} {float(c['ks'][q, j] / c['tot'][j]):.2f}/"
                    f"{float(c['ks'][q, j] / c['n_c'][c['order'][q, j]]):.2f}"
                    for q in range(int(c["k90"][j])))
                print(f"L{l} n{j:<3d} K90 {int(c['k90'][j])} eps2 {c['eps2'][j]:.2f}: {st}"
                      f" | writes: {writes(l, j)}")

# ---------- S7: who does the writing ----------
hdr("S7 — share of the MLP's write (mean activation x output-weight norm) by class")
for co in (pri, rep):
    for l in range(L):
        c = co["C"][l]
        w = c["mean"] * W[f"layers.{l}.second"].norm(dim=0)
        tot = float(w.sum())
        print(f"{co['name'][:3]} L{l}: " + "  ".join(
            f"{x} {100 * sum(float(w[j]) for j in range(c['J']) if c['cls'][j] == x) / tot:.1f}%"
            for x in CLASSES))

# ---------- full table ----------
with open(os.path.join(RUN, "census.tsv"), "w", encoding="utf8") as f:
    f.write("corpus\tlayer\tneuron\tclass\tgated\ttop_char\tn_top\trecall\tshare\tK90\teps2\t"
            "fires\ton_at_all\tmean\tmax\tpref_char\twrites\n")
    for co in (pri, rep):
        for l in range(L):
            c = co["C"][l]
            for j in range(c["J"]):
                t = int(c["top"][j])
                f.write(f"{co['name']}\t{l}\t{j}\t{c['cls'][j]}\t{int(c['gated'][j])}\t{fmt(t)}\t"
                        f"{int(c['n_c'][t])}\t{c['rec'][j]:.3f}\t{c['share'][j]:.3f}\t"
                        f"{int(c['k90'][j])}\t{c['eps2'][j]:.3f}\t{c['rate'][j]:.4f}\t"
                        f"{c['any'][j]:.4f}\t{c['mean'][j]:.4f}\t{c['mx'][j]:.4f}\t"
                        f"{fmt(int(c['pref'][j]))}\t{writes(l, j)}\n")
# ======================================================================
# POST-HOC — added after the first full run (PREREG.md, Deviations).
# Prints after the verdict; changes no class and no verdict above.
# ======================================================================
import torch.nn.functional as F  # noqa: E402

hdr("POST-HOC 1 — positive control: synthetic neurons through the same classifier")
ch, N = pri["ch"], len(pri["ch"])
prevp = torch.cat([torch.full((len(PRIMARY), 1), VOC), pri["inp"][:, :-1]], 1).reshape(-1)
noise = torch.rand(N, generator=g, dtype=torch.float64)
level = torch.rand(VOC, generator=g, dtype=torch.float64)


def on(chars):
    return torch.isin(ch, torch.tensor([m.id[x] for x in chars])).double()


synth = [("fires on 見 only", on("見"), "detector"),
         ("見 plus a weak leak everywhere (up to 5%)", on("見") + 0.05 * noise, "detector"),
         ("見 and 還", on("見還"), "multi"),
         ("你, but only after 愛", on("你") * (prevp == m.id["愛"]).double(), "context"),
         ("noise that ignores the char", noise, "context"),
         ("a fixed random level per char", level[ch], "broad"),
         ("never fires", torch.zeros(N, dtype=torch.float64), "silent")]
sc = census(torch.stack([x[1] for x in synth], 1), ch)
for i, (name, _, want) in enumerate(synth):
    print(f"  {name}: {sc['cls'][i]} (built as {want})")
print(f"positive control: {sum(sc['cls'][i] == x[2] for i, x in enumerate(synth))} of "
      f"{len(synth)} synthetic neurons classified as built")

hdr("POST-HOC 2 — most lenient reading: SOME threshold gives share and recall >= 0.90 on one char")


def any_threshold(A, ch):
    """(neuron, char) pairs separable at 90/90 by some positive threshold; chars with n >= NMIN."""
    N = A.shape[0]
    v, o = torch.sort(A, dim=0, descending=True, stable=True)
    seq = ch[o]
    cut = torch.cat([v[:-1] > v[1:], torch.ones(1, A.shape[1], dtype=torch.bool)])
    n_c, hits = torch.bincount(ch, minlength=VOC), set()
    for c in torch.nonzero(n_c >= NMIN).flatten().tolist():
        n = int(n_c[c])
        tm = min(N, int(n / SHARE + 1e-9))
        cum = (seq[:tm] == c).cumsum(0).double()
        t = torch.arange(1, tm + 1, dtype=torch.float64)[:, None]
        ok = ((cum / t >= SHARE - 1e-9) & (cum / n >= REC - 1e-9) & cut[:tm] & (v[:tm] > 0)).any(0)
        hits |= {(j, c) for j in torch.nonzero(ok).flatten().tolist()}
    return hits


sep = {}
for co in (pri, rep):
    sep[co["name"]] = {(l, j, c) for l in range(L) for j, c in any_threshold(co["A"][l], co["ch"])}
    rnd = sum(len({j for j, _ in any_threshold(co["RA"][l], co["ch"])}) for l in range(L))
    print(f"{co['name']}: her neurons {pct(len({x[:2] for x in sep[co['name']]}), 256)}; "
          f"random directions {pct(rnd, 2 * N_RAND)}")
    for l, j, c in sorted(sep[co["name"]]):
        print(f"  L{l} n{j} -> {fmt(c)} (n={int(co['C'][l]['n_c'][c])})")
print(f"same neuron and char in both corpora: {len(sep['primary'] & sep['replication'])}")
log("post-hoc 2 done")

print("2b, the queue hint's wording taken literally: exactly one char (n>=5) with recall >= 0.90, "
      "and firing on at most X% of all other positions")


def literal(c, cap):
    el = c["n_c"] >= NMIN
    kk, nn = c["k"][el], c["n_c"][el]
    hi = kk / nn[:, None] >= REC - 1e-9
    i = hi.double().argmax(0)
    off = (c["tot"] - kk.gather(0, i[None])[0]) / (c["N"] - nn[i])
    return (hi.sum(0) == 1) & (off <= cap)


for co in (pri, rep):
    for cap in (0.05, 0.02, 0.01):
        a = [literal(co["C"][l], cap) for l in range(L)]
        b = sum(int(literal(co["RC"][l], cap).sum()) for l in range(L))
        shares = [float(co["C"][l]["share"][j]) for l in range(L) for j in torch.nonzero(a[l]).flatten()]
        print(f"  {co['name']}, X={100 * cap:.0f}: her neurons {pct(sum(int(x.sum()) for x in a), 256)}"
              + (f", median share of firings on their top char {med(torch.tensor(shares)):.2f}" if shares else "")
              + f"; random directions {pct(b, 2 * N_RAND)}")

hdr("POST-HOC 3 — could a no-bias ReLU be a detector here? logistic directions fitted per char")
chars = torch.nonzero(pri["C"][0]["n_c"] >= NMIN).flatten().tolist()
print(f"one direction per char, for the {len(chars)} chars with n>={NMIN} in the primary corpus, "
      f"no bias; judged by the strict rule:")
for fit, test, l in [(f_, t_, l) for f_, t_ in ((pri, rep), (rep, pri)) for l in range(L)]:
    H, Y = fit["H"][l], torch.stack([(fit["ch"] == c).double() for c in chars], 1)
    w = torch.zeros(H.shape[1], len(chars), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=400, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = (F.binary_cross_entropy_with_logits(H @ w, Y, reduction="sum") / len(Y)
                + 1e-4 * (w ** 2).sum())
        loss.backward()
        return loss

    opt.step(closure)
    w = w.detach()
    res = {}
    for co in (fit, test):
        fc = census((co["H"][l] @ w).relu(), co["ch"])
        res[co["name"]] = [c for i, c in enumerate(chars)
                           if fc["cls"][i] == "detector" and int(fc["top"][i]) == c]
    print(f"L{l}, fit on {len(fit['texts'])} poems, tested on {len(test['texts'])} others: "
          f"pass on the fitting poems {pct(len(res[fit['name']]), len(chars))}; "
          f"pass on the unseen poems {pct(len(res[test['name']]), len(chars))}")
    print("  unseen-poem misses: "
          + ("".join(fmt(c) for c in chars if c not in res[test["name"]]) or "none"))
log("post-hoc 3 done")

hdr("POST-HOC 4 — evening 1's full recipe (6 strongest of 128 per layer, top-3 one char)")


def recipe(A, ch):
    return int(top3_same(A[:, torch.argsort(A.mean(0), descending=True)[:6]], ch).sum())


def rand_unit():
    return torch.randn(W["layers.0.first"].shape[1], 128, generator=g, dtype=torch.float64)


avg = lambda v: sum(v) / len(v)
real = [recipe(c99[f"layers.{l}.mlp"][0], i99[0]) for l in range(L)]
sets = [sum(recipe((H99[l][0] @ rand_unit()).relu(), i99[0]) for l in range(L)) for _ in range(400)]
print(f"seed-99 poem: her neurons L0 {real[0]} of 6, L1 {real[1]} of 6, together {sum(real)} of 12; "
      f"400 random sets average {avg(sets):.1f} of 12; "
      f"{100 * avg([float(x >= sum(real)) for x in sets]):.1f}% of random sets do at least as well")
rr_, qq_ = [], []
for r in range(len(PRIMARY)):
    s0 = slice(r * GEN_N, (r + 1) * GEN_N)
    cc = pri["ch"][s0]
    rr_.append(sum(recipe(pri["A"][l][s0], cc) for l in range(L)))
    qq_ += [sum(recipe((pri["H"][l][s0] @ rand_unit()).relu(), cc) for l in range(L))
            for _ in range(40)]
print(f"24 primary poems, one at a time: her neurons average {avg(rr_):.1f} of 12; "
      f"random sets average {avg(qq_):.1f} of 12")
log("post-hoc 4 done")

hdr("POST-HOC 5 — current char vs (previous, current) bigram on held-out poems")
half = len(REPL) // 2 * GEN_N
tr, te = slice(0, half), slice(half, None)
uniq, inv = torch.unique(big, return_inverse=True)
nb = torch.bincount(inv[tr], minlength=len(uniq)).double()
nc = torch.bincount(rep["ch"][tr], minlength=VOC).double()
print(f"fit on replication poems 1-120, scored on 121-240; "
      f"{100 * float((nb[inv[te]] > 0).double().mean()):.1f}% of scored positions had a seen bigram "
      f"(unseen ones fall back to the char mean)")
for l in range(L):
    A = rep["A"][l]
    mc = torch.zeros(VOC, A.shape[1], dtype=A.dtype).index_add_(0, rep["ch"][tr], A[tr])
    mc = torch.where(nc[:, None] > 0, mc / nc.clamp(min=1)[:, None], A[tr].mean(0))
    mb = torch.zeros(len(uniq), A.shape[1], dtype=A.dtype).index_add_(0, inv[tr], A[tr])
    mb = torch.where(nb[:, None] > 0, mb / nb.clamp(min=1)[:, None], mc[uniq % (VOC + 1)])
    sst = ((A[te] - A[te].mean(0)) ** 2).sum(0)
    r1 = 1 - ((A[te] - mc[rep["ch"][te]]) ** 2).sum(0) / sst
    r2 = 1 - ((A[te] - mb[inv[te]]) ** 2).sum(0) / sst
    ctx = torch.tensor([x == "context" for x in rep["C"][l]["cls"]])
    ok = nb[inv[te]] > 0
    At, ct, it = A[te][ok], rep["ch"][te][ok], inv[te][ok]
    s3 = ((At - At.mean(0)) ** 2).sum(0)
    q1, q2 = 1 - ((At - mc[ct]) ** 2).sum(0) / s3, 1 - ((At - mb[it]) ** 2).sum(0) / s3
    print(f"L{l}: median held-out R2, char {med(r1):.2f} -> bigram {med(r2):.2f}; "
          f"context-dependent only ({int(ctx.sum())}): char {med(r1[ctx]):.2f} -> "
          f"bigram {med(r2[ctx]):.2f}; on seen bigrams only, all neurons: char {med(q1):.2f} -> "
          f"bigram {med(q2):.2f}")

hdr("POST-HOC 6 — quiet without a bias term: neurons vs the average MLP input (primary)")
for l in range(L):
    H, F1 = pri["H"][l], W[f"layers.{l}.first"]
    mu = H.mean(0)
    cr = (F1 @ mu) / (F1.norm(dim=1) * mu.norm())
    cq = (R[l] @ mu) / (R[l].norm(dim=1) * mu.norm())
    base = ((H @ F1.T) > 0).double().mean(0)
    cent = (((H - mu) @ F1.T) > 0).double().mean(0)
    print(f"L{l}: {pct(int((cr < 0).sum()), 128)} of neurons point away from the average input "
          f"(median cosine {med(cr):.2f}; random directions {pct(int((cq < 0).sum()), N_RAND)}); average input is "
          f"{float(mu.norm() / H.norm(dim=1).mean()):.2f} of a typical input's length; "
          f"median on-rate {100 * med(base):.1f}%, with the average subtracted {100 * med(cent):.1f}%")

hdr("POST-HOC 7 — how far ahead is the favourite char? (mean activation, favourite / runner-up)")


def leads(cs):
    out = []
    for l, c in enumerate(cs):
        mc = c["mean_c"].clone()
        mc[c["n_c"] < NMIN] = 0
        v, i = mc.topk(2, dim=0)
        out += [(float(v[0, j] / v[1, j].clamp(min=1e-12)), l, j, int(i[0, j])) for j in range(c["J"])]
    return out


for co in (pri, rep):
    a, b = leads(co["C"]), leads(co["RC"])
    ra = sorted(x[0] for x in a)
    top = max(a)
    print(f"{co['name']}: median lead {med(torch.tensor(ra)):.2f}x "
          f"(random directions {med(torch.tensor([x[0] for x in b])):.2f}x); "
          f"largest {top[0]:.2f}x, L{top[1]} n{top[2]} -> {fmt(top[3])}; "
          f"neurons with a lead of 2x or more {pct(sum(x >= 2 for x in ra), 256)}")
    for l, j, chn in NAMED:
        x = next(q for q in a if q[1] == l and q[2] == j)
        print(f"  L{l} n{j} (evening 1: {chn}): favourite {fmt(x[3])}, lead {x[0]:.2f}x, "
              f"larger than {100 * sum(y < x[0] for y in ra) / 256:.0f}% of her neurons")

hdr("POST-HOC 8 — bookkeeping")
k = Counter(x for l in range(L) for x in pri["C"][l]["cls"])
print(f"queue's four classes with broad folded into multi-char (primary): "
      f"detector {k['detector']}, multi-char {k['multi'] + k['broad']}, "
      f"context-dependent {k['context']}, silent {k['silent']}")
print(f"setup: prompt '{PROMPT}', {GEN_N} chars, temp {TEMP}; primary seeds {PRIMARY[0]}..{PRIMARY[-1]}; "
      f"replication seeds {REPL[0]}..{REPL[-1]}")
cn = [counts(pri["C"][l]) for l in range(L)]
print("PREREG guess vs found (primary): detectors 10 (3.9%) vs " + str(cn[0][1] + cn[1][1])
      + "; context/multi/broad L0 30/25/64 vs " + "/".join(str(x) for x in cn[0][3:])
      + ", L1 75/11/40 vs " + "/".join(str(x) for x in cn[1][3:]))
print("context-dependent by layer (primary): " + ", ".join(
    f"L{l} {pct(sum(x == 'context' for x in pri['C'][l]['cls']), 128)}" for l in range(L)))
stay = [f"L{l} n{j}" for l in range(L) for j in range(128)
        if pri["C"][l]["cls"][j] == rep["C"][l]["cls"][j] == "multi"]
print(f"multi-char in both corpora: {len(stay)} ({', '.join(stay)})")

hdr("POST-HOC 9 — context-dependent neurons by PREVIOUS char")
for l in range(L):
    ep, _ = eps_squared(rep["A"][l], prev)
    e1 = rep["C"][l]["eps2"]
    ctx = torch.tensor([x == "context" for x in rep["C"][l]["cls"]])
    print(f"L{l}, replication corpus: eps2 by previous char, median {med(ep):.2f} (current char "
          f"{med(e1):.2f}); previous char beats current char in {pct(int((ep > e1).sum()), 128)}, "
          f"{int((ep > e1)[ctx].sum())} of them context-dependent")
n_p = torch.bincount(prevp, minlength=VOC + 1).double()
for l in range(L):
    c = pri["C"][l]
    mp = torch.zeros(VOC + 1, 128, dtype=torch.float64).index_add_(0, prevp, pri["A"][l])
    mp = mp / n_p.clamp(min=1)[:, None]
    mp[n_p < NMIN] = -1
    mp[VOC] = -1
    for j in [j for j in torch.argsort(c["mean"], descending=True).tolist()
              if c["cls"][j] == "context"][:8]:
        print(f"  L{l} n{j:<3d} overall mean {c['mean'][j]:.2f}; strongest right after: "
              + " ".join(f"{fmt(i)} {float(mp[i, j]):.2f}"
                         for i in torch.argsort(mp[:, j], descending=True)[:5].tolist()))

hdr("POST-HOC 10 — random directions matched to each neuron's own quietness")


def matched(l, n):
    """n copies of her layer: component along the average input kept, the rest randomised."""
    F1, mu = W[f"layers.{l}.first"], pri["H"][l].mean(0)
    u = mu / mu.norm()
    par = (F1 @ u)[:, None] * u
    size = (F1 - par).norm(dim=1, keepdim=True)
    out = []
    for _ in range(n):
        z = torch.randn(F1.shape, generator=g, dtype=torch.float64)
        z = z - (z @ u)[:, None] * u
        out.append(par + z / z.norm(dim=1, keepdim=True) * size)
    return torch.cat(out)


look = [0, 0]
for l in range(L):
    M = matched(l, 8)
    c = census((pri["H"][l] @ M.T).relu(), pri["ch"])
    n = counts(c)
    k3 = int(top3_same((H99[l][0] @ M.T).relu(), i99[0]).sum())
    look = [look[0] + k3, look[1] + len(M)]
    hers = counts(pri["C"][l])
    print(f"L{l}: matched random on at {100 * med(c['any']):.1f}% of positions; "
          + ", ".join(f"{CLASSES[i]} {100 * n[i] / len(M):.1f}% (hers {100 * hers[i] / 128:.1f}%)"
                      for i in (1, 3, 4, 5))
          + f"; median K90 {med(c['k90'].double()):.0f}, eps2 {med(c['eps2']):.2f}; "
          f"top-3 look passes {pct(k3, len(M))}")
    q = any_threshold((pri["H"][l] @ M.T).relu(), pri["ch"])
    print(f"    some threshold separates one char: {pct(len({j for j, _ in q}), len(M))}")
print(f"top-3 look, both layers: hers {pct(sum(rl), 256)}, matched random {pct(*look)}")
sets = [sum(recipe((H99[l][0] @ matched(l, 1).T).relu(), i99[0]) for l in range(L)) for _ in range(400)]
print(f"evening 1's recipe on the seed-99 poem: hers {sum(real)} of 12; 400 matched random sets "
      f"average {avg(sets):.1f} of 12; {100 * avg([float(x >= sum(real)) for x in sets]):.1f}% "
      f"of them do at least as well")
log("done")
