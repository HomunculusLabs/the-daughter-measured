"""D31 — own-moments output census, preregistered (run 20261224-wave4-D31).

Rules, seeds, bars and guesses are in PREREG.md. Results go to stdout (tee'd to output.txt), progress to
stderr. The heavy part is cached in sweep.pt, so the report can be printed again without a new sweep.
`--smoke`: the whole thing on 48 throwaway poems (seeds 9001..9048), only to catch crashes.
"""
import contextlib
import csv
import hashlib
import io
import os
import sys
import time
from collections import Counter

import torch

import kernel as K
from kernel import GEN_N, LANE, RUN, SECOND, STAR, TEMP, U, V, VOC, W, WDIR, WIDTH, m, rms_norm

SMOKE = "--smoke" in sys.argv
SEEDS = {"A": range(9001, 9025), "B": range(9025, 9049)} if SMOKE else \
        {"A": range(3100001, 3100241), "B": range(3100241, 3100481)}
CACHE = os.path.join(os.environ.get("TMPDIR", RUN), "d31-smoke.pt") if SMOKE else os.path.join(RUN, "sweep.pt")
SEED, N_RAND, N_BORROW, N_FAR = 31000001, 20, 8, 4
THETA, S1_BAR, W90_BAR, INERT = 0.10, 0.50, 10, 0.001            # D21's rules
P1_BAR, GAP_BAR, P_BAR = 0.25, 0.10, 0.01                       # the bars of the prereg
N_PERM, BLOCK = 10_000, 10
D21_DIR = os.path.join(LANE, "runs", "20261224-wave3-D21")
D02_TSV = os.path.join(LANE, "runs", "20261224-wave1-D02", "census.tsv")
LINE = [m.id[c] for c in "。~，？！\n "]
STOP, MOON, V87 = m.id["。"], m.id["月"], 0.5351
CLASSES = ["inert", "single", "few", "broad"]
OWN, RND, BOR = slice(0, 1), slice(1, 1 + N_RAND), slice(1 + N_RAND, 1 + N_RAND + N_BORROW)
F64 = torch.float64
t0 = time.time()

D21 = torch.load(os.path.join(D21_DIR, "sweep.pt"), weights_only=True)
D21P = torch.load(os.path.join(D21_DIR, "posthoc.pt"), weights_only=True)
MX = torch.stack([D21["main"]["reads"][l]["mx"] for l in (0, 1)])      # frozen maxima, seeds 101..340
LEN = torch.stack([SECOND[l].norm(dim=0) for l in (0, 1)])


def log(msg):
    print(f"[{time.time() - t0:7.1f}s] {msg}", file=sys.stderr, flush=True)


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def design_hash():
    text = open(os.path.join(RUN, "PREREG.md"), encoding="utf8").read().split("\n## Deviations")[0]
    return hashlib.sha256(text.encode()).hexdigest()


def fmt(i):
    return {"\n": "⏎", " ": "␣"}.get(V[int(i)], V[int(i)])


def hdr(s):
    print("\n" + "=" * 84 + f"\n{s}\n" + "=" * 84)


def stop(msg):
    print(f"FATAL: {msg}")
    raise SystemExit(1)


# ---------- the directions, fixed before any poem ----------
g_dir = torch.Generator().manual_seed(SEED)
RANDOM = torch.randn(2, WIDTH, N_RAND, WIDTH, generator=g_dir, dtype=F64)
RANDOM = RANDOM / RANDOM.norm(dim=-1, keepdim=True) * LEN[..., None, None]
SHIFT = torch.stack([torch.randperm(WIDTH - 1, generator=g_dir)[:N_BORROW] + 1 for _ in (0, 1)])


def directions(l, j):
    """[1 + 20 + 8, 128]: her own direction, the random stand-ins, the borrowed ones at her length."""
    lend = SECOND[l][:, (j + SHIFT[l]) % WIDTH].T
    return torch.cat([SECOND[l][:, j][None], RANDOM[l, j], lend / lend.norm(dim=1, keepdim=True) * LEN[l, j]])


# ---------- D02's read classes (its rule, ported) ----------
def read_classes(A, ch):
    N, n_c = len(A), torch.bincount(ch, minlength=VOC).to(F64)
    mx = A.max(0).values
    k = torch.zeros(VOC, WIDTH, dtype=F64).index_add_(0, ch, (A > THETA * mx).to(F64))
    s = torch.zeros(VOC, WIDTH, dtype=F64).index_add_(0, ch, A)
    ks, order = torch.sort(k, dim=0, descending=True, stable=True)
    k90 = (ks.cumsum(0) < 0.90 * k.sum(0) - 1e-9).sum(0) + 1
    rec = ks[0] / n_c[order[0]].clamp(min=1)
    mean_c = s / n_c.clamp(min=1)[:, None]
    ssw, sst = ((A - mean_c[ch]) ** 2).sum(0), ((A - A.mean(0)) ** 2).sum(0)
    eps2 = 1 - (ssw / (N - int((n_c > 0).sum()))) / (sst / (N - 1))
    pref = mean_c.masked_fill(n_c[:, None] < 5, -1.0).argmax(0)
    out = []
    for j in range(WIDTH):
        one, hit, enough = int(k90[j]) == 1, float(rec[j]) >= 0.90 - 1e-9, float(n_c[order[0, j]]) >= 5
        out.append("silent" if mx[j] <= 0 else "detector" if one and hit and enough and pref[j] == order[0, j] else
                   "undersampled" if one and hit and not enough else
                   "context" if eps2[j] < 0.50 or (one and not hit) else "multi" if int(k90[j]) <= 10 else "broad")
    return out


def d02_classes():
    rows = [r for r in csv.DictReader(open(D02_TSV, encoding="utf8"), delimiter="\t", quoting=csv.QUOTE_NONE)
            if r["corpus"] == "replication"]
    return [[r["class"] for r in rows if r["layer"] == str(l)] for l in (0, 1)]


READ = d02_classes()
BROAD = torch.tensor([[c == "broad" for c in READ[l]] for l in (0, 1)])
ALL = torch.ones(2, WIDTH, dtype=torch.bool)


# ---------- the sweep ----------
def own_moments(l, j, st, dirs):
    """Summed push over D21's own moments of (l, j), one row per direction. Small helper for the checks."""
    a = st[f"act{l}"][..., j]
    out, n = torch.zeros(len(dirs), VOC, dtype=F64), 0
    for p, t in K.by_poem(a > THETA * MX[l, j]):
        P = K.pushes(l, j, st, p, t, a[p, t], dirs)
        out += (P[1:] - P[:1]).sum(1)
        n += len(t)
    return out, n


def sweep(st, top_fresh, g):
    """One set of poems. Moments: 0 = D21's rule, 1 = the strongest quarter of those, 2 = maxima from the fresh poems."""
    N, D = len(st["ids"]), 1 + N_RAND + N_BORROW
    nb = -(-N // BLOCK)
    z = lambda *s, dtype=F64: torch.zeros(2, WIDTH, *s, dtype=dtype)
    r = dict(sum=z(D, VOC), sum_top=z(1 + N_RAND, VOC), sum_fresh=z(1 + N_RAND, VOC), n=z(3), block=z(nb, VOC),
             block_n=z(nb), off=z(VOC), far=z(1 + N_FAR, VOC), single=z(D), same=z(D), k=z(VOC))
    worst = 0.0
    for l in (0, 1):
        for j in range(WIDTH):
            a, dirs = st[f"act{l}"][..., j], directions(l, j)
            m0, m2 = a > THETA * MX[l, j], a > THETA * top_fresh[l, j]
            m1 = m0 & (a >= torch.quantile(a[m0], 0.75))
            first = torch.zeros(D, VOC, dtype=F64)
            for p, t in K.by_poem(m0 | m2):
                P = K.pushes(l, j, st, p, t, a[p, t], dirs)
                worst = max(worst, float((P[1] - st["P"][p, t]).abs().max()))
                d = P[1:] - P[:1]
                w = torch.stack([m0[p, t], m1[p, t], m2[p, t]]).to(F64)
                s = w[None] @ d                                        # [directions, moments, characters]
                r["sum"][l, j] += s[:, 0]
                r["sum_top"][l, j] += s[: 1 + N_RAND, 1]
                r["sum_fresh"][l, j] += s[: 1 + N_RAND, 2]
                r["block"][l, j, p // BLOCK] += s[0, 0]
                r["block_n"][l, j, p // BLOCK] += w[0].sum()
                r["n"][l, j] += w.sum(1)
                r["off"][l, j] += w[0] @ P[0]
                pos = d.clamp_(min=0)
                v, c = pos.max(-1)
                r["single"][l, j] += (v / pos.sum(-1).clamp(min=1e-30)) @ w[0]
                first.scatter_add_(1, c, w[0].expand(D, -1))
                r["k"][l, j].index_add_(0, st["ids"][p, t], w[0])
            r["same"][l, j] = first.amax(1)
            # random places: as many positions, the same strengths, shuffled
            n = int(m0.sum())
            spot = torch.randperm(m0.numel(), generator=g)[:n]
            where, how = torch.zeros(m0.numel(), dtype=torch.bool), torch.zeros(m0.numel(), dtype=F64)
            where[spot], how[spot] = True, a[m0][torch.randperm(n, generator=g)]
            where, how = where.view_as(a), how.view_as(a)
            for p, t in K.by_poem(where):
                P = K.pushes(l, j, st, p, t, how[p, t], dirs[: 1 + N_FAR])
                r["far"][l, j] += (P[1:] - P[:1]).sum(1)
            if j % 32 == 31:
                log(f"   layer {l}: {j + 1}/{WIDTH} neurons")
    r["worst"] = worst
    for k in ("sum_top", "sum_fresh", "block"):
        r[k] = r[k].to(torch.float32)
    return r


def moon_raw(x, ids):
    """Raw odds of 月 (temperature 1, as in D18) from final states changed at every position at once."""
    x = rms_norm(x)
    both = torch.cat([x @ U.T + W["bias"][:GEN_N], m._scores(x, "pointer", 2)], -1).softmax(-1)
    return both[..., MOON] + (both[..., VOC:] * (ids == MOON)[:, None, :]).sum(-1)


def moon_sweep(sts, neurons):
    """D18's A4: each layer-1 neuron silenced everywhere; summed odds of 月 per poem, intact and silenced."""
    base, out = [], []
    for st in sts:
        for a in range(0, len(st["ids"]), 48):
            ids, x, act = st["ids"][a:a + 48], st["post1"][a:a + 48], st["act1"][a:a + 48]
            base.append(moon_raw(x, ids).sum(1))
            out.append(torch.stack([moon_raw(x - act[..., n:n + 1] * SECOND[1][:, n], ids).sum(1) for n in neurons]))
    return torch.cat(base), torch.cat(out, 1)


def line_pos(ids):
    """Characters since the last break, the current one included; 0 = the current one is a break."""
    brk = torch.isin(ids, torch.tensor(LINE))
    at = torch.arange(ids.shape[1]).expand_as(ids)
    return at - torch.where(brk, at, torch.zeros_like(at)).cummax(1).values


def brute(ids1, l, j, strength, d):
    """Independent route: a plain forward on the text up to t; at the last position neuron (l, j)'s
    contribution is taken out and `strength` x direction d put in."""
    x, T = m.embed[ids1][None], len(ids1)
    for k in (0, 1):
        h, add = rms_norm(x), 0
        for i in (0, 1):
            n = f"layers.{k}.heads.{i}"
            add = add + m._scores(h, n, i).softmax(-1) @ (h @ W[n + ".v"].T) @ W[n + ".o"].T
        x = x + add
        act = (rms_norm(x) @ W[f"layers.{k}.first"].T).relu()
        x = x + act @ W[f"layers.{k}.second"].T
        if k == l:
            x[0, -1] += strength * d - act[0, -1, j] * SECOND[l][:, j]
    x = rms_norm(x)
    both = torch.cat([x @ U.T + W["bias"][:T], m._scores(x, "pointer", 2)], -1).softmax(-1)[0, -1]
    lp = both[:VOC].clone().index_add_(0, ids1, both[VOC:]).log() / TEMP
    lp[STAR] = -torch.inf
    return lp.softmax(-1)


# ---------- checks ----------
def check_old(g):
    """D21's receipts and my code on D21's own poems (seeds 101..340)."""
    pick = [(0, j) for j in (0, 23, 40, 56, 62, 99, 111, 126)] + [(1, j) for j in (4, 41, 43, 51, 57, 87, 99, 117)]
    ids = K.write(range(101, 125) if SMOKE else range(101, 341))
    log("D21's poems written")
    st = K.states(ids)
    if not SMOKE:
        got = [read_classes(st[f"act{l}"].reshape(-1, WIDTH), st["ids"].reshape(-1)) for l in (0, 1)]
        same = sum(a == b for l in (0, 1) for a, b in zip(got[l], READ[l]))
        print(f"D02's rule, my port, on its 240 poems: same read class for {same}/256; "
              f"{int(BROAD.sum())} broad readers ({int(BROAD[0].sum())} in layer 0, {int(BROAD[1].sum())} in layer 1)")
        mx = max(float((st[f"act{l}"].amax((0, 1)) - MX[l]).abs().max()) for l in (0, 1))
        old, e_own, e_rnd = torch.Generator().manual_seed(20261226), 0.0, 0.0
        for l in (0, 1):
            for j in range(WIDTH):
                r = torch.randn(4, WIDTH, generator=old, dtype=F64)
                if (l, j) not in pick:
                    continue
                r = r / r.norm(dim=1, keepdim=True) * LEN[l, j]
                s, n = own_moments(l, j, st, torch.cat([SECOND[l][:, j][None], r]))
                if n != int(D21["main"]["sweep"]["nat_n"][l, j]):
                    stop(f"L{l} n{j}: {n} own moments, D21 has another number")
                e_own = max(e_own, float((s[0] / n - D21["main"]["sweep"]["nat_d"][l, j]).abs().max()))
                e_rnd = max(e_rnd, float((s[1:] / n - D21P["d"][l, j]).abs().max()))
        print(f"my kernel against D21's stored own-moments sweep, 16 neurons on its 240 poems: largest difference "
              f"{e_own:.1e} for her own directions, {e_rnd:.1e} for D21's 4 stand-ins; maxima differ by {mx:.1e}")
        b, s = moon_sweep([st], [41])
        rel = 100 * float(s.sum() / b.sum() - 1)
        print(f"D18's n41 on seeds 101..340: silenced, the average chance of 月 changes by {rel:+.2f}% (D18: -3.11%)")
        if same != 256 or max(e_own, e_rnd, mx) >= 1e-12 or f"{rel:+.2f}" != "-3.11":
            stop("a check on D21's poems failed")
    return {m.decode(x.tolist()) for x in ids}


def check_new(sts, g):
    worst = {}
    for kind in ("off", "random", "borrowed", "random place"):
        for _ in range(24):
            r = lambda n: int(torch.randint(n, (1,), generator=g))
            st, l, j = sts[r(2)], r(2), r(WIDTH)
            a = st[f"act{l}"][..., j]
            spots = torch.nonzero(a > THETA * MX[l, j]) if kind != "random place" else \
                torch.nonzero(torch.ones_like(a, dtype=torch.bool))
            if len(spots) == 0:
                continue
            p, t = spots[r(len(spots))].tolist()
            row = {"off": 0, "random": 2 + r(N_RAND), "borrowed": 2 + N_RAND + r(N_BORROW), "random place": 1}[kind]
            power = float(a[p, t]) if kind != "random place" else float(0.7 * MX[l, j])
            dirs = directions(l, j)
            mine = K.pushes(l, j, st, p, torch.tensor([t]), torch.tensor([power], dtype=F64), dirs)[row, 0]
            slow = brute(st["ids"][p, : t + 1], l, j, power if row else 0.0, dirs[max(row, 1) - 1])
            worst[kind] = max(worst.get(kind, 0.0), float((mine - slow).abs().max()))
    print("my kernel against a plain forward with one change at the last character, 24 random cases each, largest "
          "difference: " + ", ".join(f"{k} {v:.1e}" for k, v in worst.items()))
    if max(worst.values()) >= 1e-9:
        stop("kernel and plain forward differ")


def compute():
    g = torch.Generator().manual_seed(SEED + 1)
    old = check_old(g)
    log("checks on old poems done")
    ids = {s: K.write(SEEDS[s]) for s in "AB"}
    texts = [m.decode(x.tolist()) for s in "AB" for x in ids[s]]
    print(f"fresh poems: set A seeds {SEEDS['A'][0]}..{SEEDS['A'][-1]}, set B {SEEDS['B'][0]}..{SEEDS['B'][-1]}; "
          f"{len(texts)} poems, {len(texts) * GEN_N} positions; {len(set(texts))} different, "
          f"{len(set(texts) & old)} of them among D21's 240")
    if len(set(texts)) != len(texts) or set(texts) & old:
        stop("a fresh poem is not fresh")
    log("fresh poems written")
    st = {s: K.states(ids[s]) for s in "AB"}
    check_new([st["A"], st["B"]], g)
    top = torch.stack([torch.maximum(*(st[s][f"act{l}"].amax((0, 1)) for s in "AB")) for l in (0, 1)])
    out = dict(ids=ids, top=top, set={})
    for s in "AB":
        t = time.time()
        out["set"][s] = sweep(st[s], top, g)
        out["set"][s]["seconds"] = time.time() - t
        log(f"set {s} swept")
        w = out["set"][s]["worst"]
        print(f"set {s}: at all own moments of all 256 neurons, the neuron put back at its own strength gives the "
              f"untouched model to {w:.1e}")
        if w >= 1e-9:
            stop("own direction at own strength is not the untouched model")
    out["reread"] = [read_classes(torch.cat([st[s][f"act{l}"].reshape(-1, WIDTH) for s in "AB"]),
                                  torch.cat([st[s]["ids"].reshape(-1) for s in "AB"])) for l in (0, 1)]
    out["moon"] = moon_sweep([st["A"], st["B"]], range(WIDTH))
    log("月 sweep done")
    # n87: fired everywhere at D21's strength, and position by position in the line
    s87, clamp, parts = SECOND[1][:, 87][None], torch.zeros(VOC, dtype=F64), []
    for s in "AB":
        a = st[s]["act1"][..., 87]
        gone = st[s]["P"][..., STOP].clone()
        for p in range(len(a)):
            t = torch.arange(GEN_N)
            P = K.pushes(1, 87, st[s], p, t, torch.full((GEN_N,), V87, dtype=F64), s87)
            clamp += (P[1] - P[0]).sum(0)
            gone[p] = P[0][:, STOP]
        parts.append(torch.stack([line_pos(st[s]["ids"]).to(F64), a, st[s]["P"][..., STOP], gone]).reshape(4, -1))
    out["n87"] = dict(clamp=clamp / len(texts) / GEN_N, by=torch.cat(parts, 1))
    return out


# ---------- reporting ----------
def pct(a, b):
    return f"{int(a)}/{int(b)} ({100.0 * float(a) / max(float(b), 1):.1f}%)"


def shares(D):
    pos = D.clamp(min=0)
    M = pos.sum(-1)
    v, o = torch.sort(pos, dim=-1, descending=True, stable=True)
    sh = v / M.clamp(min=1e-30)[..., None]
    return dict(M=M, S1=sh[..., 0], W90=(sh.cumsum(-1) < 0.90 - 1e-12).sum(-1) + 1, order=o, sh=sh)


def classes(p, s1=S1_BAR, w90=W90_BAR):
    c = torch.full(p["M"].shape, 3)
    c[p["W90"] <= w90] = 2
    c[p["S1"] >= s1] = 1
    c[p["M"] < INERT] = 0
    return c


def narrow(D, s1=S1_BAR, w90=W90_BAR):
    c = classes(shares(D), s1, w90)
    return (c == 1) | (c == 2)


def on_word(D):
    """Narrow, and the top character is not punctuation or line structure."""
    return narrow(D) & ~torch.isin(D.argmax(-1), torch.tensor(LINE))


def test(I, g):
    """I [neurons, 1 + stand-ins] of 0/1: D21's within-neuron permutation test and neuron bootstrap."""
    I = I.to(F64)
    n, k = I.shape
    hers, rest = float(I[:, 0].mean()), float(I[:, 1:].mean())
    perm = I.T[torch.randint(0, k, (N_PERM, n), generator=g), torch.arange(n)].mean(1)
    diff = I[:, 0] - I[:, 1:].mean(1)
    boot = diff[torch.randint(0, n, (N_PERM, n), generator=g)].mean(1)
    return dict(n=n, k=int(I[:, 0].sum()), hers=hers, rest=rest, p=(1 + int((perm >= hers - 1e-12).sum())) / (1 + N_PERM),
                lo=float(boot.quantile(0.025)), hi=float(boot.quantile(0.975)))


def show(t, name="stand-ins"):
    return (f"hers {pct(t['k'], t['n'])}, {name} {100 * t['rest']:.1f}%, difference {100 * (t['hers'] - t['rest']):+.1f} "
            f"points [{100 * t['lo']:+.1f}, {100 * t['hi']:+.1f}], p = {t['p']:.4f}")


def tops(D, k=4):
    p = shares(D)
    return " ".join(f"{fmt(p['order'][i])} {100 * float(p['sh'][i]):.0f}%" for i in range(k) if float(p["sh"][i]) > 0)


def report(data):
    g = torch.Generator().manual_seed(SEED + 2)
    S = data["set"]
    pool = {k: S["A"][k] + S["B"][k] for k in S["A"] if k not in ("seconds", "worst", "block", "block_n")}
    group = {"A": S["A"], "B": S["B"], "pooled": pool}
    mean = {s: r["sum"] / r["n"][..., 0][..., None, None] for s, r in group.items()}
    npoems = {"A": len(data["ids"]["A"]), "B": len(data["ids"]["B"])}
    npoems["pooled"] = npoems["A"] + npoems["B"]
    B = BROAD
    print(f"sweep time: set A {S['A']['seconds']:.0f} s, set B {S['B']['seconds']:.0f} s")
    print("definitions: own moments = positions where a neuron is above 0.10 x its maximum on seeds 101..340; push = her odds\n"
          "for the next character with the neuron as it is, minus with it off there, averaged over its own moments; narrow =\n"
          "one character gets at least 50% of the added probability (single) or 10 characters or fewer get 90% of it (few);\n"
          "stand-ins = 20 random directions per neuron, its length, its moments, its strengths.")
    print("own moments per 240 poems, median neuron: "
          f"{float(pool['n'][..., 0].median()) * 240 / npoems['pooled']:.0f} of 19200 positions")

    hdr("BASELINE — D21's stored census, read again")
    d_old, r_old = D21["main"]["sweep"]["nat_d"], D21P["d"]
    n_old = narrow(d_old)
    print(f"D21, 240 poems: narrow in their own moments, 187 broad readers: {show(test(torch.cat([n_old[B][:, None], narrow(r_old)[B]], 1), g))}")
    small = [r for r in csv.DictReader(open(os.path.join(D21_DIR, 'write_census.tsv'), encoding='utf8'), delimiter='\t',
                                       quoting=csv.QUOTE_NONE) if r["corpus"] == "small"]
    sb = torch.tensor([r["read_class_D02"] == "broad" for r in small])
    sn = narrow(D21["small"]["sweep"]["nat_d"]).reshape(-1)
    print(f"D21, D02's 24 poems: {pct(sn[sb].sum(), sb.sum())}")
    if (int(n_old[B].sum()), int(sn[sb].sum())) != (60, 57):
        stop("D21's numbers do not come back")

    hdr("VERDICT (P1, P2 and the rule from PREREG.md; 187 broad readers)")
    ok = {}
    for s in ("A", "B", "pooled"):
        I = narrow(mean[s])
        t = test(torch.cat([I[..., OWN], I[..., RND]], -1)[B], g)
        p1, p2 = t["hers"] >= P1_BAR - 1e-12, t["p"] < P_BAR and t["lo"] > GAP_BAR
        ok[s] = (p1, p2)
        name = f"set {s}" if s != "pooled" else "pooled"
        print(f"{name}, {npoems[s]} poems: {show(t)}")
        print(f"   P1 at least 25%? {p1}; P2 p < 0.01 and the whole interval above +10 points? {p2}")
    v = "SUPPORTED" if all(ok["A"]) and all(ok["B"]) else "PARTIALLY SUPPORTED" if any(ok["pooled"]) else "REFUTED"
    print(f"FINAL VERDICT: {v}")
    I = narrow(mean["pooled"])
    share = float(I[..., 0][B].double().mean())
    print(f"my guess for the pooled share, 28% to 36%: {100 * share:.1f}% -> {0.28 <= share <= 0.36}")
    for l in (0, 1):
        k = B.clone()
        k[1 - l] = False
        print(f"   layer {l}: {show(test(torch.cat([I[..., OWN], I[..., RND]], -1)[k], g))}")
    print(f"   all 256 neurons: {show(test(torch.cat([I[..., OWN], I[..., RND]], -1)[ALL], g))}")

    hdr("SECONDARY A — own direction, borrowed direction, random direction; own moments, random places (pooled)")
    far = narrow(pool["far"] / pool["n"][..., 0][..., None, None])
    word, wfar = on_word(mean["pooled"]), on_word(pool["far"] / pool["n"][..., 0][..., None, None])
    f = lambda x: f"{100 * float(x.double().mean()):.1f}%"
    print("share narrow, 187 broad readers                own moments   random places   (narrow on a character that is not punctuation)")
    print(f"   its own direction                              {f(I[..., 0][B]):>6s}        {f(far[..., 0][B]):>6s}          {f(word[..., 0][B]):>6s}   {f(wfar[..., 0][B]):>6s}")
    print(f"   another neuron's direction                     {f(I[..., BOR][B]):>6s}             -          {f(word[..., BOR][B]):>6s}        -")
    print(f"   a random direction                             {f(I[..., RND][B]):>6s}        {f(far[..., 1:][B]):>6s}          {f(word[..., RND][B]):>6s}   {f(wfar[..., 1:][B]):>6s}")
    t = test(torch.cat([I[..., OWN], I[..., BOR]], -1)[B], g)
    fit = "fits its places" if t["p"] < P_BAR and t["hers"] - t["rest"] >= GAP_BAR else "a small fit" if t["p"] < P_BAR else "no fit"
    print(f"own against borrowed: {show(t, 'borrowed')} -> {fit}")
    print("   the 8 borrowed assignments one by one: " + ", ".join(f"{100 * float(x):.1f}%" for x in I[..., BOR][B].double().mean(0)))
    print(f"borrowed against random: borrowed {f(I[..., BOR][B])}, random {f(I[..., RND][B])}; per neuron, bootstrap over neurons: "
          + interval(I[..., BOR].double().mean(-1)[B] - I[..., RND].double().mean(-1)[B], g))
    lost = I[..., 0][B].double() - far[..., 0][B].double()
    print(f"own direction, own moments minus random places: {interval(lost, g)} -> places matter: {float(lost.mean()) >= GAP_BAR}")
    t = test(torch.cat([word[..., OWN], word[..., BOR]], -1)[B], g)
    print(f"narrow on a character that is not punctuation, own against borrowed: {show(t, 'borrowed')}")
    stops = I & ~word
    t = test(torch.cat([stops[..., OWN], stops[..., BOR]], -1)[B], g)
    print(f"narrow on punctuation or line structure, own against borrowed: {show(t, 'borrowed')}; random {f(stops[..., RND][B])}")
    M_ = shares(mean["pooled"])["M"]
    md = lambda x: float(x.reshape(-1).median())
    print(f"probability a push adds, median: own {md(M_[..., OWN][B]):.4f}, borrowed {md(M_[..., BOR][B]):.4f}, random {md(M_[..., RND][B]):.4f}")

    hdr("SECONDARY B — n41 and n87 of layer 1 (pooled)")
    base, off = data["moon"]
    rel = off.sum(1) / base.sum() - 1
    b = torch.randint(0, len(base), (2000, len(base)), generator=g)
    r41 = off[41][b].sum(1) / base[b].sum(1) - 1
    o = rel.abs().argsort(descending=True).tolist()
    print(f"n41 silenced everywhere: the average chance of 月 goes from {100 * float(base.sum()) / (len(base) * GEN_N):.4f}% to "
          f"{100 * float(off[41].sum()) / (len(base) * GEN_N):.4f}%, {100 * float(rel[41]):+.2f}% of its value "
          f"[{100 * float(r41.quantile(0.025)):+.2f}%, {100 * float(r41.quantile(0.975)):+.2f}%]")
    print("   the layer-1 neurons that move 月 most: " + ", ".join(f"n{n} {100 * float(rel[n]):+.2f}%" for n in o[:6]))
    print(f"   (1) falls by 2.5% to 4.5% and no other moves it more? {0.025 <= -float(rel[41]) <= 0.045 and o[0] == 41}")
    P, Pc = shares(mean["pooled"]), classes(shares(mean["pooled"]))

    def card(l, j, s="pooled"):
        q, c = shares(mean[s][l, j, 0]), classes(shares(mean[s][l, j]))
        k = group[s]["k"][l, j]
        rd = " ".join(f"{fmt(i)} {100 * float(k[i] / k.sum()):.0f}%" for i in k.argsort(descending=True)[:4])
        return (f"L{l} n{j} [{READ[l][j]} reader; fires on {rd}], {int(group[s]['n'][l, j, 0])} own moments: "
                f"{CLASSES[int(c[0])]}, S1 {float(q['S1']):.2f}, W90 {int(q['W90'])}, M {float(q['M']):.4f}; pushes "
                f"{tops(mean[s][l, j, 0], 6)}; takes from {tops(-mean[s][l, j, 0], 4)}; narrow stand-ins "
                f"{int(I_of(mean[s])[l, j, RND].sum())}/{N_RAND}, narrow borrowed {int(I_of(mean[s])[l, j, BOR].sum())}/{N_BORROW}")

    I_of = lambda D: narrow(D)
    for s in ("pooled", "A", "B"):
        print(f"{s}: {card(1, 41, s)}")
    t3 = {fmt(c) for c in P["order"][1, 41, 0, :3]}
    print(f"   (2) broad, and 月 年 歲 are its top three? {int(Pc[1, 41, 0]) == 3 and t3 == {'月', '年', '歲'}}")
    add = pool["sum"][..., 0, MOON] * 240 / npoems["pooled"]
    o = add.reshape(-1).argsort(descending=True).tolist()
    print("   月 added in own moments, summed, expected characters per 240 poems: " +
          ", ".join(f"L{i // WIDTH} n{i % WIDTH} {float(add.reshape(-1)[i]):.1f}" for i in o[:6]))
    first1 = int(add[1].argmax())
    print(f"   (3) n41 first in layer 1, and L0 n40 ahead of it? {first1 == 41 and float(add[0, 40]) > float(add[1, 41])}")
    dm = mean["pooled"][1, 41, :, MOON]
    print(f"   odds of 月 in n41's own moments: {100 * float(pool['off'][1, 41, MOON] / pool['n'][1, 41, 0]):.2f}% without it, "
          f"{100 * float(dm[0]):+.2f} points with it; its 20 stand-ins {100 * float(dm[RND].min()):+.2f} to {100 * float(dm[RND].max()):+.2f}")
    c87 = shares(data["n87"]["clamp"])
    print(f"n87 fired at every position at {V87}: {CLASSES[int(classes(c87))]}, W90 {int(c87['W90'])}, M {float(c87['M']):.4f}; pushes "
          f"{tops(data['n87']['clamp'], 6)}; takes from {tops(-data['n87']['clamp'], 3)}; 。 {100 * float(c87['S1']):.1f}% of the push")
    c87s = float(c87["S1"])
    print(f"   (1) 。 first with at least 50%? {int(c87['order'][0]) == STOP and c87s >= 0.5}; my range 60% to 66%? {0.60 <= c87s <= 0.66}")
    for s in ("pooled", "A", "B"):
        print(f"{s}: {card(1, 87, s)}")
    print(f"   (2) single on 。? {int(Pc[1, 87, 0]) == 1 and int(P['order'][1, 87, 0, 0]) == STOP}; 。 gets {100 * float(P['S1'][1, 87, 0]):.1f}%")
    k, a, yes, no = data["n87"]["by"]
    own = a > THETA * MX[1, 87]
    gain = (yes - no)
    print("   by characters since the last break, the current one included (0 = the current one is a break):")
    print("   characters   positions   n87 mean   share of its own moments   odds of 。 without   with    share of the 。 it adds")
    for name, sel in [(str(x), k == x) for x in range(6)] + [("6 or more", k >= 6)]:
        print(f"   {name:>9s}   {int(sel.sum()):9d}   {float(a[sel].mean()):8.3f}   {100 * float((own & sel).sum() / own.sum()):23.1f}%   "
              f"{100 * float(no[sel].mean()):16.2f}%  {100 * float(yes[sel].mean()):6.2f}%   {100 * float(gain[own & sel].sum() / gain[own].sum()):21.1f}%")
    two = own & ((k == 1) | (k == 2))
    print(f"   (3) share of the added 。 on the first two characters of a line: {100 * float(gain[two].sum() / gain[own].sum()):.1f}% "
          f"-> at least half? {bool(gain[two].sum() >= 0.5 * gain[own].sum())}; the first two characters hold "
          f"{100 * float(two.sum() / own.sum()):.1f}% of its own moments")

    hdr("SECONDARY C — the same neurons again? (pooled against D21's 240 poems)")
    nn = I[..., 0]
    print(f"same narrow-or-not: {pct((nn == n_old).sum(), 256)} -> at least 90%? {int((nn == n_old).sum()) >= 0.9 * 256}")
    again = int((nn & n_old & B).sum())
    print(f"D21's narrow broad readers that are narrow again: {pct(again, 60)} -> at least 48? {again >= 48}")
    ls = lambda k_: " ".join(f"L{l} n{j}" for l, j in torch.nonzero(k_).tolist()) or "none"
    print(f"   gone: {ls(n_old & ~nn & B)}\n   new: {ls(nn & ~n_old & B)}")
    print(f"set A against set B: same narrow-or-not {pct((narrow(mean['A'])[..., 0] == narrow(mean['B'])[..., 0]).sum(), 256)}")
    both = nn & n_old
    print(f"same first character, neurons narrow both times: {pct((mean['pooled'][..., 0, :].argmax(-1) == d_old.argmax(-1))[both].sum(), both.sum())}")
    for j, w in ((99, "字"), (117, "見"), (51, "見"), (57, "裏")):
        print(f"   word finisher {card(1, j)} -> narrow on {w} again? {bool(word[1, j, 0]) and fmt(P['order'][1, j, 0, 0]) == w}")
    t = test(torch.cat([word[..., OWN], word[..., RND]], -1)[ALL], g)
    print(f"narrow on a character that is not punctuation, all 256: {show(t)} -> at least 5 points, p < 0.01? "
          f"{t['hers'] - t['rest'] >= 0.05 and t['p'] < P_BAR}")
    beat = (P["S1"][..., OWN] > P["S1"][..., RND]).all(-1)
    print(f"S1 above all 20 stand-ins: {pct(beat[B].sum(), B.sum())} of the broad readers (luck: {100 / (N_RAND + 1):.1f}%); "
          f"{int((beat & nn & B).sum())} of the {int((nn & B).sum())} narrow ones")
    top = Counter(fmt(c) for c in P["order"][..., 0, 0][nn & B].tolist())
    print(f"what the {int((nn & B).sum())} narrow broad readers push first: " + " ".join(f"{c} {n}" for c, n in top.most_common()))

    hdr("SECONDARY D — robustness and mechanism (pooled, 187 broad readers)")
    line = lambda D, k_=B, **kw: show(test(narrow(D, **kw)[k_], g))
    n = pool["n"]
    print(f"D1 maxima from the fresh poems: {line(pool['sum_fresh'].double() / n[..., 2][..., None, None])}")
    fresh_b = torch.tensor([[c == "broad" for c in data["reread"][l]] for l in (0, 1)])
    print(f"D2 broad readers re-derived on the fresh poems ({int(fresh_b.sum())}, {int((fresh_b & B).sum())} of them D02's): "
          f"{line(mean['pooled'][..., : 1 + N_RAND, :], fresh_b)}")
    print(f"D3 only the strongest quarter of its own moments: {line(pool['sum_top'].double() / n[..., 1][..., None, None])}")
    for s1 in (0.33, 0.50, 0.67):
        for w in (5, 10, 20):
            print(f"D4 S1 bar {s1:.2f}, W90 bar {w:2d}: {line(mean['pooled'][..., : 1 + N_RAND, :], s1=s1, w90=w)}")
    blk = torch.cat([S["A"]["block"], S["B"]["block"]], 2).double()[B]              # [187, blocks, characters]
    bn = torch.cat([S["A"]["block_n"], S["B"]["block_n"]], 2)[B]
    held, sh = torch.zeros(int(B.sum()), dtype=F64), []
    for _ in range(40):
        w = torch.nn.functional.one_hot(torch.randint(0, blk.shape[1], (50, blk.shape[1]), generator=g), blk.shape[1]).sum(1).to(F64)
        D = torch.einsum("rb,nbc->rnc", w, blk) / (w @ bn.T).clamp(min=1)[..., None]
        k_ = narrow(D)
        held += k_.double().sum(0)
        sh.append(k_.double().mean(1))
    sh, held = torch.cat(sh), held / 2000
    print(f"D5 luck of the poems: {blk.shape[1]} blocks of {BLOCK} poems, 2000 resamples, her share {100 * float(sh.quantile(0.025)):.1f}% to "
          f"{100 * float(sh.quantile(0.975)):.1f}%; narrow in at least 95% of resamples {int((held >= 0.95).sum())}, "
          f"in 5% to 95% {int(((held > 0.05) & (held < 0.95)).sum())}, in at most 5% {int((held <= 0.05).sum())}")
    one, same = pool["single"] / n[..., 0][..., None], pool["same"] / n[..., 0][..., None]
    q = lambda x, s: 100 * float(x[..., s][B].mean())
    print(f"D6 share of a single push that goes to its top character, average: hers {q(one, OWN):.1f}%, borrowed {q(one, BOR):.1f}%, "
          f"random {q(one, RND):.1f}% -> hers and random within 3 points? {abs(q(one, OWN) - q(one, RND)) <= 3}")
    s1 = P["S1"]
    print(f"   after averaging over the own moments (S1): hers {q(s1, OWN):.1f}%, borrowed {q(s1, BOR):.1f}%, random {q(s1, RND):.1f}%")
    print(f"   moments that share the direction's most usual top character (each set on its own): hers {q(same, OWN):.1f}%, "
          f"borrowed {q(same, BOR):.1f}%, random {q(same, RND):.1f}%")

    hdr("ALL NARROW BROAD READERS (pooled; * = not narrow in D21)")
    for l, j in torch.nonzero(nn & B).tolist():
        kk = pool["k"][l, j]
        rd = " ".join(f"{fmt(i)} {100 * float(kk[i] / kk.sum()):.0f}%" for i in kk.argsort(descending=True)[:3])
        print(f"   L{l} n{j:<3d}{' ' if bool(n_old[l, j]) else '*'} fires on {rd} -> {CLASSES[int(Pc[l, j, 0])]} {tops(mean['pooled'][l, j, 0])}; "
              f"narrow stand-ins {int(I[l, j, RND].sum())}/20, borrowed {int(I[l, j, BOR].sum())}/8")
    if not SMOKE:
        with open(os.path.join(RUN, "poems.tsv"), "w", encoding="utf8") as fh:
            for s in "AB":
                fh.writelines(f"{s}\t{seed}\t{''.join(fmt(i) for i in row)}\n" for seed, row in zip(SEEDS[s], data["ids"][s].tolist()))
        with open(os.path.join(RUN, "own_census.tsv"), "w", encoding="utf8") as fh:
            fh.write("layer\tneuron\tread_class_D02\town_moments\town_class\ttop_char\tS1\tW90\tM\tpushes\ttakes_from\tfires_on\t"
                     "standins_narrow_of_20\tS1_rank_among_21\tborrowed_narrow_of_8\trandom_places_class\tclass_set_A\tclass_set_B\tclass_D21\n")
            fc, co, ca, cb = (classes(shares(x)) for x in (pool["far"] / n[..., 0][..., None, None], d_old, mean["A"], mean["B"]))
            for l, j in torch.nonzero(ALL).tolist():
                kk = pool["k"][l, j]
                rd = " ".join(f"{fmt(i)} {100 * float(kk[i] / kk.sum()):.0f}%" for i in kk.argsort(descending=True)[:4])
                fh.write("\t".join(map(str, [
                    l, j, READ[l][j], int(n[l, j, 0]), CLASSES[int(Pc[l, j, 0])], fmt(P["order"][l, j, 0, 0]),
                    f"{float(P['S1'][l, j, 0]):.4f}", int(P["W90"][l, j, 0]), f"{float(P['M'][l, j, 0]):.5f}",
                    tops(mean["pooled"][l, j, 0], 6), tops(-mean["pooled"][l, j, 0], 4), rd, int(I[l, j, RND].sum()),
                    1 + int((P["S1"][l, j, RND] > P["S1"][l, j, 0]).sum()), int(I[l, j, BOR].sum()), CLASSES[int(fc[l, j, 0])],
                    CLASSES[int(ca[l, j, 0])], CLASSES[int(cb[l, j, 0])], CLASSES[int(co[l, j])]])) + "\n")
        print("wrote own_census.tsv (256 neurons)")

    # ---------- added after the first full run (PREREG.md, Deviations); reads the same sweep, touches nothing above ----------
    hdr("POST-HOC — readings added after the first full run (pooled)")
    g2 = torch.Generator().manual_seed(SEED + 3)
    q3 = lambda x, k_=B: 100 * float(x[k_].double().mean())
    own_, bor_, rnd_ = q3(I[..., OWN]), q3(I[..., BOR]), q3(I[..., RND])
    print(f"1. the gap to random directions, {own_ - rnd_:+.1f} points: {bor_ - rnd_:+.1f} come with her directions in general, {own_ - bor_:+.1f} with "
          f"the neuron's own ({q3(word[..., OWN]) - q3(word[..., BOR]):+.1f} on words, {q3(stops[..., OWN]) - q3(stops[..., BOR]):+.1f} on punctuation)")
    print(f"   on words her own directions are narrow {q3(word[..., OWN]) / q3(word[..., BOR]):.1f} times as often as borrowed ones, on punctuation "
          f"{q3(stops[..., OWN]) / q3(stops[..., BOR]):.1f} times")
    print(f"   of the borrowed pushes that are narrow, {100 * float(stops[..., BOR][B].sum() / I[..., BOR][B].sum()):.0f}% are narrow on punctuation; "
          f"of her own, {100 * float(stops[..., OWN][B].sum() / I[..., OWN][B].sum()):.0f}%")
    print(f"   all 256 neurons, own against borrowed: {show(test(torch.cat([I[..., OWN], I[..., BOR]], -1)[ALL], g2), 'borrowed')}")
    who = {}
    for l, j in torch.nonzero(word[..., 0] & B).tolist():
        who.setdefault(fmt(P["order"][l, j, 0, 0]), []).append(f"L{l} n{j}")
    print("2. the broad readers that settle on a word, by character: " + "; ".join(f"{c} {len(x)} ({', '.join(x)})" for c, x in
                                                                          sorted(who.items(), key=lambda y: -len(y[1]))))
    print("3. narrow in 5% to 95% of the 2000 resamples of D5: " + ", ".join(
        f"L{l} n{j} {100 * float(h):.0f}%" for (l, j), h in zip(torch.nonzero(B).tolist(), held) if 0.05 < float(h) < 0.95))
    trio = mean["pooled"][1, 41][:, [m.id[c] for c in "月年歲"]]
    print(f"4. n41 in its own moments: its push on 月 ranks {1 + int((dm[RND] > dm[0]).sum())} among it and its 20 stand-ins; 月 年 歲 together "
          f"{100 * float(trio[0].sum()):+.2f} points, its stand-ins {100 * float(trio[RND].sum(1).min()):+.2f} to {100 * float(trio[RND].sum(1).max()):+.2f}")
    wrote = sum(int((data["ids"][s][:, 1:] == MOON).sum()) for s in "AB") * 240 / npoems["pooled"]
    print(f"   for scale: she writes {wrote:.0f} 月 per 240 poems; D18 had -3.52% for n41 silenced on its 1,000 poems, here {100 * float(rel[41]):+.2f}%")
    for x in (1, 2):
        y0, y1 = float(no[k == x].mean()), float(yes[k == x].mean())
        print(f"5. n87, {x} character{'s' if x > 1 else ''} into a line: odds of 。 {100 * y0:.2f}% without it, {100 * y1:.2f}% with it, "
              f"{100 * (y1 - y0):+.2f} points, a factor of {y1 / y0:.2f}")
    pn, wn = stops[..., 0] & B, word[..., 0] & B
    print(f"6. in the own moments of the {int(pn.sum())} that settle on punctuation, borrowed directions do the same {q3(stops[..., BOR], pn):.0f}% of the time, "
          f"random ones {q3(stops[..., RND], pn):.0f}%; in those of the {int(wn.sum())} that settle on a word, borrowed directions settle on one "
          f"{q3(word[..., BOR], wn):.0f}% of the time, random ones {q3(word[..., RND], wn):.0f}%")
    half = P["S1"] >= S1_BAR
    print(f"   settings, for the record: prompt `{K.PROMPT}`, {GEN_N} characters, temperature {TEMP}, stock generate()")
    print(f"7. one character gets at least half of the push, and it is a word: own {pct((half & word)[..., 0][B].sum(), B.sum())}, borrowed "
          f"{q3((half & word)[..., BOR]):.1f}%, random {q3((half & word)[..., RND]):.1f}%; it is punctuation: own {pct((half & stops)[..., 0][B].sum(), B.sum())}, "
          f"borrowed {q3((half & stops)[..., BOR]):.1f}%, random {q3((half & stops)[..., RND]):.1f}%")
    print(f"   the {int((half & word)[..., 0][B].sum())}: " + ", ".join(
        f"L{l} n{j} {fmt(P['order'][l, j, 0, 0])} {100 * float(P['S1'][l, j, 0]):.0f}%" for l, j in torch.nonzero((half & word)[..., 0] & B).tolist())
        + "; own against borrowed: " + show(test(torch.cat([(half & word)[..., OWN], (half & word)[..., BOR]], -1)[B], g2), "borrowed"))


def interval(x, g):
    b = x[torch.randint(0, len(x), (N_PERM, len(x)), generator=g)].mean(1)
    return f"{100 * float(x.mean()):+.1f} points [{100 * float(b.quantile(0.025)):+.1f}, {100 * float(b.quantile(0.975)):+.1f}]"


if __name__ == "__main__":
    hdr("SETUP AND CHECKS")
    weights = os.path.join(WDIR, "model.safetensors")
    h0, design = sha(weights), design_hash()
    print(f"weights sha256 at start: {h0}")
    print(f"PREREG.md above its Deviations line, sha256: {design}")
    if os.path.exists(CACHE) and not SMOKE:
        data = torch.load(CACHE, weights_only=True)
        if data["weights"] != h0 or data["design"] != design:
            stop("sweep.pt belongs to other weights or to another design")
        print("sweep loaded from sweep.pt; its checks, printed when it was computed:")
        print(data["checks"], end="")
    else:
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                data = compute()
        finally:
            print(buf.getvalue(), end="")
        data.update(weights=h0, design=design, checks=buf.getvalue())
        torch.save(data, CACHE)
        log("sweep saved")
    report(data)
    h1 = sha(weights)
    print(f"\nweights sha256 at end:   {h1}")
    print(f"weights unchanged: {h1 == h0}")
    log("done")
