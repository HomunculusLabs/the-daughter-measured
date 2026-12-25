"""D21 — neuron census by output (wave-3 run 20261224-wave3-D21).

Preregistered in PREREG.md (same folder). Results go to stdout (tee'd to output.txt), progress to
stderr, the per-neuron table to write_census.tsv. The heavy sweep is cached in sweep.pt, so the report
can be re-run without repeating it.
"""
import csv
import hashlib
import os
import sys
import time
from collections import Counter

RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN))
sys.path.insert(0, LANE)
from tools.common import WDIR, load, poem  # noqa: E402  (also puts daughter.py on sys.path)
from daughter import rms_norm  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

torch.set_grad_enabled(False)

# ---------- preregistered constants ----------
TEMP, GEN_N, PROMPT = 0.85, 80, "~"
CORPORA = {"main": list(range(101, 341)), "small": list(range(1, 25))}
D02_ROWS = {"main": "replication", "small": "primary"}   # D02's name for the same poems
N_RAND = {"main": 4, "small": 8}
QS = (0.50, 0.90, 0.99)       # quantiles of the neuron's own positive activations
Q90 = 1                       # index of the main strength
S1_BAR, W90_BAR, INERT = 0.50, 10, 0.001
THETA = 0.10                  # D02's firing rule: a > 0.10 x the neuron's maximum
SEED, N_PERM, CHUNK = 20261224, 10_000, 48
CLASSES = ["inert", "single", "few", "broad"]
D02_TSV = os.path.join(LANE, "runs", "20261224-wave1-D02", "census.tsv")
CACHE = os.path.join(RUN, "sweep.pt")
CFG = dict(v=1, temp=TEMP, qs=list(QS), nrand=N_RAND, seed=SEED, corpora=CORPORA, theta=THETA)

m = load(threads=1)
W, V, U = m.W, m.vocab, m.unembed
VOC, HALF, WIDTH = len(V), m.c["width"] // 2, m.c["width"]
SECOND = [W[f"layers.{l}.second"] for l in (0, 1)]
UP = ~torch.ones(m.c["period"], m.c["period"], dtype=torch.bool).tril()
STAR = 1
t0 = time.time()


def log(msg):
    print(f"[{time.time() - t0:7.1f}s] {msg}", file=sys.stderr, flush=True)


def sha():
    return hashlib.sha256(open(os.path.join(WDIR, "model.safetensors"), "rb").read()).hexdigest()


def fmt(i):
    return {"\n": "⏎", " ": "␣"}.get(V[int(i)], V[int(i)])


def unfmt(s):
    return m.id[{"⏎": "\n", "␣": " "}.get(s, s)]


def hdr(s):
    print("\n" + "=" * 78 + f"\n{s}\n" + "=" * 78)


# ---------- the model, opened up ----------
def out_dist(logits, s, ids):
    """Vocabulary and copy branch -> log of her sampling distribution (temp 0.85, no ＊), copy mass."""
    both = torch.cat([logits, s], -1).softmax(-1)
    copy = both[..., VOC:]
    p = both[..., :VOC].scatter_add(2, ids[:, None, :].expand(-1, ids.shape[1], -1), copy)
    lp = p.log_() / TEMP
    lp[..., STAR] = -torch.inf
    return lp.log_softmax(-1), copy.sum(-1)


def full_key(k):
    """daughter.py line 42: the first half of a key comes from the character before."""
    return torch.cat([F.pad(k[:, :-1, :HALF], (0, 0, 1, 0)), k[:, :, HALF:]], -1)


def natural(ids):
    """Stock forward, keeping every intermediate state the clamps need."""
    st, x, T = {"ids": ids}, m.embed[ids], ids.shape[1]
    for l in (0, 1):
        h, add = rms_norm(x), 0
        for i in (0, 1):
            n = f"layers.{l}.heads.{i}"
            a = m._scores(h, n, i).softmax(-1)
            add = add + a @ (h @ W[n + ".v"].T) @ W[n + ".o"].T
        x = x + add
        st[f"act{l}"] = (rms_norm(x) @ W[f"layers.{l}.first"].T).relu()
        x = x + st[f"act{l}"] @ SECOND[l].T
        st[f"post{l}"] = x
    st["h1"], st["xf"] = rms_norm(st["post0"]), rms_norm(st["post1"])
    st["key"] = {n: full_key(h @ W[n + ".k"].T) for n, h in
                 [("layers.1.heads.0", st["h1"]), ("layers.1.heads.1", st["h1"]), ("pointer", st["xf"])]}
    st["val"] = [st["h1"] @ W[f"layers.1.heads.{i}.v"].T for i in (0, 1)]
    logits = st["xf"] @ U.T + W["bias"][:T]
    s = m._scores(st["xf"], "pointer", 2)
    both = torch.cat([logits, s], -1).softmax(-1)
    st["stock"] = (both[..., :VOC].scatter_add(2, ids[:, None, :].expand(-1, T, -1), both[..., VOC:])).log()
    lp, cp = out_dist(logits, s, ids)
    st["P"], st["copy"] = lp.exp(), cp
    return st


def scores_self(hm, st, name, index):
    """Query at t reads natural keys at s < t and its own, modified key at s = t."""
    T = hm.shape[1]
    q, key, pos = hm @ W[name + ".q"].T, st["key"][name], W[f"position.{index}"][:T, :T]
    s = q @ key.transpose(1, 2) / WIDTH ** 0.5 + pos
    own = torch.cat([key[..., :HALF], (hm @ W[name + ".k"].T)[..., HALF:]], -1)
    diag = (q * own).sum(-1) / WIDTH ** 0.5 + pos.diagonal()
    return torch.diagonal_scatter(s, diag, 0, 1, 2).masked_fill_(UP[:T, :T], -torch.inf)


def tail(ym, st):
    """From the final (pre-norm) state, modified at each position on its own, to the distribution."""
    xm = rms_norm(ym)
    return out_dist(xm @ U.T + W["bias"][:ym.shape[1]], scores_self(xm, st, "pointer", 2), st["ids"])


def through_layer1(xm, st):
    """From layer 0's output, modified at each position on its own, through layer 1 to the output."""
    hm, add = rms_norm(xm), 0
    for i in (0, 1):
        n = f"layers.1.heads.{i}"
        a = scores_self(hm, st, n, i).softmax(-1)
        v = st["val"][i]
        z = a @ v + a.diagonal(dim1=1, dim2=2)[..., None] * (hm @ W[n + ".v"].T - v)
        add = add + z @ W[n + ".o"].T
    y = xm + add
    return tail(y + (rms_norm(y) @ W["layers.1.first"].T).relu() @ SECOND[1].T, st)


def effect(l, xm, st):
    return through_layer1(xm, st) if l == 0 else tail(xm, st)


def brute(ids1, l, j, v):
    """Independent route: one plain forward on the text up to t, neuron (l, j) set to v at t only."""
    x, T = m.embed[ids1][None], len(ids1)
    for k in (0, 1):
        h, add = rms_norm(x), 0
        for i in (0, 1):
            n = f"layers.{k}.heads.{i}"
            add = add + m._scores(h, n, i).softmax(-1) @ (h @ W[n + ".v"].T) @ W[n + ".o"].T
        x = x + add
        act = (rms_norm(x) @ W[f"layers.{k}.first"].T).relu()
        if k == l:
            act[0, -1, j] = v
        x = x + act @ W[f"layers.{k}.second"].T
    x = rms_norm(x)
    both = torch.cat([x @ U.T + W["bias"][:T], m._scores(x, "pointer", 2)], -1).softmax(-1)[0, -1]
    p = both[:VOC].clone().index_add_(0, ids1, both[VOC:])
    lp = p.log() / TEMP
    lp[STAR] = -torch.inf
    return lp.softmax(-1)


# ---------- corpus and sweep ----------
def corpus(seeds):
    ids = torch.tensor([m.encode(poem(m, s, n=GEN_N, temperature=TEMP, prompt=PROMPT)) for s in seeds])
    assert ids.shape == (len(seeds), GEN_N + 1)
    return ids


def states(ids):
    return [natural(ids[a:a + CHUNK, :-1]) for a in range(0, len(ids), CHUNK)]


def read_side(chunks, ids):
    """D02's read-side quantities, recomputed: firing shares per character, K90, max, mean."""
    ch, out = ids[:, :-1].reshape(-1), []
    for l in (0, 1):
        A = torch.cat([c[f"act{l}"].reshape(-1, WIDTH) for c in chunks])
        mx = A.max(0).values
        k = torch.zeros(VOC, WIDTH, dtype=A.dtype).index_add_(0, ch, (A > THETA * mx).to(A.dtype))
        ks = torch.sort(k, dim=0, descending=True, stable=True).values
        k90 = (ks.cumsum(0) < 0.90 * k.sum(0) - 1e-9).sum(0) + 1
        qs = torch.tensor(QS, dtype=A.dtype)
        v = torch.stack([torch.quantile(A[:, j][A[:, j] > 0], qs) for j in range(WIDTH)])
        out.append(dict(mx=mx, mean=A.mean(0), k=k, k90=k90, v=v, on=(A > 0).double().mean(0)))
    return out


def sweep(chunks, reads, R, g, only=None):
    nq = len(QS)
    z = lambda *s: torch.zeros(2, WIDTH, *s, dtype=torch.float64)
    res = dict(d=z(nq + R, VOC), lam=z(nq + R, VOC), tv=z(nq + R), dcopy=z(nq + R),
               nat_d=z(VOC), nat_n=z(), nat_tv=z())
    N = sum(c["ids"].numel() for c in chunks)
    for l in (0, 1):
        for j in (range(WIDTH) if only is None else only):
            s = SECOND[l][:, j]
            r = torch.randn(R, WIDTH, generator=g, dtype=torch.float64)
            r = r / r.norm(dim=1, keepdim=True) * s.norm()
            v = reads[l]["v"][j]
            pushes = [v[q] * s for q in range(nq)] + [v[Q90] * r[k] for k in range(R)]
            for c in chunks:
                a = c[f"act{l}"][..., j]
                off = c[f"post{l}"] - a[..., None] * s
                lp0, c0 = effect(l, off, c)
                p0 = lp0.exp()
                for i, push in enumerate(pushes):
                    lp, cp = effect(l, off + push, c)
                    dl = lp - lp0
                    dl[..., STAR] = 0
                    dp = lp.exp_() - p0
                    res["d"][l, j, i] += dp.sum((0, 1))
                    res["lam"][l, j, i] += dl.sum((0, 1))
                    res["tv"][l, j, i] += 0.5 * dp.abs().sum()
                    res["dcopy"][l, j, i] += (cp - c0).sum()
                f = (a > THETA * reads[l]["mx"][j]).double()
                dn = (c["P"] - p0) * f[..., None]
                res["nat_d"][l, j] += dn.sum((0, 1))
                res["nat_tv"][l, j] += 0.5 * dn.abs().sum()
                res["nat_n"][l, j] += f.sum()
            if j % 16 == 15:
                log(f"layer {l}: {j + 1}/{WIDTH} neurons")
    for k in ("d", "lam", "tv", "dcopy"):
        res[k] /= N
    for k in ("nat_d", "nat_tv"):
        res[k] /= res["nat_n"].clamp(min=1).reshape(2, WIDTH, *([1] * (res[k].dim() - 2)))
    return res


def positive_control(chunks, reads, Pbar):
    """12 synthetic writers: the least-squares direction that lifts one character above the others."""
    order = [i for i in Pbar.argsort(descending=True).tolist() if i != STAR]
    picks = [order[r - 1] for r in (1, 2, 3, 4, 5, 6, 20, 40, 60, 80, 120, 200)]
    Uc = U - U.mean(0)
    inv = torch.linalg.pinv(Uc)
    size, v = SECOND[1].norm(dim=0).median(), reads[1]["v"][:, Q90].median()
    D = torch.zeros(len(picks), VOC, dtype=torch.float64)
    for k, c in enumerate(picks):
        s = inv[:, c] / inv[:, c].norm() * size
        for st in chunks:
            lp, _ = tail(st["post1"] + v * s, st)
            D[k] += (lp.exp_() - st["P"]).sum((0, 1))
    N = sum(st["ids"].numel() for st in chunks)
    return dict(picks=picks, D=D / N, rank=[order.index(c) + 1 for c in picks], size=float(size), v=float(v))


# ---------- checks ----------
def checks(name, ids, chunks, reads, rows, g):
    print(f"{name} corpus: {len(ids)} poems (seeds {CORPORA[name][0]}..{CORPORA[name][-1]}), "
          f"{ids[:, :-1].numel()} positions")
    e1 = max(float((c["stock"] - m.forward(c["ids"])).abs().max()) for c in chunks[:2])
    e2 = 0.0
    for l in (0, 1):
        for j in (0, 43, 87, 126):
            c = chunks[-1]
            lp, _ = effect(l, c[f"post{l}"] - c[f"act{l}"][..., j:j + 1] * SECOND[l][:, j]
                           + c[f"act{l}"][..., j:j + 1] * SECOND[l][:, j], c)
            e2 = max(e2, float((lp.exp() - c["P"]).abs().max()))
    e3 = 0.0
    for _ in range(24):
        l, j = int(torch.randint(2, (1,), generator=g)), int(torch.randint(WIDTH, (1,), generator=g))
        c = chunks[int(torch.randint(len(chunks), (1,), generator=g))]
        p, t = int(torch.randint(len(c["ids"]), (1,), generator=g)), int(torch.randint(GEN_N, (1,), generator=g))
        v = [0.0, float(reads[l]["v"][j, Q90]), float(reads[l]["v"][j, 2])][int(torch.randint(3, (1,), generator=g))]
        s = SECOND[l][:, j]
        lp, _ = effect(l, c[f"post{l}"] - c[f"act{l}"][..., j:j + 1] * s + v * s, c)
        e3 = max(e3, float((lp[p, t].exp() - brute(c["ids"][p, : t + 1], l, j, v)).abs().max()))
    em = max(float((reads[l]["mx"] - torch.tensor([float(r["max"]) for r in rows[l]])).abs().max()) for l in (0, 1))
    ea = max(float((reads[l]["mean"] - torch.tensor([float(r["mean"]) for r in rows[l]])).abs().max()) for l in (0, 1))
    kk = sum(int(reads[l]["k90"][j]) == int(rows[l][j]["K90"]) for l in (0, 1) for j in range(WIDTH))
    print(f"  my forward vs stock, max log-prob difference: {e1:.1e}")
    print(f"  clamp at the natural activation vs untouched, max probability difference: {e2:.1e}")
    print(f"  vectorised clamp vs brute-force one-position clamp, 24 random cases, max probability "
          f"difference: {e3:.1e}")
    print(f"  against D02's census.tsv ({D02_ROWS[name]} rows): max activation differs by at most {em:.1e}, "
          f"mean by at most {ea:.1e}, K90 equal for {kk}/256")
    if e1 >= 1e-9 or e2 >= 1e-9 or e3 >= 1e-9 or em >= 5.1e-5 or ea >= 5.1e-5 or kk != 256:
        print("FATAL: a check failed")
        sys.exit(1)


def d02_rows(name):
    rows = [r for r in csv.DictReader(open(D02_TSV, encoding="utf8"), delimiter="\t", quoting=csv.QUOTE_NONE)
            if r["corpus"] == D02_ROWS[name]]
    out = [[r for r in rows if r["layer"] == str(l)] for l in (0, 1)]
    assert all(len(x) == WIDTH and [int(r["neuron"]) for r in x] == list(range(WIDTH)) for x in out)
    return out


def compute():
    g = torch.Generator().manual_seed(SEED)
    out = {}
    for name in ("main", "small"):
        t = time.time()
        ids = corpus(CORPORA[name])
        chunks = states(ids)
        reads = read_side(chunks, ids)
        log(f"{name}: corpus ready")
        checks(name, ids, chunks, reads, d02_rows(name), g)
        nxt = ids[:, 1:].reshape(-1)
        big = torch.zeros(VOC, VOC, dtype=torch.float64).index_put_(
            (ids[:, :-1].reshape(-1), nxt), torch.ones(len(nxt), dtype=torch.float64), accumulate=True)
        Pbar = sum(c["P"].sum((0, 1)) for c in chunks) / ids[:, :-1].numel()
        out[name] = dict(reads=reads, bigram=big, Pbar=Pbar, copy=float(torch.cat([c["copy"].reshape(-1) for c in chunks]).mean()),
                         sweep=sweep(chunks, reads, N_RAND[name], g), n=ids[:, :-1].numel())
        if name == "main":
            out["control"] = positive_control(chunks, reads, Pbar)
        out[name]["seconds"] = time.time() - t
        log(f"{name}: sweep done")
    return out


# ---------- reporting ----------
def pct(a, b):
    return f"{int(a)}/{int(b)} ({100.0 * float(a) / max(float(b), 1):.1f}%)"


def med(x):
    return float(torch.as_tensor(x, dtype=torch.float64).median())


def shares(D):
    """Per row: probability a push adds (M), and how that added mass is spread over characters."""
    pos = D.clamp(min=0)
    M = pos.sum(-1)
    v, o = torch.sort(pos, dim=-1, descending=True, stable=True)
    sh = v / M.clamp(min=1e-30)[..., None]
    return dict(M=M, S1=sh[..., 0], W90=(sh.cumsum(-1) < 0.90 - 1e-12).sum(-1) + 1, order=o, sh=sh,
                neff=1 / (sh ** 2).sum(-1).clamp(min=1e-30))


def classes(p, s1=S1_BAR, w90=W90_BAR):
    """0 inert, 1 single, 2 few, 3 broad (first match wins)."""
    c = torch.full(p["M"].shape, 3)
    c[p["W90"] <= w90] = 2
    c[p["S1"] >= s1] = 1
    c[p["M"] < INERT] = 0
    return c


def narrow(c):
    return (c == 1) | (c == 2)


def ranks(x):
    _, inv, cnt = torch.as_tensor(x, dtype=torch.float64).unique(return_inverse=True, return_counts=True)
    return (cnt.cumsum(0).double() - (cnt.double() - 1) / 2)[inv]


def spearman(a, b):
    return float(torch.corrcoef(torch.stack([ranks(a), ranks(b)]))[0, 1])


def perm_test(I, g):
    """I: neurons x (own direction, random stand-ins), 1 = narrow. One-sided, within neuron."""
    n, K = I.shape
    obs = float(I[:, 0].mean())
    idx = torch.randint(0, K, (N_PERM, n), generator=g)
    perm = I.T[idx, torch.arange(n)].mean(1)
    diff = I[:, 0] - I[:, 1:].mean(1)
    boot = diff[torch.randint(0, n, (N_PERM, n), generator=g)].mean(1)
    return dict(n=n, hers=obs, rand=float(I[:, 1:].mean()), p=(1 + int((perm >= obs - 1e-12).sum())) / (1 + N_PERM),
                lo=float(boot.quantile(0.025)), hi=float(boot.quantile(0.975)))


def show(t):
    return (f"hers {pct(round(t['hers'] * t['n']), t['n'])}, random directions {100 * t['rand']:.1f}%, "
            f"difference {100 * (t['hers'] - t['rand']):+.1f} points [{100 * t['lo']:+.1f}, {100 * t['hi']:+.1f}], "
            f"permutation p = {t['p']:.4f}")


def top_list(p, l, j, k=5, inner=None):
    o, sh = (p["order"][l, j], p["sh"][l, j]) if inner is None else (p["order"][l, j, inner], p["sh"][l, j, inner])
    return " ".join(f"{fmt(o[i])} {100 * float(sh[i]):.0f}%" for i in range(k) if float(sh[i]) > 0)


def view(data, name):
    """Everything the report needs for one corpus."""
    d, rows = data[name], d02_rows(name)
    sw, R = d["sweep"], N_RAND[name]
    push, hold, nat = shares(sw["d"][:, :, Q90]), shares(-sw["d"][:, :, Q90]), shares(sw["nat_d"])
    rnd, rhold = shares(sw["d"][:, :, len(QS):]), shares(-sw["d"][:, :, len(QS):])
    rc = [[r["class"] for r in rows[l]] for l in (0, 1)]
    return dict(d=d, sw=sw, R=R, rows=rows, rc=rc, push=push, hold=hold, nat=nat, rnd=rnd, rhold=rhold,
                cls=classes(push), rcls=classes(rnd), hcls=classes(hold), rhcls=classes(rhold), ncls=classes(nat),
                broad=torch.tensor([[x == "broad" for x in rc[l]] for l in (0, 1)]), reads=d["reads"])


def test(v, mask, g, a="cls", b="rcls"):
    I = torch.cat([narrow(v[a])[mask][:, None], narrow(v[b])[mask]], 1).double()
    return perm_test(I, g)


def census_block(v, name):
    hdr(f"CENSUS BY OUTPUT — {name} corpus ({v['d']['n']} positions; push = v90 against off)")
    for l in (0, 1):
        c, r = Counter(v["cls"][l].tolist()), Counter(v["rcls"][l].reshape(-1).tolist())
        nr = v["rcls"][l].numel()
        print(f"layer {l}: " + ", ".join(f"{CLASSES[i]} {c.get(i, 0)}" for i in range(4))
              + f"; narrow {pct(narrow(v['cls'][l]).sum(), WIDTH)}")
        print(f"   random directions, layer {l}: " + ", ".join(
            f"{CLASSES[i]} {100 * r.get(i, 0) / nr:.1f}%" for i in range(4))
            + f"; narrow {100 * float(narrow(v['rcls'][l]).double().mean()):.1f}%")
    t = Counter(v["cls"].reshape(-1).tolist())
    print("both layers: " + ", ".join(f"{CLASSES[i]} {t.get(i, 0)}" for i in range(4))
          + f"; narrow {pct(narrow(v['cls']).sum(), 256)}")
    print("read class (D02) x write class:")
    for l in (0, 1):
        for x in ("broad", "multi", "context"):
            mask = torch.tensor([y == x for y in v["rc"][l]])
            if int(mask.sum()) == 0:
                print(f"   layer {l}, read {x}: none")
                continue
            c = Counter(v["cls"][l][mask].tolist())
            print(f"   layer {l}, read {x} ({int(mask.sum())}): " + ", ".join(
                f"{CLASSES[i]} {c.get(i, 0)}" for i in range(4))
                + f"; narrow {pct(narrow(v['cls'][l][mask]).sum(), mask.sum())}, random "
                  f"{100 * float(narrow(v['rcls'][l][mask]).double().mean()):.1f}%")


def verdict_block(v, name, g):
    print(f"read-broad neurons that write narrowly, {name} corpus")
    t = test(v, v["broad"], g)
    a, b = t["hers"] >= 0.10 - 1e-12, t["p"] < 0.01
    for l in (0, 1):
        mask = torch.zeros_like(v["broad"])
        mask[l] = v["broad"][l]
        print(f"   layer {l}: {show(test(v, mask, g))}")
    print(f"   both layers: {show(t)}")
    verdict = "SUPPORTED" if a and b else "PARTIALLY SUPPORTED" if a or b else "REFUTED"
    print(f"   (a) at least 10%? {a}; (b) more than random directions, p < 0.01? {b} -> {verdict}")
    return verdict


def report(data):
    g = torch.Generator().manual_seed(SEED + 1)
    M, S = view(data, "main"), view(data, "small")
    print(f"sweep time: main {data['main']['seconds']:.0f} s, small {data['small']['seconds']:.0f} s")
    print("definitions: push = at one position, the neuron set from 0 to v90, the 90th percentile of its own positive\n"
          "activations, everything else untouched; averaged over all positions. narrow = one character gets at least 50% of\n"
          "the added probability (single), or 10 characters or fewer get 90% of it (few). own moments = only where the\n"
          "neuron really fires, its natural activation against 0. random directions = the neuron's length and activations,\n"
          "a random direction.")

    hdr("POSITIVE CONTROL — synthetic neurons built to write one character (main corpus)")
    pc = data["control"]
    q = shares(pc["D"])
    k = classes(q)
    print(f"length {pc['size']:.2f} and activation {pc['v']:.2f}: the medians of layer 1")
    for i, c in enumerate(pc["picks"]):
        print(f"   built for {fmt(c)} (rank {pc['rank'][i]} in what she writes, {100 * float(data['main']['Pbar'][c]):.2f}% "
              f"per step): {CLASSES[int(k[i])]}, top character {fmt(q['order'][i, 0])} with share {float(q['S1'][i]):.2f}, "
              f"W90 {int(q['W90'][i])}, M {float(q['M'][i]):.4f}")
    ok = sum(int(q["order"][i, 0]) == c for i, c in enumerate(pc["picks"]))
    print(f"top character is the intended one: {ok}/12; classed single: {int((k == 1).sum())}/12; "
          f"classed narrow: {int(narrow(k).sum())}/12")

    for v, name in ((M, "main"), (S, "small")):
        census_block(v, name)
    hdr("VERDICT (rules from PREREG.md)")
    vm, vs = verdict_block(M, "main", g), verdict_block(S, "small", g)
    final = "PARTIALLY SUPPORTED" if vm == "SUPPORTED" and vs != "SUPPORTED" else vm
    print(f"FINAL VERDICT: {final}")

    hdr("S1 — all neurons, narrow share by layer (main corpus)")
    allm = torch.ones(2, WIDTH, dtype=torch.bool)
    for l in (0, 1):
        mask = torch.zeros_like(allm)
        mask[l] = True
        print(f"layer {l}, all neurons: {show(test(M, mask, g))}")
    print(f"both layers, all neurons: {show(test(M, allm, g))}")

    hdr("S2 — does reading breadth predict writing breadth? (main corpus)")
    for l in (0, 1):
        k90 = torch.tensor([float(r["K90"]) for r in M["rows"][l]])
        sh = torch.tensor([float(r["share"]) for r in M["rows"][l]])
        print(f"layer {l}: Spearman(read K90, write W90) = {spearman(k90, M['push']['W90'][l]):+.2f}; "
              f"Spearman(top share of firings, S1) = {spearman(sh, M['push']['S1'][l]):+.2f}; "
              f"median read K90 {med(k90):.0f}, median write W90 {med(M['push']['W90'][l]):.0f} "
              f"(random directions {med(M['rnd']['W90'][l]):.0f}); median S1 {med(M['push']['S1'][l]):.2f} "
              f"(random directions {med(M['rnd']['S1'][l]):.2f})")

    lam = M["sw"]["lam"]
    keep = [i for i in range(VOC) if i != STAR]
    lift = lambda l, j, i, n=6: " ".join(f"{fmt(c)} x{float(lam[l, j, i, c].exp()):.2f}" for c in
                                         sorted(keep, key=lambda c: -float(lam[l, j, i, c]))[:n])

    def card(l, j, v=M):
        r = v["rows"][l][j]
        k = v["reads"][l]["k"][:, j]
        rd = " ".join(f"{fmt(c)} {100 * float(k[c] / k.sum()):.0f}%" for c in k.argsort(descending=True)[:4].tolist())
        p = v["push"]
        return (f"L{l} n{j:<3d} reads [{r['class']}, K90 {r['K90']}] {rd} | v90 {float(v['reads'][l]['v'][j, Q90]):.2f} | "
                f"pushes [{CLASSES[int(v['cls'][l, j])]}, S1 {float(p['S1'][l, j]):.2f}, W90 {int(p['W90'][l, j])}, "
                f"M {float(p['M'][l, j]):.4f}] {top_list(p, l, j)} | holds back [{CLASSES[int(v['hcls'][l, j])]}] "
                f"{top_list(v['hold'], l, j, 3)} | own moments [{CLASSES[int(v['ncls'][l, j])]}] {top_list(v['nat'], l, j, 3)}")

    hdr("S3 — L1 n43, D02's lead (main corpus)")
    for i, q_ in enumerate(QS):
        p = shares(M["sw"]["d"][:, :, i])
        print(f"at v{100 * q_:.0f} = {float(M['reads'][1]['v'][43, i]):.2f}: {CLASSES[int(classes(p)[1, 43])]}, S1 "
              f"{float(p['S1'][1, 43]):.2f}, W90 {int(p['W90'][1, 43])}, M {float(p['M'][1, 43]):.4f}; pushes "
              f"{top_list(p, 1, 43, 8)}")
        print(f"      relative lift (geometric mean over positions): {lift(1, 43, i, 8)}")
    top43 = fmt(M["push"]["order"][1, 43, 0])
    print(f"top written character {top43}: one of 嗎嘛吧? {top43 in '嗎嘛吧'}; narrow? {bool(narrow(M['cls'])[1, 43])}")
    print(card(1, 43))
    print("24-poem corpus: " + card(1, 43, S))

    hdr("S4 — stability of the classes")
    for i, q_ in ((0, 0.5), (2, 0.99)):
        c = classes(shares(M["sw"]["d"][:, :, i]))
        print(f"main corpus, v{100 * q_:.0f} vs v90: same class {pct((c == M['cls']).sum(), 256)}, "
              f"same narrow-or-not {pct((narrow(c) == narrow(M['cls'])).sum(), 256)}")
    print(f"24 poems vs 240 poems at v90: same class {pct((S['cls'] == M['cls']).sum(), 256)}, same narrow-or-not "
          f"{pct((narrow(S['cls']) == narrow(M['cls'])).sum(), 256)}, same top character "
          f"{pct((S['push']['order'][..., 0] == M['push']['order'][..., 0]).sum(), 256)}")

    hdr("S5 — the other side: what a push takes away (main corpus)")
    for l in (0, 1):
        mask = torch.zeros_like(allm)
        mask[l] = True
        c = Counter(M["hcls"][l].tolist())
        print(f"layer {l}: " + ", ".join(f"{CLASSES[i]} {c.get(i, 0)}" for i in range(4))
              + f"; narrow {show(test(M, mask, g, 'hcls', 'rhcls'))}")
    print(f"both layers: narrow {show(test(M, allm, g, 'hcls', 'rhcls'))}")
    print(f"narrow on both sides: {int((narrow(M['cls']) & narrow(M['hcls'])).sum())}; only the push side: "
          f"{int((narrow(M['cls']) & ~narrow(M['hcls'])).sum())}; only the other: "
          f"{int((~narrow(M['cls']) & narrow(M['hcls'])).sum())}")
    print("top characters taken away by narrow holders-back: " + " ".join(
        f"{fmt(c)} {n}" for c, n in Counter(M["hold"]["order"][..., 0][narrow(M["hcls"])].tolist()).most_common(12)))

    hdr("S6 — in their own moments: natural activation vs off, where they fire (main corpus)")
    nn = narrow(M["ncls"])
    for l in (0, 1):
        c = Counter(M["ncls"][l].tolist())
        print(f"layer {l}: " + ", ".join(f"{CLASSES[i]} {c.get(i, 0)}" for i in range(4)))
    b = M["broad"]
    print(f"read-broad neurons narrow in their own moments: {pct(nn[b].sum(), b.sum())}; same narrow-or-not as the clamp: "
          f"{pct((nn == narrow(M['cls'])).sum(), 256)}; same top character: "
          f"{pct((M['nat']['order'][..., 0] == M['push']['order'][..., 0]).sum(), 256)}")
    print(f"median probability moved per firing position (natural vs off): L0 {med(M['sw']['nat_tv'][0]):.4f}, "
          f"L1 {med(M['sw']['nat_tv'][1]):.4f}")

    hdr("S7 — relative lift, free of how common a character is (main corpus)")
    X = lam[:, :, Q90:, :][..., keep]                # v90 of the neuron, v99 (skipped below), then random
    z = (X.max(-1).values - X.mean(-1)) / X.std(-1, unbiased=False)
    for l in (0, 1):
        cut = float(z[l, :, 2:].reshape(-1).quantile(0.95))
        top = lam[l, :, Q90][:, keep].argmax(-1)
        same = sum(keep[int(top[j])] == int(M["push"]["order"][l, j, 0]) for j in range(WIDTH))
        print(f"layer {l}: how far the top character stands out, median z {med(z[l, :, 0]):.2f} (random directions "
              f"{med(z[l, :, 2:]):.2f}); above the random 95th percentile ({cut:.2f}): {pct((z[l, :, 0] > cut).sum(), WIDTH)}; "
              f"same top character as the probability view: {pct(same, WIDTH)}")
    g1 = (U @ SECOND[1]).T[:, keep]
    cc = [float(torch.corrcoef(torch.stack([lam[1, j, Q90][keep], g1[j]]))[0, 1]) for j in range(WIDTH)]
    ov = [len({fmt(c) for c in sorted(keep, key=lambda c: -float(lam[1, j, Q90, c]))[:4]} & set(M["rows"][1][j]["writes"]))
          for j in range(WIDTH)]
    print(f"layer 1: relative lift vs the raw output direction, median correlation {med(cc):.2f}; top 4 by lift share "
          f"{sum(ov) / WIDTH:.1f} of 4 characters with D02's 'writes' column on average")

    hdr("S8 — which descriptor row does a push follow? (relative lift vs the 128 rows; main corpus)")
    T_ = W["descriptors"][:, keep]
    T_ = T_ - T_.mean(1, keepdim=True)
    Xc = X - X.mean(-1, keepdim=True)
    corr = torch.einsum("ljic,rc->ljir", Xc, T_) / (Xc.norm(dim=-1)[..., None] * T_.norm(dim=1)).clamp(min=1e-30)
    best = corr.abs().max(-1)
    for l in (0, 1):
        cut = float(best.values[l, :, 2:].reshape(-1).quantile(0.95))
        hit = best.values[l, :, 0] > cut
        tags = Counter(int(r) for r in best.indices[l, :, 0][hit])
        print(f"layer {l}: median best |correlation| {med(best.values[l, :, 0]):.2f} (random directions "
              f"{med(best.values[l, :, 2:]):.2f}); above the random 95th percentile ({cut:.2f}): {pct(hit.sum(), WIDTH)}; "
              f"of those, best row is a sound row (96-127) for {sum(n for r, n in tags.items() if r >= 96)}")

    def row_name(r):
        order = W["descriptors"][r].argsort(descending=True).tolist()
        return "".join(fmt(c) for c in order[:8])

    def tag(l, j):
        r = int(best.indices[l, j, 0])
        return f"row {r} ({'+' if float(corr[l, j, 0, r]) > 0 else '-'}{float(best.values[l, j, 0]):.2f}: {row_name(r)})"

    print(f"L1 n43 best row: {tag(1, 43)}")
    r43 = corr[1, 43, 0]
    print("L1 n43, top 5 rows: " + "; ".join(f"{int(r)} {float(r43[r]):+.2f} ({row_name(int(r))})"
                                             for r in r43.abs().argsort(descending=True)[:5]))

    hdr("S9 — do they write what usually comes after what they read? (exploratory, main corpus)")
    C = M["d"]["bigram"]
    al, V1 = 0.5, VOC - 1
    pc_ = (C + al) / (C.sum(1, keepdim=True) + al * V1)
    pw = (C.sum(0) + al) / (C.sum() + al * V1)
    pmi = (pc_ / pw).log()
    for l in (0, 1):
        k = M["reads"][l]["k"]
        rs = (k / k.sum(0)).T
        score = rs @ pmi
        for label, ok in (("all non-inert", M["cls"][l] > 0), ("narrow", narrow(M["cls"][l]))):
            idx = torch.nonzero(ok).flatten()
            if len(idx) < 5:
                print(f"layer {l}, {label}: only {len(idx)} neurons, skipped")
                continue
            w = M["push"]["order"][l, idx, 0]
            obs = float(score[idx, w].mean())
            nul = torch.stack([score[idx, w[torch.randperm(len(idx), generator=g)]].mean() for _ in range(2000)])
            print(f"layer {l}, {label} ({len(idx)}): mean log-odds that the written character follows what it reads "
                  f"{obs:+.3f}; shuffled pairings {float(nul.mean()):+.3f} (97.5th percentile {float(nul.quantile(0.975)):+.3f}); "
                  f"p = {(1 + int((nul >= obs).sum())) / 2001:.4f}")

    hdr("S10 — threshold sweep, sizes and cards (main corpus)")
    for s1 in (0.33, 0.50, 0.67, 0.90):
        for w in (5, 10, 20):
            a, r = narrow(classes(M["push"], s1, w))[b], narrow(classes(M["rnd"], s1, w))[b]
            print(f"S1 bar {s1:.2f}, W90 bar {w:2d}: read-broad narrow {pct(a.sum(), a.numel())}, random directions "
                  f"{100 * float(r.double().mean()):.1f}%")
    for i, q_ in enumerate(QS):
        mm = shares(M["sw"]["d"][:, :, i])["M"]
        print(f"probability added at v{100 * q_:.0f} (M), median: L0 {med(mm[0]):.4f}, L1 {med(mm[1]):.4f}; "
              f"M >= 0.01: L0 {int((mm[0] >= 0.01).sum())}, L1 {int((mm[1] >= 0.01).sum())}")
    print(f"M at v90, median: narrow {med(M['push']['M'][narrow(M['cls'])]):.4f}, broad "
          f"{med(M['push']['M'][M['cls'] == 3]):.4f}")
    con = M["push"]["M"] / M["sw"]["tv"][:, :, Q90].clamp(min=1e-30)
    rcon = M["rnd"]["M"] / M["sw"]["tv"][:, :, len(QS):].clamp(min=1e-30)
    print(f"consistency (corpus-average push / push at a typical single position), median: L0 {med(con[0]):.2f} "
          f"(random directions {med(rcon[0]):.2f}), L1 {med(con[1]):.2f} (random directions {med(rcon[1]):.2f})")
    dc = M["sw"]["dcopy"][:, :, Q90]
    fl = dc.reshape(-1).argsort().tolist()
    print(f"copying: at rest {M['d']['copy']:.3f} of her probability; largest changes at v90: up " + ", ".join(
        f"L{i // WIDTH} n{i % WIDTH} {float(dc.reshape(-1)[i]):+.3f}" for i in fl[::-1][:4]) + "; down " + ", ".join(
        f"L{i // WIDTH} n{i % WIDTH} {float(dc.reshape(-1)[i]):+.3f}" for i in fl[:4]))
    nt = M["push"]["order"][..., 0][narrow(M["cls"])]
    cn = Counter(nt.tolist())
    punct = sum(n for c, n in cn.items() if V[c] in "。~，？！\n ")
    print(f"characters the narrow writers write: {len(cn)} distinct; punctuation or line structure for "
          f"{pct(punct, len(nt))}: " + " ".join(f"{fmt(c)} {n}" for c, n in cn.most_common()))
    for l in (0, 1):
        print(f"\nlayer {l}, ten narrowest non-inert (by S1):")
        s1 = torch.where(M["cls"][l] == 0, torch.tensor(-1.0, dtype=torch.float64), M["push"]["S1"][l])
        for j in s1.argsort(descending=True)[:10].tolist():
            print("   " + card(l, j) + f" | tag {tag(l, j)}")
        print(f"layer {l}, ten strongest (by M):")
        for j in M["push"]["M"][l].argsort(descending=True)[:10].tolist():
            print("   " + card(l, j) + f" | tag {tag(l, j)}")
    print("\nnamed neurons:")
    for l, j in ((1, 87), (1, 125), (0, 126), (0, 95)):
        print("   " + card(l, j) + f" | tag {tag(l, j)}")
    print("\nall narrow writers, main corpus (read class -> write class, top characters):")
    for l in (0, 1):
        for j in torch.nonzero(narrow(M["cls"][l])).flatten().tolist():
            print(f"   L{l} n{j:<3d} {M['rc'][l][j]:7s} -> {CLASSES[int(M['cls'][l, j])]:6s} {top_list(M['push'], l, j, 4)}")

    with open(os.path.join(RUN, "write_census.tsv"), "w", encoding="utf8") as f:
        f.write("corpus\tlayer\tneuron\tread_class_D02\tread_K90_D02\tv50\tv90\tv99\twrite_class\ttop_char\tS1\tW90\tM\t"
                "pushes\tholds_class\tholds_top\tholds_S1\town_moments_class\town_moments_top\tlift_top6\tbest_row\tbest_row_corr\n")
        for v, name in ((M, "main"), (S, "small")):
            L = v["sw"]["lam"][:, :, Q90]
            Lc = L[..., keep] - L[..., keep].mean(-1, keepdim=True)
            Cr = torch.einsum("ljc,rc->ljr", Lc, T_) / (Lc.norm(dim=-1)[..., None] * T_.norm(dim=1)).clamp(min=1e-30)
            for l in (0, 1):
                for j in range(WIDTH):
                    p, h, n = v["push"], v["hold"], v["nat"]
                    r = int(Cr[l, j].abs().argmax())
                    lt = "".join(fmt(c) for c in sorted(keep, key=lambda c: -float(L[l, j, c]))[:6])
                    f.write("\t".join(map(str, [
                        name, l, j, v["rc"][l][j], v["rows"][l][j]["K90"],
                        *(f"{float(x):.4f}" for x in v["reads"][l]["v"][j]), CLASSES[int(v["cls"][l, j])],
                        fmt(p["order"][l, j, 0]), f"{float(p['S1'][l, j]):.4f}", int(p["W90"][l, j]),
                        f"{float(p['M'][l, j]):.5f}", top_list(p, l, j, 6), CLASSES[int(v["hcls"][l, j])],
                        fmt(h["order"][l, j, 0]), f"{float(h['S1'][l, j]):.4f}", CLASSES[int(v["ncls"][l, j])],
                        fmt(n["order"][l, j, 0]), lt, r, f"{float(Cr[l, j, r]):+.3f}"])) + "\n")
    print("\nwrote write_census.tsv (256 neurons x 2 corpora)")


# ======================================================================
# POST-HOC — added after the first full run (PREREG.md, Deviations). Prints after the verdict and
# changes no class and no verdict above. Its own sweep is cached in posthoc.pt.
# ======================================================================
POST = os.path.join(RUN, "posthoc.pt")
R_OWN = 4
LINE = [m.id[c] for c in "。~，？！\n "]          # punctuation and line structure
CTRL = list(range(1, 21)) + [40, 60, 80, 120, 200]


def own_sweep(data):
    """Random stand-ins in a neuron's own moments: its natural activation, where it really fires."""
    g = torch.Generator().manual_seed(SEED + 2)
    chunks, reads, R = states(corpus(CORPORA["main"])), data["main"]["reads"], R_OWN
    d = torch.zeros(2, WIDTH, R, VOC, dtype=torch.float64)
    poff, n = torch.zeros(2, WIDTH, VOC, dtype=torch.float64), torch.zeros(2, WIDTH, dtype=torch.float64)
    for l in (0, 1):
        for j in range(WIDTH):
            s = SECOND[l][:, j]
            r = torch.randn(R, WIDTH, generator=g, dtype=torch.float64)
            r = r / r.norm(dim=1, keepdim=True) * s.norm()
            for c in chunks:
                a = c[f"act{l}"][..., j]
                f = (a > THETA * reads[l]["mx"][j]).double()[..., None]
                off = c[f"post{l}"] - a[..., None] * s
                p0 = effect(l, off, c)[0].exp_()
                poff[l, j] += (p0 * f).sum((0, 1))
                n[l, j] += f.sum()
                for k in range(R):
                    p = effect(l, off + a[..., None] * r[k], c)[0].exp_()
                    d[l, j, k] += ((p - p0) * f).sum((0, 1))
            if j % 32 == 31:
                log(f"own moments, layer {l}: {j + 1}/{WIDTH}")
    # the positive control again, over more ranks and with the relative lift
    pc = data["control"]
    order = [i for i in data["main"]["Pbar"].argsort(descending=True).tolist() if i != STAR]
    inv = torch.linalg.pinv(U - U.mean(0))
    picks = [order[r - 1] for r in CTRL]
    cd, cl = torch.zeros(len(picks), VOC, dtype=torch.float64), torch.zeros(len(picks), VOC, dtype=torch.float64)
    for k, c in enumerate(picks):
        s = inv[:, c] / inv[:, c].norm() * pc["size"]
        for st in chunks:
            lp, _ = tail(st["post1"] + pc["v"] * s, st)
            dl = lp - st["P"].log()
            dl[..., STAR] = 0
            cl[k] += dl.sum((0, 1))
            cd[k] += (lp.exp_() - st["P"]).sum((0, 1))
    N = data["main"]["n"]
    return dict(d=d / n[..., None, None], poff=poff / n[..., None], n=n, picks=picks, cd=cd / N, cl=cl / N)


def posthoc(data, po):
    M, g = view(data, "main"), torch.Generator().manual_seed(SEED + 3)
    assert torch.equal(po["n"], M["sw"]["nat_n"]), "firing positions differ between the two sweeps"
    keep = [i for i in range(VOC) if i != STAR]
    M["orc"] = classes(shares(po["d"]))
    own_r = shares(po["d"])
    layer = lambda l: torch.stack([torch.full((WIDTH,), k == l) for k in (0, 1)])
    both = torch.ones(2, WIDTH, dtype=torch.bool)

    hdr("POST-HOC 1 — own moments, now with random directions firing in the same places (main corpus)")
    for name, mask in (("read-broad, layer 0", M["broad"] & layer(0)), ("read-broad, layer 1", M["broad"] & layer(1)),
                       ("read-broad, both layers", M["broad"]), ("all neurons, layer 0", layer(0)),
                       ("all neurons, layer 1", layer(1)), ("all neurons, both layers", both)):
        print(f"narrow in their own moments, {name}: {show(test(M, mask, g, 'ncls', 'orc'))}")
    fav = po["poff"][..., keep].argmax(-1)
    fav = torch.tensor(keep)[fav]
    hit, rhit = M["nat"]["order"][..., 0] == fav, own_r["order"][..., 0] == fav[..., None]
    print(f"the push goes first to the character that was likeliest there anyway: hers {pct(hit.sum(), 256)}, "
          f"random directions {100 * float(rhit.double().mean()):.1f}%")
    top = po["poff"].max(-1).values
    print(f"how likely that favourite already was, neuron off: median {med(top):.2f} in the neurons' own moments, "
          f"against {float(data['main']['Pbar'][keep].max()):.2f} for 。 over all positions")

    hdr("POST-HOC 2 — what the narrow writers push in their own moments (main corpus)")
    nn = narrow(M["ncls"])
    cn = Counter(M["nat"]["order"][..., 0][nn].tolist())
    for x in ("broad", "multi", "context"):
        mask = torch.tensor([[y == x for y in M["rc"][l]] for l in (0, 1)])
        print(f"read class {x}: narrow in their own moments {pct(nn[mask].sum(), mask.sum())}")
    print(f"characters they push first: {len(cn)} distinct; 。 for {pct(cn.get(m.id['。'], 0), nn.sum())}: "
          + " ".join(f"{fmt(c)} {n}" for c, n in cn.most_common()))
    is_line = lambda o: torch.isin(o, torch.tensor(LINE))
    ch_n = lambda c, p: narrow(c) & ~is_line(p["order"][..., 0])
    I = torch.cat([ch_n(M["ncls"], M["nat"])[..., None], ch_n(M["orc"], own_r)], -1).double()
    for name, x in (("layer 0", I[0]), ("layer 1", I[1]), ("both layers", I.reshape(-1, 1 + R_OWN))):
        print(f"narrow on a character that is not punctuation or line structure, {name}: {show(perm_test(x, g))}")
    C_ = M["d"]["bigram"]
    pf = (C_ + 0.5) / (C_.sum(1, keepdim=True) + 0.5 * (VOC - 1))
    pu = (C_.sum(0) + 0.5) / (C_.sum() + 0.5 * (VOC - 1))
    follow = [((M["reads"][l]["k"] / M["reads"][l]["k"].sum(0)).T @ pf) / pu for l in (0, 1)]
    a = torch.tensor([float(follow[l][j, int(M["nat"]["order"][l, j, 0])]) for l in (0, 1) for j in range(WIDTH)
                      if bool(ch_n(M["ncls"], M["nat"])[l, j])])
    b_ = torch.tensor([float(follow[l][j, int(own_r["order"][l, j, k, 0])]) for l in (0, 1) for j in range(WIDTH)
                       for k in range(R_OWN) if bool(ch_n(M["orc"], own_r)[l, j, k])])
    print(f"how many times likelier than usual that character is after what the neuron reads, median: hers {med(a):.2f}x "
          f"({len(a)}), random directions {med(b_):.2f}x ({len(b_)}); at least 3x: hers {pct((a >= 3).sum(), len(a))}, "
          f"random directions {pct((b_ >= 3).sum(), len(b_))}")
    S = view(data, "small")
    print(f"on D02's 24 poems: read-broad neurons narrow in their own moments {pct(narrow(S['ncls'])[S['broad']].sum(), S['broad'].sum())}; "
          f"same narrow-or-not as on the 240 poems {pct((narrow(S['ncls']) == nn).sum(), 256)}")
    for l in (0, 1):
        k90 = torch.tensor([float(r["K90"]) for r in M["rows"][l]])
        print(f"layer {l}: Spearman(read K90, own-moments W90) = {spearman(k90, M['nat']['W90'][l]):+.2f}")
    print("those that push something other than punctuation or line structure first (reads -> pushes, and how many "
          "times likelier than usual the first one is after what the neuron reads):")
    for l in (0, 1):
        idx = [j for j in torch.nonzero(nn[l]).flatten().tolist() if int(M["nat"]["order"][l, j, 0]) not in LINE]
        for j in sorted(idx, key=lambda j: -float(M["nat"]["S1"][l, j])):
            k = M["reads"][l]["k"][:, j]
            rd = " ".join(f"{fmt(c)} {100 * float(k[c] / k.sum()):.0f}%" for c in k.argsort(descending=True)[:3].tolist())
            print(f"   L{l} n{j:<3d} [{M['rc'][l][j]}] {rd} -> {top_list(M['nat'], l, j, 4)} "
                  f"({float(follow[l][j, int(M['nat']['order'][l, j, 0])]):.1f}x)")

    hdr("POST-HOC 3 — do they push what usually follows what they read? (arithmetic, main corpus)")
    C = M["d"]["bigram"]
    al, V1 = 0.5, VOC - 1
    pc_ = (C + al) / (C.sum(1, keepdim=True) + al * V1)
    pw = (C.sum(0) + al) / (C.sum() + al * V1)
    for l in (0, 1):
        k = M["reads"][l]["k"]
        lift = ((k / k.sum(0)).T @ pc_) / pw          # neuron x written char: how many times likelier than usual
        j = torch.arange(WIDTH)
        for label, own, rnd in (("everywhere (clamp)", M["push"]["order"][l, :, 0], M["rnd"]["order"][l, :, :, 0]),
                                ("own moments", M["nat"]["order"][l, :, 0], own_r["order"][l, :, :, 0])):
            a, b = lift[j, own], lift[j[:, None], rnd]
            nul = torch.stack([lift[j, own[torch.randperm(WIDTH, generator=g)]].median() for _ in range(2000)])
            print(f"layer {l}, {label}: the pushed character is {med(a):.2f}x as likely as usual after what the neuron "
                  f"reads (median); random directions {med(b):.2f}x; shuffled between neurons {float(nul.median()):.2f}x "
                  f"(97.5th percentile {float(nul.quantile(0.975)):.2f}x); at least 2x: hers {pct((a >= 2).sum(), WIDTH)}, "
                  f"random directions {100 * float((b >= 2).double().mean()):.1f}%")

    hdr("POST-HOC 4 — the blind spot, and the relative-lift view (main corpus)")
    q = shares(po["cd"])
    kc = classes(q)
    cz = po["cl"][:, keep]
    cz = (cz.max(-1).values - cz.mean(-1)) / cz.std(-1, unbiased=False)
    for i, c in enumerate(po["picks"]):
        t = keep[int(po["cl"][i, keep].argmax())]
        print(f"   synthetic, built for {fmt(c)} (rank {CTRL[i]}, {100 * float(data['main']['Pbar'][c]):.2f}% per step): "
              f"{CLASSES[int(kc[i])]}, top {fmt(q['order'][i, 0])} S1 {float(q['S1'][i]):.2f}; relative lift: top {fmt(t)} "
              f"x{float(po['cl'][i, t].exp()):.2f}, z {float(cz[i]):.1f}")
    ok = [int(q["order"][i, 0]) == c and int(kc[i]) == 1 for i, c in enumerate(po["picks"])]
    edge = next((CTRL[i] for i, x in enumerate(ok) if not x), None)
    print(f"probability view: single on the intended character for ranks 1-{(edge or 0) - 1}, first miss at rank {edge}; "
          f"relative-lift view: intended character on top for {sum(keep[int(po['cl'][i, keep].argmax())] == c for i, c in enumerate(po['picks']))}"
          f"/{len(CTRL)}, smallest z {float(cz.min()):.1f}")
    lam = M["sw"]["lam"]
    X = lam[:, :, Q90:, :][..., keep]
    z = (X.max(-1).values - X.mean(-1)) / X.std(-1, unbiased=False)
    cut = [float(z[l, :, 2:].reshape(-1).quantile(0.95)) for l in (0, 1)]
    out = [(float(z[l, j, 0]), l, j) for l in (0, 1) for j in range(WIDTH) if float(z[l, j, 0]) > cut[l]]
    T_ = W["descriptors"][:, keep] - W["descriptors"][:, keep].mean(1, keepdim=True)
    Lc = X[:, :, 0] - X[:, :, 0].mean(-1, keepdim=True)
    Cr = torch.einsum("ljc,rc->ljr", Lc, T_) / (Lc.norm(dim=-1)[..., None] * T_.norm(dim=1))
    print(f"her neurons whose top lift stands out more than 95% of random directions': {len(out)} of 256 "
          f"(chance alone would give about {0.05 * 256:.0f}):")
    for zz, l, j in sorted(out, reverse=True):
        L = lam[l, j, Q90]
        tops = " ".join(f"{fmt(c)} x{float(L[c].exp()):.2f}" for c in sorted(keep, key=lambda c: -float(L[c]))[:6])
        r = int(Cr[l, j].abs().argmax())
        row = "".join(fmt(c) for c in W["descriptors"][r].argsort(descending=True).tolist()[:8])
        print(f"   L{l} n{j:<3d} z {zz:.1f} [{M['rc'][l][j]}] {tops}; probability view: {CLASSES[int(M['cls'][l, j])]}, "
              f"{fmt(M['push']['order'][l, j, 0])}; best descriptor row {r} ({float(Cr[l, j, r]):+.2f}: {row})")

    hdr("POST-HOC 5 — how much of it is 。 and line structure? (main corpus, v90)")
    ls = lambda D: D.clamp(min=0)[..., LINE].sum(-1) / D.clamp(min=0).sum(-1).clamp(min=1e-30)
    D, DR = M["sw"]["d"][:, :, Q90], M["sw"]["d"][:, :, len(QS):]
    for side, sg in (("adds", 1), ("takes away", -1)):
        o, ro = shares(sg * D)["order"][..., 0], shares(sg * DR)["order"][..., 0]
        T3 = {}
        for l in (0, 1):
            h, r = (o[l] == m.id["。"]), (ro[l] == m.id["。"])
            I = torch.cat([(ls(sg * D[l]) >= 0.5)[:, None], ls(sg * DR[l]) >= 0.5], 1).double()
            T3[l] = I
            print(f"layer {l}, what a push {side}: 。 comes first for hers {pct(h.sum(), WIDTH)}, random directions "
                  f"{100 * float(r.double().mean()):.1f}%; at least half goes to line structure: {show(perm_test(I, g))}")
        print(f"both layers, {side}: at least half goes to line structure: {show(perm_test(torch.cat([T3[0], T3[1]]), g))}")
    nar = narrow(M["cls"])
    share = ls(D)
    print(f"line-structure share of the push, median over the {int(nar.sum())} narrow writers {med(share[nar]):.2f}, "
          f"lowest {float(share[nar].min()):.2f}")
    print("L1 n43: line structure takes " + f"{float(share[1, 43]):.2f} of its push; 嗎 嘛 吧 呢 together "
          + f"{float(sum(M['sw']['d'][1, 43, Q90, m.id[c]] for c in '嗎嘛吧呢') / M['push']['M'][1, 43]):.2f}")


def words(data):
    """POST-HOC 6: for neurons narrow on a real character in their own moments, the push split by what they read."""
    M = view(data, "main")
    C = M["d"]["bigram"]
    chunks = states(corpus(CORPORA["main"]))
    nn = narrow(M["ncls"]) & ~torch.isin(M["nat"]["order"][..., 0], torch.tensor(LINE))
    hdr("POST-HOC 6 — word finishing, neuron by neuron (own moments, natural vs off, main corpus)")
    print("for the three characters it fires on most: share of its firings, probability it adds to its first character")
    print("there, and how often she follows that character with it (times written)")
    for l, j in torch.nonzero(nn).tolist():
        w = int(M["nat"]["order"][l, j, 0])
        add, cnt = torch.zeros(VOC, dtype=torch.float64), torch.zeros(VOC, dtype=torch.float64)
        for c in chunks:
            a = c[f"act{l}"][..., j]
            f = a > THETA * M["reads"][l]["mx"][j]
            p0 = effect(l, c[f"post{l}"] - a[..., None] * SECOND[l][:, j], c)[0][..., w].exp()
            add.index_add_(0, c["ids"][f], (c["P"][..., w] - p0)[f])
            cnt.index_add_(0, c["ids"][f], torch.ones(int(f.sum()), dtype=torch.float64))
        assert torch.equal(cnt, M["reads"][l]["k"][:, j])
        top = cnt.argsort(descending=True)[:3].tolist()
        rest = float((add.sum() - add[top].sum()) / (cnt.sum() - cnt[top].sum()).clamp(min=1))
        print(f"   L{l} n{j:<3d} -> {fmt(w)}: " + "; ".join(
            f"after {fmt(c)} ({100 * float(cnt[c] / cnt.sum()):.0f}%) {float(add[c] / cnt[c]):+.3f}, she writes "
            f"{fmt(c)}{fmt(w)} {float(C[c, w] / C[c].sum()):.2f} of the time ({int(C[c, w])}x)" for c in top)
            + f"; after everything else {rest:+.3f}")


if __name__ == "__main__":
    hdr("SETUP AND CHECKS")
    h0 = sha()
    print(f"weights sha256 at start: {h0}")
    if os.path.exists(CACHE):
        data = torch.load(CACHE, weights_only=True)
        if data.get("cfg") != CFG or data.get("weights") != h0:
            print("FATAL: sweep.pt belongs to another configuration")
            sys.exit(1)
        print("sweep loaded from sweep.pt; its checks, printed when it was computed:")
        print(data["checks"], end="")
    else:
        import contextlib
        import io
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                data = compute()
        finally:
            print(buf.getvalue(), end="")
        data.update(cfg=CFG, weights=h0, checks=buf.getvalue())
        torch.save(data, CACHE)
    report(data)
    if os.path.exists(POST):
        po = torch.load(POST, weights_only=True)
        if po.get("cfg") != CFG or po.get("weights") != h0:
            print("FATAL: posthoc.pt belongs to another configuration")
            sys.exit(1)
    else:
        po = own_sweep(data)
        po.update(cfg=CFG, weights=h0)
        torch.save(po, POST)
    posthoc(data, po)
    words(data)
    h1 = sha()
    print(f"\nweights sha256 at end:   {h1}")
    print(f"weights unchanged: {h1 == h0}")
