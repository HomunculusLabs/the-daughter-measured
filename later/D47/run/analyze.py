"""D47 — image, then person (run 20261224-wave6-D47). Rules: PREREG.md beside this file.

    python analyze.py --probe      timing of the generator; prints no text and no measure
    python analyze.py --smoke N    the whole script on throwaway seeds, for debugging
    python analyze.py              the run
    python analyze.py --explore    only the EXPLORATORY part (added after the verdict), on the saved poems
"""
import copy
import gzip
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter

sys.dont_write_bytecode = True  # wave worker: leave nothing outside this run dir
RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN))
sys.path.insert(0, LANE)
from tools.common import WDIR, load, poem  # noqa: E402

import torch  # noqa: E402
from daughter import rms_norm  # noqa: E402

torch.set_grad_enabled(False)
T0 = time.time()
SMOKE = int(sys.argv[sys.argv.index("--smoke") + 1]) if "--smoke" in sys.argv else 0
EXPLORE = "--explore" in sys.argv
SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
POEMS = SMOKE or 10_000                    # PREREG's size rule
FIRST = 9_700_001 if SMOKE else 4_700_001
SEED, DRAWS, FEW = 20261224, 60 if SMOKE else 1000, 30 if SMOKE else 300
TEMP = 0.85
ENDS = "。，？！\n"                          # these and `~` end a clause
MARKS = ENDS + " "
D12, D15, D42, D43 = (os.path.join(LANE, "runs", d) for d in ("20261224-wave2-D12", "20261224-wave2-D15", "20261224-wave5-D42", "20261224-neon1-D43"))

ROWS = (32, 33, 34, 35, 36, 37, 38, 92)     # D15: flowers, trees, cold, rivers and boats, what falls, wind, sky, nature nouns
WIDER = (16, 20, 39, 41)                    # seasons, night, light, land and world
STATED = "月花雪風雨雲星霜春秋冬山水夜晚梨桃荷蝶"
PERSONS = "我你妳君"
PERSONS_D42 = "我吾你妳汝君她他"
NAMED = "月花梨枝"                           # images that are agents' names too (D42, E8)
OPENERS, CLOSERS = "我你唱來", "誰呢嗎永生歲憶忘"  # D43's groups


def hdr(s):
    print("\n" + "=" * 100 + f"\n{s}\n" + "=" * 100, flush=True)


def gate(name, ok):
    print(f"{name}: {'OK' if ok else 'FAILED'}", flush=True)
    if not ok:
        print(f"BLOCKED: {name}")
        sys.exit(1)


def show(text):
    return text.replace("\n", "⏎")


# ====================================================================== writing poems
def batch(m, seeds, pointer, n=80):
    """generate("~", n, 0.85, seed) for many seeds at once (D42's version of D08's fast_poems, checked in G2).
    pointer=False is D06's cut: the vocabulary gets all of the probability."""
    B, W, width, half, V = len(seeds), m.W, m.c["width"], m.c["width"] // 2, m.c["vocab"]
    gens = [torch.Generator().manual_seed(s) for s in seeds]
    ids = torch.full((B, n + 1), m.id["~"], dtype=torch.long)
    heads = [f"layers.{l}.heads.{i}" for l in range(m.c["layers"]) for i in range(m.c["heads"])]
    keys = {k: torch.zeros(B, n, width, dtype=torch.float64) for k in heads + ["pointer"]}
    vals = {k: torch.zeros(B, n, width, dtype=torch.float64) for k in heads}
    before = {k: torch.zeros(B, half, dtype=torch.float64) for k in keys}

    def score(h, name, index, t):
        k = h @ W[name + ".k"].T
        keys[name][:, t, :half], keys[name][:, t, half:] = before[name], k[:, half:]
        before[name] = k[:, :half]
        q = h @ W[name + ".q"].T
        return (keys[name][:, :t + 1] @ q[:, :, None])[:, :, 0] / width ** 0.5 + W[f"position.{index}"][t, :t + 1]

    for t in range(n):
        x = m.embed[ids[:, t]]
        for l in range(m.c["layers"]):
            h, add_ = rms_norm(x), 0
            for i in range(m.c["heads"]):
                name = f"layers.{l}.heads.{i}"
                a = score(h, name, i, t).softmax(-1)
                vals[name][:, t] = h @ W[name + ".v"].T
                add_ = add_ + (a[:, None] @ vals[name][:, :t + 1])[:, 0] @ W[name + ".o"].T
            x = x + add_
            x = x + (rms_norm(x) @ W[f"layers.{l}.first"].T).relu() @ W[f"layers.{l}.second"].T
        x = rms_norm(x)
        logits = x @ m.unembed.T + W["bias"][t]
        if pointer:
            both = torch.cat([logits, score(x, "pointer", m.c["heads"], t)], -1).softmax(-1)
            p = both[:, :V].scatter_add(1, ids[:, :t + 1], both[:, V:])
        else:
            p = logits.softmax(-1)
        lp = p.log()
        lp[:, 1] = -torch.inf  # generate() never writes the unknown character
        pr = (lp / TEMP).softmax(-1)
        for b in range(B):
            ids[b, t + 1] = torch.multinomial(pr[b], 1, generator=gens[b])
    return [m.decode(r) for r in ids.tolist()]


def stock(m, seed, pointer):
    """stock generate(); without the pointer its scores are set to minus infinity and nothing else is touched"""
    if pointer:
        return poem(m, seed)
    plain = m._scores
    m._scores = lambda x, name, index: torch.full_like(plain(x, name, index), -torch.inf) if name == "pointer" else plain(x, name, index)
    try:
        return poem(m, seed)
    finally:
        del m._scores


def read_set(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        return [json.loads(x) for x in f]


def fresh(m, name, pointer, first=FIRST, size=250):
    path = os.path.join(RUN, f"poems-{name}.jsonl.gz")
    if not SMOKE and os.path.exists(path):
        out = read_set(path)
        if len(out) == POEMS:
            print(f"set {name}: read back from {os.path.basename(path)}", file=sys.stderr)
            return out
    out, t0, seeds = [], time.time(), list(range(first, first + POEMS))
    for i in range(0, POEMS, size):
        out += batch(m, seeds[i:i + size], pointer)
    print(f"set {name}: {POEMS} poems in {time.time() - t0:.0f} s", file=sys.stderr, flush=True)
    if not SMOKE:
        with open(path, "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as f:
            f.write("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in out).encode("utf8"))
    return out


# ====================================================================== reading poems
class Text:
    """the clauses of a list of poems, as flat tensors in reading order"""

    def __init__(self, m, texts, ends=ENDS):
        self.texts, self.P, self.V = texts, len(texts), len(m.vocab)
        rows, st, ids, owner, cpos, self.words, self.close = [], [], [], [], [], [], []
        for p, t in enumerate(texts):
            k = j = start = 0
            cur, seen = "", set()
            for pos, ch in enumerate(t + "\0"):
                if ch in "~\0" or ch in ends:
                    if cur:
                        if j == 0:
                            k += 1
                            st.append([p, k, 0])
                        j += 1
                        comma = j > 1 and self.close[-1] == "，"
                        rows.append((p, len(st) - 1, k, j, start, m.id[cur[0]], len(cur), ch != "\0", t.index(cur[0]) == start, cur in seen, comma))
                        self.words.append(cur)
                        self.close.append(ch.replace("\0", ""))
                        if ch != "\0":
                            seen.add(cur)
                        cur = ""
                    if ch == "~":
                        if j:
                            st[-1][2] = 1
                        j = 0
                elif ch not in MARKS:
                    if not cur:
                        start = pos
                    ids.append(m.id[ch])
                    owner.append(len(rows))
                    cpos.append(pos)
                    cur += ch
        L = lambda xs: torch.tensor(xs, dtype=torch.long)  # noqa: E731
        c = L(rows).T
        self.N = len(rows)
        self.p, self.s, self.k, self.j, self.start, self.first, self.len = c[:7]
        self.done, self.new, self.rep, self.comma = (x.bool() for x in c[7:])
        self.place = (self.start - 1) // 10
        self.ids, self.owner, self.cpos = L(ids), L(owner), L(cpos)
        self.map = torch.arange(self.N)
        self.st_p, self.st_k, self.st_closed = L(st).T
        S = len(st)
        self.size = torch.bincount(self.s, minlength=S)                 # clauses of each stanza
        self.whole = torch.bincount(self.s[self.done], minlength=S)     # complete ones
        self.head = torch.cumsum(self.size, 0) - self.size              # its first clause
        self.closed = torch.bincount(self.st_p, weights=self.st_closed.double(), minlength=self.P).long()  # closed stanzas per poem
        self.next = ((self.p[:-1] == self.p[1:]) & self.done[:-1] & self.done[1:]).nonzero().flatten()
        self.all = torch.ones(self.N, dtype=torch.bool)

    def count(self, ind):
        """characters of a set in every clause"""
        return torch.bincount(self.owner, weights=ind[self.ids].double(), minlength=self.N)[self.map]

    def dealt(self, g, cut_too):
        """a copy in which the clauses of every poem really are shuffled over its slots (the cut one stays put unless cut_too)"""
        T = copy.copy(self)
        T.map = redeal(self.p * 2 + (self.done & (not cut_too)).long(), g)
        T.first, T.len = self.first[T.map], self.len[T.map]
        return T


def redeal(s, g):
    """a random permutation that stays inside each stratum"""
    out = torch.empty(len(s), dtype=torch.long)
    out[torch.argsort(s, stable=True)] = torch.argsort(s.double() + torch.rand(len(s), generator=g, dtype=torch.float64))
    return out


# ====================================================================== sums per poem, bootstrap
CACHE = {}


def weights(P, n=None):
    """row 0 takes every poem once, rows 1.. are the resamples: the same ones for every measure and both arms"""
    if P not in CACHE:
        g, W = torch.Generator().manual_seed(SEED), torch.ones(DRAWS + 1, P, dtype=torch.float64)
        for r in range(1, DRAWS + 1):
            W[r] = torch.bincount(torch.randint(P, (P,), generator=g), minlength=P).double()
        CACHE[P] = W
    return CACHE[P] if n is None else CACHE[P][:n + 1]


def add(P, p, val=None, cell=None, C=1):
    """sum of val per poem (and cell)"""
    key = p if cell is None else p * C + cell
    return torch.bincount(key, weights=None if val is None else val.double(), minlength=P * C).view(P, C).double()


def ci(v):
    x = v[1:][~v[1:].isnan()]
    return float(x.quantile(0.025)), float(x.quantile(0.975))


def fr(v):
    return "{:.2f} [{:.2f}, {:.2f}]".format(float(v[0]), *ci(v))


def fp(v):
    return "{:.1f}% [{:.1f}, {:.1f}]".format(100 * float(v[0]), *(100 * x for x in ci(v)))


def fd(v):
    return "{:+.1f} [{:+.1f}, {:+.1f}]".format(100 * float(v[0]), *(100 * x for x in ci(v)))


# ====================================================================== the three effects
def opening(T, W, hit, first=None, later=None):
    """share of hits among first clauses, and among later ones at the same place; the same for each poem's clauses dealt out again"""
    a, b = T.j == 1 if first is None else first, T.j > 1 if later is None else later
    hit, P = hit.double(), T.P
    e = add(P, T.p[a | b], hit[a | b]) / add(P, T.p[a | b]).clamp_min(1)
    f, l = add(P, T.p[a], None, T.place[a], 8), add(P, T.p[b], None, T.place[b], 8)
    S = W @ torch.cat([f, add(P, T.p[a], hit[a]), l, add(P, T.p[b], hit[b], T.place[b], 8), f.sum(1, True) * e, l * e], 1)
    F, FH, L, LH, NF, NL = S.split([8, 1, 8, 8, 1, 8], 1)
    n, mix, L = F.sum(1), F / F.sum(1, True), L.clamp_min(1e-9)
    o, x, o0, x0 = FH[:, 0] / n, (mix * LH / L).sum(1), NF[:, 0] / n, (mix * NL / L).sum(1)
    return {"o": o, "x": x, "r": o / x, "r0": o0 / x0, "R": o / x / (o0 / x0), "d": o - x - (o0 - x0), "raw": o - x, "n": int(a.sum()), "m": int(b.sum())}


def drift(T, W, image, person, keep=None):
    """stanzas with 4+ complete clauses: share of persons and of images in the word characters of clause 1, 2, 3, 4"""
    x = (T.j <= 4) & (T.whole[T.s] >= 4)
    x = x if keep is None else x & keep
    q = T.j[x] - 1
    S = W @ torch.cat([add(T.P, T.p[x], v[x], q, 4) for v in (T.len, T.count(person), T.count(image))], 1)
    n, p, i = S.split(4, 1)
    p, i = p / n, i / n
    return {"p": p, "i": i, "r": p[:, 3] / p[:, 0], "step": p[:, 1:] - p[:, :-1], "d": p[:, 3] - p[:, 0], "n": int(((T.whole >= 4)).sum())}


def order(T, W, image, person, keep=None):
    """neighbouring complete clauses, one with an image and no person, one the other way: how often is the image first?"""
    i, h = T.count(image) > 0, T.count(person) > 0
    I, H, a = i & ~h, h & ~i, T.next
    ok = torch.ones(len(a), dtype=torch.bool) if keep is None else keep[a] & keep[a + 1]
    same = T.s[a] == T.s[a + 1]
    fw, bw = I[a] & H[a + 1] & ok, H[a] & I[a + 1] & ok
    S = W @ torch.cat([add(T.P, T.p[a[z]]) for z in (fw & same, bw & same, fw & ~same, bw & ~same)], 1)
    return {"in": S[:, 0] / (S[:, 0] + S[:, 1]), "over": S[:, 2] / (S[:, 2] + S[:, 3]), "n": S[0].long().tolist()}


def effects(T, W, image, person):
    return opening(T, W, image[T.first]), drift(T, W, image, person), order(T, W, image, person)


def kept(on, off):
    """size without the pointer / size with it"""
    return off[0]["d"] / on[0]["d"], off[1]["d"] / on[1]["d"], (off[2]["in"] - 0.5) / (on[2]["in"] - 0.5)


def print_effects(lab, E):
    a, b, c = E
    print(f"{lab}")
    print(f"   1 opening: {fp(a['o'])} of {a['n']} first clauses open on an image, {fp(a['x'])} of the later ones at the same place ({a['m']}); times {fr(a['r'])}")
    print(f"       shuffled null {fr(a['r0'])}; times the null {fr(a['R'])}; above the null {fd(a['d'])} points")
    print(f"   2 drift, clauses 1 2 3 4 of {b['n']} stanzas: persons " + "  ".join(fp(b["p"][:, z]) for z in range(4)) + f"; clause 4 / clause 1 {fr(b['r'])}")
    print("       steps " + "  ".join(fd(b["step"][:, z]) for z in range(3)) + f" points, in all {fd(b['d'])}; shuffled null 1 and 0")
    print("       images " + "  ".join(fp(b["i"][:, z]) for z in range(4)))
    print(f"   3 order, image first: inside a stanza {fp(c['in'])} ({c['n'][0]} against {c['n'][1]}), across a ~ {fp(c['over'])} ({c['n'][2]} against {c['n'][3]}); shuffled null 50%", flush=True)


def bars(on, off):
    a, b, c = on
    k = kept(on, off)
    return {1: ci(a["r"])[0] >= 1.8 and ci(a["R"])[0] >= 1.8,
            2: all(ci(b["step"][:, z])[0] > 0 for z in range(3)) and ci(b["r"])[0] >= 1.4,
            3: ci(c["in"])[0] >= 0.6 and ci(c["over"])[1] < 0.5,
            4: all(ci(x)[0] >= 2 / 3 for x in k)}


def verdict(on, off, ok):
    """on, off: FRESH; ok: bars met on FRESH and on REUSED"""
    a, b, c = on
    if not (ci(a["R"])[0] > 1 or ci(b["r"])[0] > 1 or ci(c["in"])[0] > 0.5):
        return "NO STRUCTURE"
    if float(a["r"][0]) < 1.3 or float(a["R"][0]) < 1.3 or float(kept(on, off)[0][0]) <= 1 / 3:
        return "REFUTED"
    return "SUPPORTED" if all(all(x.values()) for x in ok) else "PARTIALLY SUPPORTED"


# ====================================================================== the labels
def lift(T, W, image, person):
    """L1. stanzas with 2+ complete clauses whose first clause names no person: does an image opening bring a person in clause 2?"""
    h = T.count(person) > 0
    f = T.head[T.whole >= 2]
    f = f[~h[f]]
    u, v, p, P = image[T.first[f]], h[f + 1], T.p[f], T.P
    n, U, V, UV = add(P, p), add(P, p, u), add(P, p, v), add(P, p, u & v)
    two = (n >= 2).double()
    S = W @ torch.cat([UV * two, U * V / n.clamp_min(1) * two, UV, U, V - UV, n - U], 1)
    return {"L": S[:, 0] / S[:, 1], "yes": S[:, 2] / S[:, 3], "no": S[:, 4] / S[:, 5], "n": int(n.sum()), "u": int(U.sum()), "two": int((n * two).sum()), "poems": int(two.sum())}


def arc(T, W, sets):
    """L2. poem scale (final against first closed stanza), the same with the clause number held fixed, and the reset at a `~`"""
    P, nc = T.P, T.closed
    many = nc[T.p] >= 2
    one, two = many & (T.k == 1), many & (T.k == nc[T.p])
    x = one | two
    cell = two[x].long() * 4 + T.j[x].clamp(max=4) - 1
    # a closed stanza with 2+ clauses, z its last clause, b the first clause of the next stanza
    s = ((T.st_closed == 1) & (T.size >= 2)).nonzero().flatten()
    s = s[s + 1 < len(T.st_p)]
    s = s[(T.st_p[s] == T.st_p[s + 1]) & T.done[T.head[(s + 1)]]]
    trio = torch.cat([T.head[s], T.head[s + 1] - 1, T.head[s + 1]])
    tc = torch.arange(3).repeat_interleave(len(s))
    d1, d2 = T.done & (T.j == 1), T.done & (T.j > 1)
    vals = [T.len.double()] + [T.count(v) for v in sets.values()]
    S = [W @ add(P, T.p[x], v[x], cell, 8) for v in vals]
    R = [W @ add(P, T.p[trio], v[trio], tc, 3) for v in vals]
    F = [W @ add(P, T.p[d1], v[d1], T.place[d1], 8) for v in vals]
    G = [W @ add(P, T.p[d2], v[d2], T.place[d2], 8) for v in vals]
    n1, n2 = S[0][:, :4], S[0][:, 4:]
    w = (n1 + n2) * (n1 > 0) * (n2 > 0)
    w = w / w.sum(1, True)
    out = {"n": int(one.logical_and(T.j == 1).sum()), "trios": len(s), "clauses": (float((T.size[T.s[one & (T.j == 1)]]).double().mean()), float((T.size[T.s[two & (T.j == 1)]]).double().mean()))}
    for z, name in enumerate(sets, 1):
        c1, c2 = S[z][:, :4], S[z][:, 4:]
        r = {"first": c1.sum(1) / n1.sum(1), "final": c2.sum(1) / n2.sum(1), "fixed": (w * (c2 / n2.clamp_min(1e-9) - c1 / n1.clamp_min(1e-9))).sum(1)}
        r["g"] = r["final"] - r["first"]
        r["left"] = r["fixed"] / r["g"]
        r["a"], r["z"], r["b"] = (R[z] / R[0]).T
        r["reset"] = (r["b"] - r["z"]) / (r["a"] - r["z"])
        mix = F[0] / F[0].sum(1, True)
        r["c1"], r["c2"] = F[z].sum(1) / F[0].sum(1), (mix * G[z] / G[0].clamp_min(1e-9)).sum(1)
        out[name] = r
    return out


def arc_label(r):
    (glo, ghi), (rlo, rhi) = ci(r["g"]), ci(r["reset"])
    if glo <= 0 <= ghi:
        return "no arc"
    if (float(r["g"][0]) > 0) != (float(r["z"][0]) > float(r["a"][0])):
        return "opposite arcs"
    llo, lhi = ci(r["left"])
    if rhi < 1 / 3:
        return "one drift, the ~ hardly matters"
    if lhi <= 1 / 3:
        return "the arc is the stanza's gradient seen from afar"
    return "two gradients" if rlo > 2 / 3 and llo > 2 / 3 else "mixed"


def d43_rule(texts, group):
    """D43's own counting: closed, non-empty segments; every character except `~` counts. Per poem: n first, hits first, n final, hits final"""
    out = []
    for t in texts:
        s = [x for x in t.split("~")[1:-1] if x]
        out.append([len(s[0]), sum(c in group for c in s[0]), len(s[-1]), sum(c in group for c in s[-1])] if len(s) >= 2 else [0] * 4)
    return torch.tensor(out, dtype=torch.float64)


def profile(T):
    """for every character: log ratio of later to first clauses (same places), and of final to first stanzas (clause number fixed)"""
    V, x = T.V, T.done[T.owner]
    c, o = T.ids[x], T.owner[x]

    def table(keep, cell, C):
        k = keep[o]
        return torch.bincount(cell[o[k]] * V + c[k], minlength=C * V).view(C, V).double()
    f, l = table(T.j == 1, T.place, 8), table(T.j > 1, T.place, 8)
    w = f.sum(1) / f.sum()
    r = (w[:, None] * l / l.sum(1, True).clamp_min(1)).sum(0)
    clause = ((r * f.sum() + 0.5) / (f.sum(0) + 0.5)).log()
    nc = T.closed[T.p]
    jj = T.j.clamp(max=4) - 1
    a, b = table((nc >= 2) & (T.k == 1), jj, 4), table((nc >= 2) & (T.k == nc), jj, 4)
    na, nb = a.sum(1), b.sum(1)
    w = (na + nb) / (na + nb).sum()
    n = min(float(na.sum()), float(nb.sum()))
    ra, rb = ((w[:, None] * v / v.sum(1, True).clamp_min(1)).sum(0) for v in (a, b))
    return clause, ((rb * n + 0.5) / (ra * n + 0.5)).log(), torch.bincount(c, minlength=V)


def rank(x):
    """ranks, ties shared"""
    s, i = x.sort()
    _, inv, cnt = torch.unique_consecutive(s, return_inverse=True, return_counts=True)
    end = cnt.cumsum(0).double()
    r = torch.empty(len(x), dtype=torch.float64)
    r[i] = ((end - cnt + 1 + end) / 2)[inv]
    return r


def spearman(x, y):
    x, y = rank(x), rank(y)
    x, y = x - x.mean(), y - y.mean()
    return float((x * y).sum() / (x.norm() * y.norm()))


def steps(m, T, image, person, word, size=200):
    """L3. at every step of her finished poems: odds of an image (a person) given that a word character comes, at her temperature;
    whole, the part that comes from the vocabulary, and with the pointer muted at that one step"""
    ids = torch.tensor([m.encode(t) for t in T.texts])
    out = torch.zeros(7, T.P, 80, dtype=torch.float64)

    def heat(p):
        q = p.clone()
        q[..., 1] = 0
        q = q ** (1 / TEMP)
        return q / q.sum(-1, True)
    for lo in range(0, T.P, size):
        x, c = ids[lo:lo + size, :80], {}
        p = m.forward(x, c).exp()
        v = (p - torch.zeros_like(p).scatter_add_(2, x[:, None, :].expand(-1, 80, -1), c["copy"])).clamp_min(0)
        q, mute = heat(p), heat(v)
        qw, mw = q[..., word].sum(-1), mute[..., word].sum(-1)
        own = q * v / p.clamp_min(1e-300)
        for z, ind in enumerate((image, person)):
            out[3 * z, lo:lo + size] = q[..., ind].sum(-1) / qw
            out[3 * z + 1, lo:lo + size] = own[..., ind].sum(-1) / qw
            out[3 * z + 2, lo:lo + size] = mute[..., ind].sum(-1) / mw
        out[6, lo:lo + size] = c["copy"].sum(-1)
    return out


def carry(T, W, image):
    """L4a. neighbouring stanzas that both open on an image, against stanza k+1 dealt out again across poems at the same k"""
    i = (T.st_p[:-1] == T.st_p[1:]).nonzero().flatten()
    x, y = image[T.first[T.head[i]]], image[T.first[T.head[i + 1]]]
    k, p = T.st_k[i].clamp(max=6) - 1, T.st_p[i]
    S = W @ torch.cat([add(T.P, p, v, k, 6) for v in (torch.ones(len(i)), x, y)] + [add(T.P, p, x & y)], 1)
    n, X, Y, B = S.split([6, 6, 6, 1], 1)
    e = (X * Y / n.clamp_min(1e-9)).sum(1)
    return {"both": B[:, 0] / n.sum(1), "null": e / n.sum(1), "r": B[:, 0] / e, "after": B[:, 0] / X.sum(1), "n": len(i)}


# ====================================================================== gates
HAND = ["~月兒。我來。你的花。愛你。~風起，我聽。~雪。 雪。\n君在。~來。你來？月", "~我。雪。"]


def by_hand(m, image, person):
    """every count of HAND worked out on paper"""
    T, W = Text(m, HAND), torch.ones(1, 2, dtype=torch.float64)
    a, b, c = effects(T, W, image, person)
    g, l = arc(T, W, {"i": image, "p": person}), lift(T, W, image, person)
    hit, late = image[T.first], (T.j == 1) & (T.k >= 2)
    new, old, y = opening(T, W, hit & T.new, late), opening(T, W, hit & ~T.new, late), carry(T, W, image)
    eq = lambda v, w: abs(float(v) - w) < 1e-9  # noqa: E731
    return [T.N == 14, T.start.tolist() == [1, 4, 7, 11, 15, 18, 22, 25, 28, 32, 34, 37, 1, 3], T.place.tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 0, 0],
            T.rep.nonzero().flatten().tolist() == [7], T.comma.nonzero().flatten().tolist() == [5], (~T.done).nonzero().flatten().tolist() == [11], T.closed.tolist() == [3, 0],
            eq(a["o"], 3 / 5), eq(a["x"], 1 / 3), eq(a["r"], 9 / 5), eq(a["r0"], 78 / 77), eq(a["R"], 231 / 130), eq(a["d"], 47 / 180),
            all(eq(x, y_) for x, y_ in zip(b["p"][0], (0, 1 / 2, 1 / 3, 1 / 2))), all(eq(x, y_) for x, y_ in zip(b["i"][0], (1 / 2, 0, 1 / 3, 0))), b["n"] == 1,
            c["n"] == [3, 1, 0, 2], eq(c["in"], 3 / 4), eq(c["over"], 0),
            eq(l["L"], 8 / 9), eq(l["yes"], 2 / 3), eq(l["no"], 1), (l["n"], l["u"]) == (4, 3),
            eq(g["p"]["g"], -1 / 12), eq(g["i"]["g"], 5 / 18), eq(g["p"]["fixed"], -2 / 33), eq(g["i"]["fixed"], 17 / 66), eq(g["p"]["left"], 8 / 11),
            eq(g["i"]["reset"], 5 / 6), eq(g["p"]["reset"], 1), g["trios"] == 3, g["n"] == 1,
            eq(new["o"], 2 / 3), eq(new["x"], 0), eq(old["o"], 0), eq(old["x"], 1 / 3), eq(y["both"], 2 / 3), eq(y["null"], 2 / 3)]


def sha():
    return hashlib.sha256(open(os.path.join(WDIR, "model.safetensors"), "rb").read()).hexdigest()


def indicator(m, chars=None, rows=None):
    out = torch.zeros(len(m.vocab), dtype=torch.bool)
    if rows is not None:
        out |= (m.W["descriptors"][list(rows)] > 0.3).any(0)
    if chars:
        out[[m.id[c] for c in chars]] = True
    return out


def gates(m, image, person, B_on):
    hdr("GATES")
    gate(f"G1 weights sha256 {sha()}", sha() == SHA)
    for lab, pointer in (("with", True), ("without", False)):
        seeds = list(range(FIRST, FIRST + 9)) + [1, 2, 3]
        same = sum(a == stock(m, s, pointer) for a, s in zip(batch(m, seeds, pointer), seeds))
        gate(f"G2 batched generator {lab} the pointer = stock generate(), {same} of 12 poems", same == 12)
    # D42's E4: thirds of the poem instead of my places, its 50 images, its 8 persons
    i50, p8, W = indicator(m, rows=ROWS), indicator(m, PERSONS_D42), torch.ones(1, B_on.P, dtype=torch.float64)
    T = copy.copy(B_on)
    T.place = (T.start > 27).long() + (T.start > 54).long()
    a, b, c = opening(T, W, i50[T.first]), drift(T, W, i50, p8), order(T, W, i50, p8)
    a_ = T.next[(T.s[T.next] == T.s[T.next + 1])]
    i, h = T.count(i50) > 0, T.count(p8) > 0
    fw, bw, top = i[a_] & ~h[a_] & h[a_ + 1] & ~i[a_ + 1], h[a_] & ~i[a_] & i[a_ + 1] & ~h[a_ + 1], T.j[a_] == 1
    pairs = [int(z.sum()) for z in (fw & top, bw & top, fw & ~top, bw & ~top)]
    got = f"{100 * float(a['o'][0]):.1f}% {100 * float(a['x'][0]):.1f}% {float(a['r'][0]):.2f}; images " + " ".join(f"{100 * float(x):.1f}" for x in b["i"][0]) + "; persons " + " ".join(f"{100 * float(x):.1f}" for x in b["p"][0]) + f"; pairs {pairs}"
    gate(f"G3 D42's E4 on set B: {got}", got == "20.0% 9.0% 2.21; images 14.2 9.3 7.3 6.0; persons 14.8 18.8 20.9 23.8; pairs [3427, 1204, 4775, 2994]" and sum(c["n"][:2]) == sum(pairs))
    old = [x["text"] for x in json.load(open(os.path.join(D43, "poems.json"), encoding="utf8"))]
    o, z = d43_rule(old, OPENERS).sum(0).long().tolist(), d43_rule(old, CLOSERS).sum(0).long().tolist()
    gate(f"G3 D43 on its poems: openers {o[1]} of {o[0]} and {o[3]} of {o[2]}, closers {z[1]} and {z[3]}", (o, z[1], z[3]) == ([5346, 857, 6186, 1203], 150, 126))
    ok = by_hand(m, image, person)
    gate(f"G5 poems written by hand, {sum(ok)} of {len(ok)} counts as worked out on paper", all(ok))


def placebo(T, image, person, rounds=10):
    g, W, r = torch.Generator().manual_seed(SEED + 47), torch.ones(1, T.P, dtype=torch.float64), torch.zeros(5, dtype=torch.float64)
    for _ in range(rounds):
        A, B = T.dealt(g, True), T.dealt(g, False)
        c = order(B, W, image, person)
        r += torch.tensor([float(x) for x in (opening(A, W, image[A.first])["R"], drift(B, W, image, person)["r"], c["in"], c["over"], lift(B, W, image, person)["L"])]) / rounds
    print(f"G4 placebo, clauses really shuffled inside each poem: effect 1 {r[0]:.3f}, effect 2 {r[1]:.3f}, effect 3 inside {100 * r[2]:.1f}% and across {100 * r[3]:.1f}%, lift {r[4]:.3f}")
    ok = abs(r[0] - 1) <= 0.05 and abs(r[1] - 1) <= 0.05 and abs(r[2] - 0.5) <= 0.02 and abs(r[3] - 0.5) <= 0.02 and abs(r[4] - 1) <= 0.05
    if SMOKE:
        print("G4 not judged on a smoke test")
    else:
        gate("G4 effects 1, 2 and the lift within 0.05 of 1, effect 3 within 2 points of 50%", bool(ok))


# ====================================================================== the parts of the output
def part_corpus(sets):
    hdr("THE POEMS")
    for lab, T in sets.items():
        d = T.done
        print(f"{lab}: {T.P} poems, {len(T.st_p)} stanzas ({len(T.st_p) / T.P:.2f} per poem), {T.N} clauses, {int(d.sum())} complete; "
              f"{100 * float((T.size == 1).double().mean()):.1f}% of stanzas have one clause; mean clause {float(T.len[d].double().mean()):.2f} characters")


def part_verdict(R):
    hdr("THE THREE EFFECTS (bars: whole 95% interval, on FRESH and on REUSED)")
    for lab in ("FRESH", "REUSED", "A", "B"):
        print_effects(f"{lab}, with the pointer", R[lab][0])
        print_effects(f"{lab}, without the pointer", R[lab][1])
        k = kept(*R[lab])
        print(f"{lab}, kept without the pointer: opening {fr(k[0])}, drift {fr(k[1])}, order {fr(k[2])}\n")
    ok = [bars(*R[lab]) for lab in ("FRESH", "REUSED")]
    for n, what in ((1, "the opening, 1.8 times, before and after the null"), (2, "the drift, up at every step and 1.4 times"), (3, "the order, 60% inside and under 50% across a ~"), (4, "not echo, 2/3 kept in all three")):
        print(f"bar {n} ({what}): FRESH {'met' if ok[0][n] else 'MISSED'}, REUSED {'met' if ok[1][n] else 'MISSED'}")
    print(f"PREREGISTERED VERDICT: {verdict(*R['FRESH'], ok)}   (bars met on FRESH {sum(ok[0].values())} of 4, on REUSED {sum(ok[1].values())} of 4)")


def part_l1(m, sets, image, person):
    hdr("L1 — ONE FIGURE OR TWO HABITS? (stanzas with 2+ complete clauses whose first clause names no person)")
    for lab, T in sets.items():
        x = lift(T, weights(T.P), image, person)
        lo, hi = ci(x["L"])
        name = "a figure" if lo > 1.1 else "images keep the person away" if hi < 0.9 else "two habits side by side" if lo >= 0.9 and hi <= 1.1 else "undecided"
        print(f"{lab}: {x['n']} stanzas, {x['u']} open on an image. The second clause names a person after an image {fp(x['yes'])}, after another opening {fp(x['no'])}")
        print(f"   lift inside the poem ({x['two']} stanzas in {x['poems']} poems) {fr(x['L'])}: {name}")


def part_l2(m, sets, image, person):
    hdr("L2 — IS IT D43's ARC?")
    A = {lab: arc(T, weights(T.P), {"images": image, "persons": person}) for lab, T in sets.items()}
    for lab, x in A.items():
        print(f"{lab}: {x['n']} poems with two or more closed stanzas; clauses in the first stanza {x['clauses'][0]:.2f}, in the final one {x['clauses'][1]:.2f}; {x['trios']} stanzas followed by another")
        for name in ("images", "persons"):
            r = x[name]
            print(f"   {name}: first stanza {fp(r['first'])}, final {fp(r['final'])}, difference {fd(r['g'])} points; clause number held fixed {fd(r['fixed'])}, left {fr(r['left'])}")
            print(f"      first clause {fp(r['a'])}, last clause {fp(r['z'])}, first clause after the ~ {fp(r['b'])}; reset {fr(r['reset'])}")
            print(f"      at the same place in the poem: first clauses {fp(r['c1'])}, later ones {fp(r['c2'])}, difference {fd(r['c2'] - r['c1'])} points, times {fr(r['c2'] / r['c1'])}")
            print(f"      label: {arc_label(r)}")
    for corpus in ("FRESH", "REUSED"):
        for name in ("images", "persons"):
            print(f"{corpus}, {name}: poem-scale difference left without the pointer {fr(A[corpus + ' OFF'][name]['g'] / A[corpus + ' ON'][name]['g'])}")
    print("D43's own groups by D43's own rule (every character except ~ counts), per 1,000 characters:")
    for lab, T in sets.items():
        W = weights(T.P)
        for what, group in (("我 你 唱 來", OPENERS), ("誰 呢 嗎 永 生 歲 憶 忘", CLOSERS)):
            S = W @ d43_rule(T.texts, group)
            a, b = 1000 * S[:, 1] / S[:, 0], 1000 * S[:, 3] / S[:, 2]
            print(f"   {lab}, {what}: first {float(a[0]):.2f}, final {float(b[0]):.2f}, final / first {fr(b / a)}")
    fr_, re_ = profile(sets["FRESH ON"]), profile(sets["REUSED ON"])
    ok = ((fr_[2] >= (20 if SMOKE else 200)) & (re_[2] >= (20 if SMOKE else 200))).nonzero().flatten()
    c1, p1, c2, p2 = fr_[0][ok], fr_[1][ok], re_[0][ok], re_[1][ok]

    def rho(i):
        x, y, rc, rp = spearman(c1[i], p2[i]), spearman(c2[i], p1[i]), spearman(c1[i], c2[i]), spearman(p1[i], p2[i])
        return (x + y) / 2, rc, rp, (x + y) / 2 / math.sqrt(max(1e-9, rc * rp)) if rc * rp > 0 else math.nan
    g = torch.Generator().manual_seed(SEED + 48)
    b = torch.tensor([rho(torch.arange(len(ok)))] + [rho(torch.randint(len(ok), (len(ok),), generator=g)) for _ in range(DRAWS)], dtype=torch.float64)
    print(f"the same characters? {len(ok)} characters with 200+ uses in both: rank correlation of the two scales, taken from different corpora, {fr(b[:, 0])}; "
          f"each scale with itself across the corpora: clause {fr(b[:, 1])}, poem {fr(b[:, 2])}; corrected {fr(b[:, 3])}")
    both = (c1 + c2) / 2, (p1 + p2) / 2
    for what, v in zip(("later clauses", "final stanzas"), both):
        i = v.argsort(descending=True)
        pr = lambda q, v=v: "  ".join(f"{m.vocab[ok[z]]} {math.exp(float(v[z])):.2f}" for z in q.tolist())  # noqa: E731
        print(f"   more in {what}: {pr(i[:14])}\n   less in {what}: {pr(i.flip(0)[:14])}")


def part_l3(m, T, image, person):
    hdr("L3 — WHERE THE ODDS COME FROM, on the same page (FRESH ON)")
    word = torch.tensor([c not in "~＊" + MARKS for c in m.vocab])
    Q, W = steps(m, T, image, person, word), weights(T.P)
    t = T.start - 1
    at = lambda z: Q[z][T.p, t]  # noqa: E731
    hit = image[T.first].double()
    for lab, k in (("first", T.j == 1), ("later", T.j > 1)):
        d = add(T.P, T.p[k], (hit - at(0))[k])[:, 0]
        z = float(d.sum() / d.pow(2).sum().sqrt())
        name = f"G6 {lab} clauses: image openings counted {int(hit[k].sum())}, expected {float(at(0)[k].sum()):.0f}, z {z:+.2f}"
        print(name) if SMOKE else gate(name, abs(z) <= 4)
    x = {n: opening(T, W, v) for n, v in (("all", at(0)), ("voc", at(1)), ("copy", at(0) - at(1)), ("mute", at(2)), ("budget", at(6)))}
    print("effect 1, odds of opening on an image given that a word comes (first clauses; later ones at the same place; difference in points):")
    for n, lab in (("all", "whole"), ("voc", "from the vocabulary"), ("copy", "copied"), ("mute", "pointer muted at this one step")):
        print(f"   {lab:32s} {fp(x[n]['o'])}  {fp(x[n]['x'])}  {fd(x[n]['raw'])}")
    print(f"   pointer's share of the difference {fr(x['copy']['raw'] / x['all']['raw'])}; kept with the pointer muted at this one step {fr(x['mute']['raw'] / x['all']['raw'])}; times {fr(x['mute']['r'])}")
    print(f"   copy budget at these steps: first clauses {float(x['budget']['o'][0]):.3f}, later ones {float(x['budget']['x'][0]):.3f}")
    blank = m.forward(torch.tensor([[m.id["~"]]])).exp()[0, 0]
    blank[1] = 0
    blank = blank ** (1 / TEMP)
    train = torch.zeros(T.V, dtype=torch.float64)
    for ln in open(os.path.join(D15, "sheet.tsv"), encoding="utf8"):
        if not ln.startswith("#"):
            ch, n = ln.rstrip("\n").split("\t")[:2]
            ch = {"⏎": "\n", "␣": " "}.get(ch, ch)
            train[m.id[ch]] = float(n) - 1  # D17: the sheet is one too high
    hot = (train * word) ** (1 / TEMP)
    print(f"   blank page (~ alone): image {100 * float(blank[image].sum() / blank[word].sum()):.1f}%, person {100 * float(blank[person].sum() / blank[word].sum()):.1f}%; "
          f"training counts: image {100 * float(train[image].sum() / train[word].sum()):.1f}%, person {100 * float(train[person].sum() / train[word].sum()):.1f}%; "
          f"the same counts at temperature 0.85: image {100 * float(hot[image].sum() / hot.sum()):.1f}%, person {100 * float(hot[person].sum() / hot.sum()):.1f}%")
    print("   by stanza number, openings: counted, odds, pointer muted")
    for k in range(1, 7):
        z = (T.j == 1) & (T.k == k if k < 6 else T.k >= 6)
        print(f"      stanza {k}{'+' if k == 6 else ' '} ({int(z.sum())}): {100 * float(hit[z].mean()):.1f}%  {100 * float(at(0)[z].mean()):.1f}%  {100 * float(at(2)[z].mean()):.1f}%")
    cp, cj = T.p[T.owner], T.j[T.owner].clamp(max=4) - 1
    at = lambda z: Q[z][cp, T.cpos - 1]  # noqa: E731
    n = W @ add(T.P, cp, None, cj, 4)
    val = {"counted": person[T.ids].double(), "whole": at(3), "from the vocabulary": at(4), "copied": at(3) - at(4), "pointer muted at this one step": at(5)}
    S = {k: (W @ add(T.P, cp, v, cj, 4)) / n for k, v in val.items()}
    print("effect 2, odds of a person given that a word comes, all stanzas (clause 1, 2, 3, 4+; clause 4+ minus clause 1 in points):")
    for k, v in S.items():
        print(f"   {k:32s} " + "  ".join(fp(v[:, z]) for z in range(4)) + f"  {fd(v[:, 3] - v[:, 0])}")
    d = {k: v[:, 3] - v[:, 0] for k, v in S.items()}
    print(f"   pointer's share of the difference {fr(d['copied'] / d['whole'])}; kept with the pointer muted at this one step {fr(d['pointer muted at this one step'] / d['whole'])}", flush=True)


def part_l4(m, sets, image):
    hdr("L4 — DOES THE POINTER COPY IMAGE OPENINGS?")
    for lab, T in sets.items():
        W, hit = weights(T.P), image[T.first]
        c = carry(T, W, image)
        print(f"{lab}: {c['n']} neighbouring stanzas, both open on an image {fp(c['both'])}, dealt out again {100 * float(c['null'][0]):.1f}%, times {fr(c['r'])}; after an image opening the next is one in {fp(c['after'])}")
        late = (T.j == 1) & (T.k >= 2)
        for what, h in (("not yet on the page", hit & T.new), ("already on the page", hit & ~T.new)):
            x = opening(T, W, h, late)
            print(f"   stanzas after the first open on an image {what}: {fp(x['o'])}, later clauses at the same place {fp(x['x'])}, times {fr(x['r'])}, difference {fd(x['raw'])}")


def part_register(m, sets, image, person):
    hdr("S1 — POSITIONAL REGISTER")
    for lab, T in sets.items():
        W = weights(T.P, FEW)
        d = T.done
        n = W @ add(T.P, T.p[d], T.len[d], T.j[d].clamp(max=5) - 1, 5)
        print(f"{lab}: share of the word characters in clause 1, 2, 3, 4, 5+ (all stanzas)")
        for name, v in (("images", image), ("persons", person), ("all others", ~(image | person))):
            s = (W @ add(T.P, T.p[d], T.count(v)[d], T.j[d].clamp(max=5) - 1, 5)) / n
            print(f"   {name:11s}" + "  ".join(fp(s[:, z]) for z in range(5)))
        o = T.j == 1
        n = W @ add(T.P, T.p[o], None, T.k[o].clamp(max=5) - 1, 5)
        print("   what opens stanza 1, 2, 3, 4, 5+")
        for name, v in (("image", image), ("person", person)):
            s = (W @ add(T.P, T.p[o], v[T.first[o]], T.k[o].clamp(max=5) - 1, 5)) / n
            print(f"   {name:11s}" + "  ".join(fp(s[:, z]) for z in range(5)))
    tags = (m.W["descriptors"][:96] > 0.3).double()
    themes = dict(ln.rstrip("\n").split("\t") for ln in open(os.path.join(D15, "themes.tsv"), encoding="utf8") if not ln.startswith("#"))

    def rows(T):
        a, b = T.j == 1, T.j > 1
        f = torch.bincount(T.first[a], minlength=T.V).double()
        l = torch.bincount(T.place[b] * T.V + T.first[b], minlength=8 * T.V).view(8, T.V).double()
        mix = torch.bincount(T.place[a], minlength=8).double()
        x = (mix[:, None] / mix.sum() * l / l.sum(1, True).clamp_min(1)).sum(0)
        return tags @ (f / f.sum()), tags @ x, f, x
    o, x, f, late = rows(sets["FRESH ON"])
    o2, x2, f2, late2 = rows(sets["REUSED ON"])
    o0, x0, _, _ = rows(sets["FRESH OFF"])
    r, r2, r0 = o / x, o2 / x2, o0 / x0
    ok = ((o + x) / 2 >= 0.002).nonzero().flatten()  # row 1 holds no word character at all
    i = ok[r[ok].argsort(descending=True)]
    place = torch.zeros(96, dtype=torch.long)
    place[i] = torch.arange(1, len(i) + 1)
    print(f"{len(i)} of the 96 tag rows (0.2% of the openings or more), FRESH ON: share of first-clause openings that carry the tag, of later ones at the same place, times (REUSED ON, FRESH OFF)")
    for z in i[:16].tolist() + i[-10:].tolist():
        print(f"   {int(place[z]):2d}. row {z:2d} {themes[str(z)]}: {100 * o[z]:.1f}%, {100 * x[z]:.1f}%, {r[z]:.2f} ({r2[z]:.2f}, {r0[z]:.2f}){'   <- image row' if z in ROWS else ''}")
    print("   the eight image rows stand at " + ", ".join(f"{int(place[z])} ({themes[str(z)]})" for z in sorted(ROWS, key=lambda z: int(place[z]))))
    g, lr = torch.Generator().manual_seed(SEED + 49), r.log()
    real = float(lr[list(ROWS)].mean())
    fake = torch.stack([lr[ok[torch.randperm(len(ok), generator=g)[:8]]].mean() for _ in range(10000)])
    print(f"   mean of the eight {math.exp(real):.2f} times; as high in {int((fake >= real).sum())} of 10000 random sets of eight rows")
    return f, late, f2, late2


def part_variants(m, sets, texts, image, person):
    hdr("S2 — VARIANTS (with the pointer; FRESH, then REUSED)")
    sheet = indicator(m, rows=ROWS)
    four = indicator(m, NAMED)
    print("opening: times, times the null | clause 4 / clause 1, persons | image first inside a stanza, across a ~")

    def line(lab, img=image, per=person, flt=None, key="ON"):
        for corpus in ("FRESH", "REUSED"):
            T = sets[f"{corpus} {key}"] if key == "ON" else cut[corpus]
            W = weights(T.P, FEW)
            a, b, keep = T.j == 1, T.j > 1, None
            if flt is not None:
                a, b, keep = flt(T)
            x, y, z = opening(T, W, img[T.first], a, b), drift(T, W, img, per, keep), order(T, W, img, per, keep)
            print(f"   {lab if corpus == 'FRESH' else '':44s} {corpus:7s} {fr(x['r'])}  {fr(x['R'])} | {fr(y['r'])} | {fp(z['in'])}  {fp(z['over'])}", flush=True)
    line("as registered")
    line(f"sheet rows only ({int(sheet.sum())})", sheet)
    line(f"stated list only ({len(STATED)})", indicator(m, STATED))
    wide = indicator(m, STATED, ROWS + WIDER)
    line(f"wider set ({int(wide.sum())})", wide)
    line("without 月", image & ~indicator(m, "月"))
    line("without 月 花 梨 枝", image & ~four)
    line("D42's eight persons", per=indicator(m, PERSONS_D42))
    line("persons without 君", per=indicator(m, "我你妳"))
    cut = {c: Text(m, texts[f"{c} ON"], "。，") for c in ("FRESH", "REUSED")}
    line("clauses cut at 。 and ， only", key="cut")
    line("stanzas after the first only", flt=lambda T: ((T.j == 1) & (T.k > 1), (T.j > 1) & (T.k > 1), T.k > 1))
    line("stanzas with two or more clauses only", flt=lambda T: ((T.j == 1) & (T.size[T.s] > 1), T.j > 1, None))
    line("without clauses that already stood there", flt=lambda T: ((T.j == 1) & ~T.rep, (T.j > 1) & ~T.rep, ~T.rep))
    line("later clauses that start a sentence", flt=lambda T: (T.j == 1, (T.j > 1) & ~T.comma, None))
    print("   one person at a time, share of the word characters in clause 1, 2, 3, 4 (FRESH):")
    T = sets["FRESH ON"]
    for c in PERSONS:
        b = drift(T, weights(T.P, FEW), image, indicator(m, c))
        print(f"      {c}  " + "  ".join(f"{100 * float(v):.2f}%" for v in b["p"][0]) + f"; clause 4 / clause 1 {fr(b['r'])}")


def part_which(m, T, image, person, F):
    hdr("S3 — WHICH IMAGES (FRESH ON)")
    f, x, f2, x2 = F
    o, o2 = f / f.sum(), f2 / f2.sum()
    i = [z for z in f.argsort(descending=True).tolist() if image[z]]
    print("image openings, commonest first: count, share of first clauses, times the later ones at the same place (REUSED)")
    print("   " + "  ".join(f"{m.vocab[z]} {int(f[z])}, {100 * o[z]:.1f}%, {o[z] / x[z].clamp_min(1e-9):.2f} ({o2[z] / x2[z].clamp_min(1e-9):.2f})" for z in i[:16]))
    big = [z for z in i if f[z] >= (5 if SMOKE else 50)]
    up = sum(1 for z in big if o[z] > x[z])
    print(f"   {len(big)} images open 50 or more stanzas; {up} of them more often than later clauses: least " + "  ".join(f"{m.vocab[z]} {o[z] / x[z].clamp_min(1e-9):.2f}" for z in sorted(big, key=lambda z: float(o[z] / x[z].clamp_min(1e-9)))[:8]))
    i, h = T.count(image) > 0, T.count(person) > 0
    a = T.next[(T.s[T.next] == T.s[T.next + 1]) & (T.j[T.next] == 1)]
    z = a[(i & ~h)[a] & (h & ~i)[a + 1]]
    c = Counter(T.words[q] + "。" + T.words[q + 1] for q in z.tolist())
    print(f"clause 1 an image, clause 2 a person: {len(z)} stanzas, {len(c)} different pairs; commonest: " + "  ".join(f"{k} {v}" for k, v in c.most_common(14)))
    c = Counter(T.words[q] for q in z.tolist())
    print("   their first clauses: " + "  ".join(f"{k} {v}" for k, v in c.most_common(14)))


def part_agents():
    hdr("S4 — THE AGENTS' OWN LINES (D12's natural.txt; far too few for a test)")
    blocks, name = {}, None
    for ln in open(os.path.join(D12, "natural.txt"), encoding="utf8"):
        if ln.startswith("== "):
            name = ln[3:].split(" | ")[0]
            blocks[name] = ""
        elif name and not ln.startswith("#"):
            blocks[name] += ln
    n = Counter()
    for t in blocks.values():
        for ch in ENDS:
            t = t.replace(ch, "。")
        for j, c in enumerate(x for x in t.replace(" ", "").split("。") if x):
            g = "first" if j == 0 else "later"
            n[g] += 1
            n[g + " image"] += c[0] in IMAGES
            n[g + " chars"] += len(c)
            n[g + " persons"] += sum(x in PERSONS for x in c)
    print(f"{len(blocks)} passages: {n['first image']} of {n['first']} open on an image, {n['later image']} of {n['later']} later clauses do; "
          f"persons {n['first persons']} of {n['first chars']} characters in first clauses, {n['later persons']} of {n['later chars']} in later ones")


def part_examples(T, image, person):
    hdr("EXAMPLES — FRESH ON, lowest seed first, by rule")
    i, h = T.count(image) > 0, T.count(person) > 0
    I, H = i & ~h, h & ~i

    def stanza(s):
        a = int(T.head[s])
        return show("~" + "".join(T.words[z] + T.close[z].replace("~", "") for z in range(a, a + int(T.size[s])))) + ("~" if T.st_closed[s] else "")
    s = (T.whole >= 2).nonzero().flatten()
    a = T.head[s]
    for lab, k in (("image, then person", I[a] & H[a + 1]), ("person, then image", H[a] & I[a + 1])):
        for z in s[k][:8 if lab[0] == "i" else 4].tolist():
            print(f"{lab}, seed {FIRST + int(T.st_p[z])}: {stanza(z)}")
    done = 0
    for p in range(T.P):
        q = s[(T.st_p[s] == p)]
        if len(q) >= 3 and bool(I[T.head[q]].all()) and bool(H[T.head[q] + 1].sum() >= 2):
            print(f"three or more stanzas, every one opens on an image, seed {FIRST + p}: {show(T.texts[p])}")
            done += 1
            if done == 4:
                break


# ====================================================================== exploratory, added after the verdict (PREREG.md, Deviations)
NAMES = "聲影梨枝衣紙歌答返月暖樂等盈聽玉點" + "藍候" + "花"  # D42, E8


def e_steps(sets, image, person):
    print("E1. A SLOPE OR A STEP? closed stanzas, clause number held at one common mix")
    for lab, T in sets.items():
        P, W, nc = T.P, weights(T.P), T.closed[T.p]
        jj = T.j.clamp(max=4) - 1
        one = (nc >= 2) & (T.k <= nc)
        three = (nc >= 3) & ((T.k <= 2) | (T.k == nc))
        c1, c3 = (T.k.clamp(max=5) - 1) * 4 + jj, torch.where(T.k == nc, 2, T.k - 1) * 4 + jj
        s = ((T.st_closed == 1) & (T.size >= 2)).nonzero().flatten()
        s = s[s + 1 < len(T.st_p)]
        s = s[(T.st_p[s] == T.st_p[s + 1]) & T.done[T.head[s + 1]]]
        trio = torch.cat([T.head[s], T.head[s + 1] - 1, T.head[s + 1]])
        tc = torch.cat([z * 3 + T.st_k[s].clamp(max=3) - 1 for z in range(3)])

        def shares(v, use, cell, C):
            n = (W @ add(P, T.p[use], T.len[use], cell[use], C * 4)).view(-1, C, 4)
            x = (W @ add(P, T.p[use], v[use], cell[use], C * 4)).view(-1, C, 4)
            w = n.sum(1, True) / n.sum((1, 2), True)
            return (w * x / n.clamp_min(1e-9)).sum(2)
        print(f"{lab}: {int((T.closed >= 2).sum())} poems with 2+ closed stanzas, {int((T.closed >= 3).sum())} with 3+")
        for name, ind in (("images", image), ("persons", person)):
            v = T.count(ind)
            a, b = shares(v, one, c1, 5), shares(v, three, c3, 3)
            print(f"   {name}, stanza 1, 2, 3, 4, 5+: " + "  ".join(fp(a[:, z]) for z in range(5)))
            print(f"      poems with 3+: first {fp(b[:, 0])}, second {fp(b[:, 1])}, final {fp(b[:, 2])}; first to second {fd(b[:, 1] - b[:, 0])}, second to final {fd(b[:, 2] - b[:, 1])}; "
                  f"the first step's share of the arc {fr((b[:, 1] - b[:, 0]) / (b[:, 2] - b[:, 0]))}")
            r = ((W @ add(P, T.p[trio], v[trio], tc, 9)) / (W @ add(P, T.p[trio], T.len[trio], tc, 9))).view(-1, 3, 3)
            print("      reset at the ~ after stanza 1, 2, 3+: " + "  ".join(fr((r[:, 2, z] - r[:, 1, z]) / (r[:, 0, z] - r[:, 1, z])) for z in range(3)))


def odds(m, pages, sets, word, size=500):
    """odds of each set at her temperature, given that a word character comes next"""
    out, by = torch.zeros(len(pages), len(sets), dtype=torch.float64), {}
    for i, x in enumerate(pages):
        by.setdefault(len(x), []).append(i)
    for ix in by.values():
        for lo in range(0, len(ix), size):
            part = ix[lo:lo + size]
            q = m.forward(torch.tensor([m.encode(pages[i]) for i in part]))[:, -1].exp()
            q[:, 1] = 0
            q = q ** (1 / TEMP)
            for z, v in enumerate(sets):
                out[torch.tensor(part), z] = q[:, v].sum(1) / q[:, word].sum(1)
    return out


def e_sign(m, T, image, person):
    print("E2. THE SIGN OR THE PLACE? (FRESH ON) one clause boundary inside a stanza and one between stanzas from each poem, both after a 。")
    word, g, W = torch.tensor([c not in "~＊" + MARKS for c in m.vocab]), torch.Generator().manual_seed(SEED + 50), weights(T.P)
    p, start = T.p.tolist(), T.start.tolist()
    inside = torch.tensor([j > 1 and T.texts[a][b - 1] == "。" for a, b, j in zip(p, start, T.j.tolist())])
    between = torch.tensor([j == 1 and T.texts[a][max(0, b - 2):b] == "。~" for a, b, j in zip(p, start, T.j.tolist())])

    def draw(ok):
        i = ok.nonzero().flatten()
        i = i[torch.argsort(T.p[i].double() + torch.rand(len(i), generator=g, dtype=torch.float64))]
        return i[torch.cat([torch.tensor([True]), T.p[i][1:] != T.p[i][:-1]])]
    a, b = draw(inside), draw(between)
    pa, pb = ([T.texts[p[i]][:start[i]] for i in x.tolist()] for x in (a, b))
    sets = (image, person)
    R = {"in": odds(m, pa, sets, word), "in~": odds(m, [x + "~" for x in pa], sets, word), "be": odds(m, [x[:-1] for x in pb], sets, word), "be~": odds(m, pb, sets, word)}
    na, nb = W @ add(T.P, T.p[a], None, T.place[a], 8), W @ add(T.P, T.p[b], None, T.place[b], 8)
    mix = nb / nb.sum(1, True)
    print(f"   {len(a)} places inside, {len(b)} between; odds of an image, of a person, given that a word comes")
    V = {}
    for k, lab in (("in", "inside a stanza, as written"), ("in~", "inside a stanza, ~ put in"), ("be", "between stanzas, ~ taken out"), ("be~", "between stanzas, as written")):
        for z in (0, 1):
            if k[:2] == "in":
                V[k, z] = (mix * (W @ add(T.P, T.p[a], R[k][:, z], T.place[a], 8)) / na.clamp_min(1e-9)).sum(1)
            else:
                V[k, z] = (W @ add(T.P, T.p[b], R[k][:, z]))[:, 0] / nb.sum(1)
        print(f"   {lab:32s} {fp(V[k, 0])}  {fp(V[k, 1])}")
    for z, name in enumerate(("image", "person")):
        sign = (V["in~", z] - V["in", z] + V["be~", z] - V["be", z]) / 2
        print(f"   {name}: whole difference {fd(V['be~', z] - V['in', z])} points, the sign's share {fr(sign / (V['be~', z] - V['in', z]))}")
    return a, pa, b, pb, word


def e_switch(m, T, image, person, places):
    print("E5. WHICH SIGN, AND WHAT IN IT? E2's places; odds of an image, of a person, given that a word comes")
    (a, pa, b, pb, word), W, sets = places, weights(T.P), (image, person)
    na, nb = W @ add(T.P, T.p[a], None, T.place[a], 8), W @ add(T.P, T.p[b], None, T.place[b], 8)
    mix = nb / nb.sum(1, True)
    print("   (a) inside a stanza, after the 。, put in:")
    for lab, sign in (("nothing", ""), ("~", "~"), ("a second 。", "。"), ("a line break", "\n"), ("？", "？"), ("！", "！")):
        R = odds(m, [x + sign for x in pa], sets, word)
        v = [(mix * (W @ add(T.P, T.p[a], R[:, z], T.place[a], 8)) / na.clamp_min(1e-9)).sum(1) for z in (0, 1)]
        print(f"      {lab:32s} {fp(v[0])}  {fp(v[1])}")
    print("   (b) between stanzas as written, her own vector for ~ on the reading side:")
    for lab, size in (("as it is", 1), ("that of 。 instead", None), ("0 times", 0), ("0.5 times", 0.5), ("2 times", 2)):
        k = load(threads=1)  # a fresh copy in memory, the file is only read
        own = k.W["input.word"]
        own[:, k.id["~"]] = own[:, k.id["。"]] if size is None else own[:, k.id["~"]] * size
        k.embed = (own + k.W["input.meaning"] @ k.W["descriptors"]).T
        R = odds(k, pb, sets, word)
        v = [(W @ add(T.P, T.p[b], R[:, z]))[:, 0] / nb.sum(1) for z in (0, 1)]
        print(f"      {lab:32s} {fp(v[0])}  {fp(v[1])}", flush=True)


def e_things(m, sets, image):
    print("E3. ARE IMAGES SPECIAL? share of first clauses, of later ones at the same place, times, times the null")
    name = indicator(m, NAMES)
    things, link = indicator(m, rows=(30, 31, 46, 89, 91)) & ~image, indicator(m, rows=(65, 67, 68)) & ~image
    for what, v in (("other things", things), ("other things, no names", things & ~name), ("images, no names", image & ~name), ("linking words", link)):
        print(f"   {what} ({int(v.sum())}): " + "".join(c for c, z in zip(m.vocab, v.tolist()) if z))
        for lab, T in sets.items():
            x = opening(T, weights(T.P), v[T.first])
            print(f"      {lab:10s} {fp(x['o'])}  {fp(x['x'])}  {fr(x['r'])}  {fr(x['R'])}", flush=True)


def e_closers(sets, n=500):
    print("E4. D43's GROUPS, final / first stanza: its own 500 poems, and samples of 500 from the poems here (FRESH ON and REUSED ON)")
    old = [x["text"] for x in json.load(open(os.path.join(D43, "poems.json"), encoding="utf8"))]
    g, ratio = torch.Generator().manual_seed(SEED + 51), lambda S: S[..., 3] / S[..., 2] / (S[..., 1] / S[..., 0])
    for what, group, sign in (("我 你 唱 來", OPENERS, 1), ("誰 呢 嗎 永 生 歲 憶 忘", CLOSERS, -1)):
        a = ratio(weights(len(old)) @ d43_rule(old, group))
        pool = torch.cat([d43_rule(sets[k].texts, group) for k in ("FRESH ON", "REUSED ON")])
        r = torch.stack([ratio(pool[torch.randint(len(pool), (n,), generator=g)].sum(0)) for _ in range(10000)])
        k = int((sign * r >= sign * a[0]).sum())
        print(f"   {what}: D43's poems {fr(a)}; all {len(pool)} poems here {float(ratio(pool.sum(0))):.2f}; samples of {n}: 95% between {float(r.quantile(0.025)):.2f} and {float(r.quantile(0.975)):.2f}, "
              f"as {'high' if sign > 0 else 'low'} as D43's in {k} of 10000")


def explore(m, sets, image, person):
    hdr("EXPLORATORY — added after the verdict, see PREREG.md; cannot move it")
    e_steps(sets, image, person)
    places = e_sign(m, sets["FRESH ON"], image, person)
    e_things(m, sets, image)
    e_closers(sets)
    e_switch(m, sets["FRESH ON"], image, person, places)
    gate("G1 weights sha256 unchanged after the exploratory part", sha() == SHA)


IMAGES = ""


def main():
    global IMAGES
    m = load(threads=1)
    if "--probe" in sys.argv:
        t = [time.time()]
        for pointer in (True, False):
            batch(m, list(range(9_800_001, 9_800_251)), pointer)
            t.append(time.time())
        print(f"probe: {1000 * (t[1] - t[0]) / 250:.1f} ms per poem with the pointer, {1000 * (t[2] - t[1]) / 250:.1f} ms without")
        return
    image, person = indicator(m, STATED, ROWS), indicator(m, PERSONS)
    IMAGES = "".join(c for c, z in zip(m.vocab, image.tolist()) if z)
    if EXPLORE:
        texts = {f"{c} {arm}": sum((fresh(m, *x) for x in src), []) if SMOKE else sum((read_set(f) for f in files), [])
                 for c, arm, src, files in (
                     ("FRESH", "ON", [("fresh-on", True)], [os.path.join(RUN, "poems-fresh-on.jsonl.gz")]),
                     ("FRESH", "OFF", [("fresh-off", False)], [os.path.join(RUN, "poems-fresh-off.jsonl.gz")]),
                     ("REUSED", "ON", [("smoke", True, FIRST + 50_000)], [os.path.join(D42, f"poems-{x}on.jsonl.gz") for x in ("", "fresh-")]),
                     ("REUSED", "OFF", [("smoke", False, FIRST + 50_000)], [os.path.join(D42, f"poems-{x}off.jsonl.gz") for x in ("", "fresh-")]))}
        explore(m, {k: Text(m, v) for k, v in texts.items()}, image, person)
        print(f"runtime {time.time() - T0:.0f} s", file=sys.stderr)
        return
    print(f"D47 — image, then person. FRESH: {POEMS} poems with and without the pointer, seeds {FIRST}..{FIRST + POEMS - 1}, prompt ~, 80 characters, temperature 0.85")
    print("REUSED: D42's sets, A = seeds 4200001..4210000, B = seeds 4210001..4220000, with and without the pointer")
    print(f"images ({len(IMAGES)}): {IMAGES}\npersons ({int(person.sum())}): {PERSONS}; in both sets: {int((image & person).sum())}")
    if len(IMAGES) != 51 or int(person.sum()) != 4:
        gate("the two sets are the registered ones", False)
    B_on = read_set(os.path.join(D42, "poems-fresh-on.jsonl.gz"))
    gates(m, image, person, Text(m, B_on))
    texts = {"FRESH ON": fresh(m, "fresh-on", True), "FRESH OFF": fresh(m, "fresh-off", False)}
    if SMOKE:
        for z, lab in enumerate("AB"):
            for arm, pointer in (("ON", True), ("OFF", False)):
                texts[f"{lab} {arm}"] = fresh(m, "smoke", pointer, first=FIRST + (z + 1) * 50_000)
    else:
        texts |= {"A ON": read_set(os.path.join(D42, "poems-on.jsonl.gz")), "A OFF": read_set(os.path.join(D42, "poems-off.jsonl.gz")),
                  "B ON": B_on, "B OFF": read_set(os.path.join(D42, "poems-fresh-off.jsonl.gz"))}
    for arm in ("ON", "OFF"):
        texts[f"REUSED {arm}"] = texts[f"A {arm}"] + texts[f"B {arm}"]
    if not SMOKE and [len(texts[k]) for k in ("A ON", "A OFF", "B ON", "B OFF")] != [10000] * 4:
        gate("D42's four sets have 10000 poems each", False)
    T = {k: Text(m, v) for k, v in texts.items()}
    print(f"poems read, {time.time() - T0:.0f} s", file=sys.stderr, flush=True)
    placebo(T["FRESH ON"], image, person)
    big = {k: T[k] for k in ("FRESH ON", "FRESH OFF", "REUSED ON", "REUSED OFF")}
    part_corpus(big)
    part_verdict({lab: [effects(T[f"{lab} {arm}"], weights(T[f"{lab} {arm}"].P), image, person) for arm in ("ON", "OFF")] for lab in ("FRESH", "REUSED", "A", "B")})
    part_l1(m, big, image, person)
    part_l2(m, big, image, person)
    part_l3(m, T["FRESH ON"], image, person)
    part_l4(m, big, image)
    F = part_register(m, big, image, person)
    part_variants(m, big, texts, image, person)
    part_which(m, T["FRESH ON"], image, person, F)
    part_agents()
    part_examples(T["FRESH ON"], image, person)
    hdr("END")
    gate("G1 weights sha256 unchanged at the end", sha() == SHA)
    explore(m, big, image, person)
    print(f"runtime {time.time() - T0:.0f} s", file=sys.stderr)


if __name__ == "__main__":
    main()
