"""D42 — does she have rhetoric? (run 20261224-wave5-D42). Rules: PREREG.md beside this file.

    python analyze.py --probe      timing of the generator; prints no text and no measure
    python analyze.py --smoke N    the whole script on N throwaway seeds, for debugging
    python analyze.py              the run
    python analyze.py --explore    only the EXPLORATORY part, on the saved poems plus a fresh set (added after the verdict)
    python analyze.py --explore2   only its second round, E8, on the saved fresh set
"""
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
PROBE, EXPLORE, EXPLORE2 = "--probe" in sys.argv, "--explore" in sys.argv, "--explore2" in sys.argv
SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
POEMS = SMOKE or 10_000                    # set by PREREG's size rule
FIRST = 9_900_001 if SMOKE else 4_200_001
SEED, DRAWS, FEW = 20261224, 60 if SMOKE else 1000, 30 if SMOKE else 300
ENDS = "。，？！\n"                        # these and `~` end a line
MARKS = ENDS + " "
PERSONS = "我吾你妳汝君她他"
NOT_CONTENT = set("嗎呢吧啊呀啦嘛麼誰的了也" + PERSONS + "們")
BAR1, BAR2 = 1.5, 1.2
D15 = os.path.join(LANE, "runs", "20261224-wave2-D15")
D12 = os.path.join(LANE, "runs", "20261224-wave2-D12")
D38 = os.path.join(LANE, "runs", "20261224-wave4-D38")


def hdr(s):
    print("\n" + "=" * 100 + f"\n{s}\n" + "=" * 100, flush=True)


def gate(name, ok, note=""):
    print(f"{name}: {'OK' if ok else 'FAILED'}{'  ' + note if note else ''}", flush=True)
    if not ok:
        print(f"BLOCKED: {name}")
        sys.exit(1)


def show(text):
    return text.replace("\n", "⏎")


# ====================================================================== writing poems
def batch(m, seeds, pointer, n=80, temp=0.85):
    """generate("~", n, temp, seed) for many seeds at once, keeping keys and values (after D08's fast_poems).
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
            h, add = rms_norm(x), 0
            for i in range(m.c["heads"]):
                name = f"layers.{l}.heads.{i}"
                a = score(h, name, i, t).softmax(-1)
                vals[name][:, t] = h @ W[name + ".v"].T
                add = add + (a[:, None] @ vals[name][:, :t + 1])[:, 0] @ W[name + ".o"].T
            x = x + add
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
        pr = (lp / temp).softmax(-1)
        for b in range(B):
            ids[b, t + 1] = torch.multinomial(pr[b], 1, generator=gens[b])
    return [m.decode(r) for r in ids.tolist()]


def stock(m, seed, pointer):
    """Stock generate(); without the pointer its scores are set to minus infinity, nothing else is touched."""
    if pointer:
        return poem(m, seed)
    plain = m._scores
    m._scores = lambda x, name, index: torch.full_like(plain(x, name, index), -torch.inf) if name == "pointer" else plain(x, name, index)
    try:
        return poem(m, seed)
    finally:
        del m._scores


def poems(m, name, pointer, size=250, first=FIRST):
    path = os.path.join(RUN, f"poems-{name}.jsonl.gz")
    seeds = list(range(first, first + POEMS))
    if not SMOKE and os.path.exists(path):
        with gzip.open(path, "rt", encoding="utf8") as f:
            out = [json.loads(x) for x in f]
        if len(out) == POEMS:
            print(f"set {name}: read back from {os.path.basename(path)}", file=sys.stderr)
            return out
    out, t0 = [], time.time()
    for i in range(0, POEMS, size):
        out += batch(m, seeds[i:i + size], pointer)
    print(f"set {name}: {POEMS} poems in {time.time() - t0:.0f} s", file=sys.stderr, flush=True)
    if not SMOKE:
        with open(path, "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as f:
            f.write("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in out).encode("utf8"))
    return out


# ====================================================================== reading poems
class Text:
    """The stanzas and lines of a list of poems, as flat tensors in reading order."""

    def __init__(self, m, texts, ends=ENDS):
        self.texts, self.P, self.V = texts, len(texts), len(m.vocab)
        st, li = [], []  # stanza: poem, k, its first line, number of lines; line: poem, stanza, j, text, closing mark, start
        for p, t in enumerate(texts):
            k = j = start = 0
            cur = ""
            for pos, ch in enumerate(t + "\0"):
                if ch == "~" or ch in ends or ch == "\0":
                    if cur:
                        if j == 0:
                            k += 1
                            st.append([p, k, len(li), 0])
                        j += 1
                        st[-1][3] += 1
                        li.append((p, len(st) - 1, j, cur, "" if ch == "\0" else ch, start))
                        cur = ""
                    if ch == "~":
                        j = 0
                elif ch not in MARKS:
                    if not cur:
                        start = pos
                    cur += ch
        L = lambda xs: torch.tensor(xs, dtype=torch.long)  # noqa: E731
        self.words = [x[3] for x in li]
        self.close = [x[4] for x in li]
        self.poem, self.st, self.j, self.start = L([x[0] for x in li]), L([x[1] for x in li]), L([x[2] for x in li]), L([x[5] for x in li])
        self.done = torch.tensor([x[4] != "" for x in li])
        self.len = L([len(x) for x in self.words])
        self.first, self.last = L([m.id[x[0]] for x in self.words]), L([m.id[x[-1]] for x in self.words])
        self.third = (self.start > 27).long() + (self.start > 54).long()
        names = {}
        self.tid = L([names.setdefault(x, len(names)) for x in self.words])
        self.lines = list(names)
        self.mask = self._bits(m, self.lines, set())[self.tid]
        self.cmask = self._bits(m, self.lines, NOT_CONTENT)[self.tid]
        self.nc = L([len(set(x) - NOT_CONTENT) for x in self.lines])[self.tid]
        self.s_poem, self.s_k, self.s_line, self.s_n = (L([x[i] for x in st]) for i in range(4))
        self.s_first = self.first[self.s_line]
        self.s_start = self.start[self.s_line]
        ids, tid = {}, self.tid.tolist()
        self.s_tid = L([ids.setdefault(tuple(tid[a:a + n]), len(ids)) for _, _, a, n in st])
        self.n_stid = len(ids)
        S = len(st)
        # neighbouring stanzas; for each such pair the other lines of its first stanza
        self.sp = (self.s_poem[:-1] == self.s_poem[1:]).nonzero().flatten()
        n = self.s_n[self.sp] - 1
        self.o_pair = torch.repeat_interleave(torch.arange(len(self.sp)), n)
        first = torch.cumsum(n, 0) - n
        self.o_line = self.s_line[self.sp][self.o_pair] + 1 + torch.arange(len(self.o_pair)) - first[self.o_pair]
        # neighbouring complete lines of one stanza
        self.lp = ((self.st[:-1] == self.st[1:]) & self.done[:-1] & self.done[1:]).nonzero().flatten()
        # questions and statements
        q = [w[-1] in "嗎呢" or w[0] == "誰" for w in self.words]
        self.q = torch.tensor(q) & self.done
        self.s = ~torch.tensor(q) & self.done & torch.tensor([c != "？" for c in self.close])
        self.stop = torch.tensor([c == "。" for c in self.close])
        self.full = torch.tensor([c != "" and c in "。？！" for c in self.close])
        self.good = self.s & self.stop
        N = len(li)
        self.n1 = torch.zeros(N, dtype=torch.bool)  # one / two more complete lines in the poem
        self.n1[:-1] = (self.poem[:-1] == self.poem[1:]) & self.done[1:]
        self.n2 = torch.zeros(N, dtype=torch.bool)
        self.n2[:-2] = (self.poem[:-2] == self.poem[2:]) & self.done[1:-1] & self.done[2:]
        self.ev = self.n2 & (self.nc > 0)
        a = torch.arange(N)
        self.ans, self.ans_out = self.taken_up(a, a), self.taken_up(a, a, repeats=False)
        self.qi, self.si = (self.q & self.ev).nonzero().flatten(), (self.s & self.ev).nonzero().flatten()
        self.cell = (self.nc.clamp(1, 4) - 1) + 4 * self.third + 12 * (self.j == 1).long() + 24 * self.full.long()
        # characters by poem: stanza openings, openings of other lines by third, all word characters
        P, V = self.P, self.V
        self.O3 = torch.bincount((self.s_poem * 3 + self.third[self.s_line]) * V + self.s_first, minlength=P * 3 * V).view(P, 3, V).double()
        o = self.j > 1
        self.X3 = torch.bincount((self.poem[o] * 3 + self.third[o]) * V + self.first[o], minlength=P * 3 * V).view(P, 3, V).double()
        ids = torch.tensor([m.encode(t[1:]) for t in texts]) if len({len(t) for t in texts}) == 1 else None
        if ids is None:
            pairs = [(p, m.id[c]) for p, t in enumerate(texts) for c in t[1:] if c != "~" and c not in MARKS]
            flat = L([p * V + c for p, c in pairs])
        else:
            word = torch.tensor([c not in "~＊" + MARKS for c in m.vocab])
            flat = (torch.arange(P)[:, None] * V + ids)[word[ids]]
        self.B = torch.bincount(flat, minlength=P * V).view(P, V).double()
        self.nst = S

    @staticmethod
    def _bits(m, lines, drop):
        """one row of seven 60-bit words per line: which characters it contains"""
        out = []
        for x in lines:
            row = [0] * 7
            for c in set(x) - drop:
                i = m.id[c]
                row[i // 60] |= 1 << (i % 60)
            out.append(row)
        return torch.tensor(out, dtype=torch.long)

    def taken_up(self, i, j, repeats=True):
        """does a statement ending in 。 within the two lines after line j repeat a content character of line i?"""
        hit = torch.zeros(len(i), dtype=torch.bool)
        N = len(self.poem)
        for d in (1, 2):
            to = (j + d).clamp(max=N - 1)
            h = self.good[to] & (self.cmask[i] & self.cmask[to]).ne(0).any(1)
            hit |= h if repeats else h & (self.tid[i] != self.tid[to])
        return hit


# ====================================================================== nulls and devices
def share(w, hit):
    return float((w * hit).sum() / w.sum())


def expect(x, y, s, w, C):
    """share of x == y when the y are dealt out again within each stratum s: the exact expectation"""
    S = int(s.max()) + 1
    cx = torch.bincount(s * C + x, weights=w, minlength=S * C).view(S, C)
    cy = torch.bincount(s * C + y, weights=w, minlength=S * C).view(S, C)
    n = cx.sum(1)
    return float(((cx * cy).sum(1) / n.clamp_min(1e-12)).sum() / n.sum())


def redeal(s, g):
    """a random permutation that stays inside each stratum"""
    out = torch.empty(len(s), dtype=torch.long)
    out[torch.argsort(s, stable=True)] = torch.argsort(s.double() + torch.rand(len(s), generator=g, dtype=torch.float64))
    return out


def times(w):
    return torch.repeat_interleave(torch.arange(len(w)), w.long())


def anaphora(T, wp):
    i = T.sp
    w, x, y = wp[T.s_poem[i]], T.s_first[i], T.s_first[i + 1]
    k = T.s_k[i].clamp(max=6) - 1
    tx, ty = T.s_tid[i], T.s_tid[i + 1]
    hit, same = share(w, x == y), share(w, tx == ty)
    e, es = expect(x, y, k, w, T.V), expect(tx, ty, k, w, T.n_stid)
    out = {"a": hit, "a0": e, "a_out": (hit - same) / (1 - same), "a_out0": (e - es) / (1 - es), "a_same": same}
    ow = 1.0 / (T.s_n[i] - 1).clamp_min(1).double()
    for lab, keep in (("", T.s_n[i] > 1), ("_out", (T.s_n[i] > 1) & (tx != ty))):
        out["a_open" + lab], out["a_open0" + lab] = share(w[keep], (x == y)[keep]), expect(x[keep], y[keep], k[keep], w[keep], T.V)
        t = keep[T.o_pair]
        p, z = T.o_pair[t], T.first[T.o_line[t]]
        v = (w * ow)[p]
        out["a_line" + lab], out["a_line0" + lab] = share(v, z == y[p]), expect(z, y[p], k[p], v, T.V)
    return out


def parallel(T, wp, g, shuffles):
    a = T.lp
    w, x, y = wp[T.poem[a]], T.len[a].clamp(max=80), T.len[a + 1].clamp(max=80)
    s = T.j[a].clamp(max=4) - 1 + 4 * T.third[a + 1]
    tx, ty = T.tid[a], T.tid[a + 1]
    hit, same = share(w, x == y), share(w, tx == ty)
    e, es = expect(x, y, s, w, 81), expect(tx, ty, s, w, len(T.lines))
    none = (T.mask[a] & T.mask[a + 1]).eq(0).all(1)
    idx = times(w)
    num = den = 0
    for _ in range(shuffles):
        to = idx[redeal(s[idx], g)]
        free = (T.mask[a[idx]] & T.mask[a[to] + 1]).eq(0).all(1)
        num += int(((x[idx] == y[to]) & free).sum())
        den += int(free.sum())
    return {"b": hit, "b0": e, "b_out": (hit - same) / (1 - same), "b_out0": (e - es) / (1 - es), "b_same": same,
            "b_free": share(w[none], (x == y)[none]), "b_free0": num / den, "b_none": share(w, none)}


def answers(T, wp, g, shuffles):
    q, s = T.qi, T.si
    w, v = wp[T.poem[q]], wp[T.poem[s]]
    idx = times(w)
    got = 0.0
    for _ in range(shuffles):
        got += float(T.taken_up(q[idx], q[idx[redeal(T.third[q[idx]], g)]]).double().mean())
    out = {"c": share(w, T.ans[q]), "c0": got / shuffles}
    nq, ns = torch.bincount(T.cell[q], weights=w, minlength=48), torch.bincount(T.cell[s], weights=v, minlength=48)
    ok = (ns > 0) & (nq > 0)
    hq = torch.bincount(T.cell[q], weights=w * T.ans[q], minlength=48)
    out["c_cover"] = float(nq[ok].sum() / nq.sum())
    out["c_q"] = float(hq[ok].sum() / nq[ok].sum())
    for lab, a in (("c_s", T.ans), ("c_s_out", T.ans_out)):
        hs = torch.bincount(T.cell[s], weights=v * a[s], minlength=48)
        out[lab] = float((nq[ok] * hs[ok] / ns[ok]).sum() / nq[ok].sum())
    return out


def pick_ten(T):
    """the ten commonest stanza openings on the poems with an even index (odd seeds), then on the others"""
    return [T.O3[f::2].sum((0, 1)).argsort(descending=True, stable=True)[:10] for f in (0, 1)]


def refrain_words(T, wp, tens):
    cov = base = other = 0.0
    for f in (0, 1):  # measured on half f, picked on the other half
        ten, w = tens[1 - f], wp[f::2]
        O, X, B = (torch.tensordot(w, M[f::2], 1) for M in (T.O3, T.X3, T.B))
        mix = O.sum(1) / O.sum()
        cov += float(O[:, ten].sum() / O.sum()) / 2
        base += float(B[ten].sum() / B.sum()) / 2
        other += float((mix * X[:, ten].sum(1) / X.sum(1).clamp_min(1e-12)).sum()) / 2
    return {"d": cov, "d0": base, "d_other": other}


RATIOS = {"a": ("a", "a0"), "a_out": ("a_out", "a_out0"), "b": ("b", "b0"), "b_out": ("b_out", "b_out0"),
          "b_free": ("b_free", "b_free0"), "c": ("c", "c0"), "c_s": ("c_q", "c_s"), "c_s_out": ("c_q", "c_s_out"),
          "d": ("d", "d0"), "d_other": ("d", "d_other")}


def devices(T, wp, g, tens, sb=1, sc=20):
    r = anaphora(T, wp) | parallel(T, wp, g, sb) | answers(T, wp, g, sc) | refrain_words(T, wp, tens)
    for k, (u, v) in RATIOS.items():
        r["x_" + k] = r[u] / r[v] if r[v] else math.nan
    for o in ("", "_out"):
        r["x_a_echo" + o] = (r["a_open" + o] / r["a_open0" + o]) / (r["a_line" + o] / r["a_line0" + o])
    for k in "abcd":
        r["e_" + k] = r[k] - r[k + "0"]
    for k in ("a_out", "b_out", "b_free"):
        r["e_" + k] = r[k] - r[k + "0"]
    return r


class Boot:
    """point estimates and 95% intervals from resampled poems"""

    def __init__(self, point, draws):
        self.v = point
        self.d = {k: torch.tensor([x[k] for x in draws], dtype=torch.float64) for k in point}

    def ci(self, k):
        x = self.d[k][~self.d[k].isnan()]
        return (float(x.quantile(0.025)), float(x.quantile(0.975))) if len(x) else (math.nan, math.nan)

    def r(self, k):
        lo, hi = self.ci(k)
        return f"{self.v[k]:.2f} [{lo:.2f}, {hi:.2f}]"

    def p(self, k):
        lo, hi = self.ci(k)
        return f"{100 * self.v[k]:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"

    def pt(self, k):
        lo, hi = self.ci(k)
        return f"{100 * self.v[k]:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"


WEIGHTS = {}


def draws_of(P, n):
    """the same resamples of poems for everything"""
    if P not in WEIGHTS:
        g = torch.Generator().manual_seed(SEED)
        WEIGHTS[P] = [torch.bincount(torch.randint(P, (P,), generator=g), minlength=P).double() for _ in range(DRAWS)]
    return WEIGHTS[P][:n]


def boot(T, fn, n=None):
    n = n or FEW
    return Boot(fn(torch.ones(T.P, dtype=torch.float64)), [fn(w) for w in draws_of(T.P, n)])


def run_devices(T, n, salt):
    g, tens = torch.Generator().manual_seed(SEED + salt), pick_ten(T)
    point = devices(T, torch.ones(T.P, dtype=torch.float64), g, tens, sb=20 if SMOKE else 100, sc=100 if SMOKE else 500)
    return Boot(point, [devices(T, w, g, tens) for w in draws_of(T.P, n)])


def verdict(B):
    lo = lambda k: B.ci(k)[0]  # noqa: E731
    one = {"a": lo("x_a") > BAR1 and lo("x_a_out") > BAR1, "b": lo("x_b") > BAR1 and lo("x_b_out") > BAR1,
           "c": lo("x_c") > BAR1, "d": lo("x_d") > BAR1}
    two = {"a": lo("x_a_echo") > BAR2 and lo("x_a_echo_out") > BAR2, "b": lo("x_b_free") > BAR2,
           "c": lo("x_c_s") > BAR2 and lo("x_c_s_out") > BAR2, "d": lo("x_d_other") > BAR2}
    both = [k for k in "abcd" if one[k] and two[k]]
    if not any(lo("x_" + k) > 1 for k in "abcd"):
        v = "NO STRUCTURE"
    elif len(both) >= 3:
        v = "SUPPORTED"
    elif not both and sum(one.values()) <= 1:
        v = "REFUTED"
    else:
        v = "PARTIALLY SUPPORTED"
    return one, two, both, v


NAMES = {"a": "(a) neighbouring stanzas open alike", "b": "(b) neighbouring lines equally long",
         "c": "(c) a question is answered", "d": "(d) ten refrain words, share of stanza openings"}


def table(B):
    print(f"{'BAR 1, is it there?':52s} {'her poems':22s} {'null':8s} {'times the null':22s} above it, points")
    for k, lab in (("a", NAMES["a"]), ("a_out", "    exact repeats out"), ("b", NAMES["b"]), ("b_out", "    exact repeats out"),
                   ("c", NAMES["c"]), ("d", NAMES["d"])):
        null = {"a": "a0", "a_out": "a_out0", "b": "b0", "b_out": "b_out0", "c": "c0", "d": "d0"}[k]
        print(f"{lab:52s} {B.p(k):22s} {100 * B.v[null]:5.1f}%   {B.r('x_' + k):22s} {B.pt('e_' + k)}")
    print("\nBAR 2, more than echo?")
    for o, t in (("", ""), ("_out", ", exact repeats out")):
        print(f"(a) first stanza of 2+ lines{t}: stanza k+1 opens like the stanza before {B.p('a_open' + o)}, null "
              f"{100 * B.v['a_open0' + o]:.1f}%, {B.v['a_open' + o] / B.v['a_open0' + o]:.2f} times")
        print(f"      like another line of that stanza {B.p('a_line' + o)}, null {100 * B.v['a_line0' + o]:.1f}%, "
              f"{B.v['a_line' + o] / B.v['a_line0' + o]:.2f} times;  control ratio {B.r('x_a_echo' + o)}")
    print(f"(b) pairs without a shared character ({100 * B.v['b_none']:.1f}% of the pairs): equally long {B.p('b_free')}, null "
          f"{100 * B.v['b_free0']:.1f}%, times {B.r('x_b_free')}, points {B.pt('e_b_free')}")
    print(f"(c) questions answered {B.p('c_q')} (matched cells hold {100 * B.v['c_cover']:.1f}% of them); matched statements taken "
          f"up {B.p('c_s')}, ratio {B.r('x_c_s')};  exact repeats out {B.p('c_s_out')}, ratio {B.r('x_c_s_out')}")
    print(f"(d) the ten open {B.p('d_other')} of the other lines, ratio {B.r('x_d_other')}")


# ====================================================================== the parts of the output
def matched(T, q, s, hit, cell, wp):
    """share of hits on q, and on s weighted to q's mix of cells"""
    C = int(cell.max()) + 1
    w, v = wp[T.poem[q]], wp[T.poem[s]]
    nq, ns = torch.bincount(cell[q], weights=w, minlength=C), torch.bincount(cell[s], weights=v, minlength=C)
    ok = (nq > 0) & (ns > 0)
    hq, hs = torch.bincount(cell[q], weights=w * hit[q], minlength=C), torch.bincount(cell[s], weights=v * hit[s], minlength=C)
    a, b = float(hq[ok].sum() / nq[ok].sum()), float((nq[ok] * hs[ok] / ns[ok]).sum() / nq[ok].sum())
    return {"q": a, "s": b, "diff": a - b, "ratio": a / b if b else math.nan,
            "odds": a / (1 - a) / (b / (1 - b)) if 0 < a < 1 and 0 < b < 1 else math.nan}


def line_m(B, what):
    print(f"{what}: {B.p('q')}, matched statements {B.p('s')}, difference {B.pt('diff')} points, ratio {B.r('ratio')}, odds ratio {B.r('odds')}")


def part_corpus(name, T):
    done = T.done
    n = torch.bincount(T.s_poem, minlength=T.P)
    ln = T.len[done].double()
    print(f"{name}: {T.P} poems, {T.nst} stanzas ({T.nst / T.P:.2f} per poem), {len(T.sp)} pairs of neighbouring stanzas in "
          f"{int((n > 1).sum())} poems; {int(done.sum())} complete lines, {len(T.lp)} pairs of neighbouring lines; line length mean "
          f"{ln.mean():.2f}, median {ln.quantile(0.5):.0f}; {100 * float((T.s_n == 1).double().mean()):.1f}% of stanzas have one line")
    print("   line lengths 1 to 8, 9+: " + "  ".join(f"{100 * float((ln == k).double().mean()):.1f}%" for k in range(1, 9))
          + f"  {100 * float((ln > 8).double().mean()):.1f}%")


def part_a(T, m):
    hdr("S1 — MORE ON (a): NEIGHBOURING STANZAS THAT OPEN ALIKE")
    p = torch.bincount(T.s_first, minlength=T.V).double()
    p = p / p.sum()
    print(f"one pool, all stanzas shuffled together (the queue's wording): two random stanzas open alike {100 * float((p * p).sum()):.1f}%")
    fns = {}
    for d in (1, 2, 3, 4):
        if d < 4:
            i = (T.s_poem[:-d] == T.s_poem[d:]).nonzero().flatten()
            j, s = i + d, T.s_k[i].clamp(max=6) - 1
        else:
            js = [(i, i + e) for e in range(4, 40) for i in (T.s_poem[:-e] == T.s_poem[e:]).nonzero().flatten().tolist()]
            i, j = torch.tensor([x for x, _ in js]), torch.tensor([y for _, y in js])
            s = T.s_k[i].clamp(max=6) - 1 + 6 * (T.s_k[j] - T.s_k[i]).clamp(max=9)

        def f(wp, i=i, j=j, s=s):
            w = wp[T.s_poem[i]]
            r = {"r": share(w, T.s_first[i] == T.s_first[j]), "r0": expect(T.s_first[i], T.s_first[j], s, w, T.V)}
            return r | {"x": r["r"] / r["r0"]}
        fns[d] = boot(T, f)
        print(f"   {d}{'+' if d == 4 else ' '} apart: {len(i):6d} pairs, open alike {fns[d].p('r')}, null {100 * fns[d].v['r0']:.1f}%, times {fns[d].r('x')}")
    i = T.sp
    hit = T.s_first[i] == T.s_first[i + 1]
    c = torch.bincount(T.s_first[i][hit], minlength=T.V)
    k = T.s_k[i].clamp(max=6) - 1
    ones = torch.ones(len(i), dtype=torch.float64)
    print(f"which character ({int(hit.sum())} pairs that open alike; pairs, share of them, times its own null):")
    for ch in c.argsort(descending=True, stable=True)[:12].tolist():
        x, y = (T.s_first[i] == ch).long(), (T.s_first[i + 1] == ch).long()
        cx, cy, nn = (torch.bincount(k, weights=v.double(), minlength=6) for v in (x, y, ones))
        e = float((cx * cy / nn.clamp_min(1)).sum())
        print(f"   {m.vocab[ch]}  {int(c[ch]):5d}  {100 * float(c[ch] / hit.sum()):5.1f}%   {float(c[ch]) / e:.2f}")
    same = T.s_tid[i] == T.s_tid[i + 1]
    two = [(T.words[a] + T.words[a + 1])[:2] == (T.words[b] + T.words[b + 1])[:2] if T.s_n[u] > 1 and T.s_n[u + 1] > 1 else T.words[a][:2] == T.words[b][:2]
           for u, a, b in zip(i[hit].tolist(), T.s_line[i[hit]].tolist(), T.s_line[i[hit] + 1].tolist())]
    print(f"   of these pairs {100 * sum(two) / max(1, len(two)):.1f}% also share the second character, {100 * float(same[hit].double().mean()):.1f}% are the same stanza twice")

    def runs(poem_of, first):
        """share of poems with three stanzas in a row that open alike; stanzas in reading order"""
        ok = (poem_of[:-2] == poem_of[2:]) & (first[:-2] == first[1:-1]) & (first[1:-1] == first[2:])
        return len(set(poem_of[:-2][ok].tolist())) / T.P
    g = torch.Generator().manual_seed(SEED + 11)
    real = runs(T.s_poem, T.s_first)
    fake = [runs(T.s_poem, T.s_first[redeal(T.s_k.clamp(max=6), g)]) for _ in range(20 if SMOKE else 200)]
    print(f"three stanzas in a row open alike in {100 * real:.1f}% of poems; shuffled {100 * sum(fake) / len(fake):.1f}% (largest of {len(fake)} shuffles {100 * max(fake):.1f}%)")
    a = T.lp
    s = T.j[a].clamp(max=4) - 1 + 4 * T.third[a + 1]
    print("the same for neighbouring LINES of a stanza:")
    for what, z in (("open alike", T.first), ("end alike", T.last)):
        def f(wp, z=z):
            w = wp[T.poem[a]]
            h, i_ = share(w, z[a] == z[a + 1]), share(w, T.tid[a] == T.tid[a + 1])
            e, ei = expect(z[a], z[a + 1], s, w, T.V), expect(T.tid[a], T.tid[a + 1], s, w, len(T.lines))
            r = {"r": h, "r0": e, "o": (h - i_) / (1 - i_), "o0": (e - ei) / (1 - ei), "same": i_}
            return r | {"x": h / e, "xo": r["o"] / r["o0"]}
        B = boot(T, f)
        print(f"   {what}: {B.p('r')}, null {100 * B.v['r0']:.1f}%, times {B.r('x')};  exact repeats out {B.p('o')}, null {100 * B.v['o0']:.1f}%, times {B.r('xo')}")
    print(f"   the same line twice in a row: {100 * B.v['same']:.1f}% of neighbouring lines")
    return fns


def part_b(T):
    hdr("S2 — MORE ON (b): NEIGHBOURING LINES")
    a = T.lp
    x, y = T.len[a], T.len[a + 1]
    s = T.j[a].clamp(max=4) - 1 + 4 * T.third[a + 1]
    diff = (x - y).abs().clamp(max=4)
    same = T.tid[a] == T.tid[a + 1]
    g = torch.Generator().manual_seed(SEED + 12)
    n0, n1, m0 = torch.zeros(5), torch.zeros(5), 0.0
    R = 20 if SMOKE else 200
    for _ in range(R):
        to = redeal(s, g)
        d = (x - y[to]).abs()
        k = T.tid[a] != T.tid[a[to] + 1]
        n0 += torch.bincount(d.clamp(max=4), minlength=5) / len(a) / R
        n1 += torch.bincount(d[k].clamp(max=4), minlength=5) / int(k.sum()) / R
        m0 += float(d.double().mean()) / R
    r0 = torch.bincount(diff, minlength=5) / len(a)
    r1 = torch.bincount(diff[~same], minlength=5) / int((~same).sum())
    pc = lambda v: "  ".join(f"{100 * float(q):5.1f}%" for q in v)  # noqa: E731
    print("difference in length            0       1       2       3      4+")
    print(f"   her neighbouring lines   {pc(r0)}   mean {float((x - y).abs().double().mean()):.2f}")
    print(f"   re-dealt                 {pc(n0)}   mean {m0:.2f}")
    print(f"   exact repeats out        {pc(r1)}")
    print(f"   re-dealt, repeats out    {pc(n1)}")
    print(f"   {int(same.sum())} of {len(a)} pairs are the same line twice ({100 * float(same.double().mean()):.1f}%); they make up "
          f"{100 * float(same.sum() / (x == y).sum()):.1f}% of the pairs of equal length")
    for d in (2, 3):
        i = ((T.st[:-d] == T.st[d:]) & T.done[:-d] & T.done[d:]).nonzero().flatten()
        sd = T.j[i].clamp(max=4) - 1 + 4 * T.third[i + d]

        def f(wp, i=i, sd=sd, d=d):
            w = wp[T.poem[i]]
            h, r = share(w, T.len[i] == T.len[i + d]), share(w, T.tid[i] == T.tid[i + d])
            e, q = expect(T.len[i].clamp(max=80), T.len[i + d].clamp(max=80), sd, w, 81), expect(T.tid[i], T.tid[i + d], sd, w, len(T.lines))
            return {"r": (h - r) / (1 - r), "x": ((h - r) / (1 - r)) / ((e - q) / (1 - q)), "in": h, "xin": h / e}
        B = boot(T, f)
        print(f"   lines {d} apart: equally long {B.p('in')}, times the null {B.r('xin')}; exact repeats out {B.p('r')}, times {B.r('x')}")
    lo, n = torch.zeros(T.P, dtype=torch.long), torch.bincount(T.poem, minlength=T.P)
    lo[1:] = n.cumsum(0)[:-1]
    h = u = 0
    for _ in range(R):
        z = lo[T.poem[a]] + (torch.rand(len(a), generator=g, dtype=torch.float64) * n[T.poem[a]]).long()
        k = (T.st[z] != T.st[a]) & T.done[z] & (T.tid[z] != T.tid[a])
        h, u = h + int((x[k] == T.len[z[k]]).sum()), u + int(k.sum())
    print(f"   a line and a random line from another stanza of the same poem, exact repeats out: equally long {100 * h / u:.1f}%")
    print("   by length, exact repeats out: pairs with both lines that long, share of all, times re-dealt")
    e = torch.zeros(9)
    for _ in range(R):
        to = redeal(s, g)
        k = (T.tid[a] != T.tid[a[to] + 1]) & (x == y[to])
        e += torch.bincount(x[k].clamp(max=8), minlength=9) / R
    o = torch.bincount(x[(x == y) & ~same].clamp(max=8), minlength=9)
    print("      " + "   ".join(f"{k}{'+' if k == 8 else ''}: {int(o[k])}, {100 * float(o[k] / (~same).sum()):.1f}%, {float(o[k] / e[k].clamp_min(1e-9)):.2f}" for k in range(1, 9)))
    # frames: equal length, one slot changed
    W = 12
    ch = torch.full((len(T.lines), W), -1, dtype=torch.long)
    vid = {c: i for i, c in enumerate(sorted({c for t in T.lines for c in t}))}
    for r, t in enumerate(T.lines):
        for c_, c in enumerate(t[:W]):
            ch[r, c_] = vid[c]
    eq = ((x == y) & ~same & (x > 1)).nonzero().flatten()
    ia, ib = T.tid[a[eq]], T.tid[a[eq] + 1]
    place = lambda p, q: ((ch[p] == ch[q]) & (ch[p] >= 0)).any(1)  # noqa: E731
    any_ = lambda p, q: (T.mask[a[eq]] & T.mask[a[q] + 1]).ne(0).any(1)  # noqa: E731
    f1, s1 = place(ia, ib), any_(None, eq)
    f0 = s0 = tot = 0
    for _ in range(R):
        to = eq[redeal(x[eq], g)]
        jb = T.tid[a[to] + 1]
        k = ia != jb
        f0, s0, tot = f0 + int(place(ia, jb)[k].sum()), s0 + int(any_(None, to)[k].sum()), tot + int(k.sum())
    n_ = len(eq)
    print(f"frames: of {n_} neighbours of equal length (2+ characters, not the same line) {100 * float(f1.double().mean()):.1f}% share a character in the same "
          f"place, re-dealt within the length {100 * f0 / tot:.1f}%, times {float(f1.double().mean()) / (f0 / tot):.2f}")
    print(f"   share a character, but only in different places: {100 * float((s1 & ~f1).double().mean()):.1f}%, re-dealt {100 * (s0 - f0) / tot:.1f}%, times "
          f"{float((s1 & ~f1).double().mean()) / ((s0 - f0) / tot):.2f}")


def part_c(T, m):
    hdr("S3 — MORE ON (c): QUESTIONS")
    n, q = int(T.done.sum()), T.q.nonzero().flatten()
    per = torch.bincount(T.poem[q], minlength=T.P)
    print(f"{len(q)} questions in {n} complete lines: {100 * len(q) / n:.1f} per 100 lines, {len(q) / T.P:.2f} per poem; {100 * float((per > 0).double().mean()):.1f}% of poems ask at least once")
    ma, ne, sh = (torch.tensor([f(w) for w in T.words]) for f in (lambda w: w[-1] == "嗎", lambda w: w[-1] == "呢", lambda w: w[0] == "誰"))
    pers = torch.tensor([w[0] in PERSONS for w in T.words])
    has = {c: torch.tensor([any(z in w for z in c) for w in T.words]) for c in ("你妳", "我", "誰")}
    kinds = {"嗎": ma, "呢": ne, "誰": sh}
    shut = [T.close[i] for i in q.tolist()]
    for lab, k in list(kinds.items()) + [("all", T.q)]:
        i = (k & T.q).nonzero().flatten()
        c = Counter(T.close[z] for z in i.tolist())
        e = (k & T.q & T.ev)
        name = {"嗎": "ending in 嗎", "呢": "ending in 呢", "誰": "opening with 誰", "all": "all"}[lab]
        print(f"   {name}: {len(i)}; closed by " + ", ".join(f"{ {chr(10): 'line break'}.get(z, z)} {100 * v / len(i):.0f}%" for z, v in c.most_common(5))
              + f"; answered {int((T.ans & e).sum())} of {int(e.sum())} = {100 * float(T.ans[e].double().mean()):.1f}%")
    other = (T.done & ~T.q & ~T.s)
    print(f"   lines ending in ？ that are not questions by this rule: {int(other.sum())}; questions by the rule that end in ？: {shut.count('？')} of {len(q)}")
    near = torch.zeros(len(T.poem), dtype=torch.bool)
    for d in (1, 2):
        near[:-d] |= T.good[d:]
    B = boot(T, lambda wp: matched(T, T.qi, T.si, near, T.cell, wp))
    line_m(B, "the hint's plain rule, any statement ending in 。 within two lines (after a question)")
    cell = T.len.clamp(max=5) - 1 + 5 * T.third + 15 * (T.j == 1).long() + 30 * T.full.long()
    nxt = lambda v: torch.cat([v[1:], v[:1]])  # noqa: E731
    one = lambda v: (v & T.n1).nonzero().flatten()  # noqa: E731
    line_m(boot(T, lambda wp: matched(T, one(T.q), one(T.s), nxt(T.q), cell, wp)), "the next line is another question")
    line_m(boot(T, lambda wp: matched(T, one(T.q & sh), one(T.s & ~has["誰"]), nxt(pers), cell, wp)), "after a line that opens with 誰, the next line opens with a person")
    line_m(boot(T, lambda wp: matched(T, one(T.q & sh), one(T.s & ~has["誰"]), nxt(torch.tensor([w[0] == "我" for w in T.words])), cell, wp)), "   ... opens with 我")
    qa, sa = one(T.q & has["你妳"] & ~has["我"]), one(T.s & has["你妳"] & ~has["我"])
    line_m(boot(T, lambda wp: matched(T, qa, sa, nxt(has["我"]), cell, wp)), f"after a question with 你 or 妳 and no 我 ({len(qa)}), the next line says 我")
    # stricter and looser versions of (c)
    g = torch.Generator().manual_seed(SEED + 13)
    st1 = torch.zeros(len(T.poem), dtype=torch.bool)  # taken up inside the same stanza
    st2 = torch.zeros(len(T.poem), dtype=torch.bool)  # by the very next line
    for d in (1, 2):
        h = T.good[d:] & (T.cmask[:-d] & T.cmask[d:]).ne(0).any(1)
        st1[:-d] |= h & (T.st[:-d] == T.st[d:])
        if d == 1:
            st2[:-d] |= h
    mark = torch.tensor([c == "？" for c in T.close])
    print("answers, other versions (questions, matched statements, ratio):")
    for lab, qi, hit in (("same stanza only", T.qi, st1), ("very next line only", T.qi, st2), ("only questions that end in ？", (T.q & T.ev & mark).nonzero().flatten(), T.ans),
                         ("only 嗎", (T.q & T.ev & ma).nonzero().flatten(), T.ans), ("only 誰", (T.q & T.ev & sh).nonzero().flatten(), T.ans)):
        c_ = (T.nc.clamp(1, 4) - 1) + 4 * T.third + 12 * (T.j == 1).long()  # no matching on the closing mark: ？ closes no statement
        B = boot(T, lambda wp, qi=qi, hit=hit, c_=c_: matched(T, qi, T.si, hit, c_, wp))
        print(f"   {lab}: {B.p('q')}, {B.p('s')}, {B.r('ratio')}")
    c = Counter()
    for i in T.qi[T.ans[T.qi]].tolist():
        mine = set(T.words[i]) - NOT_CONTENT
        for d in (1, 2):
            if T.good[i + d]:
                c.update(mine & set(T.words[i + d]))
    print("what an answer takes up: " + "  ".join(f"{k} {v}" for k, v in c.most_common(12)))


def part_d(T, m):
    hdr("S4 — MORE ON (d): WHAT OPENS A STANZA")
    O, X, B = T.O3.sum(0), T.X3.sum(0), T.B.sum(0)
    o, mix = O.sum(0), O.sum(1) / O.sum()
    so, sb, sx = o / o.sum(), B / B.sum(), (mix[:, None] * X / X.sum(1, keepdim=True).clamp_min(1)).sum(0)
    tens = pick_ten(T)
    print(f"{int(o.sum())} stanza openings, {int((o > 0).sum())} different characters; {int(X.sum())} openings of other lines, {int((X.sum(0) > 0).sum())} different")
    print("picked on odd seeds:  " + " ".join(m.vocab[i] for i in tens[0].tolist()) + "\npicked on even seeds: " + " ".join(m.vocab[i] for i in tens[1].tolist()))
    print("the ten commonest stanza openings, all poems: count, share of stanza openings; share of all her characters, times; share of other line openings, times")
    for i in o.argsort(descending=True, stable=True)[:10].tolist():
        print(f"   {m.vocab[i]}  {int(o[i]):5d}  {100 * so[i]:5.1f}%   {100 * sb[i]:5.1f}%  {so[i] / sb[i]:5.2f}   {100 * sx[i]:5.1f}%  {so[i] / sx[i]:5.2f}")
    top = o.argsort(descending=True, stable=True)[:10]
    print(f"   together {100 * float(so[top].sum()):.1f}% of stanza openings, {100 * float(sb[top].sum()):.1f}% of her characters, {100 * float(sx[top].sum()):.1f}% of other line openings")
    few = max(5, T.P // 100)
    ok = ((o >= few) | (sx * o.sum() >= few)).nonzero().flatten().tolist()
    r = {i: float((so[i] + 1e-9) / (sx[i] + 1e-9)) for i in ok}
    ranked = sorted(ok, key=lambda i: -r[i])
    fmt = lambda i: f"{m.vocab[i]} {r[i]:.2f} ({int(o[i])})"  # noqa: E731
    print(f"more at stanza openings than at other line openings (at least {few} expected or seen; times, count): " + "  ".join(map(fmt, ranked[:12])))
    print("less: " + "  ".join(map(fmt, ranked[::-1][:12])))
    first = T.s_k == 1
    for lab, k in (("first stanzas", first), ("later stanzas", ~first)):
        c = torch.bincount(T.s_first[k], minlength=T.V).double()
        t = c.argsort(descending=True, stable=True)[:10].tolist()
        print(f"{lab} ({int(k.sum())}): " + "  ".join(f"{m.vocab[i]} {100 * float(c[i] / c.sum()):.1f}%" for i in t))
    ent = lambda p: float(torch.special.entr(p).sum() / math.log(2))  # noqa: E731
    print(f"spread: stanza openings {ent(so):.2f} bits, other line openings {ent(sx):.2f}, all her characters {ent(sb):.2f}")


def refrains(T38, poem_of):
    """share of poems in which a closed line of 3+ characters stands in two or more stanzas (D38's rule)"""
    k = T38.done & (T38.len >= 3)
    pairs = torch.unique(T38.st[k] * len(T38.lines) + T38.tid[k])  # a line counts once per stanza
    key, cnt = torch.unique(poem_of[pairs // len(T38.lines)] * len(T38.lines) + pairs % len(T38.lines), return_counts=True)
    return key[cnt > 1] // len(T38.lines), key[cnt > 1] % len(T38.lines)


def part_lines(m, name, texts):
    T38 = Text(m, texts, ENDS + " ")
    g = torch.Generator().manual_seed(SEED + 14)
    p, t = refrains(T38, T38.s_poem)
    has = torch.zeros(T38.P)
    has[p] = 1
    fake = []
    for _ in range(20 if SMOKE else 200):
        q, _ = refrains(T38, T38.s_poem[redeal(T38.s_k.clamp(max=12), g)])
        fake.append(len(torch.unique(q)) / T38.P)
    obs, nul = float(has.double().mean()), sum(fake) / len(fake)
    b = [float((w * has).sum() / w.sum()) for w in draws_of(T38.P, FEW)]
    lo, hi = (float(torch.tensor(b, dtype=torch.float64).quantile(q_)) for q_ in (0.025, 0.975))
    print(f"{name}: {100 * obs:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}] of poems have one; stanzas re-dealt across poems {100 * nul:.1f}%, "
          f"times {obs / nul:.2f} [{lo / nul:.2f}, {hi / nul:.2f}]")
    c = Counter(T38.lines[i] for i in t.tolist())
    print("   lines that return most, in poems: " + "  ".join(f"{k} {v}" for k, v in c.most_common(10)) + f"; {len(c)} different lines")
    return obs, nul


def part_agents():
    hdr("S7 — THE AGENTS' OWN LINES (D12's natural.txt; too few for a test)")
    blocks, name = {}, None
    for ln in open(os.path.join(D12, "natural.txt"), encoding="utf8"):
        if ln.startswith("== "):
            name = ln[3:].split(" | ")[0]
            blocks[name] = ""
        elif name and not ln.startswith("#"):
            blocks[name] += ln
    n = eq = dup = fa = la = 0
    total = 0
    for name, t in blocks.items():
        ls, cur = [], ""
        for ch in t:
            if ch in ENDS:
                if cur:
                    ls.append(cur)
                cur = ""
            elif ch != " ":
                cur += ch
        total += len(ls)
        r = list(zip(ls, ls[1:]))
        e = sum(len(a) == len(b) for a, b in r)
        n, eq, dup, fa, la = n + len(r), eq + e, dup + sum(a == b for a, b in r), fa + sum(a[0] == b[0] for a, b in r), la + sum(a[-1] == b[-1] for a, b in r)
        if r:
            print(f"   {name}: {len(ls)} lines, {e} of {len(r)} neighbours equally long, {sum(a[0] == b[0] for a, b in r)} open alike, {sum(a[-1] == b[-1] for a, b in r)} end alike; lengths {' '.join(str(len(a)) for a in ls)}")
    print(f"all: {total} lines; neighbours equally long {eq} of {n} ({100 * eq / n:.0f}%), the same line twice {dup}, open alike {fa} of {n} ({100 * fa / n:.0f}%), end alike {la} of {n} ({100 * la / n:.0f}%)")
    print("   question and answer among them: " + " / ".join(blocks[k].strip() for k in ("hooke-proposal", "averroes-answer")))


def part_examples(T, m):
    hdr("EXAMPLES — lowest seed first, by rule")
    f, p = T.s_first, T.s_poem
    i = ((p[:-2] == p[2:]) & (f[:-2] == f[1:-1]) & (f[1:-1] == f[2:])).nonzero().flatten().tolist()
    for q in list(dict.fromkeys(p[i].tolist()))[:3]:
        print(f"three stanzas in a row open alike, seed {FIRST + q}: {show(T.texts[q])}")
    a = T.lp
    x = ((T.len[a] == T.len[a + 1]) & (T.len[a] >= 4) & (T.mask[a] & T.mask[a + 1]).eq(0).all(1)).nonzero().flatten().tolist()
    for z in x[:4]:
        print(f"equal length (4+), no shared character, seed {FIRST + int(T.poem[a[z]])}: {T.words[a[z]]} / {T.words[a[z] + 1]}")
    for z in T.qi[T.ans[T.qi]].tolist()[:6]:
        print(f"answered, seed {FIRST + int(T.poem[z])}: " + show(" ".join(("~" if T.j[z + d] == 1 and d else "") + T.words[z + d] + T.close[z + d].replace("~", "") for d in range(3))))
    for z in T.qi[~T.ans[T.qi]].tolist()[:6]:
        print(f"not answered, seed {FIRST + int(T.poem[z])}: " + show(" ".join(("~" if T.j[z + d] == 1 and d else "") + T.words[z + d] + T.close[z + d].replace("~", "") for d in range(3))))
    T38 = Text(m, T.texts, ENDS + " ")
    pp, tt = refrains(T38, T38.s_poem)
    found = sorted((q, T38.lines[t]) for q, t in zip(pp.tolist(), tt.tolist()) if len(T38.lines[t]) >= 4)
    for q, t in found[:3]:
        print(f"a line of 4+ characters returns, seed {FIRST + q}, {t}: {show(T.texts[q])}")


# ====================================================================== gates
HAND = "~我唱。我聽。我愛你。~我來。月？~月影。~誰在唱？我在唱。花\n花。~你來嗎？來了。一"


def by_hand(m):
    """every count of HAND worked out on paper"""
    T = Text(m, [HAND, HAND])
    w = torch.ones(2, dtype=torch.float64)
    a, g = anaphora(T, w), torch.Generator().manual_seed(1)
    b = parallel(T, w, g, 1)
    o = T.O3[0].sum(0)
    other = T.X3[0].sum(0)
    good = [T.nst == 10, len(T.sp) == 8, a["a"] == 1 / 4, abs(a["a_open"] - 1 / 3) < 1e-12, abs(a["a_line"] - 2 / 3) < 1e-12,
            len(T.lp) == 14, abs(b["b"] - 3 / 7) < 1e-12, abs(b["b_out"] - 2 / 6) < 1e-12, abs(b["b_none"] - 2 / 7) < 1e-12, b["b_free"] == 0,
            int(T.q.sum()) == 4, len(T.qi) == 2, bool(T.ans[T.qi].all()), len(T.si) == 16, int(T.ans[T.si].sum()) == 2, int(T.ans_out[T.si].sum()) == 0,
            [int(o[m.id[c]]) for c in "我月誰你"] == [2, 1, 1, 1], [int(other[m.id[c]]) for c in "我月花來一"] == [3, 1, 2, 1, 1], int(other.sum()) == 8]
    return good


def placebo(m, T, rounds):
    """first ratios on text that really is shuffled: stanzas re-dealt across poems for (a), lines for (b) and (c)"""
    g, out = torch.Generator().manual_seed(SEED + 21), {"a": 0.0, "b": 0.0, "c": 0.0}
    one = torch.ones(T.P, dtype=torch.float64)
    parts = [[s for s in t[1:].split("~") if s.strip(MARKS)] for t in T.texts]
    flat, k = [s for p in parts for s in p], T.s_k.clamp(max=6)
    assert len(flat) == T.nst
    for _ in range(rounds):
        to = redeal(k, g).tolist()
        it = iter(to)
        A = anaphora(Text(m, ["~" + "~".join(flat[next(it)] for _ in p) for p in parts]), one)
        out["a"] += A["a"] / A["a0"] / rounds
        deal = redeal(torch.where(T.done, T.j.clamp(max=4) - 1 + 4 * T.third, 12), g).tolist()
        texts, cur = [], [""] * T.P
        for i, (p, j) in enumerate(zip(T.poem.tolist(), T.j.tolist())):
            cur[p] += ("~" if j == 1 else "") + T.words[deal[i]] + T.close[i].replace("~", "")
        S = Text(m, cur)
        b, c = parallel(S, one, g, 1), answers(S, one, g, 40)
        out["b"] += b["b"] / b["b0"] / rounds
        out["c"] += c["c"] / c["c0"] / rounds
    return out


def gates(m):
    hdr("GATES")
    sha = hashlib.sha256(open(os.path.join(WDIR, "model.safetensors"), "rb").read()).hexdigest()
    gate(f"G1 weights sha256 {sha}", sha == SHA)
    for lab, pointer in (("with", True), ("without", False)):
        seeds = list(range(FIRST, FIRST + 9)) + [1, 2, 3]
        same = sum(a == stock(m, s, pointer) for a, s in zip(batch(m, seeds, pointer), seeds))
        gate(f"G2 batched generator {lab} the pointer = stock generate(), {same} of 12 poems", same == 12)
    old = batch(m, list(range(1, 25)), True)
    ln = torch.tensor([len(s) for t in old for s in t[1:].split("~")[:-1] if s], dtype=torch.float64)
    got = f"{sum(t[1:].count('~') for t in old)} ~, {len(ln)} complete stanzas, mean {ln.mean():.1f}, median {ln.sort().values[len(ln) // 2]:.0f}, max {ln.max():.0f}"
    gate(f"G3 D01, seeds 1..24: {got}", got.startswith("93 ~, 92 complete stanzas, mean 13.3, median 10") and got.endswith("max 65"))
    d15 = [x.rstrip("\n").replace("⏎", "\n") for x in open(os.path.join(D15, "corpus.txt"), encoding="utf8")]
    T = Text(m, d15, "。？！\n")
    same = int((T.last[T.lp] == T.last[T.lp + 1]).sum())
    gate(f"G3 D15, same line-end: {same} of {len(T.lp)}", (same, len(T.lp)) == (757, 4291))
    store = json.load(gzip.open(os.path.join(D38, "poems.json.gz"), "rt", encoding="utf8"))
    for dial, want in ((8, 0.1700), (0, 0.0866)):
        T = Text(m, [r[0] for k in store if k.startswith("corpus ") for r in store[k][dial]], ENDS + " ")
        r = len(torch.unique(refrains(T, T.s_poem)[0])) / T.P
        gate(f"G3 D38, poems with a refrain, pointer {'on' if dial else 'off'}: {r:.4f} of {T.P}", abs(r - want) < 5e-5)
    ok = by_hand(m)
    gate(f"G5 poem written by hand, {sum(ok)} of {len(ok)} counts as worked out on paper", all(ok))


# ====================================================================== exploratory, added after the verdict (PREREG.md, Deviations)
IMAGE_ROWS = (32, 33, 34, 35, 36, 37, 38, 92)  # D15's labels: flowers, trees, cold, rivers and boats, what falls, wind, sky, nature nouns


def e_moment(m, T):
    """at each `~` that a stanza opening follows directly: her odds of opening like the stanza before, pointer on and off, same page"""
    i, ids = T.sp, torch.tensor([m.encode(x) for x in T.texts])
    t = T.s_start[i + 1] - 1
    ok = ids[T.s_poem[i], t] == m.id["~"]
    i, t = i[ok], t[ok]
    p, n = T.s_poem[i], len(i)
    kind = torch.zeros(T.P, 81, dtype=torch.long)  # 1 = opens a stanza, 2 = opens another line
    kind[T.poem, T.start] = torch.where(T.j == 1, 1, 2)
    on, off, copy = torch.zeros(n, T.V, dtype=torch.float64), torch.zeros(n, T.V, dtype=torch.float64), torch.zeros(n, 80, dtype=torch.float64)

    def heat(q):
        lp = q.clamp_min(0).log()
        lp[:, 1] = -torch.inf
        return (lp / 0.85).softmax(-1)
    for lo in range(0, T.P, 200):
        k = ((p >= lo) & (p < lo + 200)).nonzero().flatten()
        c = {}
        full = m.forward(ids[lo:lo + 200, :80], c)[p[k] - lo, t[k]].exp()
        cp = c["copy"][p[k] - lo, t[k]]
        own = full - torch.zeros_like(full).scatter_add_(1, ids[p[k], :80], cp)
        on[k], off[k], copy[k] = heat(full), heat(own / own.sum(-1, keepdim=True)), cp
    x, y, s = T.s_first[i], T.s_first[i + 1], T.s_k[i].clamp(max=6) - 1
    row = torch.arange(n)

    def f(wp):
        w, r = wp[p], {}
        q = torch.bincount(s * T.V + x, weights=w, minlength=6 * T.V).view(6, T.V)
        for lab, D in (("on", on), ("off", off)):
            e = sum(float((w[s == k] @ D[s == k]) @ q[k]) / float(q[k].sum()) for k in range(6) if q[k].sum())
            r[lab], r[lab + "0"] = share(w, D[row, x]), e / float(w.sum())
        r["real"] = share(w, x == y)
        r["e_on"], r["e_off"] = r["on"] - r["on0"], r["off"] - r["off0"]
        return r | {"kept": r["e_off"] / r["e_on"]}
    B = boot(T, f, 30 if SMOKE else 200)
    print(f"{n} of {len(T.sp)} openings follow their `~` directly; she did open like the stanza before in {B.p('real')}")
    print(f"   her odds of that at that step, with the pointer {B.p('on')}, by chance {100 * B.v['on0']:.1f}%, above it {B.pt('e_on')} points")
    print(f"   same pages, pointer off at that one step {B.p('off')}, by chance {100 * B.v['off0']:.1f}%, above it {B.pt('e_off')} points; kept {B.r('kept')}")
    lab, here = kind[p][:, :80], torch.arange(80)[None] <= t[:, None]
    prev = torch.zeros(n, 80, dtype=torch.bool)
    prev[row, T.s_start[i]] = True
    total = float(copy.sum())
    print(f"   copy budget at that step {copy.sum(1).mean():.3f}; where it goes (share of the budget, share of the characters on the page):")
    for name, g in (("the opening of the stanza before", prev), ("openings of earlier stanzas", (lab == 1) & ~prev), ("openings of other lines", lab == 2), ("anything else", lab == 0)):
        g = g & here
        print(f"      {name}: {100 * float(copy[g].sum()) / total:.1f}%, {100 * int(g.sum()) / int(here.sum()):.1f}%")
    print(f"      its top target is the opening of the stanza before in {100 * float((copy.argmax(1) == T.s_start[i]).double().mean()):.1f}% of cases")


def e_lines(T, m):
    a = T.lp
    s = T.j[a].clamp(max=4) - 1 + 4 * T.third[a + 1]
    for what, z in (("neighbouring lines open alike", T.first), ("neighbouring lines end alike", T.last)):
        def f(wp, z=z):
            w = wp[T.poem[a]]
            h, i_ = share(w, z[a] == z[a + 1]), share(w, T.tid[a] == T.tid[a + 1])
            e, ei = expect(z[a], z[a + 1], s, w, T.V), expect(T.tid[a], T.tid[a + 1], s, w, len(T.lines))
            return {"r": h, "r0": e, "x": h / e, "xo": (h - i_) / (1 - i_) / ((e - ei) / (1 - ei)), "same": i_}
        B = boot(T, f)
        print(f"   {what}: {B.p('r')}, null {100 * B.v['r0']:.1f}%, times {B.r('x')}; exact repeats out, times {B.r('xo')}")
    print(f"   the same line twice in a row: {100 * B.v['same']:.1f}%")
    x, y, g = T.len[a], T.len[a + 1], torch.Generator().manual_seed(SEED + 31)
    chars = torch.full((len(T.lines), 12), -1, dtype=torch.long)
    for r, t in enumerate(T.lines):
        chars[r, :min(12, len(t))] = torch.tensor([m.id[c] for c in t[:12]])
    place = lambda p, q: ((chars[p] == chars[q]) & (chars[p] >= 0)).any(1)  # noqa: E731
    hit = (x == y) & (T.tid[a] != T.tid[a + 1]) & (x > 1) & place(T.tid[a], T.tid[a + 1])
    fake = 0.0
    for _ in range(100):
        b = a[redeal(s, g)] + 1
        fake += float(((x == T.len[b]) & (T.tid[a] != T.tid[b]) & (x > 1) & place(T.tid[a], T.tid[b])).double().mean()) / 100
    r = float(hit.double().mean())
    print(f"   one frame, one slot changed (equal length, 2+ characters, not the same line, a character in the same place): {100 * r:.1f}% of neighbours, re-dealt {100 * fake:.1f}%, times {r / fake:.2f}")
    cell = T.len.clamp(max=5) - 1 + 5 * T.third + 15 * (T.j == 1).long() + 30 * T.full.long()
    nxt = lambda v: torch.cat([v[1:], v[:1]])  # noqa: E731
    one = lambda v: (v & T.n1).nonzero().flatten()  # noqa: E731
    you, me = (torch.tensor([any(z in w for z in c) for w in T.words]) for c in ("你妳", "我"))
    line_m(boot(T, lambda wp: matched(T, one(T.q), one(T.s), nxt(T.q), cell, wp)), "   the next line is another question")
    line_m(boot(T, lambda wp: matched(T, one(T.q & you & ~me), one(T.s & you & ~me), nxt(me), cell, wp)), "   after a question with 你 or 妳 and no 我, the next line says 我")


def e_replies(T):
    """你來嗎？我來。 the next line is the question without its particle, as it stands or with 你 and 我 swapped"""
    swap = str.maketrans("你妳我", "我我你")
    q = [i for i in (T.q & T.n1).nonzero().flatten().tolist() if T.words[i][-1] in "嗎呢" and len(T.words[i]) > 2]
    g = torch.Generator().manual_seed(SEED + 32)

    def kinds(i, j):
        core, r = T.words[i][:-1], T.words[j]
        return r == core, r == core.translate(swap) != core, core in r or core.translate(swap) in r
    real = [kinds(i, i + 1) for i in q]
    thirds, fake = T.third[torch.tensor(q)], [0.0] * 3
    for _ in range(50):
        for i, j in zip(q, redeal(thirds, g).tolist()):
            for z, h in enumerate(kinds(i, q[j] + 1)):
                fake[z] += h / 50
    n = [sum(r[z] for r in real) for z in range(3)]
    print(f"{len(q)} questions in 嗎 or 呢 with 2+ other characters; the next line is the question without its particle {n[0]} times (shuffled {fake[0]:.1f}), "
          f"with 你 and 我 swapped {n[1]} (shuffled {fake[1]:.1f}), contains one of the two {n[2]} (shuffled {fake[2]:.1f})")
    c = Counter(T.words[i] + "？" + T.words[i + 1] + "。" for i, r in zip(q, real) if r[1])
    print("   swapped: " + "  ".join(f"{k} {v}" for k, v in c.most_common(8)))


def e_image(T, image, name):
    """does a stanza open on an image and then turn to a person?"""
    person = torch.zeros(T.V, dtype=torch.bool)
    ids = {c: i for i, c in enumerate(T.vocab)}
    person[[ids[c] for c in PERSONS]] = True
    n_i = torch.tensor([sum(bool(image[ids[c]]) for c in w) for w in T.lines])[T.tid].double()
    n_p = torch.tensor([sum(c in PERSONS for c in w) for w in T.lines])[T.tid].double()
    long = torch.zeros(len(T.poem), dtype=torch.bool)
    for z in (T.s_line[T.s_n >= 4]).tolist():
        long[z:z + 4] = bool(T.done[z + 3])
    I, H = (n_i > 0) & (n_p == 0), (n_p > 0) & (n_i == 0)
    a = T.lp
    fw, bw = I[a] & H[a + 1], H[a] & I[a + 1]
    top, later = T.j[a] == 1, T.s_k[T.st[a]] > 1

    def f(wp):
        O, X = torch.tensordot(wp, T.O3, 1), torch.tensordot(wp, T.X3, 1)
        mix = O.sum(1) / O.sum()
        r = {"o": float(O[:, image].sum() / O.sum()), "x": float((mix * X[:, image].sum(1) / X.sum(1)).sum())}
        r["t"] = r["o"] / r["x"]
        w = wp[T.poem]
        for j in range(1, 5):
            k = long & (T.j == j)
            r[f"i{j}"], r[f"p{j}"] = (float((w[k] * v[k]).sum() / (w[k] * T.len[k]).sum()) for v in (n_i, n_p))
        v = wp[T.poem[a]]
        for lab, k in (("1", top), ("2", ~top), ("l", top & later)):
            r["f" + lab], r["b" + lab] = float((v[k] * fw[k]).sum()), float((v[k] * bw[k]).sum())
            r["q" + lab] = r["f" + lab] / max(1.0, r["b" + lab])
        return r | {"qq": r["q1"] / r["q2"]}
    B = boot(T, f)
    print(f"{name}: a stanza opens on an image character {B.p('o')}, other lines {B.p('x')}, times {B.r('t')}")
    print(f"   stanzas of 4+ complete lines ({int((long & (T.j == 1)).sum())}), share of the characters in line 1, 2, 3, 4:  image " + "  ".join(B.p(f"i{j}") for j in range(1, 5))
          + ";  我 你 她 and the like " + "  ".join(B.p(f"p{j}") for j in range(1, 5)))
    print(f"   from line 1 to line 2: image then person {B.v['f1']:.0f}, person then image {B.v['b1']:.0f}, ratio {B.r('q1')}; later neighbours {B.v['f2']:.0f} and {B.v['b2']:.0f}, "
          f"ratio {B.r('q2')}; first over later {B.r('qq')}; without first stanzas {B.r('ql')}")
    return B


def explore(m, ON, OFF):
    hdr("EXPLORATORY — added after the verdict, see PREREG.md; cannot move it")
    print("E1. THE MOMENT OF OPENING (ON pages): is it the pointer, at that one step?")
    e_moment(m, ON)
    x, y, k = ON.s_first[ON.sp], ON.s_first[ON.sp + 1], ON.s_k[ON.sp].clamp(max=6) - 1
    e = expect(x, y, k, torch.ones(len(x), dtype=torch.float64), ON.V) * len(x)
    me = m.id["我"]
    cx, cy, n = torch.bincount(k[x == me], minlength=6).double(), torch.bincount(k[y == me], minlength=6).double(), torch.bincount(k, minlength=6).double()
    e_me, h, h_me = float((cx * cy / n.clamp_min(1)).sum()), int((x == y).sum()), int(((x == y) & (x == me)).sum())
    print(f"   pairs that open alike {h}, by chance {e:.0f}, above it {h - e:.0f}; with 我 {h_me}, by chance {e_me:.0f}, above it {h_me - e_me:.0f} = {100 * (h_me - e_me) / (h - e):.1f}% of the surplus")
    print("E2. LINES AND QUESTIONS WITHOUT THE POINTER")
    print(" ON")
    e_lines(ON, m)
    print(" OFF")
    e_lines(OFF, m)
    print("E3. REPLIES IN PROPER FORM (ON)")
    e_replies(ON)
    print("E4. DOES A STANZA OPEN ON AN IMAGE? New poems, rule fixed first")
    image = (m.W["descriptors"][list(IMAGE_ROWS)] > 0.3).any(0)
    print("   image characters, rows " + ", ".join(map(str, IMAGE_ROWS)) + f" of the designers' sheet: {''.join(c for c, i in zip(m.vocab, image.tolist()) if i)} ({int(image.sum())})")
    new = FIRST + POEMS
    print(f"   fresh sets: {POEMS} poems each, seeds {new}..{new + POEMS - 1}")
    N1, N0 = Text(m, poems(m, "fresh-on", True, first=new)), Text(m, poems(m, "fresh-off", False, first=new))
    for T in (N1, N0):
        T.vocab = m.vocab
    B = e_image(N1, image, "with the pointer")
    print(f"   LEAD {'HOLDS' if B.ci('t')[0] > 1.5 and B.ci('qq')[0] > 1.5 else 'DOES NOT HOLD'} (both intervals above 1.5: opening against other lines, first two lines against later ones)")
    e_image(N0, image, "without the pointer")
    print("E5. THE FOUR DEVICES AGAIN, on the fresh poems")
    for lab, T in (("with the pointer", N1), ("without", N0)):
        B = run_devices(T, 30 if SMOKE else 200, 5)
        one, two, both, v = verdict(B)
        print(f"   {lab}: times the null (a) {B.r('x_a')}, (b) {B.r('x_b')}, repeats out {B.r('x_b_out')}, (c) {B.r('x_c')}, (d) {B.r('x_d')}; echo controls (a) {B.r('x_a_echo')}, (b) {B.r('x_b_free')}, "
              f"(c) {B.r('x_c_s')}, (d) {B.r('x_d_other')}; the rules would say {v}")
    print("E6. D38'S REFRAINS AGAINST CHANCE, its own poems")
    store = json.load(gzip.open(os.path.join(D38, "poems.json.gz"), "rt", encoding="utf8"))
    for dial, lab in ((8, "pointer on"), (0, "pointer off")):
        part_lines(m, lab, [r[0] for k in store if k.startswith("corpus ") for r in store[k][dial]])
    print("E7. THE AGENTS' LINES, shuffled among themselves")
    blocks, name = {}, None
    for ln in open(os.path.join(D12, "natural.txt"), encoding="utf8"):
        if ln.startswith("== "):
            name = ln[3:].split(" | ")[0]
            blocks[name] = []
        elif name and not ln.startswith("#"):
            for c in "，？！\n":
                ln = ln.replace(c, "。")
            blocks[name] += [len(z) for z in ln.replace(" ", "").split("。") if z]
    lens, size = [z for b in blocks.values() for z in b], [len(b) for b in blocks.values()]
    same = lambda ls: sum(ls[i] == ls[i + 1] for n, o in zip(size, [sum(size[:z]) for z in range(len(size))]) for i in range(o, o + n - 1))  # noqa: E731
    g = torch.Generator().manual_seed(SEED + 33)
    fake = [same([lens[z] for z in torch.randperm(len(lens), generator=g).tolist()]) for _ in range(10000)]
    pairs = sum(n - 1 for n in size)
    print(f"   {same(lens)} of {pairs} neighbours equally long; shuffled {sum(fake) / len(fake):.1f} of {pairs} ({100 * sum(fake) / len(fake) / pairs:.0f}%), largest of 10000 shuffles {max(fake)}; times {same(lens) * len(fake) / sum(fake):.2f}")
    sha = hashlib.sha256(open(os.path.join(WDIR, "model.safetensors"), "rb").read()).hexdigest()
    gate("G1 weights sha256 unchanged after the exploratory part", sha == SHA)


NAME_CHARS = "聲影梨枝衣紙歌答返月暖樂等盈聽玉點" + "藍候" + "花"  # OpenAI's report, section 4.3, as printed by D17


def e_names(m, T, name, sheet):
    ids = {c: i for i, c in enumerate(m.vocab)}
    image = (m.W["descriptors"][list(IMAGE_ROWS)] > 0.3).any(0)
    named = torch.zeros(T.V, dtype=torch.bool)
    named[[ids[c] for c in NAME_CHARS]] = True
    person = torch.zeros(T.V, dtype=torch.bool)
    person[[ids[c] for c in PERSONS]] = True
    moon = torch.zeros(T.V, dtype=torch.bool)
    moon[ids["月"]] = True
    classes = {"images, nobody's name": image & ~named, "names, no image": named & ~image, "both (月 花 梨 枝)": named & image,
               "all images without 月": image & ~moon, "persons (我 你 她 ...)": person, "all the rest": ~(image | named | person)}

    def f(wp):
        O, X, A = (torch.tensordot(wp, M, 1) for M in (T.O3, T.X3, T.B))
        mix, r = O.sum(1) / O.sum(), {}
        for n, (lab, c) in enumerate(classes.items()):
            r[f"o{n}"], r[f"x{n}"], r[f"a{n}"] = float(O[:, c].sum() / O.sum()), float((mix * X[:, c].sum(1) / X.sum(1)).sum()), float(A[c].sum() / A.sum())
            r[f"t{n}"] = r[f"o{n}"] / r[f"x{n}"]
        return r
    B = boot(T, f)
    print(f" {name}: share of stanza openings, of other line openings, times; share of all her characters, of her training text")
    for n, (lab, c) in enumerate(classes.items()):
        print(f"   {lab}: {B.p(f'o{n}')}, {B.p(f'x{n}')}, {B.r(f't{n}')}; {100 * B.v[f'a{n}']:.1f}%, {100 * float(sheet[c].sum() / sheet.sum()):.1f}%")
    only = classes["images, nobody's name"]
    n_i = torch.tensor([sum(bool(only[ids[c]]) for c in w) for w in T.lines])[T.tid]
    n_p = torch.tensor([sum(c in PERSONS for c in w) for w in T.lines])[T.tid]
    I, H, a = (n_i > 0) & (n_p == 0), (n_p > 0) & (n_i == 0), T.lp
    fw, bw, top = I[a] & H[a + 1], H[a] & I[a + 1], T.j[a] == 1

    def g(wp):
        v = wp[T.poem[a]]
        q = [float((v[k] * z[k]).sum()) for k in (top, ~top) for z in (fw, bw)]
        return {"f1": q[0], "b1": q[1], "f2": q[2], "b2": q[3], "q1": q[0] / max(1.0, q[1]), "q2": q[2] / max(1.0, q[3]), "qq": q[0] / max(1.0, q[1]) / (q[2] / max(1.0, q[3]))}
    G = boot(T, g)
    print(f"   order, images that are nobody's name: line 1 to 2, image then person {G.v['f1']:.0f}, person then image {G.v['b1']:.0f}, ratio {G.r('q1')}; later neighbours {G.v['f2']:.0f} and "
          f"{G.v['b2']:.0f}, ratio {G.r('q2')}; first over later {G.r('qq')}")
    forms = {x for c in NAME_CHARS for x in (c, c + c, c + "兒")} | {"知音"}
    alone = torch.tensor([w in forms for w in T.lines])[T.tid]
    d, first = T.done, T.j == 1

    def h(wp):
        w = wp[T.poem]
        r = {"u": share(w[d & first], alone[d & first]), "v": share(w[d & ~first], alone[d & ~first])}
        return r | {"t": r["u"] / r["v"]}
    N = boot(T, h)
    c = Counter(T.words[i] for i in (alone & d & first).nonzero().flatten().tolist())
    print(f"   lines that are nothing but a name: {N.p('u')} of first lines, {N.p('v')} of other lines, times {N.r('t')}; most common as first line: " + "  ".join(f"{k} {v}" for k, v in c.most_common(12)))
    ok = B.ci("t0")[0] > 1.5 and G.ci("qq")[0] > 1.5
    print(f"   images that are nobody's name {'pass' if ok else 'do NOT pass'} both of E4's bars (opening {B.r('t0')}, order {G.r('qq')})")


def explore2(m):
    print("E8. NAMES OR IMAGES? the fresh poems of E4")
    count = torch.zeros(len(m.vocab), dtype=torch.float64)
    for ln in open(os.path.join(D15, "sheet.tsv"), encoding="utf8"):
        if not ln.startswith("#"):
            ch, n = ln.rstrip("\n").split("\t")[:2]
            ch = {"⏎": "\n", "␣": " "}.get(ch, ch)
            if ch in m.id and ch not in "~＊" + MARKS:
                count[m.id[ch]] = float(n) - 1
    print(f"   names: {NAME_CHARS}; training text {count.sum():.0f} word characters")
    new = FIRST + POEMS
    for name, pointer in (("fresh-on", True), ("fresh-off", False)):
        e_names(m, Text(m, poems(m, name, pointer, first=new)), "with the pointer" if pointer else "without the pointer", count)
    sha = hashlib.sha256(open(os.path.join(WDIR, "model.safetensors"), "rb").read()).hexdigest()
    gate("G1 weights sha256 unchanged after the second exploratory round", sha == SHA)


def main():
    m = load(threads=1)
    if PROBE:
        t0 = time.time()
        batch(m, list(range(9_800_001, 9_800_251)), True)
        t1 = time.time()
        batch(m, list(range(9_800_001, 9_800_251)), False)
        print(f"probe: {1000 * (t1 - t0) / 250:.1f} ms per poem with the pointer, {1000 * (time.time() - t1) / 250:.1f} ms without")
        return
    if EXPLORE:
        explore(m, Text(m, poems(m, "on", True)), Text(m, poems(m, "off", False)))
        print(f"runtime {time.time() - T0:.0f} s", file=sys.stderr)
        return
    if EXPLORE2:
        explore2(m)
        print(f"runtime {time.time() - T0:.0f} s", file=sys.stderr)
        return
    print(f"D42 — does she have rhetoric? {POEMS} poems per set, seeds {FIRST}..{FIRST + POEMS - 1}, prompt ~, 80 characters, temperature 0.85")
    gates(m)
    ON, OFF = Text(m, poems(m, "on", True)), Text(m, poems(m, "off", False))
    pl = placebo(m, ON, 2 if SMOKE else 10)
    print("G4 placebo, first ratios on shuffled text: " + ", ".join(f"({k}) {v:.3f}" for k, v in pl.items()))
    if not SMOKE:
        gate("G4 all within 0.05 of 1", all(abs(v - 1) <= 0.05 for v in pl.values()))

    hdr("THE POEMS")
    part_corpus("ON, the stock model", ON)
    part_corpus("OFF, pointer cut", OFF)

    hdr("THE FOUR DEVICES (ON; bars: 1.5 times the null, 1.2 times the echo control, whole 95% interval)")
    A = run_devices(ON, DRAWS, 1)
    table(A)
    one, two, both, v = verdict(A)
    print("\nbar 1 met: " + (", ".join(NAMES[k] for k in "abcd" if one[k]) or "none"))
    print("bar 2 met: " + (", ".join(NAMES[k] for k in "abcd" if two[k]) or "none"))
    print("both met:  " + (", ".join(NAMES[k] for k in both) or "none"))
    print(f"PREREGISTERED VERDICT: {v}   (bar 1: {sum(one.values())} of 4, bar 2: {sum(two.values())} of 4, both: {len(both)} of 4)")

    hdr("WHERE IT COMES FROM — the same seeds without the pointer")
    Z = run_devices(OFF, DRAWS, 2)
    table(Z)
    print("\nkept without the pointer (points above the null without it / with it):")
    for k, lab in (("a", NAMES["a"]), ("a_out", "    exact repeats out"), ("b", NAMES["b"]), ("b_out", "    exact repeats out"),
                   ("b_free", "    no shared character"), ("c", NAMES["c"]), ("d", NAMES["d"])):
        r = Z.v["e_" + k] / A.v["e_" + k]
        d = Z.d["e_" + k] / A.d["e_" + k]
        name = "the pointer's" if r <= 1 / 3 else "not the pointer's" if r >= 2 / 3 else "both"
        print(f"   {lab:52s} {r:.2f} [{float(d.quantile(0.025)):.2f}, {float(d.quantile(0.975)):.2f}]   {name}")

    part_a(ON, m)
    part_b(ON)
    part_c(ON, m)
    part_d(ON, m)

    hdr("S5 — WHOLE LINES THAT RETURN (D38's refrain: a closed line of 3+ characters in two or more stanzas)")
    part_lines(m, "ON", ON.texts)
    part_lines(m, "OFF", OFF.texts)

    hdr("S6 — OTHER WAYS TO CUT LINES")
    for lab, ends in (("the hint's, only 。 and ， end a line", "。，"), ("D15's, commas do not end a line", "。？！\n")):
        T = Text(m, ON.texts, ends)
        print(f"\n--- {lab}")
        part_corpus("ON", T)
        B = run_devices(T, FEW, 3)
        table(B)
        o, t, b, v2 = verdict(B)
        print(f"bar 1 met: {', '.join(k for k in 'abcd' if o[k]) or 'none'}; bar 2 met: {', '.join(k for k in 'abcd' if t[k]) or 'none'}; the rules would say {v2}")

    part_agents()
    part_examples(ON, m)

    hdr("END")
    sha = hashlib.sha256(open(os.path.join(WDIR, "model.safetensors"), "rb").read()).hexdigest()
    gate("G1 weights sha256 unchanged at the end", sha == SHA)
    explore(m, ON, OFF)
    explore2(m)
    print(f"runtime {time.time() - T0:.0f} s", file=sys.stderr)


if __name__ == "__main__":
    main()
