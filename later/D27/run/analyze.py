"""D27 — pointer vs endings: direct competition or downstream history? (run 20261224-wave4-D27)

Preregistered in PREREG.md beside this file. Every number the brief quotes is printed here.

  nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python analyze.py 2>/dev/null | tee output.txt

--smoke runs the same code on other seeds with few poems, only to catch crashes.
--layout prints only the last table of E4, from the saved new poems. A full run prints it inside E4; it was added
after the last full run and appended to output.txt this way to spare the shared machine (PREREG.md, Deviations).
"""
import gzip
import hashlib
import math
import os
import resource
import sys
import time
import traceback
from collections import defaultdict
from types import SimpleNamespace

sys.dont_write_bytecode = True  # write nothing outside the run dir
RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN))
sys.path.insert(0, LANE)
from tools.common import WDIR, load, poem  # noqa: E402

import torch  # noqa: E402

torch.set_grad_enabled(False)
sys.stdout.reconfigure(line_buffering=True)

T0 = time.time()
SMOKE = "--smoke" in sys.argv
F64 = torch.float64
SEEDS = list(range(9001, 9061)) if SMOKE else list(range(2700001, 2705001))
N, LEN, TEMP, BOOT, SEED = len(SEEDS), 80, 0.85, 2000, 20261224
NEW = list(range(9061, 9121)) if SMOKE else list(range(2705001, 2710001))  # exploratory part
SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
WAYS = ("on", "off", "free", "held")
BUCKETS = ((1, 5), (6, 10), (11, 20), (21, 40), (41, 79))
LONG = (41, 79)

m = load(threads=1)
W, V, WIDTH = m.W, m.c["vocab"], m.c["width"]
TILDE, STAR, STOP, AI, NI, BREAK, SPACE = (m.id[c] for c in "~＊。愛你\n ")
MARKS = [m.id[c] for c in "~。，？！\n ＊"]
CHARS = [TILDE, STOP, NI, AI, BREAK, SPACE]  # the last two only for the exploratory part
WORDS = [i for i in range(V) if i not in MARKS]
TRI = torch.ones(LEN, LEN, dtype=torch.bool).tril()


# ---------- small tools ----------
def hdr(s):
    print("\n" + "=" * 100 + f"\n{s}\n" + "=" * 100)


def abort(why):
    print(f"GATE FAILED: {why} -> abort, no verdict")
    sys.exit(1)


def need(ok, why):
    if not ok:
        abort(why)


def show(text):
    return text.replace("\n", "⏎").replace(" ", "␣")


def sha256():
    with open(os.path.join(WDIR, "model.safetensors"), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def rng(salt=0):
    return torch.Generator().manual_seed(SEED + salt)


# ---------- the model, D06's re-implementation with its pointer switch ----------
def rms(x):
    return x / torch.sqrt((x * x).mean(-1, keepdim=True) + 1e-6)


def scores(x, name, index):
    T, half = x.shape[1], WIDTH // 2
    q, k = x @ W[name + ".q"].T, x @ W[name + ".k"].T
    key = torch.zeros_like(k)
    key[:, 1:, :half] = k[:, :-1, :half]  # first half describes the character before
    key[:, :, half:] = k[:, :, half:]     # second half describes the character itself
    s = q @ key.transpose(1, 2) / math.sqrt(WIDTH) + W[f"position.{index}"][:T, :T]
    return s.masked_fill(torch.ones(T, T, dtype=torch.bool).triu(1), -torch.inf)


def read(ids):
    """ids [B, T] -> vocabulary logits [B, T, 384] and pointer scores [B, T, T], before their common softmax."""
    x = m.embed[ids]
    for l in range(m.c["layers"]):
        h, written = rms(x), torch.zeros_like(x)
        for i in range(m.c["heads"]):
            name = f"layers.{l}.heads.{i}"
            written = written + scores(h, name, i).softmax(-1) @ (h @ W[name + ".v"].T) @ W[name + ".o"].T
        x = x + written
        x = x + (rms(x) @ W[f"layers.{l}.first"].T).relu() @ W[f"layers.{l}.second"].T
    x = rms(x)
    return x @ m.unembed.T + W["bias"][:ids.shape[1]], scores(x, "pointer", m.c["heads"])


def split(ids, off=None):
    """The vocabulary part and the copy part of the final softmax. off = rows (steps) whose pointer is cut."""
    logits, s = read(ids)
    if off is not None:
        s[:, off] = -torch.inf
    both = torch.cat([logits, s], -1).softmax(-1)
    return both[..., :V], both[..., V:]


def join(v, copy, ids):
    """vocabulary part + copied part, [B, T, 384]"""
    return v + torch.zeros_like(v).scatter_add_(2, ids[:, None, :].expand(-1, ids.shape[1], -1), copy)


def odds(p):
    """Probabilities on any scale -> what she samples from: ＊ removed, temperature 0.85."""
    lp = p.log()
    lp[..., STAR] = -torch.inf
    return (lp / TEMP).softmax(-1)


# ---------- writing ----------
def mix(on, off, way):
    """The odds to draw from. In the two mixed ways ~ comes from one reader, everything else from the other."""
    if way in ("on", "off"):
        return on if way == "on" else off
    rest, tilde = (on, off[:, TILDE]) if way == "free" else (off, on[:, TILDE])
    q = rest * ((1 - tilde) / (1 - rest[:, TILDE]))[:, None]
    q[:, TILDE] = tilde
    return q


def write(seeds, way):
    """D11's batched writer as D24 used it (key/value cache, each step computes the newest character only)."""
    B, half, root = len(seeds), WIDTH // 2, math.sqrt(WIDTH)
    gens = [torch.Generator().manual_seed(s) for s in seeds]
    ids = torch.full((B, LEN + 1), TILDE)
    heads = [f"layers.{l}.heads.{i}" for l in range(m.c["layers"]) for i in range(m.c["heads"])]
    K = {n: torch.zeros(B, LEN, WIDTH, dtype=F64) for n in heads + ["pointer"]}
    U = {n: torch.zeros(B, LEN, WIDTH, dtype=F64) for n in heads}
    before = {n: torch.zeros(B, half, dtype=F64) for n in K}

    def score(x, name, index, t):
        k = x @ W[name + ".k"].T
        K[name][:, t, :half], K[name][:, t, half:] = before[name], k[:, half:]
        before[name] = k[:, :half]
        q = x @ W[name + ".q"].T
        return (K[name][:, :t + 1] @ q[:, :, None])[:, :, 0] / root + W[f"position.{index}"][t, :t + 1]

    for t in range(LEN):
        x = m.embed[ids[:, t]]
        for l in range(m.c["layers"]):
            h, add = rms(x), 0
            for i in range(m.c["heads"]):
                n = f"layers.{l}.heads.{i}"
                a = score(h, n, i, t).softmax(-1)
                U[n][:, t] = h @ W[n + ".v"].T
                add = add + (a[:, None, :] @ U[n][:, :t + 1])[:, 0] @ W[n + ".o"].T
            x = x + add
            x = x + (rms(x) @ W[f"layers.{l}.first"].T).relu() @ W[f"layers.{l}.second"].T
        x = rms(x)
        logits = x @ m.unembed.T + W["bias"][t]
        both = torch.cat([logits, score(x, "pointer", m.c["heads"], t)], -1).softmax(-1)
        q = mix(odds(both[:, :V].scatter_add(1, ids[:, :t + 1], both[:, V:])), odds(logits.softmax(-1)), way)
        for b in range(B):
            ids[b, t + 1] = torch.multinomial(q[b], 1, generator=gens[b])[0]
    return ids


def many(seeds, way, size=250):
    return torch.cat([write(seeds[i:i + size], way) for i in range(0, len(seeds), size)])


def slow(seed, way):
    """The same poem through stock code. Pointer on: common.poem(). Off: stock generate() around the stock
    forward with the copied part taken out. Mixed ways: a loop around the stock forward."""
    stock = m.forward

    def cut(ids, cache=None):
        c = {}
        p = stock(ids, c).exp()
        rest = (p - torch.zeros_like(p).scatter_add_(2, ids[:, None, :].expand(-1, ids.shape[1], -1), c["copy"]))
        return (rest.clamp_min(0) / rest.clamp_min(0).sum(-1, keepdim=True)).log()

    if way == "on":
        return m.encode(poem(m, seed))
    if way == "off":
        m.forward = cut
        try:
            return m.encode(poem(m, seed))
        finally:
            del m.forward
    g, page = torch.Generator().manual_seed(seed), [TILDE]
    for _ in range(LEN):
        x = torch.tensor([page])
        on, off = (odds(f(x)[:, -1].exp()) for f in (stock, cut))
        page.append(int(torch.multinomial(mix(on, off, way)[0], 1, generator=g)))
    return page


def corpus(way, seeds=SEEDS, name=""):
    """The fresh poems, kept in the run dir so that a re-run does not have to write them again."""
    if SMOKE:
        return many(seeds, way)
    path = os.path.join(RUN, f"corpus-{name}{way}.txt.gz")
    if not os.path.exists(path):
        with open(path, "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as f:
            for r in many(seeds, way).tolist():
                f.write((m.decode(r).replace("\n", "⏎") + "\n").encode("utf8"))
    with gzip.open(path, "rt", encoding="utf8") as f:
        ids = torch.tensor([m.encode(line.rstrip("\n").replace("⏎", "\n")) for line in f])
    need(ids.shape == (N, LEN + 1), f"{path} has the wrong shape")
    probe = [0, N // 2, N - 1]
    need(torch.equal(write([seeds[i] for i in probe], way), ids[probe]), f"{path} is stale")
    return ids


# ---------- reading: one row per prefix ----------
def depth_of(ids):
    """characters since the last ~, D05's stanza length so far"""
    d = torch.zeros(ids.shape, dtype=torch.long)
    for t in range(1, ids.shape[1]):
        d[:, t] = torch.where(ids[:, t] == TILDE, 0, d[:, t - 1] + 1)
    return d


def without(v, copy, ids, gone):
    """Her odds of ~ when the positions in `gone` are taken out of the pointer and the rest stays as it is."""
    return odds(v.scatter_add(1, ids, copy.masked_fill(gone, 0.0)))[:, TILDE]


def book(ids, check=True):
    """Every prefix of every poem: her odds with and without the pointer, and what the pointer holds."""
    col, gap = defaultdict(list), [0.0, 0.0, 0.0]
    moved = {c: [torch.zeros(V, dtype=F64), torch.zeros(V, dtype=F64)] for c in (STOP, AI)}
    table = W["position.2"][:LEN, :LEN].exp()
    for a in range(0, len(ids), 125):
        x = ids[a:a + 125, :LEN]
        v, copy = split(x)
        raw_on = join(v, copy, x)
        budget = copy.sum(-1)
        raw_off = v / v.sum(-1, keepdim=True)
        if check:
            c = {}
            stock = m.forward(x, c)
            copied = torch.zeros_like(v).scatter_add_(2, x[:, None, :].expand(-1, LEN, -1), c["copy"])
            rest = stock.exp() - copied
            gap[0] = max(gap[0], float((stock - raw_on.log()).abs().max()))
            gap[1] = max(gap[1], float((rest / rest.sum(-1, keepdim=True) - raw_off).abs().max()))
            gap[1] = max(gap[1], float((split(x, off=slice(None))[0] - raw_off).abs().max()))
        on, off = odds(raw_on), odds(v)
        prv = torch.cat([torch.full_like(x[:, :1], -1), x[:, :-1]], 1)
        match = (prv[:, None, :] == x[:, :, None]) & TRI          # target j: what followed an earlier copy of x[t]
        is_t = (x == TILDE)[:, None, :] & TRI
        on_tilde = (copy * is_t).sum(-1)
        gap[2] = max(gap[2], float((raw_on[..., TILDE] - raw_off[..., TILDE]
                                    - budget * (on_tilde / budget - raw_off[..., TILDE])).abs().max()))
        last = (match * torch.arange(1, LEN + 1)).max(-1).values
        top = copy.argmax(-1)
        w = table * match
        begin = torch.arange(LEN) - depth_of(x)                   # where the running stanza opened
        run = match & (torch.arange(LEN) > begin[:, :, None])     # what followed the earlier 。 of the running stanza
        sep = ((x == BREAK) | (x == SPACE))[:, None, :]
        col["on"].append(on[..., CHARS])
        col["off"].append(off[..., CHARS])
        col["raw_on"].append(raw_on[..., CHARS])
        col["raw_off"].append(raw_off[..., CHARS])
        for name, val in (
                ("cur", x), ("nxt", ids[a:a + 125, 1:]), ("budget", budget), ("on_tilde", on_tilde),
                ("n_match", match.sum(-1)), ("n_match_t", (match & is_t).sum(-1)),
                ("w_match", (copy * match).sum(-1)), ("w_match_t", (copy * (match & is_t)).sum(-1)),
                ("table_t", (w * is_t).sum(-1) / w.sum(-1).clamp_min(1e-300)),
                ("last", torch.where(last > 0, x.gather(1, (last - 1).clamp_min(0)), -1)),
                ("top", x.gather(1, top)), ("top_match", match.gather(2, top[..., None])[..., 0]),
                ("page_t", is_t.sum(-1) / torch.arange(1, LEN + 1)),
                ("n_run", run.sum(-1)), ("n_run_sep", (run & sep).sum(-1)),
                ("w_cont_sep", (copy * (match & sep)).sum(-1)),
                ("word_on", on[..., WORDS].sum(-1)), ("word_off", off[..., WORDS].sum(-1))):
            col[name].append(val)
        for c in (STOP, AI):
            for k, p in enumerate((on, off)):
                moved[c][k] += p[x == c].sum(0)
        r = x == STOP
        args = v[r], copy[r], x[:, None, :].expand(-1, LEN, -1)[r]
        mr, tr, seen = match[r], is_t[r], TRI.expand(len(x), -1, -1)[r]
        cont, other = mr & ~tr, seen & ~mr & ~tr
        rank = torch.empty_like(args[2]).scatter_(
            1, args[1].masked_fill(~other, -1.0).argsort(dim=-1, descending=True, stable=True),
            torch.arange(LEN).expand(len(args[2]), -1))
        for name, gone in (("no_cont", cont), ("no_heavy", other & (rank < cont.sum(-1, keepdim=True))),
                           ("no_match", mr), ("no_tilde", tr), ("only_cont", seen & ~cont)):
            full = torch.full(x.shape, torch.nan, dtype=F64)
            full[r] = without(*args, gone)
            col[name].append(full)
    b = SimpleNamespace(ids=ids, gap=gap, moved=moved, n=len(ids))
    for name, parts in col.items():
        x = torch.cat(parts)
        setattr(b, name, x.reshape(-1, len(CHARS)) if x.dim() == 3 else x.flatten())
    b.depth, b.t = depth_of(ids)[:, :LEN].flatten(), torch.arange(LEN).repeat(len(ids))
    b.g = torch.arange(len(ids)).repeat_interleave(LEN)
    return b


# ---------- estimates with intervals: the seeds are resampled, the same draws for every way of writing ----------
DRAWS = torch.zeros(BOOT, N, dtype=F64).scatter_add_(
    1, torch.randint(0, N, (BOOT, N), generator=rng()), torch.ones(BOOT, N, dtype=F64))


class Est:
    """A number and its value in every resample; arithmetic works on both."""

    def __init__(self, v, b):
        self.v, self.b = v, b

    def _do(self, o, f):
        return Est(f(self.v, o.v), f(self.b, o.b)) if isinstance(o, Est) else Est(f(self.v, o), f(self.b, o))

    def __add__(self, o): return self._do(o, lambda a, b: a + b)
    def __sub__(self, o): return self._do(o, lambda a, b: a - b)
    def __mul__(self, o): return self._do(o, lambda a, b: a * b)
    def __truediv__(self, o): return self._do(o, lambda a, b: a / b)
    def ln(self): return Est(math.log(self.v), self.b.log())

    def ci(self):
        return self.b.quantile(torch.tensor([0.025, 0.975], dtype=F64)).tolist()

    def above(self): return self.ci()[0] > 0
    def below(self): return self.ci()[1] < 0

    def s(self, d=3, sign="", scale=1.0):
        lo, hi = self.ci()
        return f"{scale * self.v:{sign}.{d}f} [{scale * lo:{sign}.{d}f}, {scale * hi:{sign}.{d}f}]"

    def pct(self):
        lo, hi = self.ci()
        return f"{100 * self.v:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"

    def pts(self): return self.s(1, "+", 100)


def ratio(num, den):
    return Est(float(num.sum() / den.sum()), (DRAWS @ num.double()) / (DRAWS @ den.double()))


def mean_of(x, mask, g):
    return ratio(torch.bincount(g[mask], weights=x[mask].double(), minlength=N),
                 torch.bincount(g[mask], minlength=N).double())


def per_book(b, x, y, mask):
    """sum of x over sum of y on the chosen steps of one book"""
    return ratio(torch.bincount(b.g[mask], weights=x[mask].double(), minlength=N),
                 torch.bincount(b.g[mask], weights=y[mask].double(), minlength=N))


def kitagawa(n0, d0, n1, d1):
    """Split a change in a rate into a different mix of classes and different rates within classes.
    n, d [seeds, classes]: events and places. Returns total, mix, rates."""
    def parts(f0, e0, f1, e1):
        r0, r1 = f0 / e0.clamp_min(1e-300), f1 / e1.clamp_min(1e-300)
        s0, s1 = e0 / e0.sum(-1, keepdim=True), e1 / e1.sum(-1, keepdim=True)
        return ((s1 - s0) * (r0 + r1) / 2).sum(-1), ((r1 - r0) * (s0 + s1) / 2).sum(-1)
    v = parts(*(x.double().sum(0) for x in (n0, d0, n1, d1)))
    b = parts(*(DRAWS @ x.double() for x in (n0, d0, n1, d1)))
    a, c = Est(float(v[0]), b[0]), Est(float(v[1]), b[1])
    return a + c, a, c


def four(on, off, c, pick, raw=False):
    """The four cells for character c over the prefixes chosen by pick(book)."""
    out = []
    for b in (on, off):
        for reader in ("on", "off"):
            out.append(mean_of(getattr(b, ("raw_" if raw else "") + reader)[:, CHARS.index(c)], pick(b), b.g))
    return out


def direct_share(A, B, C, D):
    return ((B - A) + (D - C)) / 2 / (D - A)


def label(x):
    return "DIRECT" if x >= 2 / 3 else "HISTORY" if x <= 1 / 3 else "BOTH"


def straddles(e, bar):
    lo, hi = e.ci()
    return " (the interval straddles the bar)" if lo < bar < hi else ""


# ---------- edited pages ----------
def edited(page, where, mark):
    """The page with `mark` after each 。 in `where`; line breaks and spaces already standing there are replaced."""
    out, i = [], 0
    while i < len(page):
        out.append(page[i])
        if i in where:
            out.append(mark)
            while page[i + 1] in (BREAK, SPACE):
                i += 1
        i += 1
    return out


def last_step(page):
    """Her odds of ~ and of a line break after the last character of a page, with and without the pointer."""
    x = torch.tensor([page])
    v, copy = split(x)
    c = copy[0, -1]
    on, off = odds(join(v, copy, x)[0, -1]), odds(v[0, -1])
    return [float(z) for z in (on[TILDE], off[TILDE], on[BREAK], off[BREAK], c.sum(), c[x[0] == TILDE].sum(),
                               c[x[0] == BREAK].sum())]


COLS = ("~ with", "~ without", "/ with", "/ without", "budget", "on ~", "on /")


def layout_table(nw):
    """E4, last table: what takes the place of ~ after a 。 in long stanzas, by the layout of the running stanza."""
    r = (nw.cur == STOP) & (nw.depth >= LONG[0]) & (nw.depth <= LONG[1]) & (nw.n_run > 0)
    lined = 2 * nw.n_run_sep >= nw.n_run
    kinds = (("in lines", r & lined), ("in words", r & ~lined))
    print("    effect of the pointer after a 。 in long stanzas, in points, by what followed the earlier 。 of the running stanza")
    print("    (in lines: a line break or a space at least half of the time; in words: less than that)")
    print("      page             n   ~                       line break and space     words                    other marks")
    hold = {}
    for name, z in kinds:
        e = lambda x, y: mean_of(x, z, nw.g) - mean_of(y, z, nw.g)
        a = e(nw.on[:, 0], nw.off[:, 0])
        b = e(nw.on[:, 4] + nw.on[:, 5], nw.off[:, 4] + nw.off[:, 5])
        c = e(nw.word_on, nw.word_off)
        hold[name] = nw.on[:, 0] - nw.off[:, 0]
        print(f"      {name:<10s} {int(z.sum()):7d}   {a.pts():<22s}  {b.pts():<22s}   {c.pts():<22s}   {100 * -(a + b + c).v:+.1f}")
    lost = (nw.off[:, 0] - nw.on[:, 0])
    part = ratio(torch.bincount(nw.g[r & lined], weights=lost[r & lined], minlength=N), torch.bincount(nw.g[r], weights=lost[r], minlength=N))
    print(f"    pages in lines hold {mean_of(lined.double(), r, nw.g).pct()} of these 。 and account for {part.s(2)} of everything ~ loses there")
    for name, z in kinds:
        z = z.reshape(-1, LEN)
        tot = [torch.zeros(V, dtype=F64), torch.zeros(V, dtype=F64)]
        for rows_ in z.any(1).nonzero()[:, 0].split(125):
            x = nw.ids[rows_, :LEN]
            v, copy = split(x)
            for k, q in enumerate((odds(join(v, copy, x)), odds(v))):
                tot[k] += q[z[rows_]].sum(0)
        a, b = (t / int(z.sum()) for t in tot)
        order = (a - b).argsort().tolist()
        word = lambda i: f"{show(m.vocab[i])} {100 * float(a[i] - b[i]):+.1f} ({100 * float(b[i]):.1f}% to {100 * float(a[i]):.1f}%)"
        print(f"      {name}, moved most, without to with: " + ", ".join(word(i) for i in order[::-1][:5]) + "; " + ", ".join(word(i) for i in order[:3]))


def only_layout():
    print()
    print("E4, LAST TABLE (analyze.py --layout, added after the run above; a full run prints it inside E4)")
    need(sha256() == SHA, "weights")
    nw = book(corpus("on", NEW, "new-"))
    print(f"    same {N} new poems; re-implemented forward against stock: max abs log-prob diff {nw.gap[0]:.3e} (limit 1e-6)")
    need(nw.gap[0] < 1e-6, "reader")
    layout_table(nw)
    print(f"    weights sha256 {'unchanged' if sha256() == SHA else 'CHANGED'}; runtime {time.time() - T0:.0f} s")
    print("DONE")


def main():
    hdr("D27 — pointer vs endings (run 20261224-wave4-D27): gates")
    start = sha256()
    print(f"1. weights sha256 {start}")
    need(start == SHA, "weights")

    P = {way: corpus(way) for way in WAYS}
    k = (10, 4) if SMOKE else (100, 20)
    for way in WAYS:
        n = k[0] if way in ("on", "off") else k[1]
        same = sum(slow(SEEDS[i], way) == P[way][i].tolist() for i in range(n))
        print(f"2. writer, {way}: {same} of {n} poems identical to the stock route")
        need(same == n, "writer")

    on, off = book(P["on"]), book(P["off"])
    print(f"3. re-implemented forward against stock, {N} poems written with the pointer and {N} without: "
          f"max abs log-prob diff {max(on.gap[0], off.gap[0]):.3e} (limit 1e-6)")
    print(f"   pointer off against stock with the copied part taken out, and against scores at -inf: "
          f"max abs diff in probability {max(on.gap[1], off.gap[1]):.1e} (limit 1e-9)")
    need(max(on.gap[0], off.gap[0]) < 1e-6 and max(on.gap[1], off.gap[1]) < 1e-9, "reader")

    g, worst, toggle = rng(1), 0.0, 0.0
    for b in (on, off):
        for i, t in zip(torch.randint(0, N, (100,), generator=g).tolist(), torch.randint(1, LEN, (100,), generator=g).tolist()):
            cut = b.ids[i:i + 1, :t + 1]
            row = i * LEN + t
            p = odds(m.forward(cut)[0, -1].exp())[CHARS]
            last_only = join(*split(cut, off=[t]), cut)[0, -1]
            everywhere = join(*split(cut, off=slice(None)), cut)[0, -1]
            worst = max(worst, float((p - b.on[row]).abs().max()),
                        float((odds(last_only)[CHARS] - b.off[row]).abs().max()))
            toggle = max(toggle, float((last_only - everywhere).abs().max()))
    print(f"4. 200 prefixes really cut and read alone, with and without the pointer: max abs diff {worst:.1e} (limit 1e-9)")
    print(f"   pointer off at the last position only against off everywhere: max abs diff {toggle:.1e}")
    need(worst < 1e-9 and toggle < 1e-12, "cut prefixes")

    print("5. anchors")
    old = {way: many(list(range(1, 501)), way) for way in ("on", "off")}
    want = {"on": "21.9 28.3 30.3 19.3 8.7", "off": "17.4 28.0 35.5 35.7 33.5"}
    for way in ("on", "off"):
        d, x = depth_of(old[way])[:, :LEN], old[way]
        got = []
        for lo, hi in BUCKETS:
            r = (x[:, :LEN] == STOP) & (d >= lo) & (d <= hi)
            got.append(100 * float((x[:, 1:][r] == TILDE).double().mean()))
        got = " ".join(f"{v:.1f}" for v in got)
        print(f"   D05, seeds 1..500, pointer {way}: % of 。 followed by ~ at 1-5, 6-10, 11-20, 21-40, 41-79: {got} (D05: {want[way]})")
        need(got == want[way], "D05 anchor")
        y = x[20:200]
        got = (f"{float((y[:, 1:] == TILDE).sum()) / 180:.3f} "
               f"{float(((y[:, :-1] == AI) & (y[:, 1:] == NI)).sum()) / 180:.3f}")
        ref = {"on": "3.778 1.483", "off": "4.239 1.911"}[way]
        print(f"   D06, seeds 21..200, pointer {way}: ~ and 愛你 per poem {got} (D06: {ref})")
        need(got == ref, "D06 anchor")
    b = book(old["on"][:24])
    r = (b.t >= 20) & (b.n_match > 0)
    got = f"{float(b.budget.mean()):.3f} {int(r.sum())} {float(b.top_match[r].double().mean()):.3f}"
    print(f"   D01 and D09, seeds 1..24: mean copy budget, steps with a match, match on top: {got} (D01, D09: 0.261 1032 0.808)")
    need(got == "0.261 1032 0.808", "D01/D09 anchor")

    at_stop = lambda b: b.cur == STOP
    for name, b, p in (("A, written and read with the pointer", on, on.on), ("D, written and read without", off, off.off)):
        r = at_stop(b)
        q, y = p[r, 0], (b.nxt[r] == TILDE).double()
        z = float((y - q).sum() / (q * (1 - q)).sum().sqrt())
        print(f"6. {name}: mean odds of ~ after a 。 {float(q.mean()):.4f}, observed {float(y.mean()):.4f} ({z:+.2f} standard errors)")
        need(abs(z) < 4, "odds do not match the text")
    print(f"7. raw effect on ~ = copy budget x (share of the copies on ~ minus the vocabulary's odds of ~), every step: "
          f"largest error {max(on.gap[2], off.gap[2]):.1e}")
    need(max(on.gap[2], off.gap[2]) < 1e-12, "identity")

    print(f"\ncorpus: {N} seeds ({SEEDS[0]}..{SEEDS[-1]}), {LEN} characters, temperature {TEMP}, written four ways")
    print(f"prefixes ending in 。: {int(at_stop(on).sum())} written with the pointer, {int(at_stop(off).sum())} without; "
          f"ending in 愛: {int((on.cur == AI).sum())} and {int((off.cur == AI).sum())}")

    # ------------------------------------------------------------------ H1
    hdr("H1. ENDINGS, FIXED PREFIX: chance of ~ right after a 。, by who wrote the page and who reads it")
    print("A = written with, read with; B = written with, read without; C = written without, read with; D = written without, read without")
    print("direct share = mean of (B - A) and (D - C), over D - A. 95% intervals, seeds resampled")
    inside = lambda lo, hi: lambda b: (b.cur == STOP) & (b.depth >= lo) & (b.depth <= hi)
    rows = {}
    for raw in (False, True):
        print(f"\n{'raw odds (temperature 1)' if raw else 'her odds (temperature 0.85)'}")
        print("  since last ~      n with  n without       A       B       C       D    D - A                    direct share")
        for name, pick in [("41-79", inside(*LONG))] + [(f"{lo}-{hi}", inside(lo, hi)) for lo, hi in BUCKETS[:4]] + [("all 。", at_stop)]:
            A, B, C, D = cells = four(on, off, TILDE, pick, raw)
            total, share = D - A, direct_share(*cells)
            rows[name, raw] = cells
            lo, hi = total.ci()
            print(f"  {name:<16s} {int(pick(on).sum()):7d} {int(pick(off).sum()):10d}   "
                  + " ".join(f"{100 * c.v:6.1f}%" for c in cells)
                  + f"   {total.pts():<22s}   " + ("-  (total not clear of 0)" if lo < 0 < hi else share.s(2) + "  " + label(share.v)))
    print("\nobserved: how often a ~ did follow")
    for name, pick in [("41-79", inside(*LONG)), ("all 。", at_stop)]:
        a, d = (mean_of((b.nxt == TILDE).double(), pick(b), b.g) for b in (on, off))
        print(f"  {name}: written with the pointer {a.pct()}, written without {d.pct()}")
    A, B, C, D = rows["41-79", False]
    share1 = direct_share(A, B, C, D)
    print("\nlong stanzas (41-79), piece by piece")
    for name, e in (("effect of the pointer on ~, page written with it (A - B)", A - B),
                    ("effect of the pointer on ~, page written without it (C - D)", C - D),
                    ("history, both read without the pointer (D - B)", D - B),
                    ("history, both read with the pointer (C - A)", C - A),
                    ("how much stronger the pointer's hold is on pages it wrote", (A - B) - (C - D))):
        print(f"  {name:<62s} {e.pts()} points")
    print(f"  direct share by the first route (B - A)/(D - A) {((B - A) / (D - A)).s(2)}, by the second (D - C)/(D - A) {((D - C) / (D - A)).s(2)}")
    print(f"  direct share {share1.s(2)} -> {label(share1.v)}{straddles(share1, 2 / 3)}")
    A, B, C, D = rows["all 。", False]
    print(f"all 。: effect of the pointer on ~ on her own pages {(A - B).pts()} points; direct share {direct_share(A, B, C, D).s(2)}")
    A, B, C, D = rows["41-79", False]
    H1 = (A - B).below() and label(share1.v) == "DIRECT"
    print(f"H1 passes: {H1}")

    # ------------------------------------------------------------------ H2
    hdr("H2. IS ~ BLOCKED? Steps after a 。 whose page offers both a ~ and a continuation as induction targets")
    r = at_stop(on) & (on.n_match_t > 0) & (on.n_match > on.n_match_t)
    got, exp = mean_of(on.w_match_t / on.w_match.clamp_min(1e-300), r, on.g), mean_of(on.table_t, r, on.g)
    count = mean_of(on.n_match_t / on.n_match.clamp_min(1), r, on.g)
    print(f"  n = {int(r.sum())}")
    print(f"  ~ among those targets, by number                                 {count.s()}")
    print(f"  share of the weight on ~ if only the distance table spoke        {exp.s()}")
    print(f"  share of the weight on ~ as it is                                {got.s()}")
    print(f"  as it is minus table only                                        {(got - exp).s(3, '+')}")
    H2 = not (got - exp).below()
    print(f"H2 passes (interval not below 0): {H2}")

    # ------------------------------------------------------------------ H3
    hdr("H3. IS IT INDUCTION?")
    x, picks, seen = on.ids.tolist(), {}, defaultdict(int)
    where_long = inside(*LONG)(on).reshape(N, LEN)
    g = rng(2)
    for i in range(N):
        ts = where_long[i].nonzero()[:, 0].tolist()
        if not ts:
            seen["no 。 in a long stanza"] += 1
            continue
        t = ts[int(torch.randint(len(ts), (1,), generator=g))]
        page = x[i][:t + 1]
        begin = max(j for j in range(t + 1) if page[j] == TILDE)
        stops = [j for j in range(begin + 1, t) if page[j] == STOP]
        nxt = [next(page[q] for q in range(j + 1, t + 1) if page[q] not in (BREAK, SPACE)) for j in stops]
        if not stops:
            seen["no earlier 。 in the stanza"] += 1
        elif STOP in nxt:
            seen["one of the 。 directly followed by another"] += 1
        else:
            picks[i] = (page, stops)
    print("Swap: one 。 per poem in a long stanza, page written with the pointer")
    print(f"  poems used {len(picks)}; left out: " + ", ".join(f"{k} {v}" for k, v in seen.items()))
    print(f"  earlier 。 in the running stanza: mean {sum(len(s) for _, s in picks.values()) / len(picks):.1f}")
    at = torch.tensor(list(picks))

    def swap_table(pages, names):
        """pages: name -> list of pages, one per poem in `who`. Prints and returns estimates."""
        out = {}
        print(f"  {'page':<44s}   {'~ with':>7s} {'without':>8s}   {'effect on ~ (points)':<22s}   {'/ with':>7s} {'without':>8s}   "
              f"{'effect on / (points)':<22s}   budget  of it on ~, on /")
        for name in names:
            who, ps = pages[name]
            z = torch.tensor([last_step(p) for p in ps], dtype=F64)
            one = torch.ones(len(who), dtype=torch.bool)
            e = {c: mean_of(z[:, k], one, who) for k, c in enumerate(COLS)}
            e["on ~ share"], e["on / share"] = (ratio(torch.bincount(who, weights=z[:, k], minlength=N),
                                                      torch.bincount(who, weights=z[:, 4], minlength=N)) for k in (5, 6))
            e["d~"], e["d/"] = e["~ with"] - e["~ without"], e["/ with"] - e["/ without"]
            out[name] = e
            print(f"  {name:<44s}   {100 * e['~ with'].v:6.1f}% {100 * e['~ without'].v:7.1f}%   {e['d~'].pts():<22s}   "
                  f"{100 * e['/ with'].v:6.1f}% {100 * e['/ without'].v:7.1f}%   {e['d/'].pts():<22s}   {e['budget'].v:.3f}   "
                  f"{100 * e['on ~ share'].v:.1f}%, {100 * e['on / share'].v:.1f}%")
        return out

    print("  (/ = line break)")
    names = ("as she wrote it", "a ~ after every earlier 。 of the stanza", "a / after every earlier 。 of the stanza",
             "a ~ after the latest earlier 。 only", "a / after the latest earlier 。 only")
    sw = swap_table({names[0]: (at, [p for p, _ in picks.values()]),
                     names[1]: (at, [edited(p, s, TILDE) for p, s in picks.values()]),
                     names[2]: (at, [edited(p, s, BREAK) for p, s in picks.values()]),
                     names[3]: (at, [edited(p, s[-1:], TILDE) for p, s in picks.values()]),
                     names[4]: (at, [edited(p, s[-1:], BREAK) for p, s in picks.values()])}, names)
    tp, bp = sw[names[1]], sw[names[2]]
    tests = (("effect on ~ above 0 on the ~ page", tp["d~"], tp["d~"].above()),
             ("effect on ~ below 0 on the line-break page", bp["d~"], bp["d~"].below()),
             ("effect on / above 0 on the line-break page", bp["d/"], bp["d/"].above()),
             ("effect on / larger on the line-break page than on the ~ page", bp["d/"] - tp["d/"], (bp["d/"] - tp["d/"]).above()))
    for name, e, ok in tests:
        print(f"    {name:<62s} {e.pts():<24s} {ok}")
    print(f"    effect on ~, ~ page minus line-break page: {(tp['d~'] - bp['d~']).pts()} points")
    SWAP = all(ok for *_, ok in tests)
    print(f"  swap passes: {SWAP}")

    print("\nDeletion: every 。 in a long stanza, pages written with the pointer. Which copies hold the ~ back?")
    r = inside(*LONG)(on)
    A, B = rows["41-79", False][:2]
    back = lambda name: (mean_of(getattr(on, name), r, on.g) - A) / (B - A)
    print(f"  her odds of ~: with the pointer {A.pct()}, without {B.pct()}; n = {int(r.sum())}")
    for name, what in (("no_cont", "continuations taken out"), ("no_heavy", "equally many others taken out, heaviest first"),
                       ("no_match", "all induction targets taken out, ~ among them"), ("no_tilde", "every ~ on the page taken out"),
                       ("only_cont", "only the continuations left in")):
        print(f"  {what:<50s} odds of ~ {mean_of(getattr(on, name), r, on.g).pct():<20s} share of the loss brought back {back(name).s(2)}")
    n_cont, places = (on.n_match - on.n_match_t).double(), on.t + 1
    w_cont = on.w_match - on.w_match_t
    per = lambda a, b, r: ratio(torch.bincount(on.g[r], weights=a[r].double(), minlength=N), torch.bincount(on.g[r], weights=b[r].double(), minlength=N))
    print(f"  continuations are {per(n_cont, places, r).pct()} of the page and hold {per(w_cont, on.budget, r).pct()} of the copy mass, "
          f"{per(w_cont, on.budget - on.on_tilde, r).pct()} of what is not on ~")
    dele, ctrl = back("no_cont"), back("no_heavy")
    DEL = dele.v >= 0.5 and (dele - ctrl).above()
    print(f"  continuations minus equally many others: {(dele - ctrl).s(2, '+')}")
    print(f"  deletion passes (at least 0.50, and more than the others): {DEL}{straddles(dele, 0.5)}")
    H3 = SWAP and DEL
    print(f"H3 passes: {H3}")

    # ------------------------------------------------------------------ H4
    hdr("H4. 愛你: same table, and the experiment on segmentation")
    early = lambda b: b.t <= LEN - 2
    after_ai = lambda b: (b.cur == AI) & (b.t >= 1)
    F1, F2 = four(on, off, AI, early), four(on, off, NI, after_ai)
    print("  factor                       A        B        C        D     ln D/A                    direct part (ln)")
    lnsum = [a.ln() + b.ln() for a, b in zip(F1, F2)]
    parts = {}
    for name, f in (("愛, per step", F1), ("你 after 愛", F2)):
        l = [c.ln() for c in f]
        parts[name] = ((l[1] - l[0]) + (l[3] - l[2])) / 2
        print(f"  {name:<22s}" + " ".join(f"{100 * c.v:7.2f}%" for c in f) + f"   {(l[3] - l[0]).s(3, '+'):<24s}  {parts[name].s(3, '+')}")
    share4 = direct_share(*lnsum)
    total4 = lnsum[3] - lnsum[0]
    print(f"  愛你 (both factors): ln D/A {total4.s(3, '+')}, that is x{math.exp(total4.v):.3f}")
    print(f"  direct part {(parts['愛, per step'] + parts['你 after 愛']).s(3, '+')}, of it 愛 {parts['愛, per step'].v:+.3f} and 你 after 愛 {parts['你 after 愛'].v:+.3f}")
    print(f"  first route (her own pages) {((lnsum[1] - lnsum[0]) / total4).s(2)}, second route {((lnsum[3] - lnsum[2]) / total4).s(2)}")
    print(f"  direct share {share4.s(2)} -> {label(share4.v)}{straddles(share4, 2 / 3)}")

    pair = {way: (P[way][:, :-1] == AI) & (P[way][:, 1:] == NI) for way in WAYS}
    count = {way: pair[way].sum(1).double() for way in WAYS}
    tildes = {way: (P[way][:, 1:] == TILDE).sum(1).double() for way in WAYS}
    ones = torch.ones(N, dtype=F64)
    y = {way: ratio(count[way], ones * LEN / 1000) for way in WAYS}
    z = {way: ratio(tildes[way], ones) for way in WAYS}
    print("\n  the 2 x 2 experiment      ~ decided   the rest     愛你 per 1000 characters     ~ per poem")
    for way, a, b in (("on", "with", "with"), ("free", "without", "with"), ("held", "with", "without"), ("off", "without", "without")):
        print(f"    {way:<20s}    {a:<10s}  {b:<10s}  {y[way].s(2):<26s}  {z[way].s(2)}")
    eff = {}
    for what, u in (("愛你 per 1000", y), ("~ per poem", z)):
        total = u["off"] - u["on"]
        t_switch = ((u["free"] - u["on"]) + (u["off"] - u["held"])) / 2
        r_switch = ((u["held"] - u["on"]) + (u["off"] - u["free"])) / 2
        eff[what] = (total, t_switch, r_switch)
        print(f"  {what}: off minus on {total.s(2, '+')}; from the ~ switch {t_switch.s(2, '+')}, share {(t_switch / total).s(2)}; "
              f"from the rest {r_switch.s(2, '+')}, share {(r_switch / total).s(2)}")
        print(f"      ~ switch alone (free minus on) {(u['free'] - u['on']).s(2, '+')}; the rest alone (held minus on) {(u['held'] - u['on']).s(2, '+')}")
    seg = eff["愛你 per 1000"][1] / eff["愛你 per 1000"][0]
    print(f"  segmentation share of the 愛你 rise {seg.s(2)} (bar: at most 1/3){straddles(seg, 1 / 3)}")
    SAME4, SEG4 = label(share4.v) == "DIRECT", seg.v <= 1 / 3
    H4 = SAME4 and SEG4
    print(f"  same table DIRECT: {SAME4}; segmentation at most 1/3: {SEG4}")
    print(f"H4 passes: {H4}")

    # ------------------------------------------------------------------ verdict
    hdr("VERDICT (rules from PREREG.md)")
    effect = rows["41-79", False][0] - rows["41-79", False][1]
    print(f"  effect of the pointer on ~ after a 。 in long stanzas {effect.pts()} points")
    print(f"  H1 endings are direct competition: {H1} (share {share1.v:.2f}, {label(share1.v)})")
    print(f"  H2 ~ is not blocked: {H2}")
    print(f"  H3 induction holds it back: {H3} (swap {SWAP}, deletion {DEL})")
    print(f"  H4 愛你 rises directly, not through segmentation: {H4} (share {share4.v:.2f}, {label(share4.v)}; segmentation {seg.v:.2f})")
    if not effect.above() and not effect.below():
        verdict = "NO STRUCTURE"
    elif label(share1.v) == "HISTORY" or effect.above() or not (H2 or H3):
        verdict = "REFUTED"
    elif H1 and H2 and H3 and H4:
        verdict = "SUPPORTED"
    else:
        verdict = "PARTIALLY SUPPORTED"
    print(f"  verdict: {verdict}")

    # ------------------------------------------------------------------ secondary
    hdr("S2. WHAT THE POINTER DOES TO FOUR CHARACTERS, by the last character of the prefix (pages written with it)")
    mark = torch.zeros(V, dtype=torch.bool)
    mark[MARKS] = True
    kinds = (("after a 。", lambda b: b.cur == STOP), ("after 愛", lambda b: b.cur == AI),
             ("after any other word", lambda b: ~mark[b.cur] & (b.cur != AI)), ("all prefixes", lambda b: b.cur >= 0))
    print("  odds with the pointer / without it, and the effect in points")
    for name, pick in kinds:
        r = pick(on)
        print(f"  {name} (n = {int(r.sum())})")
        for c in CHARS[:4]:
            k = CHARS.index(c)
            a, b = mean_of(on.on[:, k], r, on.g), mean_of(on.off[:, k], r, on.g)
            print(f"      {m.vocab[c]}   {100 * a.v:5.2f}% / {100 * b.v:5.2f}%   {(a - b).s(2, '+', 100)}")
    for c, name in ((STOP, "。"), (AI, "愛")):
        n = int((on.cur == c).sum())
        a, b = on.moved[c][0] / n, on.moved[c][1] / n
        order = (a - b).argsort().tolist()
        word = lambda i: f"{show(m.vocab[i])} {100 * float(a[i] - b[i]):+.2f} ({100 * float(b[i]):.1f}% to {100 * float(a[i]):.1f}%)"
        print(f"  moved most after {name}, in points (without to with):")
        print("      up:   " + ", ".join(word(i) for i in order[::-1][:7]))
        print("      down: " + ", ".join(word(i) for i in order[:7]))

    print("  the most extreme prefixes, one per poem at most (/ = line break, ␣ = space)")
    for c, k, name in ((STOP, 0, "~ after a 。"), (AI, 2, "你 after 愛")):
        d = (on.on[:, k] - on.off[:, k]).masked_fill(on.cur != c, 0.0)
        for down in (True, False):
            used = set()
            for q in d.argsort(descending=not down).tolist():
                i, t = q // LEN, q % LEN
                if i in used:
                    continue
                used.add(i)
                page = on.ids[i:i + 1, :t + 1]
                copy = split(page)[1][0, -1]
                best = copy.argsort(descending=True)[:3].tolist()
                text = show(m.decode(page[0, max(0, t - 27):].tolist())).replace("⏎", "/")
                print(f"      {name}, seed {SEEDS[i]} t={t}: …{text} -> {100 * float(on.on[q, k]):.1f}% with, {100 * float(on.off[q, k]):.1f}% without; "
                      f"budget {float(copy.sum()):.2f}, holds " + ", ".join(
                          f"{show(m.vocab[int(page[0, j])]).replace('⏎', '/')} (k={t - j}, {float(copy[j]):.2f})" for j in best))
                if len(used) == 3:
                    break

    hdr("S3. ELIGIBILITY: how much of the copying lands on a ~ (raw, pages written with the pointer)")
    for name, pick in (("all steps", lambda b: b.cur >= 0), ("after a 。", at_stop), ("after anything else", lambda b: b.cur != STOP)):
        r = pick(on)
        print(f"  {name:<20s} copy mass on ~ {per(on.on_tilde, on.budget, r).pct():<20s} ~ on the page {mean_of(on.page_t, r, on.g).pct():<20s} "
              f"top target a ~ {mean_of((on.top == TILDE).double(), r, on.g).pct():<20s} share of the odds of ~ that is copied {per(on.on_tilde, on.raw_on[:, 0], r).pct()}")

    hdr("S4. THE 91.3%: after a 。, how often is ~ what followed an earlier 。, next to how often she closes")
    for who, b in (("written with the pointer", on), ("written without it", off)):
        print(f"  {who}; targets counted on steps with an earlier 。")
        print("    since last ~        n   she closes   odds without   latest target ~   all targets ~   top target ~   copy mass on ~   budget")
        for name, pick in [(f"{lo}-{hi}", inside(lo, hi)) for lo, hi in BUCKETS] + [("all 。", at_stop)]:
            r = pick(b)
            e = r & (b.n_match > 0)
            f = lambda x, q: 100 * float(x[q].double().mean())
            print(f"    {name:<12s} {int(r.sum()):8d}   {f(b.nxt == TILDE, r):9.1f}%   {f(b.off[:, 0], r):11.1f}%   {f(b.last == TILDE, e):14.1f}%   "
                  f"{f(b.n_match_t / b.n_match.clamp_min(1), e):12.1f}%   {f(b.top == TILDE, e):11.1f}%   "
                  f"{100 * float(b.on_tilde[r].sum() / b.budget[r].sum()):13.1f}%   {float(b.budget[r].mean()):.3f}")
    e_all, e_long = at_stop(on) & (on.n_match > 0), inside(*LONG)(on) & (on.n_match > 0)
    cont = 1 - on.n_match_t / on.n_match.clamp_min(1)
    print(f"  continuations among the induction targets after a 。: over all 。 {mean_of(cont, e_all, on.g).pct()}, in long stanzas {mean_of(cont, e_long, on.g).pct()}")
    go = lambda pick: mean_of((on.nxt != TILDE).double(), pick(on), on.g).pct()
    print(f"  she goes on after a 。: over all 。 {go(at_stop)}, in long stanzas {go(inside(*LONG))}")

    print("\n  the arithmetic, raw: effect = budget x (share of the copies on ~ minus the vocabulary's own odds of ~)")
    print("    since last ~   budget   copies on ~   vocabulary's ~   effect (points)")
    for name, pick in [(f"{lo}-{hi}", inside(lo, hi)) for lo, hi in BUCKETS] + [("all 。", at_stop)]:
        r = pick(on)
        a, b = (mean_of(x[:, 0], r, on.g) for x in (on.raw_on, on.raw_off))
        print(f"    {name:<12s}   {mean_of(on.budget, r, on.g).v:.3f}   {100 * per(on.on_tilde, on.budget, r).v:9.1f}%   {100 * b.v:12.1f}%   {(a - b).pts()}")

    hdr("S5. DOSE: the pointer's effect on ~ by how many of the earlier 。 on the page were followed by ~")
    f = on.n_match_t / on.n_match.clamp_min(1)
    for scope, within in (("all depths", at_stop(on)), ("depth 6-20", inside(6, 20)(on))):
        print(f"  {scope}")
        for name, q in (("none of them", f == 0), ("up to a quarter", (f > 0) & (f <= 0.25)), ("a quarter to a half", (f > 0.25) & (f <= 0.5)),
                        ("more than half", f > 0.5)):
            r = within & (on.n_match > 0) & q
            a, b = mean_of(on.on[:, 0], r, on.g), mean_of(on.off[:, 0], r, on.g)
            print(f"    {name:<22s} n = {int(r.sum()):6d}   {100 * a.v:5.1f}% with, {100 * b.v:5.1f}% without, effect {(a - b).pts()} points")

    hdr("S6. 愛你 BY RATE: per 1000 characters, per stanza, by distance from the last ~")
    where = ((1, 2), (3, 5), (6, 10), (11, 20), (21, 40), (41, 80))
    slots, hits = {}, {}
    for way in WAYS:
        d = depth_of(P[way])
        dist = d[:, :LEN] + 1                                    # of the place being written, position 1..80
        start = torch.zeros(N, LEN, dtype=torch.bool)
        start[:, :LEN - 1] = pair[way][:, 1:]                    # a 愛你 whose 愛 stands at position p = 1..79
        slots[way] = torch.stack([((dist >= lo) & (dist <= hi)).sum(1) for lo, hi in where], 1).double()
        hits[way] = torch.stack([(start & (dist >= lo) & (dist <= hi)).sum(1) for lo, hi in where], 1).double()
        need(torch.equal(hits[way].sum(1), count[way]), "愛你 counts by distance do not add up")
    print("  way    per poem                per 1000                  per stanza (opening one included)   per closed stanza, inside those")
    for way in WAYS:
        last_t = (torch.arange(LEN + 1) * (P[way] == TILDE)).max(1).values
        closed = (pair[way] & (torch.arange(LEN) < last_t[:, None])).sum(1).double()
        print(f"  {way:<5s}  {ratio(count[way], ones).s(3):<22s}  {y[way].s(2):<24s}  {ratio(count[way], tildes[way] + 1).s(3):<34s}  {ratio(closed, tildes[way]).s(3)}")
    print(f"  off over on: per 1000 characters x{(y['off'] / y['on']).s(3)}, per stanza x{(ratio(count['off'], tildes['off'] + 1) / ratio(count['on'], tildes['on'] + 1)).s(3)}")
    print("  by distance of the 愛 from the last ~: share of all characters written there, 愛你 per 1000 of them")
    print("    distance     " + "   ".join(f"{way:>14s}" for way in WAYS) + "    off minus on, per 1000")
    for k, (lo, hi) in enumerate(where):
        r = {way: ratio(hits[way][:, k], slots[way][:, k] / 1000) for way in WAYS}
        print(f"    {f'{lo}-{hi}':<12s} " + "   ".join(f"{100 * float(slots[way][:, k].sum() / slots[way].sum()):5.1f}% {r[way].v:7.2f}" for way in WAYS)
              + f"    {(r['off'] - r['on']).s(2, '+')}")
    total, a, b = kitagawa(hits["on"], slots["on"], hits["off"], slots["off"])
    print(f"  off minus on {(total * 1000).s(2, '+')} per 1000 = different mix of distances {(a * 1000).s(2, '+')} + different rate at the same distance {(b * 1000).s(2, '+')}; "
          f"share of the mix {(a / total).s(2)}")
    print("  same text (pages written with the pointer), her odds of 愛 with / without it, by distance")
    dist = on.depth + 1
    for lo, hi in where:
        r = (dist >= lo) & (dist <= hi)
        a, b = mean_of(on.on[:, 3], r, on.g), mean_of(on.off[:, 3], r, on.g)
        print(f"    {f'{lo}-{hi}':<8s} {100 * a.v:.2f}% / {100 * b.v:.2f}%, effect {(a - b).s(2, '+', 100)} points")

    hdr("S7. 你 AFTER 愛, by what followed the previous 愛 on the page (written with the pointer)")
    for name, q in (("你", on.last == NI), ("something else", (on.last != NI) & (on.last >= 0)), ("no earlier 愛", on.last < 0), ("all", on.last >= -1)):
        r = (on.cur == AI) & q
        a, b = mean_of(on.on[:, 2], r, on.g), mean_of(on.off[:, 2], r, on.g)
        print(f"  {name:<16s} n = {int(r.sum()):6d}   {100 * a.v:5.1f}% with, {100 * b.v:5.1f}% without, effect {(a - b).pts()} points, budget {mean_of(on.budget, r, on.g).v:.3f}")

    hdr("S8. THE OTHER DIRECTION: do more 愛你 make more endings?")
    num, den = {}, {}
    for way, b, k in (("on", on, "on"), ("off", off, "off")):
        x = b.ids
        love = torch.zeros(N, LEN, dtype=torch.bool)
        love[:, 2:] = (x[:, :LEN - 2] == AI) & (x[:, 1:LEN - 1] == NI) & (x[:, 2:LEN] == STOP)
        love, r = love.flatten(), at_stop(b)
        p = getattr(b, k)[:, 0]
        num[way] = torch.stack([torch.bincount(b.g[q], weights=p[q], minlength=N) for q in (r & love, r & ~love)], 1)
        den[way] = torch.stack([torch.bincount(b.g[q], minlength=N) for q in (r & love, r & ~love)], 1).double()
        print(f"  written and read {'with' if way == 'on' else 'without'}: 愛你。 is {ratio(den[way][:, 0], den[way].sum(1)).pct()} of all 。; "
              f"~ follows it {ratio(num[way][:, 0], den[way][:, 0]).pct()}, any other 。 {ratio(num[way][:, 1], den[way][:, 1]).pct()}")
    total, a, b = kitagawa(num["on"], den["on"], num["off"], den["off"])
    print(f"  closing after a 。, without minus with: {total.pts()} points, of it from a larger share of 愛你。 {a.pts()}, share {(a / total).s(2)}")

    hdr("S10. THE REVERSE SWAP: 。 early in a stanza (1-10), at least two earlier 。~ on the page; every such ~ turned into a line break")
    early10 = inside(1, 10)(on).reshape(N, LEN)
    g, who, asis, turned = rng(3), [], [], []
    for i in range(N):
        row = on.ids[i].tolist()
        ts = [t for t in early10[i].nonzero()[:, 0].tolist()
              if sum(row[j] == STOP and row[j + 1] == TILDE for j in range(t)) >= 2]
        if ts:
            page = row[:ts[int(torch.randint(len(ts), (1,), generator=g))] + 1]
            who.append(i)
            asis.append(page)
            turned.append([BREAK if c == TILDE and j and page[j - 1] == STOP else c for j, c in enumerate(page)])
    who = torch.tensor(who)
    print(f"  poems used {len(who)}")
    rv = swap_table({"as she wrote it": (who, asis), "every 。~ turned into 。/": (who, turned)}, ("as she wrote it", "every 。~ turned into 。/"))
    d = rv["as she wrote it"]["d~"] - rv["every 。~ turned into 。/"]["d~"]
    print(f"  effect on ~, as written minus turned: {d.pts()} points")


    # ------------------------------------------------------------------ exploratory
    hdr("EXPLORATORY — added after the first full run (PREREG.md, Deviations); no effect on the verdict")
    print("E1. the total split without averaging the two routes")
    print("    D - C: the pointer's hold on a page it did not write; extra: how much stronger the hold is on pages it wrote;")
    print("    D - B: what the page does with the pointer out of the picture. The three add up to D - A")
    for name in ("41-79", "1-5", "6-10", "11-20", "21-40", "all 。"):
        A, B, C, D = rows[name, False]
        total, a, b, c = D - A, D - C, (B - A) - (D - C), D - B
        print(f"    {name:<7s} D - A {total.pts():<22s} = D - C {a.pts():<22s} + extra {b.pts():<22s} + D - B {c.pts()}")
        if name in ("41-79", "all 。"):
            print(f"            as shares of D - A: {(a / total).s(2)}, {(b / total).s(2)}, {(c / total).s(2)}")
    A, B, C, D = lnsum
    a, b, c = D - C, (B - A) - (D - C), D - B
    print(f"    愛你, ln: D - A {total4.s(3, '+')} = D - C {a.s(3, '+')} + extra {b.s(3, '+')} + D - B {c.s(3, '+')}")
    print(f"            as shares of D - A: {(a / total4).s(2)}, {(b / total4).s(2)}, {(c / total4).s(2)}")

    print("\nE2. why is the hold stronger on pages the pointer wrote? Long stanzas, after a 。, on all four kinds of page")
    books = {"on": on, "free": book(P["free"]), "held": book(P["held"]), "off": off}
    print(f"    re-implemented forward against stock on the two mixed kinds: max abs log-prob diff "
          f"{max(books[w].gap[0] for w in ('free', 'held')):.3e} (limit 1e-6)")
    need(max(books[w].gap[0] for w in ("free", "held")) < 1e-6, "reader, mixed pages")
    pick, hold = inside(*LONG), {}
    print("    pages   text written   ~ decided       n    ~ with   without   effect on ~ (points)    budget   continuations   of them line break or space")
    for way, a, b in (("on", "with", "with"), ("free", "with", "without"), ("held", "without", "with"), ("off", "without", "without")):
        bk = books[way]
        r = pick(bk)
        x, y0 = mean_of(bk.on[:, 0], r, bk.g), mean_of(bk.off[:, 0], r, bk.g)
        hold[way] = x - y0
        n_sep = ratio(torch.bincount(bk.g[r], weights=bk.n_run_sep[r].double(), minlength=N), torch.bincount(bk.g[r], weights=bk.n_run[r].double(), minlength=N))
        print(f"    {way:<6s}  {a:<12s}   {b:<10s}  {int(r.sum()):6d}   {100 * x.v:5.1f}%    {100 * y0.v:5.1f}%   {hold[way].pts():<22s}   {mean_of(bk.budget, r, bk.g).v:.3f}   "
              f"{100 * float((bk.w_match[r] - bk.w_match_t[r]).sum() / bk.budget[r].sum()):12.1f}%   {n_sep.pct()}")
    text_ = ((hold["on"] - hold["held"]) + (hold["free"] - hold["off"])) / 2
    alive = ((hold["on"] - hold["free"]) + (hold["held"] - hold["off"])) / 2
    gap = hold["on"] - hold["off"]
    print(f"    on minus off {gap.pts()} points: from what the pointer writes {text_.pts()}, share {(text_ / gap).s(2)}; "
          f"from which stanzas live that long {alive.pts()}, share {(alive / gap).s(2)}")

    print("\nE3. the four ways as writers")
    print("    way     long stanzas: ~ follows a 。      all 。                 first stanza closed within 20, within 40, ever     distinct bigrams")
    for way in WAYS:
        x = P[way]
        d = depth_of(x)[:, :LEN]
        r = x[:, :LEN] == STOP
        shut = r & (x[:, 1:] == TILDE)
        lg = (d >= LONG[0]) & (d <= LONG[1])
        written = x[:, 1:] == TILDE
        length = torch.where(written.any(1), written.double().argmax(1), 999)
        big = torch.tensor([len(set(zip(row, row[1:]))) / LEN for row in x.tolist()], dtype=F64)
        print(f"    {way:<5s}   {ratio((shut & lg).sum(1), (r & lg).sum(1)).pct():<30s}  {ratio(shut.sum(1), r.sum(1)).pct():<20s}   "
              + ", ".join(f"{100 * float((length <= top).double().mean()):.1f}%" for top in (20, 40, 79)) + f"{'':24s}  {ratio(big, ones).s(3)}")

    print(f"\nE4. what does she write instead? {N} new poems written with the pointer, seeds {NEW[0]}..{NEW[-1]}")
    nw = book(corpus("on", NEW, "new-"))
    print(f"    re-implemented forward against stock: max abs log-prob diff {nw.gap[0]:.3e} (limit 1e-6)")
    need(nw.gap[0] < 1e-6, "reader, new poems")
    for name, pk in (("long stanzas", pick), ("all 。", at_stop)):
        r = pk(nw)
        a, b = mean_of(nw.on[:, 0], r, nw.g), mean_of(nw.off[:, 0], r, nw.g)
        print(f"    {name}: ~ follows {mean_of((nw.nxt == TILDE).double(), r, nw.g).pct()}; odds {100 * a.v:.1f}% with the pointer, {100 * b.v:.1f}% without, effect {(a - b).pts()} points (n = {int(r.sum())})")
    r = pick(nw)
    print("    after a 。 in long stanzas          with   without   effect (points)")
    effect_, base = {}, mean_of(nw.on[:, 0], r, nw.g) - mean_of(nw.off[:, 0], r, nw.g)
    got = {"~": (nw.on[:, 0], nw.off[:, 0]), "line break": (nw.on[:, 4], nw.off[:, 4]), "space": (nw.on[:, 5], nw.off[:, 5]),
           "words": (nw.word_on, nw.word_off)}
    got["other marks"] = tuple(1 - sum(got[k][j] for k in got) for j in (0, 1))
    for name, (x, y0) in got.items():
        a, b = mean_of(x, r, nw.g), mean_of(y0, r, nw.g)
        effect_[name] = a - b
        print(f"      {name:<28s} {100 * a.v:7.1f}%   {100 * b.v:6.1f}%   {(a - b).pts()}")
    print(f"    line break and space together get {((effect_['line break'] + effect_['space']) / base * -1).s(2)} of what ~ loses")
    cont_ = nw.w_match - nw.w_match_t
    print(f"    copy mass there: continuations {per_book(nw, cont_, nw.budget, r).pct()}, of them line breaks and spaces {per_book(nw, nw.w_cont_sep, cont_, r).pct()}")
    print("    by layout: were at least half of the earlier 。 of the running stanza followed by a line break or space?")
    print("      layout            n    ~ with   without   effect on ~ (points)    budget   copies on ~")
    half = (2 * nw.n_run_sep >= nw.n_run)
    for name, q in (("yes", half), ("no, by words", ~half), ("not once", nw.n_run_sep == 0)):
        z = r & (nw.n_run > 0) & q
        a, b = mean_of(nw.on[:, 0], z, nw.g), mean_of(nw.off[:, 0], z, nw.g)
        print(f"      {name:<12s} {int(z.sum()):6d}   {100 * a.v:5.1f}%    {100 * b.v:5.1f}%   {(a - b).pts():<22s}   {mean_of(nw.budget, z, nw.g).v:.3f}   {100 * per_book(nw, nw.on_tilde, nw.budget, z).v:9.1f}%")
    print("    share of 。 standing on such a page, by depth, pages written with the pointer (new) and without it")
    for lo, hi in BUCKETS:
        cells_ = []
        for b in (nw, off):
            z = inside(lo, hi)(b) & (b.n_run > 0)
            cells_.append(mean_of((2 * b.n_run_sep >= b.n_run).double(), z, b.g).pct())
        print(f"      {f'{lo}-{hi}':<7s} {cells_[0]:<22s} {cells_[1]}")
    layout_table(nw)

    print()
    end = sha256()
    print(f"weights sha256 at the end: {'unchanged' if end == SHA else 'CHANGED'}")
    need(end == SHA, "weights changed")
    print(f"runtime {time.time() - T0:.0f} s, peak memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB")
    print("DONE")


if __name__ == "__main__":
    try:
        only_layout() if "--layout" in sys.argv else main()
    except Exception:
        traceback.print_exc(file=sys.stdout)  # stderr is discarded by the lane's run command
        sys.exit(1)
