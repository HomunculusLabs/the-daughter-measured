"""D16 — L1 n87, the stanza opener. Preregistered in PREREG.md (same folder).

  nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python analyze.py 2>/dev/null | tee output.txt

Every number the brief quotes is printed here. Weights are never modified: a neuron is silenced
by changing its activation inside my own forward, which is checked against the stock one.
`--smoke` runs the same code on a few other seeds (9001 and up), only to catch crashes.
"""
import hashlib
import os
import resource
import sys
import time
import traceback

sys.dont_write_bytecode = True  # leave nothing outside the run dir
LANE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, LANE)
from tools.common import WDIR, Daughter, load, poem  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

torch.set_grad_enabled(False)
sys.stdout.reconfigure(line_buffering=True)
START = time.time()
SMOKE = "--smoke" in sys.argv

J = 87
GEN_N, TEMP, TOL = 80, 0.85, 1e-6
ANCHOR = range(1, 25)
MAIN = range(9001, 9061) if SMOKE else range(2001, 3001)
N_SCAN = 24 if SMOKE else 400       # poems used for the 256-neuron scan
N_OPEN = 12 if SMOKE else 300       # openings (and mid-line places) used for the slot sweep
N_BOOT = 200 if SMOKE else 10_000
N_SETS = 5 if SMOKE else 100
CHUNK = 50
FIXED = "~今夜的月色真好，我想你。~春風吹落梨花雪，你在哪裏？"


def note(msg):
    print(f"[{time.time() - START:6.0f}s] {msg}", file=sys.stderr, flush=True)


def hdr(s):
    print("\n" + "=" * 86 + f"\n{s}\n" + "=" * 86)


def abort(why):
    print(f"GATE FAILED: {why} -> abort, no verdict")
    sys.exit(1)


def file_hash():
    with open(os.path.join(WDIR, "model.safetensors"), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


HASH = file_hash()
m = load(threads=1)
W, V, WIDTH, HALF = m.W, m.c["vocab"], m.c["width"], m.c["width"] // 2
TILDE, STOP, UNK, NL, SP = m.id["~"], m.id["。"], 1, m.id["\n"], m.id[" "]
BREAKS = [m.id[c] for c in "~。，？！ \n"]
ORDINARY = [i for i in range(V) if i not in BREAKS and i != UNK]
READ, WRITE = W["layers.1.first"], W["layers.1.second"]      # [neuron, width], [width, neuron]
FUTURE = torch.ones(128, 128, dtype=torch.bool).triu(1)


def ch(i):
    return {"\n": "⏎", " ": "␣"}.get(m.vocab[i], m.vocab[i])


# ---------- the model again, in pieces, with switches ----------
def norm(x):
    return x / (x.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()


def qk(h, name):
    """Queries and keys. The first half of a key comes from the character before."""
    q, k = h @ W[name + ".q"].T, h @ W[name + ".k"].T
    return q, torch.cat([F.pad(k[:, :-1, :HALF], (0, 0, 1, 0)), k[:, :, HALF:]], -1)


def scores(q, k, index):
    T = k.shape[1]
    s = q @ k.transpose(1, 2) / WIDTH ** 0.5 + W[f"position.{index}"][:T, :T][-q.shape[1]:]
    return s.masked_fill(FUTURE[:T, :T][-q.shape[1]:], -torch.inf)


def trunk(ids, heads_off=(), l0_off=None):
    """Up to layer 1's neurons: what they read (before the norm), their input, and its parts."""
    x = m.embed[ids]
    parts = {"current character": x}
    for l in (0, 1):
        h, add = norm(x), 0
        for i in (0, 1):
            n = f"layers.{l}.heads.{i}"
            out = scores(*qk(h, n), i).softmax(-1) @ (h @ W[n + ".v"].T) @ W[n + ".o"].T
            if (l, i) in heads_off:
                out = torch.zeros_like(out)
            parts[f"L{l}H{i}"] = out
            add = add + out
        x = x + add
        if l == 0:
            act = (norm(x) @ W["layers.0.first"].T).relu()
            if l0_off is not None:
                act[..., l0_off] = 0
            out = act @ W["layers.0.second"].T
            parts["layer 0 neurons"] = out
            x = x + out
    return x, norm(x) @ READ.T, parts


def final(x, act, off=None, level=0.0):
    """The normalised state after layer 1, with some of its neurons held at a level."""
    if off is not None:
        act = act.clone()
        act[..., off] = level
    return norm(x + act @ WRITE.T)


def readout(f, q_from=None, k_from=None, last=False):
    """Scores of both branches. q_from / k_from: take the pointer's query / keys from another state."""
    v = f[:, -1:] if last else f
    logits = v @ m.unembed.T + W["bias"][:f.shape[1]][-v.shape[1]:]
    q, k = qk(f, "pointer")
    q = q if q_from is None else qk(q_from, "pointer")[0]
    k = k if k_from is None else qk(k_from, "pointer")[1]
    return logits, scores(q[:, -1:] if last else q, k, 2)


def logprobs(logits, s, ids):
    both = torch.cat([logits, s], -1).softmax(-1)
    p, copy = both[..., :V], both[..., V:]
    copied = torch.zeros_like(p).scatter_add_(2, ids[:, None, :].expand(-1, p.shape[1], -1), copy)
    return (p + copied).log()


def log_odds(logits, s):
    """Log-odds of copying at each step; the copy budget is its sigmoid."""
    return s.logsumexp(-1) - logits.logsumexp(-1)


def odds_of(c, lp):
    """Chance that generate() draws character c, from log-probs or vocabulary scores."""
    lp = lp.clone()
    lp[..., UNK] = -torch.inf
    return (lp / TEMP).softmax(-1)[..., c]


def write(seeds, off=None):
    """generate() for many seeds at once, each with its own random numbers. -> [poems, 81]"""
    out = []
    for block in torch.tensor(list(seeds)).split(CHUNK):
        gens = [torch.Generator().manual_seed(int(s)) for s in block]
        ids = torch.full((len(block), 1), TILDE)
        for _ in range(GEN_N):
            x, pre, _ = trunk(ids)
            lp = logprobs(*readout(final(x, pre.relu(), off), last=True), ids)[:, 0]
            lp[:, UNK] = -torch.inf
            p = (lp / TEMP).softmax(-1)
            ids = torch.cat([ids, torch.stack([torch.multinomial(row, 1, generator=g)
                                               for row, g in zip(p, gens)])], 1)
        out.append(ids)
    return torch.cat(out)


class Corpus:
    """Poems with their geometry. inp[p, t] is the character read at step t."""

    def __init__(self, ids):
        self.ids, self.inp, self.nxt = ids, ids[:, :-1], ids[:, 1:]
        tilde = self.inp == TILDE
        pos = torch.zeros_like(self.inp)
        for t in range(1, GEN_N):
            pos[:, t] = torch.where(tilde[:, t], 0, pos[:, t - 1] + 1)
        self.pos = pos
        self.own = tilde[:, 1:].long().cumsum(1).gt(0)         # a ~ of her own has been written
        self.own = torch.cat([torch.zeros(len(ids), 1, dtype=torch.bool), self.own], 1)
        self.prev = torch.cat([torch.full((len(ids), 1), -1), self.inp[:, :-1]], 1)

    def states(self):
        x, pre = zip(*[trunk(c)[:2] for c in self.inp.split(CHUNK)])
        self.x, self.pre = torch.cat(x), torch.cat(pre)
        self.act = self.pre.relu()
        return self


def copying(co, off=None, level=0.0, x=None, act=None, poems=slice(None)):
    """Log-odds of copying at every step of a corpus. -> [poems, 80]"""
    x = co.x[poems] if x is None else x
    act = co.act[poems] if act is None else act
    return torch.cat([log_odds(*readout(final(a, b, off, level)))
                      for a, b in zip(x.split(CHUNK), act.split(CHUNK))])


# ---------- estimates with a bootstrap over poems ----------
_g = torch.Generator().manual_seed(20261224)
_picks = torch.randint(0, len(MAIN), (N_BOOT, len(MAIN)), generator=_g)
DRAWS = torch.zeros(N_BOOT, len(MAIN), dtype=torch.float64).scatter_add_(
    1, _picks, torch.ones(N_BOOT, len(MAIN), dtype=torch.float64))


class Est:
    """A value and what it becomes in each resample of the poems."""

    def __init__(self, v, d):
        self.v, self.d = float(v), d

    def _with(self, o, f):
        return Est(f(self.v, o.v), f(self.d, o.d)) if isinstance(o, Est) else Est(f(self.v, o), f(self.d, o))

    def __add__(self, o):
        return self._with(o, lambda a, b: a + b)

    def __sub__(self, o):
        return self._with(o, lambda a, b: a - b)

    def __mul__(self, o):
        return self._with(o, lambda a, b: a * b)

    def __truediv__(self, o):
        return self._with(o, lambda a, b: a / b)

    def ci(self):
        return self.d.quantile(torch.tensor([0.025, 0.975], dtype=torch.float64)).tolist()

    def show(self, spec=".3f", scale=1.0, unit=""):
        lo, hi = self.ci()
        return f"{scale * self.v:{spec}}{unit} [{scale * lo:{spec}}, {scale * hi:{spec}}]"


def avg(v, mask):
    """Mean of v over the masked steps, pooled over poems."""
    s, n = (v * mask).sum(1).double(), mask.sum(1).double()
    return Est(s.sum() / n.sum(), (DRAWS[:, :len(s)] @ s) / (DRAWS[:, :len(s)] @ n))


def rough(v, mask):
    return float(v[mask].double().mean())


def share_gone(on, off):
    """1 - off / on, as an estimate."""
    return (off / on) * -1.0 + 1.0


def main():
    # ------------------------------------------------------------------ gates
    hdr("GATES")
    print(f"weights sha256 at the start: {HASH}")
    fixed = torch.tensor([m.encode(FIXED)])
    assert (fixed != UNK).all()
    long = torch.tensor([(m.encode(FIXED) * 8)[:128]])

    def mine(ids, off=None):
        x, pre, _ = trunk(ids)
        return logprobs(*readout(final(x, pre.relu(), off)), ids)

    def gap(a, b):
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        return float((a - b).abs().max())

    d = gap(mine(fixed), m.forward(fixed)), gap(mine(long), m.forward(long))
    print(f"G1 my forward vs stock, max abs log-prob difference: fixed text ({fixed.shape[1]} characters) "
          f"{d[0]:.3e}, full context (128) {d[1]:.3e}")
    if not max(d) < TOL:
        abort("reimplementation differs from stock")

    A, M = Corpus(write(ANCHOR)), Corpus(write(MAIN))
    note("corpora written")
    same_a = sum(m.decode(A.ids[i].tolist()) == poem(m, s, n=GEN_N, temperature=TEMP) for i, s in enumerate(ANCHOR))
    k = min(24, len(MAIN))
    same_m = sum(m.decode(M.ids[i].tolist()) == poem(m, MAIN[i], n=GEN_N, temperature=TEMP) for i in range(k))
    print(f"G3 batched writer vs common.poem(): {same_a} of {len(ANCHOR)} anchor poems and {same_m} of {k} main "
          f"poems identical")
    if same_a != len(ANCHOR) or same_m != k:
        abort("batched writer differs from generate()")

    cut = {k_: v.clone() for k_, v in W.items()}
    cut["layers.1.second"][:, J] = 0
    stock_cut = Daughter(cut, {"config": m.c, "vocab": m.vocab})
    d1 = d2 = moved = 0.0
    for c in torch.cat([A.ids, M.ids]).split(CHUNK):
        ref, off = m.forward(c), mine(c, J)
        d1, d2 = max(d1, gap(mine(c), ref)), max(d2, gap(off, stock_cut.forward(c)))
        moved = max(moved, gap(off, ref))
    print(f"G1 all {len(A.ids) + len(M.ids)} poems: max abs log-prob difference {d1:.3e}")
    print(f"G2 n87 off, my switch vs stock forward on a weight copy with its output column zeroed: {d2:.3e}; "
          f"largest log-prob change the switch causes: {moved:.2f}")
    if not (d1 < TOL and d2 < TOL and moved > 1e-3):
        abort("switch or forward is wrong")
    note("G1, G2 done")

    A.states()
    M.states()
    A.lo, M.lo = copying(A), copying(M)
    cache = {}
    m.forward(A.inp, cache)
    d = gap(A.lo.sigmoid(), cache["copy"].sum(-1)), gap(A.act, cache["layers.1.mlp"])
    print(f"   copy budget and layer-1 activations vs stock cache, anchor corpus: {d[0]:.1e}, {d[1]:.1e}")
    b, a = A.lo.sigmoid(), A.act[..., J]
    got = [f"{float(b.mean()):.3f}", f"{rough(b, A.pos == 0):.3f}", f"{rough(b, A.pos == 1):.3f}",
           f"{rough(b, A.pos >= 16):.3f}", str(int((A.nxt == TILDE).sum())),
           f"{rough(a, A.prev == TILDE):.2f}", f"{float(a.mean()):.2f}"]
    want = ["0.261", "0.113", "0.101", "0.378", "93", "0.38", "0.09"]
    print(f"G4 anchors: mean copy budget {got[0]}, pos 0 {got[1]}, pos 1 {got[2]}, pos 16+ {got[3]}, ~ written "
          f"{got[4]} (D01: {', '.join(want[:5])}); n87 right after ~ {got[5]}, overall {got[6]} "
          f"(D02: {want[5]}, {want[6]})")
    if got != want:
        abort("D01 or D02 does not come back")

    # ------------------------------------------------------------------ corpus
    own, pos, act87 = M.own, M.pos, M.act[..., J]
    budget = M.lo.sigmoid()
    rest, at = own & (pos >= 2), {0: own & (pos == 0), 1: own & (pos == 1)}
    hdr(f"CORPUS — seeds {MAIN[0]}..{MAIN[-1]}, {len(MAIN)} poems, {GEN_N} characters, temperature {TEMP}, prompt ~")
    print(f"~ written: {int((M.nxt == TILDE).sum())} ({float((M.nxt == TILDE).sum()) / len(MAIN):.2f} per poem)")
    print(f"steps after her first own ~: {int(own.sum())} of {own.numel()}; pos 0: {int(at[0].sum())}, "
          f"pos 1: {int(at[1].sum())}, pos >= 2: {int(rest.sum())}")

    # ------------------------------------------------------------------ S1
    hdr("S1 — where n87 is on (main corpus)")
    top = float(act87.max())
    print(f"overall mean {float(act87.mean()):.3f}, maximum {top:.2f}, on at all at {100 * float((act87 > 0).double().mean()):.1f}% "
          f"of steps, above a tenth of its maximum at {100 * float((act87 > 0.1 * top).double().mean()):.1f}%")
    print("by pos (steps after her first own ~):        n     mean   on at all")
    for lo, hi in ((0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 10), (11, 20), (21, 79)):
        k = own & (pos >= lo) & (pos <= hi)
        name = f"pos {lo}" if lo == hi else f"pos {lo}-{hi}"
        print(f"  {name:<38s} {int(k.sum()):6d}   {rough(act87, k):.3f}   {100 * rough(act87 > 0, k):.0f}%")
    print("by the previous character (all steps):       n     mean   on at all")
    ordinary = torch.zeros(V + 1, dtype=torch.bool)
    ordinary[ORDINARY] = True
    for i in BREAKS:
        k = M.prev == i
        print(f"  after {ch(i):<32s} {int(k.sum()):6d}   {rough(act87, k):.3f}   {100 * rough(act87 > 0, k):.0f}%")
    k = ordinary[M.prev]
    print(f"  after an ordinary character            {int(k.sum()):6d}   {rough(act87, k):.3f}   {100 * rough(act87 > 0, k):.0f}%")
    first = at[1]
    n = torch.bincount(M.inp[first], minlength=V)
    mean_c = torch.bincount(M.inp[first], weights=act87[first], minlength=V) / n.clamp(min=1)
    pick = sorted((i for i in range(V) if n[i] >= 20), key=lambda i: -float(mean_c[i]))
    tell = lambda i: f"{ch(i)} {float(mean_c[i]):.2f} (n={int(n[i])})"
    print(f"at pos 1, by the character itself ({len(pick)} characters with n >= 20):")
    print("  highest: " + ", ".join(tell(i) for i in pick[:10]))
    print("  lowest:  " + ", ".join(tell(i) for i in pick[::-1][:10]))
    n_all = torch.bincount(M.inp.reshape(-1), minlength=V)
    mean_all = torch.bincount(M.inp.reshape(-1), weights=act87.reshape(-1), minlength=V) / n_all.clamp(min=1)
    often = sorted((i for i in range(V) if n_all[i] >= (20 if SMOKE else 200)), key=lambda i: -float(mean_all[i]))
    print(f"all steps, by the character itself ({len(often)} characters with n >= 200): highest "
          + ", ".join(f"{ch(i)} {float(mean_all[i]):.2f}" for i in often[:10])
          + f"; on ~ itself {float(mean_all[TILDE]):.3f}, on 。 {float(mean_all[STOP]):.3f}")
    inside = own & (pos >= 2) & ordinary[M.prev]
    n2 = torch.bincount(M.inp[inside], minlength=V)
    mean_i = torch.bincount(M.inp[inside], weights=act87[inside], minlength=V) / n2.clamp(min=1)
    both_ = [i for i in pick if n2[i] >= 20]
    up = sum(float(mean_c[i]) > float(mean_i[i]) for i in both_)
    w = torch.tensor([float(n[i]) for i in both_], dtype=torch.float64)
    a1, a2 = (float((w * torch.tensor([float(v[i]) for i in both_], dtype=torch.float64)).sum() / w.sum()) for v in (mean_c, mean_i))
    print(f"the same characters at pos 1 and inside a line (n >= 20 in both): {len(both_)} characters, mean {a1:.3f} "
          f"against {a2:.3f}; higher at pos 1 for {up} of {len(both_)}")

    def one_hot(v):
        return F.one_hot(v.reshape(-1) + 1, V + 1).double()

    y, half = act87.reshape(-1), len(MAIN) // 2 * GEN_N
    print("how much of it two characters explain (additive, fit on the first half of the poems, tested on the second):")
    for name, X in (("current character", one_hot(M.inp)), ("previous character", one_hot(M.prev)),
                    ("both", torch.cat([one_hot(M.inp), one_hot(M.prev)], 1))):
        G = X[:half].T @ X[:half] + 1.0 * torch.eye(X.shape[1], dtype=torch.float64)
        coef = torch.linalg.solve(G, X[:half].T @ (y[:half] - y[:half].mean()))
        r = y[half:] - y[:half].mean() - X[half:] @ coef
        print(f"  {name:<20s} R2 {1 - float((r ** 2).sum() / ((y[half:] - y[half:].mean()) ** 2).sum()):.2f}")

    # ------------------------------------------------------------------ T1, S2, S3
    hdr(f"T1, S2, S3 — swapping the character in front of an opening ({N_OPEN} openings, all 384 characters)")
    g = torch.Generator().manual_seed(20261224)
    spots = torch.nonzero(at[1])
    spots = spots[torch.randperm(len(spots), generator=g)[:N_OPEN]]
    use = torch.bincount(M.inp.reshape(-1), minlength=V).double()
    use[BREAKS] = 0
    use[UNK] = 0
    use = use / use.sum()
    sweep, how = [], []
    names = ["current character", "L0H0", "L0H1", "layer 0 neurons", "L1H0", "L1H1"]
    for p, t in spots.tolist():
        ids = M.inp[p, :t + 1].repeat(V, 1)
        assert ids[0, t - 1] == TILDE
        ids[:, t - 1] = torch.arange(V)
        x, pre, parts = trunk(ids)
        rms = (x[:, -1].pow(2).mean(-1) + 1e-6).sqrt()
        sweep.append(pre[:, -1, J])
        how.append(torch.stack([parts[k_][:, -1] @ READ[J] / rms for k_ in names], 1))
    sweep, how = torch.stack(sweep), torch.stack(how)          # [openings, slot], [openings, slot, part]
    chk = float((how.sum(-1) - sweep).abs().max())
    chk2 = float((sweep[:, TILDE].relu() - act87[spots[:, 0], spots[:, 1]]).abs().max())
    print(f"check: parts add up to its input within {chk:.1e}; ~ in the slot gives the corpus value within {chk2:.1e}")
    if not max(chk, chk2) < 1e-9:
        abort("slot sweep is wrong")
    on = sweep.relu()
    note("slot sweep done")

    def by_poem(v):
        """Mean over openings, with the poem bootstrap."""
        s = torch.zeros(len(MAIN), dtype=torch.float64).index_add_(0, spots[:, 0], v.double())
        c = torch.zeros(len(MAIN), dtype=torch.float64).index_add_(0, spots[:, 0], torch.ones(len(v), dtype=torch.float64))
        return Est(s.sum() / c.sum(), (DRAWS @ s) / (DRAWS @ c))

    with_tilde, with_ord = by_poem(on[:, TILDE]), by_poem(on @ use)
    ratio = with_ord / with_tilde
    print(f"mean activation with the ~ {with_tilde.show()}; with an ordinary character {with_ord.show()}")
    print(f"T1 ratio, ordinary character / ~: {ratio.show()}")
    names_b = {}
    for i in BREAKS[1:]:
        names_b[i] = by_poem(on[:, i]) / with_tilde
        print(f"  {ch(i)} in the slot: {by_poem(on[:, i]).show()}, ratio to ~ {names_b[i].show()}")
    mean_slot = on.mean(0)
    order = mean_slot.argsort(descending=True).tolist()
    print("S2 characters that switch it on most from the slot in front: "
          + ", ".join(f"{ch(i)} {float(mean_slot[i]):.2f}" for i in order[:16]))
    print(f"   rank of ~ among all 384: {1 + order.index(TILDE)}; median character {float(mean_slot.median()):.3f}; "
          f"characters that reach half the value of ~: {int((mean_slot >= 0.5 * mean_slot[TILDE]).sum()) - 1} besides ~ itself")
    diff = (how[:, TILDE] - torch.einsum("osk,s->ok", how, use)).mean(0)
    whole = float(diff.sum())
    print(f"S3 its input (before the ReLU) is {float(sweep[:, TILDE].mean()):+.3f} with the ~ and "
          f"{float((sweep @ use).mean()):+.3f} with an ordinary character; the difference {whole:+.3f} comes through:")
    print("   " + ", ".join(f"{n_} {float(v):+.3f} ({100 * float(v) / whole:.0f}%)" for n_, v in zip(names, diff)))

    mid = own & (pos >= 3) & ordinary[M.inp] & ordinary[M.prev]
    places = torch.nonzero(mid)
    places = places[torch.randperm(len(places), generator=g)[:N_OPEN]]
    rand = torch.multinomial(use, 8 * len(places), replacement=True, generator=g).reshape(-1, 8)
    rows = []
    for (p, t), r in zip(places.tolist(), rand):
        ids = M.inp[p, :t + 1].repeat(1 + len(BREAKS) + 8, 1)
        ids[1:, t - 1] = torch.cat([torch.tensor(BREAKS), r])
        rows.append(trunk(ids)[1][:, -1, J].relu())
    rows = torch.stack(rows)
    print(f"S2 the reverse, {len(places)} ordinary characters in mid-line: as written {float(rows[:, 0].mean()):.3f}, another "
          f"ordinary character in front {float(rows[:, 8:].mean()):.3f}; "
          + ", ".join(f"{ch(i)} in front {float(rows[:, 1 + k_].mean()):.3f}" for k_, i in enumerate(BREAKS)))
    note("reverse done")

    # ------------------------------------------------------------------ R1
    hdr("R1 — copy collapse on identical text, n87 on and off (main corpus, steps after her first own ~)")
    lo_off = copying(M, J)
    off = lo_off.sigmoid()

    def collapse(v, where=None):
        w_ = own if where is None else where
        r = avg(v, w_ & (pos >= 2))
        return {p: r - avg(v, w_ & (pos == p)) for p in (0, 1)}

    print("mean copy budget            n87 on    n87 off    change")
    for name, k in (("pos 0", at[0]), ("pos 1", at[1]), ("pos 2-5", own & (pos >= 2) & (pos <= 5)),
                    ("pos 6-15", own & (pos >= 6) & (pos <= 15)), ("pos 16+", own & (pos >= 16)),
                    ("pos >= 2", rest)):
        print(f"  {name:<24s} {rough(budget, k):.4f}    {rough(off, k):.4f}    {rough(off - budget, k):+.4f}")
    C_on, C_off = collapse(budget), collapse(off)
    S = {p: share_gone(C_on[p], C_off[p]) for p in (0, 1)}
    rise = {p: avg(off - budget, at[p]) for p in (0, 1)}
    for p in (0, 1):
        print(f"collapse at pos {p}: n87 on {C_on[p].show('.4f')}, off {C_off[p].show('.4f')}; share removed "
              f"S_{p} = {S[p].show('+.2f', 100, '%')}; budget at pos {p} changes by {rise[p].show('+.4f')}")
    print(f"n87's mean activation there: pos 0 {rough(act87, at[0]):.3f}, pos 1 {rough(act87, at[1]):.3f}")
    print("which way it reaches the budget (n87 off in one place only), change of the mean budget at pos 0 / pos 1 / pos >= 2:")
    route = {"vocabulary scores": [], "pointer query": [], "pointer keys": []}
    for a_, b_ in zip(M.x.split(CHUNK), M.act.split(CHUNK)):
        f1, f0 = final(a_, b_), final(a_, b_, J)
        l1, s1 = readout(f1)
        route["vocabulary scores"].append(log_odds(readout(f0)[0], s1))
        route["pointer query"].append(log_odds(l1, readout(f1, q_from=f0)[1]))
        route["pointer keys"].append(log_odds(l1, readout(f1, k_from=f0)[1]))
    for name, v in route.items():
        v = torch.cat(v).sigmoid() - budget
        print(f"  {name:<18s} {rough(v, at[0]):+.4f} / {rough(v, at[1]):+.4f} / {rough(v, rest):+.4f}")
    note("R1 done")

    # ------------------------------------------------------------------ R2
    hdr("R2 — slow closing on identical text: odds of ~ right after a 。 (temperature 0.85, ＊ blocked)")

    def closing(co, off_=None, x=None, act=None):
        """Odds of ~ at every step, pointer off and pointer on."""
        muted, full = [], []
        x, act = (co.x, co.act) if x is None else (x, act)
        for a_, b_, i_ in zip(x.split(CHUNK), act.split(CHUNK), co.inp.split(CHUNK)):
            logits, s = readout(final(a_, b_, off_))
            muted.append(odds_of(TILDE, logits))
            full.append(odds_of(TILDE, logprobs(logits, s, i_)))
        return torch.cat(muted), torch.cat(full)

    stop = M.inp == STOP
    young, grown = stop & (pos >= 1) & (pos <= 5), stop & (pos >= 6) & (pos <= 20)
    close = {"on": closing(M), "off": closing(M, J)}
    S2 = {}
    print(f"。 steps: {int(young.sum())} at pos 1-5, {int(grown.sum())} at pos 6-20; n87's mean activation there "
          f"{rough(act87, young):.3f} and {rough(act87, grown):.3f}; on at all at {100 * rough(act87 > 0, young):.0f}% and "
          f"{100 * rough(act87 > 0, grown):.0f}%")
    for i, name in ((0, "pointer off (the test)"), (1, "pointer on")):
        gaps = {k_: avg(v[i], grown) - avg(v[i], young) for k_, v in close.items()}
        S2[i] = share_gone(gaps["on"], gaps["off"])
        d_young = avg(close["off"][i] - close["on"][i], young)
        print(f"{name}: odds at pos 1-5 {100 * rough(close['on'][i], young):.2f}% -> {100 * rough(close['off'][i], young):.2f}%, "
              f"at pos 6-20 {100 * rough(close['on'][i], grown):.2f}% -> {100 * rough(close['off'][i], grown):.2f}% (n87 on -> off)")
        print(f"  gap {gaps['on'].show('.2f', 100)} -> {gaps['off'].show('.2f', 100)} points; share removed "
              f"{S2[i].show('+.2f', 100, '%')}; change at pos 1-5 {d_young.show('+.3f', 100)} points")
        if i == 0:
            young_up = d_young.v > 0
    note("R2 done")

    # ------------------------------------------------------------------ verdict
    hdr("PREDICTION CHECK (rules from PREREG.md)")
    T1 = ratio.v <= 0.50 and ratio.ci()[1] < 1
    line = max(names_b[NL].v, names_b[SP].v) >= 0.80
    r1 = {p: S[p].v >= 0.10 and S[p].ci()[0] > 0 and rise[p].v > 0 for p in (0, 1)}
    r1_out = all(S[p].ci()[1] < 0.10 for p in (0, 1))
    r2 = S2[0].v >= 0.10 and S2[0].ci()[0] > 0 and young_up
    r2_out = S2[0].ci()[1] < 0.10
    print(f"  T1  ordinary / ~ ratio {ratio.v:.3f} <= 0.50, interval below 1 ({ratio.ci()[1]:.3f}) ? {T1}")
    print(f"      line break keeps {names_b[NL].v:.3f}, space keeps {names_b[SP].v:.3f} of the ~ value; 0.80 or more ? {line} "
          f"-> n87 opens {'lines' if line else 'stanzas'}")
    print(f"  R1  share of the collapse removed >= 10% at pos 0 ({100 * S[0].v:+.2f}%) or pos 1 ({100 * S[1].v:+.2f}%) ? "
          f"{r1[0]}, {r1[1]}; ruled out ? {r1_out}")
    print(f"  R2  share of the slow closing removed >= 10% ({100 * S2[0].v:+.2f}%) ? {r2}; ruled out ? {r2_out}")
    verdict = ("SUPPORTED" if T1 and any(r1.values()) else "REFUTED" if r1_out and r2_out else "PARTIALLY SUPPORTED")
    print(f"  verdict on \"n87 is part of the stanza reset\": {verdict}")

    # ------------------------------------------------------------------ S4
    hdr("S4 — ceiling: swap the ~ itself, same text otherwise")
    marks = torch.nonzero(at[0])
    base = {0: torch.zeros(len(marks), dtype=torch.float64), 1: torch.zeros(len(marks), dtype=torch.float64)}
    follow = marks[:, 1] + 1 < GEN_N
    follow &= M.pos[marks[:, 0], (marks[:, 1] + 1).clamp(max=GEN_N - 1)] == 1
    base[0], base[1] = budget[marks[:, 0], marks[:, 1]], budget[marks[:, 0], (marks[:, 1] + 1).clamp(max=GEN_N - 1)]
    kinds = {"an ordinary character": torch.multinomial(use, len(marks), replacement=True, generator=g),
             "。": torch.full((len(marks),), STOP), "⏎": torch.full((len(marks),), NL)}
    print(f"{len(marks)} of her own ~, {int(follow.sum())} with a following character; share of the collapse that goes")
    for name, sub in kinds.items():
        got_ = []
        for idx in torch.arange(len(marks)).split(CHUNK):
            ids = M.inp[marks[idx, 0]].clone()
            r = torch.arange(len(idx))
            ids[r, marks[idx, 1]] = sub[idx]
            x, pre, _ = trunk(ids)
            b_ = log_odds(*readout(final(x, pre.relu()))).sigmoid()
            got_.append(torch.stack([b_[r, marks[idx, 1]], b_[r, (marks[idx, 1] + 1).clamp(max=GEN_N - 1)]], 1))
        got_ = torch.cat(got_)
        msg = []
        for p in (0, 1):
            k = torch.ones(len(marks), dtype=torch.bool) if p == 0 else follow
            s = torch.zeros(len(MAIN), dtype=torch.float64).index_add_(0, marks[k, 0], (got_[:, p] - base[p])[k])
            c = torch.zeros(len(MAIN), dtype=torch.float64).index_add_(0, marks[k, 0], torch.ones(int(k.sum()), dtype=torch.float64))
            gain = Est(s.sum() / c.sum(), (DRAWS @ s) / (DRAWS @ c))
            msg.append(f"pos {p}: budget {float(base[p][k].mean()):.3f} -> {float(got_[k, p].mean()):.3f}, "
                       f"{(gain / C_on[p]).show('.0f', 100, '%')}")
        print(f"  ~ -> {name}: " + "; ".join(msg))
    young_own = torch.nonzero(young & own)
    src = torch.stack([young_own[:, 0], young_own[:, 1] - pos[young_own[:, 0], young_own[:, 1]]], 1)   # the ~ it started with
    assert (M.inp[src[:, 0], src[:, 1]] == TILDE).all()
    was = close["on"][0][young_own[:, 0], young_own[:, 1]]
    gap_on = avg(close["on"][0], grown) - avg(close["on"][0], young)
    print(f"the same for the slow closing, {len(young_own)} 。 at pos 1-5 of her own stanzas, pointer off: odds of ~ {100 * float(was.mean()):.2f}%")
    for name, i in (("an ordinary character", None), ("。", STOP), ("⏎", NL)):
        got_ = []
        for idx in torch.arange(len(young_own)).split(CHUNK):
            ids = M.inp[young_own[idx, 0]].clone()
            r = torch.arange(len(idx))
            ids[r, src[idx, 1]] = torch.multinomial(use, len(idx), replacement=True, generator=g) if i is None else i
            x, pre, _ = trunk(ids)
            got_.append(odds_of(TILDE, readout(final(x, pre.relu()))[0])[r, young_own[idx, 1]])
        got_ = torch.cat(got_)
        s = torch.zeros(len(MAIN), dtype=torch.float64).index_add_(0, young_own[:, 0], got_ - was)
        c = torch.zeros(len(MAIN), dtype=torch.float64).index_add_(0, young_own[:, 0], torch.ones(len(was), dtype=torch.float64))
        gain = Est(s.sum() / c.sum(), (DRAWS @ s) / (DRAWS @ c))
        print(f"  ~ -> {name}: {100 * float(got_.mean()):.2f}%, {(gain / gap_on).show('.0f', 100, '%')} of the gap")
    note("S4 done")

    # ------------------------------------------------------------------ S5
    hdr(f"S5 — the same test for every neuron and head (first {N_SCAN} main poems; share of the collapse removed, %)")
    parts_ = {"scan": slice(0, N_SCAN), "check": slice(N_SCAN, len(MAIN))}

    def shares(lo_new, sl):
        """S_0, S_1, change of the mean budget at pos >= 2, and S_0, S_1 in log-odds, on some of the poems."""
        new, old, o_, p_ = lo_new.sigmoid(), budget[sl], own[sl], pos[sl]
        r = o_ & (p_ >= 2)
        out = []
        for a_, b_ in ((new, old), (lo_new, M.lo[sl])):
            for q in (0, 1):
                k_ = o_ & (p_ == q)
                out.append(100 * (1 - (rough(a_, r) - rough(a_, k_)) / (rough(b_, r) - rough(b_, k_))))
        return out[0], out[1], rough(new - old, r), out[2], out[3]

    def slow_share(x, act, sl, off_=None):
        """Share of the slow closing (R2, pointer off) removed; for E3, see PREREG.md, Deviations."""
        out = []
        for a_, b_, o_ in ((M.x[sl], M.act[sl], None), (x, act, off_)):
            means = []
            for k_ in (young[sl], grown[sl]):
                logits = final(a_[k_], b_[k_], o_) @ m.unembed.T + W["bias"][torch.nonzero(k_)[:, 1]]
                means.append(float(odds_of(TILDE, logits).mean()))
            out.append(means[1] - means[0])
        return 100 * (1 - out[1] / out[0])

    table, slow = {}, {}
    for j in range(WIDTH):
        table[f"L1 n{j}"] = shares(copying(M, j, poems=parts_["scan"]), parts_["scan"])
        slow[f"L1 n{j}"] = slow_share(M.x[parts_["scan"]], M.act[parts_["scan"]], parts_["scan"], j)
    note("layer-1 scan done")

    def rerun(sl, **kw):
        """x and activations of layer 1 with something switched off earlier."""
        got__ = [trunk(c, **kw)[:2] for c in M.inp[sl].split(CHUNK)]
        return torch.cat([a_ for a_, _ in got__]), torch.cat([b_ for _, b_ in got__]).relu()

    for j in range(WIDTH):
        x, act = rerun(parts_["scan"], l0_off=j)
        table[f"L0 n{j}"] = shares(copying(M, x=x, act=act), parts_["scan"])
        slow[f"L0 n{j}"] = slow_share(x, act, parts_["scan"])
    note("layer-0 scan done")
    for l in (0, 1):
        for i in (0, 1):
            x, act = rerun(parts_["scan"], heads_off=((l, i),))
            table[f"L{l}H{i}"] = shares(copying(M, x=x, act=act), parts_["scan"])
            slow[f"L{l}H{i}"] = slow_share(x, act, parts_["scan"])
    neurons = [k_ for k_ in table if " n" in k_]
    l1 = [k_ for k_ in neurons if k_.startswith("L1")]
    me = f"L1 n{J}"
    for q in (0, 1):
        r1_ = sorted(l1, key=lambda k_: -table[k_][q])
        r2_ = sorted(neurons, key=lambda k_: -table[k_][q])
        size = sorted(l1, key=lambda k_: -abs(table[k_][q]))
        print(f"pos {q}: n87 {table[me][q]:+.2f}%, rank {1 + r1_.index(me)} of 128 in layer 1, {1 + r2_.index(me)} of 256 overall; "
              f"by size of the effect {1 + size.index(me)} of 128; layer-1 median size "
              f"{sorted(abs(table[k_][q]) for k_ in l1)[64]:.2f}%; neurons at 10% or more: {sum(table[k_][q] >= 10 for k_ in neurons)}")
        print(f"   most collapse removed: " + ", ".join(f"{k_} {table[k_][q]:+.1f}" for k_ in r2_[:10]))
        print(f"   most collapse added:   " + ", ".join(f"{k_} {table[k_][q]:+.1f}" for k_ in r2_[::-1][:6]))
    print("heads: " + ", ".join(f"{k_} {table[k_][0]:+.1f} / {table[k_][1]:+.1f} (pos 0 / pos 1), budget at pos >= 2 {table[k_][2]:+.3f}"
                                for k_ in ("L0H0", "L0H1", "L1H0", "L1H1")))
    if len(MAIN) > N_SCAN:
        print(f"leaders measured again on the other {len(MAIN) - N_SCAN} poems (pos 0 / pos 1, budget change at pos >= 2):")
        lead = []
        for q in (0, 1):
            lead += [k_ for k_ in sorted(neurons, key=lambda k_: -table[k_][q])[:4] if k_ not in lead]
        for k_ in lead + [me]:
            l, j = int(k_[1]), int(k_.split("n")[1])
            sl = parts_["check"]
            v = shares(copying(M, j, poems=sl) if l else copying(M, **dict(zip(("x", "act"), rerun(sl, l0_off=j)))), sl)
            a_ = M.act[..., j] if l else None
            extra = "" if a_ is None else (f"; its mean activation at pos 0 / pos 1 / pos >= 2: {rough(a_, at[0]):.2f} / "
                                           f"{rough(a_, at[1]):.2f} / {rough(a_, rest):.2f}")
            print(f"  {k_:<8s} {v[0]:+.1f}% / {v[1]:+.1f}%, {v[2]:+.4f}; in log-odds {v[3]:+.1f}% / {v[4]:+.1f}%{extra}")
    note("S5 done")

    # ------------------------------------------------------------------ S6
    hdr("S6 — company: every layer-1 neuron with n87's profile silenced at once")
    m1, m2 = M.act[at[1]].mean(0), M.act[rest].mean(0)
    family = [j for j in range(WIDTH) if m1[j] >= 0.10 and m1[j] >= 2 * m2[j]]
    print(f"family (mean at pos 1 at least twice the mean at pos >= 2, and at least 0.10): {len(family)} neurons")
    print("  " + ", ".join(f"n{j} {float(m1[j]):.2f}/{float(m2[j]):.2f}" for j in sorted(family, key=lambda j: -float(m1[j] / m2[j].clamp(min=1e-9)))))
    fam_lo = copying(M, family)
    C_f = collapse(fam_lo.sigmoid())
    for p in (0, 1):
        print(f"  family off: collapse at pos {p} {C_on[p].v:.3f} -> {C_f[p].v:.3f}, share removed {share_gone(C_on[p], C_f[p]).show('+.1f', 100, '%')}; "
              f"budget at pos {p} {rough(budget, at[p]):.3f} -> {rough(fam_lo.sigmoid(), at[p]):.3f}, at pos >= 2 "
              f"{rough(budget, rest):.3f} -> {rough(fam_lo.sigmoid(), rest):.3f}")
    without = [j for j in family if j != J]
    if J in family and without:
        C_w = collapse(copying(M, without).sigmoid())
        print("  the family without n87: share removed " + " / ".join(f"{100 * share_gone(C_on[p], C_w[p]).v:+.1f}%" for p in (0, 1)) + " (pos 0 / pos 1)")
    sl = parts_["scan"]
    f_ = shares(fam_lo[sl], sl)
    sets = [shares(copying(M, torch.randperm(WIDTH, generator=g)[:max(1, len(family))], poems=sl), sl) for _ in range(N_SETS)]
    for q in (0, 1):
        v = sorted(s_[q] for s_ in sets)
        print(f"  first {N_SCAN} poems, pos {q}: family {f_[q]:+.1f}%; {N_SETS} random sets of {len(family)}: median {v[len(v) // 2]:+.1f}%, "
              f"5th to 95th percentile {v[int(0.05 * len(v))]:+.1f}% to {v[int(0.95 * len(v)) - 1]:+.1f}%")
    all_off = shares(copying(M, list(range(WIDTH)), poems=sl), sl)
    print(f"  all 128 layer-1 neurons off: {all_off[0]:+.1f}% / {all_off[1]:+.1f}% (pos 0 / pos 1), budget at pos >= 2 {all_off[2]:+.3f}")
    note("S6 done")

    # ------------------------------------------------------------------ S7
    hdr("S7 — dose: n87 held at a level at every step (main corpus)")
    level_open = rough(act87, at[1])
    for name, lv in (("0 (off)", 0.0), ("its mean", float(act87.mean())), ("its mean at pos 1", level_open), ("its maximum", top),
                     ("3 x its maximum", 3 * top), ("10 x its maximum", 10 * top)):
        v = copying(M, J, lv).sigmoid()
        print(f"  {name:<20s} {lv:6.3f}: budget at pos 0 {rough(v, at[0]):.4f}, pos 1 {rough(v, at[1]):.4f}, pos >= 2 {rough(v, rest):.4f}")
    held = copying(M, J, level_open).sigmoid()
    print(f"  held at its pos-1 level, the budget at pos >= 2 moves by {avg(held - budget, rest).show('+.4f')}, "
          f"{((avg(held - budget, rest) * -1.0) / C_on[1]).show('+.1f', 100, '%')} of the collapse at pos 1")

    # ------------------------------------------------------------------ S10
    hdr("S10 — robustness of R1")
    held = copying(M, J, float(act87.mean())).sigmoid()
    C_m = collapse(held)
    print("n87 held at its mean instead of 0: share removed " + " / ".join(share_gone(C_on[p], C_m[p]).show("+.2f", 100, "%") for p in (0, 1)))
    everywhere = torch.ones_like(own)
    C1, C0 = collapse(budget, everywhere), collapse(off, everywhere)
    print("all steps, opening stanza included:        share removed " + " / ".join(share_gone(C1[p], C0[p]).show("+.2f", 100, "%") for p in (0, 1)))
    L1_, L0_ = collapse(M.lo), collapse(lo_off)
    print("collapse in log-odds of the budget:        share removed " + " / ".join(share_gone(L1_[p], L0_[p]).show("+.2f", 100, "%") for p in (0, 1)))
    b1, b0 = A.lo.sigmoid(), copying(A, J).sigmoid()
    print("D01's own table (24 poems), n87 on -> off: " + ", ".join(
        f"{n_} {rough(b1, k_):.3f} -> {rough(b0, k_):.3f}" for n_, k_ in (("pos 0", A.pos == 0), ("pos 1", A.pos == 1),
                                                                      ("all steps", A.pos >= 0), ("pos 16+", A.pos >= 16))))

    # ------------------------------------------------------------------ S9
    hdr("S9 — what silencing n87 changes in the next-character odds (identical text, temperature 1)")
    kl, dp, flips, p_on = [], [], [], []
    for a_, b_, i_ in zip(M.x.split(CHUNK), M.act.split(CHUNK), M.inp.split(CHUNK)):
        l1_ = logprobs(*readout(final(a_, b_)), i_)
        l0_ = logprobs(*readout(final(a_, b_, J)), i_)
        kl.append((l1_.exp() * (l1_ - l0_)).sum(-1) / 0.6931471805599453)
        flips.append(l1_.argmax(-1) != l0_.argmax(-1))
        k_ = (M.own & (M.pos == 1))[len(kl) * CHUNK - CHUNK: len(kl) * CHUNK]
        dp.append((l0_.exp() - l1_.exp())[k_])
        p_on.append(l1_.exp()[k_])
    kl, flips, dp, p_on = torch.cat(kl), torch.cat(flips), torch.cat(dp).mean(0), torch.cat(p_on).mean(0)
    for name, k in (("pos 0", at[0]), ("pos 1", at[1]), ("pos >= 2", rest), ("all steps", everywhere)):
        print(f"  {name:<10s} KL(on || off) {rough(kl, k):.4f} bits, top choice changes at {100 * rough(flips, k):.1f}% of steps")
    order = dp.argsort(descending=True).tolist()
    tell = lambda i: f"{ch(i)} {100 * float(p_on[i]):.2f}% -> {100 * float(p_on[i] + dp[i]):.2f}%"
    print("  at pos 1, mean odds with n87 on -> off:")
    print("    gain most: " + ", ".join(tell(i) for i in order[:8]))
    print("    lose most: " + ", ".join(tell(i) for i in order[::-1][:8]))
    push = WRITE[:, J] @ m.unembed.T
    order = [i for i in push.argsort(descending=True).tolist() if i != UNK]
    print("  its direct push: toward " + "".join(ch(i) for i in order[:10]) + ", away from " + "".join(ch(i) for i in order[::-1][:10]))
    note("S9 done")

    # ------------------------------------------------------------------ S8
    hdr(f"S8 — she writes seeds {MAIN[0]}..{MAIN[-1]} again with n87 off")
    Q = Corpus(write(MAIN, J)).states()
    note("rewritten")
    budget_q = copying(Q, J).sigmoid()
    same = int((Q.ids == M.ids).all(1).sum())
    split_at = (Q.ids != M.ids).double().argmax(1)[(Q.ids != M.ids).any(1)]
    print(f"poems unchanged: {same} of {len(MAIN)}; where they change, the first different character is number "
          f"{int(split_at.median())} (median)")

    def geometry(co, b_):
        o_ = co.own
        r = avg(b_, o_ & (co.pos >= 2))
        return {p: avg(b_, o_ & (co.pos == p)) for p in (0, 1)}, r

    (e1, r1_), (e0, r0_) = geometry(M, budget), geometry(Q, budget_q)
    print(f"copy budget, n87 on: pos 0 {e1[0].show()}, pos 1 {e1[1].show()}, pos >= 2 {r1_.show()}")
    print(f"copy budget, n87 off: pos 0 {e0[0].show()}, pos 1 {e0[1].show()}, pos >= 2 {r0_.show()}")
    for p in (0, 1):
        print(f"  collapse at pos {p}: {(r1_ - e1[p]).show()} -> {(r0_ - e0[p]).show()}, share removed "
              f"{share_gone(r1_ - e1[p], r0_ - e0[p]).show('+.0f', 100, '%')}")

    def per_poem(co):
        big = co.ids[:, :-1] * V + co.ids[:, 1:]
        return {"~ per poem": (co.nxt == TILDE).sum(1).double(),
                "distinct bigrams": torch.tensor([len(set(r_.tolist())) / GEN_N for r_ in big], dtype=torch.float64),
                "first stanza closed within 20": (co.nxt[:, :21] == TILDE).any(1).double()}

    v1, v0 = per_poem(M), per_poem(Q)
    for name in v1:
        d_ = v0[name] - v1[name]
        half_ = 1.96 * float(d_.std()) / len(d_) ** 0.5
        print(f"  {name:<30s} {float(v1[name].mean()):.3f} -> {float(v0[name].mean()):.3f}, difference {float(d_.mean()):+.3f} "
              f"[{float(d_.mean()) - half_:+.3f}, {float(d_.mean()) + half_:+.3f}]")
    for lo, hi in ((1, 5), (6, 20)):
        cells = []
        for co in (M, Q):
            k = (co.inp == STOP) & (co.pos >= lo) & (co.pos <= hi)
            cells.append(avg((co.nxt == TILDE).double(), k))
        print(f"  ~ follows a 。 at pos {lo}-{hi}: {cells[0].show('.1f', 100, '%')} -> {cells[1].show('.1f', 100, '%')}")
    print("  first two poems, n87 on and off:")
    for i in (0, 1):
        for tag, co in (("on ", M), ("off", Q)):
            print(f"    seed {MAIN[i]} {tag} " + "".join(ch(c) for c in co.ids[i].tolist()))

    # ------------------------------------------------------------------ added later
    print("\n" + "-" * 86)
    print("ADDED AFTER SEEING THE RESULTS ABOVE (PREREG.md, Deviations). No effect on the verdict.")
    print("-" * 86)
    hdr("E1 — every line start: the first ordinary character after a break (steps after her first own ~)")
    is_break = torch.zeros(V + 1, dtype=torch.bool)
    is_break[BREAKS] = True
    after = is_break[M.prev]
    print(f"steps right after a break: {100 * float(after.double().mean()):.1f}% of all steps, {100 * float(act87[after].sum() / act87.sum()):.1f}% "
          f"of n87's total activation")
    nxt_break = is_break[M.inp] & (M.prev == STOP)
    print(f"right after a 。 she reads another break {100 * float(nxt_break.sum() / (M.prev == STOP).sum()):.1f}% of the time; n87 averages "
          f"{rough(act87, nxt_break):.3f} there")
    now = own & (pos >= 1) & ordinary[M.inp]
    print("  just before the character      n    n87 mean             on at all   copy budget, n87 on           off")
    for name, k in [(ch(i), now & (M.prev == i)) for i in BREAKS] + [("any break but ~", now & after & (M.prev != TILDE)),
                                                                     ("an ordinary character", now & ordinary[M.prev])]:
        print(f"  {name:<24s} {int(k.sum()):7d}    {avg(act87, k).show()}   {100 * rough(act87 > 0, k):3.0f}%       {avg(budget, k).show()}   {rough(off, k):.3f}")
    print("has she read this character before in the poem? copy budget by the answer:")
    seen = torch.zeros_like(own)
    for t in range(1, GEN_N):
        seen[:, t] = (M.inp[:, :t] == M.inp[:, t:t + 1]).any(1)
    groups = (("~ (pos 0)", at[0]), ("。", own & stop), ("ordinary, pos 1", at[1] & ordinary[M.inp]), ("ordinary, pos >= 2", rest & ordinary[M.inp]))
    for name, k in groups:
        yes, no = k & seen, k & ~seen
        print(f"  {name:<22s} yes {100 * float(yes.sum() / k.sum()):5.1f}% of the time, budget {rough(budget, yes):.3f}; "
              + (f"no: budget {rough(budget, no):.3f}" if int(no.sum()) else "no: never"))
    note("E1 done")

    hdr(f"E2 — what carries the collapse? ~ swapped for 。, one part of the state at a time (first {N_SCAN} poems)")
    sub = marks[marks[:, 0] < N_SCAN]
    names_ = names + ["layer 1 neurons"]
    keep = {(p, w_, n_): [] for p in (0, 1) for w_ in ("in", "out") for n_ in names_}
    ends = {(p, w_): [] for p in (0, 1) for w_ in ("~", "。", "all")}
    fol = []
    for idx in torch.arange(len(sub)).split(CHUNK):
        who, slot, r = sub[idx, 0], sub[idx, 1], torch.arange(len(idx))
        a_, b_ = M.inp[who], M.inp[who].clone()
        b_[r, slot] = STOP
        (xa, prea, pa), (xb, preb, pb) = trunk(a_), trunk(b_)
        pa["layer 1 neurons"], pb["layer 1 neurons"] = prea.relu() @ WRITE.T, preb.relu() @ WRITE.T
        ra, rb = xa + pa["layer 1 neurons"], xb + pb["layer 1 neurons"]
        read_at = lambda z, t: log_odds(*readout(norm(z))).sigmoid()[r, t]
        fol.append((slot + 1 < GEN_N) & (M.pos[who, (slot + 1).clamp(max=GEN_N - 1)] == 1))
        for p in (0, 1):
            t = (slot + p).clamp(max=GEN_N - 1)
            ends[p, "~"].append(read_at(ra, t))
            ends[p, "。"].append(read_at(rb, t))
            z = ra.clone()
            z[r, t] = rb[r, t]
            ends[p, "all"].append(read_at(z, t))
            for n_ in names_:
                move = (pb[n_] - pa[n_])[r, t]
                z = ra.clone()
                z[r, t] += move
                keep[p, "in", n_].append(read_at(z, t))
                z = rb.clone()
                z[r, t] -= move
                keep[p, "out", n_].append(read_at(z, t))
    fol = torch.cat(fol)
    ends, keep = {k_: torch.cat(v) for k_, v in ends.items()}, {k_: torch.cat(v) for k_, v in keep.items()}
    d = gap(ends[0, "all"], ends[0, "。"]), gap(ends[0, "~"], budget[sub[:, 0], sub[:, 1]])
    print(f"check: all parts swapped at pos 0 give the 。 run within {d[0]:.1e}; the untouched run gives the corpus budget within {d[1]:.1e}")
    if not max(d) < 1e-9:
        abort("part swaps are wrong")
    for p in (0, 1):
        k = fol if p else torch.ones_like(fol)
        b0_, b1_ = float(ends[p, "~"][k].mean()), float(ends[p, "。"][k].mean())
        ref = rough(budget[:N_SCAN], rest[:N_SCAN]) - rough(budget[:N_SCAN], at[p][:N_SCAN])
        pc = lambda v: 100 * float((v[k]).mean()) / ref
        print(f"pos {p}: {int(k.sum())} places, budget {b0_:.3f} with the ~, {b1_:.3f} with a 。 = {pc(ends[p, '。'] - ends[p, '~']):.0f}% of the collapse; "
              f"all parts of this step swapped {pc(ends[p, 'all'] - ends[p, '~']):.0f}%")
        print("   one part of the 。 run put into the ~ run: " + ", ".join(f"{n_} {pc(keep[p, 'in', n_] - ends[p, '~']):+.0f}%" for n_ in names_))
        print("   one part of the ~ run put into the 。 run: " + ", ".join(f"{n_} {pc(keep[p, 'out', n_] - ends[p, '。']):+.0f}%" for n_ in names_))
    note("E2 done")

    hdr(f"E3 — who keeps a young stanza open? R2 for every head and neuron (first {N_SCAN} poems, pointer off, share removed)")
    print("heads: " + ", ".join(f"{k_} {slow[k_]:+.1f}%" for k_ in ("L0H0", "L0H1", "L1H0", "L1H1")))
    r_ = sorted(neurons, key=lambda k_: -slow[k_])
    print("neurons, most removed: " + ", ".join(f"{k_} {slow[k_]:+.1f}%" for k_ in r_[:8]))
    print("neurons, most added:   " + ", ".join(f"{k_} {slow[k_]:+.1f}%" for k_ in r_[::-1][:5]) + f"; n87 {slow[me]:+.2f}%")
    if len(MAIN) > N_SCAN:
        sl = parts_["check"]
        again_ = []
        for l in (0, 1):
            for i in (0, 1):
                again_.append(f"L{l}H{i} {slow_share(*rerun(sl, heads_off=((l, i),)), sl):+.1f}%")
        for k_ in r_[:3]:
            l, j = int(k_[1]), int(k_.split("n")[1])
            v = slow_share(M.x[sl], M.act[sl], sl, j) if l else slow_share(*rerun(sl, l0_off=j), sl)
            again_.append(f"{k_} {v:+.1f}%")
        print(f"again on the other {len(MAIN) - N_SCAN} poems: " + ", ".join(again_))
    note("E3 done")

    # ------------------------------------------------------------------ end
    hdr("END")
    again = load(threads=1)
    ok = all(torch.equal(W[k_], again.W[k_]) for k_ in W) and W.keys() == again.W.keys()
    print(f"G5 weights file sha256 at the end: {file_hash()}; unchanged: {file_hash() == HASH}; tensors in memory equal a fresh load: {ok}")
    if file_hash() != HASH or not ok:
        abort("weights changed")
    print(f"runtime {time.time() - START:.0f} s, peak memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB, "
          f"torch threads {torch.get_num_threads()}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(file=sys.stdout)
        sys.exit(1)
