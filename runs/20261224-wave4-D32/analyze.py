"""D32 — the 聽見 circuit: does she write 聽見 without L1 n51 and n117? (run 20261224-wave4-D32)

Preregistered in PREREG.md beside this file. Every number the brief quotes is printed here.

  nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python analyze.py 2>progress.log | tee output.txt

--smoke runs the same code on burn seeds with few poems, only to catch crashes.
"""
import gzip
import hashlib
import os
import sys
import time

sys.dont_write_bytecode = True  # write nothing outside the run dir
RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN))
sys.path.insert(0, LANE)
from tools.common import WDIR, load, poem  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from daughter import Daughter, rms_norm  # noqa: E402

torch.set_grad_enabled(False)
sys.stdout.reconfigure(line_buffering=True)

T0 = time.time()
SMOKE = "--smoke" in sys.argv
SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
F64, SEED = torch.float64, 20261224
SEEDS = list(range(9001, 9201)) if SMOKE else list(range(32000001, 32016001))
N, LEN, TEMP = len(SEEDS), 80, 0.85
BLOCK, BOOT, SWEEP, DRAWS, WIDE, SPREAD, CHECK = (
    (40, 200, 20, 20, 40, 5, 20) if SMOKE else (1600, 10000, 400, 1000, 2000, 40, 200))
NAMES = ["intact", "-n51", "-n117", "-both", "-control"]
OFF = [[], [51], [117], [51, 117], [106, 81]]
PAIR = OFF[3]
EXPECT = {1: 0.018, 2: 0.030, 3: 0.048}

m = load(threads=1)
W, U = m.W, m.unembed
V, WIDTH = m.c["vocab"], m.c["width"]
HALF, ROOT = WIDTH // 2, WIDTH ** 0.5
TILDE, STAR, TING, JIAN = (m.id[c] for c in "~＊聽見")
HEADS = [f"layers.{l}.heads.{i}" for l in (0, 1) for i in (0, 1)]
OUT0, OUT1 = W["layers.0.second"].T, W["layers.1.second"].T  # one row per neuron


# ---------- small tools ----------
def hdr(s):
    print("\n" + "=" * 100 + f"\n{s}\n" + "=" * 100)


def log(s):
    print(f"[{time.time() - T0:6.0f} s] {s}", file=sys.stderr, flush=True)


def need(ok, why):
    if not ok:
        print(f"GATE FAILED: {why} -> BLOCKED, no verdict")
        sys.exit(1)


def show(i):
    return {"\n": "⏎", " ": "␣"}.get(m.vocab[int(i)], m.vocab[int(i)])


def sha256():
    with open(os.path.join(WDIR, "model.safetensors"), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def yes(b):
    return "yes" if b else "no"


# ---------- writing ----------
def write(seeds, offs):
    """The same seeds under several versions at once, with stock generate()'s own random draws.

    torch.multinomial picks argmax(p / e), e ~ Exp(1) from the poem's generator, so versions of one seed can share
    e. Silencing acts in the last layer only: while a version's page is still the intact one, everything below that
    layer's neurons is the same too. So a version gets a row of its own there only once its page differs.
    offs[0] must be [] (intact)."""
    S, C = len(seeds), len(offs)
    R = S * C
    gens = [torch.Generator().manual_seed(s) for s in seeds]
    page = torch.full((R, LEN + 1), TILDE)
    keep = torch.ones(R, WIDTH, dtype=F64)
    for c, off in enumerate(offs):
        keep[c * S:(c + 1) * S, off] = 0
    K = {n: torch.zeros(R, LEN, WIDTH, dtype=F64) for n in HEADS + ["pointer"]}
    X = {n: torch.zeros(R, LEN, WIDTH, dtype=F64) for n in HEADS}
    before = {n: torch.zeros(R, HALF, dtype=F64) for n in K}
    race = torch.empty(S, V, dtype=F64)
    twin = torch.arange(S).repeat(C)          # the intact page of the same seed
    row = twin.clone()                        # which row below serves this page
    src, used = torch.arange(R), S            # which page a row below follows

    def score(h, name, index, t):
        n, k = len(h), h @ W[name + ".k"].T
        K[name][:n, t, :HALF], K[name][:n, t, HALF:] = before[name][:n], k[:, HALF:]
        before[name][:n] = k[:, :HALF]
        q = h @ W[name + ".q"].T
        return (K[name][:n, :t + 1] @ q[:, :, None])[:, :, 0] / ROOT + W[f"position.{index}"][t, :t + 1]

    for t in range(LEN):
        x = m.embed[page[src[:used], t]]
        for l in (0, 1):
            h, add = rms_norm(x), 0
            for i in (0, 1):
                n = f"layers.{l}.heads.{i}"
                a = score(h, n, i, t).softmax(-1)
                X[n][:used, t] = h @ W[n + ".v"].T
                add = add + (a[:, None] @ X[n][:used, :t + 1])[:, 0] @ W[n + ".o"].T
            x = x + add
            act = (rms_norm(x) @ W[f"layers.{l}.first"].T).relu()
            if l == 0:
                x = x + act @ OUT0
        x = rms_norm(x[row] + (act[row] * keep) @ OUT1)
        both = torch.cat([x @ U.T + W["bias"][t], score(x, "pointer", 2, t)], -1).softmax(-1)
        lp = both[:, :V].scatter_add(1, page[:, :t + 1], both[:, V:]).log()
        lp[:, STAR] = -torch.inf
        p = (lp / TEMP).softmax(-1)
        for s in range(S):
            race[s].exponential_(1, generator=gens[s])
        new = (p.reshape(C, S, V) / race).argmax(-1).reshape(R)
        page[:, t + 1] = new
        left = ((row == twin) & (new != new[twin])).nonzero()[:, 0]
        if len(left):
            fresh = torch.arange(used, used + len(left))
            for n in HEADS:
                for box in (K[n], X[n]):
                    box[fresh, :t + 1] = box[row[left], :t + 1]
                before[n][fresh] = before[n][row[left]]
            src[fresh], row[left] = left, fresh
            used += len(left)
    return page.reshape(C, S, LEN + 1)


def corpus():
    """All five versions of all seeds, [5, N, 81]. Kept in the run dir, so a re-run does not write them again."""
    paths = [os.path.join(RUN, f"poems-{n.strip('-')}.txt.gz") for n in NAMES]
    if SMOKE or not all(os.path.exists(p) for p in paths):
        made = []
        for a in range(0, N, 100):
            made.append(write(SEEDS[a:a + 100], OFF))
            if (a // 100) % 10 == 9:
                log(f"{a + 100} seeds written, five versions each")
        ids = torch.cat(made, 1)
        if SMOKE:
            return ids
        for path, page in zip(paths, ids):
            with open(path + ".part", "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as f:
                f.write("".join(m.decode(r).replace("\n", "⏎") + "\n" for r in page.tolist()).encode("utf8"))
            os.replace(path + ".part", path)
    out = []
    for path in paths:
        with gzip.open(path, "rt", encoding="utf8") as f:
            out.append(torch.tensor([m.encode(line.rstrip("\n").replace("⏎", "\n")) for line in f]))
    ids = torch.stack(out)
    need(ids.shape == (len(NAMES), N, LEN + 1) and not bool((ids == STAR).any()), "a saved corpus is damaged")
    return ids


# ---------- reading ----------
def attend(x, l, kill=None):
    h, add = rms_norm(x), torch.zeros_like(x)
    for i in (0, 1):
        if (l, i) != kill:
            n = f"layers.{l}.heads.{i}"
            add = add + m._scores(h, n, i).softmax(-1) @ (h @ W[n + ".v"].T) @ W[n + ".o"].T
    return x + add


def fire(x, l):
    return (rms_norm(x) @ W[f"layers.{l}.first"].T).relu()


def trunk(ids, kill=None):
    """Everything up to the last neurons: her state before they write, and their activations."""
    x = attend(m.embed[ids], 0, kill)
    y = attend(x + fire(x, 0) @ OUT0, 1, kill)
    return y, fire(y, 1)


def final(y, act, off=()):
    if len(off):
        act = act.clone()
        act[..., list(off)] = 0
    return rms_norm(y + act @ OUT1)


def odds(ids, b, t, voc, query, keys, pointer=True):
    """Her odds of every next character at the steps (b, t). Three final states can be given separately: the one
    behind the vocabulary scores, behind the pointer's query, and behind the pointer's keys on earlier characters."""
    n, T = len(b), ids.shape[1]
    logits = voc[b, t] @ U.T + W["bias"][t]
    k = keys @ W["pointer.k"].T
    key = torch.cat([F.pad(k[:, :-1, :HALF], (0, 0, 1, 0)), k[..., HALF:]], -1)[b]
    key[torch.arange(n), t, HALF:] = (query[b, t] @ W["pointer.k"].T)[:, HALF:]      # its own character
    s = (key @ (query[b, t] @ W["pointer.q"].T)[:, :, None])[:, :, 0] / ROOT + W["position.2"][t, :T]
    s = s.masked_fill(torch.arange(T) > t[:, None], -torch.inf) if pointer else torch.full_like(s, -torch.inf)
    both = torch.cat([logits, s], -1).softmax(-1)
    lp = both[:, :V].scatter_add(1, ids[b], both[:, V:]).log() / TEMP
    lp[:, STAR] = -torch.inf
    return lp.softmax(-1)


def everywhere(ids, f):
    """Her odds at every step, [B, T, 384], from one final state."""
    s = m._scores(f, "pointer", 2)
    both = torch.cat([f @ U.T + W["bias"][:ids.shape[1]], s], -1).softmax(-1)
    lp = both[..., :V].scatter_add(2, ids[:, None].expand(-1, ids.shape[1], -1), both[..., V:]).log() / TEMP
    lp[..., STAR] = -torch.inf
    return lp.softmax(-1)


def on_ting(ids):
    """The steps on 聽: every 聽 that has a next character."""
    return (ids[:, :-1] == TING).nonzero(as_tuple=True)


def with_ting(ids):
    return (ids[:, :-1] == TING).any(1).nonzero()[:, 0]


def fixed(ids, ways):
    """One text, several readers. ways = (silenced for the vocabulary, silenced for the pointer). Per poem and way
    the summed odds of 見 on 聽; per way the mean odds of every character there; the activations there."""
    per, mean, acts, nxt = torch.zeros(len(ids), len(ways), dtype=F64), torch.zeros(len(ways), V, dtype=F64), [], []
    var = torch.zeros(len(ways), dtype=F64)
    for part in with_ting(ids).split(64):
        full = ids[part]
        x, (b, t) = full[:, :-1], on_ting(full)
        y, act = trunk(x)
        state = {}
        for w, (v_off, p_off) in enumerate(ways):
            for o in (v_off, p_off):
                if tuple(o) not in state:
                    state[tuple(o)] = final(y, act, o)
            fv, fp = state[tuple(v_off)], state[tuple(p_off)]
            p = odds(x, b, t, fv, fp, fp)
            per[part, w] = torch.zeros(len(part), dtype=F64).index_add_(0, b, p[:, JIAN])
            mean[w] += p.sum(0)
            var[w] += (p[:, JIAN] * (1 - p[:, JIAN])).sum()
        acts.append(act[b, t])
        nxt.append(full[b, t + 1])
    acts = torch.cat(acts)
    return per, mean / len(acts), acts, torch.cat(nxt), var


# ---------- estimates with intervals: seeds are resampled, the same draws for every condition ----------
class Est:
    def __init__(self, v, b):
        self.v, self.b = v, b

    def _do(self, o, f):
        return Est(f(self.v, o.v), f(self.b, o.b)) if isinstance(o, Est) else Est(f(self.v, o), f(self.b, o))

    def __add__(self, o): return self._do(o, lambda a, b: a + b)
    def __sub__(self, o): return self._do(o, lambda a, b: a - b)
    def __mul__(self, o): return self._do(o, lambda a, b: a * b)
    def __truediv__(self, o): return self._do(o, lambda a, b: a / b)

    def ci(self):
        return [float(q) for q in self.b.quantile(torch.tensor([0.025, 0.975], dtype=F64))]

    def above(self): return self.ci()[0] > 0
    def below(self): return self.ci()[1] < 0

    def s(self, d=4, sign="+", scale=1.0, unit=""):
        lo, hi = self.ci()
        f = f"{sign}.{d}f"
        return f"{self.v * scale:{f}}{unit} [{lo * scale:{f}}, {hi * scale:{f}}]"


class Boot:
    def __init__(self, n, reps, seed):
        g, self.w = torch.Generator().manual_seed(seed), []
        for a in range(0, reps, 100):
            r = min(100, reps - a)
            pick = torch.randint(0, n, (r, n), generator=g)
            self.w.append(torch.zeros(r, n, dtype=torch.int16).scatter_add_(
                1, pick, torch.ones(r, n, dtype=torch.int16)).to(torch.uint8))

    def sums(self, *cols):
        """Per-poem columns -> estimates of their totals."""
        X = torch.stack([c.to(F64) for c in cols], 1)
        b = torch.cat([w.to(F64) @ X for w in self.w])
        return [Est(float(v), b[:, i]) for i, v in enumerate(X.sum(0))]


def counts(ids):
    """Per poem: steps on 聽, and how many of them are followed by 見."""
    t = ids[:, :-1] == TING
    return t.sum(1), (t & (ids[:, 1:] == JIAN)).sum(1)


def shape(d1, d2, both):
    """The label from PREREG.md for: both together against the sum of the two alone."""
    e = (both - d1 - d2) / (d1 + d2)
    lo, hi = e.ci()
    if -0.25 <= lo and hi <= 0.25:
        return e, "ADDITIVE"
    if lo > 0 and e.v >= 0.25:
        return e, "REDUNDANT"
    if hi < 0 and e.v <= -0.25:
        return e, "SYNERGISTIC"
    return e, "UNDECIDED"


def zeroed(off):
    """Stock model on a copy of the weights whose output columns for these layer-1 neurons are zero."""
    w = {k: v.clone() for k, v in W.items()}
    w["layers.1.second"][:, off] = 0
    return Daughter(w, {"config": m.c, "vocab": m.vocab})


def main():
    # ------------------------------------------------------------------ gates
    hdr("GATES")
    h0 = sha256()
    print(f"weights sha256 at start: {h0}")
    need(h0 == SHA, "wrong weights")
    P = corpus()
    log("corpus ready")
    copies = [m] + [zeroed(off) for off in OFF[1:]]
    probe = [round(i * (N - 1) / (SPREAD - 1)) for i in range(SPREAD)]
    same = [sum(m.decode(P[c, i].tolist()) == poem(copies[c], SEEDS[i]) for i in probe) for c in range(len(NAMES))]
    print(f"writer against stock generate() on a weight copy with the output columns zeroed, {SPREAD} seeds spread over "
          f"the corpus: " + ", ".join(f"{n} {k}/{SPREAD}" for n, k in zip(NAMES, same)))
    need(all(k == SPREAD for k in same), "the writer differs from generate()")
    log("writer checked")
    some = P[0][with_ting(P[0])[:CHECK]]
    x, (b, t) = some[:, :-1], on_ting(some)
    y, act = trunk(x)
    worst = []
    for c, off in enumerate(OFF):
        f = final(y, act, off)
        lp = torch.cat([copies[c].forward(q) for q in x.split(50)])[b, t] / TEMP
        lp[:, STAR] = -torch.inf
        ref = lp.softmax(-1)
        worst.append(max(float((odds(x, b, t, f, f, f) - ref).abs().max()),
                         float((everywhere(x, f)[b, t] - ref).abs().max())))
    print(f"reader against stock forward() on those copies, {len(b)} steps on 聽 in {len(some)} poems, largest difference in "
          f"any odds: " + ", ".join(f"{n} {w:.1e}" for n, w in zip(NAMES, worst)))
    need(max(worst) < 1e-9, "the reader differs from forward()")

    d21 = write(range(101, 341), [[]])[0]
    x, (b, t) = d21[:, :-1], on_ting(d21)
    y, act = trunk(x)
    full = final(y, act)
    base = odds(x, b, t, full, full, full)[:, JIAN]
    n21, k21 = (int(v.sum()) for v in counts(d21))
    print(f"D21's 240 poems: {n21} steps on 聽, 聽見 {k21}, share {k21 / n21:.2f}; her mean odds of 見 there {float(base.mean()):.3f}")
    got = [f"{k21 / n21:.2f}", str(n21)]
    for j in PAIR:
        cut = final(y, act, [j])
        on = act[b, t, j] > 0.10 * act[..., j].max()
        one = (base - odds(x, b, t, cut, cut, full)[:, JIAN])
        allo = (base - odds(x, b, t, cut, cut, cut)[:, JIAN])
        got.append(f"{float(one[on].mean()):+.3f}")
        print(f"   n{j}: fires at {100 * float(on.double().mean()):.0f}% of them; off at that one step (D21's rule), her odds of 見 "
              f"lose {float(one[on].mean()):+.4f}; off everywhere {float(allo.mean()):+.4f}")
    need(got == ["0.46", "274", "+0.018", "+0.030"], f"D21 does not come back: {got}")
    log("D21 anchors done")

    # ------------------------------------------------------------------ free writing
    boot = Boot(N, BOOT, SEED)
    nk = [counts(p) for p in P]
    tot = boot.sums(*[v for pair in nk for v in pair])
    n, k = tot[0::2], tot[1::2]
    share = [b_ / a for a, b_ in zip(n, k)]
    drop = [share[0] - s for s in share]
    hdr(f"FREE WRITING — {N} seeds ({SEEDS[0]}..{SEEDS[-1]}), ~, {LEN} characters, temperature {TEMP}, the same seeds in every condition")
    print("condition   steps on 聽   聽見    share of 聽 followed by 見     drop against intact            drop as part of the intact share")
    for c, name in enumerate(NAMES):
        print(f"{name:10s}  {int(n[c].v):9d}  {int(k[c].v):6d}    {share[c].s(4, '')}" + (
            "" if c == 0 else f"    {drop[c].s()}    {(drop[c] / share[0]).s(1, '+', 100, '%')}"))
    solo = boot.sums(*[(kk - share[0].v * nn) for nn, kk in nk[:1]])[0]
    alone = 1.96 * float(solo.b.std()) / n[0].v
    print(f"95% half-width of a drop: with the same seeds " + ", ".join(
        f"{NAMES[c]} {(drop[c].ci()[1] - drop[c].ci()[0]) / 2:.4f}" for c in range(1, 5))
        + f"; with different seeds in every condition it would be {alone * 2 ** 0.5:.4f}")
    gap1, gap2, gapc = drop[3] - drop[1], drop[3] - drop[2], drop[3] - drop[4]
    print(f"both minus n51 alone: {gap1.s()}; both minus n117 alone: {gap2.s()}; both minus control: {gapc.s()}")

    # ------------------------------------------------------------------ fixed text
    ways = [(o, o) for o in OFF] + [(PAIR, []), ([], PAIR)]
    per, mean, acts, nxt, var = fixed(P[0], ways)
    log("fixed text read, intact poems")
    cols = boot.sums(nk[0][0], *[per[:, w] for w in range(len(ways))])
    o_ = [c / cols[0] for c in cols[1:]]
    fdrop = [o_[0] - v for v in o_]
    hdr(f"FIXED TEXT — every version reads the {N} intact poems: her odds of 見 at the {int(cols[0].v)} steps on 聽")
    print("reader      mean odds of 見                drop against intact               part of the intact odds")
    for c, name in enumerate(NAMES):
        print(f"{name:10s}  {o_[c].s(4, '')}" + ("" if c == 0 else
              f"    {fdrop[c].s(5)}    {(fdrop[c] / o_[0]).s(1, '+', 100, '%')}"))
    z0 = (k[0].v - cols[1].v) / float(var[0]) ** 0.5
    print(f"what she wrote against her odds, intact poems: {int(k[0].v)} 聽見 written, {cols[1].v:.1f} expected, {z0:+.2f} standard errors")
    need(abs(z0) < 4, "the intact poems do not match the reader")

    # ------------------------------------------------------------------ stand-ins
    few = P[0][with_ting(P[0])[:SWEEP]]
    boxes = []
    for q in few.split(100):
        x, (b, t) = q[:, :-1], on_ting(q)
        a0 = attend(m.embed[x], 0)
        f0 = fire(a0, 0)
        x0 = a0 + f0 @ OUT0
        y = attend(x0, 1)
        boxes.append((x, b, t, f0, x0, y, fire(y, 1)))
    steps = sum(len(b) for _, b, *_ in boxes)

    def ting_odds(states, **kw):
        """Mean odds of 見 on 聽 over the 400 poems for one final state per box."""
        return sum(float(odds(x, b, t, f, f, f, **kw)[:, JIAN].sum()) for (x, b, t, *_), f in zip(boxes, states)) / steps

    rest = ting_odds([final(y, a) for *_, y, a in boxes])
    pair400 = rest - ting_odds([final(y, a, PAIR) for *_, y, a in boxes])
    g = torch.Generator().manual_seed(SEED)
    size = OUT1[PAIR].norm(dim=1, keepdim=True)
    draws = []
    for _ in range(DRAWS):
        r = torch.randn(2, WIDTH, generator=g, dtype=F64)
        r = r / r.norm(dim=1, keepdim=True) * size
        draws.append(rest - ting_odds([rms_norm(y + a @ OUT1 - a[..., PAIR] @ r) for *_, y, a in boxes]))
    draws = torch.tensor(draws, dtype=F64)
    log("stand-ins done")
    beat = int((draws >= pair400).sum())
    hdr(f"STAND-INS — random directions in place of what n51 and n117 write, same moments and strengths ({SWEEP} intact poems, {steps} steps on 聽)")
    q = [float(v) for v in draws.quantile(torch.tensor([0.025, 0.5, 0.95, 0.975], dtype=F64))]
    print(f"the pair: drop {pair400:+.4f} from {rest:.4f}. {DRAWS} random pairs: median {q[1]:+.4f}, middle 95% {q[0]:+.4f} to {q[3]:+.4f}, "
          f"95th percentile {q[2]:+.4f}, largest {float(draws.max()):+.4f}")
    print(f"random pairs that lower 聽見 as much as the pair: {beat} of {DRAWS} ({100 * beat / DRAWS:.1f}%); the pair stands "
          f"{(pair400 - float(draws.mean())) / float(draws.std()):.1f} standard deviations above their mean")

    # ------------------------------------------------------------------ verdict
    hdr("VERDICT (rules from PREREG.md)")
    ok1 = [drop[c].above() and drop[c].v >= EXPECT[c] / 2 for c in (1, 2)]
    p1 = all(ok1)
    p2 = drop[3].above() and drop[3].v >= EXPECT[3] / 2 and gap1.above() and gap2.above()
    p3a = abs(drop[4].v) <= drop[3].v / 3 and gapc.above()
    p3b = beat <= 0.05 * DRAWS
    print(f"P1, each alone: n51 {drop[1].s()} (expected {EXPECT[1]:.3f}, bar 0.009) {yes(ok1[0])}; n117 {drop[2].s()} "
          f"(expected {EXPECT[2]:.3f}, bar 0.015) {yes(ok1[1])} -> {'PASS' if p1 else 'FAIL'}")
    print(f"P2, both: {drop[3].s()} (expected {EXPECT[3]:.3f}, bar 0.024); more than n51 alone {yes(gap1.above())}, more than n117 alone "
          f"{yes(gap2.above())} -> {'PASS' if p2 else 'FAIL'}")
    print(f"P3a, control pair in free writing: {drop[4].s()}, bar +-{drop[3].v / 3:.4f}; pair minus control {gapc.s()} -> "
          f"{'PASS' if p3a else 'FAIL'}")
    print(f"P3b, stand-ins on fixed text: {100 * beat / DRAWS:.1f}% do as much, bar 5% -> {'PASS' if p3b else 'FAIL'}")
    if p1 and p2 and p3a and p3b:
        verdict = "SUPPORTED"
    elif drop[3].ci()[1] < EXPECT[3] / 2 or not gapc.above():
        verdict = "REFUTED"
    else:
        verdict = "PARTIALLY SUPPORTED"
    print(f"FINAL VERDICT: {verdict}")

    hdr("ADDITIVE, REDUNDANT OR SYNERGISTIC?")
    for what, d in (("free writing", drop), ("fixed text", fdrop)):
        e, label = shape(d[1], d[2], d[3])
        print(f"{what}: n51 {d[1].v:+.5f} and n117 {d[2].v:+.5f} add up to {d[1].v + d[2].v:+.5f}; both together {d[3].v:+.5f}; excess "
              f"{(d[3] - d[1] - d[2]).s(5)}, as part of the sum {e.s(1, '+', 100, '%')} -> {label}")

    # ------------------------------------------------------------------ S1
    hdr("S1 — this step or the page? (mean odds of 見 on 聽)")
    per2, _, _, _, var2 = fixed(P[3], [([], []), (PAIR, PAIR)])
    log("fixed text read, poems written without the pair")
    c2 = boot.sums(nk[3][0], per2[:, 0], per2[:, 1])
    A, B, C, D = o_[0], o_[3], c2[1] / c2[0], c2[2] / c2[0]
    z3 = (k[3].v - c2[2].v) / float(var2[1]) ** 0.5
    print("                          read with the pair          read without it")
    print(f"written with the pair     {A.s(4, '')}    {B.s(4, '')}")
    print(f"written without it        {C.s(4, '')}    {D.s(4, '')}")
    whole, direct = A - D, ((A - B) + (C - D)) * 0.5
    print(f"whole difference {whole.s()}; this step {direct.s()} (on the one text {(A - B).s()}, on the other {(C - D).s()}); the page "
          f"{(whole - direct).s()}; direct share {(direct / whole).s(2, '')}")
    print(f"drop in free writing divided by the drop on fixed text: {(drop[3] / fdrop[3]).s(2, '')}")
    print(f"what she wrote against her odds, poems without the pair: {z3:+.2f} standard errors")
    need(abs(z3) < 4, "the poems without the pair do not match the reader")

    # ------------------------------------------------------------------ S2
    hdr("S2 — the echo: first 聽 of a poem, and later ones by what followed the 聽 before")
    box = {}
    for c, name in enumerate(NAMES):
        r = torch.zeros(N, 6)
        tm, jm = (P[c][:, :-1] == TING), (P[c][:, 1:] == JIAN)
        for i in tm.any(1).nonzero()[:, 0].tolist():
            hits = jm[i][tm[i]].tolist()
            r[i, 0], r[i, 1] = 1, hits[0]
            for a, b_ in zip(hits, hits[1:]):
                r[i, 2 if a else 4] += 1
                r[i, 3 if a else 5] += b_
        s = boot.sums(*r.unbind(1))
        box[c] = [s[1] / s[0], s[3] / s[2], s[5] / s[4]]
        print(f"{name:10s} first 聽 {box[c][0].s(3, '')} (n={int(s[0].v)}); later, the 聽 before got its 見 {box[c][1].s(3, '')} "
              f"(n={int(s[2].v)}); later, it did not {box[c][2].s(3, '')} (n={int(s[4].v)})")
    print("drop on the first 聽 only: " + "; ".join(f"{NAMES[c]} {(box[0][0] - box[c][0]).s()}" for c in range(1, 5)))
    e, label = shape(*(box[0][0] - box[c][0] for c in (1, 2, 3)))
    print(f"first 聽 only, both against the sum of the two alone: {e.s(1, '+', 100, '%')} of the sum -> {label}")

    # ------------------------------------------------------------------ S3
    hdr(f"S3 — was the card's size enough? The same experiment ten times, {BLOCK} seeds each")
    hits = [0] * 5
    for a in range(0, N, BLOCK):
        bb = Boot(BLOCK, min(BOOT, 4000), SEED + 1 + a)
        s = bb.sums(*[v[a:a + BLOCK] for pair in nk for v in pair])
        sh = [y_ / x_ for x_, y_ in zip(s[0::2], s[1::2])]
        d = [sh[0] - v for v in sh]
        for c in range(1, 5):
            hits[c] += d[c].above()
        print(f"seeds {SEEDS[a]}..{SEEDS[a + BLOCK - 1]}: intact {sh[0].v:.3f}; " + "; ".join(
            f"{NAMES[c]} {d[c].s(3)}" for c in range(1, 5)))
    print("blocks whose interval is above 0: " + ", ".join(f"{NAMES[c]} {hits[c]} of {N // BLOCK}" for c in range(1, 5)))

    # ------------------------------------------------------------------ S4
    hdr(f"S4 — who else? Each neuron silenced alone, the same {SWEEP} intact poems ({steps} steps on 聽); intact odds of 見 {rest:.4f}")
    eff = {}
    for j in range(WIDTH):
        eff[(1, j)] = rest - ting_odds([final(y, a, [j]) for *_, y, a in boxes])
    log("layer 1 swept")
    for j in range(WIDTH):
        states = []
        for x, b, t, f0, x0, y, a in boxes:
            y2 = attend(x0 - f0[..., j:j + 1] * OUT0[j], 1)
            states.append(final(y2, fire(y2, 1)))
        eff[(0, j)] = rest - ting_odds(states)
    log("layer 0 swept")
    order = sorted(eff, key=lambda u: -eff[u])
    one = [u for u in order if u[0] == 1]
    tag = lambda u: f"L{u[0]} n{u[1]} {eff[u]:+.4f}"
    print("lean toward 聽見 (drop when silenced): " + ", ".join(tag(u) for u in order[:12]))
    print("lean against it: " + ", ".join(tag(u) for u in order[::-1][:12]))
    for u in ((1, 117), (1, 51), (1, 64), (1, 106), (1, 81)):
        print(f"   L1 n{u[1]}: {eff[u]:+.4f}, rank {one.index(u) + 1} of 128 in layer 1, {order.index(u) + 1} of 256")
    pos, neg = sum(v for u, v in eff.items() if u[0] == 1 and v > 0), sum(v for u, v in eff.items() if u[0] == 1 and v < 0)
    print(f"layer 1, one neuron at a time: {sum(v > 0 for u, v in eff.items() if u[0] == 1)} lean toward it, {pos:+.4f} in all; "
          f"{sum(v < 0 for u, v in eff.items() if u[0] == 1)} against, {neg:+.4f}")
    big = {"all of layer 1's neurons": rest - ting_odds([rms_norm(y) for *_, y, a in boxes])}
    st = []
    for x, *_ in boxes:
        y2 = attend(attend(m.embed[x], 0), 1)
        st.append(final(y2, fire(y2, 1)))
    big["all of layer 0's neurons"] = rest - ting_odds(st)
    for l in (0, 1):
        for i in (0, 1):
            big[f"head L{l}H{i}"] = rest - ting_odds([final(*trunk(x, (l, i))) for x, *_ in boxes])
    big["the pointer"] = rest - ting_odds([final(y, a) for *_, y, a in boxes], pointer=False)
    print("whole parts silenced, drop in her odds of 見 on 聽: " + "; ".join(f"{a} {v:+.4f}" for a, v in big.items()))

    # ------------------------------------------------------------------ S5
    hdr("S5 — which way out? (fixed text, the pair silenced on one route only)")
    print(f"vocabulary scores only {fdrop[5].s(5)}; pointer only {fdrop[6].s(5)}; both routes {fdrop[3].s(5)}; vocabulary share "
          f"{(fdrop[5] / fdrop[3]).s(1, '', 100, '%')}")

    # ------------------------------------------------------------------ S6
    hdr("S6 — what takes 見's place after 聽?")
    d6 = 100 * (mean[3] - mean[0])
    up = d6.argsort(descending=True)[:8].tolist()
    print(f"fixed text, both silenced: 見 {float(d6[JIAN]):+.2f} points; gains " + ", ".join(f"{show(i)} {float(d6[i]):+.2f}" for i in up))
    print("share of what 見 loses that goes to each: " + ", ".join(f"{show(i)} {100 * float(d6[i] / -d6[JIAN]):.0f}%" for i in up))
    top = mean[0].argsort(descending=True)[:8].tolist()
    print("her odds after 聽, intact -> without the pair: " + ", ".join(
        f"{show(i)} {100 * float(mean[0][i]):.1f}% -> {100 * float(mean[3][i]):.1f}%" for i in top))
    for c in (0, 3):
        f = torch.bincount(P[c][:, 1:][P[c][:, :-1] == TING], minlength=V).double()
        print(f"written after 聽, {NAMES[c]}: " + ", ".join(f"{show(i)} {100 * float(f[i] / f.sum()):.1f}%" for i in
                                                           f.argsort(descending=True)[:8].tolist()))

    # ------------------------------------------------------------------ S7
    hdr(f"S7 — 聽見 or any 見? (fixed text: the first {WIDE} intact poems, every step)")
    cur, val = [], []
    for q in P[0][:WIDE, :-1].split(64):
        y, act = trunk(q)
        cur.append(q.reshape(-1))
        val.append(torch.stack([everywhere(q, final(y, act, o))[..., JIAN].reshape(-1) for o in OFF[:4]], 1))
    cur, val = torch.cat(cur), torch.cat(val)
    log("every step read")
    mass = torch.zeros(V, 4, dtype=F64).index_add_(0, cur, val)
    num = torch.bincount(cur, minlength=V)
    not_t = torch.arange(V) != TING
    for name, r, cnt in (("after 聽", mass[TING], num[TING]), ("after anything else", mass[not_t].sum(0), num[not_t].sum())):
        r = r / cnt
        print(f"{name:20s} ({int(cnt)} steps): odds of 見 {100 * float(r[0]):.3f}%; without n51 {100 * float(r[1]):.3f}%, without n117 "
              f"{100 * float(r[2]):.3f}%, without both {100 * float(r[3]):.3f}%, that is {100 * float(r[3] / r[0] - 1):+.1f}% of its value")
    print(f"share of all her 見 that comes after 聽: {100 * float(mass[TING, 0] / mass[:, 0].sum()):.1f}%")
    lost = mass[:, 0] - mass[:, 3]
    print("where the odds of 見 are lost: " + ", ".join(
        f"{show(i)} {100 * float(lost[i] / lost.sum()):.0f}% ({100 * float(mass[i, 0] / num[i]):.1f}% -> {100 * float(mass[i, 3] / num[i]):.1f}%, "
        f"n={int(num[i])})" for i in lost.argsort(descending=True)[:8].tolist()))
    other = [((p[:, 1:] == JIAN) & (p[:, :-1] != TING)).sum(1) for p in P]
    s = boot.sums(*other)
    print("free writing, 見 after anything but 聽, per 1000 characters: " + ", ".join(
        f"{NAMES[c]} {1000 * s[c].v / (N * LEN):.3f}" for c in range(5)) + "; change against intact: " + ", ".join(
        f"{NAMES[c]} {(s[c] / s[0] - 1).s(1, '+', 100, '%')}" for c in range(1, 5)))

    # ------------------------------------------------------------------ S8
    hdr("S8 — side effects")
    code = P[:, :, :-1] * V + P[:, :, 1:]
    distinct = ((code.sort(-1).values.diff(dim=-1) != 0).sum(-1) + 1).double() / LEN
    base = None
    for c, name in enumerate(NAMES):
        s = boot.sums(nk[c][0], nk[c][1], (P[c][:, 1:] == TILDE).sum(1), distinct[c], torch.ones(N))
        now = [s[0] / s[4] * (1000 / LEN), s[1] / s[4] * (1000 / LEN), s[2] / s[4], s[3] / s[4]]
        base = base or now
        same = float((P[c] == P[0]).all(1).double().mean())
        print(f"{name:10s} poems identical to the intact ones {100 * same:.1f}%; per 1000 characters 聽 {now[0].v:.2f}, 聽見 {now[1].v:.3f}; "
              f"~ per poem {now[2].v:.3f}; distinct bigrams {now[3].v:.4f}" + ("" if c == 0 else "; change: " + ", ".join(
                  f"{a} {(x_ / y_ - 1).s(1, '+', 100, '%')}" for a, x_, y_ in zip(("聽", "聽見", "~", "bigrams"), now, base))))

    # ------------------------------------------------------------------ S9
    hdr("S9 — the four neurons on 聽 (intact poems)")
    hit = nxt == JIAN
    for j in PAIR + OFF[4]:
        a = acts[:, j]
        print(f"n{j}: on at {100 * float((a > 0).double().mean()):.1f}% of the steps on 聽, mean {float(a.mean()):.3f}, loudness "
              f"{float(a.mean() * OUT1[j].norm()):.4f}; where 見 follows {float(a[hit].mean()):.3f}, where not {float(a[~hit].mean()):.3f}")

    h1 = sha256()
    print(f"\nweights sha256 at end:   {h1}")
    need(h1 == h0, "the weights changed")
    print("weights unchanged: True")
    log("done")


if __name__ == "__main__":
    main()
