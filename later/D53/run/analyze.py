"""D53 — what brings the cat, what the cat brings (run 20261225-wave7-D53). Rules: PREREG.md beside this file.

    python analyze.py --probe      timing of the generator; prints seconds, no text and no count
    python analyze.py --write N    stage 1: writes the corpus (N poems) and notes her odds of 貓 at every step
    python analyze.py --smoke N    everything on throwaway seeds, with a dummy cat and dummy groups, for debugging
    python analyze.py              stage 2: the analysis, from the saved corpus

Recovery, 2026-12-25 10:14 (PREREG.md, Deviations): the first run of stage 2 died with the box and left no printout. Lines between
"[recovery" and "recovery]" were added by the second worker; everything else is as found (analyze-as-found.py).
"""
import gzip
import hashlib
import json
import math
import os
import sys
import time

sys.dont_write_bytecode = True  # wave worker: leave nothing outside this run dir
RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN))
sys.path.insert(0, LANE)
from tools.common import WDIR, load, poem  # noqa: E402

import torch  # noqa: E402
from daughter import rms_norm  # noqa: E402

torch.set_grad_enabled(False)
T0 = time.time()


def arg(name):
    return int(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else 0


SMOKE = arg("--smoke")
SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
TEMP, LEN, NV, SC = 0.85, 80, 384, 128 ** 0.5
FIRST = 95_300_001 if SMOKE else 53_000_001          # corpus seeds; 953..... are throwaway seeds
TWIN0 = 95_900_001 if SMOKE else 53_900_001          # seeds of the twins' random numbers
SEED, DRAWS = 20261225, 100 if SMOKE else 1000
TWINS, SETS, PAGES = (500, 1000, 20) if SMOKE else (8000, 10_000, 400)
BATCH = 256
STORE = os.path.join(RUN, "smoke-poems.jsonl.gz" if SMOKE else "poems.jsonl.gz")
ODDS = os.path.join(RUN, "smoke-odds.pt" if SMOKE else "odds.pt")
SHEET = os.path.join(LANE, "runs", "20261224-wave2-D15", "sheet.tsv")
THEMES = os.path.join(LANE, "runs", "20261224-wave2-D15", "themes.tsv")

GROUPS = {"aging": "白髮老霜絲頭", "kinship": "姊妹姐娘女親家", "time": "年歲昔今", "winter": "冬雪寒", "wine": "酒滴醉"}
VARIANTS = {"aging, card only": "白髮老霜", "aging without 白": "髮老霜絲頭", "髮 老 only": "髮老", "aging, wide": "白髮老霜絲頭青久",
            "kinship, card only": "姊妹", "kinship, persons only": "姊妹姐娘女", "兒 alone": "兒", "kinship, wide": "姊妹姐娘女親家兒童子",
            "time, wide": "年歲昔今昨舊故曾", "winter, wide": "冬雪寒冷霜", "wine, wide": "酒滴醉杯"}
MARKS = "~。，？！\n "

m = load(threads=1)
V, ID, W = m.vocab, m.id, m.W
assert len(V) == NV and all(c in V for c in "貓" + "".join(GROUPS.values()) + "".join(VARIANTS.values()) + MARKS)
CATCH = "貓"
if SMOKE:  # no result may be seen before the real run: another "cat", other members
    CATCH = "尋"
    taken = set("".join(GROUPS.values()) + "貓尋＊" + MARKS)
    spare = [c for c in V if c not in taken]
    perm = torch.randperm(len(spare), generator=torch.Generator().manual_seed(1)).tolist()
    other = {}
    for c in "".join(GROUPS.values()) + "".join(VARIANTS.values()):
        other.setdefault(c, spare[perm[len(other)]])
    GROUPS, VARIANTS = ({k: "".join(other[c] for c in s) for k, s in D.items()} for D in (GROUPS, VARIANTS))
CAT = ID[CATCH]


def tab(chars):
    """A yes/no table over her 384 characters."""
    t = torch.zeros(NV, dtype=torch.bool)
    t[[ID[c] for c in chars]] = True
    return t


ISMARK = tab(MARKS)
ISWORD = ~ISMARK
ISWORD[1] = ISWORD[CAT] = False           # 1 = the unknown character, which she never writes; the cat is not counted as a word
WORDS = ISWORD.nonzero()[:, 0]
INGROUP = tab("".join(GROUPS.values()))


def hdr(s):
    print("\n" + "=" * 110 + f"\n{s}\n" + "=" * 110, flush=True)


def gate(name, ok):
    print(f"{name}: {'OK' if ok else 'FAILED'}", flush=True)
    if not ok:
        print(f"BLOCKED: {name}")
        sys.exit(1)


def show(ids):
    return "".join({"\n": "⏎", " ": "␣"}.get(V[int(i)], V[int(i)]) for i in ids)


def note(s):
    with open(os.path.join(RUN, "progress.log"), "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {'[smoke] ' if SMOKE else ''}{s}\n")


def sha():
    return hashlib.sha256(open(os.path.join(WDIR, "model.safetensors"), "rb").read()).hexdigest()


# ---------- the model, one character at a time (the arithmetic of daughter.py with keys and values kept, as in D08) ----------
def both_heads(l, x):
    return torch.cat([W[f"layers.{l}.heads.{h}.{x}"] for h in (0, 1)])


NET = {}
for dt in (torch.float64, torch.float32):                   # double precision as stock; single precision for the long run (see stage1)
    NET[dt] = dict(
        EMB=m.embed.to(dt), UNB=m.unembed.T.to(dt), BIAS=W["bias"].to(dt),
        QKV=[torch.cat([both_heads(l, x) for x in "qkv"]).T.to(dt) for l in (0, 1)],
        OUT=[torch.cat([W[f"layers.{l}.heads.{h}.o"].T for h in (0, 1)]).to(dt) for l in (0, 1)],
        F1=[W[f"layers.{l}.first"].T.to(dt) for l in (0, 1)], F2=[W[f"layers.{l}.second"].T.to(dt) for l in (0, 1)],
        POS=torch.stack([W["position.0"], W["position.1"]]).to(dt), POSP=W["position.2"].to(dt),
        PQK=torch.cat([W["pointer.q"], W["pointer.k"]]).T.to(dt))


class Reader:
    def __init__(self, B, room=LEN, dt=torch.float64):
        def z(*s):
            return torch.zeros(*s, dtype=dt)
        self.B, self.t, self.room, self.w = B, 0, room, NET[dt]
        self.K, self.V = ([z(2 * B, room, 128) for _ in (0, 1)] for _ in (0, 1))
        self.last = [z(2 * B, 64) for _ in (0, 1)]
        self.KP, self.lastP = z(B, room, 128), z(B, 64)

    def step(self, page):
        """page: (B, more than t) characters so far. Returns her chances for the next character at temperature 0.85."""
        t, B, w = self.t, self.B, self.w
        x = w["EMB"][page[:, t]]
        for l in (0, 1):
            z = rms_norm(x) @ w["QKV"][l]
            k = z[:, 256:512].reshape(2 * B, 128)
            self.K[l][:, t, :64], self.K[l][:, t, 64:] = self.last[l], k[:, 64:]
            self.last[l] = k[:, :64]
            self.V[l][:, t] = z[:, 512:].reshape(2 * B, 128)
            s = torch.bmm(z[:, :256].reshape(2 * B, 1, 128), self.K[l][:, :t + 1].transpose(1, 2)).view(B, 2, t + 1) / SC + w["POS"][:, t, :t + 1]
            a = s.softmax(-1).view(2 * B, 1, t + 1)
            x = x + torch.bmm(a, self.V[l][:, :t + 1]).view(B, 256) @ w["OUT"][l]
            x = x + (rms_norm(x) @ w["F1"][l]).relu() @ w["F2"][l]
        x = rms_norm(x)
        z = x @ w["PQK"]
        self.KP[:, t, :64], self.KP[:, t, 64:] = self.lastP, z[:, 192:]
        self.lastP = z[:, 128:192]
        s = torch.bmm(z[:, None, :128], self.KP[:, :t + 1].transpose(1, 2))[:, 0] / SC + w["POSP"][t, :t + 1]
        both = torch.cat([x @ w["UNB"] + w["BIAS"][t], s], -1).softmax(-1)
        lp = both[:, :NV].scatter_add(1, page[:, :t + 1], both[:, NV:]).log()
        lp[:, 1] = -torch.inf
        self.t += 1
        return (lp / TEMP).softmax(-1)

    def spread(self, B, room):
        """The same page B times over."""
        q, n = Reader(B, room), self.t
        q.t = n
        for l in (0, 1):
            for new, old in ((q.K[l], self.K[l]), (q.V[l], self.V[l])):
                new.view(B, 2, room, 128)[:, :, :n] = old.view(1, 2, self.room, 128)[:, :, :n]
            q.last[l] = self.last[l].reshape(1, 2, 64).expand(B, 2, 64).reshape(2 * B, 64)
        q.KP[:, :n], q.lastP = self.KP[:, :n], self.lastP.expand(B, 64)
        return q


def write(seeds, given=None, keep=None, force=None, dt=torch.float64):
    """The poems stock generate("~", 80, 0.85, seed) writes for these seeds, and her odds of 貓 at every step.
    With `given`: characters 0..keep-1 are read from it, character `keep` is `force` (where force is -1: her own choice, 貓 excluded), and
    then she writes on. Third result: her chances for the character right after `keep`. Fourth: the closest call of the poem's 80 throws
    (how much smaller the runner-up was, as a fraction), which tells whether rounding could have changed a character."""
    B = len(seeds)
    E = torch.empty(B, LEN, NV, dtype=torch.float64)
    for e, s in zip(E.unbind(0), seeds):       # torch.multinomial(p, 1) is argmax(p / E), E exponential, one row per step
        e.exponential_(1, generator=torch.Generator().manual_seed(int(s)))
    out, odds, r = torch.zeros(B, LEN + 1, dtype=torch.long), torch.zeros(B, LEN, dtype=torch.float64), Reader(B, dt=dt)
    next_, margin, J_ = torch.zeros(B, NV, dtype=torch.float64), torch.ones(B, dtype=torch.float64), torch.arange(B)
    for t in range(LEN):
        pr = r.step(out).double()
        odds[:, t] = pr[:, CAT]
        if given is not None:
            here, done = keep == t + 1, keep == t
            next_[done] = pr[done]
            pr[here, CAT] = 0
        q = pr / E[:, t]
        best, nxt = q.max(-1)
        q[J_, nxt] = 0
        margin = torch.minimum(margin, 1 - q.max(-1).values / best)
        if given is not None:
            nxt = torch.where(keep > t + 1, given[:, t + 1], nxt)
            nxt = torch.where(here & (force >= 0), force, nxt)
        out[:, t + 1] = nxt
    return out, odds, next_, margin


CLOSE = 1e-3


def write_fast(seeds, *cond):
    """Single precision; every poem with a throw closer than CLOSE is written again in double precision, so all poems are stock's."""
    seeds = torch.as_tensor(list(seeds))
    o, p, nx, mg = write(seeds.tolist(), *cond, dt=torch.float32)
    again = (mg < CLOSE).nonzero()[:, 0]
    if len(again):
        o[again], p[again], nx[again] = write(seeds[again].tolist(), *(c[again] for c in cond))[:3]
    return o, p, len(again), nx


def stage1(N):
    ids, odds, t0, redone = [], [], time.time(), 0
    note(f"stage 1: {N} poems, seeds {FIRST}..{FIRST + N - 1}")
    for s in range(FIRST, FIRST + N, BATCH):
        o, p, k, _ = write_fast(range(s, min(s + BATCH, FIRST + N)))
        redone += k
        ids.append(o.short())
        odds.append(p.float())
        done = s - FIRST + len(o)
        if done // 20_000 != (done - len(o)) // 20_000 or done == N:
            note(f"  {done} poems, {time.time() - t0:.0f} s")
    ids, odds = torch.cat(ids), torch.cat(odds)
    with open(STORE, "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as f:
        for r in ids.tolist():
            f.write((json.dumps(m.decode(r), ensure_ascii=False) + "\n").encode("utf8"))
    torch.save(odds, ODDS)
    note(f"stage 1 done: {time.time() - t0:.0f} s of computing, {redone} poems written again in double precision, {os.path.getsize(STORE)} bytes of poems")


if "--probe" in sys.argv:
    for BATCH in (128, 256):
        t0, c0, k = time.time(), time.process_time(), 0
        for a in range(0, 1024, BATCH):
            k += write_fast(range(95_100_001 + a, 95_100_001 + a + BATCH))[2]
        dt, dc = time.time() - t0, time.process_time() - c0
        print(f"batch {BATCH}: {dt / 1024 * 1000:.2f} ms per poem ({dc / 1024 * 1000:.2f} ms of CPU, {k} of 1024 written twice), "
              f"20 minutes hold {int(1200 / dt * 1024)} poems", flush=True)
    if "--agree" in sys.argv:
        ok = err = 0
        for a in range(0, 2048, 256):
            S_ = range(95_100_001 + a, 95_100_001 + a + 256)
            (o1, p1), (o2, p2) = write_fast(S_)[:2], write(S_)[:2]
            ok += int((o1 == o2).all(1).sum())
            err = max(err, float(((p1 - p2).abs() / p2)[(o1 == o2).all(1)].max()))
        print(f"single precision with second writing against double precision: {ok} of 2048 throwaway poems the same; largest relative difference of the odds {err:.1e}")
    sys.exit(0)
if "--write" in sys.argv:
    stage1(arg("--write"))
    sys.exit(0)

# ---------- counting ----------
STEP = torch.arange(LEN)


def span(G, side, K=None, skip=0):
    """G (n, 80): marked characters. For every step t: how many of them stand on the page before the character written at step t
    (or after it), all of them or the K nearest, leaving out the `skip` nearest."""
    C = torch.nn.functional.pad(G.float().cumsum(1), (1, 0))          # C[:, i] = marked characters among steps 0..i-1
    if side == "before":
        hi, lo = (STEP - skip).clamp(min=0), (STEP - K).clamp(min=0) if K else torch.zeros_like(STEP)
    else:
        lo, hi = (STEP + 1 + skip).clamp(max=LEN), (STEP + 1 + K).clamp(max=LEN) if K else torch.full_like(STEP, LEN)
    return (C[:, hi] - C[:, lo]).clamp(min=0)


def expected(S, free):
    """Mean over the cat-free poems at every step."""
    return (S.sum(0, dtype=torch.float64) - S[~free].sum(0, dtype=torch.float64)) / int(free.sum())


def ratio_of(hit, hitw, exp, expw):
    return (hit / hitw) / (exp / expw)


def toy():
    """G5: three poems of 80 characters made by hand. Expected values were worked out on paper (see the comments)."""
    P = ["白我。C雪你", "我老年你冬", "。你愛愛愛愛"]
    X = torch.tensor([[CAT if c == "C" else ID[c] for c in p] + [ID["。"]] * (LEN - len(p)) for p in P])
    free, word = torch.tensor([False, True, True]), ISWORD.clone()
    word[[ID[c] for c in "白我雪你老年冬愛"]] = True
    ag, wi = tab("白髮老霜絲頭")[X], tab("冬雪寒")[X]
    H1 = (X == CAT).double()
    r = []
    for G, side in ((ag, "before"), (wi, "after")):
        g, w = span(G, side), span(word[X], side)
        r.append(float(ratio_of((H1 * g).sum(), (H1 * w).sum(), (H1 @ expected(g, free)).sum(), (H1 @ expected(w, free)).sum())))
    # aging before the written cat (step 3): 1 of 2 words. Controls cut there: (1+0) of (3+2) words = 1/5.          Ratio 2.5
    # winter after it: 1 of 2 words. Controls: (1+0) of (1+2) words = 1/3.                                          Ratio 1.5
    H = torch.zeros(3, LEN, dtype=torch.float64)
    H[0, 1], H[0, 3], H[1, 2] = 0.1, 0.4, 0.2
    g, w = span(ag, "before"), span(word[X], "before")
    r.append(float(ratio_of((H * g).sum(), (H * w).sum(), (H @ expected(g, free)).sum(), (H @ expected(w, free)).sum())))
    # odds: aging 0.1*1 + 0.4*1 + 0.2*1 = 0.7, words 0.1*1 + 0.4*2 + 0.2*2 = 1.3; controls cut at 1, 2, 3: aging 0, .5, .5 and
    # words .5, 1.5, 2.5, so 0.3 and 1.35.                                                 Ratio (0.7/1.3)/(0.3/1.35) = 2.423077
    g, w = span(ag, "before", K=1), span(ag, "before", skip=1)
    r += [float(g[0, 1]), float(g[0, 2]), float(w[0, 1]), float(w[1, 3])]
    # nearest only: step 1 of poem 1 has 白 right before it (1), step 2 has 我 (0). Without the nearest: 0; poem 2 cut at 3: 老 is left (1)
    return r


class Ledger:
    """Sums per source poem. Ratios of totals get 95% intervals from resampling whole poems."""

    def __init__(self, n):
        self.n, self.cols = n, []

    def add(self, v):
        self.cols.append(v.double())
        return len(self.cols) - 1

    def close(self):
        Z = torch.stack(self.cols, 1)
        g = torch.Generator().manual_seed(SEED)
        self.sum = Z.sum(0)
        self.boot = torch.stack([torch.bincount(torch.randint(self.n, (self.n,), generator=g), minlength=self.n).double() @ Z
                                 for _ in range(DRAWS)])

    def __call__(self, num, den):
        """(product of the columns num) / (product of the columns den): value, low, high."""
        def f(s):
            a = torch.ones_like(s[..., 0])
            for i in num:
                a = a * s[..., i]
            for i in den:
                a = a / s[..., i]
            return a
        b = f(self.boot)
        b = b[torch.isfinite(b)].sort().values
        q = [float(b[min(len(b) - 1, int(p * len(b)))]) for p in (0.025, 0.975)] if len(b) else [math.nan] * 2
        return float(f(self.sum)), q[0], q[1]


def ci(r, d=2):
    return f"{r[0]:.{d}f} [{r[1]:.{d}f}, {r[2]:.{d}f}]"


def neighbours(freq, x, n=20):
    """The n word characters outside the five groups that are closest to x in frequency."""
    pool = [int(c) for c in WORDS if not INGROUP[c] and int(c) != x and freq[c] > 0]
    return sorted(pool, key=lambda c: abs(math.log(float(freq[c]) / float(freq[x]))))[:n]


def random_sets(freq, members, seed):
    """SETS random stand-ins for a group: each member replaced by one of its 20 frequency neighbours, no character twice."""
    near = torch.tensor([neighbours(freq, x) for x in members])
    g = torch.Generator().manual_seed(seed)
    pick = torch.stack([row[torch.randint(near.shape[1], (4 * SETS,), generator=g)] for row in near], 1)
    s = pick.sort(1).values
    return pick[(s[:, 1:] != s[:, :-1]).all(1)][:SETS]


def judge(r, share, loo, need, enough):
    """The prereg's rule for one group on one side."""
    size = r[0] >= 1.5 and r[1] > 1
    if not enough:
        return "undecided (too few pages)"
    if size and share > need and loo >= 1.25:
        return "PASSES"
    if size:
        return "ruled out: " + ("not specific" if share <= need else "one character carries it")
    return "ruled out" if r[2] < 1.5 else "undecided"


# ---------- start ----------
start_sha = sha()
hdr(f"D53 — what brings the cat, what the cat brings{'   [SMOKE: dummy cat ' + CATCH + ', dummy groups]' if SMOKE else ''}")
gate("G1 weights sha256 as recorded (start)", start_sha == SHA)
t5 = toy()
gate(f"G5 hand-made corpus: {t5[0]:.4f} (2.5 on paper), {t5[1]:.4f} (1.5), {t5[2]:.6f} (2.423077), {t5[3:]} ([1, 0, 0, 1])",
     abs(t5[0] - 2.5) < 1e-9 and abs(t5[1] - 1.5) < 1e-9 and abs(t5[2] - 2.4230769230769) < 1e-9 and t5[3:] == [1, 0, 0, 1])
if SMOKE and not os.path.exists(ODDS):
    stage1(SMOKE)
if not (os.path.exists(STORE) and os.path.exists(ODDS)):
    print("no corpus: run --write N first")
    sys.exit(1)
with gzip.open(STORE, "rt", encoding="utf8") as f:
    ids = torch.tensor([m.encode(json.loads(line)) for line in f])
odds = torch.load(ODDS).double()
N = len(ids)
X = ids[:, 1:]                                              # X[b, t] = the character written at step t
print(f"corpus: {N} poems, seeds {FIRST}..{FIRST + N - 1}, prompt ~, {LEN} characters each, temperature {TEMP}; {N * LEN} characters")
print("groups: " + "; ".join(f"{k} {' '.join(v)}" for k, v in GROUPS.items()))

isc = X == CAT
clear = (isc.long().cumsum(1) - isc.long()) == 0            # no cat before this step
H = odds * clear                                            # the chance that the first cat is written at this step
H1 = (isc & clear).double()                                 # the first cats she wrote
cat = isc.any(1)
free = ~cat
ncat = int(cat.sum())
cats = cat.nonzero()[:, 0]
at = H1[cats].argmax(1)

probe = [FIRST + (k * (N // 20 + 1)) % N for k in range(20)]
same = sum(poem(m, s) == m.decode(ids[s - FIRST].tolist()) for s in probe)
samec = sum(poem(m, FIRST + int(b)) == m.decode(ids[b].tolist()) for b in cats)
gate(f"G2 stock generate() writes the same poems: {same} of 20 spread over the corpus, {samec} of {ncat} cat poems", same == 20 and samec == ncat)
worst = worst_saved = 0.0
for s in probe:
    lp = m.forward(ids[s - FIRST][None, :LEN])[0]
    lp[:, 1] = -torch.inf
    p0 = (lp / TEMP).softmax(-1)[:, CAT]
    worst = max(worst, float((p0 - write([s])[1][0]).abs().max()))
    worst_saved = max(worst_saved, float(((p0 - odds[s - FIRST]).abs() / p0).max()))
gate(f"G3 odds of the cat equal stock forward()'s on 20 poems, all {LEN} steps: largest difference {worst:.1e}; the saved single-precision ones within {worst_saved:.1e} of their size",
     worst < 1e-9 and worst_saved < 1e-3)

hdr("1. HOW OFTEN A FIRST CAT COMES")
tot = float(H.sum())
se = float((H * (1 - H)).sum()) ** 0.5
gate(f"G4 first cats written {ncat}, expected from her odds {tot:.1f} (standard error {se:.1f}, {(ncat - tot) / se:+.2f} of them)",
     abs(ncat - tot) <= 4 * se)
per = H.sum(1)
ess = float(per.sum() ** 2 / per.pow(2).sum())
top = per.sort(descending=True).values
print(f"one cat poem in {N / ncat:.0f} poems written, one in {N / tot:.0f} by her odds")
print(f"effective number of poems behind the odds: {ess:.0f} (bar 40)")
print(f"the 1% of poems with the highest odds hold {float(top[:N // 100].sum() / tot):.1%} of all expected cats, the top 10% {float(top[:N // 10].sum() / tot):.1%}")
print(f"largest single chance at any step: {float(H.max()):.4f}; median chance per step {float(H.flatten()[::97].median()):.1e}")
w_t = H.sum(0)
print("first cats by place in the poem, share of the odds (characters 1-10, 11-20, ... 71-80): "
      + " ".join(f"{float(w_t[i:i + 10].sum() / tot):.1%}" for i in range(0, 80, 10)))
print("  the same for the written ones: " + " ".join(str(int(((at >= i) & (at < i + 10)).sum())) for i in range(0, 80, 10)))
enough_dice = ncat >= 40
print(f"written cats: {ncat}, bar 40: {'enough' if enough_dice else 'INCONCLUSIVE by the card'}")

# the page: place in the clause and in the stanza, for the stricter controls
mk = ISMARK[X]
last_mark = torch.nn.functional.pad(torch.where(mk, STEP + 1, 0).cummax(1).values, (1, 0))[:, :LEN]
last_wave = torch.nn.functional.pad(torch.where(X == 0, STEP + 1, 0).cummax(1).values, (1, 0))[:, :LEN]
since_mark, since_wave = STEP - last_mark, STEP - last_wave
cell = STEP * 24 + since_mark.clamp(max=5) * 4 + (since_wave >= 5).long() + (since_wave >= 10).long() + (since_wave >= 20).long()
CELLS = LEN * 24
cell_n = torch.bincount(cell[free].flatten(), minlength=CELLS)

hdr("2. BEFORE THE FIRST CAT: cat pages against cat-free pages cut at the same place")
G = {k: tab(v)[X] for k, v in GROUPS.items()}
G["words"] = ISWORD[X]
for k, v in VARIANTS.items():
    G[k] = tab(v)[X]
if not SMOKE:
    pair, bai = tab("髮頭絲")[X], X == ID["白"]
    pairs = torch.zeros_like(pair)
    pairs[:, 1:] = (bai[:, :-1] & pair[:, 1:]) | (pair[:, :-1] & bai[:, 1:])
    G["white-hair pairs"] = pairs
OD, DI = Ledger(N), Ledger(ncat)
col = {}                                                    # (group, window) -> column numbers: odds hit, odds expected, dice hit, dice expected
WINDOWS = {"all": {}, "near 10": {"K": 10}, "without the last character": {"skip": 1}, "last character": {"K": 1}}
for g in G:
    for w, kw in WINDOWS.items():
        if w != "all" and g not in GROUPS and g != "words":
            continue
        S = span(G[g], "before", **kw)
        mean = expected(S, free)
        col[g, w] = (OD.add((H * S).sum(1)), OD.add(H @ mean), DI.add((H1[cats] * S[cats]).sum(1)), DI.add(H1[cats] @ mean))
        if w == "all" and (g in GROUPS or g == "words"):
            cm = (torch.bincount(cell[free].flatten(), weights=S[free].flatten().double(), minlength=CELLS) / cell_n.clamp(min=1))[cell]
            col[g, "strict"] = (col[g, w][0], OD.add((H * cm).sum(1)))
            has = (S > 0).float()
            mean = expected(has, free)
            col[g, "any"] = (OD.add((H * has).sum(1)), OD.add(H @ mean), DI.add((H1[cats] * has[cats]).sum(1)), DI.add(H1[cats] @ mean))
ones = OD.add(per), DI.add(torch.ones(ncat))
OD.close()
DI.close()


def before(g, w="all", dice=False):
    L, i = (DI, 2) if dice else (OD, 0)
    a, b, c, d = *col[g, w][i:i + 2], *col["words", w][i:i + 2]
    return L((a, d), (c, b))


# G6: the odds handed to other poems
gp, gg = [], torch.Generator().manual_seed(SEED)
Sg = {g: span(G[g], "before") for g in [*GROUPS, "words"]}
mg = {g: expected(Sg[g], free) for g in Sg}
fi = free.nonzero()[:, 0]
for _ in range(20):
    Hp = H[fi[torch.randperm(len(fi), generator=gg)]]
    t = {g: (float((Hp * Sg[g][fi]).sum()), float((Hp @ mg[g]).sum())) for g in Sg}
    gp.append([ratio_of(t[g][0], t["words"][0], t[g][1], t["words"][1]) for g in GROUPS])
gp = torch.tensor(gp)
gate("G6 placebo, the odds handed to other poems, mean of 20: " + ", ".join(f"{g} {float(a):.3f}" for g, a in zip(GROUPS, gp.mean(0)))
     + f" (largest scatter of a single one {float(gp.std(0).max()):.3f})", SMOKE > 0 or bool(((gp.mean(0) - 1).abs() < 0.05).all()))
del Sg

# per character: weight on the pages before a first cat, and on the matched pages
step_freq = torch.bincount((STEP * NV + X[free]).flatten(), minlength=LEN * NV).view(LEN, NV).double() / int(free.sum())


def characters_before(rows):
    u = H[rows]
    u = u.sum(1, keepdim=True) - u.cumsum(1)                # weight of the character at step j: the odds of all later steps
    A = torch.bincount(X[rows].flatten(), weights=u.flatten(), minlength=NV)
    if len(rows) == N:
        return A, u.sum(0) @ step_freq
    f = rows[free[rows]]
    return A, u.sum(0) @ (torch.bincount((STEP * NV + X[f]).flatten(), minlength=LEN * NV).view(LEN, NV).double() / len(f))


A_b, B_b = characters_before(torch.arange(N))
used = torch.bincount(X[free].flatten(), minlength=NV).double()


def set_ratio(A, B, sets):
    return (A[sets].sum(-1) / A[ISWORD].sum()) / (B[sets].sum(-1) / B[ISWORD].sum())


def table(side, A, B, ratio, need_ess):
    """Bars (a) to (c) for the five groups."""
    res = {}
    for i, (g, s) in enumerate(GROUPS.items()):
        mem = torch.tensor([ID[c] for c in s])
        r = ratio(g)
        assert abs(float(set_ratio(A, B, mem)) - r[0]) < 1e-6 * r[0]
        rs = set_ratio(A, B, random_sets(used, mem.tolist(), SEED + i))
        share = float((rs < r[0]).double().mean())
        loo = [(float(set_ratio(A, B, mem[mem != x])), V[int(x)]) for x in mem]
        need = 0.95 if g == "aging" else 0.9875
        lo, hi = min(loo), max(loo)
        res[g] = dict(r=r, share=share, loo=lo, need=need, call=judge(r, share, lo[0], need, need_ess >= 40), rs=rs)
        away = r[0] <= 1 / 1.5 and r[2] < 1 and share < 1 - need and hi[0] <= 0.8
        print(f"{side} {g:8s} ratio {ci(r)}  larger than {share:.1%} of random sets (need {need:.2%}; middle {float(rs.median()):.2f}, 95th {float(rs.quantile(0.95)):.2f})"
              f"  weakest without one: {lo[0]:.2f} (no {lo[1]})  -> {res[g]['call']}{'  KEEPS AWAY' if away else ''}")
    return res


wt = [OD.sum[i] for i in col["words", "all"][:2]]
print(f"words on a page before a first cat: {float(wt[0] / per.sum()):.1f} by her odds, matched pages {float(wt[1] / per.sum()):.1f}; "
      f"before the written cats {float(DI.sum[col['words', 'all'][2]] / ncat):.1f}, matched {float(DI.sum[col['words', 'all'][3]] / ncat):.1f}\n")
print("share of the words:        before a first cat   matched pages   | written cats: group characters found / expected, cats with any")
for g in GROUPS:
    a, b, c, d = col[g, "all"]
    anyc = int(DI.cols[col[g, "any"][2]].sum())
    ew = float(DI.sum[d] * DI.sum[col["words", "all"][2]] / DI.sum[col["words", "all"][3]])
    print(f"  {g:8s}                {float(OD.sum[a] / wt[0]):.2%}                {float(OD.sum[b] / wt[1]):.2%}         | "
          f"{int(DI.sum[c])} / {ew:.1f}, in {anyc} of {ncat} (expected {float(DI.sum[col[g, 'any'][3]]):.1f})")
print("\nBY HER ODDS (these decide)")
BEF = table("before", A_b, B_b, before, ess)
SUB = min(N, 10_000)
A_s, B_s = characters_before(torch.arange(SUB))
print(f"\nthe first {SUB} poems alone (for crosscheck.py): expected cats {float(H[:SUB].sum()):.4f}; "
      + ", ".join(f"{g} {float(set_ratio(A_s, B_s, torch.tensor([ID[c] for c in s]))):.4f}" for g, s in GROUPS.items()))
print("\nBY THE CATS SHE WROTE (the check)")
fits = 0
for g in GROUPS:
    r = before(g, dice=True)
    if r[0] == 0:                                           # none found: 97.5% Poisson limit, a resample of zeros has no width
        r = (0.0, 0.0, 3.689 / float(DI.sum[col[g, "all"][3]] * DI.sum[col["words", "all"][2]] / DI.sum[col["words", "all"][3]]))
    fit = r[1] <= BEF[g]["r"][0] <= r[2]
    fits += fit
    print(f"dice   {g:8s} ratio {ci(r)}  {'contains' if fit else 'does NOT contain'} the odds' {BEF[g]['r'][0]:.2f}")
gate(f"the dice's intervals contain the odds' ratio for {fits} of 5 groups (4 needed)", fits >= 4 or SMOKE > 0)

print("\nthe same groups, other rulers (by her odds)")
print("            stricter controls     10 characters before    without the last one    pages with at least one")
for g in GROUPS:
    a, b = col[g, "strict"]
    c, d = col["words", "strict"]
    e, f = col[g, "any"][:2]
    print(f"  {g:8s}  {ci(OD((a, d), (c, b)))}    {ci(before(g, 'near 10'))}    {ci(before(g, 'without the last character'))}    {ci(OD((e,), (f,)))}"
          f"   ({float(OD.sum[e] / per.sum()):.1%} against {float(OD.sum[f] / per.sum()):.1%})")
print("\nvariants (by her odds)")
for g in list(VARIANTS) + ([] if SMOKE else ["white-hair pairs"]):
    print(f"  {g:26s} {ci(before(g))}")
print("\nL3. how much of the excess stands right before the cat")
for g in GROUPS:
    q = float(wt[0] / wt[1])
    ex = [float(OD.sum[col[g, w][0]] - OD.sum[col[g, w][1]] * q) for w in ("all", "last character")]
    a, b = (float(OD.sum[i] / per.sum()) for i in col[g, "last character"][:2])
    print(f"  {g:8s} excess {ex[0] / float(per.sum()):+.4f} characters per page, right before the cat {ex[1] / float(per.sum()):+.4f}"
          f" = {ex[1] / ex[0]:.0%}; it stands right before {a:.2%} of first cats, {b:.2%} of matched pages")

print("\nsingle members, before (by her odds): " + "  ".join(
    f"{c} {float(set_ratio(A_b, B_b, torch.tensor([ID[c]]))):.2f}" for s in GROUPS.values() for c in s))

# [recovery: controls that also share the character just before
hdr("2b. BEFORE THE FIRST CAT, CONTROLS MATCHED ON THE CHARACTER JUST BEFORE AS WELL (added before any result, after D52's 6.23 for 的)")
last = ids[:, :LEN]                                         # the character just before step t (at step 0 the opening ~)
LC = STEP * NV + last                                       # cell: place and last character
mates = torch.bincount(LC[free].flatten(), minlength=LEN * NV).double()[LC] - free[:, None].double()    # cat-free pages of the cell, without this one
Hm = H * (mates > 0)


def partners(S):
    """For every page the mean of S over the other cat-free pages cut at the same place that end on the same character."""
    s = torch.bincount(LC[free].flatten(), weights=S[free].flatten().double(), minlength=LEN * NV)
    return (s[LC] - S * free[:, None]) / mates.clamp(min=1)


def characters_partners(h):
    """Per character: weight on the pages (weighted by h), and on their partners (each page's weight shared out evenly among them)."""
    q = h / mates.clamp(min=1)
    w = (torch.bincount(LC.flatten(), weights=q.flatten(), minlength=LEN * NV)[LC] - q) * free[:, None]
    return [torch.bincount(X.flatten(), weights=(v.sum(1, keepdim=True) - v.cumsum(1)).flatten(), minlength=NV) for v in (h, w)]


DE, okc = last == ID["的"], mates[cats, at] > 0
OM, DM, mcol = Ledger(N), Ledger(ncat), {}
for g in G:
    S = span(G[g], "before")
    p = partners(S)
    mcol[g, "all"] = OM.add((Hm * S).sum(1)), OM.add((Hm * p).sum(1))
    if g not in GROUPS and g != "words":
        continue
    mcol[g, "after 的"] = OM.add((Hm * DE * S).sum(1)), OM.add((Hm * DE * p).sum(1))
    mcol[g, "elsewhere"] = OM.add((Hm * ~DE * S).sum(1)), OM.add((Hm * ~DE * p).sum(1))
    mcol[g, "dice"] = DM.add(S[cats, at] * okc), DM.add(p[cats, at] * okc)
    has = (S > 0).float()
    mcol[g, "any"] = OM.add((Hm * has).sum(1)), OM.add((Hm * partners(has)).sum(1))
    S = span(G[g], "before", K=10)
    mcol[g, "near 10"] = OM.add((Hm * S).sum(1)), OM.add((Hm * partners(S)).sum(1))
    S = span(G[g], "after")
    mcol[g, "dice after"] = DM.add(S[cats, at] * okc), DM.add(partners(S)[cats, at] * okc)
OM.close()
DM.close()


def before_m(g, w="all", L=None):
    (a, b), (c, d) = mcol[g, w], mcol["words", w]
    return (L or OM)((a, d), (c, b))


perm_ = Hm.sum(1)
essm = float(perm_.sum() ** 2 / perm_.pow(2).sum())
print(f"odds on pages with at least one partner {float(Hm.sum() / tot):.3%}, with at least 100 partners {float((Hm * (mates >= 100)).sum() / tot):.1%}; "
      f"effective number of poems {essm:.0f} (bar 40); written cats with a partner {int(okc.sum())} of {ncat}")
de0 = w_t @ DE[free].double().mean(0) / tot
print(f"right after 的 stand {float((H * DE).sum() / tot):.1%} of first cats by her odds, {int(DE[cats, at].sum())} of {ncat} written ones; {float(de0):.1%} of cat-free pages cut at the same places")
gq, dealt = torch.Generator().manual_seed(SEED + 2), []
lf, Hf = last[fi], Hm[fi]
Pf = {g: (span(G[g], "before")[fi], partners(span(G[g], "before"))[fi]) for g in [*GROUPS, "words"]}
for _ in range(10):
    Hp = torch.empty_like(Hf)
    for t in range(LEN):
        a, b = torch.randperm(len(fi), generator=gq), torch.randperm(len(fi), generator=gq)
        Hp[b[lf[b, t].argsort(stable=True)], t] = Hf[a[lf[a, t].argsort(stable=True)], t]
    v = {g: (float((Hp * x).sum()), float((Hp * y).sum())) for g, (x, y) in Pf.items()}
    dealt.append([ratio_of(v[g][0], v["words"][0], v[g][1], v["words"][1]) for g in GROUPS])
dealt = torch.tensor(dealt)
gate("placebo, the odds dealt out among pages of the same place and last character, mean of 10: "
     + ", ".join(f"{g} {float(a):.3f}" for g, a in zip(GROUPS, dealt.mean(0))) + f" (largest scatter of a single one {float(dealt.std(0).max()):.3f})",
     SMOKE > 0 or bool(((dealt.mean(0) - 1).abs() < 0.05).all()))
del Pf, Hp, Hf
A_m, B_m = characters_partners(Hm)
wm = [OM.sum[i] for i in mcol["words", "all"]]
print("\nshare of the words:        before a first cat   partners (same place, same last character)   | written cats: group characters found / expected")
for g in GROUPS:
    (a, b), (c, d), (e, f) = mcol[g, "all"], mcol[g, "dice"], mcol["words", "dice"]
    print(f"  {g:8s}                {float(OM.sum[a] / wm[0]):.2%}                {float(OM.sum[b] / wm[1]):.2%}                                      | "
          f"{int(DM.sum[c])} / {float(DM.sum[d] * DM.sum[e] / DM.sum[f]):.1f}")
print("\nBY HER ODDS, SAME PLACE AND SAME LAST CHARACTER (main test by the deviation of 10:14; the bars are the registered ones)")
BEM = table("same last character,", A_m, B_m, before_m, essm)
hs = Hm.clone()
hs[SUB:] = 0
A_s, B_s = characters_partners(hs)
print(f"\nthe first {SUB} poems alone with partners from the whole corpus (for crosscheck.py): "
      + ", ".join(f"{g} {float(set_ratio(A_s, B_s, torch.tensor([ID[c] for c in s]))):.4f}" for g, s in GROUPS.items()))
print("\nBY THE CATS SHE WROTE, SAME PLACE AND SAME LAST CHARACTER")
for g in GROUPS:
    r = before_m(g, "dice", DM)
    if r[0] == 0:
        (c, d), (e, f) = mcol[g, "dice"], mcol["words", "dice"]
        r = (0.0, 0.0, 3.689 / float(DM.sum[d] * DM.sum[e] / DM.sum[f]))
    print(f"dice, same last character, {g:8s} ratio {ci(r)}  {'contains' if r[1] <= BEM[g]['r'][0] <= r[2] else 'does NOT contain'} the odds' {BEM[g]['r'][0]:.2f}")
print("\nother rulers, same last character (by her odds)")
print("            pages that end on 的      all other pages         10 characters before    pages with at least one")
for g in GROUPS:
    a, b = mcol[g, "any"]
    print(f"  {g:8s}  {ci(before_m(g, 'after 的'))}    {ci(before_m(g, 'elsewhere'))}    {ci(before_m(g, 'near 10'))}    {ci(OM((a,), (b,)))}"
          f"   ({float(OM.sum[a] / Hm.sum()):.1%} against {float(OM.sum[b] / Hm.sum()):.1%})")
print("variants, same last character: " + "; ".join(f"{g} {ci(before_m(g))}" for g in list(VARIANTS) + ([] if SMOKE else ["white-hair pairs"])))
print("single members, same last character: " + "  ".join(
    f"{c} {float(set_ratio(A_m, B_m, torch.tensor([ID[c]]))):.2f}" for s in GROUPS.values() for c in s))
note("section 2b done")
# recovery]

hdr("3. AFTER THE CAT: twins, the same page written on with 貓, with her own next character, and with a rare word")
flat = H[:, :LEN - 1].flatten()
cum = flat.cumsum(0)
u = float(torch.rand(1, generator=torch.Generator().manual_seed(SEED), dtype=torch.float64))
pick = torch.searchsorted(cum, (torch.arange(TWINS, dtype=torch.float64) + u) * cum[-1] / TWINS).clamp(max=len(flat) - 1)
tb, tt = pick // (LEN - 1), pick % (LEN - 1)
census = {}
for line in open(SHEET, encoding="utf8"):
    p = line.rstrip("\n").split("\t")
    if not line.startswith("#") and len(p) > 2:
        census[p[0]] = int(p[1]) - 1                        # D17: the sheet is one too high per character
rare = sorted((c for c in V if ISWORD[ID[c]] and not INGROUP[ID[c]] and c != "貓" and c in census), key=lambda c: (census[c], ID[c]))[:40]
print(f"{TWINS} pages from {len(tb.unique())} poems; rare words ({census[rare[0]]} to {census[rare[-1]]} times in her training text): {''.join(rare)}")
gr = torch.Generator().manual_seed(SEED + 5)
force = {"CAT": torch.full((TWINS,), CAT), "OWN": torch.full((TWINS,), -1), "RARE": torch.tensor([ID[c] for c in rare])[torch.randint(40, (TWINS,), generator=gr)]}
ARM, NEXT = {}, {}
CACHE = ODDS.replace("odds", "twins")
if os.path.exists(CACHE) and torch.equal(torch.load(CACHE)["key"], torch.stack([tb, tt, force["RARE"]])):
    ARM, NEXT = (torch.load(CACHE)[k] for k in ("ARM", "NEXT"))
else:
    for a, f in force.items():
        o = [write_fast(range(TWIN0 + i, TWIN0 + min(i + BATCH, TWINS)), ids[tb[i:i + BATCH]], tt[i:i + BATCH] + 1, f[i:i + BATCH]) for i in range(0, TWINS, BATCH)]
        ARM[a], NEXT[a] = torch.cat([x[0] for x in o])[:, 1:], torch.cat([x[3] for x in o])
        note(f"twins {a} written")
    torch.save({"key": torch.stack([tb, tt, force["RARE"]]), "ARM": ARM, "NEXT": NEXT}, CACHE)
J = torch.arange(TWINS)
if not SMOKE:
    with open(os.path.join(RUN, "twins.jsonl.gz"), "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as f:
        for j in range(TWINS):                              # [seed of the random numbers, seed of the source poem, place of the exchanged character, texts]
            f.write((json.dumps([TWIN0 + j, FIRST + int(tb[j]), int(tt[j]) + 1] + [m.decode(ARM[a][j].tolist()) for a in ARM], ensure_ascii=False) + "\n").encode("utf8"))
# [recovery: the first run's twins survived the blackout; are they the same?
OLD = os.path.join(RUN, "twins-double.jsonl.gz")
if not SMOKE and os.path.exists(OLD):
    old_, new_ = (gzip.open(p, "rt", encoding="utf8").read().splitlines() for p in (OLD, os.path.join(RUN, "twins.jsonl.gz")))
    print(f"twins of the first run, saved before the blackout: {len(old_)} pages, {sum(a == b for a, b in zip(old_, new_))} of {len(new_)} the same as the ones written again here")
# recovery]
okp = all(bool(((ARM[a] == X[tb]) | (STEP >= tt[:, None])).all()) for a in ARM)
okf = bool((ARM["CAT"][J, tt] == CAT).all() and (ARM["OWN"][J, tt] != CAT).all() and (ARM["RARE"][J, tt] == force["RARE"]).all())
gate("twins share the page before, and differ in the character put there", okp and okf)
src, rank = tb.unique(return_inverse=True)
num = torch.bincount(rank).double()
ess_t = float(num.sum() ** 2 / num.pow(2).sum())
print(f"effective number of source poems: {ess_t:.0f} (bar 40); {float((LEN - 1 - tt).double().mean()):.1f} characters left to write on average")
TW = Ledger(len(src))
tcol = {}


def by_source(v):
    return torch.zeros(len(src), dtype=torch.float64).index_add_(0, rank, v.double())


TESTS = {**{g: tab(s) for g, s in GROUPS.items()}, "words": ISWORD, **{g: tab(s) for g, s in VARIANTS.items()}}
for g, tbl in TESTS.items():
    for w, kw in (("all", {}), ("near 10", {"K": 10})):
        for a in ARM:
            S = span(tbl[ARM[a]], "after", **kw)[J, tt]
            tcol[g, w, a] = TW.add(by_source(S))
            tcol[g, w, a, "any"] = TW.add(by_source(S > 0))
        S = span(tbl[X], "after", **kw)
        tcol[g, w, "free"] = TW.add(by_source(expected(S, free)[tt]))
        if w == "all" and (g in GROUPS or g == "words"):    # [recovery: cat-free pages with the same last character recovery]
            tcol[g, "partners"] = TW.add(by_source(partners(S)[tb, tt]))
    S = span(tbl[X], "before")
    tcol[g, "page"] = TW.add(by_source(S[tb, tt]))
    tcol[g, "page free"] = TW.add(by_source(expected(S, free)[tt]))
TW.close()


def after(g, a="CAT", b="OWN", w="all"):
    return TW((tcol[g, w, a], tcol["words", w, b]), (tcol["words", w, a], tcol[g, w, b]))


def characters_after(a, rows=None):
    mask = STEP > tt[:, None]
    if rows is not None:
        mask = mask & rows[:, None]
    return torch.bincount(ARM[a][mask], minlength=NV).double()


A_a, B_a = characters_after("CAT"), characters_after("OWN")
print("\nshare of the words:        after the cat   after her own character   after a rare word   cat-free pages at the same place   characters counted")
for g in GROUPS:
    s = [float(TW.sum[tcol[g, "all", a]] / TW.sum[tcol["words", "all", a]]) for a in ("CAT", "OWN", "RARE", "free")]
    print(f"  {g:8s}                {s[0]:.2%}           {s[1]:.2%}                    {s[2]:.2%}               {s[3]:.2%}"
          f"                              {int(TW.sum[tcol[g, 'all', 'CAT']])} / {int(TW.sum[tcol[g, 'all', 'OWN']])}")
print("\nTHE CAT'S PART: after the cat / after her own character on the same page (this decides)")
AFT = table("after", A_a, B_a, after, ess_t)

print("\nafter the cat / cat-free pages at the same place  =  the page's part  x  the cat's part   | and the cat against a rare word")
for g in GROUPS:
    print(f"  {g:8s} {ci(after(g, 'CAT', 'free'))}  =  {ci(after(g, 'OWN', 'free'))}  x  {ci(after(g))}   | {ci(after(g, 'CAT', 'RARE'))}"
          f"   (a rare word / her own character {ci(after(g, 'RARE', 'OWN'))})")
# [recovery
print(f"\nthe same against cat-free pages that also end on the same character ({int((mates[tb, tt] == 0).sum())} of {TWINS} pages have none): after the cat  =  the page's part  x  the cat's part")
for g in GROUPS:
    r = [TW((tcol[g, "all", a], tcol["words", "partners"]), (tcol["words", "all", a], tcol[g, "partners"])) for a in ("CAT", "OWN")]
    print(f"  same last character, {g:8s} {ci(r[0])}  =  {ci(r[1])}  x  {ci(after(g))}")
print("the cats she wrote, after them, against such pages: " + "; ".join(
    f"{g} {int(DM.sum[mcol[g, 'dice after'][0]])} found, ratio {ci(before_m(g, 'dice after', DM))}" for g in GROUPS))
# recovery]
print("\nafter against before in the same poems (twins), next to the same for cat-free pages")
for g in GROUPS:
    r1 = TW((tcol[g, "all", "CAT"], tcol["words", "page"]), (tcol["words", "all", "CAT"], tcol[g, "page"]))
    r0 = TW((tcol[g, "all", "free"], tcol["words", "page free"]), (tcol["words", "all", "free"], tcol[g, "page free"]))
    print(f"  {g:8s} {ci(r1)}   cat-free {ci(r0)}")
print("\nthe cats she wrote: after them, group characters found / expected from cat-free pages at the same place, and after / before")
DA = Ledger(ncat)
dcol = {}
for g in [*GROUPS, "words"]:
    S = span(G[g], "after")
    P = span(G[g], "before")
    dcol[g] = [DA.add(x) for x in ((H1[cats] * S[cats]).sum(1), H1[cats] @ expected(S, free), (H1[cats] * P[cats]).sum(1), H1[cats] @ expected(P, free))]
DA.close()
for g in GROUPS:
    a, b, p, q = dcol[g]
    c, d, pw, qw = dcol["words"]
    ew = float(DA.sum[b] * DA.sum[c] / DA.sum[d])
    print(f"  {g:8s} {int(DA.sum[a])} / {ew:.1f}, ratio {ci(DA((a, d), (c, b)))}; after / before {ci(DA((a, pw), (c, p)))} (cat-free {float(DA((b, qw), (d, q))[0]):.2f})")
print("\nother rulers (the cat's part): within 10 characters; share of pages with at least one")
for g in GROUPS:
    x, y = tcol[g, "all", "CAT", "any"], tcol[g, "all", "OWN", "any"]
    print(f"  {g:8s} {ci(after(g, w='near 10'))}    {ci(TW((x,), (y,)))}   ({float(TW.sum[x]) / TWINS:.1%} against {float(TW.sum[y]) / TWINS:.1%})")
print("variants (the cat's part): " + "; ".join(f"{g} {ci(after(g))}" for g in VARIANTS))
print("single members, after (the cat's part): " + "  ".join(
    f"{c} {float(set_ratio(A_a, B_a, torch.tensor([ID[c]]))):.2f} ({int(A_a[ID[c]])}/{int(B_a[ID[c]])})" for s in GROUPS.values() for c in s))

hdr("4. VERDICT")


def side_state(res):
    c = res["aging"]["call"]
    return "passes" if c == "PASSES" else "ruled out" if c.startswith("ruled out") else "undecided"


sb, sa = side_state(BEF), side_state(AFT)
others = [f"{g} {side}" for side, res in (("before", BEF), ("after", AFT)) for g in GROUPS if g != "aging" and res[g]["call"] == "PASSES"]
if sb == sa == "passes":
    verdict = "SUPPORTED"
elif "passes" in (sb, sa) or "undecided" in (sb, sa):
    verdict = "PARTIALLY SUPPORTED"
else:
    verdict = "REFUTED" if others else "NO STRUCTURE"
print(f"aging before the cat: {sb}; aging after the cat: {sa}; other groups that pass: {', '.join(others) or 'none'}")
print(f"PREREGISTERED VERDICT: {verdict}")
# [recovery: the same rule with the new controls before the cat
sbm = side_state(BEM)
othersm = [f"{g} {side}" for side, res in (("before", BEM), ("after", AFT)) for g in GROUPS if g != "aging" and res[g]["call"] == "PASSES"]
if sbm == sa == "passes":
    verdictm = "SUPPORTED"
elif "passes" in (sbm, sa) or "undecided" in (sbm, sa):
    verdictm = "PARTIALLY SUPPORTED"
else:
    verdictm = "REFUTED" if othersm else "NO STRUCTURE"
print(f"with the character before matched as well: aging before the cat: {sbm}; aging after the cat: {sa}; other groups that pass: {', '.join(othersm) or 'none'}")
print(f"VERDICT WITH THE CHARACTER BEFORE MATCHED: {verdictm}")
# recovery]

hdr("5. L1. DOES THE WORD CALL THE CAT? One word exchanged on a cat-free page, every word character tried in the same spot")
g1 = torch.Generator().manual_seed(SEED + 1)


def rnd(n):
    return int(torch.randint(n, (1,), generator=g1))


pages = []
while len(pages) < PAGES:
    t, b = int(torch.multinomial(w_t, 1, generator=g1)), int(fi[rnd(len(fi))])
    spots = [j for j in range(max(0, t - 10), t - 1) if ISWORD[X[b, j]]]
    if t >= 3 and ISWORD[X[b, t - 1]] and spots:
        pages.append((b, t, spots[rnd(len(spots))]))
WL = WORDS.tolist()
at_word = {c: i for i, c in enumerate(WL)}
LO = {s: torch.zeros(PAGES, len(WL), dtype=torch.float64) for s in "AB"}
for i, (b, t, j) in enumerate(pages):
    r1, page = Reader(1), ids[b:b + 1, :t + 1]
    for s, spot in (("A", j), ("B", t - 1)):                 # the word at step `spot` is character spot+1 of the page
        while r1.t < spot + 1:
            r1.step(page)
        q, many = r1.spread(len(WL), t + 1), page.repeat(len(WL), 1)
        many[:, spot + 1] = WORDS
        while q.t < t + 1:
            pr = q.step(many)
        LO[s][i] = pr[:, CAT].log()
gap = 0.0                                                    # the machinery against stock forward()
for i in range(5):
    b, t, j = pages[i]
    for s, spot in (("A", j), ("B", t - 1)):
        x0 = ids[b:b + 1, :t + 1].clone()
        x0[0, spot + 1] = WL[7 + 31 * i]
        lp = m.forward(x0)[0, -1]
        lp[1] = -torch.inf
        gap = max(gap, abs(float((lp / TEMP).softmax(-1)[CAT].log() - LO[s][i, 7 + 31 * i])))
gate(f"five exchanged pages, both spots, read by stock forward(): largest difference of the log odds {gap:.1e}", gap < 1e-9)
note("L1 done")
PL = Ledger(PAGES)
pcol, setshare = {}, {}
for s in "AB":
    L, P = LO[s], LO[s].exp()
    for i, (g, chars) in enumerate(GROUPS.items()):
        mem = [ID[c] for c in chars]
        f = used[mem] / used[mem].sum()
        near = [[at_word[c] for c in neighbours(used, x)] for x in mem]
        ref = torch.stack([L[:, n].mean(1) for n in near], 1) @ f
        pcol[s, g] = (L[:, [at_word[x] for x in mem]] @ f - ref).mean(), (L[:, [at_word[x] for x in mem]] @ f - ref)
        pcol[s, g, "mean"] = (PL.add(P[:, [at_word[x] for x in mem]] @ f), PL.add(torch.stack([P[:, n].mean(1) for n in near], 1) @ f))
        ml = L.mean(0)
        sets = random_sets(used, mem, SEED + 100 + i)
        pos = torch.full((NV,), -1)
        pos[WORDS] = torch.arange(len(WL))
        setshare[s, g] = float((ml[pos[sets]] @ f - float(ref.mean()) < float(pcol[s, g][0])).double().mean())
PL.close()
gb = torch.Generator().manual_seed(SEED)
draws = torch.randint(PAGES, (DRAWS, PAGES), generator=gb)
CALLS = {}
print("factor on her odds of 貓, against 20 words of the same frequency in the same spot (geometric mean over pages; in brackets the ratio of plain means)")
for s, name in (("A", "2 to 10 places before"), ("B", "right before")):
    for g in GROUPS:
        v = pcol[s, g][1]
        bs = v[draws].mean(1).sort().values
        r = tuple(math.exp(float(x)) for x in (v.mean(), bs[int(0.025 * DRAWS)], bs[int(0.975 * DRAWS)]))
        CALLS[s, g] = r[0] >= 1.25 and r[1] > 1 and setshare[s, g] > 0.95
        print(f"  {name:22s} {g:8s} {ci(r)}  larger than {setshare[s, g]:.1%} of random sets  ({ci(PL((pcol[s, g, 'mean'][0],), (pcol[s, g, 'mean'][1],)))})"
              f"  {'CALLS THE CAT' if CALLS[s, g] else ''}")


def per_word(s):
    """Factor of every word against its own 20 frequency neighbours."""
    ml = LO[s].mean(0)
    return {c: math.exp(float(ml[at_word[c]] - ml[[at_word[x] for x in neighbours(used, c)]].mean())) for c in WL if used[c] >= 500 * N / 300_000}


for s, name in (("A", "2 to 10 places before"), ("B", "right before")):
    pw = sorted(per_word(s).items(), key=lambda x: -x[1])
    print(f"strongest callers, {name}: " + "  ".join(f"{V[c]} {x:.2f}" for c, x in pw[:25]))
    print(f"weakest, {name}: " + "  ".join(f"{V[c]} {x:.2f}" for c, x in pw[-15:]))
    print("  group members: " + "  ".join(f"{c} {math.exp(float(LO[s].mean(0)[at_word[ID[c]]] - LO[s].mean(0)[[at_word[x] for x in neighbours(used, ID[c])]].mean())):.2f}"
                                          for g in GROUPS.values() for c in g))

hdr("6. L2. THE CAT, OR ANY RARE WORD?")
for g in GROUPS:
    r = after(g, "CAT", "RARE")
    if AFT[g]["call"] == "PASSES":
        print(f"  {g}: cat / rare word {ci(r)} -> {'the cat' + chr(39) + 's own' if r[1] > 1 else 'any rare word does it'}")
if not any(AFT[g]["call"] == "PASSES" for g in GROUPS):
    print("  no group passes after the cat; the ratios are in section 3")

hdr("7. S2. IF NOBODY PICKS THE GROUPS")
theme = {}
for line in open(THEMES, encoding="utf8"):
    if not line.startswith("#"):
        a, b = line.rstrip("\n").split("\t")[:2]
        theme[int(a)] = b
rows = {r: [] for r in range(96)}
for line in open(SHEET, encoding="utf8"):
    p = line.rstrip("\n").split("\t")
    if not line.startswith("#") and len(p) > 2 and p[0] in ID and ISWORD[ID[p[0]]]:
        for r in p[2].split(","):
            if r:
                rows[int(r)].append(ID[p[0]])
odd = torch.arange(N) % 2 == 0
halves_b = [characters_before(h.nonzero()[:, 0]) for h in (odd, ~odd)]
halves_a = [(characters_after("CAT", h[tb]), characters_after("OWN", h[tb])) for h in (odd, ~odd)]


def ranking(name, halves, whole, keep, k=20):
    def one(s):
        return [float(set_ratio(A, B, torch.tensor(s))) for A, B in halves] + [float(set_ratio(*whole, torch.tensor(s)))]
    ch = [(one([c]), V[c]) for c in WL if keep(c)]
    rw = [(one(r), f"{i} {theme[i]}") for i, r in rows.items() if r and sum(float(whole[1][c]) for c in r) > 0]
    for what, L, kk in (("characters", ch, k), ("rows of the sheet", rw, 8)):
        up = sorted(L, key=lambda x: -min(x[0][:2]))[:kk]
        dn = sorted(L, key=lambda x: max(x[0][:2]))[:kk]
        print(f"{name}, {what}, highest: " + "  ".join(f"{n} {r[2]:.2f}" for r, n in up))
        print(f"{name}, {what}, lowest: " + "  ".join(f"{n} {r[2]:.2f}" for r, n in dn))
    return len(ch)


n1 = ranking("before the cat", halves_b, (A_b, B_b), lambda c: used[c] >= 500 * N / 300_000)
n2 = ranking("after the cat (the cat's part)", halves_a, (A_a, B_a), lambda c: A_a[c] + B_a[c] >= 200)
# [recovery
ranking("before the cat, same last character", [characters_partners(Hm * h[:, None]) for h in (odd, ~odd)], (A_m, B_m), lambda c: used[c] >= 500 * N / 300_000)
# recovery]
print(f"(ranked by the weaker of two halves of the seeds; {n1} and {n2} characters used often enough)")
prev = torch.bincount(ids[:, :LEN].flatten(), weights=H.flatten(), minlength=NV) / tot
prev0 = w_t @ (torch.bincount((STEP * NV + ids[free][:, :LEN]).flatten(), minlength=LEN * NV).view(LEN, NV).double() / int(free.sum())) / tot
top_ = prev.sort(descending=True).indices[:25]
print("right before a first cat (share of first cats / share of matched pages): " + "  ".join(f"{show([c])} {float(prev[c]):.1%}/{float(prev0[c]):.1%}" for c in top_))
for a in ("CAT", "OWN", "RARE"):
    p = NEXT[a].mean(0)
    print(f"right after {a}: " + "  ".join(f"{show([c])} {float(p[c]):.1%}" for c in p.sort(descending=True).indices[:15]))

hdr("8. S3, S4, EXAMPLES")
for a in ("CAT", "OWN", "RARE"):
    c0 = ARM[a][J, tt]
    back = (ARM[a] == c0[:, None]) & (STEP > tt[:, None])
    w = ISWORD[c0] | (c0 == CAT)
    print(f"the character put there comes back later in {float(back.any(1)[w].double().mean()):.1%} of the {a} pages, {float(back.sum(1)[w].double().mean()):.2f} times on average"
          + (f" ({int(w.sum())} pages where it is a word)" if a == "OWN" else ""))
print(f"another cat after a written first cat: {int((isc[cats].sum(1) > 1).sum())} of {ncat} poems, {int(isc.sum())} cats in all")
gl = torch.Generator().manual_seed(SEED + 9)
Sa, Sw = span(G["aging"], "before"), span(G["words"], "before")
ma, mw = expected(Sa, free), expected(Sw, free)
for n in (15, 40):
    t = torch.multinomial(w_t, 10_000 * n, replacement=True, generator=gl)
    b = fi[torch.randint(len(fi), (10_000 * n,), generator=gl)]
    r = ratio_of(Sa[b, t].view(-1, n).sum(1), Sw[b, t].view(-1, n).sum(1), ma[t].view(-1, n).sum(1), mw[t].view(-1, n).sum(1))
    print(f"luck: of 10000 samples of {n} cat-free pages, {float((r >= 1.5).double().mean()):.1%} reach an aging ratio of 1.5, {float((r <= 1 / 1.5).double().mean()):.1%} fall to 1/1.5 or below")
print("the written cats, lowest seeds first (12 characters before and after):")
for b, t in zip(cats.tolist(), at.tolist()):
    print(f"  {FIRST + b}  character {t + 1:2d}  {show(ids[b, max(0, t + 1 - 12):t + 1])} [{CATCH}] {show(ids[b, t + 2:t + 14])}")
if not SMOKE:
    with open(os.path.join(RUN, "cats.tsv"), "w", encoding="utf8") as f:
        f.write("# every poem of this run with a 貓: seed, place of the first 貓 (1 = first character after the opening ~), poem (⏎ = line break, ␣ = space)\n")
        for b, t in zip(cats.tolist(), at.tolist()):
            f.write(f"{FIRST + b}\t{t + 1}\t{show(ids[b])}\n")
print("whole poems, the six lowest seeds:")
for b in cats[:6].tolist():
    print(f"  {FIRST + b}  {show(ids[b])}")

hdr("9. S5. CATS KNOWN BEFORE THIS RUN: saved default-setting poems of six earlier runs, counted the same way (exploratory ground)")
KNOWN = (("D08", "20261224-wave2-D08/corpus-fresh.jsonl.gz", 1001), ("D26", "20261224-wave4-D26/corpus.jsonl.gz", 26_000_001),
         ("D40", "20261224-wave5-D40/corpus.jsonl.gz", 40_000_001), ("D41", "20261224-wave5-D41/corpus.jsonl.gz", 41_000_001),
         ("D42", "20261224-wave5-D42/poems-on.jsonl.gz", 4_200_001), ("D42", "20261224-wave5-D42/poems-fresh-on.jsonl.gz", 4_210_001),
         ("D47", "20261224-wave6-D47/poems-fresh-on.jsonl.gz", 4_700_001))


def written(Y):
    """First cats written in the poems Y (n, 80): per side and group (found, expected, ratio with interval)."""
    ic = Y == CAT
    fr, who = ~ic.any(1), ic.any(1).nonzero()[:, 0]
    one = (ic & (ic.long().cumsum(1) == 1)).double()[who]
    res = {}
    for side in ("before", "after"):
        L, c = Ledger(len(who)), {}
        for g, tbl in [*((g, tab(s)) for g, s in GROUPS.items()), ("words", ISWORD)]:
            S = span(tbl[Y], side)
            c[g] = L.add((one * S[who]).sum(1)), L.add(one @ expected(S, fr))
        L.close()
        (a, b) = c["words"]
        for g in GROUPS:
            x, y = c[g]
            res[side, g] = int(L.sum[x]), float(L.sum[y] * L.sum[a] / L.sum[b]), L((x, b), (a, y))
    return len(who), res


old = []
for d, f, s0 in KNOWN:
    with gzip.open(os.path.join(LANE, "runs", f), "rt", encoding="utf8") as fh:
        t = [json.loads(line) for line in fh]
    ok = all(poem(m, s0 + i) == t[i] for i in (0, len(t) // 2, len(t) - 1))
    print(f"  {d}: {len(t)} poems, seeds {s0}..{s0 + len(t) - 1}; first, middle and last are stock's: {ok}; with a cat: {sum(CATCH in x for x in t)}{'' if ok else '  LEFT OUT'}")
    old += t if ok else []
Y = torch.tensor([m.encode(t) for t in old])[:, 1:]
for name, Z in (("known cats", Y), ("known and new cats together", torch.cat([X, Y]))):
    n, res = written(Z)
    print(f"{name}: {n} in {len(Z)} poems (one in {len(Z) / n:.0f})")
    for side in ("before", "after"):
        print(f"  {side:6s} " + "; ".join(f"{g} {a} found, {b:.1f} expected, {ci(r)}" for g, (a, b, r) in ((g, res[side, g]) for g in GROUPS)))

hdr("END")
gate("G1 weights sha256 unchanged (end)", sha() == SHA)
print(f"verdict: {verdict}, with the character before matched {verdictm}; {time.time() - T0:.0f} s for this script")
note(f"stage 2 done, verdict {verdict if not SMOKE else '(smoke)'}")
