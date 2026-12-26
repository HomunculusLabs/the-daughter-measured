"""D40 — the addressee: 你 妳 汝 君 (run 20261224-wave5-D40).

Preregistered in PREREG.md beside this file. Every number the brief quotes is printed here.

  nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python analyze.py 2>/dev/null | tee output.txt

D40_SMOKE=1 runs the same code on 500 poems of other seeds, only to find crashes.
"""
import gzip
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import Counter

sys.dont_write_bytecode = True  # wave worker: leave nothing outside this run dir
RUN = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.dirname(RUN)
sys.path.insert(0, os.path.dirname(RUNS))
from tools.common import WDIR, load, poem  # noqa: E402

import torch  # noqa: E402
from daughter import rms_norm  # noqa: E402

torch.set_grad_enabled(False)
T0 = time.time()
SMOKE = bool(os.environ.get("D40_SMOKE"))
SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
SEED, TEMP, WIN = 20261224, 0.85, 5
BOOT, SHUFFLES, PER, CHUNK = (50, 200, 2, 5) if SMOKE else (2000, 10000, 10, 100)
MAIN = ("smoke.gz", 40900001, 500) if SMOKE else ("corpus.jsonl.gz", 40000001, 20000)
D08, D12, D15, D18, D26, D30 = (os.path.join(RUNS, "20261224-" + r) for r in (
    "wave2-D08", "wave2-D12", "wave2-D15", "wave3-D18", "wave4-D26", "wave4-D30"))

m = load(threads=1)
V, N, ID = m.vocab, len(m.vocab), m.id
D = m.W["descriptors"]
TILDE, STAR, YOU = ID["~"], ID["＊"], ID["你"]


def of(s):
    return torch.tensor([ID[c] for c in s])


FOUR_S, MARKED = "你妳汝君", "妳汝君"
BREAK_S = "~。，？！\n "
OLD_S, OLDALL_S, STRICT_S = "何亦未之無猶兮吾侯昔", "何亦未之無猶兮吾侯昔也誰今", "之兮吾亦猶"
NEW_S = "的了著嗎呢吧啊呀啦嘛麼們這那裡裏在是"
LOVING_S = "愛想喜思疼念親戀吻"
LOVE6_S = "愛疼戀吻親情"
TENDER4, OTHER4 = "愛疼", "唱喚"
FOUR, BREAK = of(FOUR_S), of(BREAK_S)
HAN = torch.tensor([i for i in range(N) if V[i] not in BREAK_S + "＊"])


def show(i):
    return {"\n": "⏎", " ": "␣"}.get(V[int(i)], V[int(i)])


def text(ids_):
    return "".join(show(i) for i in ids_)


def hdr(s):
    print("\n" + "=" * 100 + f"\n{s}\n" + "=" * 100)


def blocked(why):
    print(f"BLOCKED: {why}")
    sys.exit(1)


def pc(x, d=1):
    return f"{100 * x:.{d}f}%"


def two(x):
    return f"{x:.2f}"


def span(ci, f=pc):
    return f"[{f(ci[0])}, {f(ci[1])}]"


def quant(xs):
    q = torch.tensor(xs, dtype=torch.float64)
    return float(q.quantile(0.025)), float(q.quantile(0.975))


def over(a, b):
    return a / b if b else float("nan")


def holds(b):
    return "HOLDS" if b else "FAILS"


def log(s):
    print(f"{time.time() - T0:.0f} s  {s}", file=sys.stderr, flush=True)


# ---------- the generator (D08's) ----------
HALF, SCALE = m.c["width"] // 2, m.c["width"] ** 0.5
HEADS = [f"layers.{l}.heads.{h}" for l in range(m.c["layers"]) for h in range(m.c["heads"])]


def fast_poems(seeds, n=80, temp=TEMP):
    """generate("~", n, temp, seed) for many seeds at once, keeping keys and values.
    Same arithmetic as daughter.py, one position at a time; valid while n < 128."""
    B, W_ = len(seeds), m.W
    gens = [torch.Generator().manual_seed(s) for s in seeds]
    out = torch.zeros(B, n + 1, dtype=torch.long)
    keys = {k: torch.zeros(B, n, 2 * HALF, dtype=torch.float64) for k in HEADS + ["pointer"]}
    vals = {k: torch.zeros(B, n, 2 * HALF, dtype=torch.float64) for k in HEADS}
    before = {k: torch.zeros(B, HALF, dtype=torch.float64) for k in keys}

    def score(h, name, index, t):
        k = h @ W_[name + ".k"].T
        keys[name][:, t, :HALF], keys[name][:, t, HALF:] = before[name], k[:, HALF:]
        before[name] = k[:, :HALF]
        q = h @ W_[name + ".q"].T
        return (keys[name][:, :t + 1] @ q[:, :, None])[:, :, 0] / SCALE + W_[f"position.{index}"][t, :t + 1]

    for t in range(n):
        x = m.embed[out[:, t]]
        for l in range(m.c["layers"]):
            h, add = rms_norm(x), 0
            for i in range(m.c["heads"]):
                name = f"layers.{l}.heads.{i}"
                a = score(h, name, i, t).softmax(-1)
                vals[name][:, t] = h @ W_[name + ".v"].T
                add = add + (a[:, None] @ vals[name][:, :t + 1])[:, 0] @ W_[name + ".o"].T
            x = x + add
            x = x + (rms_norm(x) @ W_[f"layers.{l}.first"].T).relu() @ W_[f"layers.{l}.second"].T
        x = rms_norm(x)
        both = torch.cat([x @ m.unembed.T + W_["bias"][t], score(x, "pointer", m.c["heads"], t)], -1).softmax(-1)
        lp = both[:, :N].scatter_add(1, out[:, :t + 1], both[:, N:]).log()
        lp[:, 1] = -torch.inf
        pr = (lp / temp).softmax(-1)
        for b in range(B):
            out[b, t + 1] = torch.multinomial(pr[b], 1, generator=gens[b])
    return out


def read_file(path, count=None):
    with gzip.open(path, "rt", encoding="utf8") as f:
        rows = [json.loads(x) if x[0] == '"' else x.rstrip("\n").replace("⏎", "\n") for x in f]
    M = torch.tensor([m.encode(x) for x in rows[:count]])
    assert M.shape[1] == 81 and not bool((M == STAR).any())
    return M


def write_main():
    name, first, count = MAIN
    path = os.path.join(RUN, name)
    if not os.path.exists(path):
        made = []
        for s in range(first, first + count, 250):
            made.append(fast_poems(list(range(s, s + 250))))
            log(f"{s + 250 - first} poems written")
        with open(path + ".part", "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as f:
            for r in torch.cat(made).tolist():
                f.write((json.dumps(m.decode(r), ensure_ascii=False) + "\n").encode("utf8"))
        os.replace(path + ".part", path)
    M = read_file(path)
    assert len(M) == count
    return M


class Corpus:
    """Poems with, for every position, the passage it is in and its place there."""

    def __init__(self, M):
        self.M, self.P = M, len(M)
        self.seg = (M == TILDE).cumsum(1)                       # passage number; a `~` belongs to what it opens
        at = torch.arange(81).expand_as(M)
        self.last = torch.where(M == TILDE, at, 0).cummax(1).values
        self.place = at - self.last                             # 1 = first character after the `~`
        self.member = torch.isin(M, FOUR)
        c = self.member.long().cumsum(1)
        self.earlier = c - c.gather(1, self.last) - self.member.long()  # members of the four before it in the passage

    def occ(self, c, first=False):
        """Poem and position of every c she wrote (first = only if no other of the four came before it)."""
        hit = self.M == c
        hit[:, 0] = False
        if first:
            hit &= self.earlier == 0
        return hit.nonzero(as_tuple=True)

    def near(self, S, w=WIN):
        """True where a member of S stands within w characters, in the same passage."""
        hit, out = torch.isin(self.M, S), torch.zeros_like(self.member)
        for k in range(1, w + 1):
            same = self.seg[:, k:] == self.seg[:, :-k]
            out[:, k:] |= hit[:, :-k] & same
            out[:, :-k] |= hit[:, k:] & same
        return out


class Table:
    """Per-poem sums, so that every share and its interval come from the same resamples."""

    def __init__(self, P):
        self.P, self.names, self.cols = P, [], []

    def add(self, name, poems, w=None):
        w = torch.ones(len(poems), dtype=torch.float64) if w is None else w.double()
        self.names.append(name)
        self.cols.append(torch.zeros(self.P, dtype=torch.float64).index_add_(0, poems, w))

    def sums(self):
        return dict(zip(self.names, torch.stack(self.cols, 1).sum(0).tolist()))

    def ci(self, *fns):
        g, M = torch.Generator().manual_seed(SEED), torch.stack(self.cols, 1)
        res = [[] for _ in fns]
        for _ in range(BOOT):
            w = torch.bincount(torch.randint(self.P, (self.P,), generator=g), minlength=self.P).double()
            s = dict(zip(self.names, (w @ M).tolist()))
            for r, f in zip(res, fns):
                r.append(f(s))
        return [quant(r) for r in res]


def odds(lp):
    lp = lp.clone()
    lp[..., STAR] = -torch.inf
    return (lp / TEMP).softmax(-1)


# ---------- gates and corpora ----------
hdr("0. GATES AND CORPORA")


def sha256():
    return hashlib.sha256(open(os.path.join(WDIR, "model.safetensors"), "rb").read()).hexdigest()


if sha256() != SHA:
    blocked("weights sha256 mismatch")
print(f"gate: weights sha256 {SHA[:8]}...{SHA[-5:]} OK")
row = {r: "".join(V[i] for i in range(N) if float(D[r, i]) > 0.3) for r in (3, 10, 11, 79, 85)}
VERBS = [i for i in range(N) if V[i] in row[79]]
LOVING = [i for i in VERBS if V[i] in row[10] + row[11]]
OTHERS = [i for i in VERBS if i not in LOVING]
if not (set(row[3]) == set(FOUR_S) and set(row[85]) == set(OLDALL_S + "汝君") and {V[i] for i in LOVING} == set(LOVING_S)
        and len(VERBS) == 48):
    blocked("the table's rows are not the sets of the preregistration")
print(f"gate: the sets come from the table: row 3 {row[3]}; loving verbs {text(LOVING)}; {len(OTHERS)} other verbs {text(OTHERS)} OK")
with open(os.path.join(D08, "corpus.jsonl"), encoding="utf8") as f:
    stock = [json.loads(x) for x in f][:250]
same = sum(m.decode(a.tolist()) == r["text"] for a, r in zip(fast_poems([r["seed"] for r in stock]), stock))
if same != 250:
    blocked(f"the cached generator reproduces only {same} of 250 of D08's stock poems")
print("gate: cached generator reproduces 250 of 250 of D08's stock poems, character for character OK")
C = Corpus(write_main())
probe = [(k * 997) % C.P for k in range(20)]
hits = sum(poem(m, MAIN[1] + k) == m.decode(C.M[k].tolist()) for k in probe)
if hits != 20:
    blocked(f"only {hits} of 20 poems of the new range match the stock generator")
print("gate: 20 of 20 poems of the new range match the stock generator OK")
few = 300 if SMOKE else None
C26 = Corpus(read_file(os.path.join(D26, "corpus.jsonl.gz"), None))
got = []
for ch in "疼愛":
    n = C26.M[:, 2:][C26.M[:, 1:80] == ID[ch]]
    got.append(pc(float((n == YOU).double().mean())))
if got != ["69.9%", "68.5%"]:
    blocked(f"你 after 疼 and 愛 on D26's corpus: {got}")
print(f"gate: anchors on D26's corpus, 你 after 疼 {got[0]}, after 愛 {got[1]} OK")
older = [read_file(os.path.join(D08, "corpus-fresh.jsonl.gz"), few), C26.M[:few],
         read_file(os.path.join(D30, "corpus-on.txt.gz"), few)]
COLD = Corpus(torch.cat(older))
WARM = Corpus(read_file(os.path.join(D26, "corpus-t1.jsonl.gz"), few))
OFF = Corpus(read_file(os.path.join(D30, "corpus-off.txt.gz"), few))
ALL = Corpus(torch.cat([C.M, COLD.M]))
print(f"main corpus: {C.P} new poems, seeds {MAIN[1]}..{MAIN[1] + MAIN[2] - 1}, `~`, temp {TEMP}, {C.P * 80} characters she wrote")
print(f"older corpora: {COLD.P} poems (D08, D26, D30); all together {ALL.P}; at temperature 1.0: {WARM.P} (D26); pointer off: {OFF.P} (D30)")
print(f"brackets below: 95% intervals from {BOOT} resamples of whole poems (in T2b of places, one per poem)")
log("corpora read")

# ---------- one pass over the main corpus ----------
Q4 = torch.zeros(C.P, 80, 4, dtype=torch.float64)  # her odds for each of the four after every position
PS = torch.zeros(C.P, 80, dtype=torch.float64)     # raw odds of ＊
V4 = torch.zeros(C.P, 80, 4, dtype=torch.float64)  # the vocabulary's part of the four, copies taken out (X3)
for a in range(0, C.P, 50):
    ids, cache = C.M[a:a + 50, :80], {}
    lp = m.forward(ids, cache)
    PS[a:a + 50] = lp[..., STAR].exp()
    Q4[a:a + 50] = odds(lp)[..., FOUR]
    for j, c in enumerate(FOUR.tolist()):
        V4[a:a + 50, :, j] = lp[..., c].exp() - (cache["copy"] * (ids == c)[:, None, :]).sum(-1)
    if a % 5000 == 0:
        log(f"{a} poems read")

# ---------- T1 ----------
hdr("1. PRIMARY — T1, T2, T3 AND THE VERDICT")


def usage(K, first=False):
    tb = Table(K.P)
    for ch in FOUR_S:
        tb.add(ch, K.occ(ID[ch], first)[0])
    return tb


def share(ch):
    return lambda s: over(s[ch], sum(s[x] for x in FOUR_S))


u1 = usage(C)
s1 = u1.sums()
all4 = sum(s1.values())
c1 = u1.ci(*(share(ch) for ch in FOUR_S))
T1 = share("你")(s1) >= 0.80
print(f"T1 你 is the everyday one: {int(all4)} times she wrote one of the four; share " + ", ".join(
    f"{ch} {pc(share(ch)(s1), 2)} {span(c, lambda x: pc(x, 2))}" for ch, c in zip(FOUR_S, c1)))
print("   counts " + ", ".join(f"{ch} {int(s1[ch])}" for ch in FOUR_S)
      + f"; needs 你 >= 80% -> {holds(T1)}   (dispatch's 妳 < 2%, no weight: {holds(share('妳')(s1) < 0.02)})")

# ---------- T2a ----------


def after_verbs(K, Q, first=False):
    """Her odds for the four right after each of the queue's verbs, summed per poem, and what really followed."""
    tb = Table(K.P)
    for w in TENDER4 + OTHER4:
        hit = K.M[:, :80] == ID[w]
        hit[:, 0] = False
        if first:
            hit &= K.earlier[:, :80] == 0
        i, t = hit.nonzero(as_tuple=True)
        nxt = K.M[i, t + 1]
        tb.add(w + "_n", i)
        for j, ch in enumerate(FOUR_S):
            if Q is not None:
                tb.add(w + ch, i, Q[i, t, j])
            tb.add(w + "#" + ch, i, nxt == ID[ch])
    return tb


def vshare(w, ch, tag=""):
    return lambda s: over(s[w + tag + ch], sum(s[w + tag + x] for x in FOUR_S))


def up(ch, tag=""):
    return lambda s: over(min(vshare(w, ch, tag)(s) for w in TENDER4), max(vshare(w, ch, tag)(s) for w in OTHER4))


def down(ch, tag=""):
    return lambda s: over(max(vshare(w, ch, tag)(s) for w in TENDER4), min(vshare(w, ch, tag)(s) for w in OTHER4))


def direction_a(s, ch, tag=""):
    return 1 if up(ch, tag)(s) >= 1.5 else -1 if down(ch, tag)(s) <= 1 / 1.5 else 0


WORD = {1: "up, more of it after love", -1: "down, less of it after love", 0: "no"}
u2 = after_verbs(C, Q4)
s2 = u2.sums()
print("\nT2a which 'you' after the queue's four verbs (her odds, averaged over every time she wrote the verb; # = really followed)")
cs = iter(u2.ci(*(vshare(w, ch) for w in TENDER4 + OTHER4 for ch in FOUR_S)))
for w in TENDER4 + OTHER4:
    n = s2[w + "_n"]
    print(f"   after {w} (n {int(n)}): the four {pc(sum(s2[w + ch] for ch in FOUR_S) / n)} of the time (你 {pc(s2[w + '你'] / n)}, "
          + ", ".join(f"{ch} {pc(s2[w + ch] / n, 2)}" for ch in MARKED) + ")   share of the four: " + ", ".join(
              f"{ch} {pc(vshare(w, ch)(s2), 2)} {span(next(cs), lambda x: pc(x, 2))}" for ch in FOUR_S)
          + "   # " + " ".join(f"{ch} {int(s2[w + '#' + ch])}" for ch in FOUR_S))
c2 = u2.ci(*(f(ch) for ch in MARKED for f in (up, down)))
DA = {ch: direction_a(s2, ch) for ch in MARKED}
for j, ch in enumerate(MARKED):
    print(f"   {ch}: lower of 愛 疼 over higher of 唱 喚 {two(up(ch)(s2))} {span(c2[2 * j], two)} (needs >= 1.50); higher of 愛 疼 over "
          f"lower of 唱 喚 {two(down(ch)(s2))} {span(c2[2 * j + 1], two)} (needs <= 0.67) -> {WORD[DA[ch]]}")
log("T2a done")

# ---------- T2b ----------
print("\nT2b the same page, another verb")


def draw(member_after, seed):
    """Up to PER places per verb where one of `member_after` follows it, one place per poem."""
    g, used, out = torch.Generator().manual_seed(seed), set(), []
    cand = {v: ((C.M[:, 2:80] == v) & torch.isin(C.M[:, 3:81], member_after)).nonzero() for v in VERBS}
    for v in sorted(VERBS, key=lambda v: (len(cand[v]), v)):
        k = 0
        for o in torch.randperm(len(cand[v]), generator=g).tolist():
            p, t = int(cand[v][o, 0]), int(cand[v][o, 1]) + 2
            if p not in used and k < PER:
                used.add(p)
                out.append((p, t, v))
                k += 1
    return out


places = draw(FOUR, SEED)
FRONTS = VERBS + [STAR]
q4 = torch.zeros(len(places), len(FRONTS), 4, dtype=torch.float64)
worst = 0.0
for a, (p, t, _) in enumerate(places):
    batch = C.M[p, :t + 1].repeat(len(FRONTS), 1)
    batch[:, -1] = torch.tensor(FRONTS)
    lp = m.forward(batch)[:, -1]
    if a < 3:
        worst = max([worst] + [float((m.forward(batch[r:r + 1])[0, -1] - lp[r]).abs().max()) for r in (0, 7, 48)])
        if worst > 1e-9:
            blocked(f"a swapped batch differs from single forwards by {worst:.1e}")
    q4[a] = odds(lp)[:, FOUR]
print("gate: a swapped batch gives the same odds as single forwards (within 1e-9) OK")
of_verb = {v: sum(x[2] == v for x in places) for v in VERBS}
print(f"   {len(places)} places, one per poem; {sum(of_verb[v] for v in LOVING)} where a loving verb stood, "
      f"{sum(of_verb[v] for v in OTHERS)} another; verbs with fewer than {PER}: "
      + (" ".join(f"{show(v)} {of_verb[v]}" for v in VERBS if of_verb[v] < PER) or "none"))
total4 = q4.sum(-1).mean(0)
keep = [k for k in range(len(VERBS)) if float(total4[k]) >= 0.05]
lov = torch.tensor([FRONTS[k] in LOVING for k in keep])
print(f"   {len(keep)} of {len(VERBS)} verbs take a 'you' at least 5% of the time: {int(lov.sum())} loving "
      f"[{text(FRONTS[k] for k in keep if FRONTS[k] in LOVING)}], {int((~lov).sum())} other [{text(FRONTS[k] for k in keep if FRONTS[k] in OTHERS)}]")
L = (q4 / q4[..., :1]).log()[:, :, 1:]                         # ln(odds of the form / odds of 你): place, verb, form
Lk = L[:, keep]
g = torch.Generator().manual_seed(SEED)
perm = torch.rand(SHUFFLES, len(keep), generator=g).argsort(1)
res = [torch.randint(len(places), (len(places),), generator=g) for _ in range(BOOT)]


def contrast(X, z):
    return X[..., z].mean(-1) - X[..., ~z].mean(-1)


DB = {}
for j, ch in enumerate(MARKED):
    x = Lk[:, :, j].mean(0)
    d = float(contrast(x, lov))
    zs = lov[perm]
    null = (x * zs).sum(1) / zs.sum(1) - (x * ~zs).sum(1) / (~zs).sum(1)
    p = (1 + int((null.abs() >= abs(d)).sum())) / (SHUFFLES + 1)
    ci = quant([math.exp(float(contrast(Lk[r, :, j].mean(0), lov))) for r in res])
    f = math.exp(d)
    DB[ch] = (1 if f >= 1.5 else -1 if f <= 1 / 1.5 else 0) if p < 0.05 else 0
    print(f"   {ch} against 你: {two(f)} times as likely after a loving verb as after another {span(ci, two)}, p {p:.4f} "
          f"(needs >= 1.50 or <= 0.67, p < 0.05) -> {WORD[DB[ch]]}")
    o = sorted(range(len(keep)), key=lambda k: -float(x[k]))
    print(f"      {ch} per 100 你, by verb: " + " · ".join(
        f"{show(FRONTS[keep[k]])}{'*' if bool(lov[k]) else ''} {100 * math.exp(float(x[k])):.2f}" for k in o) + "   (* = loving)")
sumshare = q4.sum(0) / q4.sum((0, 2))[:, None]
print("   share of the four, summed over places: " + "; ".join(
    f"{w} " + " ".join(f"{ch} {pc(float(sumshare[FRONTS.index(ID[w]), j]), 2)}" for j, ch in enumerate(FOUR_S)) for w in TENDER4 + OTHER4))
passed = [ch for ch in MARKED if DA[ch] and DA[ch] == DB[ch]]
T2 = bool(passed)
print(f"T2 the loved 'you' is another 'you': forms that pass (a) and (b) in the same direction: {' '.join(passed) or 'none'} -> {holds(T2)}")
log("T2b done")

# ---------- T3 ----------


def company(K, S, w=WIN, first=False):
    """Per poem: occurrences of each form and of the average character, and how many have a member of S nearby."""
    tb, hit = Table(K.P), K.near(S, w)
    for ch in FOUR_S:
        i, t = K.occ(ID[ch], first)
        tb.add(ch + "n", i)
        tb.add(ch + "k", i, hit[i, t])
    rest = HAN[~torch.isin(HAN, torch.cat([S, FOUR, of(OLD_S)]))]
    base = torch.isin(K.M, rest)
    base[:, 0] = False
    i, t = base.nonzero(as_tuple=True)
    tb.add("_n", i)
    tb.add("_k", i, hit[i, t])
    return tb


def rate(ch):
    return lambda s: over(s[ch + "k"], s[ch + "n"])


def times(ch, ref="_"):
    return lambda s: over(rate(ch)(s), rate(ref)(s))


def enough(ch):
    return int(s1[ch]) >= 100


KT3 = {ch: C if enough(ch) else ALL for ch in MARKED}
print(f"\nT3 old company: one of {OLD_S} within {WIN} characters, same passage")
u3 = company(C, of(OLD_S))
s3 = u3.sums()
c3 = u3.ci(*(rate(ch) for ch in FOUR_S + "_"), *(times(ch) for ch in FOUR_S), *(times(ch, "你") for ch in MARKED))
if any(K is ALL for K in KT3.values()):
    print(f"   fewer than 100 in the main corpus: {' '.join(ch for ch in MARKED if not enough(ch))}; read from all {ALL.P} poems below")
    ua = company(ALL, of(OLD_S))
    sa, ca = ua.sums(), ua.ci(*(times(ch) for ch in MARKED))
print(f"   base, the average character: {pc(rate('_')(s3), 2)} {span(c3[4], lambda x: pc(x, 2))} (n {int(s3['_n'])})")
X3 = {}
for j, ch in enumerate(FOUR_S):
    X3[ch] = times(ch)(s3)
    line = (f"   {ch}: {pc(rate(ch)(s3), 2)} {span(c3[j], lambda x: pc(x, 2))} of {int(s3[ch + 'n'])}, {two(X3[ch])} times the base "
            f"{span(c3[5 + j], two)}")
    if ch in MARKED:
        line += f", {two(times(ch, '你')(s3))} times 你 {span(c3[9 + MARKED.index(ch)], two)}"
        if KT3[ch] is ALL:
            X3[ch] = times(ch)(sa)
            line += f"; all poems: {two(X3[ch])} {span(ca[MARKED.index(ch)], two)} of {int(sa[ch + 'n'])}"
    if ch in "汝君":
        line += f"; needs >= 3.00 -> {holds(X3[ch] >= 3)}"
    print(line)
T3 = X3["汝"] >= 3 and X3["君"] >= 3
print(f"   T3 (both) -> {holds(T3)}; control 妳 {two(X3['妳'])} (expected below 1.50)")

n_all = {ch: len(ALL.occ(ID[ch])[0]) for ch in FOUR_S}
if min(n_all[ch] for ch in MARKED) < 50 and not SMOKE:
    verdict = "NO STRUCTURE"
elif not T2 and X3["汝"] < 3 and X3["君"] < 3:
    verdict = "REFUTED"
elif T1 and T2 and T3:
    verdict = "SUPPORTED"
else:
    verdict = "PARTIALLY SUPPORTED"
print(f"\nVERDICT: {verdict} (T1 {holds(T1)}, T2 {holds(T2)}, T3 {holds(T3)}; {sum((T1, T2, T3))} of 3)")
log("verdict")

# ---------- S1 ----------
hdr("S1. HOW OFTEN")
sheet = {}
with open(os.path.join(D15, "sheet.tsv"), encoding="utf8") as f:
    for x in f:
        if x[0] != "#":
            ch, cnt = x.rstrip("\n").split("\t")[:2]
            sheet[ch] = int(cnt) - 1
read_total = sum(sheet.values()) - sheet["＊"]
read4 = sum(sheet[ch] for ch in FOUR_S)
print(f"her training text (D15's counts minus 1, ＊ left out): {read_total} characters; " + ", ".join(
    f"{ch} {sheet[ch]} ({1000 * sheet[ch] / read_total:.2f} per 1000, {pc(sheet[ch] / read4)} of the four)" for ch in FOUR_S))
for lab, K in (("main corpus", C), ("older corpora", COLD), ("temperature 1.0", WARM), ("pointer off", OFF)):
    tb = usage(K)
    z = tb.sums()
    r = {ch: 1000 * z[ch] / (K.P * 80) for ch in FOUR_S}
    ci = tb.ci(*((lambda s, ch=ch: 1000 * s[ch] / (K.P * 80) / (1000 * sheet[ch] / read_total)) for ch in FOUR_S))
    print(f"{lab} ({K.P} poems): " + "; ".join(
        f"{ch} {int(z[ch])}, {r[ch]:.2f} per 1000, {pc(share(ch)(z), 2)} of the four, {two(r[ch] / (1000 * sheet[ch] / read_total))} "
        f"of its training rate {span(c, two)}" for ch, c in zip(FOUR_S, ci)))
for lab, a, b in (("你們", "你", "們"), ("妳們", "妳", "們"), ("君子", "君", "子")):
    i, t = C.occ(ID[a])
    ok = t < 80
    k = int((C.M[i[ok], t[ok] + 1] == ID[b]).sum())
    print(f"   {lab}: {k} of {int(ok.sum())} {a} ({pc(k / max(int(ok.sum()), 1), 2)})")
for ch in FOUR_S:
    print(f"   poems with a {ch}: {int((C.M[:, 1:] == ID[ch]).any(1).sum())} of {C.P} ({pc(float((C.M[:, 1:] == ID[ch]).any(1).double().mean()))})")

# ---------- S2 ----------
hdr("S2. WHICH 'YOU' FOLLOWS WHICH VERB (counts)")
for lab, K in ((f"main corpus, {C.P} poems", C), (f"all {ALL.P} poems", ALL)):
    z = after_verbs(K, None).sums()
    print(lab)
    for w in TENDER4 + OTHER4:
        n = z[w + "_n"]
        print(f"   after {w} (n {int(n)}): " + ", ".join(f"{ch} {int(z[w + '#' + ch])} ({pc(z[w + '#' + ch] / n, 2)})" for ch in FOUR_S)
              + "; share of the four: " + ", ".join(f"{ch} {pc(vshare(w, ch, '#')(z), 2)}" for ch in FOUR_S))
B = torch.bincount(ALL.M[:, 1:80].flatten() * N + ALL.M[:, 2:].flatten(), minlength=N * N).view(N, N)
big = [v for v in VERBS if int(B[v, FOUR].sum()) >= 50]
print(f"every verb of row 79 with at least 50 of the four after it, all {ALL.P} poems (* = loving):")
for v in sorted(big, key=lambda v: -int(B[v, FOUR].sum())):
    x = B[v, FOUR]
    print(f"   {show(v)}{'*' if v in LOVING else ' '} n {int(B[v].sum()):6d}  the four {pc(int(x.sum()) / int(B[v].sum())):>6s}   of these " + ", ".join(
        f"{ch} {pc(int(x[j]) / int(x.sum()), 1)}" for j, ch in enumerate(FOUR_S)))
for lab, S in (("loving verbs", LOVING), ("the other verbs", OTHERS)):
    x = B[torch.tensor(S)][:, FOUR].sum(0)
    print(f"   all {lab}: {int(x.sum())} of the four; " + ", ".join(f"{ch} {pc(int(x[j]) / int(x.sum()), 2)}" for j, ch in enumerate(FOUR_S)))
x = torch.bincount(ALL.M[:, 1:][ALL.member[:, 1:]], minlength=N)[FOUR] - B[torch.tensor(VERBS)][:, FOUR].sum(0)
print(f"   not after a verb of the row: {int(x.sum())} of the four; " + ", ".join(f"{ch} {pc(int(x[j]) / int(x.sum()), 2)}" for j, ch in enumerate(FOUR_S)))

# ---------- S3 ----------
hdr(f"S3. LOVE NEARBY (one of {LOVE6_S} within {WIN}, same passage; all {ALL.P} poems)")
for lab, S in ((LOVE6_S, LOVE6_S), ("愛 alone", "愛")):
    tb = company(ALL, of(S))
    z = tb.sums()
    ci = tb.ci(*(times(ch, "你") for ch in MARKED))
    print(f"{lab}: average character {pc(rate('_')(z))}, 你 {pc(rate('你')(z))}; " + "; ".join(
        f"{ch} {pc(rate(ch)(z))}, {two(times(ch, '你')(z))} times 你 {span(c, two)}" for ch, c in zip(MARKED, ci))
        + ("   -> the beloved's word (>= 1.50): " + (" ".join(ch for ch in MARKED if times(ch, '你')(z) >= 1.5) or "none") if S == LOVE6_S else ""))
log("S3 done")

# ---------- S4 ----------
hdr("S4. IS 你 ITSELF TWO WORDS? (verb swapped, 你 kept, what comes next)")
pl4 = draw(of("你"), SEED + 1)
kept = [FRONTS[k] for k in keep]
Qv = torch.zeros(len(kept), N, dtype=torch.float64)
for p, t, _ in pl4:
    batch = C.M[p, :t + 2].repeat(len(kept), 1)
    batch[:, t] = torch.tensor(kept)
    Qv += odds(m.forward(batch)[:, -1]) / len(pl4)


def js(P, Q):
    A_ = (P + Q) / 2

    def kl(Z):
        k = Z > 0
        return float((Z[k] * (Z[k] / A_[k]).log2()).sum())

    return (kl(P) + kl(Q)) / 2


J = torch.zeros(len(kept), len(kept), dtype=torch.float64)
for a in range(len(kept)):
    for b in range(a):
        J[a, b] = J[b, a] = js(Qv[a], Qv[b])


def ratio4(z):
    z = z.double()
    same_ = torch.outer(z, z) + torch.outer(1 - z, 1 - z)
    same_.fill_diagonal_(0)
    diff = torch.outer(z, 1 - z) + torch.outer(1 - z, z)
    return float((J * diff).sum() / diff.sum() / ((J * same_).sum() / same_.sum()))


R4 = ratio4(lov)
null = [ratio4(lov[q]) for q in perm[:2000 if not SMOKE else 50]]
p4 = (1 + sum(x >= R4 for x in null)) / (len(null) + 1)
print(f"{len(pl4)} places, {len(kept)} verbs: a loving and another verb differ {two(R4)} times as much as two of the same kind, p {p4:.4f} "
      f"(needs >= 1.25, p < 0.05) -> {'你 after a loving verb is a 你 of its own' if R4 >= 1.25 and p4 < 0.05 else 'no sign of two words'}")
ql, qo = Qv[lov].mean(0), Qv[~lov].mean(0)
for lab, a, b in (("more after a loved 你", ql, qo), ("more after the other 你", qo, ql)):
    print(f"   {lab}: " + " · ".join(f"{show(i)} {pc(float(a[i]))} against {pc(float(b[i]))}" for i in (a - b).argsort(descending=True)[:8].tolist()))
log("S4 done")

# ---------- S5 ----------
hdr(f"S5. SIGNATURES (all {ALL.P} poems)")


def top(x, k=10):
    f = torch.bincount(x, minlength=N)
    k = min(k, int((f > 0).sum()))
    return " · ".join(f"{show(j)} {pc(int(f[j]) / len(x))}" for j in f.argsort(descending=True, stable=True)[:k].tolist())


SIDES, ROLE = {}, {}
for c in [YOU] + of(MARKED).tolist():
    i, t = ALL.occ(c)
    ok = t < 80
    SIDES[c] = (ALL.M[i, t - 1], ALL.M[i[ok], t[ok] + 1])
    ROLE[c] = (float(torch.isin(SIDES[c][0], BREAK).double().mean()), float(torch.isin(SIDES[c][1], BREAK).double().mean()),
               float((SIDES[c][1] == ID["的"]).double().mean()))
    print(f"{V[c]} (n {len(i)})\n   before: {top(SIDES[c][0])}\n   after:  {top(SIDES[c][1])}")
    print(f"   opens a line {pc(ROLE[c][0])}, closes a line {pc(ROLE[c][1])}, before 的 {pc(ROLE[c][2])}")


def windows(c):
    """For every character: share of c's occurrences that have it within WIN characters, same passage."""
    i, t = ALL.occ(c)
    acc = torch.zeros(N, dtype=torch.float64)
    for a in range(0, len(i), 20000):
        ii, tt = i[a:a + 20000], t[a:a + 20000]
        W = torch.zeros(len(ii), N, dtype=torch.bool)
        for k in [k for k in range(-WIN, WIN + 1) if k]:
            u = tt + k
            ok = (u >= 0) & (u <= 80)
            ok &= ALL.seg[ii, u.clamp(0, 80)] == ALL.seg[ii, tt]
            r = ok.nonzero()[:, 0]
            W[r, ALL.M[ii[r], u[r]]] = True
        acc += W.double().sum(0)
    return acc, len(i)


wy, ny = windows(YOU)
for ch in MARKED:
    w_, n_ = windows(ID[ch])
    ok = [c for c in HAN.tolist() if c not in FOUR.tolist() and w_[c] >= max(10, 0.02 * n_)]
    r_ = {c: float(w_[c] / n_ / (wy[c].clamp_min(0.5) / ny)) for c in ok}
    print(f"{ch}: characters within {WIN} most over-represented against 你 (in at least 2% of its occurrences): " + " · ".join(
        f"{show(c)} {r_[c]:.1f}x ({pc(float(w_[c]) / n_)})" for c in sorted(ok, key=lambda c: -r_[c])[:14]))
    print(f"   least: " + " · ".join(f"{show(c)} {r_[c]:.2f}x ({pc(float(w_[c]) / n_)})" for c in sorted(ok, key=lambda c: r_[c])[:8]))
tb = company(ALL, of(NEW_S))
z = tb.sums()
print(f"everyday modern grammar words ({NEW_S}) within {WIN}: average character {pc(rate('_')(z))}, " + ", ".join(
    f"{ch} {pc(rate(ch)(z))}" for ch in FOUR_S))


def freq(x):
    return torch.bincount(x, minlength=N).double() / len(x)


chunks = {}
for c in range(2, N):
    i, t = ALL.occ(c)
    ok = t < 80
    b_, a_ = ALL.M[i, t - 1], ALL.M[i[ok], t[ok] + 1]
    if len(a_) >= CHUNK:
        chunks[c] = [[freq(x[k:k + CHUNK]) for k in range(0, min(len(x), 40 * CHUNK) - CHUNK + 1, CHUNK)] for x in (b_, a_)]
print(f"interchangeable? every character written at least {CHUNK} times ({len(chunks)}), ranked by how alike its surroundings are:")
for ch in MARKED:
    c0 = ID[ch]
    for side, lab in ((0, "before"), (1, "after")):
        ref = freq(SIDES[c0][side])
        d_ = {c: sum(js(q, ref) for q in chunks[c][side]) / len(chunks[c][side]) for c in chunks if c != c0}
        o = sorted(d_, key=d_.get)
        self_ = sum(js(q, ref) for q in chunks[c0][side]) / len(chunks[c0][side]) if c0 in chunks else float("nan")
        print(f"   {ch} {lab:<6s}: 你 is rank {o.index(YOU) + 1} of {len(o)} ({d_[YOU]:.2f}); closest " + " · ".join(
            f"{show(c)} {d_[c]:.2f}" for c in o[:6]) + f"   (itself {self_:.2f}, median {float(torch.tensor(list(d_.values())).median()):.2f})")
log("S5 done")

# ---------- S6 ----------
hdr("S6. WHERE IN THE PASSAGE (main corpus)")
for ch in FOUR_S + "愛":
    i, t = C.occ(ID[ch])
    pl = C.place[i, t].double()
    print(f"   {ch}: within the first 5 characters of a passage {pc(float((pl <= 5).double().mean()))}, median place {pl.median():.0f}, "
          f"in the poem's first passage {pc(float((C.seg[i, t] == 1).double().mean()))}")
b_ = torch.isin(C.M, HAN)
print(f"   average character: within the first 5 {pc(float((C.place[b_] <= 5).double().mean()))}, median place {C.place[b_].double().median():.0f}, "
      f"in the first passage {pc(float((C.seg[b_] == 1).double().mean()))}")

# ---------- S7 ----------
hdr("S7. ONE PASSAGE, ONE 'YOU'?")


def pairs(K):
    i, t = (K.member & (torch.arange(81) > 0)).nonzero(as_tuple=True)
    c, s_ = K.M[i, t], K.seg[i, t]
    ok = i[1:] == i[:-1]
    inside = ok & (s_[1:] == s_[:-1])
    return i[:-1], c[:-1], c[1:], inside, ok & ~inside


KEEPS = {}
for lab, K in ((f"all {ALL.P} poems", ALL), (f"pointer off, {OFF.P} poems", OFF), (f"temperature 1.0, {WARM.P} poems", WARM)):
    i, a, b, inside, across = pairs(K)
    print(f"{lab}: {int(inside.sum())} neighbouring pairs of the four in one passage, {int(across.sum())} across a `~`")
    for ch in FOUR_S:
        c0, tb = ID[ch], Table(K.P)
        for tag, w in (("in", inside), ("ac", across)):
            for nm, k in (("s", a == c0), ("o", a != c0)):
                tb.add(tag + nm + "n", i, w & k)
                tb.add(tag + nm + "k", i, w & k & (b == c0))
        z = tb.sums()
        fs = [lambda s, x=x: over(s[x + "k"], s[x + "n"]) for x in ("ins", "ino", "acs", "aco")]
        ci = tb.ci(fs[0])[0]
        if K is ALL:
            KEEPS[ch] = fs[0](z)
        print(f"   after a {ch} the next one is {ch} again {pc(fs[0](z))} {span(ci)} of the time (n {int(z['insn'])}), after another of the four "
              f"{pc(fs[1](z), 2)}; across a `~`: {pc(fs[2](z))} (n {int(z['acsn'])}), after another {pc(fs[3](z), 2)}")
print(f"needs at least half for each of 妳 汝 君 -> {'she keeps to one you' if min(KEEPS[ch] for ch in MARKED) >= 0.5 else 'she does not keep to one you'}")
key = ALL.seg + 100 * torch.arange(ALL.P)[:, None]
n_pass = 100 * ALL.P + 100
cnt = {ch: torch.bincount(key[:, 1:][ALL.M[:, 1:] == ID[ch]], minlength=n_pass) for ch in FOUR_S}
tot = sum(cnt.values())
for ch in MARKED:
    has = (cnt[ch] > 0) & (tot >= 2)
    mixed = has & (cnt[ch] < tot)
    print(f"   passages with a {ch} and at least two of the four: {int(has.sum())}; another word for 'you' in the same passage {pc(int(mixed.sum()) / int(has.sum()))}, "
          f"你 in {pc(int((has & (cnt['你'] > 0)).sum()) / int(has.sum()))}")
log("S7 done")

# ---------- S8 ----------
hdr("S8. THE AGENTS' OWN LINES")


def neighbours(rows_, ch):
    return " ".join((x[k - 1] if k else "^") + ch + (x[k + 1] if k + 1 < len(x) else "$") for x in rows_ for k in range(len(x)) if x[k] == ch) or "none"


nat = [x for x in open(os.path.join(D12, "natural.txt"), encoding="utf8").read().splitlines() if x and x[0] != "#" and x[:2] != "=="]
heads, cur = [], None
for x in open(os.path.join(D12, "natural.txt"), encoding="utf8").read().splitlines():
    if x[:2] == "==":
        cur = [x[3:].split(" |")[0], []]
        heads.append(cur)
    elif x and x[0] != "#":
        cur[1].append(x)
blog = [x.rstrip("\n").split("\t") for x in open(os.path.join(D18, "blog_texts.tsv"), encoding="utf8") if x[0] != "#" and x.strip()]
blog = [x for x in blog if x[1] != "code"]
for lab, rows_, groups in (("natural.txt (D12)", nat, [(h, "⏎".join(v)) for h, v in heads]),
                           ("D18's longer list", [y for x in blog for y in x[4].split("⏎")], [(x[0] + " " + x[3], x[4]) for x in blog])):
    han = sum("\u4e00" <= c <= "\u9fff" for x in rows_ for c in x)
    k = {ch: sum(x.count(ch) for x in rows_) for ch in FOUR_S}
    print(f"{lab}: {len(rows_)} lines, {len(groups)} passages, {han} Chinese characters; " + ", ".join(
        f"{ch} {k[ch]} ({pc(k[ch] / sum(k.values()))} of the four, {1000 * k[ch] / han:.1f} per 1000)" for ch in FOUR_S))
    for ch in FOUR_S:
        print(f"   {ch} with its neighbours (^ and $ = edge of the line): {neighbours(rows_, ch)}")
    multi = [(h, [c for c in x if c in FOUR_S]) for h, x in groups if sum(c in FOUR_S for c in x) >= 2]
    print(f"   passages with two or more of the four: {len(multi)}; with two different words for 'you': "
          f"{sum(len(set(v)) > 1 for _, v in multi)}   [" + "; ".join(f"{h} {''.join(v)}" for h, v in multi) + "]")
    for h, x in groups:
        if any(c in MARKED for c in x):
            print(f"   {h}: {x}")

# ---------- S9 ----------
hdr("S9. BEHIND THE ＊")
print(f"not in her vocabulary: {''.join(c for c in '嫁娶妻夫婚' if c not in ID)}")
cols = {}
for ch in FOUR_S:
    i, t = C.occ(ID[ch])
    ok = t < 80
    cols[ch] = PS[i[ok], t[ok]]
b_ = torch.isin(C.M[:, 1:80], HAN)
print(f"raw odds of ＊ right after: " + ", ".join(f"{ch} {pc(float(cols[ch].mean()), 2)}" for ch in FOUR_S)
      + f", the average character {pc(float(PS[:, 1:80][b_].mean()), 2)}")
st = FRONTS.index(STAR)
lo = FRONTS.index(ID["愛"])
r9 = float(sumshare[st, 1] / sumshare[lo, 1])
b9 = quant([float((q4[r, st, 1].sum() / q4[r, st].sum()) / (q4[r, lo, 1].sum() / q4[r, lo].sum())) for r in res])
print(f"＊ in the verb's place ({len(places)} places of T2b): the four {pc(float(total4[st]))}; share 妳 {pc(float(sumshare[st, 1]), 2)}, 汝 "
      f"{pc(float(sumshare[st, 2]), 2)}, 君 {pc(float(sumshare[st, 3]), 2)}; 愛 in the same places: 妳 {pc(float(sumshare[lo, 1]), 2)}")
print(f"   妳 after ＊ against after 愛: {two(r9)} times {span(b9, two)} (needs >= 1.50) -> {holds(r9 >= 1.5)}")

# ---------- S10 ----------
hdr("S10. FRAGILE?")
flips = []


def note(name, now, was, where):
    if now != was:
        flips.append(f"{name} on {where}")
    return holds(now)


def t3line(K, S, where, first=False):
    z = company(K, S, first=first).sums()
    a, b = times("汝")(z), times("君")(z)
    return (f"T3 汝 {two(a)} (n {int(z['汝n'])}), 君 {two(b)} (n {int(z['君n'])}), 妳 {two(times('妳')(z))}, 你 {two(times('你')(z))} -> "
            f"{note('T3', a >= 3 and b >= 3, T3, where)}")


for lab, K, first in (("first of the four in each passage, main corpus", C, True), (f"older corpora ({COLD.P} poems)", COLD, False),
                      (f"temperature 1.0 ({WARM.P} poems)", WARM, False), (f"pointer off ({OFF.P} poems)", OFF, False)):
    z = usage(K, first).sums()
    print(f"{lab}: T1 你 {pc(share('你')(z))} -> {note('T1', share('你')(z) >= 0.8, T1, lab)}; {t3line(K, of(OLD_S), lab, first)}")
z = after_verbs(C, Q4, first=True).sums()
now = {ch: direction_a(z, ch) for ch in MARKED}
print("T2a where none of the four stood earlier in the passage: " + "; ".join(
    f"after {w} (n {int(z[w + '_n'])}) " + " ".join(f"{ch} {pc(vshare(w, ch)(z), 2)}" for ch in MARKED) for w in TENDER4 + OTHER4))
print("   " + "; ".join(f"{ch}: {two(up(ch)(z))} and {two(down(ch)(z))} -> {WORD[now[ch]]}" for ch in MARKED))
flips += [f"T2a for {ch}" for ch in MARKED if now[ch] != DA[ch]]
z = after_verbs(ALL, None).sums()
print(f"T2a on counts, all {ALL.P} poems: " + "; ".join(
    f"{ch}: {two(up(ch, '#')(z))} and {two(down(ch, '#')(z))} -> {WORD[direction_a(z, ch, '#')]}" for ch in MARKED))
print(f"T3 with all of row 85 ({OLDALL_S}): {t3line(C, of(OLDALL_S), 'the whole of row 85')}")
print(f"T3 with {STRICT_S} alone: {t3line(C, of(STRICT_S), 'the five grammar words')}")
print(f"flips: {'; '.join(flips) or 'none'}")

# ---------- S11 ----------
hdr("S11. LINES TO READ (random occurrences, main corpus, not picked)")
g = torch.Generator().manual_seed(SEED + 2)
for ch in MARKED:
    i, t = C.occ(ID[ch])
    print(ch)
    for o in torch.randperm(len(i), generator=g)[:12].tolist():
        p, u = int(i[o]), int(t[o])
        print(f"   {text(C.M[p, max(0, u - 14):u])}【{ch}】{text(C.M[p, u + 1:u + 15])}   (seed {MAIN[1] + p})")

# ---------- X: exploratory, added after the first full run (see PREREG.md, Deviations) ----------
hdr("X. EXPLORATORY — added after the results above; cannot move the verdict")
ta = company(ALL, of(OLD_S))
z = ta.sums()
ci = ta.ci(*(times(ch) for ch in FOUR_S))
print(f"X1. OLD COMPANY, all {ALL.P} poems (base {pc(rate('_')(z), 2)}): " + "; ".join(
    f"{ch} {pc(rate(ch)(z), 2)} of {int(z[ch + 'n'])}, {two(times(ch)(z))} times the base {span(c, two)}" for ch, c in zip(FOUR_S, ci)))


def ranks(x):
    _, inv, cnt = torch.unique(x.double(), return_inverse=True, return_counts=True)
    return (cnt.cumsum(0).double() - (cnt.double() - 1) / 2)[inv]


def spearman(a, b):
    a, b = ranks(a) - (len(a) + 1) / 2, ranks(b) - (len(b) + 1) / 2
    return float(a @ b / (a.norm() * b.norm()))


print("X2. THE PAGE OR THE VERB? (T2b's places and verbs)")
hit_old = ALL.near(of(OLD_S))
age = []
for k in keep:
    i, t = ALL.occ(FRONTS[k])
    age.append(float(hit_old[i, t].double().mean()))
age = torch.tensor(age, dtype=torch.float64)
for j, ch in enumerate(MARKED):
    x = Lk[:, :, j]
    mu = x.mean()
    ss = float(((x - mu) ** 2).sum())
    sv, sp = float(len(x) * ((x.mean(0) - mu) ** 2).sum()), float(x.shape[1] * ((x.mean(1) - mu) ** 2).sum())
    print(f"   {ch} against 你: the page accounts for {pc(sp / ss)} of the variance, the verb for {pc(sv / ss)}, the rest {pc(1 - (sp + sv) / ss)}; "
          f"rank correlation with how old the verb's own company is {spearman(x.mean(0), age):+.3f} ({len(keep)} verbs)")
o = age.argsort(descending=True).tolist()
print("   verbs by old company: " + " · ".join(f"{show(FRONTS[keep[k]])}{'*' if bool(lov[k]) else ''} {pc(float(age[k]))}" for k in o))
print("X3. THE SAME STEPS WITH AND WITHOUT THE POINTER (mean share of the form, where one of the four was written)")
i, t = (C.member & (torch.arange(81) > 0)).nonzero(as_tuple=True)
s_ = C.seg[i, t]
ok = (i[1:] == i[:-1]) & (s_[1:] == s_[:-1])
pi, pt, was, now_ = i[1:][ok], t[1:][ok], C.M[i[:-1][ok], t[:-1][ok]], C.M[i[1:][ok], t[1:][ok]]
with_, bare = Q4[pi, pt - 1], V4[pi, pt - 1].clamp_min(0) ** (1 / TEMP)
with_, bare = with_ / with_.sum(1, keepdim=True), bare / bare.sum(1, keepdim=True)
for j, ch in enumerate(FOUR_S):
    a = was == ID[ch]
    tb = Table(C.P)
    for nm, w in (("s", a), ("o", ~a)):
        tb.add(nm + "n", pi[w])
        tb.add(nm + "w", pi[w], with_[w, j])
        tb.add(nm + "b", pi[w], bare[w, j])
        tb.add(nm + "r", pi[w], now_[w] == ID[ch])
    z = tb.sums()
    fs = [lambda s, x=x, n=n: over(s[x], s[n]) for x, n in (("sw", "sn"), ("sb", "sn"), ("ob", "on"))]
    ci = tb.ci(*fs)
    print(f"   the last one was {ch} (n {int(z['sn'])}): {ch} again {pc(fs[0](z))} {span(ci[0])} with the pointer (really written {pc(z['sr'] / z['sn'])}), "
          f"{pc(fs[1](z))} {span(ci[1])} without; the last one was another (n {int(z['on'])}): {pc(fs[2](z))} {span(ci[2])} without")
print("X4. THE LOVED 你 AND GRAMMAR")
end = Qv[:, BREAK].sum(1)
o = end.argsort(descending=True).tolist()
print("   the line ends right after 你, by verb: " + " · ".join(f"{show(kept[k])}{'*' if bool(lov[k]) else ''} {pc(float(end[k]))}" for k in o))
BARE_S = "喚等看尋隨望謝憶待識留答"
bare_ = torch.tensor([V[v] in BARE_S for v in kept])
rest_ = ~lov & ~bare_
print(f"   on average: loving {pc(float(end[lov].mean()))} ({int(lov.sum())} verbs), other verbs whose 你 needs nothing after it {pc(float(end[bare_].mean()))} "
      f"({int(bare_.sum())}: {text(kept[k] for k in bare_.nonzero()[:, 0].tolist())}), the remaining {pc(float(end[rest_].mean()))} ({int(rest_.sum())})")
sub = (lov | bare_).nonzero()[:, 0]
J_all, J = J, J[sub][:, sub]
g = torch.Generator().manual_seed(SEED + 3)
r_ = ratio4(lov[sub])
nul = [ratio4(lov[sub][q]) for q in torch.rand(2000, len(sub), generator=g).argsort(1)]
print(f"   S4 with these {int(bare_.sum())} only: a loving and another verb differ {two(r_)} times as much as two of the same kind, p "
      f"{(1 + sum(x >= r_ for x in nul)) / (len(nul) + 1):.4f} -> {'still a 你 of its own' if r_ >= 1.25 and (1 + sum(x >= r_ for x in nul)) / (len(nul) + 1) < 0.05 else 'not a 你 of its own'}")
J = J_all
WOMEN_S = "女姊娘姐妹她"
print(f"X5. IS 妳 A WOMAN? (one of {WOMEN_S} within {WIN}, same passage, all {ALL.P} poems)")
tb = company(ALL, of(WOMEN_S))
z = tb.sums()
ci = tb.ci(*(times(ch, "你") for ch in MARKED))
print(f"   average character {pc(rate('_')(z), 2)}, 你 {pc(rate('你')(z), 2)}; " + "; ".join(
    f"{ch} {pc(rate(ch)(z), 2)} ({int(z[ch + 'k'])} of {int(z[ch + 'n'])}), {two(times(ch, '你')(z))} times 你 {span(c, two)}" for ch, c in zip(MARKED, ci)))
print(f"X6. THE COMMONEST CLAUSES (poems that have it, of {ALL.P})")
said = {ch: Counter() for ch in FOUR_S}
for r in ALL.M.tolist():
    cl = set(re.split("[~。，？！\n ]", m.decode(r)))
    for ch in FOUR_S:
        said[ch].update(x for x in cl if ch in x)
for ch in FOUR_S:
    print(f"   {ch}: " + " · ".join(f"{a} {b}" for a, b in said[ch].most_common(12)))
print("X7. INTERVALS FOR TWO THINGS SEEN ABOVE")
f7 = lambda s: vshare("唱", "妳")(s) / vshare("愛", "妳")(s)  # noqa: E731
print(f"   妳's share after 唱 against after 愛: {two(f7(s2))} times {span(u2.ci(f7)[0], two)} (her odds, main corpus)")
tb = after_verbs(COLD, None)
f8 = lambda s: over(vshare("唱", "妳", "#")(s), vshare("愛", "妳", "#")(s))  # noqa: E731
z = tb.sums()
print(f"   counts in the {COLD.P} older poems: {pc(vshare('唱', '妳', '#')(z), 2)} against {pc(vshare('愛', '妳', '#')(z), 2)}, {two(f8(z))} times {span(tb.ci(f8)[0], two)}")
kc, ka = FRONTS.index(ID["唱"]), FRONTS.index(ID["愛"])
d7 = L[:, kc, 0] - L[:, ka, 0]
print(f"   on T2b's pages, 唱 put in against 愛 put in: {two(math.exp(float(d7.mean())))} times {span(quant([math.exp(float(d7[r].mean())) for r in res]), two)} "
      f"as likely against 你; at {int((d7 > 0).sum())} of {len(d7)} places it is more likely")
tb = company(ALL, of(LOVE6_S))
z = tb.sums()
ci = tb.ci(*(times(ch) for ch in FOUR_S))
print("   love nearby against the average character: " + ", ".join(f"{ch} {two(times(ch)(z))} times {span(c, two)}" for ch, c in zip(FOUR_S, ci)))
print("X8. WHAT COULD T2b HAVE SEEN?")
g = torch.Generator().manual_seed(SEED + 4)
labels = lov[torch.rand(SHUFFLES, len(keep), generator=g).argsort(1)]


def partial(z, y):
    """Rank correlation of the label with y, the verb's old company held fixed."""
    a, b, c = spearman(z.double(), y), spearman(z.double(), age), spearman(y, age)
    return (a - b * c) / ((1 - b * b) * (1 - c * c)) ** 0.5


for j, ch in enumerate(MARKED):
    x = Lk[:, :, j].mean(0)
    null = (x * labels).sum(1) / labels.sum(1) - (x * ~labels).sum(1) / (~labels).sum(1)
    r0 = partial(lov, x)
    more = sum(abs(partial(z, x)) >= abs(r0) for z in labels)
    print(f"   {ch}: 95% of the label shuffles stay within a factor of {two(math.exp(float(null.abs().quantile(0.95))))} either way, so a smaller effect of love "
          f"would not have shown; love's rank correlation with the odds against 你, old company held fixed, {r0:+.2f} (p {(1 + more) / (SHUFFLES + 1):.4f})")
log("X done")

if sha256() != SHA:
    blocked("weights changed during the run")
print("\ngate: weights sha256 unchanged at the end OK")
print("END OF OUTPUT")
log("done")
