"""D28 — rhyme-feature ablation (run 20261224-wave4-D28).

Preregistered in PREREG.md next to this file. Every number the brief quotes is printed here.
The weights file is only read. Each condition is a fresh Daughter built from a cloned W dict.
Deterministic: same weights and seeds give the same output, run times aside.
"""
import gzip
import hashlib
import json
import os
import resource
import sys
import time
import traceback
import warnings
from collections import Counter

sys.dont_write_bytecode = True  # leave no files outside this run dir
warnings.filterwarnings("ignore")
RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN))
D15 = os.path.join(LANE, "runs", "20261224-wave2-D15")
sys.path[:0] = [LANE, D15]
from tools.common import WDIR, Daughter, load, poem  # noqa: E402
from sounds import SPECIAL, load_table  # noqa: E402  (D15's pinyin, read only)

import torch  # noqa: E402

torch.set_grad_enabled(False)
sys.stdout.reconfigure(line_buffering=True)

T0 = time.time()
SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
F64, SEED, LEN, TEMP = torch.float64, 20261224, 80, 0.85
FIRST, N, NC, K, NH, NHC, BOOT, SWAPS = 2810001, 4000, 1000, 40, 1000, 500, 10000, 10000
CACHE = os.path.join(RUN, "cache")
SMOKE = os.environ.get("D28_SMOKE")          # a folder: tiny run on throwaway seeds, to catch crashes only
if SMOKE:
    FIRST, N, NC, K, NH, NHC, BOOT, SWAPS, CACHE = 9001, 120, 40, 3, 40, 20, 400, 400, SMOKE
SHEET_ROWS = slice(96, 128)
BLOCKS = [("96-114 the rhymes", 96, 115), ("115-122 how the syllable starts, i/ü/u", 115, 123),
          ("123-125 the tone", 123, 126), ("126 toneless particles", 126, 127), ("127 the signs", 127, 128)]

stock = load(threads=1)
V, ID, W = stock.vocab, stock.id, stock.W
HALF, ROOT = stock.c["width"] // 2, stock.c["width"] ** 0.5
D = W["descriptors"]
TAGS, SND = D[:96], D[96:]


# ======================================================================================
# helpers
# ======================================================================================
def show(s):
    return "".join({"\n": "⏎", " ": "␣"}.get(c, c) for c in s)


def hdr(s):
    print("\n" + "=" * 100 + f"\n{s}\n" + "=" * 100)


def blocked(why):
    print(f"BLOCKED: {why}")
    sys.exit(1)


def gen(salt=0):
    return torch.Generator().manual_seed(SEED + salt)


def file_sha():
    with open(os.path.join(WDIR, "model.safetensors"), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def edited(edit=None):
    """A fresh Daughter from a cloned W dict. edit() changes the clone in place, never the original."""
    W2 = {k: v.clone() for k, v in W.items()}
    if edit is not None:
        edit(W2)
    return Daughter(W2, {"config": stock.c, "vocab": V})


def zero_rows(rows):
    def edit(W2):
        W2["descriptors"][rows] = 0
    return edit


def zero_tensors(*names):
    def edit(W2):
        for n in names:
            W2[n].zero_()
    return edit


def norm(x):
    return x / (x.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()


def write(mod, seeds, temp=TEMP, n=LEN):
    """mod.generate("~", n, temp, seed) for many seeds at once, keeping keys and values. Same
    arithmetic as daughter.py, one character at a time; valid while n < 128. Returns the ids, the
    entropy of the next character in bits (temperature 1, as in D06) and the copy budget, per step."""
    W_, B = mod.W, len(seeds)
    WT = {k: v.T.contiguous() for k, v in W_.items()}
    gens = [torch.Generator().manual_seed(s) for s in seeds]
    ids = torch.zeros(B, n + 1, dtype=torch.long)
    H, C = torch.zeros(B, n, dtype=F64), torch.zeros(B, n, dtype=F64)
    heads = [f"layers.{l}.heads.{h}" for l in range(2) for h in range(2)]
    KEY = {k: torch.zeros(B, n, 2 * HALF, dtype=F64) for k in heads + ["pointer"]}
    VAL = {k: torch.zeros(B, n, 2 * HALF, dtype=F64) for k in heads}
    prev = {k: torch.zeros(B, HALF, dtype=F64) for k in KEY}

    def score(h, name, i, t):
        k = h @ WT[name + ".k"]
        KEY[name][:, t, :HALF], KEY[name][:, t, HALF:] = prev[name], k[:, HALF:]
        prev[name] = k[:, :HALF]
        q = h @ WT[name + ".q"]
        return (KEY[name][:, :t + 1] @ q[:, :, None])[:, :, 0] / ROOT + W_[f"position.{i}"][t, :t + 1]

    for t in range(n):
        x = mod.embed[ids[:, t]]
        for l in range(2):
            h, add = norm(x), 0
            for i in range(2):
                k = f"layers.{l}.heads.{i}"
                a = score(h, k, i, t).softmax(-1)
                VAL[k][:, t] = h @ WT[k + ".v"]
                add = add + (a[:, None] @ VAL[k][:, :t + 1])[:, 0] @ WT[k + ".o"]
            x = x + add
            x = x + (norm(x) @ WT[f"layers.{l}.first"]).relu() @ WT[f"layers.{l}.second"]
        x = norm(x)
        logits = x @ mod.unembed.T + W_["bias"][t]
        both = torch.cat([logits, score(x, "pointer", 2, t)], -1).softmax(-1)
        p = both[:, :384].scatter_add(1, ids[:, :t + 1], both[:, 384:])
        C[:, t] = both[:, 384:].sum(-1)
        H[:, t] = torch.special.entr(p).sum(-1) / 0.6931471805599453
        lp = p.log()
        lp[:, 1] = -torch.inf                                   # never write the unknown character
        q = (lp / temp).softmax(-1)
        for b in range(B):
            ids[b, t + 1] = torch.multinomial(q[b], 1, generator=gens[b])
    return ids, H, C


def write_many(mod, seeds, temp=TEMP, batch=500):
    parts = [write(mod, seeds[i:i + batch], temp) for i in range(0, len(seeds), batch)]
    ids, H, C = (torch.cat([p[j] for p in parts]) for j in range(3))
    return dict(ids=ids, en=H.mean(1), cb=C.mean(1))


def corpus(name, mod, seeds, temp=TEMP):
    """Poems of one condition, cached in the run folder and spot-checked whenever they are read."""
    path = os.path.join(CACHE, f"poems-{name}.tsv.gz")
    if not os.path.exists(path):
        os.makedirs(CACHE, exist_ok=True)
        c = write_many(mod, seeds, temp)
        with open(path, "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as f:
            for s, r, e, b in zip(seeds, c["ids"].tolist(), c["en"].tolist(), c["cb"].tolist()):
                f.write(f"{s}\t{stock.decode(r).replace(chr(10), '⏎')}\t{e!r}\t{b!r}\n".encode("utf8"))
    with gzip.open(path, "rt", encoding="utf8") as f:
        rows = [ln.rstrip("\n").split("\t") for ln in f]
    if [int(r[0]) for r in rows] != list(seeds):
        blocked(f"{path} holds other seeds")
    c = dict(ids=torch.tensor([[ID[x] for x in r[1].replace("⏎", "\n")] for r in rows]),
             en=torch.tensor([float(r[2]) for r in rows], dtype=F64),
             cb=torch.tensor([float(r[3]) for r in rows], dtype=F64))
    k = [0, len(seeds) // 2, len(seeds) - 1]
    again = write_many(mod, [seeds[i] for i in k], temp)
    if not torch.equal(again["ids"], c["ids"][k]) or float((again["en"] - c["en"][k]).abs().max()) > 1e-9:
        blocked(f"{path} is stale")
    return c


# ---------- what a set of poems looks like ----------
FULL = {ID[c] for c in "。？！\n~"}                             # what ends a line (D15)
CH = [i for i, c in enumerate(V) if c not in SPECIAL]           # the 376 Chinese characters
CI = {i: k for k, i in enumerate(CH)}
NCH = len(CH)
COLS = [i for i in range(384) if i != 1]                        # she never writes ＊
PY = load_table()
_names = sorted({PY[V[i]]["r18"] for i in CH})
R18 = torch.tensor([_names.index(PY[V[i]]["r18"]) for i in CH])
R_OFF = (R18[:, None] == R18[None]).double() * (1 - torch.eye(NCH, dtype=F64))


def stanza_lines(row):
    """D15's rule: stanzas as lists of lines, a line as its Chinese characters. A last line cut off by
    the 80-character limit is dropped."""
    out, st, cur = [], [], []
    for c in row:
        if c in FULL:
            if cur:
                st.append(cur)
            cur = []
            if c == 0:
                if st:
                    out.append(st)
                st = []
        elif c in CI:
            cur.append(CI[c])
    if st:
        out.append(st)
    return out


def summarize(c):
    ids = c["ids"]
    n = len(ids)
    s = dict(n=n, en=c["en"], cb=c["cb"], ids=ids)
    s["A"] = torch.zeros(n, 384, dtype=F64).scatter_add_(1, ids[:, 1:], torch.ones(n, LEN, dtype=F64))
    s["mk"] = s["A"][:, 0].clone()
    code = (ids[:, :-1] * 384 + ids[:, 1:]).sort(1).values
    s["db"] = (1 + (code[:, 1:] != code[:, :-1]).sum(1)).double() / LEN
    s["dc"] = (s["A"] > 0).sum(1).double()
    li, lj, pk, pa, pb = [], [], [], [], []
    cols = ("sl", "sc", "nl", "lc", "na", "ns", "eq")
    per = {k: [0] * n for k in cols}
    for k, row in enumerate(ids.tolist()):
        run = 0
        for ch in row[1:]:                                      # complete stanzas as in D01
            if ch == 0:
                if run:
                    per["sl"][k] += run
                    per["sc"][k] += 1
                run = 0
            else:
                run += 1
        seen = set()
        for st in stanza_lines(row):
            for j, ln in enumerate(st):
                li.append(k)
                lj.append(ln[-1])
                per["nl"][k] += 1
                per["lc"][k] += len(ln)
                if j:
                    a, b = st[j - 1][-1], ln[-1]
                    per["na"][k] += 1
                    per["eq"][k] += len(st[j - 1]) == len(ln)
                    if a == b:
                        per["ns"][k] += 1
                    elif frozenset((a, b)) not in seen:
                        seen.add(frozenset((a, b)))
                        pk.append(k)
                        pa.append(a)
                        pb.append(b)
    for k in cols:
        s[k] = torch.tensor(per[k], dtype=F64)
    one = torch.ones(len(li), dtype=F64)
    s["L"] = torch.zeros(n, NCH, dtype=F64).index_put_((torch.tensor(li), torch.tensor(lj)), one, accumulate=True)
    pk, pa, pb = torch.tensor(pk), torch.tensor(pa), torch.tensor(pb)
    one = torch.ones(len(pk), dtype=F64)
    s["PA"] = torch.zeros(n, NCH, dtype=F64).index_put_((pk, pa), one, accumulate=True)
    s["PB"] = torch.zeros(n, NCH, dtype=F64).index_put_((pk, pb), one, accumulate=True)
    s["np"] = torch.zeros(n, dtype=F64).index_add_(0, pk, one)
    s["rr"] = torch.zeros(n, dtype=F64).index_add_(0, pk, R_OFF[pa, pb])
    return s


def head(s, n):
    return {k: (n if k == "n" else v[:n]) for k, v in s.items()}


# ---------- KL of two sets of counts, seed by seed ----------
def influence(A, B):
    """One row per seed. The rows average to (share in A - share in B) / sqrt(share)."""
    ta, tb = A.sum(1), B.sum(1)
    pa, pb = A.sum(0) / ta.sum(), B.sum(0) / tb.sum()
    psi = (A - ta[:, None] * pa) / ta.mean() - (B - tb[:, None] * pb) / tb.mean() + (pa - pb)
    mid = (A.sum(0) + B.sum(0) + 1) / (ta.sum() + tb.sum() + A.shape[1])
    return psi / mid.sqrt()


def kl_above(psi, w=None):
    """Half of sum(delta^2 / share), from products of different seeds only, so chance adds nothing."""
    n, sq = len(psi), psi.pow(2).sum(1)
    if w is None:
        w = torch.ones(1, n, dtype=F64)
    s, w2 = w @ psi, w.pow(2)
    return 0.5 * (s.pow(2).sum(1) - w2 @ sq) / (w.sum(1).pow(2) - w2.sum(1))


def kl_plain(ca, cb):
    pa, pb = ca + 0.5, cb + 0.5
    pa, pb = pa / pa.sum(-1, keepdim=True), pb / pb.sum(-1, keepdim=True)
    return (pa * (pa / pb).log()).sum(-1)


def swaps(A, B, salt):
    """KL after exchanging the two conditions at random within seeds."""
    T, Dm, g, out = (A + B).sum(0), A - B, gen(salt), []
    for _ in range(SWAPS // 400):
        S = (torch.randint(0, 2, (400, len(A)), generator=g).double() * 2 - 1) @ Dm
        out.append(kl_plain((T + S) / 2, (T - S) / 2))
    return torch.cat(out)


def weights(n, reps, salt):
    g = gen(salt)
    for _ in range(reps // 400):
        yield torch.zeros(400, n, dtype=F64).scatter_add_(1, torch.randint(n, (400, n), generator=g),
                                                         torch.ones(400, n, dtype=F64))


def q(x, *ps):
    return [float(v) for v in torch.quantile(x, torch.tensor(ps, dtype=F64))]


MEASURES = ["characters she writes, KL", "~ per poem", "stanza length", "distinct bigrams", "entropy, bits",
            "line-end characters, KL"]


def effects(X, Y, psis=None, w=None):
    """The six preregistered changes, Y minus X. With w (resamples x seeds) one row per resample."""
    one = w is None
    w = torch.ones(1, X["n"], dtype=F64) if one else w
    n = w.sum(1)
    psi_a, psi_l = psis or (influence(X["A"][:, COLS], Y["A"][:, COLS]), influence(X["L"], Y["L"]))
    out = torch.stack([kl_above(psi_a, w), w @ (Y["mk"] - X["mk"]) / n,
                       (w @ Y["sl"]) / (w @ Y["sc"]) - (w @ X["sl"]) / (w @ X["sc"]),
                       w @ (Y["db"] - X["db"]) / n, w @ (Y["en"] - X["en"]) / n, kl_above(psi_l, w)], 1)
    return out[0] if one else out


def full_effects(X, Y, salt=1000):
    psis = (influence(X["A"][:, COLS], Y["A"][:, COLS]), influence(X["L"], Y["L"]))
    est = effects(X, Y, psis)
    bs = torch.cat([effects(X, Y, psis, w) for w in weights(X["n"], BOOT, salt)])
    lo, hi = torch.quantile(bs, torch.tensor([0.005, 0.995], dtype=F64), dim=0)
    return est, lo, hi


def level(s):
    """The four plain averages of a condition: ~ per poem, stanza length, distinct bigrams, entropy."""
    return [float(s["mk"].mean()), float(s["sl"].sum() / s["sc"].sum()), float(s["db"].mean()), float(s["en"].mean())]


# ---------- loss ----------
def written(mod, ids, batch=125):
    """Log-probability of every character of the poems, through the stock forward()."""
    return torch.cat([mod.forward(b[:, :-1]).gather(2, b[:, 1:, None])[..., 0] for b in ids.split(batch)])


def ci95(per_poem, salt=2000):
    bs = torch.cat([w @ per_poem / len(per_poem) for w in weights(len(per_poem), 2000, salt)])
    return q(bs, 0.025, 0.975)


def main():
    # ==================================================================================
    hdr("GATES")
    # ==================================================================================
    print("D28 — rhyme-feature ablation (run 20261224-wave4-D28)" + ("  SMOKE TEST" if SMOKE else ""))
    if file_sha() != SHA:
        blocked("weights sha256 mismatch")
    print(f"1. weights file sha256 {SHA[:12]}...{SHA[-5:]} OK; torch threads {torch.get_num_threads()}")

    clone = edited()
    mine = [stock.decode(r) for r in write(clone, [1, 2, 3])[0].tolist()]
    ok = [mine[s - 1] == stock.generate("~", 80, temperature=0.85, seed=s) for s in (1, 2, 3)]
    print("2. before the mutation: my pipeline on an unedited clone against stock generate():")
    for s in (1, 2, 3):
        print(f"   seed {s}: {'identical' if ok[s - 1] else 'DIFFERENT'}   {show(mine[s - 1])}")
    if not all(ok):
        blocked("pipeline differs from stock generate()")
    old = [ln.rstrip("\n").replace("⏎", "\n") for fn in ("corpus.txt", "corpus-fresh.txt")
           for ln in open(os.path.join(D15, fn), encoding="utf8")]
    n_old = 40 if SMOKE else 2000
    early = write_many(clone, list(range(1, n_old + 1)))
    same = sum(stock.decode(r) == t for r, t in zip(early["ids"].tolist(), old))
    print(f"   D15's stock poems, seeds 1..{n_old}: {same} of {n_old} identical")
    if same != n_old:
        blocked("pipeline differs from D15's stock poems")

    bare = edited(zero_rows(SHEET_ROWS))
    disk = load(threads=1).W
    print("3. receipt of the mutation, mutated dict against a fresh load from disk:")
    changed = [k for k in disk if not torch.equal(disk[k], bare.W[k])]
    diff = disk["descriptors"] != bare.W["descriptors"]
    rows = diff.any(1).nonzero().flatten().tolist()
    print(f"   tensors that differ: {changed}; the other {len(disk) - len(changed)} are bit for bit the same")
    print(f"   rows of descriptors that differ: {rows}")
    print(f"   entries changed {int(diff.sum()):,} of {diff.numel():,}; all of rows 96-127 now 0: "
          f"{bool((bare.W['descriptors'][96:] == 0).all())}; largest row mean before {float(SND.mean(1).abs().max()):.1e}")
    if changed != ["descriptors"] or rows != list(range(96, 128)) or any(not torch.equal(disk[k], W[k]) for k in disk):
        blocked("the mutation touched something else")

    a, b = ([stock.decode(r) for r in write(bare, [1, 2, 3])[0].tolist()] for _ in range(2))
    gen_ = [bare.generate("~", 80, temperature=0.85, seed=s) for s in (1, 2, 3)]
    probe = list(range(FIRST, FIRST + 20))
    twenty = [stock.decode(r) for r in write(bare, probe)[0].tolist()]
    agree = sum(t == bare.generate("~", 80, temperature=0.85, seed=s) for s, t in zip(probe, twenty))
    print(f"4. after the mutation: same seed, same poem {a == b}; my pipeline equals the mutated model's own generate() "
          f"for seeds 1-3 {a == gen_} and for {agree} of 20 main seeds")
    print(f"   and the mutation does something: seeds 1-3 identical to stock {sum(x == y for x, y in zip(a, mine))} of 3")
    if a != b or a != gen_ or agree != 20:
        blocked("the mutated model is not deterministic or the pipeline differs on it")

    print("5. earlier numbers come out again:")
    fails = []

    def anchor(what, got, want):
        good = got == want
        if not good and not SMOKE:
            fails.append(what)
        print(f"   {'OK  ' if good else 'FAIL'} {what}: {got}" + ("" if good else f" (was {want})"))

    dead = {"no sheet": bare, "all 128 rows": edited(zero_tensors("descriptors")),
            "own vectors": edited(zero_tensors("input.word", "output.word"))}
    ids40 = early["ids"][:40]
    base40 = float(-written(stock, ids40).mean())
    anchor("D15 loss, seeds 1..40, intact", f"{base40:.3f}", "2.384")
    for k, want in (("no sheet", "+0.039"), ("all 128 rows", "+1.012"), ("own vectors", "+0.485")):
        anchor(f"D15 loss, {k}{'' if k == 'no sheet' else ' zeroed'}", f"{float(-written(dead[k], ids40).mean()) - base40:+.3f}", want)
    E = summarize(early)
    anchor("D06 distinct bigrams, seeds 1..20", f"{float(E['db'][:20].mean()):.3f}", "0.693")
    anchor("D06 entropy, seeds 1..20", f"{float(E['en'][:20].mean()):.3f}", "4.295")
    anchor("D01 ~ in seeds 1..24, stanza length", f"{int(E['mk'][:24].sum())}, "
           f"{float(E['sl'][:24].sum() / E['sc'][:24].sum()):.1f}", "93, 13.3")
    e4 = head(E, 400)
    anchor("D15 rhyme, seeds 1..400: pairs, share, share minus random pairing", f"{int(e4['np'].sum())}, "
           f"{rhyme(e4)[0]:.4f}, {rhyme(e4)[0] - rhyme(e4)[1]:+.4f}", "3168, 0.0616, +0.0033")
    anchor("D15 lines ending on the same character", f"{int(e4['ns'].sum())} of {int(e4['na'].sum())}", "757 of 4291")
    if fails:
        blocked(f"earlier numbers do not reproduce: {fails}")

    # ==================================================================================
    hdr("LOSS — on poems she wrote with the intact model")
    # ==================================================================================
    seeds = list(range(FIRST, FIRST + N))
    X = summarize(corpus("INTACT", clone, seeds))
    Y = summarize(corpus("NOSHEET", bare, seeds))
    held = X["ids"][:NH]
    lp0 = written(stock, held)
    print(f"{NH:,} poems, seeds {FIRST}..{FIRST + NH - 1}, used by no earlier brief; nats per character, 95% over poems")
    print(f"  intact {float(-lp0.mean()):.3f}")
    LOSS = {}

    def loss_line(name, mod, ids=held, ref=lp0, note=""):
        d = (ref - written(mod, ids)).mean(1)
        lo, hi = ci95(d)
        LOSS[name] = float(d.mean())
        print(f"  {name:46s} {LOSS[name]:+.4f}  [{lo:+.4f}, {hi:+.4f}]{note}")
        return d

    loss_line("no sheet (rows 96-127)", bare)
    loss_line("without all 128 rows", dead["all 128 rows"])
    loss_line("without her own vectors", dead["own vectors"])
    print(f"  the sheet is {100 * LOSS['no sheet (rows 96-127)'] / LOSS['without all 128 rows']:.1f}% of the loss of all 128 rows "
          f"and {100 * LOSS['no sheet (rows 96-127)'] / LOSS['without her own vectors']:.1f}% of the loss of her own vectors")
    print(f"the other way round, on {NH:,} poems written without the sheet:")
    ys = Y["ids"][:NH]
    lpi, lpn = written(stock, ys), written(bare, ys)
    d = (lpi - lpn).mean(1)
    lo, hi = ci95(d)
    print(f"  intact model {float(-lpi.mean()):.3f}, model without the sheet {float(-lpn.mean()):.3f}: the intact one is "
          f"{'better' if float(d.mean()) > 0 else 'worse'} by {abs(float(d.mean())):.4f}  [{lo:+.4f}, {hi:+.4f}] (positive = intact better)")
    print("shift of the next-character odds, KL(intact, ablated) in bits per character, seeds 1..20 as in D06:")
    lp_ref = stock.forward(early["ids"][:20, :-1])
    for name, mod, want in (("L1H1 cut", edited(zero_tensors("layers.1.heads.1.o")), "0.033"),
                            ("L1H0 cut", edited(zero_tensors("layers.1.heads.0.o")), "0.081"), ("no sheet", bare, None),
                            ("without all 128 rows", dead["all 128 rows"], None)):
        k = float((lp_ref.exp() * (lp_ref - mod.forward(early["ids"][:20, :-1]))).sum(-1).mean()) / 0.6931471805599453
        print(f"  {name:22s} {k:.3f}" + (f"  (D06: {want})" if want else ""))

    # ==================================================================================
    hdr(f"MAIN RESULT — {N:,} poems per condition, seeds {FIRST}..{FIRST + N - 1}, temp 0.85, 99% intervals")
    # ==================================================================================
    eq = (X["ids"] == Y["ids"]).all(1)
    first = (X["ids"] != Y["ids"]).double().argmax(1)[~eq]
    print(f"poems that come out the same without the sheet: {int(eq.sum())} of {N}; the others part at character "
          f"{int(first.double().median())} (median)")
    est, lo, hi = full_effects(X, Y)
    lx, ly = level(X), level(Y)
    BAR = [0.005, 0.1 * lx[0], 0.1 * lx[1], 0.014, 0.035, 0.005]
    real, big, out = [None] * 6, [None] * 6, [None] * 6
    print(f"{'measure':28s} {'intact':>8s} {'no sheet':>9s} {'change':>9s}   {'99% interval':20s} {'bar':>7s}  real   big    excluded")
    kls = {}
    for j, name in enumerate(MEASURES):
        e, l_, h_ = float(est[j]), float(lo[j]), float(hi[j])
        if j in (0, 5):
            A, B = (X["A"][:, COLS], Y["A"][:, COLS]) if j == 0 else (X["L"], Y["L"])
            kl, nul = float(kl_plain(A.sum(0), B.sum(0))), swaps(A, B, 3000 + j)
            kls[j] = (kl, float(nul.mean()), q(nul, 0.99)[0], float((1 + (nul >= kl).sum()) / (1 + len(nul))))
            real[j] = kl > kls[j][2]
            a_, b_ = "", ""
        else:
            real[j] = l_ > 0 or h_ < 0
            a_, b_ = f"{lx[j - 1]:.3f}", f"{ly[j - 1]:.3f}"
        big[j] = abs(e) >= BAR[j]
        out[j] = l_ > -BAR[j] and h_ < BAR[j]
        f = ".4f" if j in (0, 3, 5) else ".3f"
        print(f"{name:28s} {a_:>8s} {b_:>9s} {e:>+9{f}}   {f'[{l_:+{f}}, {h_:+{f}}]':20s} {BAR[j]:7.4f}  "
              f"{str(bool(real[j])):5s}  {str(bool(big[j])):5s}  {out[j]}")
    for j in (0, 5):
        kl, mu, q99, p = kls[j]
        print(f"  {MEASURES[j]}: plain KL {kl:.4f} nats, by chance {mu:.4f} (99% of swaps below {q99:.4f}), p {p:.4f}; above chance "
              f"{float(est[j]):.4f} (KL minus chance {kl - mu:.4f}); a typical character is {100 * (2 * max(float(est[j]), 0)) ** 0.5:.1f}% "
              f"more or less common")
    for j in (1, 2):
        print(f"  {MEASURES[j]}: {100 * float(est[j]) / lx[j - 1]:+.1f}% of the intact value [{100 * float(lo[j]) / lx[j - 1]:+.1f}%, "
              f"{100 * float(hi[j]) / lx[j - 1]:+.1f}%]")
    print(f"  distinct bigrams: {float(est[3]) / 0.139:+.2f} of what cutting the pointer does (D06: +0.139); entropy "
          f"{float(est[4]) / 0.352:+.2f} (D06: +0.352)")
    for j in (0, 5):
        if abs(float(est[j]) - (kls[j][0] - kls[j][1])) > 0.0005 and not SMOKE:
            blocked("the two ways to take chance out of the KL disagree")

    # ==================================================================================
    hdr(f"CONTROLS — a piece of the tag part of the same size removed instead, first {NC:,} seeds, {K} draws of each kind")
    # ==================================================================================
    goal = float(SND.pow(2).sum())
    sz = TAGS.pow(2).sum(1)
    Xc, Yc = head(X, NC), head(Y, NC)
    lp_h = written(stock, held[:NHC])

    def draw(kind, k):
        """The k-th control: (what is removed from rows 0-95, how many rows or directions)."""
        g = gen((5000 if kind == "ROWS" else 6000) + k)
        if kind == "ROWS":
            order = torch.randperm(96, generator=g)
            m_ = int((sz[order].cumsum(0) - goal).abs().argmin()) + 1
            R = torch.zeros_like(TAGS)
            R[order[:m_]] = TAGS[order[:m_]]
            return R, m_
        Q = torch.linalg.qr(torch.randn(96, 24, generator=g, dtype=F64)).Q
        P = Q.T @ TAGS
        cum = P.pow(2).sum(1).cumsum(0)
        m_ = int((cum < goal).sum())
        coef = torch.ones(m_ + 1, dtype=F64)
        coef[m_] = ((goal - (float(cum[m_ - 1]) if m_ else 0.0)) / float(P[m_].pow(2).sum())) ** 0.5
        return Q[:, :m_ + 1] @ (coef[:, None] * P[:m_ + 1]), m_ + 1

    def control(kind, k):
        R, m_ = draw(kind, k)

        def edit(W2):
            W2["descriptors"][:96] -= R
        mod = edited(edit)
        S = summarize(write_many(mod, seeds[:NC]))
        return dict(kind=kind, k=k, pieces=m_, size=float(R.pow(2).sum()) / goal,
                    loss=float((lp_h - written(mod, held[:NHC])).mean()), eff=effects(Xc, S).tolist())

    path = os.path.join(CACHE, "controls.json")
    done = json.load(open(path)) if os.path.exists(path) else []
    if done:                                                    # spot-check what was cached
        for kind, k in (("ROWS", 1), ("SHAVE", 2)):
            old_, new_ = next(r for r in done if (r["kind"], r["k"]) == (kind, k)), control(kind, k)
            if max(abs(u - v) for u, v in zip(old_["eff"] + [old_["loss"]], new_["eff"] + [new_["loss"]])) > 1e-9:
                blocked("controls.json is stale")
    else:
        done = [control(kind, k) for kind in ("ROWS", "SHAVE") for k in range(K)]
        with open(path, "w") as f:
            json.dump(done, f)
    sheet_c = effects(Xc, Yc)
    sheet_loss = float((lp_h - written(bare, held[:NHC])).mean())
    pc = {}
    amount = lambda e: torch.stack([(2 * e[:, 0].clamp_min(0)).sqrt(), e[:, 1].abs(), e[:, 2].abs(), e[:, 3].abs(),  # noqa: E731
                                    e[:, 4].abs(), (2 * e[:, 5].clamp_min(0)).sqrt()], 1)
    for kind, what in (("ROWS", "whole tag rows"), ("SHAVE", "directions, a little from every character")):
        C_ = [r for r in done if r["kind"] == kind]
        ef = torch.tensor([r["eff"] for r in C_], dtype=F64)
        ls = torch.tensor([r["loss"] for r in C_], dtype=F64)
        sizes = [r["size"] for r in C_]
        print(f"{kind}: {what}, {min(r['pieces'] for r in C_)} to {max(r['pieces'] for r in C_)} per draw, size "
              f"{min(sizes):.3f} to {max(sizes):.3f} of the sheet's")
        print(f"  {'':28s} {'sheet':>9s} {'controls: mean':>15s} {'5%':>9s} {'median':>9s} {'95%':>9s}   controls that change it at least as much")
        z = amount(torch.cat([sheet_c[None], ef]))
        for j, name in enumerate(MEASURES):
            f = ".4f" if j in (0, 3, 5) else ".3f"
            a5, md, a95 = q(ef[:, j], 0.05, 0.5, 0.95)
            print(f"  {name:28s} {float(sheet_c[j]):>+9{f}} {float(ef[:, j].mean()):>+15{f}} {a5:>+9{f}} {md:>+9{f}} {a95:>+9{f}}   "
                  f"{int((z[1:, j] >= z[0, j]).sum())} of {len(C_)}")
        a5, md, a95 = q(ls, 0.05, 0.5, 0.95)
        print(f"  {'loss':28s} {sheet_loss:>+9.4f} {float(ls.mean()):>+15.4f} {a5:>+9.4f} {md:>+9.4f} {a95:>+9.4f}   "
              f"{int((ls >= sheet_loss).sum())} of {len(C_)}")
        M = (z / z.pow(2).mean(0).sqrt()).max(1).values
        pc[kind] = float((M >= M[0]).double().mean())
        print(f"  largest standardised change: sheet {float(M[0]):.2f}, controls {float(M[1:].min()):.2f} to {float(M[1:].max()):.2f} "
              f"(median {float(M[1:].median()):.2f}); {int((M >= M[0]).sum())} of {len(M)} reach the sheet's, p {pc[kind]:.3f}")
    more = all(p <= 0.05 for p in pc.values())
    print(f"the sheet does more than any piece of its size (p <= 0.05 against both kinds): {more}")

    # ==================================================================================
    hdr("VERDICT (rules from PREREG.md)")
    # ==================================================================================
    passed = [MEASURES[j] for j in range(6) if real[j] and big[j]]
    openq = [MEASURES[j] for j in range(6) if not out[j]]
    verdict = ("SUPPORTED" if passed and more else "PARTIALLY SUPPORTED" if passed else
               "REFUTED" if not openq else "NO STRUCTURE")
    print(f"real and big enough: {passed or 'none'}")
    print(f"not excluded (interval reaches past the bar): {openq or 'none'}")
    print(f"verdict on 'the sheet does hidden work': {verdict}")

    # ==================================================================================
    hdr("RHYME ITSELF")
    # ==================================================================================
    print("neighbouring line-ends that rhyme, against the same line-ends paired at random; 95% intervals")
    RX = [torch.cat([rhyme_w(s, w) for w in weights(N, 2000, 4000)]) for s in (X, Y)]
    for name, s, bs in (("intact", X, RX[0]), ("no sheet", Y, RX[1])):
        r, e0 = rhyme(s)
        l_, h_ = q(bs, 0.025, 0.975)
        print(f"  {name:9s} {int(s['np'].sum()):,} pairs: {100 * r:.2f}% rhyme, {100 * e0:.2f}% at random, excess {100 * (r - e0):+.2f} points "
              f"[{100 * l_:+.2f}, {100 * h_:+.2f}]")
    dR = (rhyme(Y)[0] - rhyme(Y)[1]) - (rhyme(X)[0] - rhyme(X)[1])
    l_, h_ = q(RX[1] - RX[0], 0.025, 0.975)
    print(f"  change of the excess {100 * dR:+.2f} points [{100 * l_:+.2f}, {100 * h_:+.2f}] -> rhyme changes: {l_ > 0 or h_ < 0}")

    # ==================================================================================
    hdr("LINE-ENDS — top 10")
    # ==================================================================================
    for name, s in (("intact", X), ("no sheet", Y)):
        t = s["L"].sum(0)
        o = torch.argsort(t, descending=True, stable=True)[:10].tolist()
        print(f"  {name:9s} {int(t.sum()):,} lines: " + "  ".join(f"{V[CH[i]]} {100 * float(t[i] / t.sum()):.1f}%" for i in o)
              + f"   (together {100 * float(t[o].sum() / t.sum()):.1f}%)")

    # ==================================================================================
    hdr("SECONDARY (no effect on the verdict)")
    # ==================================================================================
    print(f"S1. which rows? loss on the {NH:,} poems, each block removed alone")
    parts = 0.0
    for name, a_, b_ in BLOCKS:
        loss_line("rows " + name, edited(zero_rows(slice(a_, b_))), note=f"   {100 * float(D[a_:b_].pow(2).sum()) / goal:.1f}% of the sheet's size")
        parts += LOSS["rows " + name]
    print(f"  the five together {parts:+.4f}, removed at once {LOSS['no sheet (rows 96-127)']:+.4f}")

    print("S2. reading or writing? sheet removed on one side only")
    for name, side in (("input side only (she reads without it)", "embed"), ("output side only (she writes without it)", "unembed")):
        mod = edited()
        setattr(mod, side, getattr(bare, side))
        loss_line(name, mod)

    print(f"S3. the six measures with only part of the sheet gone, {N:,} seeds, 99% intervals; S7: temperature 0.90 as a yardstick")
    SIDE = {"NORHYME": ("only the rhymes gone (96-114)", edited(zero_rows(slice(96, 115))), TEMP),
            "NOREST": ("only the rest gone (115-127)", edited(zero_rows(slice(115, 128))), TEMP),
            "HOT": ("intact model at temperature 0.90", clone, 0.90)}
    ALT = {}
    for key, (name, mod, temp) in SIDE.items():
        ALT[key] = S = summarize(corpus(key, mod, seeds, temp))
        e, l_, h_ = full_effects(X, S)
        print(f"  {name}")
        for j, mname in enumerate(MEASURES):
            f = ".4f" if j in (0, 3, 5) else ".3f"
            print(f"    {mname:28s} {float(e[j]):>+9{f}}   [{float(l_[j]):+{f}}, {float(h_[j]):+{f}}]"
                  + (f"   real and big: {bool(((l_[j] > 0) | (h_[j] < 0)) & (abs(e[j]) >= BAR[j]))}"))

    twins(X, bare, held, lp0)

    print("S5. toward or away from the training text? share of her text to exchange to match its counts, ＊ left out")
    cnt = torch.tensor([float(ln.split("\t")[1]) - 1 for ln in open(os.path.join(D15, "sheet.tsv"), encoding="utf8")
                        if not ln.startswith("# ")], dtype=F64)[COLS]
    cnt = cnt / cnt.sum()
    tv = lambda s, w: 0.5 * ((w @ s["A"][:, COLS]) / (LEN * w.sum(1, keepdim=True)) - cnt).abs().sum(1)  # noqa: E731
    one = torch.ones(1, N, dtype=F64)
    bs = torch.cat([tv(Y, w) - tv(X, w) for w in weights(N, 2000, 4100)])
    l_, h_ = q(bs, 0.025, 0.975)
    print(f"  intact {100 * float(tv(X, one)):.1f}% (D19: 13.8%), no sheet {100 * float(tv(Y, one)):.1f}%, change "
          f"{100 * float(tv(Y, one) - tv(X, one)):+.2f} points [{100 * l_:+.2f}, {100 * h_:+.2f}]")

    print("S6. more on rhythm and variety, 95% intervals")
    ratio = lambda a_, b_: (lambda s, w: (w @ s[a_]) / (w @ s[b_]))  # noqa: E731
    plain = lambda a_: (lambda s, w: (w @ s[a_]) / w.sum(1))  # noqa: E731
    for name, fn, f in (("characters per line", ratio("lc", "nl"), ".3f"), ("lines per poem", plain("nl"), ".3f"),
                        ("neighbouring lines of equal length", ratio("eq", "na"), ".4f"),
                        ("neighbours ending on the same character", ratio("ns", "na"), ".4f"),
                        ("different characters per poem", plain("dc"), ".3f"), ("copy budget", plain("cb"), ".4f")):
        a_, b_ = float(fn(X, one)), float(fn(Y, one))
        l_, h_ = q(torch.cat([fn(Y, w) - fn(X, w) for w in weights(N, 2000, 4200)]), 0.025, 0.975)
        print(f"  {name:42s} intact {a_:{f}}  no sheet {b_:{f}}  change {b_ - a_:+{f}} [{l_:+{f}}, {h_:+{f}}]")

    print("S8. the characters that move most, among those the intact model writes at least 200 times; 99% intervals")
    ca, cb = X["A"].sum(0), Y["A"].sum(0)
    use = [i for i in COLS if float(ca[i]) >= 200]
    bs = torch.cat([((w @ Y["A"][:, use] + 0.5) / (w @ X["A"][:, use] + 0.5)).log() for w in weights(N, 4000, 4300)])
    ql, qh = torch.quantile(bs, torch.tensor([0.005, 0.995], dtype=F64), dim=0)
    lr = ((cb[use] + 0.5) / (ca[use] + 0.5)).log()
    clear = [k for k in range(len(use)) if float(ql[k]) > 0 or float(qh[k]) < 0]
    print(f"  {len(use)} characters, {len(clear)} with an interval clear of 1 (about {0.01 * len(use):.0f} expected by luck)")
    for lab, order in (("more", sorted(clear, key=lambda k: -float(lr[k]))), ("less", sorted(clear, key=lambda k: float(lr[k])))):
        for k in [k for k in order if (float(lr[k]) > 0) == (lab == "more")][:10]:
            i = use[k]
            print(f"    {lab} {show(V[i])}  {int(ca[i])} -> {int(cb[i])}  x{float(lr[k].exp()):.2f} [{float(ql[k].exp()):.2f}, {float(qh[k].exp()):.2f}]")

    hdr("THREE PAIRS, same seed")
    for k in range(3):
        print(f"seed {FIRST + k}\n  intact    {show(stock.decode(X['ids'][k].tolist()))}\n  no sheet  {show(stock.decode(Y['ids'][k].tolist()))}")

    if os.path.exists(os.path.join(RUN, "extra.py")) and not SMOKE:
        import extra                                            # additions after the first run, see PREREG deviations
        extra.main(sys.modules["__main__"], X, Y, ALT, bare, held)

    hdr("END")
    print(f"weights file sha256 unchanged: {file_sha() == SHA}; stock tensors in memory unchanged: "
          f"{all(torch.equal(disk[k], W[k]) for k in disk)}")
    print(f"runtime {time.time() - T0:.0f} s, peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB")


def rhyme(s):
    """(share of neighbouring line-ends that rhyme, the share if the same line-ends met at random)"""
    ca, cb = s["PA"].sum(0), s["PB"].sum(0)
    return float(s["rr"].sum() / s["np"].sum()), float(ca @ R_OFF @ cb / (ca.sum() * cb.sum() - ca @ cb))


def rhyme_w(s, w):
    ca, cb = w @ s["PA"], w @ s["PB"]
    ex = ((ca @ R_OFF) * cb).sum(1) / (ca.sum(1) * cb.sum(1) - (ca * cb).sum(1))
    return (w @ s["rr"]) / (w @ s["np"]) - ex


def twins(X, bare, held, lp0):
    """S4: does the sheet tell characters apart that have the same tags?"""
    TG, SG = TAGS[:, CH].T, SND[:, CH].T
    apart = lambda M: (M[:, None] - M[None]).abs().amax(-1)  # noqa: E731
    TW = ((apart(TG) < 1e-6) & (apart(SG) >= 1e-6)).double()
    is_tw = TW.any(1)
    print(f"S4. D15's guess, 'it helps her tell characters apart'. Twins (same tags, other sound): {int(is_tw.sum())} of {NCH} "
          "Chinese characters")
    d, win, who, poem_of = [], [], [], []
    back = torch.full((384,), -1)
    back[CH] = torch.arange(NCH)
    for i in range(0, len(held), 100):
        b = held[i:i + 100]
        tgt = back[b[:, 1:]]
        p0, p1 = (mod.forward(b[:, :-1]).exp()[..., CH] for mod in (stock, bare))
        c = tgt.clamp_min(0)[..., None]
        own = [p.gather(2, c)[..., 0] for p in (p0, p1)]
        tw = [(p @ TW).gather(2, c)[..., 0] for p in (p0, p1)]
        k = tgt >= 0
        d.append((own[0].log() - own[1].log())[k])
        win.append(((own[0] / (own[0] + tw[0])).log() - (own[1] / (own[1] + tw[1])).log())[k])
        who.append(tgt[k])
        poem_of.append((torch.arange(len(b))[:, None].expand(-1, LEN) + i)[k])
    d, win, who, poem_of = map(torch.cat, (d, win, who, poem_of))
    n_c = torch.bincount(who, minlength=NCH).double()
    s_c = torch.zeros(NCH, dtype=F64).index_add_(0, who, d)
    rate = lambda m_: float(s_c[m_].sum() / n_c[m_].sum())  # noqa: E731
    a, b = rate(is_tw), rate(~is_tw)
    used = (n_c > 0).nonzero().flatten()
    order = used[torch.argsort(n_c[used], stable=True)]
    groups = [order[i * len(order) // 5:(i + 1) * len(order) // 5] for i in range(5)]
    g, hits = gen(4400), 0
    for _ in range(2000):
        lab = is_tw.clone()
        for gr in groups:
            lab[gr] = is_tw[gr[torch.randperm(len(gr), generator=g)]]
        hits += rate(lab) / rate(~lab) >= a / b if rate(~lab) > 0 else 1
    total = float((lp0 - written(bare, held)).sum())
    print(f"  extra loss per occurrence: twins {a:+.4f} ({int(n_c[is_tw].sum()):,} occurrences), other Chinese characters {b:+.4f} "
          f"({int(n_c[~is_tw].sum()):,}); ratio {a / b:.2f}, shuffles as high {hits / 2000:.4f}")
    print(f"  the guess holds (ratio >= 2 and at most 0.05 of the shuffles): {a / b >= 2 and hits / 2000 <= 0.05}")
    print(f"  of all extra loss: on twins {100 * float(s_c[is_tw].sum()) / total:.1f}%, on other Chinese characters "
          f"{100 * float(s_c[~is_tw].sum()) / total:.1f}%, on signs {100 * (1 - float(s_c.sum()) / total):.1f}%; confusion within a twin set "
          f"{100 * float(win.sum()) / total:.1f}%")
    print(f"  share of all characters she writes: twins {100 * float(n_c[is_tw].sum()) / (len(held) * LEN):.1f}%, other Chinese "
          f"{100 * float(n_c[~is_tw].sum()) / (len(held) * LEN):.1f}%, signs {100 * (1 - float(n_c.sum()) / (len(held) * LEN)):.1f}%")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(file=sys.stdout)                    # stderr is discarded by the lane's run command
        sys.exit(1)
