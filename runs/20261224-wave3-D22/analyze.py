"""D22 — terminator copy targets. Preregistered in PREREG.md next to this file.

  nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python analyze.py 2>/dev/null | tee output.txt

Every number the brief quotes is printed here. `--smoke` runs the same code on other seeds (9001 and
up), only to catch crashes; its output is thrown away.
"""
import hashlib
import os
import resource
import sys
import time
from collections import Counter
from types import SimpleNamespace

sys.dont_write_bytecode = True      # leave no .pyc files outside the run dir
LANE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, LANE)
from tools.common import WDIR, load, poem  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

torch.set_grad_enabled(False)
START = time.time()
SMOKE = "--smoke" in sys.argv
ANCHOR = range(1, 25)                                   # D01's and D09's poems
FRESH = range(9001, 9061) if SMOKE else range(30001, 31001)
BOOT, BOOT_SEED = (200 if SMOKE else 2000), 20261224
T, T0, TEMP, K, TOL = 80, 20, 0.85, 10, 1e-9

WEIGHTS = os.path.join(WDIR, "model.safetensors")
sha = lambda: hashlib.sha256(open(WEIGHTS, "rb").read()).hexdigest()  # noqa: E731
SHA = sha()
m = load(threads=1)
W, V = m.W, len(m.vocab)
STOP, TILDE, UNKNOWN = m.id["。"], m.id["~"], 1
MARK = torch.zeros(V, dtype=torch.bool)
MARK[[m.id[c] for c in "，？！\n ＊"]] = True
WORD = ~MARK
WORD[[STOP, TILDE]] = False
P2 = W["position.2"][:T, :T]
J = torch.arange(T)
NAME = {STOP: "。", TILDE: "~"}


def ch(i):
    return {"\n": "line break", " ": "space"}.get(m.vocab[int(i)], m.vocab[int(i)])


def abort(why):
    print(f"GATE FAILED: {why} -> abort, no verdict")
    sys.exit(1)


def head(s):
    print("\n" + "=" * 96 + f"\n{s}\n" + "=" * 96)


# ---------- the poems, and what the pointer held at every step ----------
grab, stock_scores = {}, m._scores


def listening(x, name, index):
    """Stock scores; only notes the state that the model hands to its own pointer."""
    if name == "pointer":
        grab["x"] = x
    return stock_scores(x, name, index)


def collect(seeds):
    """One record per step (flattened poem by poem), and per (poem, step, candidate) the weight and its parts."""
    ids = torch.tensor([m.encode(poem(m, s)) for s in seeds])
    assert ids.shape == (len(seeds), T + 1) and not (ids == UNKNOWN).any()
    m._scores = listening
    r = SimpleNamespace(ids=ids, seeds=list(seeds), gap_sum=0.0, gap_parts=0.0)
    keep = {k: [] for k in ("copy", "before", "own", "total", "copied", "on", "off", "word_total", "mark_total")}
    ends = [STOP, TILDE]
    for chunk in ids.split(50):
        page, cache = chunk[:, :T], {}
        lp = m.forward(page, cache)
        x, copy = grab["x"], cache["copy"]
        logits = x @ m.unembed.T + W["bias"][:T]
        copied = torch.zeros_like(lp).scatter_add_(2, page[:, None, :].expand(-1, T, -1), copy)
        total = lp.exp()
        vocab_part = logits.softmax(-1) * (1 - copy.sum(-1, keepdim=True))
        r.gap_sum = max(r.gap_sum, float((vocab_part + copied - total).abs().max()))
        q, k, half = x @ W["pointer.q"].T, x @ W["pointer.k"].T, m.c["width"] // 2
        scale = m.c["width"] ** 0.5
        before = q[..., :half] @ F.pad(k[:, :-1, :half], (0, 0, 1, 0)).transpose(1, 2) / scale
        own = q[..., half:] @ k[..., half:].transpose(1, 2) / scale
        rest = copy.log() - before - own - P2               # must be one constant per step
        seen = torch.ones(T, T, dtype=torch.bool).tril()
        lo = rest.masked_fill(~seen, torch.inf).amin(-1)
        hi = rest.masked_fill(~seen, -torch.inf).amax(-1)
        r.gap_parts = max(r.gap_parts, float((hi - lo).max()))
        write = lambda z: (z.index_fill(-1, torch.tensor([UNKNOWN]), -torch.inf) / TEMP).softmax(-1)  # noqa: E731
        for name, v in (("copy", copy), ("before", before), ("own", own), ("total", total[..., ends]),
                        ("copied", copied[..., ends]), ("on", write(lp)[..., ends]), ("off", write(logits)[..., ends]),
                        ("word_total", total[..., WORD].sum(-1)), ("mark_total", total[..., MARK].sum(-1))):
            keep[name].append(v)
    del m._scores
    n = len(ids)
    r.copy, r.before, r.own = (torch.cat(keep[k]) for k in ("copy", "before", "own"))
    for k in ("total", "copied", "on", "off"):               # columns: 。, ~
        setattr(r, k, torch.cat(keep[k]).reshape(n * T, 2))
    r.word_total, r.mark_total = (torch.cat(keep[k]).flatten() for k in ("word_total", "mark_total"))
    r.g, r.t = torch.arange(n).repeat_interleave(T), J.repeat(n)
    page = ids[:, :T]
    r.cur, r.nxt = page.flatten(), ids[:, 1:].flatten()
    r.budget = r.copy.sum(-1).flatten()
    r.top = r.copy.argmax(-1).flatten()                     # D09's top copy target
    r.top_ch = page[r.g, r.top]
    r.top_w = r.copy.flatten(0, 1).gather(1, r.top[:, None])[:, 0]
    r.k = r.t - r.top
    was = F.pad(page[:, :-1], (1, 0), value=-1)             # the character before each candidate
    r.is_match = (was[:, None, :] == page[:, :, None]) & torch.ones(T, T, dtype=torch.bool).tril()
    r.any_match = r.is_match.any(-1).flatten()
    r.top_match = r.is_match.flatten(0, 1).gather(1, r.top[:, None])[:, 0]
    own_page = page.clone()
    own_page[:, 0] = UNKNOWN                                # the opening ~ is not a copy of hers
    r.own_page = own_page
    r.n_stop = (own_page == STOP).cumsum(1).flatten()
    r.n_tilde = (own_page == TILDE).cumsum(1).flatten()
    latest = torch.where(page == TILDE, J, 0).cummax(1).values
    r.depth = (J - latest).flatten()                        # characters since the last ~
    r.copies = (own_page[:, None, :] == ids[:, 1:, None]) & torch.ones(T, T, dtype=torch.bool).tril()
    r.n_next = r.copies.sum(-1).flatten()                   # earlier copies of what she writes now
    r.newest = (r.copies * (J + 1)).amax(-1).flatten() - 1  # where the latest of them stands (-1: none)
    rows = r.copy.flatten(0, 1)
    cand = page[r.g]
    r.mass_word = (rows * WORD[cand]).sum(1)
    r.mass_mark = (rows * MARK[cand]).sum(1)
    r.mass_end = r.copied.sum(1)
    r.end_top = (r.top_ch == STOP) | (r.top_ch == TILDE)
    return r


mean = lambda v: float(v.double().mean())  # noqa: E731

# ---------- gates ----------
print("D22 — terminator copy targets (run 20261224-wave3-D22)" + ("   SMOKE TEST" if SMOKE else ""))
print("\ngates (rules from PREREG.md):")
print(f"  1. weights sha256 {SHA}")
if not SHA.startswith("7a1e5c2a"):
    abort("wrong weights")
A24 = collect(ANCHOR)
worst = 0.0
for i in range(3):
    for t_ in range(T):
        cache = {}
        m.forward(A24.ids[i:i + 1, :t_ + 1], cache)
        worst = max(worst, float((cache["copy"][0, -1] - A24.copy[i, t_, :t_ + 1]).abs().max()))
print(f"  2. one pass against step by step, seeds 1..3: largest difference in a weight {worst:.1e}")
if not worst < TOL:
    abort("rows of the full pass are not what she had while writing")
til, late = A24.nxt == TILDE, A24.t >= T0
got = [f"{mean(A24.budget):.3f}", f"{mean(A24.budget[til]):.3f}", str(int(til.sum())), f"{mean(A24.budget[~til]):.3f}",
       str(int((~til).sum())), f"{mean(A24.k[late] <= 2):.3f}", f"{mean(A24.top_ch[late] == STOP):.3f}",
       f"{mean(A24.top_ch[late] == TILDE):.3f}", str(int((late & A24.any_match).sum())),
       f"{mean(A24.top_match[late & A24.any_match]):.3f}"]
want = ["0.261", "0.289", "93", "0.259", "1827", "0.208", "0.224", "0.034", "1032", "0.808"]
print(f"  3. anchors on seeds 1..24. D01: mean copy budget {got[0]}; on ~ steps {got[1]} (n={got[2]}), on all other "
      f"steps {got[3]} (n={got[4]}).")
print(f"     D09, t = 20..79: top target at k <= 2 {got[5]}, a 。 {got[6]}, a ~ {got[7]}; steps with a match "
      f"{got[8]}, match on top {got[9]}")
if got != want:
    abort(f"anchors differ from D01/D09: {want}")
R = collect(FRESH)
g, t, cur, nxt, N = R.g, R.t, R.cur, R.nxt, len(R.ids)
print(f"  4. vocabulary part + copied part against stock output, all {N + 24} poems: {max(R.gap_sum, A24.gap_sum):.1e}")
print(f"  6. three score parts against the pointer's log weights: {max(R.gap_parts, A24.gap_parts):.1e}")
if not (max(R.gap_sum, A24.gap_sum) < TOL and max(R.gap_parts, A24.gap_parts) < TOL):
    abort("the split does not add up")
for i, c in enumerate((STOP, TILDE)):
    p, y = R.on[:, i], (nxt == c).double()
    z = float((y - p).sum() / (p * (1 - p)).sum().sqrt())
    print(f"  5. her odds of {NAME[c]}: mean {mean(p):.4f}, written {mean(y):.4f} ({z:+.2f} standard errors)")
    if not abs(z) < 4:
        abort("the odds are not the ones the text was drawn from")

# ---------- bootstrap over poems ----------
picks = torch.randint(0, N, (BOOT, N), generator=torch.Generator().manual_seed(BOOT_SEED))
WB = torch.zeros(BOOT, N, dtype=torch.float64).scatter_add_(1, picks, torch.ones(BOOT, N, dtype=torch.float64))


def interval(draws):
    return draws.quantile(torch.tensor([0.025, 0.975], dtype=torch.float64)).tolist()


def show(res, sign=""):
    lo, hi = interval(res[1])
    return f"{res[0]:{sign}.3f} [{lo:{sign}.3f}, {hi:{sign}.3f}]"


def minus(a, b):
    return a[0] - b[0], a[1] - b[1]


def per_poem(v, steps):
    return torch.zeros(N, dtype=torch.float64).index_add_(0, g[steps], v[steps].double())


def ratio(num, den, steps):
    """sum(num) / sum(den) over the steps, with its bootstrap draws."""
    a, b = per_poem(num, steps), per_poem(den, steps)
    return float(a.sum() / b.sum()), (WB @ a) / (WB @ b)


ONE = torch.ones(N * T, dtype=torch.float64)
share = lambda v, steps: ratio(v, ONE, steps)  # noqa: E731

# ---------- terminator steps and their matched steps ----------
prim = t >= T0
ended = (nxt == STOP) | (nxt == TILDE)
steps = {c: ((nxt == c) & prim).nonzero()[:, 0] for c in (STOP, TILDE)}
feat = torch.stack([v.double() for v in (t, R.n_stop, R.n_tilde, R.depth)], 1)
feat = feat / feat[prim].std(0)
kind = torch.where(cur == STOP, 0, torch.where(cur == TILDE, 1, torch.where(MARK[cur], 2, 3)))
jit = torch.Generator().manual_seed(7)


def nearest(cases, pool, key, space, reach):
    """For every case the K nearest pool steps with the same key, from other poems, |t - t'| <= reach (-1: none)."""
    idx = torch.full((len(cases), K), -1)
    for value in key[cases].unique():
        rows, pl = (key[cases] == value).nonzero()[:, 0], pool[key[pool] == value]
        if not len(pl):
            continue
        for part in rows.split(1000):
            c_ = cases[part]
            d = torch.cdist(space[c_], space[pl], compute_mode="donot_use_mm_for_euclid_dist")
            d = d + 1e-9 * torch.rand(d.shape, generator=jit, dtype=torch.float64)      # break ties at random
            d = d.masked_fill((g[c_][:, None] == g[pl][None]) | ((t[c_][:, None] - t[pl][None]).abs() > reach), torch.inf)
            v, i = d.topk(min(K, len(pl)), largest=False)
            idx[part[:, None], torch.arange(v.shape[1])[None]] = torch.where(v < torch.inf, pl[i], -1)
    return idx


def matched(cases, idx, v, keep=None):
    """Mean of v on the cases, on their matched steps, and the difference; the bootstrap reweights both sides."""
    use = idx >= 0
    ok = torch.ones(len(cases), dtype=torch.bool)
    if keep is not None:
        use, ok = use & keep[idx.clamp_min(0)], keep[cases]
    ok = ok & use.any(1)
    cs, ix, use = cases[ok], idx[ok].clamp_min(0), use[ok]
    vc, vx, gc, gx = v[cs].double(), v[ix].double() * use, g[cs], g[ix]
    a, b = float(vc.mean()), float((vx.sum(1) / use.sum(1)).mean())
    da, db = [], []
    for w in WB.split(40):
        wx = w[:, gx.flatten()].view(len(w), *gx.shape) * use
        s = wx.sum(2)
        wc = w[:, gc] * (s > 0)
        tot = wc.sum(1)
        da.append((wc * vc).sum(1) / tot)
        db.append((wc * (wx * vx).sum(2) / s.clamp_min(1)).sum(1) / tot)
    da, db = torch.cat(da), torch.cat(db)
    return SimpleNamespace(case=(a, da), null=(b, db), diff=(a - b, da - db), n=len(cs))


go_on = (prim & ~ended).nonzero()[:, 0]                      # she wrote neither 。 nor ~
null = {c: nearest(steps[c], go_on, cur, feat, 10) for c in steps}
for c in steps:                                              # the rules of the matching, asserted
    use, ix = null[c] >= 0, null[c].clamp_min(0)
    s_ = steps[c][:, None]
    assert (~use | ((cur[ix] == cur[s_]) & (g[ix] != g[s_]) & ((t[ix] - t[s_]).abs() <= 10) & ~ended[ix] & prim[ix])).all()

head("CORPUS")
print(f"{N} poems (seeds {FRESH[0]}..{FRESH[-1]}), prompt ~, {T} characters, temperature {TEMP}; {N * T} steps, "
      f"{int(prim.sum())} primary (t = {T0}..{T - 1})")
print(f"written: 。 {int((nxt == STOP).sum())}, ~ {int((nxt == TILDE).sum())}; primary: 。 {len(steps[STOP])}, "
      f"~ {len(steps[TILDE])}, neither {len(go_on)}")
print(f"~ steps standing on a 。: {100 * mean(cur[steps[TILDE]] == STOP):.1f}% of the primary ones")
print(f"page at the primary steps: 。 {mean(R.n_stop[prim] / (t[prim] + 1)):.3f}, "
      f"~ {mean((R.n_tilde[prim] + 1) / (t[prim] + 1)):.3f} (opening ~ included)")
print("\nmatched steps (same current character, other poem, |t - t'| <= 10, she wrote neither 。 nor ~, 10 nearest):")
for c in steps:
    use = null[c] >= 0
    ok = use.any(1)
    print(f"  {NAME[c]} steps: {len(ok)}, matched {int(ok.sum())} ({100 * mean(ok):.1f}%), with all {K} "
          f"{100 * mean(use.all(1)):.1f}%; distinct matched steps used {len(null[c][use].unique())}")
    line = []
    for name, v in (("t", t), ("。 on the page", R.n_stop), ("~ on the page", R.n_tilde), ("since the last ~", R.depth)):
        x = (v[null[c].clamp_min(0)].double() * use)[ok].sum(1) / use[ok].sum(1)
        line.append(f"{name} {mean(v[steps[c][ok]]):.2f} / {mean(x):.2f}")
    print("    balance, terminator steps / matched: " + ", ".join(line))

# ---------- the enumeration ----------


def by_char(cases, r=None):
    """Copy mass per character over the cases."""
    r = r or R
    rows = r.copy.flatten(0, 1)[cases]
    return torch.zeros(V, dtype=torch.float64).index_add_(0, r.ids[r.g[cases], :T].flatten(), rows.flatten())


def table(c, top_n=12):
    cs, use = steps[c], null[c] >= 0
    ok = use.any(1)
    wt = (use.double() / use.sum(1, keepdim=True).clamp_min(1))[ok]
    base = torch.zeros(V, dtype=torch.float64).index_add_(0, R.top_ch[null[c][ok].clamp_min(0)].flatten(), wt.flatten()) / int(ok.sum())
    seen, mass = torch.bincount(R.top_ch[cs], minlength=V).double() / len(cs), by_char(cs)
    mass = mass / mass.sum()
    print(f"  {'target':<12s} {'n':>5s} {'share':>7s} {'matched':>8s} {'copy mass':>10s} {'median k':>9s}")
    for z in seen.argsort(descending=True)[:top_n].tolist():
        if seen[z] > 0:
            print(f"  {ch(z):<12s} {round(float(seen[z]) * len(cs)):5d} {float(seen[z]):7.3f} {float(base[z]):8.3f} "
                  f"{float(mass[z]):10.3f} {float(R.k[cs][R.top_ch[cs] == z].double().median()):9g}")
    ends = torch.zeros(V, dtype=torch.bool)
    ends[[STOP, TILDE]] = True
    for name, z in (("all 。 and ~", ends), ("other marks", MARK), ("words", WORD)):
        print(f"  {name:<12s} {round(float(seen[z].sum()) * len(cs)):5d} {float(seen[z].sum()):7.3f} "
              f"{float(base[z].sum()):8.3f} {float(mass[z].sum()):10.3f}")
    print(f"  mean budget {mean(R.budget[cs]):.3f}, mean weight of the top target {mean(R.top_w[cs]):.3f}; "
          f"distinct characters on top: {len(R.top_ch[cs].unique())}")
    print(f"  the opening ~ on top: {int((R.top[cs] == 0).sum())} times")


for c in steps:
    head(f"WHAT THE POINTER HOLDS ON {NAME[c]} STEPS (n = {len(steps[c])}): top copy targets, matched steps next to them")
    table(c)

# ---------- tests A, B, C ----------
head("PREREGISTERED TESTS")
end_top = R.end_top.double()
TA = {c: share(end_top, steps[c]) for c in steps}
TB = {c: matched(steps[c], null[c], end_top) for c in steps}
print("A. share of steps whose top copy target is an earlier 。 or ~ (bar 0.50)")
for c in steps:
    print(f"  {NAME[c]} steps: {show(TA[c])} (n={len(steps[c])})")
print("B. the same share against the matched steps (bar: difference 0.10, interval above 0)")
for c in steps:
    b = TB[c]
    print(f"  {NAME[c]} steps: {b.case[0]:.3f} against {show(b.null)}, difference {show(b.diff, '+')} (n={b.n})")
print("  placebo, every terminator step replaced by one of its matched steps and matched again:")
pick = torch.Generator().manual_seed(11)
for c in steps:
    use = null[c] >= 0
    ok = use.any(1)
    col = torch.multinomial(use[ok].double(), 1, generator=pick)
    fake = null[c][ok].gather(1, col)[:, 0]
    b = matched(fake, nearest(fake, go_on, cur, feat, 10), end_top)
    print(f"    {NAME[c]}: {b.case[0]:.3f} against {b.null[0]:.3f}, difference {show(b.diff, '+')} "
          f"-> {'fine' if abs(b.diff[0]) <= 0.03 else 'MATCHING NOT TRUSTED'}")

learned = R.copy.log() - P2                                 # D09's split: everything but the fixed table
nearness = -torch.log1p((J[:, None] - J[None] - 1).abs().double())      # position.2 without its constants


def forks(c, among):
    """Test C: per step, wins of c over words where both followed the current character before."""
    out = []
    for part in among.split(400):
        gi, ti = g[part], t[part]
        page, hit = R.ids[gi, :T], R.is_match[gi, ti]
        a, b = hit & (page == c), hit & WORD[page]
        both = (a.any(1) & b.any(1)).nonzero()[:, 0]
        if not len(both):
            continue
        a, b, L = a[both], b[both], learned[gi[both], ti[both]]
        pair = a[:, :, None] & b[:, None, :]
        win = L[:, :, None] > L[:, None, :]
        near = pair & (J[:, None] > J[None])[None]
        far = pair & ~near
        nn, nf = near.sum((1, 2)).double(), far.sum((1, 2)).double()
        D = nearness[ti[both]]
        y = torch.where(pair, L[:, :, None] - L[:, None, :], 0.0)
        x = torch.where(pair, D[:, :, None] - D[:, None, :], 0.0)
        n = nn + nf
        out.append(torch.stack([part[both].double(), (near & win).sum((1, 2)) / nn.clamp_min(1), (nn > 0).double(),
                                (far & win).sum((1, 2)) / nf.clamp_min(1), (nf > 0).double(),
                                x.sum((1, 2)) / n, y.sum((1, 2)) / n, (x * x).sum((1, 2)) / n, (x * y).sum((1, 2)) / n], 1))
    z = torch.cat(out)
    at = z[:, 0].long()
    ones = torch.ones(len(z), 1, dtype=torch.float64)
    S = torch.zeros(N, 9, dtype=torch.float64).index_add_(0, g[at], torch.cat([ones, z[:, 1:]], 1))
    near = (float(S[:, 1].sum() / S[:, 2].sum()), (WB @ S[:, 1]) / (WB @ S[:, 2]))
    far = (float(S[:, 3].sum() / S[:, 4].sum()), (WB @ S[:, 3]) / (WB @ S[:, 4]))
    even = ((near[0] + far[0]) / 2, (near[1] + far[1]) / 2)

    def intercept(s):
        n, sx, sy, sxx, sxy = s[..., 0], s[..., 5], s[..., 6], s[..., 7], s[..., 8]
        slope = (n * sxy - sx * sy) / (n * sxx - sx * sx)
        return (sy - slope * sx) / n
    taste = (float(intercept(S.sum(0))), intercept(WB @ S))
    return SimpleNamespace(n=len(z), near=near, far=far, even=even, taste=taste, poems=int((S[:, 0] > 0).sum()), z=z)


print("C. preference at equal claim: the current character was followed earlier by the terminator and by a word;")
print("   how often the pointer's learned part scores the terminator higher (0.5 = no taste; bar 0.55, interval above 0.50)")
TC = {c: forks(c, prim.nonzero()[:, 0]) for c in steps}
for c in steps:
    q = TC[c]
    print(f"  {NAME[c]} against a word: {show(q.even)} (n={q.n} steps in {q.poems} poems); terminator nearer {q.near[0]:.3f}, "
          f"farther {q.far[0]:.3f}")
    print(f"     at equal distance the {NAME[c]} is worth {show(q.taste, '+')} nats against the word")

okA = {c: TA[c][0] >= 0.50 for c in steps}
okB = {c: TB[c].diff[0] >= 0.10 and interval(TB[c].diff[1])[0] > 0 for c in steps}
okC = {c: TC[c].even[0] >= 0.55 and interval(TC[c].even[1])[0] > 0.50 for c in steps}
holds = {c: okA[c] and okB[c] for c in steps}
print("\nprediction check (rules from PREREG.md):")
for c in steps:
    print(f"  {NAME[c]}: A {okA[c]}, B {okB[c]}, C {okC[c]} -> {'holds' if holds[c] else 'does not hold'}")
    for name, (lo, hi), bar in (("A", interval(TA[c][1]), 0.50), ("B", interval(TB[c].diff[1]), 0.10),
                                ("C", interval(TC[c].even[1]), 0.55)):
        if lo < bar < hi:
            print(f"     interval of {name} straddles its bar ({lo:.3f} to {hi:.3f} around {bar:.2f})")
verdict = ("REFUTED" if not any(holds.values()) else
           "SUPPORTED" if all(holds.values()) and all(okC.values()) else "PARTIALLY SUPPORTED")
print(f"  verdict: {verdict}")

print("\nsensitivity of A (share of terminators on top; decides nothing):")
for c in steps:
    i = 0 if c == STOP else 1
    alls = (nxt == c).nonzero()[:, 0]
    have = steps[c][(R.n_stop if c == STOP else R.n_tilde)[steps[c]] > 0]
    early = steps[c][(R.n_stop + R.n_tilde)[steps[c]] > 0]
    print(f"  {NAME[c]}: all steps t = 0..79 {show(share(end_top, alls))} (n={len(alls)}); an earlier {NAME[c]} of hers on "
          f"the page {show(share(end_top, have))} (n={len(have)}); by copy mass {show(ratio(R.mass_end, R.budget, steps[c]))}")
    print(f"     top target is the same terminator she writes: {show(share(R.top_ch == c, steps[c]))}; "
          f"any terminator of hers on the page at {100 * len(early) / len(steps[c]):.1f}% of steps")
on_stop = steps[TILDE][cur[steps[TILDE]] == STOP]
off_stop = steps[TILDE][cur[steps[TILDE]] != STOP]
for name, s_ in (("standing on a 。", on_stop), ("standing on anything else", off_stop)):
    print(f"  ~ steps {name} (n={len(s_)}): top target a ~ {show(share(R.top_ch == TILDE, s_))}, "
          f"a 。 {show(share(R.top_ch == STOP, s_))}, budget {mean(R.budget[s_]):.3f}")

# ---------- secondary ----------
head("S1 — agreement or own say? Every primary step weighted by the odds that she writes the terminator with the pointer off")
for i, c in enumerate(steps):
    w = R.off[:, i]
    allp = prim.nonzero()[:, 0]
    s1 = ratio(w * end_top, w, allp)
    print(f"  {NAME[c]}: terminators on top {show(s1)} (weights sum to {float(w[allp].sum()):.0f} steps); all primary steps "
          f"alike {show(share(end_top, allp))}")
    print(f"     matched steps {TB[c].null[0]:.3f} -> she would end anyway {s1[0]:.3f} -> she did end {TA[c][0]:.3f}; "
          f"did minus would {show(minus(TA[c], s1), '+')}")
    s1b = ratio(w * (R.top_ch == c), w, allp)
    print(f"     the same for a {NAME[c]} on top: would {show(s1b)}, did {show(share(R.top_ch == c, steps[c]))}")

head("S2 — is it special to terminators? How often the top target is the very character she writes")
hit = R.top_ch == nxt
again = R.n_next > 0                                        # what she writes is already on the page
word_steps = (prim & WORD[nxt] & again).nonzero()[:, 0]
groups = {"。": steps[STOP][again[steps[STOP]]], "~": steps[TILDE][again[steps[TILDE]]], "words": word_steps}
for name, s_ in groups.items():
    print(f"  {name:<6s} already on the page (n={len(s_)}): {show(share(hit, s_))}; mean copies there {mean(R.n_next[s_]):.1f}")
bins = ((1, 1), (2, 2), (3, 3), (4, 5), (6, 8), (9, 12), (13, 40))
print("  by number of earlier copies:      " + "".join(f"{(f'{a}-{b}' if a < b else str(a)):>14s}" for a, b in bins))
for name, s_ in groups.items():
    cells = []
    for a, b in bins:
        q = s_[(R.n_next[s_] >= a) & (R.n_next[s_] <= b)]
        cells.append(f"{mean(hit[q]):.3f} ({len(q)})" if len(q) >= 20 else "-")
    print(f"    {name:<30s}" + "".join(f"{x:>14s}" for x in cells))
print("  matched on number of copies (exact) and t (within 10, 10 nearest), word steps from other poems:")
S2 = {}
for c in steps:
    s_ = groups[NAME[c]]
    ix = nearest(s_, word_steps, R.n_next, t[:, None].double(), 10)
    S2[c] = b = matched(s_, ix, hit)
    lo = interval(b.diff[1])[0]
    print(f"    {NAME[c]}: {b.case[0]:.3f} against {b.null[0]:.3f} for words, difference {show(b.diff, '+')} "
          f"(n={b.n}, {100 * b.n / len(s_):.1f}% matched) -> {'special' if lo > 0 else 'nothing special to terminators'}")

head("S3 — rhythm or phrase? Top targets that are matches (the character before the target is the one she has just written)")
for c in steps:
    s_ = steps[c]
    ends, tm = R.end_top[s_], R.top_match[s_]
    n = len(s_)
    print(f"  {NAME[c]} steps: terminator + match {mean(ends & tm):.3f}, terminator without match {mean(ends & ~tm):.3f}, "
          f"other + match {mean(~ends & tm):.3f}, other without match {mean(~ends & ~tm):.3f}")
    both = matched(s_, null[c], R.end_top & R.top_match), matched(s_, null[c], R.end_top & ~R.top_match)
    print(f"     on the matched steps: terminator + match {both[0].null[0]:.3f}, terminator without match {both[1].null[0]:.3f}")
    p = share(R.top_match, s_[ends])
    print(f"     of the terminators on top, matches: {show(p)} -> {'phrase' if p[0] >= 0.80 else 'not all phrase'} (rule 0.80)")
    new = s_[~R.any_match[s_]]
    if len(new) >= 20:
        b = matched(new, null[c][~R.any_match[s_]], R.end_top, ~R.any_match)
        print(f"     current character new to the page (n={len(new)}, {100 * len(new) / n:.1f}% of steps): terminators on top "
              f"{show(share(end_top, new))}; matched {b.case[0]:.3f} against {b.null[0]:.3f}, difference {show(b.diff, '+')} (n={b.n})")
        print(f"     budget there {mean(R.budget[new]):.3f}, against {mean(R.budget[s_[R.any_match[s_]]]):.3f} when a match exists")
    old = s_[R.any_match[s_]]
    print(f"     a match exists (n={len(old)}): match on top {show(share(R.top_match, old))}, terminators on top {show(share(end_top, old))}")

head("S4 — D01's lead: is the budget on terminator steps elevated?")
allsteps = torch.arange(N * T)
for c in steps:
    s_ = (nxt == c).nonzero()[:, 0]
    o_ = (nxt != c).nonzero()[:, 0]
    raw = share(R.budget, s_), share(R.budget, o_)
    b = matched(steps[c], null[c], R.budget)
    up, own = interval(minus(*raw)[1])[0] > 0, interval(b.diff[1])[0] > 0
    print(f"  {NAME[c]} steps, t = 0..79: {show(raw[0])} (n={len(s_)}) against {show(raw[1])} on all others, "
          f"difference {show(minus(*raw), '+')}")
    print(f"     primary steps against their matched steps: {b.case[0]:.3f} against {b.null[0]:.3f}, difference "
          f"{show(b.diff, '+')}")
    print(f"     -> {'elevated in its own right' if own else 'a matter of where she stands' if up else 'not elevated'}")
print("  budget by the character she stands on, t = 0..79:")
for name, z in (("。, writes ~", (cur == STOP) & (nxt == TILDE)), ("。, writes something else", (cur == STOP) & (nxt != TILDE)),
                ("a word, writes 。", WORD[cur] & (nxt == STOP)), ("a word, writes neither", WORD[cur] & ~ended),
                ("~, any", cur == TILDE)):
    z = z.nonzero()[:, 0]
    print(f"    {name:<28s} {show(share(R.budget, z))} (n={len(z)})")
print("  copy mass on 。 or ~ and on everything else, primary steps, against the matched steps:")
for c in steps:
    x, y = matched(steps[c], null[c], R.mass_end), matched(steps[c], null[c], R.budget - R.mass_end)
    print(f"    {NAME[c]} steps: on terminators {x.case[0]:.3f} against {x.null[0]:.3f} ({show(x.diff, '+')}); on the rest "
          f"{y.case[0]:.3f} against {y.null[0]:.3f} ({show(y.diff, '+')})")

head("S5 — which part of the score puts the winner on top? Lead of the top target over the average candidate, in nats")
seen = torch.ones(T, T, dtype=torch.bool).tril()
parts = {}
for name, M in (("character before it", R.before), ("the target itself", R.own), ("position table", P2.expand(N, T, T))):
    avg = (M * seen).sum(-1) / seen.sum(-1)
    parts[name] = (M.reshape(N * T, T).gather(1, R.top[:, None])[:, 0] - avg.flatten())
for c in steps:
    for label, z in (("a terminator on top", R.end_top[steps[c]]), ("something else on top", ~R.end_top[steps[c]])):
        s_ = steps[c][z]
        print(f"  {NAME[c]} steps, {label} (n={len(s_)}): " + ", ".join(
            f"{name} {show(share(v, s_), '+')}" for name, v in parts.items()))
print("  does she ask for the terminator as such? Own part of its candidates minus own part of the word candidates, nats:")
for c in steps:
    is_c = (R.own_page == c)[:, None, :] & seen
    is_w = WORD[R.own_page][:, None, :] & seen
    ask = (R.own * is_c).sum(-1) / is_c.sum(-1).clamp_min(1) - (R.own * is_w).sum(-1) / is_w.sum(-1).clamp_min(1)
    ok = (is_c.any(-1) & is_w.any(-1)).flatten()
    b = matched(steps[c], null[c], ask.flatten(), ok)
    print(f"    {NAME[c]}: on {NAME[c]} steps {show(b.case, '+')}, on the matched steps {show(b.null, '+')}, difference "
          f"{show(b.diff, '+')}; all primary steps {show(share(ask.flatten(), (prim & ok).nonzero()[:, 0]), '+')}")

head("S6 — which copy?")
for c in steps:
    s_ = steps[c][R.top_ch[steps[c]] == c]
    ks = R.k[s_].double()
    many = s_[R.n_next[s_] >= 2]
    line = ", ".join(f"k {a}-{b}: {mean((ks >= a) & (ks <= b)):.3f}" for a, b in ((0, 2), (3, 5), (6, 10), (11, 20), (21, 79)))
    print(f"  {NAME[c]} copied on {NAME[c]} steps (n={len(s_)}): median offset {float(ks.median()):g}; {line}")
    print(f"     two or more to choose from (n={len(many)}): the newest one {show(share(R.newest == R.top, many))}, "
          f"chance {mean(1 / R.n_next[many].double()):.3f}")
stop_at = torch.where(R.ids[:, :T] == STOP, J, -1)
prev_stop = F.pad(stop_at.cummax(1).values[:, :-1], (1, 0), value=-1).flatten()      # newest 。 before the current character
at_stop = (cur == STOP) & (prev_stop >= 0)
same_open = at_stop & (R.top == prev_stop + 1)
for name, s_ in (("~ steps", steps[TILDE]), ("other steps", (prim & (nxt != TILDE)).nonzero()[:, 0])):
    z = s_[at_stop[s_]]
    print(f"  {name} standing on a 。 with an earlier 。 (n={len(z)}): top target is what followed the previous 。 "
          f"{show(share(same_open, z))}; it is a match of any age {show(share(R.top_match, z))}")

head("S7 — looser null for B: same t exactly, same kind of current character (。, ~, other mark, word)")
for c in steps:
    ix = nearest(steps[c], go_on, kind * 1000 + t, feat, 0)
    b = matched(steps[c], ix, end_top)
    b2 = matched(steps[c], ix, R.budget)
    print(f"  {NAME[c]}: {b.case[0]:.3f} against {b.null[0]:.3f}, difference {show(b.diff, '+')} (n={b.n}); budget "
          f"{b2.case[0]:.3f} against {b2.null[0]:.3f}, {show(b2.diff, '+')}")

head("S8 — help or hindrance: odds of the terminator with the pointer against without it (temperature 0.85)")
for i, c in enumerate(steps):
    push = (R.on[:, i] / R.off[:, i]).log()
    s_ = steps[c]
    print(f"  {NAME[c]} steps: mean log ratio {show(share(push, s_), '+')} nats; the pointer lowered the odds of the {NAME[c]} on "
          f"{100 * mean(push[s_] < 0):.1f}% of them; mean odds {100 * mean(R.on[s_, i]):.1f}% with it, {100 * mean(R.off[s_, i]):.1f}% without")
    allp = prim.nonzero()[:, 0]
    print(f"     weighted by her odds without the pointer: mean log ratio {show(ratio(R.off[:, i] * push, R.off[:, i], allp), '+')}, "
          f"lowered on {100 * ratio(R.off[:, i] * (push < 0), R.off[:, i], allp)[0]:.1f}%")

head("S9 — how much of what she writes is copied? Copied probability over total probability, all primary steps, temperature 1")
allp = prim.nonzero()[:, 0]
for name, a, b in (("。", R.copied[:, 0], R.total[:, 0]), ("~", R.copied[:, 1], R.total[:, 1]),
                   ("words", R.mass_word, R.word_total), ("other marks", R.mass_mark, R.mark_total)):
    print(f"  {name:<12s} {show(ratio(a, b, allp))}")
credit = {}
for i, c in enumerate(steps):
    credit[c] = share(R.copied[:, i] / R.total[:, i], steps[c])
    print(f"  on the {NAME[c]} steps themselves, copied share of the odds of {NAME[c]}: {show(credit[c])}")

head("D01's OWN 93 ~ STEPS (seeds 1..24, t = 0..79): what the 0.289 is made of")
z = til.nonzero()[:, 0]
mass = by_char(z, A24) / len(z)
tops = Counter(ch(i) for i in A24.top_ch[z].tolist())
print(f"  mean budget {mean(A24.budget[z]):.3f} = on ~ {float(mass[TILDE]):.3f} + on 。 {float(mass[STOP]):.3f} + on other marks "
      f"{float(mass[MARK].sum()):.3f} + on words {float(mass[WORD].sum()):.3f}")
print(f"  top target a ~ on {int((A24.top_ch[z] == TILDE).sum())} of {len(z)} ({mean(A24.top_ch[z] == TILDE):.3f}), a 。 on "
      f"{int((A24.top_ch[z] == STOP).sum())} ({mean(A24.top_ch[z] == STOP):.3f}), a word on {int(WORD[A24.top_ch[z]].sum())} "
      f"({mean(WORD[A24.top_ch[z]]):.3f})")
print("  most frequent: " + ", ".join(f"{c} x{n}" for c, n in tops.most_common(10)))
z2 = ((A24.cur == STOP) & (A24.nxt != TILDE)).nonzero()[:, 0]
print(f"  same poems, standing on a 。 and writing something else: budget {mean(A24.budget[z2]):.3f} (n={len(z2)})")
z3 = (A24.nxt == STOP).nonzero()[:, 0]
print(f"  same poems, 。 steps: budget {mean(A24.budget[z3]):.3f} (n={len(z3)}), top target a 。 {mean(A24.top_ch[z3] == STOP):.3f}")

head("EXAMPLES — the first six primary steps of each kind, not chosen")
for i, c in enumerate(steps):
    for s_ in steps[c][:6].tolist():
        row = R.copy[g[s_], t[s_], :int(t[s_]) + 1]
        best = row.argsort(descending=True)[:3].tolist()
        ctx = "".join(m.vocab[q] for q in R.ids[g[s_], max(0, int(t[s_]) - 17):int(t[s_]) + 1].tolist()).replace("\n", "/")
        print(f"  seed {R.seeds[int(g[s_])]} t={int(t[s_])}: …{ctx} -> writes {NAME[c]}; holds "
              + ", ".join(f"{ch(R.ids[g[s_], j])} (k={int(t[s_]) - j}, {float(row[j]):.3f})" for j in best)
              + f"; odds {100 * float(R.on[s_, i]):.1f}% with the pointer, {100 * float(R.off[s_, i]):.1f}% without")

# =================================================================================================
# EXPLORATORY — added after the first full run (PREREG.md, Deviations). Run on poems the first run
# did not touch. Nothing below feeds the verdict; the code above is unchanged.
# =================================================================================================
NEW = range(9061, 9121) if SMOKE else range(31001, 32001)
head(f"EXPLORATORY — added after the first full run; {len(NEW)} new poems (seeds {NEW[0]}..{NEW[-1]}) unless stated")


def ask_for(c, r):
    """S5: own part of the candidates c minus own part of the word candidates, and the steps that have both."""
    is_c, is_w = (r.own_page == c)[:, None, :] & seen, WORD[r.own_page][:, None, :] & seen
    a = (r.own * is_c).sum(-1) / is_c.sum(-1).clamp_min(1) - (r.own * is_w).sum(-1) / is_w.sum(-1).clamp_min(1)
    return a.flatten(), (is_c.any(-1) & is_w.any(-1)).flatten()


def line_lengths(r):
    """Characters since the last mark of any kind (。 ~ ， ？ ！ line break, space), and the length of the line before."""
    marks = ~WORD[r.ids[:, :T]]
    now, last, out = torch.zeros(len(marks), dtype=torch.long), torch.zeros(len(marks), dtype=torch.long), []
    for i in range(T):
        last = torch.where(marks[:, i] & (now > 0), now, last)
        now = torch.where(marks[:, i], 0, now + 1)
        out.append(torch.stack([now, last], 1))
    return torch.stack(out, 1).flatten(0, 1)


ask1, ok1 = ask_for(STOP, R)
fit = SimpleNamespace(cur=cur, y=ask1, use=prim & ok1 & WORD[cur], len=line_lengths(R))      # E4 is fitted on the first poems

R = collect(NEW)
print(f"checks on the new poems: vocabulary + copied against stock {R.gap_sum:.1e}, score parts {R.gap_parts:.1e}")
if len(R.ids) != N or not (R.gap_sum < TOL and R.gap_parts < TOL):
    abort("the new poems fail a check")
g, t, cur, nxt = R.g, R.t, R.cur, R.nxt                     # the helpers above now read the new poems
ended = (nxt == STOP) | (nxt == TILDE)
steps = {c: ((nxt == c) & prim).nonzero()[:, 0] for c in (STOP, TILDE)}
feat = torch.stack([v.double() for v in (t, R.n_stop, R.n_tilde, R.depth)], 1)
feat = feat / feat[prim].std(0)
go_on = (prim & ~ended).nonzero()[:, 0]
null = {c: nearest(steps[c], go_on, cur, feat, 10) for c in steps}
learned, end_top, allp = R.copy.log() - P2, R.end_top.double(), prim.nonzero()[:, 0]

print("\nE1. replication")
NC = {}
for i, c in enumerate(steps):
    a, b, q = share(end_top, steps[c]), matched(steps[c], null[c], end_top), forks(c, allp)
    NC[c] = q
    passes = (a[0] >= 0.50, b.diff[0] >= 0.10 and interval(b.diff[1])[0] > 0, q.even[0] >= 0.55 and interval(q.even[1])[0] > 0.50)
    print(f"  {NAME[c]} steps (n={len(steps[c])}): A {show(a)}; B {show(b.diff, '+')} (matched {b.null[0]:.3f}); C {show(q.even)} "
          f"-> A {passes[0]}, B {passes[1]}, C {passes[2]}")
    b = matched(steps[c], null[c], R.budget)
    push, w = (R.on[:, i] / R.off[:, i]).log(), R.off[:, i]
    print(f"     budget {b.case[0]:.3f} against {b.null[0]:.3f} on the matched steps, {show(b.diff, '+')}; the pointer lowered the "
          f"odds of the {NAME[c]} on {100 * mean(push[steps[c]] < 0):.1f}% of them, weighted by her odds without it "
          f"{100 * ratio(w * (push < 0), w, allp)[0]:.1f}%")
    s1 = ratio(w * (R.top_ch == c), w, allp)
    print(f"     a {NAME[c]} on top: did {show(share(R.top_ch == c, steps[c]))}, would {show(s1)}")
for c in steps:
    print(f"  what it holds on {NAME[c]} steps:")
    table(c, 8)

print("\nE2. test C at the right moment: the same pairs, each step weighted by her odds of the terminator with the pointer off")
for i, c in enumerate(steps):
    z = NC[c].z
    at = z[:, 0].long()
    w = R.off[at, i]
    S = torch.zeros(N, 4, dtype=torch.float64).index_add_(0, g[at], z[:, 1:5] * w[:, None])
    near = (float(S[:, 0].sum() / S[:, 1].sum()), (WB @ S[:, 0]) / (WB @ S[:, 1]))
    far = (float(S[:, 2].sum() / S[:, 3].sum()), (WB @ S[:, 2]) / (WB @ S[:, 3]))
    even = ((near[0] + far[0]) / 2, (near[1] + far[1]) / 2)
    print(f"  {NAME[c]} against a word: everywhere {show(NC[c].even)}, where she would write {NAME[c]} anyway {show(even)}")
    cells = []
    for lo, hi in ((0, 0.05), (0.05, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 1.01)):
        k_ = (w >= lo) & (w < hi)
        if int(k_.sum()) >= 50:
            e = (z[k_, 1].sum() / z[k_, 2].sum() + z[k_, 3].sum() / z[k_, 4].sum()) / 2
            cells.append(f"{100 * lo:.0f}-{min(100, 100 * hi):.0f}%: {float(e):.3f} (n={int(k_.sum())})")
    print("     by her odds of it with the pointer off: " + ", ".join(cells))


def ranks(x):
    _, inv, count = torch.unique(x, return_inverse=True, return_counts=True)
    return (count.cumsum(0).double() - (count.double() - 1) / 2)[inv]


def rank_corr(x, y, s_, group=None):
    """Spearman over the steps s_ (ranks taken within group, if given); poems resampled with the ranks held fixed."""
    a, b = torch.zeros(len(s_), dtype=torch.float64), torch.zeros(len(s_), dtype=torch.float64)
    keys = torch.zeros(len(s_), dtype=torch.long) if group is None else group[s_]
    for v in keys.unique():
        k_ = keys == v
        if int(k_.sum()) > 2:
            for out, src in ((a, x), (b, y)):
                r_ = ranks(src[s_][k_])
                out[k_] = (r_ - r_.mean()) / r_.std().clamp_min(1e-12)
    P = torch.zeros(N, 6, dtype=torch.float64).index_add_(0, g[s_], torch.stack([torch.ones_like(a), a, b, a * a, b * b, a * b], 1))

    def corr(S):
        n, sa, sb, saa, sbb, sab = S.unbind(-1)
        return (n * sab - sa * sb) / ((n * saa - sa * sa) * (n * sbb - sb * sb)).sqrt()
    return float(corr(P.sum(0))), corr(WB @ P)


print("\nE3. do her two halves agree? Her odds of the terminator with the pointer off, against the share of the copy budget on it")
places = {STOP: prim & WORD[cur] & (R.n_stop > 0), TILDE: prim & (cur == STOP) & (R.n_tilde > 0)}
for i, c in enumerate(steps):
    s_ = places[c].nonzero()[:, 0]
    x, y = R.off[:, i], R.copied[:, i] / R.budget
    own_n = R.n_stop if c == STOP else R.n_tilde
    print(f"  {NAME[c]}, standing on {'a word' if c == STOP else 'a 。'} (n={len(s_)}): rank correlation {show(rank_corr(x, y, s_), '+')}, "
          f"with the same number of {NAME[c]} on the page {show(rank_corr(x, y, s_, own_n), '+')}")
    order = s_[x[s_].argsort()]
    for j_, part in enumerate(order.tensor_split(5)):
        print(f"     fifth {j_ + 1}: her odds {100 * mean(x[part]):5.1f}%, a {NAME[c]} on top {mean(R.top_ch[part] == c):.3f}, "
              f"share of the budget on {NAME[c]} {float(R.copied[part, i].sum() / R.budget[part].sum()):.3f}, budget {mean(R.budget[part]):.3f}")

print("\nE4. beat or grammar? What sets off the ask for a 。 (own part of 。 minus own part of words), standing on a word")
ask2, ok2 = ask_for(STOP, R)
test, len2 = (prim & ok2 & WORD[cur]).nonzero()[:, 0], line_lengths(R)
train = fit.use.nonzero()[:, 0]
cell = lambda v: v[:, 0].clamp_max(10) * 11 + v[:, 1].clamp_max(10)  # noqa: E731
prev1, prev2 = (F.pad(x.view(-1, T)[:, :-1], (1, 0)).flatten() for x in (fit.cur, cur))
designs = {"the character she stands on": [(fit.cur, cur, V)],
           "line length so far": [(fit.len[:, 0].clamp_max(10), len2[:, 0].clamp_max(10), 11)],
           "line length x length of the line before": [(cell(fit.len), cell(len2), 121)],
           "character + both lengths": [(fit.cur, cur, V), (cell(fit.len), cell(len2), 121)],
           "character + the one before": [(fit.cur, cur, V), (prev1, prev2, V)],
           "character + the one before + both lengths": [(fit.cur, cur, V), (prev1, prev2, V), (cell(fit.len), cell(len2), 121)]}
y1, y2 = fit.y[train], ask2[test]
base = float(y1.mean())
sst = torch.zeros(N, dtype=torch.float64).index_add_(0, g[test], (y2 - y2.mean()) ** 2)
fits = {}
for name, blocks in designs.items():
    one = lambda s_, which: torch.cat([F.one_hot(b[which][s_], b[2]).double() for b in blocks], 1)  # noqa: E731
    X = one(train, 0)
    w = torch.linalg.solve(X.T @ X + 5 * torch.eye(X.shape[1], dtype=torch.float64), X.T @ (y1 - base))
    err = (y2 - base - one(test, 1) @ w) ** 2
    sse = torch.zeros(N, dtype=torch.float64).index_add_(0, g[test], err)
    fits[name] = (1 - float(sse.sum() / sst.sum()), 1 - (WB @ sse) / (WB @ sst))
    print(f"  {name:<42s} explains {show(fits[name])} of the variance on the new poems")
a, b = fits["the character she stands on"], fits["line length x length of the line before"]
print(f"  character over both lengths: {a[0] / b[0]:.1f} times; prediction (at least 2 times) {'held' if a[0] >= 2 * b[0] else 'failed'}")
gain = minus(fits["character + the one before + both lengths"], fits["character + the one before"])
print(f"  what the lengths add once the last two characters are known: {show(gain, '+')}")
print("  ask by line length so far: " + ", ".join(
    f"{n_}: {mean(ask2[test][len2[test, 0] == n_]):+.2f} (n={int((len2[test, 0] == n_).sum())})" for n_ in range(1, 9)))
count = torch.bincount(cur[test], minlength=V)
by = torch.bincount(cur[test], weights=y2, minlength=V) / count.clamp_min(1)
often = [i for i in by.argsort(descending=True).tolist() if count[i] >= 200]
after = torch.bincount(cur[test], weights=(nxt[test] == STOP).double(), minlength=V) / count.clamp_min(1)
word = lambda i: f"{ch(i)} {float(by[i]):+.2f} (。 next {100 * float(after[i]):.0f}%)"  # noqa: E731
print(f"  by character she stands on ({len(often)} with 200 steps or more), highest: " + ", ".join(word(i) for i in often[:8]))
print("     lowest: " + ", ".join(word(i) for i in often[::-1][:8]))
print(f"     rank correlation over these characters, ask against how often a 。 follows: "
      f"{float(torch.corrcoef(torch.stack([ranks(by[often]), ranks(after[often])]))[0, 1]):+.3f}")

print("\nE5. the odd row: 愛 on top on ~ steps")
love, you = m.id["愛"], m.id["你"]
page = R.ids[:, :T]
tail = ((page == STOP) & (F.pad(page[:, :-1], (1, 0)) == you) & (F.pad(page[:, :-2], (2, 0)) == love)).flatten()
s_, z_ = steps[TILDE], steps[TILDE][R.top_ch[steps[TILDE]] == love]
o_ = s_[R.top_ch[s_] != love]
print(f"  {len(z_)} of {len(s_)} ~ steps ({len(z_) / len(s_):.3f}); page ends in 愛你。 on {mean(tail[z_]):.3f} of them; a match on "
      f"{mean(R.top_match[z_]):.3f}; budget {mean(R.budget[z_]):.3f}, top weight {mean(R.top_w[z_]):.3f}, against "
      f"{mean(R.budget[o_]):.3f} and {mean(R.top_w[o_]):.3f} on the other ~ steps")
for name, k_ in (("after 愛你。", prim & tail), ("after any other 。", prim & (cur == STOP) & ~tail)):
    q = k_.nonzero()[:, 0]
    print(f"  {name} (n={len(q)}): a ~ follows {show(share(nxt == TILDE, q))}, budget {show(share(R.budget, q))}, 愛 on top "
          f"{mean(R.top_ch[q] == love):.3f}, a ~ on top {mean(R.top_ch[q] == TILDE):.3f}, her odds of ~ with the pointer off {100 * mean(R.off[q, 1]):.1f}%")

print("\nE6. S2 by number of copies on the page: the top target is the character she writes, against matched word steps")
hit = R.top_ch == nxt
word_steps = (prim & WORD[nxt] & (R.n_next > 0)).nonzero()[:, 0]
for c in steps:
    s_ = steps[c][R.n_next[steps[c]] > 0]
    for lo, hi in ((1, 1), (2, 8), (9, 80)):
        q = s_[(R.n_next[s_] >= lo) & (R.n_next[s_] <= hi)]
        if len(q) >= 100:
            b = matched(q, nearest(q, word_steps, R.n_next, t[:, None].double(), 10), hit)
            print(f"  {NAME[c]}, {lo}-{hi} copies: {b.case[0]:.3f} against {b.null[0]:.3f} for words, {show(b.diff, '+')} (n={b.n})")

print("\nE7. outvoted? Steps standing on a 。 with an earlier 。: what is on offer, what is on top, where the copy mass lies")
stop_at = torch.where(R.ids[:, :T] == STOP, J, -1)
prev_stop = F.pad(stop_at.cummax(1).values[:, :-1], (1, 0), value=-1).flatten()
rows, mm = R.copy.flatten(0, 1), R.is_match.flatten(0, 1)
is_tilde, is_first = (R.own_page == TILDE)[g], J[None] == (prev_stop + 1)[:, None]
supply = (mm & is_tilde).sum(1).double() / mm.sum(1).clamp_min(1)
kinds = {"a ~ that followed an earlier 。": mm & is_tilde, "the start of the line she has just finished": is_first & ~is_tilde,
         "the start of an older line": mm & ~is_tilde & ~is_first}
kinds["anything else (no match)"] = ~torch.stack(list(kinds.values())).any(0)
at_stop = prim & (cur == STOP) & (prev_stop >= 0)
for name, k_ in (("~ steps", at_stop & (nxt == TILDE)), ("steps that go on", at_stop & ~ended)):
    q = k_.nonzero()[:, 0]
    print(f"  {name} (n={len(q)}): {mean(mm[q].sum(1)):.1f} matches on offer, share of them that are ~ {show(share(supply, q))}")
    for lab, M in kinds.items():
        print(f"     {lab:<44s} on top {show(share(M.gather(1, R.top[:, None])[:, 0], q))}, share of the copy mass "
              f"{show(ratio((rows * M).sum(1), R.budget, q))}")
q = (at_stop & (R.n_tilde > 0)).nonzero()[:, 0]
top_free = learned.reshape(N * T, T).argmax(1)              # top target with the position table taken out (D09's "content only")
free_ch = R.ids[g, top_free]
for c in steps:
    print(f"  {NAME[c]} steps, position table taken out: a {NAME[c]} on top {show(share(free_ch == c, steps[c]))}, as it is "
          f"{show(share(R.top_ch == c, steps[c]))}")
print("  share of ~ among the matches on offer, by fifth of her odds of ~ with the pointer off (as in E3): " + ", ".join(
    f"{mean(supply[part]):.3f}" for part in q[R.off[q, 1].argsort()].tensor_split(5)))
print(f"  rank correlation of those odds with that share {show(rank_corr(R.off[:, 1], supply, q), '+')}")

print("\nE8. the same comparison inside one poem: each terminator step against the nearest step before and the nearest after it")
print("    in the same poem that stands on the same character and goes on (steps without both are left out)")
for i, c in enumerate(steps):
    pair = torch.full((len(steps[c]), 2), -1)
    lists = {}
    for s_ in go_on.tolist():
        lists.setdefault((int(g[s_]), int(cur[s_])), []).append(s_)
    for n_, s_ in enumerate(steps[c].tolist()):
        same = lists.get((int(g[s_]), int(cur[s_])), [])
        lower, upper = [x for x in same if x < s_], [x for x in same if x > s_]
        if lower and upper:
            pair[n_] = torch.tensor([lower[-1], upper[0]])
    b, b2 = matched(steps[c], pair, end_top), matched(steps[c], pair, R.budget)
    print(f"  {NAME[c]} steps (n={b.n} of {len(steps[c])}): terminators on top {b.case[0]:.3f} against {b.null[0]:.3f}, {show(b.diff, '+')}; "
          f"budget {b2.case[0]:.3f} against {b2.null[0]:.3f}, {show(b2.diff, '+')}")
    both = pair[(pair >= 0).all(1)]
    print(f"     the neighbour before: terminators on top {mean(end_top[both[:, 0]]):.3f}, budget {mean(R.budget[both[:, 0]]):.3f}, "
          f"{mean(R.depth[both[:, 0]]):.1f} characters since the last ~; the one after: {mean(end_top[both[:, 1]]):.3f}, "
          f"{mean(R.budget[both[:, 1]]):.3f}, {mean(R.depth[both[:, 1]]):.1f}")

print("\nE9. ~ steps against all other steps standing on a 。, by regression: same place in the text, across poems and within poems")
cs_ = (R.ids[:, :T] == STOP).cumsum(1)
line_no = (cs_ - torch.where(R.ids[:, :T] == TILDE, cs_, -1).cummax(1).values).flatten()       # which line of the stanza ends here
q = (prim & (cur == STOP) & ((nxt == TILDE) | ~ended)).nonzero()[:, 0]
cols = [(nxt == TILDE).double(), t / 80, (t / 80) ** 2, R.n_stop / 10, R.n_tilde / 4, (R.n_tilde / 4) ** 2]
cols += [((R.depth >= lo) & (R.depth <= hi)).double() for lo, hi in ((6, 10), (11, 20), (21, 40), (41, 79))]
cols += [(line_no == 2).double(), (line_no == 3).double(), (line_no >= 4).double()]
X = torch.stack([v.double()[q] for v in cols], 1)
Y = torch.stack([v.double()[q] for v in (R.budget, R.top_ch == TILDE, R.copied[:, 1], R.budget - R.copied[:, 1])], 1)


def slopes(X, Y):
    """Least squares; the coefficient of 'she writes ~' for each outcome, with poems resampled."""
    d = X.shape[1]
    A = torch.zeros(N, d * d, dtype=torch.float64).index_add_(0, g[q], (X[:, :, None] * X[:, None, :]).flatten(1))
    B_ = torch.zeros(N, d * Y.shape[1], dtype=torch.float64).index_add_(0, g[q], (X[:, :, None] * Y[:, None, :]).flatten(1))
    solve = lambda a, b: torch.linalg.solve(a.view(-1, d, d) + 1e-9 * torch.eye(d, dtype=torch.float64), b.view(-1, d, Y.shape[1]))[:, 0]  # noqa: E731
    point, draws = solve(A.sum(0), B_.sum(0))[0], solve(WB @ A, WB @ B_)
    return [(float(point[j]), draws[:, j]) for j in range(Y.shape[1])]


def center(M):
    n = torch.bincount(g[q], minlength=N).double().clamp_min(1)
    return M - (torch.zeros(N, M.shape[1], dtype=torch.float64).index_add_(0, g[q], M) / n[:, None])[g[q]]


one_ = torch.ones(len(q), 1, dtype=torch.float64)
raw_ = slopes(torch.cat([X[:, :1], one_], 1), Y)
across = slopes(torch.cat([X, one_], 1), Y)
within = slopes(center(X), center(Y))
print(f"  {len(q)} steps, {int((nxt[q] == TILDE).sum())} of them write ~. Held fixed: t, 。 and ~ on the page, characters since the last ~, line of the stanza")
for j_, name in enumerate(("copy budget", "a ~ on top", "copy mass on ~", "copy mass on the rest")):
    print(f"  {name:<22s} writes ~ minus goes on: raw {show(raw_[j_], '+')}, same place {show(across[j_], '+')}, same place and same poem {show(within[j_], '+')}")

print()
end_sha = sha()
print(f"weights sha256 at the end {end_sha}: {'unchanged' if end_sha == SHA else 'CHANGED'}")
print(f"runtime {time.time() - START:.0f} s, peak memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB")
