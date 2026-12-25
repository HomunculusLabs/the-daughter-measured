"""D10 — window slide continuity (run 20261224-wave2-D10). Rules and definitions: PREREG.md.

Usage: ~/Projects/daughter-eim1/.venv/bin/python analyze.py 2>/dev/null | tee output.txt
Poems and their forks are written to corpus.jsonl as they are made, so an interrupted run
resumes. Delete that file to regenerate everything (about 15 minutes on one thread).
"""
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))      # lane root
from tools.common import WDIR, load, poem  # noqa: E402

import torch  # noqa: E402

torch.set_grad_enabled(False)

N_POEMS = int(os.environ.get("D10_POEMS", 200))                  # smaller only for smoke tests
N_CHARS, TEMP = 320, 0.85
SEEDS = list(range(1, N_POEMS + 1))
PERIOD, HALF = 128, 64
EXPECTED = [129, 193, 257]
KEEP = {"FULL": 127, "KEEP32": 32, "KEEP16": 16, "WIPED": 0}     # characters kept besides the newest
ARMS = ["FULL", "CUT", "KEEP32", "KEEP16", "WIPED"]
SEES = {"FULL": 128, "CUT": 65, "KEEP32": 33, "KEEP16": 17, "WIPED": 1}
H_LIST = list(range(1, 17)) + [24, 32, 40, 48, 56, 64]           # steps after a slide, same-text check
MIN = 5                                                          # content characters per unit
N_SHUFFLE, N_BOOT, STAT_SEED = 10_000, 2000, 20261224
CORPUS = os.path.join(HERE, "corpus.jsonl")

m = load(threads=1)
TILDE = m.id["~"]
NOT_CONTENT = {m.id[c] for c in "~＊\n 。，？！"}
IS_CONTENT = torch.tensor([i not in NOT_CONTENT for i in range(len(m.vocab))])
LN2 = math.log(2)
T0 = time.time()


def head(title):
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)


def show(ids):
    return m.decode(ids).replace("\n", "⏎")


# ------------------------------------------------------------------ generation

def step(window):
    cache = {}
    lp = m.forward(torch.tensor([window]), cache)[0, -1]
    return lp, cache["copy"][0, -1]


def draw(lp, g):
    lp = lp.clone()
    lp[1] = -torch.inf                                           # never the unknown character
    return int(torch.multinomial((lp / TEMP).softmax(-1), 1, generator=g))


def real_poem(seed, n=N_CHARS):
    """Daughter.generate, step for step, keeping notes. A slide is a step at which the window
    did not get longer."""
    g = torch.Generator().manual_seed(seed)
    ids, window = m.encode("~"), []
    nxt = ids[-1]
    budget, slides, states, notes = [], [], {}, {}
    for s in range(1, n + 1):
        had = len(window)
        window = m._push(window, nxt)
        if len(window) <= had:
            slides.append(s)
            states[s] = g.get_state()                            # before the draw at step s
        lp, copy = step(window)
        if slides and s - slides[-1] + 1 in H_LIST:
            notes[s] = (lp, copy)
        budget.append(float(copy.sum()))
        nxt = draw(lp, g)
        ids.append(nxt)
    return ids, budget, slides, states, notes


def fork(ids, b, keep, state, n=HALF):
    """Write n characters from step b on, seeing the newest character and `keep` before it."""
    g = torch.Generator()
    g.set_state(state)
    window = ids[b - 1 - keep: b]
    assert len(window) == keep + 1
    out, budget, first = [], [], None
    for _ in range(n):
        lp, copy = step(window)
        if first is None:
            first = (lp, copy)
        budget.append(float(copy.sum()))
        out.append(draw(lp, g))
        window = (window + [out[-1]])[-PERIOD:]
    return out, budget, first


def kl_bits(lp, lq):
    return float((lp.exp() * (lp - lq)).sum()) / LN2


def make(seed):
    ids, budget, slides, states, notes = real_poem(seed)
    rec = {"seed": seed, "ids": ids, "budget": budget, "slides": slides, "at": []}
    for b in slides:
        text, odds, means = {"CUT": ids[b: b + HALF]}, {"CUT": notes[b]}, {}
        means["CUT"] = sum(budget[b - 1: b - 1 + HALF]) / HALF
        for arm, keep in KEEP.items():
            text[arm], bud, odds[arm] = fork(ids, b, keep, states[b])
            means[arm] = sum(bud) / HALF
        full_lp, full_copy = odds["FULL"]
        n_lost = PERIOD - (HALF + 1)                             # 63 characters only FULL sees
        same_budget, same_kl = [], []
        for h in H_LIST:                                         # the real text, 128 visible
            s = b + h - 1
            lp, copy = step(ids[s - PERIOD: s])
            same_budget.append(float(copy.sum()))
            same_kl.append(kl_bits(lp, notes[s][0]))
        rec["at"].append({
            "b": b, "text": text, "cycle_budget": means,
            "same_budget": same_budget, "same_kl": same_kl,
            "kl": {a: kl_bits(full_lp, odds[a][0]) for a in ARMS},
            "top1": {a: int(full_lp.argmax()) == int(odds[a][0].argmax()) for a in ARMS},
            "p_tilde": {a: float(odds[a][0][TILDE].exp()) for a in ARMS},
            "copy_lost": float(full_copy[:n_lost].sum()),        # FULL's copy mass on D
            "copy_kept": float(full_copy[n_lost:].sum()),        # and on K
            "copy_cut": float(odds["CUT"][1].sum()),             # CUT's, all on K
            "top_in_lost": int(full_copy.argmax()) < n_lost,
        })
    return rec


def config_tag():
    sha = hashlib.sha256(open(os.path.join(WDIR, "model.safetensors"), "rb").read()).hexdigest()
    return {"sha256": sha, "chars": N_CHARS, "temp": TEMP, "keep": KEEP, "h": H_LIST, "torch": torch.__version__}


# ------------------------------------------------------------------ setup and gates

head("D10 — window slide continuity: setup")
tag = config_tag()
have = {}
if os.path.exists(CORPUS):
    lines = open(CORPUS, encoding="utf8").read().splitlines()
    if lines and json.loads(lines[0]) == tag:
        have = {r["seed"]: r for r in map(json.loads, lines[1:])}
if not have:
    with open(CORPUS, "w", encoding="utf8") as f:
        f.write(json.dumps(tag) + "\n")
loaded = sum(s in have for s in SEEDS)
print(f"poems: {N_POEMS} (seeds 1..{N_POEMS}), prompt '~', {N_CHARS} characters each, "
      f"temperature {TEMP}, torch threads {torch.get_num_threads()}")
print("weights sha256: " + tag["sha256"])

head("GATES")
ok = True
for s in (1, 2, 3):
    ids, budget, slides, states, _ = real_poem(s)
    same = m.decode(ids) == poem(m, s, n=N_CHARS, temperature=TEMP)
    forks = [fork(ids, b, HALF, states[b])[0] == ids[b: b + HALF] for b in slides]
    stored = "not stored yet"
    if s in have:
        stored = have[s]["ids"] == ids and have[s]["budget"] == budget
        ok &= stored
    ok &= same and all(forks) and slides == EXPECTED
    print(f"seed {s}: G1 instrumented text == m.generate over {N_CHARS} characters: {same}; "
          f"G3 fork with {HALF} kept rewrites the real cycle: {forks}; "
          f"slides at steps {slides}; matches corpus.jsonl: {stored}")
if not ok:
    print("FATAL: gate failed")
    sys.exit(1)

t = time.time()
with open(CORPUS, "a", encoding="utf8") as f:
    for s in SEEDS:
        if s not in have:
            have[s] = make(s)
            f.write(json.dumps(have[s]) + "\n")
            f.flush()
            print(f"poem {s} ({time.time() - t:.0f} s)", file=sys.stderr)
P = [have[s] for s in SEEDS]
print(f"corpus: {loaded} poems read from corpus.jsonl, {N_POEMS - loaded} generated in this run")

good = all(r["slides"] == EXPECTED for r in P)
print(f"G2 slides at steps {EXPECTED} in every poem: {good} ({sum(len(r['slides']) for r in P)} slides)")
if not good:
    sys.exit(1)


def stanza_pos(ids):
    """for step s = 1..: characters since the last `~` before it (0 = first of a stanza)"""
    last, out = 0, []
    for p in range(1, len(ids)):
        if ids[p - 1] == TILDE:
            last = p - 1
        out.append(p - 1 - last)
    return out


POS = [stanza_pos(r["ids"]) for r in P]
d01 = [(x, y) for r, ps in zip(P[:24], POS) for x, y in zip(r["budget"][:80], ps[:80])]
mean = lambda v: sum(v) / len(v) if v else float("nan")  # noqa: E731
g4 = (f"{mean([x for x, _ in d01]):.3f}", sum(r["ids"][1:81].count(TILDE) for r in P[:24]),
      f"{mean([x for x, y in d01 if y == 0]):.3f}", f"{mean([x for x, y in d01 if y == 1]):.3f}")
good = g4 == ("0.261", 93, "0.113", "0.101")
print(f"G4 D01 again (seeds 1..24, first 80 steps): mean copy budget {g4[0]}, {g4[1]} '~', "
      f"first two characters of a stanza {g4[2]} / {g4[3]}: {'OK' if good else 'MISMATCH'}")
if not good:
    sys.exit(1)
worst = max(abs(a["same_budget"][-1] - r["budget"][a["b"] + 62]) for r in P for a in r["at"])
print(f"G5 64 steps after a slide both windows are the same text, largest budget difference: {worst:.1e}")
if worst > 1e-12:
    sys.exit(1)
bias = m.W["bias"]                                               # one row per window position
spread = max(float(torch.diagonal(m.W[f"position.{i}"], offset=-k).max()
                   - torch.diagonal(m.W[f"position.{i}"], offset=-k).min())
             for i in range(3) for k in range(PERIOD))
print(f"structure: largest difference between rows of the output bias {float((bias - bias[:1]).abs().max()):.1e}; "
      f"largest spread at one distance in the position tables {spread:.1e}")

# ------------------------------------------------------------------ units

K = len(EXPECTED)
N = N_POEMS


def n_content(ids):
    return sum(i not in NOT_CONTENT for i in ids)


def before_unit(F, b):
    """stanza in progress at step b, extended backwards until it has MIN content characters"""
    lo = max(0, b - PERIOD)
    for p in range(b - 1, lo - 1, -1):
        if F[p] == TILDE and n_content(F[p + 1: b]) >= MIN:
            return p + 1
    return lo if n_content(F[lo: b]) >= MIN else None


def after_unit(prev, A):
    """first stanza whose first character is written after the slide -> (start, end) in A"""
    seq = [prev] + A
    marks = [i for i, c in enumerate(seq) if c == TILDE]
    if not marks:
        return None
    start = marks[0] + 1
    for end in marks[1:] + [len(seq)]:
        if n_content(seq[start: end]) >= MIN:
            return start - 1, end - 1
    return None


def rest_unit(prev, A):
    """what is written after the slide before the interrupted stanza closes"""
    if prev == TILDE:
        return None
    end = A.index(TILDE) if TILDE in A else len(A)
    return (0, end) if n_content(A[:end]) >= MIN else None


def counts(ids):
    v = torch.zeros(len(m.vocab), dtype=torch.float64)
    for i in ids:
        if i not in NOT_CONTENT:
            v[i] += 1
    return v


def stack(units):
    """list over slides of lists over poems of id lists (or None) -> [K, N, 384] counts, [K, N] valid"""
    c = torch.stack([torch.stack([counts(u) if u is not None else counts([]) for u in row]) for row in units])
    return c, c.sum(-1) >= MIN


written = counts([c for r in P for c in r["ids"][1:]])
FREQ = written / written.sum()

before, before_start = [], []
for k in range(K):
    starts = [before_unit(r["ids"], EXPECTED[k]) for r in P]
    before_start.append(starts)
    before.append([r["ids"][s: EXPECTED[k]] for r, s in zip(P, starts)])
B_cnt, B_ok = stack(before)
assert bool(B_ok.all())

cycle = {a: [[r["at"][k]["text"][a] for r in P] for k in range(K)] for a in ARMS}
prev = [[r["ids"][EXPECTED[k] - 1] for r in P] for k in range(K)]


def pick(fn, a):
    spans = [[fn(prev[k][i], cycle[a][k][i]) for i in range(N)] for k in range(K)]
    units = [[None if sp is None else cycle[a][k][i][sp[0]: sp[1]] for i, sp in enumerate(row)]
             for k, row in enumerate(spans)]
    return spans, units


after_span, after, A_cnt, A_ok = {}, {}, {}, {}
for a in ARMS:
    after_span[a], after[a] = pick(after_unit, a)
    A_cnt[a], A_ok[a] = stack(after[a])

head("UNITS")
n_slides = N * K
lens = [n_content(u) for row in before for u in row]
inside = [[EXPECTED[k] - 1 - HALF <= before_start[k][i] for i in range(N)] for k in range(K)]
print(f"slides: {n_slides}")
print(f"BEFORE, the stanza in progress: median {sorted(lens)[len(lens) // 2]} content characters, "
      f"mean {mean(lens):.1f}")
n_in = sum(map(sum, inside))
print(f"still completely visible after the slide in {n_in} of {n_slides} slides ({100 * n_in / n_slides:.1f}%)")
print("AFTER, the first new stanza:")
print("  arm      sees   slides with one      content characters (mean)   opens after (mean steps)")
for a in ARMS:
    n = int(A_ok[a].sum())
    size = float(A_cnt[a].sum() / n)
    opens = mean([sp[0] for row in after_span[a] for sp in row if sp is not None])
    print(f"  {a:7s} {SEES[a]:4d}   {n:4d} ({100 * n / n_slides:4.1f}%)          {size:5.1f}"
          f"                       {opens:5.1f}")

# ------------------------------------------------------------------ similarity statistics

g = torch.Generator().manual_seed(STAT_SEED)
PERMS = torch.stack([torch.randperm(N, generator=g) for _ in range(N_SHUFFLE)])
draws = torch.randint(0, N, (N_BOOT, N), generator=g)
BOOT = torch.zeros(N_BOOT, N, dtype=torch.float64).scatter_add_(
    1, draws, torch.ones(N_BOOT, N, dtype=torch.float64))
ONE = torch.ones(1, N, dtype=torch.float64)
IDX = torch.arange(N)


def centred(rows):
    return rows - FREQ @ rows


def sims(cb, ca, rows):
    """[K, N, N] cosines, BEFORE of poem i (row) against AFTER of poem j (column)"""
    u, v = cb @ rows, ca @ rows
    u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-30)
    v = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-30)
    return u @ v.transpose(1, 2)


def carry(M, V, w):
    """true-pair mean and null-pair mean for poem weights w [B, N], on the slides in V [K, N].
    Null = other poems, same slide number, weighted like the true pairs. NaN = missing pair."""
    t = u = tot = 0
    for Mk, vk in zip(M, V):
        ok = (vk[:, None] & vk[None, :] & ~Mk.isnan()).double()
        x = torch.nan_to_num(Mk) * ok
        n = (w * ok.diagonal()).sum(1)
        off = ((w @ x) * w).sum(1) - (w ** 2 * x.diagonal()).sum(1)
        pairs = ((w @ ok) * w).sum(1) - (w ** 2 * ok.diagonal()).sum(1)
        some = pairs > 0                                         # one poem alone has no null: leave it out
        t = t + torch.where(some, (w * x.diagonal()).sum(1), 0.0)
        u = u + torch.where(some, n * off / pairs.clamp_min(1), 0.0)
        tot = tot + torch.where(some, n, 0.0)
    return t / tot, u / tot


def ci(x):
    x = x[~x.isnan()]
    if len(x) == 0:
        return float("nan"), float("nan")
    q = torch.quantile(x, torch.tensor([0.025, 0.975], dtype=torch.float64))
    return float(q[0]), float(q[1])


def leg_a(M, vb, va):
    """shuffle whole poems against each other"""
    obs = carry(M, vb & va, ONE)[0].item()
    s = c = 0
    for Mk, b, a in zip(M, vb, va):
        x = Mk[IDX, PERMS]
        ok = b[None, :] & a[PERMS] & ~x.isnan()
        s = s + torch.where(ok, x, 0.0).sum(1)
        c = c + ok.sum(1)
    dist = s / c
    bar = float(torch.quantile(dist, 0.95))
    return obs, bar, (1 + int((dist >= obs).sum())) / (1 + N_SHUFFLE)


def retention(Ma, Mf, V):
    """C(arm) / C(FULL) on slides V, with a poem-level bootstrap"""
    out = []
    for w in (ONE, BOOT):
        ta, ua = carry(Ma, V, w)
        tf, uf = carry(Mf, V, w)
        out.append((ta, ua, tf, uf))
    (ta, ua, tf, uf), (bta, bua, btf, buf) = out
    ca, cf = (ta - ua).item(), (tf - uf).item()
    return {"n": int(V.sum()), "sim": ta.item(), "null": ua.item(), "C": ca, "C_full": cf,
            "C_ci": ci(bta - bua), "C_full_ci": ci(btf - buf),
            "R": ca / cf, "R_ci": ci((bta - bua) / (btf - buf)),
            "diff": (ta - tf).item(), "diff_ci": ci(bta - btf)}


def judge(a_full, a_cut, r, r_wiped):
    """the verdict rules of PREREG.md, first one that applies"""
    if not a_full[0] >= a_full[1]:
        return "NO STRUCTURE"
    if not a_cut[0] >= a_cut[1] or r["R"] <= 0.50:
        return "REFUTED"
    if r["R"] >= 0.80 and r["R_ci"][0] >= 0.50 and r_wiped["R"] <= 0.50:
        return "SUPPORTED"
    return "PARTIALLY SUPPORTED"


def run_test(cb, okb, ca, oka, rows, arms=ARMS):
    M = {a: sims(cb, ca[a], rows) for a in arms}
    legs = {a: leg_a(M[a], okb, oka[a]) for a in arms}
    ret = {a: retention(M[a], M["FULL"], okb & oka[a] & oka["FULL"]) for a in arms}
    return M, legs, ret


def f3(x):
    return f"{x:+.3f}"


def table(legs, ret, arms=ARMS):
    print("  arm      sees   mean similarity   shuffled 95th pct   p(shuffle)   leg A")
    for a in arms:
        o, bar, p = legs[a]
        print(f"  {a:7s} {SEES[a]:4d}   {f3(o)}            {f3(bar)}              {p:.4f}       "
              f"{'pass' if o >= bar else 'fail'}")
    print("  carry-over C = true pairs - other poems; retention R = C(arm) / C(FULL), same slides:")
    print("  arm      slides  true    null    C      95% interval       C(FULL)   R     95% interval     "
          "true minus FULL")
    for a in arms:
        r = ret[a]
        print(f"  {a:7s} {r['n']:4d}   {f3(r['sim'])}  {f3(r['null'])}  {f3(r['C'])} [{f3(r['C_ci'][0])}, "
              f"{f3(r['C_ci'][1])}]   {f3(r['C_full'])}   {r['R']:5.2f}  [{r['R_ci'][0]:.2f}, {r['R_ci'][1]:.2f}]   "
              f"{f3(r['diff'])} [{f3(r['diff_ci'][0])}, {f3(r['diff_ci'][1])}]")


head("PRIMARY — similarity of the stanza in progress and the first new stanza (centred m.embed)")
ROWS = centred(m.embed)
M0, L0, R0 = run_test(B_cnt, B_ok, A_cnt, A_ok, ROWS)
table(L0, R0)

verdict = judge(L0["FULL"], L0["CUT"], R0["CUT"], R0["WIPED"])
print()
print("rules from PREREG.md:")
print(f"  leg A, FULL: {f3(L0['FULL'][0])} >= {f3(L0['FULL'][1])} ? {L0['FULL'][0] >= L0['FULL'][1]}")
print(f"  leg A, CUT:  {f3(L0['CUT'][0])} >= {f3(L0['CUT'][1])} ? {L0['CUT'][0] >= L0['CUT'][1]}")
print(f"  leg B: R(CUT) = {R0['CUT']['R']:.2f}, interval {R0['CUT']['R_ci'][0]:.2f} to {R0['CUT']['R_ci'][1]:.2f} "
      f"(needs >= 0.80, lower end >= 0.50)")
print(f"  sensitivity: R(WIPED) = {R0['WIPED']['R']:.2f} (needs <= 0.50)")
print(f"PREREGISTERED VERDICT: {verdict}")

# ------------------------------------------------------------------ copy budget

head("COPY BUDGET — is a slide like a new stanza?")


def boot_ratio(num, den):
    """1 - sum(num) / sum(den) over poems, with interval; num, den [N]"""
    pt = 1 - (num.sum() / den.sum()).item()
    return pt, ci(1 - (BOOT @ num) / (BOOT @ den))


bud = torch.tensor([r["budget"] for r in P], dtype=torch.float64)                      # [N, 320], step s at s-1
cut_h = torch.tensor([[[r["budget"][a["b"] + h - 2] for h in H_LIST] for a in r["at"]] for r in P],
                     dtype=torch.float64)                                              # [N, K, H]
full_h = torch.tensor([[a["same_budget"] for a in r["at"]] for r in P], dtype=torch.float64)
q, q_ci = boot_ratio(cut_h[:, :, :2].sum((1, 2)), full_h[:, :, :2].sum((1, 2)))
pos = torch.tensor(POS)
late = torch.zeros(N_CHARS, dtype=torch.bool)
late[128:] = True
first2 = (pos <= 1) & late
sum2, n2 = (bud * first2).sum(1), first2.sum(1).double()
allm, alln = bud[:, 128:].sum(1), torch.full((N,), float(N_CHARS - 128), dtype=torch.float64)
c_pt = 1 - ((sum2.sum() / n2.sum()) / (allm.sum() / alln.sum())).item()
c_ci = ci(1 - ((BOOT @ sum2) / (BOOT @ n2)) / ((BOOT @ allm) / (BOOT @ alln)))
print("same text, CUT window against 128 characters visible, mean over all slides:")
print("  steps after slide   CUT     128 visible   change   relative   95% interval of the relative change")
for lab, sel in [("1", [1]), ("2", [2]), ("1-2", [1, 2]), ("3-8", list(range(3, 9))),
                 ("9-16", list(range(9, 17))), ("24", [24]), ("32", [32]), ("40", [40]), ("48", [48]),
                 ("56", [56]), ("64", [64])]:
    ix = [H_LIST.index(h) for h in sel]
    x, y = cut_h[:, :, ix], full_h[:, :, ix]
    rel, rci = boot_ratio(x.sum((1, 2)), y.sum((1, 2)))
    print(f"  {lab:>6s}             {x.mean():.3f}     {y.mean():.3f}      {f3((x.mean() - y.mean()).item())}   "
          f"{-100 * rel:+5.1f}%     [{-100 * rci[1]:+.1f}%, {-100 * rci[0]:+.1f}%]")
print("real poems as written, mean budget by step around the slide (0 = first step after it):")
rowb = [torch.stack([bud[:, b - 1 + d] for b in EXPECTED]).mean().item() for d in range(-8, 9)]
print("  " + "  ".join(f"{d:+d}:{x:.3f}" for d, x in zip(range(-8, 9), rowb)))
rb = [torch.stack([bud[:, b - 1 + d] for b in EXPECTED]).mean().item() for d in (-2, -1, 0, 1)]
print(f"  last two steps before {mean(rb[:2]):.3f}, first two after {mean(rb[2:]):.3f}")
m0 = (bud * ((pos == 0) & late)).sum() / ((pos == 0) & late).sum()
m1 = (bud * ((pos == 1) & late)).sum() / ((pos == 1) & late).sum()
print(f"after a '~' in the same poems, steps 129-320: first character {m0:.3f}, second {m1:.3f}, "
      f"both {(sum2.sum() / n2.sum()).item():.3f} (n={int(n2.sum())}); all steps {(allm.sum() / alln.sum()).item():.3f}")
print(f"  c = {c_pt:.3f}  [{c_ci[0]:.3f}, {c_ci[1]:.3f}]   drop after '~': {100 * c_pt:.1f}%  "
      f"(D01's own numbers: {100 * (1 - (0.113 + 0.101) / 2 / 0.261):.1f}%)")
print(f"  q = {q:.3f}  [{q_ci[0]:.3f}, {q_ci[1]:.3f}]   drop at a slide:  {100 * q:.1f}%")
label = "RESET-LIKE" if q >= c_pt / 2 else ("CONTINUOUS" if q <= 0.10 else "DIP")
print(f"LABEL (RESET-LIKE if q >= {c_pt / 2:.3f}, CONTINUOUS if q <= 0.10): {label}")

# ------------------------------------------------------------------ secondary analyses

head("S1 — the literal bar: 95th percentile of single random pairs")
for a in ("CUT", "FULL"):
    V = B_ok & A_ok[a]
    off = torch.cat([Mk[v][:, v][~torch.eye(int(v.sum()), dtype=torch.bool)] for Mk, v in zip(M0[a], V)])
    true = torch.cat([Mk.diagonal()[v] for Mk, v in zip(M0[a], V)])
    bar = float(torch.quantile(off, 0.95)) if off.numel() < 16_000_000 else float("nan")
    print(f"  {a:4s}: bar {f3(bar)} over {off.numel()} random pairs; average slide {f3(true.mean().item())} "
          f"({'passes' if true.mean() >= bar else 'below the bar'}), median slide {f3(true.median().item())}; "
          f"slides above the bar {100 * (true >= bar).double().mean():.1f}%; "
          f"the average slide beats {100 * (off < true.mean()).double().mean():.1f}% of random pairs")

head("S2 — natural control: step 65 of the same poems, 65 characters visible, nothing cut")
b65 = [r["ids"][before_unit(r["ids"], 65): 65] for r in P]
a65 = []
for r in P:
    A = r["ids"][65: 65 + HALF]
    sp = after_unit(r["ids"][64], A)
    a65.append(None if sp is None else A[sp[0]: sp[1]])
cb65, ob65 = stack([b65])
ca65, oa65 = stack([a65])
M65 = sims(cb65, ca65, ROWS)
o65 = leg_a(M65, ob65, oa65)
t65, u65 = carry(M65, ob65 & oa65, ONE)
bt65, bu65 = carry(M65, ob65 & oa65, BOOT)
lo, hi = ci(bt65 - bu65)
print(f"  slides with both units {int((ob65 & oa65).sum())} of {N}; true {f3(t65.item())}, null {f3(u65.item())}, "
      f"C {f3((t65 - u65).item())} [{f3(lo)}, {f3(hi)}], p(shuffle) {o65[2]:.4f}")
print("by slide, same slides for both arms:")
for k in range(K):
    Vk = (B_ok & A_ok["CUT"] & A_ok["FULL"])[k: k + 1]
    r = retention(M0["CUT"][k: k + 1], M0["FULL"][k: k + 1], Vk)
    print(f"  slide {k + 1} (step {EXPECTED[k]}): n {r['n']}, C(CUT) {f3(r['C'])} [{f3(r['C_ci'][0])}, {f3(r['C_ci'][1])}], "
          f"C(FULL) {f3(r['C_full'])} [{f3(r['C_full_ci'][0])}, {f3(r['C_full_ci'][1])}], R {r['R']:.2f}")

head("S9 — split by whether the stanza in progress is still completely visible after the slide")
IN = torch.tensor(inside)
for lab, sel in (("completely visible", IN), ("partly dropped", ~IN)):
    V = B_ok & A_ok["CUT"] & A_ok["FULL"] & sel
    r = retention(M0["CUT"], M0["FULL"], V)
    print(f"  {lab:18s}: n {r['n']}, C(CUT) {f3(r['C'])} [{f3(r['C_ci'][0])}, {f3(r['C_ci'][1])}], "
          f"C(FULL) {f3(r['C_full'])} [{f3(r['C_full_ci'][0])}, {f3(r['C_full_ci'][1])}], "
          f"R {r['R']:.2f} [{r['R_ci'][0]:.2f}, {r['R_ci'][1]:.2f}]")

head("S3 — relay: does the theme of the dropped text survive?")
D_cnt, D_ok = stack([[r["ids"][b - PERIOD: b - 1 - HALF] for r in P] for b in EXPECTED])
K_cnt, K_ok = stack([[r["ids"][b - 1 - HALF: b] for r in P] for b in EXPECTED])
C_cnt, C_ok = {}, {}
for a in ARMS:
    C_cnt[a], C_ok[a] = stack(cycle[a])
print("dropped text D (63 characters only FULL still sees) against the 64 characters written next:")
MD, LD, RD = run_test(D_cnt, D_ok, C_cnt, C_ok, ROWS)
table(LD, RD)
print("kept text K (65 characters both see) against the 64 characters written next:")
MK, LK, RK = run_test(K_cnt, K_ok, C_cnt, C_ok, ROWS)
table(LK, RK)
MDK = sims(D_cnt, K_cnt, ROWS)
tdk, udk = carry(MDK, D_ok & K_ok, ONE)
print(f"for scale, D against K (written while D was in view): C {f3((tdk - udk).item())}")

head("S4 — the rest of the interrupted stanza against the part before the slide")
Rcnt, Rok = {}, {}
for a in ARMS:
    Rcnt[a], Rok[a] = stack(pick(rest_unit, a)[1])
MR, LR, RR = run_test(B_cnt, B_ok, Rcnt, Rok, ROWS)
table(LR, RR)

head("S5 — robustness of R(CUT)")
F_b, F_bo = stack([[r["ids"][b - 32: b] for r in P] for b in EXPECTED])
F_a, F_ao = {}, {}
for a in ARMS:
    F_a[a], F_ao[a] = stack([[u[:32] for u in row] for row in cycle[a]])


def without_shared(cb, ca, rows):
    """like sims, but characters found in both units are taken out of both first"""
    out = torch.full((K, N, N), float("nan"), dtype=torch.float64)
    for k in range(K):
        for i in range(N):
            free = ~((cb[k, i] > 0)[None, :] & (ca[k] > 0))                             # [N, 384]
            x, y = cb[k, i][None, :] * free, ca[k] * free
            u, v = x @ rows, y @ rows
            cos = (u * v).sum(-1) / (u.norm(dim=-1) * v.norm(dim=-1)).clamp_min(1e-30)
            cos[(x.sum(-1) == 0) | (y.sum(-1) == 0)] = float("nan")
            out[k, i] = cos
    return out


W = m.W
unit = m.embed / m.embed.norm(dim=-1, keepdim=True)
variants = [
    ("primary (centred m.embed)", ROWS),
    ("descriptor profiles only", centred(W["descriptors"].T)),
    ("own vectors only (input.word)", centred(W["input.word"].T)),
    ("unit-length rows", centred(unit)),
    ("no centring", m.embed),
    ("one-hot characters", centred(torch.eye(len(m.vocab), dtype=torch.float64))),
]
print("  version                          slides  C(CUT)   C(FULL)   R(CUT)  95% interval    R(WIPED)  verdict by the same rules")


S5 = []


def line(name, L, R):
    S5.append((name, L, R))
    r = R["CUT"]
    print(f"  {name:32s} {r['n']:4d}   {f3(r['C'])}   {f3(r['C_full'])}    {r['R']:.2f}   [{r['R_ci'][0]:.2f}, "
          f"{r['R_ci'][1]:.2f}]    {R['WIPED']['R']:5.2f}    {judge(L['FULL'], L['CUT'], r, R['WIPED'])}")


three = ["FULL", "CUT", "WIPED"]
for name, rows in variants:
    _, L, R = run_test(B_cnt, B_ok, A_cnt, A_ok, rows, arms=three)
    line(name, L, R)
MS, LS, RS = {}, {}, {}
for a in three:                                                  # a pair that loses everything is missing
    MS[a] = without_shared(B_cnt, A_cnt[a], ROWS)
    LS[a] = leg_a(MS[a], B_ok, A_ok[a])
for a in three:
    keep_pair = ~(MS[a] + MS["FULL"]).diagonal(dim1=1, dim2=2).isnan()
    RS[a] = retention(MS[a], MS["FULL"], B_ok & A_ok[a] & A_ok["FULL"] & keep_pair)
line("shared characters removed", LS, RS)
MF, LF, RF = run_test(F_b, F_bo, F_a, F_ao, ROWS)
line("fixed windows, 32 before / 32 after", LF, RF)
print("fixed windows, all arms:")
table(LF, RF)

head("S6 — what the pointer loses at the slide (step b, identical text)")
at = [[r["at"][k] for r in P] for k in range(K)]


def pm(key, sub=None):
    """[N] poem means of a per-slide quantity"""
    return torch.tensor([mean([float(at[k][i][key] if sub is None else at[k][i][key][sub]) for k in range(K)])
                         for i in range(N)], dtype=torch.float64)


def mci(x):
    lo, hi = ci(BOOT @ x / N)
    return f"[{lo:.3f}, {hi:.3f}]"


lost, kept, cutm = pm("copy_lost"), pm("copy_kept"), pm("copy_cut")
print(f"  FULL budget {(lost + kept).mean():.3f} = {kept.mean():.3f} on the kept text + {lost.mean():.3f} on the dropped text "
      f"({100 * lost.sum() / (lost + kept).sum():.1f}% of it)")
print(f"  CUT budget {cutm.mean():.3f}, all on the kept text: {f3((cutm - kept).mean().item())} against FULL's share there; "
      f"it makes up {100 * (cutm - kept).sum() / lost.sum():.1f}% of what was lost")
print(f"  FULL's single best target lies in the dropped text at {100 * pm('top_in_lost').mean():.1f}% of slides")

head("S7 — how much does the next character change?")
print("  step b, identical text, against FULL; then the 64 characters written with the same random numbers")
print("  arm      KL bits  95% interval      same top-1   P(~)     '~' per cycle   minus FULL [95% interval]     "
      "copy budget over the cycle")
tl = {a: torch.tensor([mean([cycle[a][k][i].count(TILDE) for k in range(K)]) for i in range(N)], dtype=torch.float64)
      for a in ARMS}
for a in ARMS:
    d = tl[a] - tl["FULL"]
    lo, hi = ci(BOOT @ d / N)
    print(f"  {a:7s}  {pm('kl', a).mean():.3f}   {mci(pm('kl', a))}   {100 * pm('top1', a).mean():5.1f}%     "
          f"{pm('p_tilde', a).mean():.3f}    {tl[a].mean():.2f}            {f3(d.mean().item())} [{f3(lo)}, {f3(hi)}]       "
          f"      {pm('cycle_budget', a).mean():.3f}")
print("  characters identical to FULL's before the first difference:")
for a in ARMS[1:]:
    same = [next((j for j, (x, y) in enumerate(zip(cycle[a][k][i], cycle["FULL"][k][i])) if x != y), HALF)
            for k in range(K) for i in range(N)]
    s = sorted(same)
    print(f"  {a:7s}  median {s[len(s) // 2]:2d}, mean {mean(same):.1f}; first 8 the same in {100 * mean([x >= 8 for x in same]):.1f}% "
          f"of slides, first 16 in {100 * mean([x >= 16 for x in same]):.1f}%, all 64 in {100 * mean([x >= 64 for x in same]):.1f}%")
kl_h = torch.tensor([[a["same_kl"] for a in r["at"]] for r in P], dtype=torch.float64).mean((0, 1))
print("  KL(128 visible || CUT) on the real text, by steps after the slide: "
      + "  ".join(f"{h}:{kl_h[H_LIST.index(h)]:.3f}" for h in (1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64)))

head("S8 — what carries over (description only)")
desc = W["descriptors"]                                          # [128, 384]
on = desc[:96] > (desc[:96].min(1, keepdim=True).values + desc[:96].max(1, keepdim=True).values) / 2
name = lambda r: "".join(m.vocab[i] for i in torch.argsort(-FREQ * on[r]).tolist() if on[r, i] and FREQ[i] > 0)[:12]  # noqa: E731
print("  tag check against D03: row 2 " + "".join(m.vocab[i] for i in range(384) if on[2, i])
      + ", row 3 " + "".join(m.vocab[i] for i in range(384) if on[3, i])
      + ", row 4 " + "".join(m.vocab[i] for i in range(384) if on[4, i]))
res = {}
for a in ("CUT", "FULL"):
    V = (B_ok & A_ok["CUT"] & A_ok["FULL"])
    x = (B_cnt[V] / B_cnt[V].sum(-1, keepdim=True)) @ on.double().T
    y = (A_cnt[a][V] / A_cnt[a][V].sum(-1, keepdim=True)) @ on.double().T
    xs, ys = x - x.mean(0), y - y.mean(0)
    res[a] = (xs * ys).sum(0) / (xs.norm(dim=0) * ys.norm(dim=0)).clamp_min(1e-30)
    share = y.mean(0)
    if a == "CUT":
        share_cut = share
use = [r for r in range(96) if share_cut[r] >= 0.02]
print(f"  rows with at least 2% of the characters in AFTER: {len(use)}; mean correlation CUT "
      f"{mean([res['CUT'][r].item() for r in use]):.3f}, FULL {mean([res['FULL'][r].item() for r in use]):.3f}")
print("  row   correlation CUT   FULL    share of AFTER   most common members")
for r in sorted(use, key=lambda r: -res["CUT"][r])[:10]:
    print(f"  {r:3d}       {f3(res['CUT'][r].item())}      {f3(res['FULL'][r].item())}      {100 * share_cut[r]:5.1f}%        {name(r)}")

V = B_ok & A_ok["CUT"] & A_ok["FULL"]
hb, hc, hf = B_cnt[V] > 0, A_cnt["CUT"][V] > 0, A_cnt["FULL"][V] > 0
rows_c = []
for i in range(len(m.vocab)):
    nb = int(hb[:, i].sum())
    if nb >= 30:
        x = hb[:, i]
        rows_c.append((hc[x, i].double().mean().item() - hc[~x, i].double().mean().item(), i, nb,
                       hc[x, i].double().mean().item(), hc[~x, i].double().mean().item(),
                       hf[x, i].double().mean().item(), hf[~x, i].double().mean().item()))
print(f"  characters found in BEFORE at 30 slides or more ({len(rows_c)}): chance of being in AFTER, if in BEFORE / if not")
for d, i, nb, p1, p0, f1, f0 in sorted(rows_c, reverse=True)[:10]:
    print(f"    {m.vocab[i]}  n {nb:3d}   CUT {100 * p1:.1f}% / {100 * p0:.1f}%   FULL {100 * f1:.1f}% / {100 * f0:.1f}%")

head("EXAMPLE — the slide whose CUT similarity is closest to the median (both arms have a new stanza)")
V = B_ok & A_ok["CUT"] & A_ok["FULL"]
vals = [(M0["CUT"][k, i, i].item(), k, i) for k in range(K) for i in range(N) if V[k, i]]
med = sorted(v[0] for v in vals)[len(vals) // 2]
val, k, i = min(vals, key=lambda t: abs(t[0] - med))
print(f"  seed {SEEDS[i]}, slide {k + 1}, similarity CUT {f3(val)}, FULL {f3(M0['FULL'][k, i, i].item())}")
print(f"  dropped : {show(P[i]['ids'][EXPECTED[k] - PERIOD: EXPECTED[k] - 1 - HALF])}")
print(f"  kept    : {show(P[i]['ids'][EXPECTED[k] - 1 - HALF: EXPECTED[k]])}")
print(f"  CUT     : {show(cycle['CUT'][k][i])}")
print(f"  FULL    : {show(cycle['FULL'][k][i])}")
print(f"  units   : BEFORE {show(before[k][i])} | AFTER, CUT {show(after['CUT'][k][i])} | AFTER, FULL {show(after['FULL'][k][i])}")

# ------------------------------------------------------------------ exploratory

head("EXPLORATORY — added after the first full run, no weight in any verdict")
print("E1. R(CUT) by slide number, with intervals (each slide is compared with its own no-cut twin):")
RB = []
for k in range(K):
    Vk = (B_ok & A_ok["CUT"] & A_ok["FULL"])[k: k + 1]
    r = retention(M0["CUT"][k: k + 1], M0["FULL"][k: k + 1], Vk)
    ta, ua = carry(M0["CUT"][k: k + 1], Vk, BOOT)
    tf, uf = carry(M0["FULL"][k: k + 1], Vk, BOOT)
    RB.append((r["R"], (ta - ua) / (tf - uf)))
    Dk = retention(MF["CUT"][k: k + 1], MF["FULL"][k: k + 1], torch.ones(1, N, dtype=torch.bool))
    print(f"  slide {k + 1}: stanzas {r['R']:.2f} [{r['R_ci'][0]:.2f}, {r['R_ci'][1]:.2f}], "
          f"true minus FULL {f3(r['diff'])} [{f3(r['diff_ci'][0])}, {f3(r['diff_ci'][1])}]; "
          f"fixed windows {Dk['R']:.2f} [{Dk['R_ci'][0]:.2f}, {Dk['R_ci'][1]:.2f}]")
lo, hi = ci(RB[2][1] - RB[0][1])
print(f"  slide 3 minus slide 1, stanzas: {RB[2][0] - RB[0][0]:+.2f} [{lo:+.2f}, {hi:+.2f}]")

print("E2. S5 again with the shuffle test, true-pair means against the 95th percentile of shuffled poems:")
for nm, L, R in S5:
    print(f"  {nm:36s} CUT {f3(L['CUT'][0])} vs {f3(L['CUT'][1])}, p {L['CUT'][2]:.4f}   "
          f"FULL {f3(L['FULL'][0])} vs {f3(L['FULL'][1])}, p {L['FULL'][2]:.4f}   "
          f"C(CUT) [{f3(R['CUT']['C_ci'][0])}, {f3(R['CUT']['C_ci'][1])}], C(FULL) [{f3(R['CUT']['C_full_ci'][0])}, "
          f"{f3(R['CUT']['C_full_ci'][1])}]")
sh = S5[-2][2]["CUT"] if S5[-2][0].startswith("shared") else None
pr = S5[0][2]["CUT"]
print(f"  carry-over left without the shared characters: CUT {100 * sh['C'] / pr['C']:.1f}%, FULL {100 * sh['C_full'] / pr['C_full']:.1f}%")

print("E3. literal repetition: share of the new stanza's content characters that were already in BEFORE")
for a in ARMS:
    O = torch.stack([(B_cnt[k] > 0).double() @ A_cnt[a][k].T / A_cnt[a][k].sum(-1).clamp_min(1)[None, :] for k in range(K)])
    V = B_ok & A_ok[a]
    t1, u1 = carry(O, V, ONE)
    bt, bu = carry(O, V, BOOT)
    lo, hi = ci(bt - bu)
    print(f"  {a:7s} same poem {100 * t1.item():.1f}%, other poems {100 * u1.item():.1f}%, "
          f"difference {100 * (t1 - u1).item():+.1f} points [{100 * lo:+.1f}, {100 * hi:+.1f}]")

print("E4. real poems in blocks of 64 characters: carry-over from the opening block to later ones, and by distance")
BL = [stack([[r["ids"][1 + 64 * j: 65 + 64 * j] for r in P]]) for j in range(5)]
allp = torch.ones(1, N, dtype=torch.bool)
for j in range(1, 5):
    Mj = sims(BL[0][0], BL[j][0], ROWS)
    t1, u1 = carry(Mj, allp, ONE)
    bt, bu = carry(Mj, allp, BOOT)
    lo, hi = ci(bt - bu)
    note = "no slide yet" if j == 1 else f"slide {j - 1} just before it"
    print(f"  opening (1-64) to {1 + 64 * j}-{64 + 64 * j}: C {f3((t1 - u1).item())} [{f3(lo)}, {f3(hi)}]  ({note})")
for d in range(1, 5):
    pairs = [(i, i + d) for i in range(5 - d)]
    Md = torch.cat([sims(BL[i][0], BL[j][0], ROWS) for i, j in pairs])
    vd = torch.ones(len(pairs), N, dtype=torch.bool)
    t1, u1 = carry(Md, vd, ONE)
    bt, bu = carry(Md, vd, BOOT)
    lo, hi = ci(bt - bu)
    print(f"  {d} block(s) apart: C {f3((t1 - u1).item())} [{f3(lo)}, {f3(hi)}]")

d06 = open(os.path.join(os.path.dirname(HERE), "20261224-wave1-D06", "output.txt"), encoding="utf8").read()
d06 = d06.split("SAME-TEXT CHECK")[1]
ref = {c: d06.split(f"\n{c}:")[1].split("ablated) ")[1].split(" ")[0] for c in ("-L1H0", "-pointer")}
print(f"E5. for scale, read from D06's output.txt: cutting head L1H0 moves the odds by {ref['-L1H0']} bits per character, "
      f"cutting the pointer by {ref['-pointer']}")

print("E6. D01's open confound: copy budget by position in the stanza when the window is never short "
      "(steps 129-320, 65 to 128 characters visible)")
base = (allm.sum() / alln.sum()).item()
for lab, lo_, hi_ in (("0", 0, 0), ("1", 1, 1), ("2-3", 2, 3), ("4-7", 4, 7), ("8-15", 8, 15), ("16+", 16, 10 ** 9)):
    sel = (pos >= lo_) & (pos <= hi_) & late
    num, den = (bud * sel).sum(1), sel.sum(1).double()
    lo, hi = ci((BOOT @ num) / (BOOT @ den))
    print(f"  position {lab:>4s}: {(num.sum() / den.sum()).item():.3f} [{lo:.3f}, {hi:.3f}]  n={int(den.sum())}")
print(f"  all steps: {base:.3f}")

print()
print("weights file unchanged on disk: "
      + str(hashlib.sha256(open(os.path.join(WDIR, 'model.safetensors'), 'rb').read()).hexdigest() == tag["sha256"]))
print(f"finished in {time.time() - T0:.0f} s")
