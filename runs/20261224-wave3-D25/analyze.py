"""D25 — copy-budget rise re-test (run 20261224-wave3-D25). Rules and definitions: PREREG.md.

Usage: nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python analyze.py 2>/dev/null | tee output.txt
Poems, twins and marker swaps go to corpus.jsonl as they are made, so an interrupted run resumes.
Delete that file to regenerate everything (about 12 minutes on one thread).
"""
import hashlib
import json
import os
import re
import sys
import time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, LANE)
from tools.common import WDIR, load, poem  # noqa: E402

import torch  # noqa: E402

torch.set_grad_enabled(False)

FIRST = int(os.environ.get("D25_FIRST", 2500001))                # other values only for smoke tests
N = int(os.environ.get("D25_SEEDS", 2000))
CORPUS = os.environ.get("D25_CORPUS", os.path.join(HERE, "corpus.jsonl"))
SEEDS = list(range(FIRST, FIRST + N))
D01_SEEDS = list(range(1, 25))
T, TEMP = 80, 0.85
HEAVY, LIMIT, TAIL = 3, 40, 60           # `~` per stanza-heavy poem; longest ordinary stanza; tail length
FORK_LO, FORK_HI, FORK_AGE, K = 16, 47, 16, 32
N_BOOT, STAT_SEED = 2000, 20261224
LAB = ["0", "1", "2-3", "4-7", "8-15", "16+"]

m = load(threads=1)
TILDE, DOT, LINE, SPACE = (m.id[c] for c in "~。\n ")
T0 = time.time()


def head(title):
    print("\n" + "=" * 100 + "\n" + title + "\n" + "=" * 100)


def show(ids):
    return m.decode(ids).replace("\n", "⏎")


def sha():
    return hashlib.sha256(open(os.path.join(WDIR, "model.safetensors"), "rb").read()).hexdigest()


# ------------------------------------------------------------------ writing

def step(window):
    cache = {}
    lp = m.forward(torch.tensor([window]), cache=cache)[0, -1]
    return lp, float(cache["copy"][0, -1].sum())                 # D01's copy budget, D01's line of code


def draw(lp, g, block=False):
    lp = lp.clone()
    lp[1] = -torch.inf                                           # never the unknown character
    if block:
        lp[TILDE] = -torch.inf
    return int(torch.multinomial((lp / TEMP).softmax(-1), 1, generator=g))


def write_poem(seed):
    """Daughter.generate step for step. After step 80 it goes on until the open stanza closes or
    passes TAIL characters. Also returns the fork point: (index of the 。, generator state)."""
    g = torch.Generator().manual_seed(seed)
    ids, window, budget = m.encode("~"), [], []
    nxt, last, fork = ids[-1], 0, None
    while True:
        s = len(ids)                                             # this step writes ids[s]
        if s > T and (ids[-1] == TILDE or s - 1 - last > TAIL):
            return ids, budget, fork
        window = m._push(window, nxt)
        lp, b = step(window)
        if s <= T:
            budget.append(b)
        if fork is None and nxt == DOT and FORK_LO <= s - 1 <= FORK_HI and s - 1 - last >= FORK_AGE:
            fork = (s - 1, g.get_state())
        nxt = draw(lp, g)
        ids.append(nxt)
        if nxt == TILDE:
            last = s


def twin(ids, j, state, forced=None, block=True, n=K):
    """Same past ids[0..j], same random numbers. Position j+1 gets `forced`, or her own character if
    None; then n more characters. The character at j+1 is always drawn, so the arms stay in step."""
    g = torch.Generator()
    g.set_state(state)
    window = ids[: j + 1]
    own = draw(step(window)[0], g, block)
    window = window + [own if forced is None else forced]
    budget = []
    for _ in range(n):
        lp, b = step(window)
        budget.append(b)
        window = window + [draw(lp, g, block)]
    return window[j + 1:], budget                                # budget[k] belongs to step j + 2 + k


def one_pass(ids):
    cache = {}
    m.forward(torch.tensor([ids]), cache)
    return cache["copy"][0].sum(-1)                              # row r = budget at step r + 1


def swapped(ids, sub):
    """Budget at steps 1..80 on the same text, with the `~` that opened the current stanza replaced by
    `sub`. None in the stanza opened by the prompt."""
    marks = [p for p in range(1, T) if ids[p] == TILDE]
    out = [None] * T
    for o, end in zip(marks, marks[1:] + [T]):
        text = ids[:end]
        text[o] = sub
        b = one_pass(text)
        for r in range(o, end):
            out[r] = float(b[r])
    return out


def make(seed):
    ids, budget, fork = write_poem(seed)
    rec = {"seed": seed, "ids": ids, "budget": budget, "fork": None, "swap": None}
    if fork is not None:
        j, state = fork
        rec["fork"] = {"j": j, "arms": {a: twin(ids, j, state, f) for a, f in ARMS.items()}}
    if sum(c == TILDE for c in ids[1: T + 1]) >= HEAVY:
        rec["swap"] = {"line": swapped(ids, LINE), "space": swapped(ids, SPACE)}
    return rec


ARMS = {"GO ON": None, "BREAK": TILDE, "LINE": LINE}

# ------------------------------------------------------------------ setup and gates

head("D25 — copy-budget rise re-test: setup")
sha_start = sha()
print(f"corpus: {N} poems, seeds {SEEDS[0]}..{SEEDS[-1]}, prompt '~', {T} characters each, temperature {TEMP}, "
      f"torch threads {torch.get_num_threads()}")
print("weights sha256: " + sha_start)
print('copy budget at a step = cache["copy"][0, -1].sum(), as in D01; position = characters since the last `~`')
print(f"rise R = mean budget at position 16+ minus mean budget at 2-3; intervals: 95%, {N_BOOT} resamples of whole poems")
print(f"stanza-heavy poem: at least {HEAVY} `~` of her own in {T} characters; ordinary stanza: closes within {LIMIT} characters")
print(f"twins: fork at the first 。 at index {FORK_LO}..{FORK_HI} in a stanza at least {FORK_AGE} characters old, "
      f"then {K} characters per arm, `~` blocked")

head("GATES")
ok = True
for s in (1, 2, 3, SEEDS[0], SEEDS[1], SEEDS[2]):
    ids, _, _ = write_poem(s)
    same = m.decode(ids[: T + 1]) == poem(m, s, n=T, temperature=TEMP)
    ok &= same
    print(f"G1 seed {s}: instrumented text == common.poem over {T} characters: {same}")

D01 = [write_poem(s) for s in D01_SEEDS]
d01_out = open(os.path.join(LANE, "runs", "20261223-224632", "output.txt"), encoding="utf8").read()


def positions(ids):
    """for steps 1..80: opener index, position, stanza length (999 = open after TAIL characters)"""
    marks = [p for p, c in enumerate(ids) if c == TILDE]
    out, a = [], 0
    for s in range(1, T + 1):
        while a + 1 < len(marks) and marks[a + 1] <= s - 1:
            a += 1
        o = marks[a]
        out.append((o, s - 1 - o, marks[a + 1] - o - 1 if a + 1 < len(marks) else 999))
    return out


mean = lambda v: sum(v) / len(v) if len(v) else float("nan")  # noqa: E731
rows01 = [(b, p) for ids, bud, _ in D01 for b, (_, p, _) in zip(bud, positions(ids))]
mine = [f"pos {p}: mean {mean([b for b, q in rows01 if q == p]):.3f}  n={sum(q == p for _, q in rows01)}" for p in range(16)]
mine.append(f"pos 16+: mean {mean([b for b, q in rows01 if q >= 16]):.3f}  n={sum(q >= 16 for _, q in rows01)}")
theirs = [x.strip() for x in d01_out.splitlines() if re.match(r"\s*pos \S+: mean", x)]
tot = f"{mean([b for b, _ in rows01]):.3f}", sum(ids[1: T + 1].count(TILDE) for ids, _, _ in D01)
good = mine == theirs and tot == ("0.261", 93)
ok &= good
print(f"G2 seeds 1..24 return D01's table, {sum(a == b for a, b in zip(mine, theirs))} of {len(theirs)} lines identical, "
      f"overall {tot[0]}, {tot[1]} '~': {good}")
print("   D01's curve again: " + "  ".join(x.replace("pos ", "").replace(": mean", "").replace("  n=", " (") + ")" for x in mine))
worst = max(float((one_pass(ids[:T]) - torch.tensor(bud, dtype=torch.float64)).abs().max()) for ids, bud, _ in D01)
ok &= worst < 1e-9
print(f"G3 one pass against step by step, largest budget difference over {len(D01)} poems: {worst:.1e} (limit 1e-9)")
checked = []
s = SEEDS[0]
while len(checked) < 5:
    ids, _, fork = write_poem(s)
    if fork is not None and len(ids) > fork[0] + K + 1:
        checked.append(twin(ids, fork[0], fork[1], None, block=False)[0] == ids[fork[0] + 1: fork[0] + K + 2])
    s += 1
ok &= all(checked)
print(f"G4 forks with nothing forced and nothing blocked rewrite the real poem: {checked}")
if not ok:
    print("FATAL: gate failed")
    sys.exit(1)

# ------------------------------------------------------------------ corpus

tag = {"sha256": sha_start, "T": T, "temp": TEMP, "tail": TAIL, "heavy": HEAVY, "fork": [FORK_LO, FORK_HI, FORK_AGE, K],
       "torch": torch.__version__}
have = {}
if os.path.exists(CORPUS):
    lines = open(CORPUS, encoding="utf8").read().splitlines()
    if lines and json.loads(lines[0]) == tag:
        have = {r["seed"]: r for r in map(json.loads, lines[1:])}
if not have:
    with open(CORPUS, "w", encoding="utf8") as f:
        f.write(json.dumps(tag) + "\n")
loaded = sum(s in have for s in SEEDS)
t = time.time()
with open(CORPUS, "a", encoding="utf8") as f:
    for s in SEEDS:
        if s not in have:
            have[s] = json.loads(json.dumps(make(s)))
            f.write(json.dumps(have[s]) + "\n")
            f.flush()
            if s % 50 == 0:
                print(f"seed {s} ({time.time() - t:.0f} s)", file=sys.stderr)
P = [have[s] for s in SEEDS]
print(f"corpus: {loaded} poems read from corpus.jsonl, {N - loaded} written in this run")

# ------------------------------------------------------------------ arrays, one row per poem, one column per step

F64 = torch.float64
ids80 = torch.tensor([r["ids"][: T + 1] for r in P])
bud = torch.tensor([r["budget"] for r in P], dtype=F64)
geo = torch.tensor([positions(r["ids"]) for r in P])
opener, pos, length = (geo[..., i].contiguous() for i in range(3))
steps = torch.arange(1, T + 1).expand(N, T)
wrote = ids80[:, 1:]
cur = ids80[:, :-1]
n_tilde = (wrote == TILDE).sum(1)
heavy = (n_tilde >= HEAVY)[:, None].expand(N, T)
every = torch.ones(N, T, dtype=torch.bool)
late = steps >= 17


def copies(text):
    """[n, L] characters -> earlier copies of each character, and whether the last three characters
    stood together earlier"""
    eq = text[:, :, None] == text[:, None, :]                    # now, earlier
    L = text.shape[1]
    tri = eq.clone()
    tri[:, 1:, 1:] &= eq[:, :-1, :-1]
    tri[:, 2:, 2:] &= eq[:, :-2, :-2]
    tri[:, :2, :] = False
    tri[:, :, :2] = False
    past = torch.ones(L, L, dtype=torch.bool).tril(-1)
    return (eq & past).sum(-1), (tri & past).any(-1)


M, loop = copies(cur)
M_BIN = torch.bucketize(M, torch.tensor([0, 1, 2, 4, 8]), right=True) - 1
EDGES = torch.tensor([0, 1, 2, 4, 8, 16])
bucket = torch.bucketize(pos, EDGES, right=True) - 1
fine = pos.clamp_max(16)

g = torch.Generator().manual_seed(STAT_SEED)
picks = torch.randint(0, N, (N_BOOT, N), generator=g)
BOOT = torch.zeros(N_BOOT, N, dtype=F64).scatter_add_(1, picks, torch.ones(N_BOOT, N, dtype=F64))
ONE = torch.ones(1, N, dtype=F64)
who = torch.arange(N)[:, None].expand(N, T)


def ci(x):
    x = x[~x.isnan()]
    if len(x) == 0:
        return float("nan"), float("nan")
    q = torch.quantile(x, torch.tensor([0.025, 0.975], dtype=F64))
    return float(q[0]), float(q[1])


def curve(mask, cell=None, ncell=1, y=bud, bk=bucket, nb=6, need=None, floor=1, mix="equal"):
    """Mean of y per position bucket, every bucket brought to the same mix of cells. A cell counts if each
    bucket in `need` has at least `floor` steps in it. mix: 'equal' = every cell once; 'pooled' = as all
    steps at position 2 or later; 'overlap' = n1 n2 / (n1 + n2) for the two buckets in `need`."""
    cell = torch.zeros(N, T, dtype=torch.long) if cell is None else cell
    need = list(range(nb)) if need is None else list(need)
    flat = (who * nb * ncell + bk * ncell + cell)[mask]
    size = N * nb * ncell
    S = torch.zeros(size, dtype=F64).scatter_add_(0, flat, y[mask].to(F64)).view(N, -1)
    C = torch.zeros(size, dtype=F64).scatter_add_(0, flat, torch.ones(len(flat), dtype=F64)).view(N, -1)
    full = C.sum(0).view(nb, ncell)
    use = (full[need] >= floor).all(0)
    res = []
    for W in (ONE, BOOT):
        s = (W @ S).view(-1, nb, ncell)[:, :, use]
        c = (W @ C).view(-1, nb, ncell)[:, :, use]
        if mix == "equal":
            w = torch.ones_like(c[:, 0])
        elif mix == "pooled":
            w = c[:, 2:].sum(1)
        else:
            w = c[:, need[0]] * c[:, need[1]] / (c[:, need[0]] + c[:, need[1]]).clamp_min(1e-9)
        w = w * (c[:, need] > 0).all(1)                          # a cell lost in a resample drops out for all
        val = torch.where(c > 0, s / c.clamp_min(1e-9), torch.nan)
        val = torch.where(w[:, None] > 0, val, 0.0)              # NaN stays where a bucket misses a used cell
        res.append((val * w[:, None]).sum(-1) / w.sum(-1, keepdim=True))
    n = full[:, use].sum(1)
    cover = float(full[2:, use].sum() / full[2:].sum()) if nb == 6 else float("nan")
    return {"pt": res[0][0], "bt": res[1], "n": [int(x) for x in n], "cells": int(use.sum()),
            "min": int(full[need][:, use].min()) if use.any() else 0, "cover": cover}


def diff(c, a=5, b=2):
    lo, hi = ci(c["bt"][:, a] - c["bt"][:, b])
    return float(c["pt"][a] - c["pt"][b]), lo, hi


def f3(x):
    return "  -  " if x != x else f"{x:.3f}"


def rise(c, a=5, b=2):
    r, lo, hi = diff(c, a, b)
    return f"{r:+.3f} [{lo:+.3f}, {hi:+.3f}]"


HEAD = "  " + " " * 46 + "".join(f"{x:>8s}" for x in LAB) + "    rise R [95% interval]"


def line(name, c, extra=""):
    print(f"  {name:46s}" + "".join(f"{f3(float(x)):>8s}" for x in c["pt"]) + f"    {rise(c)}{extra}")


same_step = dict(cell=(steps - 17).clamp_min(0), ncell=64)
ordinary = length <= LIMIT
block8 = ((steps - 17).clamp_min(0) // 8)
m_cell = dict(cell=block8 * 5 + M_BIN, ncell=40, need=(2, 3, 4, 5), floor=10, mix="pooled")

plant = 0.1 + 0.003 * steps.to(F64)
a, b = curve(heavy, y=plant), curve(heavy & late, y=plant, **same_step)
c = curve(heavy & late, y=plant + 0.05 * (bucket == 5), **same_step)
good = diff(a)[0] > 0.01 and abs(diff(b)[0]) < 1e-9 and abs(diff(c)[0] - 0.05) < 1e-9
print(f"G5 planted budgets on the real positions: depends on the step only, raw rise {diff(a)[0]:+.3f}, matched rise "
      f"{diff(b)[0] + 0.0:+.3f}; with 0.050 added at 16+, matched rise {diff(c)[0]:+.3f}: {good}")
if not good:
    print("FATAL: gate failed")
    sys.exit(1)

# ------------------------------------------------------------------ corpus facts

head("CORPUS")
hv = n_tilde >= HEAVY
print(f"poems: {N}; '~' of her own per poem: {n_tilde.double().mean():.2f}")
print(f"stanza-heavy (at least {HEAVY} '~'): {int(hv.sum())} poems ({100 * hv.double().mean():.1f}%), {n_tilde[hv].double().mean():.2f} '~' each; "
      f"no '~' at all: {int((n_tilde == 0).sum())} poems ({100 * (n_tilde == 0).double().mean():.1f}%)")
print(f"steps inside run-on stanzas (longer than {LIMIT}): all poems {100 * (~ordinary).double().mean():.1f}%, "
      f"stanza-heavy poems {100 * (~ordinary)[hv].double().mean():.1f}%")
print(f"mean copy budget: all poems {bud.mean():.3f}, stanza-heavy {bud[hv].mean():.3f}, the others {bud[~hv].mean():.3f}")
print("mean step (absolute position) per bucket, no matching:")
for nm, mk in (("all poems", every), ("stanza-heavy poems", heavy)):
    c = curve(mk, y=steps)
    print(f"  {nm:46s}" + "".join(f"{float(x):8.1f}" for x in c["pt"]))

# ------------------------------------------------------------------ main curves

head("THE CURVE — mean copy budget by position (characters since the last `~`)")
print(HEAD)
D01_B = torch.tensor([bu for _, bu, _ in D01], dtype=F64)
D01_P = torch.bucketize(torch.tensor([[p for _, p, _ in positions(ids)] for ids, _, _ in D01]), EDGES, right=True) - 1
d01_pt = [float(D01_B[D01_P == k].mean()) for k in range(6)]
print(f"  {'D01s 24 poems, no controls':46s}" + "".join(f"{f3(x):>8s}" for x in d01_pt) + f"    {d01_pt[5] - d01_pt[2]:+.3f}")
RAW = curve(every)
line("all fresh poems, no controls (R0)", RAW)
RAW_H = curve(heavy)
line("stanza-heavy, no controls", RAW_H)
PRI = curve(heavy & late, **same_step)
line("P  stanza-heavy, same absolute position", PRI)
C1 = curve(heavy & late & ordinary, **same_step)
line("C1 P, ordinary stanzas only", C1)
C2 = curve(heavy & late & ordinary, **m_cell)
line("C2 C1, earlier copies held equal too", C2)
print("steps per bucket: " + "; ".join(f"{nm} {c['n']}" for nm, c in (("R0", RAW), ("heavy", RAW_H), ("P", PRI), ("C1", C1), ("C2", C2))))
print(f"smallest cell: P {PRI['min']} steps, C1 {C1['min']}, C2 {C2['min']}; C2 uses {C2['cells']} of 40 cells, "
      f"{100 * C2['cover']:.1f}% of the steps at position 2 or later")
print("each step up the curve, with intervals:")
for nm, c in (("R0", RAW), ("heavy", RAW_H), ("P", PRI), ("C1", C1), ("C2", C2)):
    print(f"  {nm:6s} 2-3 to 4-7 {rise(c, 3, 2)}   4-7 to 8-15 {rise(c, 4, 3)}   8-15 to 16+ {rise(c, 5, 4)}")

head("THE CURVE, position by position (D01's own table; n = steps)")
fr = curve(every, bk=fine, nb=17)
fh = curve(heavy, bk=fine, nb=17)
fp = curve(heavy & late, bk=fine, nb=17, **same_step)
print("  position    all fresh poems      stanza-heavy         stanza-heavy, same absolute position")
for k in range(17):
    print(f"  {'16+' if k == 16 else k:>5}       {f3(float(fr['pt'][k]))} n={fr['n'][k]:<6d}       {f3(float(fh['pt'][k]))} n={fh['n'][k]:<6d}       "
          f"{f3(float(fp['pt'][k]))} n={fp['n'][k]}")

head("VERDICT — rules from PREREG.md")
r0, rp, r1, r2 = diff(RAW), diff(PRI), diff(C1), diff(C2)
kb = (PRI["bt"][:, 5] - PRI["bt"][:, 2]) / (RAW["bt"][:, 5] - RAW["bt"][:, 2])
kept = rp[0] / r0[0]
klo, khi = ci(kb)
q = [float(x) for x in PRI["pt"]]
climbs = q[2] < q[3] < q[4] < q[5]
print(f"R0 = {r0[0]:+.3f}, R(P) = {rp[0]:+.3f} [{rp[1]:+.3f}, {rp[2]:+.3f}]")
print(f"kept share K = R(P) / R0 = {kept:.2f} [{klo:.2f}, {khi:.2f}]")
print(f"rule 1, interval of R(P) reaches 0: {rp[1] <= 0}")
print(f"rule 2a, K >= 0.50: {kept >= 0.50}")
print(f"rule 2b, P climbs at every step ({q[2]:.3f} < {q[3]:.3f} < {q[4]:.3f} < {q[5]:.3f}): {climbs}")
print(f"rule 2c, R(C1) = {r1[0]:+.3f} [{r1[1]:+.3f}, {r1[2]:+.3f}] and R(C2) = {r2[0]:+.3f} [{r2[1]:+.3f}, {r2[2]:+.3f}] both above 0: "
      f"{r1[1] > 0 and r2[1] > 0}")
verdict = ("REFUTED" if rp[1] <= 0 else
           "SUPPORTED" if kept >= 0.50 and climbs and r1[1] > 0 and r2[1] > 0 else "PARTIALLY SUPPORTED")
print(f"PREREGISTERED VERDICT: {verdict}")
for nm, c in (("stanza-heavy without matching", RAW_H), ("C1", C1), ("C2", C2)):
    x = (c["bt"][:, 5] - c["bt"][:, 2]) / (RAW["bt"][:, 5] - RAW["bt"][:, 2])
    lo, hi = ci(x)
    print(f"for comparison, kept share of {nm}: {diff(c)[0] / r0[0]:.2f} [{lo:.2f}, {hi:.2f}]")

# ------------------------------------------------------------------ twins

head("TWINS — a `~` put in by force: same past, same step, same random numbers")
who_f = torch.tensor([i for i, r in enumerate(P) if r["fork"]])
nf = len(who_f)
J = torch.tensor([P[i]["fork"]["j"] for i in who_f.tolist()])
AGE = J - torch.tensor([max(p for p in range(P[i]["fork"]["j"] + 1) if P[i]["ids"][p] == TILDE) for i in who_f.tolist()])
TB = {a: torch.tensor([P[i]["fork"]["arms"][a][1] for i in who_f.tolist()], dtype=F64) for a in ARMS}
kbk = torch.bucketize(torch.arange(K), EDGES, right=True) - 1
KLAB = LAB[:5] + ["16-31"]
WF = {"pt": ONE[:, who_f], "bt": BOOT[:, who_f]}


def arm_mean(x, sel):
    """[1] and [B] means over forks of x [forks, 32] on the k in sel"""
    v = x[:, sel].mean(1)
    return [(W @ v) / W.sum(1) for W in (WF["pt"], WF["bt"])]


print(f"forks: {nf} of {N} poems; index of the 。: mean {J.double().mean():.1f}; age of the stanza there: mean {AGE.double().mean():.1f}, "
      f"median {int(AGE.median())}")
print("  k = characters since the forced character   " + "".join(f"{x:>9s}" for x in KLAB))
tw = {a: [arm_mean(TB[a], kbk == k) for k in range(6)] for a in ARMS}
for a, nm in (("GO ON", "GO ON  the stanza goes on (position 16+)"), ("LINE", "LINE   a line break put in (position 16+)"),
              ("BREAK", "BREAK  a `~` put in (position = k)")):
    print(f"  {nm:43s} " + "".join(f"{float(x[0]):9.3f}" for x in tw[a]))
for a in ("GO ON", "LINE"):
    print(f"  gap {a} minus BREAK:")
    for k in range(6):
        d = tw[a][k][1] - tw["BREAK"][k][1]
        lo, hi = ci(d)
        print(f"    k {KLAB[k]:>5s}: {float(tw[a][k][0] - tw['BREAK'][k][0]):+.3f} [{lo:+.3f}, {hi:+.3f}]")
r_tw = [x - y for x, y in zip(tw["GO ON"][2], tw["BREAK"][2])]
r_ln = [x - y for x, y in zip(tw["LINE"][2], tw["BREAK"][2])]
FS = torch.zeros(N, T, dtype=F64)                                # which absolute steps the twins' k = 2-3 fall on
for i, j in zip(who_f.tolist(), J.tolist()):
    for k in (2, 3):
        FS[i, j + 2 + k - 1] += 1


def observed(mask):
    """mean budget at 16+ and at 2-3 at the twins' steps, among the poems in mask: ([1], [B]) each"""
    out = []
    for k in (5, 2):
        sel = ((bucket == k) & mask).to(F64)
        lev = []
        for W in (ONE, BOOT):
            w, c = W @ FS, W @ sel
            v = torch.where(c > 0, (W @ (bud * sel)) / c.clamp_min(1e-9), torch.nan)
            lev.append((torch.where(w > 0, v, 0.0) * w).sum(1) / w.sum(1))
        out.append(lev)
    return out


ob16, ob2 = observed(every)
r_ob = [x - y for x, y in zip(ob16, ob2)]
used = FS.sum(0).nonzero().flatten() + 1
share = float(r_tw[0] / r_ob[0])
slo, shi = ci(r_tw[1] / r_ob[1])
label = "POSITION" if share >= 0.67 else "SELECTION" if share <= 0.33 else "MIXED"
print(f"R(twin) = GO ON minus BREAK at k 2-3: {float(r_tw[0]):+.3f} [{ci(r_tw[1])[0]:+.3f}, {ci(r_tw[1])[1]:+.3f}]; "
      f"with the line break as the other arm {float(r_ln[0]):+.3f} [{ci(r_ln[1])[0]:+.3f}, {ci(r_ln[1])[1]:+.3f}]")
print(f"R(obs)  = 16+ minus 2-3 at the same steps ({int(used.min())}..{int(used.max())}) in all fresh poems: {float(r_ob[0]):+.3f} "
      f"[{ci(r_ob[1])[0]:+.3f}, {ci(r_ob[1])[1]:+.3f}]")
print(f"levels at those steps: her own 16+ {float(ob16[0]):.3f}, GO ON {float(tw['GO ON'][2][0]):.3f}; her own 2-3 {float(ob2[0]):.3f}, "
      f"BREAK {float(tw['BREAK'][2][0]):.3f}")
print(f"share = R(twin) / R(obs) = {share:.2f} [{slo:.2f}, {shi:.2f}]")
print(f"LABEL (POSITION if >= 0.67, SELECTION if <= 0.33, MIXED in between): {label}")
g23, g16 = (float(tw["GO ON"][k][0] - tw["BREAK"][k][0]) for k in (2, 5))
print(f"gap at k 16-31 as a share of the gap at 2-3: {g16 / g23:.2f} (guess: below 0.33)")
print("  what is on the page, by arm and k: share of steps whose current character has an earlier copy / last three characters already stood together")
for a in ARMS:
    full = [torch.tensor([P[i]["ids"][: P[i]["fork"]["j"] + 1] + P[i]["fork"]["arms"][a][0]]) for i in who_f.tolist()]
    has, lp3 = [], []
    for x, j in zip(full, J.tolist()):
        mm, tri = copies(x)
        has.append((mm[0, j + 1: j + 1 + K] > 0).double())       # window at step j + 2 + k ends at index j + 1 + k
        lp3.append(tri[0, j + 1: j + 1 + K].double())
    has, lp3 = torch.stack(has), torch.stack(lp3)
    print(f"    {a:6s}" + "".join(f"   {KLAB[k]}: {has[:, kbk == k].mean():.3f} / {lp3[:, kbk == k].mean():.3f}" for k in range(6)))

# ------------------------------------------------------------------ S1

head("S1 — same text, marker swapped (stanza-heavy poems, stanzas opened by a `~` of her own)")
own = heavy & (opener > 0)
nan = float("nan")
SW = {k: torch.tensor([[nan if x is None else x for x in r["swap"][k]] if r["swap"] else [nan] * T for r in P], dtype=F64)
      for k in ("line", "space")}
assert bool((~SW["line"][own].isnan()).all())
prev_open = torch.zeros(N, T, dtype=torch.long)                  # the `~` before the opener: position without the marker
for i, r in enumerate(P):
    marks = [p for p, c in enumerate(r["ids"][: T + 1]) if c == TILDE]
    before = {b: a for a, b in zip(marks, marks[1:])}
    for s_ in range(T):
        prev_open[i, s_] = before.get(int(opener[i, s_]), 0)
unmarked = steps - 1 - prev_open
print("  same steps, same text; mean budget as written, and with the opening `~` turned into a line break or a space")
print("  position        n    as written   line break   change [95% interval]        space   change [95% interval]")
for k in range(6):
    sel = own & (bucket == k)
    v = {nm: curve(sel, y=x, need=(k,))["pt"][k] for nm, x in (("real", bud), ("line", SW["line"]), ("space", SW["space"]))}
    d = {nm: curve(sel, y=SW[nm] - bud, need=(k,)) for nm in ("line", "space")}
    e = {nm: ci(d[nm]["bt"][:, k]) for nm in d}
    print(f"  {LAB[k]:>5s}   {int(sel.sum()):8d}      {float(v['real']):.3f}        {float(v['line']):.3f}      {float(d['line']['pt'][k]):+.3f} "
          f"[{e['line'][0]:+.3f}, {e['line'][1]:+.3f}]      {float(v['space']):.3f}   {float(d['space']['pt'][k]):+.3f} "
          f"[{e['space'][0]:+.3f}, {e['space'][1]:+.3f}]")
sel = own & (bucket == 2) & (unmarked >= 16)
for nm in ("line", "space"):
    d = curve(sel, y=SW[nm] - bud, need=(2,))
    lo, hi = ci(d["bt"][:, 2])
    print(f"  at 2-3 where the position without the marker would be 16+ (n={int(sel.sum())}), {nm}: {float(d['pt'][2]):+.3f} [{lo:+.3f}, {hi:+.3f}]")
print("the curve at the same absolute position, on these stanzas:")
print(HEAD)
line("as written", curve(own & late, **same_step))
line("with the opening `~` as a line break", curve(own & late, y=torch.nan_to_num(SW["line"]), **same_step))
line("with the opening `~` as a space", curve(own & late, y=torch.nan_to_num(SW["space"]), **same_step))

# ------------------------------------------------------------------ S2

head("S2 — variants of R(P) (same absolute position unless noted)")
print(HEAD)
line("P, for reference", PRI)
line("all poems", curve(late, **same_step))
line("all poems, ordinary stanzas only", curve(late & ordinary, **same_step))
for n_ in (4, 5):
    mk = (n_tilde >= n_)[:, None].expand(N, T)
    line(f"at least {n_} `~` ({int((n_tilde >= n_).sum())} poems)", curve(mk & late, **same_step))
for lim in (30, 60):
    line(f"C1 with run-on limit {lim}", curve(heavy & late & (length <= lim), **same_step))
line("only stanzas opened by her own `~`", curve(own & late, **same_step))
line("closing `~` steps left out", curve(heavy & late & (wrote != TILDE), **same_step))
seventeen = (length >= 17) & (length <= 40)
line("only stanzas 17-40 long", curve(heavy & late & seventeen, **same_step))
line("earlier copies held equal, run-ons kept in", curve(heavy & late, **m_cell))
for nm, mk in (("same current character", heavy & late), ("same current character, ordinary stanzas", heavy & late & ordinary)):
    c = curve(mk, cell=((steps - 17).clamp_min(0) // 16) * len(m.vocab) + cur, ncell=4 * len(m.vocab), need=(2, 5), floor=5, mix="overlap")
    line(nm, c, f"  ({c['cells']} cells of 16 steps x character)")
ENDS = torch.tensor([m.id[c] in {m.id[x] for x in "~。！？\n "} for c in m.vocab])
place = torch.zeros(N, T, dtype=torch.long)                      # characters since the last line end (0 = right after it)
for s_ in range(T):
    place[:, s_] = torch.where(ENDS[cur[:, s_]], 0, place[:, s_ - 1] + 1 if s_ else 0)
for nm, mk in (("same place in the line", heavy & late), ("same place in the line, ordinary stanzas", heavy & late & ordinary)):
    c = curve(mk, cell=block8 * 9 + place.clamp_max(8), ncell=72, need=(2, 5), floor=10, mix="overlap")
    line(nm, c, f"  ({c['cells']} cells of 8 steps x place)")
for lo_ in (17, 33, 49, 65):
    hi_ = lo_ + 15 if lo_ > 17 else 32
    mk = (steps >= lo_) & (steps <= hi_)
    line(f"steps {lo_}-{hi_}", curve(heavy & mk, **same_step))
    line(f"steps {lo_}-{hi_}, ordinary stanzas only", curve(heavy & mk & ordinary, **same_step))


print("  the 16+ bucket opened up, steps 49-80 at the same absolute position:")
deeper = torch.bucketize(pos, torch.tensor([0, 2, 4, 8, 16, 32]), right=True) - 1
print("  " + " " * 46 + "".join(f"{x:>8s}" for x in ("0-1", "2-3", "4-7", "8-15", "16-31", "32+")) + "    32+ minus 16-31")
for nm, mk in (("all poems", steps >= 49), ("stanza-heavy", heavy & (steps >= 49))):
    c = curve(mk, bk=deeper, **same_step)
    print(f"  {nm:46s}" + "".join(f"{f3(float(x)):>8s}" for x in c["pt"]) + f"    {rise(c, 5, 4)}  (n at 32+: {c['n'][5]})")


def within_poem(mask):
    """budget = poem + step + position bucket; returns the coefficients against bucket 2-3"""
    cols = [(bucket == k).to(F64) for k in (0, 1, 3, 4, 5)] + [(steps == t_).to(F64) for t_ in range(18, T + 1)]
    X = torch.stack(cols, -1)
    w = mask.to(F64)
    cnt = w.sum(1).clamp_min(1)
    X = (X - ((X * w[..., None]).sum(1) / cnt[:, None])[:, None]) * w[..., None]
    y = (bud - ((bud * w).sum(1) / cnt)[:, None]) * w
    G = torch.einsum("ntp,ntq->npq", X, X)
    c = torch.einsum("ntp,nt->np", X, y)
    p = X.shape[-1]
    ridge = 1e-9 * torch.eye(p, dtype=F64)
    out = []
    for W in (ONE, BOOT):
        A = (W @ G.view(N, -1)).view(-1, p, p) + ridge
        out.append(torch.linalg.solve(A, W @ c)[:, :5])
    return out


print("  within one poem (an effect per poem and per step), budget relative to 2-3:")
for nm, mk in (("stanza-heavy", heavy & late), ("stanza-heavy, ordinary stanzas", heavy & late & ordinary)):
    pt, bt = within_poem(mk)
    print(f"    {nm:33s}" + "  ".join(f"{LAB[k]}: {float(pt[0, i]):+.3f} [{ci(bt[:, i])[0]:+.3f}, {ci(bt[:, i])[1]:+.3f}]"
                                    for i, k in enumerate((0, 1, 3, 4, 5)) if k >= 3))

# ------------------------------------------------------------------ S3, S4

head("S3 — what feeds the 16+ bucket")
D01_L = torch.tensor([[x[2] for x in positions(ids)] for ids, _, _ in D01])
D01_H = torch.tensor([ids[1: T + 1].count(TILDE) >= HEAVY for ids, _, _ in D01])[:, None].expand(24, T)
for nm, B_, G_, L_, H_ in (("D01's 24 poems", D01_B, D01_P, D01_L, D01_H), ("fresh poems", bud, bucket, length, heavy)):
    deep = G_ == 5
    n_ = int(deep.sum())
    print(f"  {nm}: {int(H_[:, 0].sum())} of {len(H_)} stanza-heavy; {n_} steps at 16+, mean {B_[deep].mean():.3f}")
    for lab, sel in ((f"poems with fewer than {HEAVY} '~'", deep & ~H_), ("stanza-heavy poems", deep & H_),
                     (f"run-on stanzas (longer than {LIMIT})", deep & (L_ > LIMIT)), ("ordinary stanzas", deep & (L_ <= LIMIT)),
                     ("ordinary stanzas of stanza-heavy poems", deep & H_ & (L_ <= LIMIT))):
        k_ = int(sel.sum())
        print(f"    {lab:42s} {k_:6d} steps ({100 * k_ / n_:.1f}%), mean {float(B_[sel].mean()) if k_ else nan:.3f}")

head("S4 — what is on the page, by position at the same absolute position (stanza-heavy poems)")
print("  " + " " * 46 + "".join(f"{x:>8s}" for x in LAB))
for tag_, mk in (("", heavy & late), (", ordinary", heavy & late & ordinary)):
    for nm, y in (("earlier copies M, mean", M), ("share with at least one earlier copy", M > 0), ("share inside a loop (last three repeat)", loop)):
        c = curve(mk, y=y.to(F64), **same_step)
        print(f"  {nm + tag_:46s}" + "".join(f"{float(x):8.3f}" for x in c["pt"]))
    for nm, sel in (("budget, no earlier copy", M == 0), ("budget, at least one earlier copy", M > 0), ("budget, not in a loop", ~loop), ("budget, in a loop", loop)):
        c = curve(mk & sel, need=(2, 3, 4, 5), **same_step)
        print(f"  {nm + tag_:46s}" + "".join(f"{f3(float(x)):>8s}" for x in c["pt"]) + f"    {rise(c)}")

# ------------------------------------------------------------------ earlier runs, examples

head("EARLIER RUNS, read from their output.txt")
d10 = open(os.path.join(LANE, "runs", "20261224-wave2-D10", "output.txt"), encoding="utf8").read()
print("  D01: " + "; ".join(x.strip() for x in d01_out.splitlines() if re.match(r"\s*pos (0|1|2|3|14|16\+): mean", x)))
print("  D10, E6, steps 129-320 of long poems: " + "; ".join(re.sub(r"\s+", " ", x.strip()) for x in d10.splitlines() if x.startswith("  position ") and "n=" in x))
d05 = open(os.path.join(LANE, "runs", "20261224-wave2-D05", "output.txt"), encoding="utf8").read()
print("  D05, budget after a 。 by stanza length: " + "; ".join(x.strip().split(",")[0] for x in d05.splitlines() if re.match(r"\s+\S+: copy budget", x)))
d09 = open(os.path.join(LANE, "runs", "20261224-wave1-D09", "output.txt"), encoding="utf8").read()
print("  D09: " + next(x.strip() for x in d09.splitlines() if "with a match in context" in x))

head("EXAMPLES")
i = next(i for i in range(N) if hv[i])
print(f"  first stanza-heavy poem, seed {SEEDS[i]}: {show(P[i]['ids'][: T + 1])}")
i = int(who_f[0])
j = P[i]["fork"]["j"]
print(f"  first twin, seed {SEEDS[i]}, fork after index {j}: past {show(P[i]['ids'][: j + 1])}")
for a in ARMS:
    print(f"    {a:6s} {show(P[i]['fork']['arms'][a][0])}")

# ------------------------------------------------------------------ exploratory

head("EXPLORATORY — added after the first full run, no weight in the verdict or the label")
# Every stanza-heavy poem again, stanza by stanza: where the copied probability goes with the opening `~` as
# written, as a line break and as a space, and the budget with the `~` taken out of the text altogether.
KIND = ("the marker's own place", "after an earlier copy", "all other places")
VERS = (("as written", None), ("line", LINE), ("space", SPACE))
goes = {(kind, nm): torch.full((N, T), nan, dtype=F64) for kind in KIND for nm, _ in VERS}
OUT_ = torch.full((N, T), nan, dtype=F64)
for i, r in enumerate(P):
    if not r["swap"]:
        continue
    ids = r["ids"][:T]
    x = torch.tensor(ids)
    eq = torch.zeros(T, T, dtype=torch.bool)                     # [now, target]: the target's left neighbour is the current character
    eq[:, 1:] = x[:, None] == x[None, :-1]
    marks = [p for p in range(1, T) if ids[p] == TILDE]
    base = {}
    m.forward(torch.tensor([ids]), base)
    for o, end in zip(marks, marks[1:] + [T]):
        hit = eq[o:end, :end].clone()
        hit[:, o] = False
        if o + 1 < end:
            hit[:, o + 1] = False                                # its left neighbour is the character that gets replaced
        for nm, sub_ in VERS:
            if sub_ is None:
                cp = base["copy"][0, o:end, :end]
            else:
                text = ids[:end]
                text[o] = sub_
                c_ = {}
                m.forward(torch.tensor([text]), c_)
                cp = c_["copy"][0, o:end]
            own_, after_ = cp[:, o], (cp * hit).sum(1)
            for kind, v in zip(KIND, (own_, after_, cp.sum(1) - own_ - after_)):
                goes[kind, nm][i, o:end] = v
        OUT_[i, o:end] = one_pass(ids[:o] + ids[o + 1:end])[o - 1:end - 1]
total = {nm: sum(goes[kind, nm] for kind in KIND) for nm, _ in VERS}
chk = max(float((total[nm] - y_)[own].abs().max()) for nm, y_ in (("as written", bud), ("line", SW["line"]), ("space", SW["space"])))
# the budget if the marker's own place could not be copied from: exact, because the pointer is the last step
barred = {nm: (total[nm] - goes[KIND[0], nm]) / (1 - goes[KIND[0], nm]) for nm, _ in VERS}


def change(sel, y, k):
    c = curve(own & (bucket == k) & sel, y=y, need=(k,))
    a_, b_ = ci(c["bt"][:, k])
    return f"{LAB[k]}: {float(c['pt'][k]):+.3f} [{a_:+.3f}, {b_:+.3f}]"


print("E1. the marker's hold, position by position: budget without the opening `~` minus budget as written, same text")
print("  position        n     as a line break             as a space                  taken out")
SPLIT = [(k, k) for k in range(16)] + [(16, 23), (24, 31), (32, 79)]
for lo_, hi_ in SPLIT:
    sel = own & (pos >= lo_) & (pos <= hi_)
    row = []
    for y in (SW["line"], SW["space"], OUT_):
        c = curve(sel, y=y - bud, bk=torch.zeros_like(pos), nb=1)
        a_, b_ = ci(c["bt"][:, 0])
        row.append(f"{float(c['pt'][0]):+.3f} [{a_:+.3f}, {b_:+.3f}]")
    print(f"  {str(lo_) if lo_ == hi_ else f'{lo_}-{hi_}':>7s} {int(sel.sum()):8d}     " + "     ".join(row))

print("E2. is the extra copying real, or is it the character that was put in?")
print("  where the copied probability goes, mean per step:")
print("    position                              " + "".join(f"{LAB[k]:>19s}" for k in range(1, 6)))
for kind in KIND:
    for nm, _ in VERS:
        cells_ = []
        for k in range(1, 6):
            v = float(goes[kind, nm][own & (bucket == k)].mean())
            w_ = float(goes[kind, "as written"][own & (bucket == k)].mean())
            cells_.append((f"{v:.3f}" + ("" if nm == "as written" else f" ({v - w_:+.3f})")).rjust(19))
        print(f"    {kind:24s} {nm:10s}   " + "".join(cells_))
print(f"    check, sums against S1 step by step: largest difference {chk:.1e}")

print("E3. twins against her own steps at the same absolute step and the same place in the line")


def reference(arm, bk_):
    """her own mean budget in bucket bk_ at the steps and places the arm occupies at k = 2-3"""
    cell = torch.zeros(N, T * 9, dtype=F64)
    for i, j in zip(who_f.tolist(), J.tolist()):
        text = P[i]["ids"][: j + 1] + P[i]["fork"]["arms"][arm][0]
        for k in (2, 3):
            s_ = j + 2 + k
            d_ = 0
            while not ENDS[text[s_ - 1 - d_]]:
                d_ += 1
            cell[i, (s_ - 1) * 9 + min(d_, 8)] += 1
    sel = bucket == bk_
    flat = (who * T * 9 + (steps - 1) * 9 + place.clamp_max(8))[sel]
    S = torch.zeros(N * T * 9, dtype=F64).scatter_add_(0, flat, bud[sel]).view(N, -1)
    C = torch.zeros(N * T * 9, dtype=F64).scatter_add_(0, flat, torch.ones(len(flat), dtype=F64)).view(N, -1)
    good_ = C.sum(0) >= 10
    out = []
    for W in (ONE, BOOT):
        w, c = (W @ cell) * good_, W @ C
        w = w * (c > 0)
        out.append(((W @ S) / c.clamp_min(1e-9) * w).sum(1) / w.sum(1))
    return out, float((cell.sum(0) * good_).sum() / cell.sum())


a16, cov16 = reference("GO ON", 5)
a2, cov2 = reference("BREAK", 2)
r_pl = [x - y for x, y in zip(a16, a2)]
print(f"  her own 16+ {float(a16[0]):.3f} against GO ON {float(tw['GO ON'][2][0]):.3f}; her own 2-3 {float(a2[0]):.3f} against BREAK "
      f"{float(tw['BREAK'][2][0]):.3f} (cells cover {100 * cov16:.1f}% and {100 * cov2:.1f}% of the twins' steps)")
print(f"  R(obs) at the same place {float(r_pl[0]):+.3f} [{ci(r_pl[1])[0]:+.3f}, {ci(r_pl[1])[1]:+.3f}]; share {float(r_tw[0] / r_pl[0]):.2f} "
      f"[{ci(r_tw[1] / r_pl[1])[0]:.2f}, {ci(r_tw[1] / r_pl[1])[1]:.2f}]")
print(f"  share with the line break as the other arm, against the registered R(obs): {float(r_ln[0] / r_ob[0]):.2f} "
      f"[{ci(r_ln[1] / r_ob[1])[0]:.2f}, {ci(r_ln[1] / r_ob[1])[1]:.2f}]")

print("E4. inside the twins: how much of a stanza's climb happens anyway?")
cl = {a: [x - y for x, y in zip(tw[a][5], tw[a][2])] for a in ("BREAK", "GO ON")}
for a in cl:
    print(f"  {a:6s} from k 2-3 to k 16-31: {float(cl[a][0]):+.3f} [{ci(cl[a][1])[0]:+.3f}, {ci(cl[a][1])[1]:+.3f}]")
x = cl["GO ON"][1] / cl["BREAK"][1]
print(f"  GO ON's climb as a share of BREAK's: {100 * float(cl['GO ON'][0] / cl['BREAK'][0]):.0f}% [{100 * ci(x)[0]:.0f}%, {100 * ci(x)[1]:.0f}%]")

print("E5. D10's long poems (200 poems, steps 129-280, 65 to 128 characters in view), same number of characters in view")
L10 = [json.loads(x) for x in open(os.path.join(LANE, "runs", "20261224-wave2-D10", "corpus.jsonl"), encoding="utf8").read().splitlines()[1:]]
n10 = len(L10)
g = torch.Generator().manual_seed(STAT_SEED)
B10 = torch.zeros(N_BOOT, n10, dtype=F64).scatter_add_(1, torch.randint(0, n10, (N_BOOT, n10), generator=g), torch.ones(N_BOOT, n10, dtype=F64))
S10 = {nm: torch.zeros(n10, 6 * 64, dtype=F64) for nm in ("all", "ordinary")}
C10 = {nm: torch.zeros(n10, 6 * 64, dtype=F64) for nm in ("all", "ordinary")}
for i, r in enumerate(L10):
    marks = [p for p, c in enumerate(r["ids"]) if c == TILDE] + [10 ** 6]
    a = 0
    for s in range(1, 281):
        while marks[a + 1] <= s - 1:
            a += 1
        if s < 129:
            continue
        p_ = s - 1 - marks[a]
        key = int(torch.bucketize(torch.tensor(p_), EDGES, right=True) - 1) * 64 + (s - 129) % 64
        for nm in ("all", "ordinary") if marks[a + 1] - marks[a] - 1 <= LIMIT else ("all",):
            S10[nm][i, key] += r["budget"][s - 1]
            C10[nm][i, key] += 1
print(HEAD)
for nm in ("all", "ordinary"):
    full = C10[nm].sum(0).view(6, 64)
    use_ = (full > 0).all(0)
    res = []
    for W in (torch.ones(1, n10, dtype=F64), B10):
        s_, c_ = (W @ S10[nm]).view(-1, 6, 64)[:, :, use_], (W @ C10[nm]).view(-1, 6, 64)[:, :, use_]
        w = (c_ > 0).all(1).to(F64)
        res.append(((s_ / c_.clamp_min(1e-9)) * w[:, None]).sum(-1) / w.sum(-1, keepdim=True))
    c = {"pt": res[0][0], "bt": res[1]}
    line({"all": "all stanzas", "ordinary": "ordinary stanzas only"}[nm], c, f"  (n at 16+: {int(full[5].sum())})")
    print(f"    steps up: 2-3 to 4-7 {rise(c, 3, 2)}   4-7 to 8-15 {rise(c, 4, 3)}   8-15 to 16+ {rise(c, 5, 4)}")
    a_, b_ = ci(c["bt"][:, 5] / c["bt"][:, 2])
    print(f"    budget at 16+ divided by budget at 2-3: {float(c['pt'][5] / c['pt'][2]):.2f} [{a_:.2f}, {b_:.2f}]")

print("E6. S1's curves at the same absolute position, ordinary stanzas only")
print(HEAD)
for nm, y in (("as written", bud), ("with the opening `~` as a line break", torch.nan_to_num(SW["line"])),
              ("with the opening `~` as a space", torch.nan_to_num(SW["space"]))):
    c = curve(own & late & ordinary, y=y, **same_step)
    line(nm, c)
    print(f"    steps up: 2-3 to 4-7 {rise(c, 3, 2)}   4-7 to 8-15 {rise(c, 4, 3)}   8-15 to 16+ {rise(c, 5, 4)}")

print("E7. does the rise grow with the text, or only in proportion? budget at 16+ divided by budget at 2-3, stanza-heavy poems")
for lo_, hi_ in ((17, 32), (33, 48), (49, 64), (65, 80)):
    out = []
    for nm, mk in (("all stanzas", heavy), ("ordinary", heavy & ordinary)):
        c = curve(mk & (steps >= lo_) & (steps <= hi_), **same_step)
        a_, b_ = ci(c["bt"][:, 5] / c["bt"][:, 2])
        out.append(f"{nm} {float(c['pt'][5] / c['pt'][2]):.2f} [{a_:.2f}, {b_:.2f}]")
    print(f"  steps {lo_}-{hi_}: " + ", ".join(out))
early, last = (curve(heavy & (steps >= lo_) & (steps <= hi_), **same_step) for lo_, hi_ in ((17, 32), (65, 80)))
print("  and the other way round, same position in the stanza, steps 65-80 minus steps 17-32: "
      + "  ".join(f"{LAB[k]}: {float(last['pt'][k] - early['pt'][k]):+.3f} [{ci(last['bt'][:, k] - early['bt'][:, k])[0]:+.3f}, "
                  f"{ci(last['bt'][:, k] - early['bt'][:, k])[1]:+.3f}]" for k in (2, 3, 4, 5)))

print("E8. the marker's hold without that artefact: the `~` taken out of the text, or its place barred as a copy target in both versions")
for lab, y in (("taken out", OUT_ - bud), ("as a line break, place barred", barred["line"] - barred["as written"]),
               ("as a space, place barred", barred["space"] - barred["as written"])):
    print(f"  {lab:32s}" + "  ".join(change(every, y, k) for k in range(1, 6)))
print("  taken out, by whether the current character has an earlier copy:")
for lab, sel in (("no earlier copy", M == 0), ("at least one", M > 0)):
    print(f"  {lab:32s}" + "  ".join(change(sel, OUT_ - bud, k) for k in range(1, 6)))
c = curve(own & (bucket == 2) & (unmarked >= 16), y=OUT_ - bud, need=(2,))
d23, (a_, b_) = float(c["pt"][2]), ci(c["bt"][:, 2])
print(f"  taken out, at 2-3 where the position without the marker would be 16+: {d23:+.3f} [{a_:+.3f}, {b_:+.3f}]; "
      f"that is {100 * d23 / float(r_tw[0]):.0f}% of the twins' gap")
print("  curves at the same absolute position:")
print(HEAD)
for lab, y in (("as written", bud), ("`~` taken out", OUT_), ("as written, place barred", barred["as written"]),
               ("as a line break, place barred", barred["line"]), ("as a space, place barred", barred["space"])):
    y = torch.nan_to_num(y)
    line(lab, curve(own & late, y=y, **same_step))
    line(lab + ", ordinary", curve(own & late & ordinary, y=y, **same_step))

print("E9. nearness: how far back is the latest earlier copy of the current character?")
gapto = torch.full((N, T), 999, dtype=torch.long)
for s_ in range(T):
    for d_ in range(s_, 0, -1):                                  # nearest last, so it wins
        gapto[:, s_] = torch.where(cur[:, s_ - d_] == cur[:, s_], d_, gapto[:, s_])
D_BIN = torch.bucketize(gapto, torch.tensor([1, 4, 8, 16, 32, 999]), right=True) - 1
M3 = torch.bucketize(M, torch.tensor([0, 1, 2, 4]), right=True) - 1
print("  share of steps by distance, stanza-heavy poems, ordinary stanzas, same absolute position:")
print("  " + " " * 46 + "".join(f"{x:>8s}" for x in LAB))
for b_, nm in enumerate(("1-3 back", "4-7", "8-15", "16-31", "32 or more", "no earlier copy")):
    c = curve(heavy & late & ordinary, y=(D_BIN == b_).to(F64), **same_step)
    print(f"  {nm:46s}" + "".join(f"{float(x):8.3f}" for x in c["pt"]))
print(HEAD)
line("C1, for reference", C1)
c = curve(heavy & late & ordinary, cell=block8 * 6 + D_BIN, ncell=48, need=(2, 3, 4, 5), floor=10, mix="pooled")
line("C1, same distance to the latest copy", c, f"  ({c['cells']} cells, {100 * c['cover']:.1f}% of the steps)")
c = curve(heavy & late & ordinary, cell=(block8 * 6 + D_BIN) * 4 + M3, ncell=192, need=(2, 3, 4, 5), floor=10, mix="pooled")
line("C1, same distance and same number", c, f"  ({c['cells']} cells, {100 * c['cover']:.1f}% of the steps)")
inside = gapto < pos
print("  share of steps whose latest earlier copy stands in the same stanza:")
c = curve(heavy & late & ordinary & (M > 0), y=inside.to(F64), need=(2, 3, 4, 5), **same_step)
print("  " + " " * 46 + "".join(f"{f3(float(x)):>8s}" for x in c["pt"]))

print("  and with the `~` taken out of the text as well (stanzas opened by a `~` of her own):")
for lab, y in (("C2 on these stanzas, as written", bud), ("C2 on these stanzas, `~` taken out", torch.nan_to_num(OUT_))):
    line(lab, curve(own & late & ordinary, y=y, **m_cell))

print("E10. the twins' gap split in two: BREAK's own text read again without the `~`")
print("  marker in view = BREAK's text without the `~` minus BREAK; what she wrote = GO ON minus BREAK's text without the `~`")
bare_ = []
for i, j in zip(who_f.tolist(), J.tolist()):
    text = P[i]["ids"][: j + 1] + P[i]["fork"]["arms"]["BREAK"][0][1:-1]
    bare_.append(one_pass(text)[j: j + K])                       # step j + 2 + k now ends at index j + k
bare_ = torch.stack(bare_)
print("  k = characters since the forced `~`  " + "".join(f"{x:>26s}" for x in KLAB))
for lab, x in (("gap", TB["GO ON"] - TB["BREAK"]), ("marker in view", bare_ - TB["BREAK"]), ("what she wrote", TB["GO ON"] - bare_)):
    out = []
    for k in range(6):
        pt, bt = arm_mean(x, kbk == k)
        out.append(f"{float(pt[0]):+.3f} [{ci(bt)[0]:+.3f}, {ci(bt)[1]:+.3f}]".rjust(26))
    print(f"  {lab:37s}" + "".join(out))
pt, bt = arm_mean(bare_ - TB["BREAK"], kbk == 2)
x = bt / r_tw[1]
print(f"  marker in view as a share of the gap at 2-3: {float(pt[0] / r_tw[0]):.2f} [{ci(x)[0]:.2f}, {ci(x)[1]:.2f}]")

print()
same = sha() == sha_start
print(f"G6 weights sha256 unchanged at the end: {same}")
print(f"finished in {time.time() - T0:.0f} s")
sys.exit(0 if same else 1)
