"""D68 — design step (run 20261225-xmas-D68). READS ONLY: the original weights, config.json, D36's and D53's saved files.

No weight is edited here and no poem is written. It derives, before PREREG.md is finished:
  1. the place-vs-read table for the whole alphabet, with D36's own conversion (part R2 of its analyze.py, ported unchanged),
  2. the map from a count to a bias, fitted on the in-line characters,
  3. the list of characters the inclusion rule picks, with old and new bias.
Output: design.txt (tee), place-vs-read.tsv (384 rows), design.json (the edit, read by build_fork.py).

THE INCLUSION RULE, written into this file before it was run for the first time. A character is edited if all three hold:
  R1  D36's model can judge it (the eight commonest characters and the marks have no close neighbours in the order),
  R2  its place suggests at least 9 copies more than she read (whole numbers, as D36's table prints them; 9 = the gap of 幸),
  R3  the placement is reliable under D36's noise model: "too rare here" has probability 0.9 or more with the fitted noise AND still
      0.9 or more with the noise variance doubled (the characters D36 prints in bold).
"""
import gzip
import hashlib
import json
import math
import os
import sys

sys.dont_write_bytecode = True
import torch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

torch.set_num_threads(1)
torch.set_grad_enabled(False)
F64 = torch.float64
RUN = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.dirname(RUN)
WDIR = os.path.expanduser("~/Projects/daughter-eim1/weights/daughter-eim1")
WPATH = os.path.join(WDIR, "model.safetensors")
SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
D36 = os.path.join(RUNS, "20261224-wave4-D36", "displacement.tsv")
D53 = os.path.join(RUNS, "20261225-wave7-D53", "poems.jsonl.gz")
GAP, SURE = 9, 0.9
TOTAL = 57714                                                             # sum of the 384 table entries (count + 1), D17


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def show(c):
    return {"\n": "⏎", " ": "␣"}.get(c, c)


assert sha(WPATH) == SHA
print(f"original weights sha256 {SHA} (read only)")
V = json.load(open(os.path.join(WDIR, "config.json"), encoding="utf8"))["vocab"]
ID = {c: i for i, c in enumerate(V)}
B32 = load_file(WPATH)["bias"]
assert B32.dtype == torch.float32 and B32.shape == (128, 384) and bool((B32 == B32[0]).all())
bias = B32[0].to(F64)
ent = bias.exp() * TOTAL / 384
assert float((ent - ent.round()).abs().max()) < 1e-3
READ = [int(e) - 1 for e in ent.round().tolist()]
assert sum(READ) == 57330 and READ[0] == 1689 and READ[ID["貓"]] == READ[ID["幸"]] == 0
print(f"census read from the bias (entry - 1): {sum(READ):,} characters, `~` {READ[0]:,}, 貓 0, 幸 0; all 128 rows of the bias are equal")

# ------------------------------------------------------------------------------------------------------------------------
# D36's conversion, part R2 of its analyze.py, unchanged: S falls along the vocabulary; a count is in line with S, too rare
# here, or too common here; exact forward-backward; level = median of 4,000 draws of the whole falling curve, same seed.
# ------------------------------------------------------------------------------------------------------------------------
MARKS = set("。，？！\n ")
HAN = [i for i in range(2, 384) if V[i] not in MARKS]
XH = [READ[i] for i in HAN]
SKIP = 8
XM = XH[SKIP:]
_g = [float(k) for k in range(1, 101)]
while _g[-1] < 1300:
    _g.append(_g[-1] * 1.01)
SG = torch.tensor(_g, dtype=F64)
WG = torch.where(SG <= 100, 1 / SG, torch.full_like(SG, 0.01))


def Phi(z):
    return 0.5 * torch.erfc(-z / math.sqrt(2))


def emission(x, eps, dl, pl, ph):
    e, d = eps[:, None, None], dl[:, None, None]
    s, t = SG[None, None], torch.tensor(x, dtype=F64)[None, :, None]
    sd = (e * s + (d * s) ** 2).sqrt()
    core = Phi((t - s + .5) / sd) - Phi((t - s - .5) / sd)
    lo = torch.where(t < s, 1 / s, torch.zeros_like(s)).expand_as(core)
    hi = torch.where((t > s) & (t <= 2 * s), 1 / s, torch.zeros_like(s)).expand_as(core)
    return (1 - pl - ph) * core, pl * lo, ph * hi


def forward(E, keep=False):
    B, n, K = E.shape
    a, ll = torch.ones(B, K, dtype=F64), torch.zeros(B, dtype=F64)
    A = torch.zeros_like(E) if keep else None
    for i in range(n):
        if i:
            a = a.flip(1).cumsum(1).flip(1)
        a = a * E[:, i] * WG
        z = a.sum(1)
        ll += z.log()
        a = a / z[:, None]
        if keep:
            A[:, i] = a
    return ll, A


def posterior(x, eps, dl, pl, ph):
    c, lo, hi = emission(x, torch.tensor([eps], dtype=F64), torch.tensor([dl], dtype=F64), pl, ph)
    E = c + lo + hi
    ll, A = forward(E, True)
    n = E.shape[1]
    b, G = torch.ones(E.shape[2], dtype=F64), torch.zeros_like(A[0])
    G[n - 1] = A[0, n - 1]
    for i in range(n - 2, -1, -1):
        b = (b * E[0, i + 1] * WG).cumsum(0)
        b = b / b.max()
        G[i] = A[0, i] * b
    G = G / G.sum(1, keepdim=True)
    r = G / E[0].clamp_min(1e-300)
    return dict(ll=float(ll[0]), low=(r * lo[0]).sum(1), high=(r * hi[0]).sum(1), S=(G * SG).sum(1), A=A[0])


def fit3(x, start, iters=8):
    pl, ph = .12, .02
    (eps, dl), last = start, None
    for it in range(iters):
        st = (.5, .7, 1, 1.4, 2) if it < 2 else (.75, .87, 1, 1.15, 1.33)
        cb = ([(min(.9, eps * k), dl) for k in st] + [(eps, max(1e-3, dl * k)) for k in st if k != 1]
              + [(min(.9, eps * k), max(1e-3, dl / k)) for k in st if k != 1])
        c, lo, hi = emission(x, torch.tensor([u for u, _ in cb], dtype=F64), torch.tensor([v for _, v in cb], dtype=F64), pl, ph)
        ll, _ = forward(c + lo + hi)
        eps, dl = cb[int(ll.argmax())]
        r = posterior(x, eps, dl, pl, ph)
        npl, nph = max(1e-4, float(r["low"].mean())), max(1e-4, float(r["high"].mean()))
        stop = last is not None and abs(r["ll"] - last) < .02 and abs(npl - pl) < 2e-3
        last, pl, ph = r["ll"], npl, nph
        if stop:
            break
    r = posterior(x, eps, dl, pl, ph)
    r.update(eps=eps, dl=dl, pl=pl, ph=ph)
    return r


def paths(x, r, n, g):
    A, m = r["A"], len(x)
    out = torch.zeros(n, m, dtype=torch.long)
    j = torch.zeros(n, dtype=torch.long)
    for i in range(m - 1, -1, -1):
        cum = A[i].cumsum(0)
        base = torch.where(j > 0, cum[(j - 1).clamp_min(0)], torch.zeros(n, dtype=F64))
        u = base + torch.rand(n, generator=g, dtype=F64) * (cum[-1] - base)
        j = torch.maximum(torch.searchsorted(cum, u).clamp_max(len(SG) - 1), j)
        out[:, i] = j
    return out


F3 = max((fit3(XM, st) for st in ((.05, .03), (.02, .06), (.2, .01))), key=lambda r: r["ll"])
PT = SG[paths(XM, F3, 4000, torch.Generator().manual_seed(20261224 + 41))]
NOISY = posterior(XM, 2 * F3["eps"], F3["dl"] * 2 ** .5, F3["pl"], F3["ph"])
print(f"\nD36's noise model, fitted again on {len(XM)} characters: in line = variance {F3['eps']:.4f} x S + ({F3['dl']:.4f} x S)^2; "
      f"share too rare {F3['pl']:.3f}, too common {F3['ph']:.3f}")

T = {}
for k, i in enumerate(HAN):
    if k < SKIP:
        continue
    j = k - SKIP
    v = PT[:, j]
    T[i] = dict(place=int(f"{float(v.median()):.0f}"), lo=int(f"{float(torch.quantile(v, .05)):.0f}"), hi=int(f"{float(torch.quantile(v, .95)):.0f}"),
                rare=float(F3["low"][j]), common=float(F3["high"][j]), rare2=float(NOISY["low"][j]), common2=float(NOISY["high"][j]))

old = [ln.rstrip("\n").split("\t") for ln in open(D36, encoding="utf8")][1:]
same = sum(r[3] != "" and [int(r[3]), int(r[4]), int(r[5]), r[6], r[7]] ==
           [T[ID[r[1]]]["place"], T[ID[r[1]]]["lo"], T[ID[r[1]]]["hi"], f"{T[ID[r[1]]]['rare']:.3f}", f"{T[ID[r[1]]]['common']:.3f}"] for r in old)
print(f"against D36's displacement.tsv (level, 90% range, both probabilities): {same} of {sum(r[3] != '' for r in old)} characters identical")
assert same == 368
bold = "".join(V[i] for i in HAN if i in T and T[i]["rare2"] >= SURE)
print(f"still too rare with the noise variance doubled ({len(bold)}): {bold}")
assert set(bold) == set("妳白她姊頭妹髮老絲兮寸燈戲夕貓情漢姐幸")            # D36's printed list

# ------------------------------------------------------------------------------------------------------------------------
INLINE = [i for i in T if T[i]["rare"] < .5 and T[i]["common"] < .5]
EDIT = [i for i in T if T[i]["place"] - READ[i] >= GAP and T[i]["rare"] >= SURE and T[i]["rare2"] >= SURE]
assert len(INLINE) == 324 and not set(INLINE) & set(EDIT)
why = {}
for i in range(384):
    if i in EDIT:
        why[i] = "EDITED"
    elif i in INLINE:
        why[i] = "in line (control)"
    elif i not in T:
        why[i] = "sign or unknown, not judged" if V[i] in MARKS or i < 2 else "one of the eight commonest, not judged"
    elif T[i]["common"] >= .5:
        why[i] = "too common, left alone"
    elif T[i]["rare"] < SURE:
        why[i] = "perhaps too rare, left alone"
    elif T[i]["rare2"] < SURE:
        why[i] = "too rare, but not reliable (R3), left alone"
    else:
        why[i] = "too rare and reliable, but gap below 9 (R2), left alone"
print("\nwho is who:")
for w in dict.fromkeys(why[i] for i in range(384)):
    m = [i for i in range(384) if why[i] == w]
    print(f"  {w}: {len(m)}" + ("" if len(m) > 60 else "  " + " ".join(show(V[i]) + (f" {READ[i]}->{T[i]['place']}" if i in T else f" {READ[i]}") for i in m)))

# ------------------------------------------------------------------------------------------------------------------------
print("\nTHE MAP count -> bias")


def ols(x, y):
    mx, my = sum(x) / len(x), sum(y) / len(y)
    b = sum((p - mx) * (q - my) for p, q in zip(x, y)) / sum((p - mx) ** 2 for p in x)
    return my - b * mx, b


xs, ys = [math.log(READ[i] + 1) for i in INLINE], [float(bias[i]) for i in INLINE]
a, b = ols(xs, ys)
res = max(abs(a + b * x - y) for x, y in zip(xs, ys))
rest = [i for i in range(384) if i not in set(INLINE)]
out = max(abs(a + b * math.log(READ[i] + 1) - float(bias[i])) for i in rest)
order = sorted(INLINE, key=lambda i: READ[i])
mono = all(float(bias[p]) <= float(bias[q]) for p, q in zip(order, order[1:]))
print(f"  fitted on the {len(INLINE)} in-line characters: bias = {a:.7f} + {b:.7f} x ln(count + 1); largest error {res:.1e}; monotone: {mono}")
print(f"  by hand: -ln(57714 / 384) = {-math.log(TOTAL / 384):.7f} and 1")
print(f"  on the {len(rest)} entries it was not fitted on (eight commonest, out-of-line characters, signs): largest error {out:.1e}")
assert res < 1e-6 and out < 1e-6 and mono and abs(b - 1) < 1e-6
xp = [math.log(T[i]["place"] + 1) for i in INLINE]
a2, b2 = ols(xp, ys)
dev = sorted(abs(a2 + b2 * x - y) for x, y in zip(xp, ys))
print(f"  the same characters by their PLACE instead of their count: {a2:.4f} + {b2:.4f} x ln(place count + 1); half of them within {dev[len(dev) // 2]:.3f}, 95% within "
      f"{dev[int(.95 * len(dev))]:.3f}. So the level a place suggests can stand in for a count")

print("\nTHE EDIT (sorted by gap)")
edit = []
for i in sorted(EDIT, key=lambda i: READ[i] - T[i]["place"]):
    new = a + b * math.log(T[i]["place"] + 1)
    new32 = float(torch.tensor(new, dtype=torch.float32))
    edit.append(dict(char=V[i], id=i, read=READ[i], place=T[i]["place"], lo=T[i]["lo"], hi=T[i]["hi"], p=T[i]["rare"], p2=T[i]["rare2"],
                     old=float(bias[i]), new=new32, delta=new32 - float(bias[i]), factor=(T[i]["place"] + 1) / (READ[i] + 1)))
print("| character | id | read | place suggests [90%] | P too rare | with noise doubled | old bias | new bias | change | odds x |")
print("|---|---|---|---|---|---|---|---|---|---|")
for e in edit:
    print(f"| {e['char']} | {e['id']} | {e['read']} | {e['place']} [{e['lo']}, {e['hi']}] | {e['p']:.3f} | {e['p2']:.3f} | {e['old']:.7f} | {e['new']:.7f} | {e['delta']:+.4f} | {e['factor']:.3f} |")
add = sum(e["place"] - e["read"] for e in edit)
print(f"{len(edit)} characters; together {sum(e['read'] for e in edit)} read -> {sum(e['place'] for e in edit)}, {add} copies more = {add / 57330:.2%} of her text")

# ------------------------------------------------------------------------------------------------------------------------
print("\nFOR PLANNING ONLY — how often the ORIGINAL writes them, from D53's saved 290,000 default-setting poems")
cnt, has, n = [0] * 384, {e["id"]: 0 for e in edit}, 0
with gzip.open(D53, "rt", encoding="utf8") as f:
    for ln in f:
        t = json.loads(ln)[1:]
        n += 1
        for c in t:
            cnt[ID[c]] += 1
        for i in has:
            has[i] += V[i] in t
print(f"  {n:,} poems; per 1,000 poems: " + "  ".join(f"{e['char']} {1000 * cnt[e['id']] / n:.2f}" for e in edit))
print("  poems with at least one: " + "  ".join(f"{e['char']} {has[e['id']]:,}" for e in edit))
print(f"  in-line characters together: {sum(cnt[i] for i in INLINE) / n:.2f} per poem of 80; rarest five: "
      + ", ".join(f"{V[i]} {1000 * cnt[i] / n:.2f} per 1,000 poems" for i in sorted(INLINE, key=lambda i: cnt[i])[:5]))

with open(os.path.join(RUN, "place-vs-read.tsv"), "w", encoding="utf8") as f:
    f.write("place_in_vocabulary\tcharacter\tread\tplace_suggests\tlow_90\thigh_90\tP_too_rare\tP_too_common\tP_too_rare_noise_doubled\trole_in_D68\n")
    for i in range(384):
        t = T.get(i)
        f.write(f"{i + 1}\t{show(V[i])}\t{READ[i]}\t" + (f"{t['place']}\t{t['lo']}\t{t['hi']}\t{t['rare']:.3f}\t{t['common']:.3f}\t{t['rare2']:.3f}" if t else "\t\t\t\t\t") + f"\t{why[i]}\n")
json.dump(dict(fit=dict(a=a, b=b, total=TOTAL), edit=edit, inline=[V[i] for i in INLINE]), open(os.path.join(RUN, "design.json"), "w", encoding="utf8"), ensure_ascii=False, indent=1)
assert sha(WPATH) == SHA
print("\nwritten: place-vs-read.tsv, design.json; original weights sha256 unchanged")
