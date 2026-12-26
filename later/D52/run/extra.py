"""D52, exploratory part (run 20261225-wave7-D52), planned in PREREG.md after the main verdict and appended to output.txt.
Uses analyze.py's arithmetic (gates there); reads the stored poems of earlier runs, writes nothing but its printout."""
import gzip
import json
import os
import re
import sys
import time
import warnings

sys.dont_write_bytecode = True
warnings.filterwarnings("ignore")
RUN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, RUN)
import analyze as A  # noqa: E402  (importing runs nothing but its definitions)
import torch  # noqa: E402

torch.set_grad_enabled(False)
T0 = time.time()
F64, ID, V, OK_W = torch.float64, A.ID, A.V, A.WORDS
CAT, LUCK, STAR, LEN, TEMP = A.CAT, A.LUCK, A.STAR, A.LEN, A.TEMP
RUNS = os.path.join(A.LANE, "runs", "")
ids = torch.tensor([[ID[c] for c in ln.rstrip("\n").replace("⏎", "\n")] for ln in gzip.open(os.path.join(RUN, "corpus.txt.gz"), "rt", encoding="utf8")])
N, n = len(ids), len(ids) * LEN
prev = ids[:, :-1].flatten()
q, med, show = A.q, A.med, A.show


def ci(per_poem_num, per_poem_den, w):
    a = (w @ per_poem_num) / (w @ per_poem_den)
    return q(a, 0.025, 0.975)


A.hdr("EXPLORATORY — extra.py, planned after the verdict (PREREG.md, Deviations); no effect on the verdict")
# ---------- the trace once more, 貓 only, with single rows out
rows1 = {"as it is": A.card(CAT), "row 88 at 0": A.card(CAT), "row 89 at 0": A.card(CAT), "rows 88 and 89 at 0": A.card(CAT, "norows"), "card at 0": A.card(CAT, "nocard")}
rows1["row 88 at 0"][88] = 0
rows1["row 89 at 0"][89] = 0
labs = list(rows1) + ["own vector at 0", "census neutral"]
US = torch.stack([A.out_vec(CAT, d) for d in rows1.values()] + [A.out_vec(CAT, own=False), A.out_vec(CAT)], 1)
BS = torch.tensor([float(A.BIAS[CAT])] * (len(rows1) + 1) + [0.0], dtype=F64)
WI = torch.tensor(OK_W)
Vv, Ss, KinS, Rk, off = [], [], [], [], []
for b in range(0, N, 100):
    i_ = ids[b:b + 100, :-1]
    x, ps, _ = A.read(A.EMB[i_])
    logits = x @ A.UNE.T + A.W["bias"][:LEN]
    ev, cop, At, Bt = A.odds(x, ps, i_)
    free = ev + cop
    free[..., STAR] = 0
    S = free.pow(1 / TEMP).sum(-1)
    e0 = ev[..., CAT]
    e = (x @ US + BS).exp()
    Vv.append(e / ((At - e0)[..., None] + e))
    Ss.append(e.pow(1 / TEMP) / ((S - e0.pow(1 / TEMP))[..., None] + e.pow(1 / TEMP)))
    v = ev / At[..., None]
    KinS.append(torch.stack([v[..., A.KIN[r]].sum(-1) for r in (88, 89)], -1))
    nb = logits - A.W["bias"][:LEN]                                       # the census off every word
    Rk.append(torch.stack([1 + (nb[..., WI] > nb[..., c:c + 1]).sum(-1) for c in (CAT, LUCK)], -1))
    off.append(~(i_ == CAT).cummax(1).values)
Vv, Ss, KinS, Rk, off = (torch.cat(y).flatten(0, 1) for y in (Vv, Ss, KinS, Rk, off))
WB = torch.zeros(2000, N, dtype=F64).scatter_add_(1, torch.randint(N, (2000, N), generator=A.gen(21)), torch.ones(2000, N, dtype=F64))
by = lambda y: y.reshape(N, LEN, -1).sum(1)  # noqa: E731
de = torch.isin(prev, torch.tensor([ID["的"]]))
slot = {"after 的": de}
for j, name in enumerate(("living slots", "house slots")):
    slot[name] = KinS[:, j] >= torch.quantile(KinS[:, j], 0.9)

print("\nE2. WHAT HOLDS THE CAT BACK? Expected 貓 per poem (T 0.85, texts unchanged)")
base = float(Ss[off, 0].sum()) / N
for k in (0, 5, 3, 4, 6):
    r = float(Ss[off, k].sum()) / N
    print(f"   {labs[k]:22s} {r:.3e}  = 1 in {1 / r:>8,.0f}   x{r / base:.2f}")

print("\nE5. WHICH OF ITS TWO ROWS? Lift of 貓 (odds before the pointer)")
for k in range(5):
    row = []
    for name, m_ in slot.items():
        y, a, c = Vv[:, k:k + 1], (m_ & off).double()[:, None], (~m_ & off).double()[:, None]
        s = [by(y * a), by(a), by(y * c), by(c)]
        e = float((s[0].sum() / s[1].sum()) / (s[2].sum() / s[3].sum()))
        bs = ((WB @ s[0]) / (WB @ s[1])) / ((WB @ s[2]) / (WB @ s[3]))
        lo, hi = q(bs[:, 0], 0.025, 0.975)
        row.append(f"{name} {e:.2f} [{lo:.2f}, {hi:.2f}]")
    print(f"   {labs[k]:22s} " + "   ".join(row))

print("\nE3. WHERE DO THE TICKETS LIE? Share of 貓's summed chance, share of the steps, by the character just read")
c = Ss[:, 0] * off
tot = float(c.sum())
sg = torch.isin(prev, torch.tensor([ID[x_] for x_ in "~。，？！\n "]))
rest = off & ~de & ~sg
for name, m_ in (("的", de), ("a sign (~ 。 ， ⏎ ␣ ？ ！)", sg), ("any other word", rest)):
    m_ = m_ & off
    lo, hi = ci(by((c * m_)[:, None])[:, 0], by(c[:, None])[:, 0], WB)
    print(f"   {name:28s} {float(c[m_].sum()) / tot:.3f} [{lo:.3f}, {hi:.3f}]   of steps {float(m_.double().sum() / off.double().sum()):.4f}")
s_prev = torch.zeros(384, dtype=F64).index_add_(0, prev, c)
print("   most of the chance, single characters: " + ", ".join(f"{show(V[i])} {float(s_prev[i]) / tot:.3f}" for i in s_prev.argsort(descending=True)[:12].tolist()))

print("\nE6. WITH THE CENSUS TAKEN OFF EVERY WORD: rank among the 376 words (1 = the word her context wants most)")
for lab, k in (("貓", 0), ("幸", 1)):
    r = Rk[:, k].double()
    print(f"   {lab}: after 的 mean {float(r[de].mean()):.1f}, median {float(r[de].median()):.0f}, best {int(r[de].min())}; elsewhere mean {float(r[~de].mean()):.1f}, median {float(r[~de].median()):.0f}; "
          f"in the first 20 at {float((r[de] <= 20).double().mean()):.4f} of steps after 的 and {float((r[~de] <= 20).double().mean()):.4f} elsewhere")

print("\nE7. words on their own: share of the 4,000 trace poems that contain 花 "
      f"{float((ids[:, 1:] == ID['花']).any(1).double().mean()):.3f}, 貓 expected {base:.5f}")

# ---------- E4
rd = lambda p: (gzip.open(RUNS + p, "rt", encoding="utf8") if p.endswith(".gz") else open(RUNS + p, encoding="utf8")).read()  # noqa: E731
li = lambda p: [x_ for x_ in rd(p).split("\n") if x_]  # noqa: E731


def jl(p):
    return [(v_ if isinstance(v_, str) else v_["text"]) for v_ in map(json.loads, li(p))]


D23 = json.loads(rd("20261224-wave3-D23/poems.json.gz"))
sets = [("D08", jl("20261224-wave2-D08/corpus.jsonl") + jl("20261224-wave2-D08/corpus-fresh.jsonl.gz")), ("D19", li("20261224-wave3-D19/corpus-BASE.txt.gz")),
        ("D26", jl("20261224-wave4-D26/corpus.jsonl.gz")), ("D27", li("20261224-wave4-D27/corpus-on.txt.gz") + li("20261224-wave4-D27/corpus-new-on.txt.gz")),
        ("D30", li("20261224-wave4-D30/corpus-on.txt.gz") + li("20261224-wave4-D30/corpus-new.txt.gz")), ("D32", li("20261224-wave4-D32/poems-intact.txt.gz") + li("20261224-wave4-D32/fresh-intact.txt.gz")),
        ("D34", li("20261224-wave4-D34/corpus-ON.txt.gz")), ("D35", json.loads(rd("20261224-wave4-D35/poems2-on-0.json.gz"))["texts"]), ("D37", li("20261224-wave4-D37/corpus-intact.txt.gz")),
        ("D39", li("20261224-wave5-D39/corpus-intact.txt.gz") + li("20261224-wave5-D39/corpus-fresh.txt.gz")), ("D40", jl("20261224-wave5-D40/corpus.jsonl.gz")),
        ("D41", jl("20261224-wave5-D41/corpus.jsonl.gz")), ("D42", jl("20261224-wave5-D42/poems-on.jsonl.gz") + jl("20261224-wave5-D42/poems-fresh-on.jsonl.gz")),
        ("D45", li("20261224-wave6-D45/corpus.txt.gz") + li("20261224-wave6-D45/corpus-fresh.txt.gz")),
        ("D23", [x_[0] for x_ in D23["bare"]] + [x_[0] for x_ in D23["extra"]] + json.loads(rd("20261224-wave3-D23/poems2.json.gz"))["bare"]),
        ("D33", [x_[0] for k, v_ in json.loads(rd("20261224-wave4-D33/poems.json.gz")).items() if k.startswith("ON ") for x_ in v_]),
        ("D47", jl("20261224-wave6-D47/poems-fresh-on.jsonl.gz"))]
seen, cats = set(), []
for name, ps_ in sets:
    for p in ps_:
        p = p.replace("⏎", "\n").replace("␣", " ")
        if p not in seen:
            seen.add(p)
            if "貓" in p:
                cats.append((name, p))
print(f"\nE4. THE REAL WINNERS: {len(cats)} stored default-setting poems with a 貓 among {len(seen):,} different ones (D28's set, which has none, left out)")
win, after_de, lines_ = [], 0, []
for name, p in cats:
    r = torch.tensor([ID[x_] for x_ in p])
    t = p.index("貓") - 1
    x, ps_, _ = A.read(A.EMB[r[:t + 1]][None])
    ev, cop, At, Bt = A.odds(x, ps_, r[None, :t + 1])
    free = (ev + cop)[0, -1]
    free[STAR] = 0
    ch = float(free[CAT].pow(1 / TEMP) / free.pow(1 / TEMP).sum())
    rank = 1 + int(((ev + cop)[0, -1] > (ev + cop)[0, -1, CAT]).sum())
    win.append(ch)
    after_de += p[t] == "的"
    lines_.append((ch, rank, name, show(p[max(0, t - 9):t + 1]) + "[貓]" + show(p[t + 2:t + 8])))
win = torch.tensor(win, dtype=F64).log()
lc, w = c[off].log(), c[off] / c[off].sum()
flat_m, flat_sd = float(lc.mean()), float(lc.std())
tick_m = float((w * lc).sum())
tick_sd = float((w * (lc - tick_m).pow(2)).sum().sqrt())
k = len(win)
print(f"   mean ln chance at the winning step {float(win.mean()):.3f} (typical chance {float(win.mean().exp()):.2e}); if every step were equal {flat_m:.3f} ({float(torch.tensor(flat_m).exp()):.2e}), "
      f"z {(float(win.mean()) - flat_m) / (flat_sd / k ** 0.5):+.2f}; if drawn by chance {tick_m:.3f} ({float(torch.tensor(tick_m).exp()):.2e}), z {(float(win.mean()) - tick_m) / (tick_sd / k ** 0.5):+.2f}")
sh_t, sh_s = float(c[de].sum()) / tot, float((de & off).double().sum() / off.double().sum())
tail = lambda p_: sum(__import__("math").comb(k, j) * p_ ** j * (1 - p_) ** (k - j) for j in range(after_de, k + 1))  # noqa: E731
print(f"   right after 的: {after_de} of {k} = {after_de / k:.3f}; the trace gives 的 {sh_t:.3f} of the chance and {sh_s:.3f} of the steps; chance of {after_de} or more: {tail(sh_t):.3f} by chance shares, "
      f"{tail(sh_s):.1e} if every step were equal")
top1 = float(lc.sort().values[int(0.99 * len(lc))])
print(f"   winners in the trace's top 1% of steps: {int((win >= top1).sum())} of {k}; its ranks there {min(x_[1] for x_ in lines_)} to {max(x_[1] for x_ in lines_)}, middle {sorted(x_[1] for x_ in lines_)[k // 2]}")
for ch, rank, name, s in sorted(lines_, reverse=True)[:8] + sorted(lines_)[:4]:
    print(f"     {ch:.1e}  rank {rank}  {name}  {s}")

# ---------- E1
print("\nE1. READING CONTROL: 200 random two-tag cards on 貓 (input side), 300 slots of C4")
g = A.gen(5)
slots = []
for b_ in range(300):
    cand = [t for t in range(8, 69) if int(ids[b_, t]) in set(OK_W)]
    slots.append((b_, cand[int(torch.randint(len(cand), (1,), generator=g))]))
g = A.gen(4)
pairs = [(a, b_) for a in range(96) for b_ in range(a + 1, 96) if not {a, b_} & {88, 89}]
pairs = [pairs[i] for i in torch.randperm(len(pairs), generator=g)[:200].tolist()]   # the cards of C3(b)
Dk = A.D[:, CAT].repeat(200, 1)
Dk[:, [88, 89]] = A.OFF[[88, 89]]
for i, (a, b_) in enumerate(pairs):
    Dk[i, a], Dk[i, b_] = A.OFF[a] + 2 ** 0.5, A.OFF[b_] + 2 ** 0.5
one88, one89 = A.card(CAT), A.card(CAT)
one88[88], one89[89] = 0, 0
E = torch.cat([A.EMB, torch.stack([A.in_vec(CAT, d) for d in Dk] + [A.in_vec(CAT, one88), A.in_vec(CAT, one89)])])
cid = torch.cat([torch.arange(384), torch.full((202,), CAT)])
gh = torch.tensor([CAT, LUCK] + list(range(384, 586)))
comp = [i for i in OK_W if i not in (CAT, LUCK)]
ent = lambda p: torch.special.entr(p).sum(-1) / 0.6931471805599453  # noqa: E731
JS = torch.zeros(len(gh), 384, dtype=F64)
for b_, t in slots:
    pre = ids[b_, :t]
    _, _, kept = A.read(A.EMB[pre][None], keep=True)
    p, _ = A.one_more(E, cid, pre, kept)
    h = ent(p)
    JS += torch.stack([ent((p[i] + p[:384]) / 2) - (h[i] + h[:384]) / 2 for i in gh.tolist()]) / len(slots)


def auc(d, rows_):
    car = [i for i in comp if set(rows_) & set(A.TAGS[i])]
    oth = [i for i in comp if i not in set(car)]
    a, b_ = d[:, car][:, :, None], d[:, oth][:, None, :]
    return ((a < b_).double() + 0.5 * (a == b_).double()).mean((1, 2))


for lab, rows_ in (("rows 88 and 89", [88, 89]), ("row 88, living", [88]), ("row 89, house", [89])):
    a = auc(JS, rows_)
    rnd = a[2:202]
    print(f"   against the carriers of {lab:16s} its own card {float(a[0]):.3f}; random cards {q(rnd, 0.05)[0]:.3f} / {q(rnd, 0.5)[0]:.3f} / {q(rnd, 0.95)[0]:.3f} (5%, middle, 95%); own beats "
          f"{float((rnd < a[0]).double().mean()):.3f} of them; 幸 as it is {float(a[1]):.3f}; 貓 with row 88 at 0 {float(a[202]):.3f}, with row 89 at 0 {float(a[203]):.3f}")
    if rows_ == [88, 89]:
        o = rnd.argsort(descending=True)[:5].tolist()
        print("      best random cards: " + ", ".join(f"rows {pairs[i][0]}+{pairs[i][1]} {float(rnd[i]):.3f}" for i in o))
print(f"\nextra.py: weights file sha256 unchanged: {A.file_sha() == A.SHA}; runtime {time.time() - T0:.0f} s")
