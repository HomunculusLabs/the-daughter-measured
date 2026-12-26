"""D39, exploratory part: questions raised by the main run, logged with guesses in PREREG.md (18:20 entry) before this
file was run. Its output is appended to output.txt; nothing here touches the verdict.

  nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python extra.py 2>/dev/null >> output.txt"""
import gzip
import json
import math
import os
import sys
import time

sys.dont_write_bytecode = True
RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN))
sys.path.insert(0, LANE)
from tools.common import load, poem  # noqa: E402
from daughter import Daughter  # noqa: E402

import torch  # noqa: E402

torch.set_grad_enabled(False)
sys.stdout.reconfigure(line_buffering=True)
T0, F64 = time.time(), torch.float64
m = load(threads=1)
W, V, ID, NV = m.W, m.vocab, m.id, m.c["vocab"]
CONFIG = {"config": m.c, "vocab": V}
AI, NI, WO, TENG, TILDE, STOP = (ID[c] for c in "愛你我疼~。")
SIGNS = [ID[c] for c in "~。，？！\n "]
TWINS = [[ID[c] for c in g] for g in ("~。\n？！", "， ", "裏裡")]
NINE = [i for g in TWINS for i in g]
FIVE = TWINS[0]


def show(i):
    return {"\n": "⏎", " ": "␣"}.get(V[i], V[i])


def hdr(s):
    print("\n" + "-" * 100 + f"\n{s}\n" + "-" * 100)


with gzip.open(os.path.join(RUN, "corpus-intact.txt.gz"), "rt", encoding="utf8") as f:
    X = torch.tensor([m.encode(ln.rstrip("\n").replace("⏎", "\n")) for ln in f])
N, LEN = X.shape[0], X.shape[1] - 1
assert (N, LEN) == (2000, 80) and m.decode(X[7].tolist()) == poem(m, 3900008)
DRAWS = torch.zeros(2000, N, dtype=F64).scatter_add_(1, torch.randint(0, N, (2000, N), generator=torch.Generator().manual_seed(20261224)),
                                                     torch.ones(2000, N, dtype=F64))


class Est:
    def __init__(self, v, b): self.v, self.b = float(v), b
    def __truediv__(self, o): return Est(self.v / o.v, self.b / o.b)
    def ci(self): return self.b[~self.b.isnan()].quantile(torch.tensor([0.025, 0.975], dtype=F64)).tolist()

    def pct(self, d=1):
        lo, hi = self.ci()
        return f"{100 * self.v:.{d}f}% [{100 * lo:.{d}f}, {100 * hi:.{d}f}]"

    def s(self, d=3, sign="+"):
        lo, hi = self.ci()
        return f"{self.v:{sign}.{d}f} [{lo:{sign}.{d}f}, {hi:{sign}.{d}f}]"


def ratio(num, den):
    num, den = num.double(), den.double()
    return Est(num.sum() / den.sum(), (DRAWS @ num) / (DRAWS @ den))


def share(hit, where): return ratio((hit & where).sum(1), where.sum(1))
def mean_at(x, where): return ratio((x * where).sum(1), where.sum(1))


def edited(change):
    w = {k: v.clone() for k, v in W.items()}
    for name, f in change.items():
        w[name] = f(w[name])
    return Daughter(w, CONFIG)


def drop(cols):
    """own vectors of these characters set to zero"""
    def f(t):
        t = t.clone()
        t[:, cols] = 0
        return t
    return f


def merge(t):
    """the characters of a twin group all get the group's average own vector"""
    t = t.clone()
    for g in TWINS:
        t[:, g] = t[:, g].mean(1, keepdim=True)
    return t


OWN = ("input.word", "output.word")
WROTE, READ = X[:, 1:], X[:, :-1]
n_c = torch.bincount(WROTE.reshape(-1), minlength=NV).double()
WORDS9 = [i for i in n_c.argsort(descending=True).tolist() if i not in SIGNS][:9]
MODELS = {"full": m, "table": edited({"descriptors": torch.zeros_like}), "census": edited({"bias": torch.zeros_like}),
          "own": edited({t: torch.zeros_like for t in OWN}),
          "merged": edited({t: merge for t in OWN}), "merged, reading": edited({"input.word": merge}), "merged, writing": edited({"output.word": merge}),
          "nine": edited({t: drop(NINE) for t in OWN}), "others": edited({t: drop([i for i in range(NV) if i not in NINE]) for t in OWN}),
          "words": edited({t: drop(WORDS9) for t in OWN})}
E = {k: torch.zeros(N, LEN, dtype=F64) for k in MODELS}
ANY5 = {k: torch.zeros(N, LEN, dtype=F64) for k in ("full", "table", "census", "own")}      # ln P(any of the five signs)
LOVE = {k: torch.zeros(N, LEN, 3, dtype=F64) for k in ("full", "own")}                      # chance of 愛, 我, 你
for k in range(0, N, 100):
    ids = X[k:k + 100]
    for name, d in MODELS.items():
        lp = d.forward(ids[:, :-1])
        E[name][k:k + 100] = lp.gather(2, ids[:, 1:, None])[..., 0]
        if name in ANY5:
            ANY5[name][k:k + 100] = lp[..., FIVE].logsumexp(-1)
        if name in LOVE:
            LOVE[name][k:k + 100] = lp[..., [AI, WO, NI]].exp()


def label(h):
    v, i = h.max(-1)
    return torch.where(v <= 0, torch.full_like(i, 3), i)


KIND = ("dictionary", "census", "self", "nobody")
hurt = {k: E["full"] - E[k] for k in MODELS}
LAB = label(torch.stack([hurt["table"], hurt["census"], hurt["own"]], -1))
SELF = LAB == 2
ALL = torch.ones(N, LEN, dtype=torch.bool)
at = torch.arange(LEN + 1)
PLACE = at[1:] - torch.where(X == TILDE, at, torch.full_like(at, -1)).cummax(1).values[:, :-1]
sign = torch.isin(WROTE, torch.tensor(SIGNS))
print("\n" + "=" * 100 + "\nEXPLORATORY (logged in PREREG.md at 18:20, after the verdict; no weight in it)\n" + "=" * 100)
print("mix once more, separate code: " + ", ".join(f"{n} {100 * float((LAB == k).double().mean()):.1f}%" for k, n in enumerate(KIND)))

# ------------------------------------------------------------------------------------------------
hdr("E1. SIGNS AGAINST WORDS (signs: ~ 。 ， ？ ！ ⏎ ␣)")
print(f"signs are {share(sign, ALL).pct()} of the text and hold {ratio((SELF & sign).sum(1), SELF.sum(1)).pct()} of the self-voice")
print(f"self-share among signs {share(SELF, sign).pct()}, among words {share(SELF, ~sign).pct()}")
three = torch.isin(WROTE, torch.tensor([TILDE, ID["\n"], ID[" "]]))
print(f"~ ⏎ ␣ alone are {share(three, ALL).pct()} of the text and hold {ratio((SELF & three).sum(1), SELF.sum(1)).pct()} of the self-voice")
after = torch.isin(READ, torch.tensor(SIGNS))
print(f"a sign right after a sign: {share(sign & after, ALL).pct()} of the text, {ratio((SELF & sign & after).sum(1), SELF.sum(1)).pct()} of the self-voice")
print("mix over signs: " + ", ".join(f"{n} {share(LAB == k, sign).pct()}" for k, n in enumerate(KIND)))
print("mix over words: " + ", ".join(f"{n} {share(LAB == k, ~sign).pct()}" for k, n in enumerate(KIND)))
s_w = torch.bincount(WROTE[SELF & ~sign], minlength=NV).double()
top = s_w.argsort(descending=True)[:15].tolist()
print("words that hold most of the words' self-voice: " + ", ".join(f"{show(i)} {100 * float(s_w[i] / s_w.sum()):.1f}% (self at {100 * float(s_w[i] / n_c[i]):.1f}% of {int(n_c[i])})" for i in top))
pairs = torch.bincount((READ * NV + WROTE)[SELF & ~sign], minlength=NV * NV).double()
allp = torch.bincount((READ * NV + WROTE).reshape(-1), minlength=NV * NV).double()
print("pairs that hold most of it: " + ", ".join(f"{show(i // NV)}{show(i % NV)} {100 * float(pairs[i] / pairs.sum()):.1f}% ({int(pairs[i])} of {int(allp[i])})" for i in pairs.argsort(descending=True)[:12].tolist()))

# ------------------------------------------------------------------------------------------------
hdr("E2. WHERE THE TABLE CANNOT TELL TWO CHARACTERS APART")
D = W["descriptors"]
near = (D[:, :, None] - D[:, None]).abs().amax(0)
same = [(i, j) for i in range(NV) for j in range(i) if float(near[i, j]) < 1e-6]
print(f"characters whose whole table entry equals another's: {' '.join(show(i) for i in sorted({i for p in same for i in p}))} ({len({i for p in same for i in p})} of {NV}); "
      f"groups {' / '.join(' '.join(show(i) for i in g) for g in TWINS)}; the nine are {share(torch.isin(WROTE, torch.tensor(NINE)), ALL).pct()} of the text")
print(f"her nine most common words: {' '.join(show(i) for i in WORDS9)}, {share(torch.isin(WROTE, torch.tensor(WORDS9)), ALL).pct()} of the text")
print("average hurt over everything:")
for k, name in (("own", "all own vectors gone"), ("merged", "the groups averaged (she cannot tell twins apart)"), ("nine", "own vectors gone from the nine only"),
                ("others", "own vectors gone from the other 375 only"), ("words", "own vectors gone from her nine most common words only")):
    print(f"   {name:56s} {mean_at(hurt[k], ALL).s()}   {(mean_at(hurt[k], ALL) / mean_at(hurt['own'], ALL)).pct()} of all own vectors")
print("average hurt at single characters:      all own vectors gone        groups averaged            share of it    averaged, reading side     averaged, writing side")
for c in "~\n ？。，！":
    w = WROTE == ID[c]
    a, b = mean_at(hurt["own"], w), mean_at(hurt["merged"], w)
    print(f"   {show(ID[c])} ({int(w.sum()):6,d})                        {a.s():26s} {b.s():26s} {100 * b.v / a.v:5.1f}%         "
          f"{mean_at(hurt['merged, reading'], w).s():26s} {mean_at(hurt['merged, writing'], w).s()}")
for c in "裏裡":
    w = WROTE == ID[c]
    print(f"   {c}: written {int(w.sum())} times; " + ", ".join(f"{n} {100 * float((LAB[w] == k).double().mean()):.1f}%" for k, n in enumerate(KIND))
          + f"; hurt without her own vectors {float(hurt['own'][w].mean()):+.3f}, with the groups averaged {float(hurt['merged'][w].mean()):+.3f}; training count {int(round(float((W['bias'][0, ID[c]] - W['bias'][0].min()).exp()))) - 1}")

# ------------------------------------------------------------------------------------------------
hdr("E3. STOP, OR WHICH STOP? (~ 。 ⏎ ？ ！: ln P = ln P(any of the five) + ln P(this one, given one of the five))")
for c in "~\n？。":
    w = WROTE == ID[c]
    line = []
    for k, n in (("table", "table"), ("census", "census"), ("own", "own vectors")):
        a = ANY5["full"] - ANY5[k]
        b = hurt[k] - a
        line.append(f"no {n}: a stop {float(a[w].mean()):+.2f}, which one {float(b[w].mean()):+.2f}")
    a, b = float((ANY5["full"] - ANY5["own"])[w].mean()), float(hurt["own"][w].mean())
    print(f"   {show(ID[c])}  " + "; ".join(line) + f"; share of the own-vector hurt in 'which one' {100 * (b - a) / b:.0f}%")

# ------------------------------------------------------------------------------------------------
hdr("E4. BEYOND THE TWINS: is a word more often self-voice when the table holds a near-double of it?")


def ranks(x):
    _, inv, cnt = torch.unique(x, return_inverse=True, return_counts=True)
    return (cnt.cumsum(0) - (cnt - 1) / 2)[inv]


def spearman(a, b):
    a, b = ranks(a), ranks(b)
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / a.norm() / b.norm())


U = (D / D.norm(dim=0)).T
C = (U @ U.T).fill_diagonal_(-1)
use = [i for i in range(NV) if n_c[i] >= 100 and i not in NINE and i not in SIGNS]
s_all = torch.bincount(WROTE[SELF], minlength=NV).double()
rate, close, cnt = torch.stack([s_all[i] / n_c[i] for i in use]), torch.stack([C[i].max() for i in use]), (W["bias"][0] - W["bias"][0].min()).exp()[use]
g = torch.Generator().manual_seed(39)
null = torch.tensor([abs(spearman(rate, close[torch.randperm(len(use), generator=g)])) for _ in range(2000)])
r = spearman(rate, close)
print(f"{len(use)} words written at least 100 times: rank correlation of self-share with closeness of the nearest other character {r:+.3f} (p {(1 + int((null >= abs(r)).sum())) / 2001:.4f}, 2,000 shuffles)")
print(f"   of self-share with training count {spearman(rate, cnt):+.3f}")

# ------------------------------------------------------------------------------------------------
hdr("E5. FIRST CHARACTERS, WORDS ONLY")
P1, LATER = (PLACE == 1) & ~sign, (PLACE >= 6) & ~sign
for name, w in (("first character", P1), ("characters 2-5", (PLACE >= 2) & (PLACE <= 5) & ~sign), ("6 and later", LATER)):
    print(f"   {name:16s} {int(w.sum()):7,d}   " + ", ".join(f"{n} {share(LAB == k, w).pct()}" for k, n in enumerate(KIND)))
print(f"   ratio of the self-shares, first over 6 and later: {(share(SELF, P1) / share(SELF, LATER)).s(2, '')}")
n1, n6 = (torch.bincount(WROTE[w], minlength=NV).double() for w in (P1, LATER))
ok = (n6 >= 20) & (n1 > 0)
print(f"   against the same words, in the same proportions, at places 6 and later (covers {100 * float(n1[ok].sum() / n1.sum()):.1f}%):")
for k, n in enumerate(KIND[:3]):
    a, b = (torch.bincount(WROTE[w & (LAB == k)], minlength=NV).double() for w in (P1, LATER))
    print(f"      {n:10s} {100 * float(a[ok].sum() / n1[ok].sum()):.1f}% on the first character, {100 * float((n1 * b / n6.clamp_min(1))[ok].sum() / n1[ok].sum()):.1f}% later")
s1, s6 = (torch.bincount(WROTE[w & SELF], minlength=NV).double() for w in (P1, LATER))
top = s1.argsort(descending=True)[:10].tolist()
print(f"   ten openers hold {100 * float(s1[top].sum() / s1.sum()):.1f}% of the self-voice there: " + ", ".join(
    f"{show(i)} (self at {100 * float(s1[i] / n1[i]):.0f}% of {int(n1[i])}, later {100 * float(s6[i] / n6[i].clamp_min(1)):.0f}% of {int(n6[i])})" for i in top))
few = [i for i in range(NV) if n1[i] >= 20 and s1[i] / n1[i] >= 0.5]
print(f"   openers used at least 20 times that are self-voice at least half of the time: {' '.join(show(i) for i in sorted(few, key=lambda i: -float(s1[i] / n1[i])))}")
rest = ~torch.isin(WROTE, torch.tensor(top))
print(f"   without these ten: first character {share(SELF, P1 & rest).pct()}, 6 and later {share(SELF, LATER & rest).pct()}")

# ------------------------------------------------------------------------------------------------
hdr("E6. 疼 (D26's saved poems, read only)")
with gzip.open(os.path.join(LANE, "runs", "20261224-wave4-D26", "corpus.jsonl.gz"), "rt", encoding="utf8") as f:
    old = [json.loads(ln) for ln in f]
assert len(old) == 20000 and old[4321] == poem(m, 26004322)
Y = torch.tensor([m.encode(t) for t in old if "疼" in t[1:]])
F = {k: torch.cat([MODELS[k].forward(Y[j:j + 100, :-1]).gather(2, Y[j:j + 100, 1:, None])[..., 0] for j in range(0, len(Y), 100)]) for k in ("full", "table", "census", "own")}
h = torch.stack([F["full"] - F[k] for k in ("table", "census", "own")], -1)
lab = label(h)
for name, w in (("疼 itself", Y[:, 1:] == TENG), ("你 right after 疼", (Y[:, :-1] == TENG) & (Y[:, 1:] == NI)), ("愛 in the same poems", Y[:, 1:] == AI), ("你 right after 愛, same poems", (Y[:, :-1] == AI) & (Y[:, 1:] == NI))):
    print(f"   {name:30s} {int(w.sum()):4d}   " + ", ".join(f"{n} {100 * float((lab[w] == k).double().mean()):.1f}%" for k, n in enumerate(KIND))
          + "; hurt " + ", ".join(f"no {n} {float(h[w][:, j].mean()):+.2f}" for j, n in enumerate(("table", "census", "own vectors"))))

# ------------------------------------------------------------------------------------------------
hdr("E7. HER OWN VECTORS AS A BRAKE (average chance over all steps, same text)")
for j, c in enumerate("愛我你"):
    a, b = mean_at(LOVE["full"][..., j], ALL), mean_at(LOVE["own"][..., j], ALL)
    print(f"   {c}: with everything {a.pct(2)}, without her own vectors {b.pct(2)}, {(b / a).s(2, '')} times as much")
print(f"\nexploratory part: {time.time() - T0:.0f} s")
