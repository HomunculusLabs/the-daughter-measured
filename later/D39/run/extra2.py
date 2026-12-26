"""D39, second exploratory round: names at stanza openings on fresh poems, and the brake. Logged with rules and guesses in
PREREG.md (second 18:20 entry) before this file was run. Its output is appended to output.txt; no weight in the verdict.

  nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python extra2.py 2>/dev/null >> output.txt"""
import gzip
import os
import sys
import time

sys.dont_write_bytecode = True
RUN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(RUN)))
from tools.common import load, poem  # noqa: E402
from daughter import Daughter, rms_norm  # noqa: E402

import torch  # noqa: E402

torch.set_grad_enabled(False)
sys.stdout.reconfigure(line_buffering=True)
T0, F64, LEN = time.time(), torch.float64, 80
m = load(threads=1)
W, V, ID, NV, WIDTH = m.W, m.vocab, m.id, m.c["vocab"], m.c["width"]
CONFIG = {"config": m.c, "vocab": V}
TILDE = ID["~"]
SIGNS = [ID[c] for c in "~。，？！\n "]
TWINS = [[ID[c] for c in g] for g in ("~。\n？！", "， ", "裏裡")]
NAMES = [ID[c] for c in "聲影梨枝衣紙歌答返月暖樂等盈聽玉點"]
TEN = [ID[c] for c in "知歲風答衣盈返明暖聞"]
SEEDS = list(range(3902001, 3908001))
KIND = ("dictionary", "census", "self", "nobody")
OWN = ("input.word", "output.word")


def show(i):
    return {"\n": "⏎", " ": "␣"}.get(V[i], V[i])


def edited(change):
    w = {k: v.clone() for k, v in W.items()}
    for name, f in change.items():
        w[name] = f(w[name])
    return Daughter(w, CONFIG)


def merge(t):
    t = t.clone()
    for g in TWINS:
        t[:, g] = t[:, g].mean(1, keepdim=True)
    return t


def write(seeds):
    """the text of m.generate("~", 80, 0.85, seed) for each seed, one character at a time with a key/value cache"""
    B, gens, half = len(seeds), [torch.Generator().manual_seed(s) for s in seeds], WIDTH // 2
    ids = torch.full((B, LEN + 1), TILDE)
    K, U, before = {}, {}, {}

    def score(name, index, h, t):
        if t == 0:
            K[name], before[name] = torch.zeros(B, LEN, WIDTH, dtype=F64), torch.zeros(B, half, dtype=F64)
        k = h @ W[name + ".k"].T
        K[name][:, t, :half], K[name][:, t, half:] = before[name], k[:, half:]
        before[name] = k[:, :half]
        return (K[name][:, :t + 1] @ (h @ W[name + ".q"].T)[:, :, None])[..., 0] / WIDTH ** 0.5 + W[f"position.{index}"][t, :t + 1]

    for t in range(LEN):
        x = m.embed[ids[:, t]]
        for l in range(2):
            h, add = rms_norm(x), 0
            for i in range(2):
                n = f"layers.{l}.heads.{i}"
                a = score(n, i, h, t).softmax(-1)
                if t == 0:
                    U[n] = torch.zeros(B, LEN, WIDTH, dtype=F64)
                U[n][:, t] = h @ W[n + ".v"].T
                add = add + (a[:, None] @ U[n][:, :t + 1])[:, 0] @ W[n + ".o"].T
            x = x + add
            x = x + (rms_norm(x) @ W[f"layers.{l}.first"].T).relu() @ W[f"layers.{l}.second"].T
        x = rms_norm(x)
        both = torch.cat([x @ m.unembed.T + W["bias"][t], score("pointer", 2, x, t)], -1).softmax(-1)
        lp = both[:, :NV].clone().scatter_add_(1, ids[:, :t + 1], both[:, NV:]).log()
        lp[:, 1] = -torch.inf
        q = (lp / 0.85).softmax(-1)
        for b in range(B):
            ids[b, t + 1] = torch.multinomial(q[b], 1, generator=gens[b])[0]
    return ids


path = os.path.join(RUN, "corpus-fresh.txt.gz")
if not os.path.exists(path):
    with open(path, "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as f:
        for a in range(0, len(SEEDS), 500):
            for r in write(SEEDS[a:a + 500]).tolist():
                f.write((m.decode(r).replace("\n", "⏎") + "\n").encode("utf8"))


def read(name):
    with gzip.open(os.path.join(RUN, name), "rt", encoding="utf8") as f:
        return torch.tensor([m.encode(ln.rstrip("\n").replace("⏎", "\n")) for ln in f])


X = read("corpus-fresh.txt.gz")
N = len(X)
assert X.shape == (6000, 81)
same = sum(m.decode(X[j].tolist()) == poem(m, SEEDS[j]) for j in range(0, N, 500))
print("\n" + "=" * 100 + "\nEXPLORATORY, SECOND ROUND (logged in PREREG.md, second 18:20 entry; no weight in the verdict)\n" + "=" * 100)
print(f"{N:,} fresh poems, seeds {SEEDS[0]}..{SEEDS[-1]}; {same} of 12 checked against stock generate() are the same")
assert same == 12
MODELS = {"table": edited({"descriptors": torch.zeros_like}), "census": edited({"bias": torch.zeros_like}), "own": edited({t: torch.zeros_like for t in OWN}),
          "merged, reading": edited({"input.word": merge})}
H = {k: torch.zeros(N, LEN, dtype=F64) for k in MODELS}
for a in range(0, N, 100):
    ids = X[a:a + 100]
    base = m.forward(ids[:, :-1]).gather(2, ids[:, 1:, None])[..., 0]
    for k, d in MODELS.items():
        H[k][a:a + 100] = base - d.forward(ids[:, :-1]).gather(2, ids[:, 1:, None])[..., 0]
v, i = torch.stack([H["table"], H["census"], H["own"]], -1).max(-1)
LAB = torch.where(v <= 0, torch.full_like(i, 3), i)
SELF, WROTE = LAB == 2, X[:, 1:]
at = torch.arange(LEN + 1)
PLACE = at[1:] - torch.where(X == TILDE, at, torch.full_like(at, -1)).cummax(1).values[:, :-1]
word = ~torch.isin(WROTE, torch.tensor(SIGNS))
P1, LATER = (PLACE == 1) & word, (PLACE >= 6) & word
print("mix on the fresh poems: " + ", ".join(f"{n} {100 * float((LAB == k).double().mean()):.1f}%" for k, n in enumerate(KIND)))
sh = lambda w: 100 * float(SELF[w].double().mean())  # noqa: E731
print(f"self-share on the first character {sh(PLACE == 1):.1f}%, 6 and later {sh(PLACE >= 6):.1f}%; words only {sh(P1):.1f}% and {sh(LATER):.1f}%, ratio {sh(P1) / sh(LATER):.2f}")

print("\n" + "-" * 100 + "\nE8. NAMES AT STANZA OPENINGS\n" + "-" * 100)
n1, n6 = (torch.bincount(WROTE[w], minlength=NV).double() for w in (P1, LATER))
s1, s6 = (torch.bincount(WROTE[w & SELF], minlength=NV).double() for w in (P1, LATER))
op = [c for c in range(NV) if n1[c] >= 20]
rate, late = s1 / n1.clamp_min(1), s6 / n6.clamp_min(1)
cnt = (W["bias"][0] - W["bias"][0].min()).exp()
nm = torch.tensor([c in NAMES for c in op])
r = rate[op]
diff = float(r[nm].mean() - r[~nm].mean())
rank = cnt[op].argsort().argsort()
group = rank * 3 // len(op)
g = torch.Generator().manual_seed(39)
null = []
for _ in range(10000):
    lab = nm.clone()
    for q in range(3):
        idx = (group == q).nonzero()[:, 0]
        lab[idx] = nm[idx[torch.randperm(len(idx), generator=g)]]
    null.append(float(r[lab].mean() - r[~lab].mean()))
null = torch.tensor(null)
exp_ = float(null.mean())
p = (1 + int(((null - exp_).abs() >= abs(diff - exp_)).sum())) / 10001
print(f"{len(op)} words open at least 20 stanzas, {int(nm.sum())} of them are names (missing: {' '.join(show(c) for c in NAMES if c not in op) or 'none'})")
print(f"mean self-share on the first character: names {100 * float(r[nm].mean()):.1f}%, other openers {100 * float(r[~nm].mean()):.1f}%, difference {100 * diff:+.1f} points; "
      f"shuffled within count groups {100 * exp_:+.1f} on average, p {p:.4f} -> {'real' if p < 0.05 else 'not clear of chance'}")
print(f"the same words at places 6 and later: names {100 * float(late[op][nm].mean()):.1f}%, other openers {100 * float(late[op][~nm].mean()):.1f}%")
print("names, first character / later (times first, times later): " + ", ".join(
    f"{show(c)} {100 * float(rate[c]):.0f}% / {100 * float(late[c]):.0f}% ({int(n1[c])}, {int(n6[c])})" for c in sorted((c for c in op if c in NAMES), key=lambda c: -float(rate[c]))))
print("other openers at 50% or more: " + ", ".join(f"{show(c)} {100 * float(rate[c]):.0f}% / {100 * float(late[c]):.0f}% ({int(n1[c])}, {int(n6[c])})" for c in sorted(
    (c for c in op if c not in NAMES and rate[c] >= 0.5), key=lambda c: -float(rate[c]))))
top = sorted(op, key=lambda c: -float(rate[c]))[:10]
print(f"the ten openers with the highest self-share: {' '.join(show(c) for c in top)}; {sum(c in NAMES for c in top)} of them names, {10 * int(nm.sum()) / len(op):.1f} expected")
isname, isten = torch.isin(WROTE, torch.tensor(NAMES)), torch.isin(WROTE, torch.tensor(TEN))
print(f"names open {100 * float((P1 & isname).sum() / P1.sum()):.1f}% of the stanzas that open with a word and make up {100 * float((LATER & isname).sum() / LATER.sum()):.1f}% of the words later; "
      f"without 月 {100 * float((P1 & isname & (WROTE != ID['月'])).sum() / P1.sum()):.1f}% and {100 * float((LATER & isname & (WROTE != ID['月'])).sum() / LATER.sum()):.1f}%")
print(f"E8b. the ten openers of E5, pooled: first character {sh(P1 & isten):.1f}% of {int((P1 & isten).sum())}, 6 and later {sh(LATER & isten):.1f}% of {int((LATER & isten).sum())}; "
      f"all other words {sh(P1 & ~isten):.1f}% and {sh(LATER & ~isten):.1f}%")
texts = [m.decode(x) for x in X.tolist()]
zhi = [t[k + 1:k + 3] for t in texts for k in range(LEN - 1) if t[k] == "~" and t[k + 1] == "知"]
print(f"知 opens {len(zhi)} stanzas, {sum(z == '知音' for z in zhi)} of them with 知音")
print("E8c. average hurt on the first character, all own vectors gone / twin groups averaged on the reading side only:")
rare = torch.isin(WROTE, torch.tensor([c for c in op if c in NAMES and rate[c] >= 0.5] or [0]))
for name, w in (("the ten openers of E5", P1 & isten), ("names", P1 & isname), ("names at 50% or more", P1 & rare), ("all words", P1), ("self-voice words", P1 & SELF)):
    a, b = float(H["own"][w].mean()), float(H["merged, reading"][w].mean())
    print(f"   {name:24s} {int(w.sum()):6,d}   {a:+.3f} / {b:+.3f}   {100 * b / a:.0f}%")

print("\n" + "-" * 100 + "\nE9. IS THE BRAKE SPECIAL TO 愛 AND 我? (average chance without her own vectors over the chance with them, poems of the main run)\n" + "-" * 100)
Y = read("corpus-intact.txt.gz")
full, none = torch.zeros(NV, dtype=F64), torch.zeros(NV, dtype=F64)
for a in range(0, len(Y), 100):
    full += m.forward(Y[a:a + 100, :-1]).exp().sum((0, 1))
    none += MODELS["own"].forward(Y[a:a + 100, :-1]).exp().sum((0, 1))
full, none = full / (len(Y) * LEN), none / (len(Y) * LEN)
common = torch.bincount(Y[:, 1:].reshape(-1), minlength=NV).argsort(descending=True)[:20].tolist()
print("her 20 most common characters, highest first: " + ", ".join(f"{show(c)} {float(none[c] / full[c]):.2f}" for c in sorted(common, key=lambda c: -float(none[c] / full[c]))))
print(f"all signs together {100 * float(full[SIGNS].sum()):.1f}% -> {100 * float(none[SIGNS].sum()):.1f}%, all words {100 * float(1 - full[SIGNS].sum() - full[1]):.1f}% -> {100 * float(1 - none[SIGNS].sum() - none[1]):.1f}%")
print(f"\nsecond round: {time.time() - T0:.0f} s")
