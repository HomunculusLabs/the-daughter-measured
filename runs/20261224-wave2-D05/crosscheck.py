"""Independent recount of D05's main numbers. Shares no function with analyze.py.

  ~/Projects/daughter-eim1/.venv/bin/python crosscheck.py 2>/dev/null | tee crosscheck.txt

Stock model code and plain Python counting on the texts. The final state is read out of the
stock forward() by recording what its last rms_norm returns; the pointer is switched off by
subtracting the copied part and renormalising. Each result must stand in output.txt as printed.
"""
import bisect
import os
import sys

sys.dont_write_bytecode = True
RUN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(RUN)))
from tools.common import load, poem  # noqa: E402

import torch  # noqa: E402
import daughter  # noqa: E402

torch.set_grad_enabled(False)
m = load(threads=1)
output = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()
bad = 0


def expect(text):
    global bad
    bad += text not in output
    print(("ok       " if text in output else "MISSING  ") + text)


def auc(scores, labels):
    """Every ending against every non-ending, ties half."""
    neg = sorted(round(s, 9) for s, l in zip(scores, labels) if not l)
    pos = [round(s, 9) for s, l in zip(scores, labels) if l]
    wins = sum((bisect.bisect_left(neg, s) + bisect.bisect_right(neg, s)) / 2 for s in pos)
    return wins / (len(pos) * len(neg))


# ---------- texts, and what stock forward() held at every character ----------
last = []
real_norm = daughter.rms_norm


def spy(x):
    last.append(real_norm(x))
    return last[-1]


texts = {s: poem(m, s) for s in range(1, 501)}
daughter.rms_norm = spy
final, odds = {}, {}
for s in range(1, 301):
    last.clear()
    lp = m.forward(torch.tensor([m.encode(texts[s])]))[0]
    final[s] = last[-1][0]
    p = (lp / 0.85).exp()
    p[:, 1] = 0
    odds[s] = p / p.sum(1, keepdim=True)
daughter.rms_norm = real_norm

rows = {s: [(t, texts[s][t], texts[s][t + 1]) for t in range(80)] for s in texts}
is_end = lambda c: c in "~。"
train, test = range(1, 201), range(201, 301)
for name, seeds in (("train: seeds 1..200", train), ("test:  seeds 201..300", test)):
    y = [is_end(n) for s in seeds for _, _, n in rows[s]]
    expect(f"{name}, {len(y)} positions, {sum(y)} followed by an ending ({100 * sum(y) / len(y):.1f}%)")

# ---------- AUCs ----------
y_test = [is_end(n) for s in test for _, _, n in rows[s]]
count, hits = {}, {}
for s in train:
    for _, c, n in rows[s]:
        count[c], hits[c] = count.get(c, 0) + 1, hits.get(c, 0) + is_end(n)
base = sum(hits.values()) / sum(count.values())
table = [(hits.get(c, 0) + 5 * base) / (count.get(c, 0) + 5) for s in test for _, c, _ in rows[s]]
expect(f"lookup, current character    {auc(table, y_test):.3f} [")
end_odds = [float(odds[s][t, m.id['~']] + odds[s][t, m.id['。']]) for s in test for t, _, _ in rows[s]]
expect(f"her own odds (ceiling)       {auc(end_odds, y_test):.3f} [")


def probe_auc(keep, label):
    """Ridge at λ = 0.1 n on the final state, solved as one augmented least-squares problem."""
    pick = lambda seeds: [(s, t, n) for s in seeds for t, c, n in rows[s] if keep(c)]
    a, b = pick(train), pick(test)
    X = torch.stack([final[s][t] for s, t, _ in a])
    V = torch.stack([final[s][t] for s, t, _ in b])
    y = torch.tensor([float(label(n)) for _, _, n in a], dtype=torch.float64)
    mu, sd, eye = X.mean(0), X.std(0), torch.eye(128, dtype=torch.float64)
    A = torch.cat([(X - mu) / sd, (0.1 * len(X)) ** 0.5 * eye])
    w = torch.linalg.lstsq(A, torch.cat([y - y.mean(), torch.zeros(128, dtype=torch.float64)])[:, None]).solution
    truth = [label(n) for _, _, n in b]
    return auc((((V - mu) / sd) @ w)[:, 0].tolist(), truth), a, b


value, _, _ = probe_auc(lambda c: True, is_end)
expect(f"probe, final                 {value:.3f} [")
value, a, b = probe_auc(lambda c: c == "。", lambda n: n == "~")
expect(f"probe, final                 {value:.3f} [")
na, nb = sum(n == "~" for _, _, n in a), sum(n == "~" for _, _, n in b)
expect(f"train {len(a)} positions, {na} followed by ~ ({100 * na / len(a):.1f}%); "
       f"test {len(b)} positions, {nb} followed by ~ ({100 * nb / len(b):.1f}%)")
expect(f"her own odds (ceiling)       {auc([float(odds[s][t, m.id['~']]) for s, t, _ in b], [n == '~' for _, _, n in b]):.3f} [")

# ---------- what followed the previous 。 (fresh poems) ----------
tally = {"~": [0, 0], "something else": [0, 0], "(no earlier 。)": [0, 0]}
for s in range(301, 501):
    w = texts[s]
    for t in range(80):
        if w[t] == "。":
            j = w.rfind("。", 0, t)
            kind = "(no earlier 。)" if j < 0 else "~" if w[j + 1] == "~" else "something else"
            tally[kind][0] += 1
            tally[kind][1] += w[t + 1] == "~"
for kind, (n, k) in tally.items():
    expect(f"{kind:<28s} {n:5d}   {100 * k / n:8.1f}%")


# ---------- pointer off: subtract what was copied from stock forward(), renormalise ----------
def muted(ids, cache=None):
    c = {}
    p = daughter.Daughter.forward(m, ids, c).exp()
    p = p.scatter_add(2, ids[:, None, :].expand(-1, ids.shape[1], -1), -c["copy"]).clamp_min(1e-300)
    return (p / p.sum(-1, keepdim=True)).log()


m.forward = muted
quiet = {s: poem(m, s) for s in range(1, 501)}
del m.forward


def closing(book):
    """{(lo, hi): 'rate% (n)'} for ~ right after a 。, by characters since the last ~."""
    out = {}
    for lo, hi in ((1, 5), (6, 10), (11, 20), (21, 40), (41, 79), (6, 20)):
        n = k = 0
        for w in book.values():
            for t in range(80):
                if w[t] == "。" and lo <= t - w.rfind("~", 0, t) <= hi:
                    n, k = n + 1, k + (w[t + 1] == "~")
        out[lo, hi] = f"{100 * k / n:5.1f}% (n={n})"
    return out


on, off = closing(texts), closing(quiet)
for lo, hi in on:
    expect(f"  {f'{lo}-{hi}':<38s} {on[lo, hi]}     {off[lo, hi]}")
first = lambda w: w.find("~", 1) - 1 if w.find("~", 1) > 0 else 999
for top in (10, 20, 30, 40, 79):
    x, z = (100 * sum(first(w) <= top for w in book.values()) / 500 for book in (texts, quiet))
    expect(f"  {top} characters {x:21.1f}%   {z:10.1f}%   ")
expect(f"~ per poem: pointer on {sum(w.count('~') - 1 for w in texts.values()) / 500:.2f}, "
       f"pointer off {sum(w.count('~') - 1 for w in quiet.values()) / 500:.2f}")
print("ALL OK" if not bad else f"{bad} MISSING")
sys.exit(bool(bad))
