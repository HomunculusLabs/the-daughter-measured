"""D34, before the PREREG: base rates from text that already exists (D27's 5000 stock poems, corpus-on.txt.gz).

  nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python baserates.py | tee baserates.txt

Nothing here runs the model or the cut. It only asks how large an effect on stanza length D16's one-step
numbers could have at all, so that the bars in PREREG.md mean something. Crude on purpose: closing depends
on the stanza's age only, and D16's shifts (measured with the pointer off) are applied to pointer-on rates.
"""
import gzip
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
D27 = os.path.join(os.path.dirname(HERE), "20261224-wave4-D27", "corpus-on.txt.gz")
N = 80
# D16's table: odds of ~ after a 。 as she is -> with the link cut, by characters since the ~ (pointer off)
TABLE = {1: (6.7, 17.2), 2: (12.4, 30.8), 3: (16.5, 34.2), 4: (18.4, 33.5), 5: (21.6, 34.1), 6: (28.2, 36.5), 7: (28.2, 36.5),
         8: (30.7, 35.8), 9: (30.7, 35.8), 10: (30.7, 35.8)}
logit = lambda p: math.log(p / (1 - p))
expit = lambda x: 1 / (1 + math.exp(-x))

poems = [p.replace("\\n", "\n") for p in gzip.open(D27, "rt", encoding="utf8").read().split("\n") if p]
poems = [p.replace("⏎", "\n") for p in poems]
assert len(poems) == 5000 and all(len(p) == N + 1 and p[0] == "~" for p in poems), (len(poems), {len(p) for p in poems})

n, stop, close_stop, close = ([0] * (N + 1) for _ in range(4))
first, tildes = [], 0
for p in poems:
    pos = 0
    first.append(p.find("~", 1) - 1 if "~" in p[1:] else None)      # characters between the two ~
    tildes += p[1:].count("~")
    for t in range(N):
        pos = 0 if p[t] == "~" else pos + 1
        n[pos] += 1
        s, c = p[t] == "。", p[t + 1] == "~"
        stop[pos] += s
        close[pos] += c
        close_stop[pos] += s and c
print(f"D27's stock poems: {len(poems)}, ~ per poem {tildes / len(poems):.3f}")
band = lambda lo, hi: (sum(close_stop[lo:hi + 1]), sum(stop[lo:hi + 1]))
print("~ after a 。 by age: " + ", ".join(f"{lo}-{hi} {100 * a / b:.1f}% (n={b})" for lo, hi in ((1, 5), (6, 10), (11, 20), (21, 40), (41, 79))
                                          for a, b in [band(lo, hi)]))
done = sorted(x if x is not None else 10 ** 6 for x in first)
print(f"first stanza: median {done[len(done) // 2]} characters, closed within 5/10/20/40: "
      + "/".join(f"{100 * sum(x <= k for x in done) / len(done):.1f}%" for k in (5, 10, 20, 40))
      + f", mean with a cap at 40: {sum(min(x, 40) for x in done) / len(done):.2f}")


def expect(shift):
    """~ per poem and the length of a stanza when closing depends on age only"""
    h = []
    for a in range(N + 1):
        if not n[a]:
            h.append(h[-1])
            continue
        r = close_stop[a] / stop[a] if stop[a] else 0.0
        if 0 < r < 1:
            r = expit(logit(r) + shift(a))
        h.append(stop[a] / n[a] * r + (close[a] - close_stop[a]) / n[a])
    state, total = [1.0] + [0.0] * N, 0.0                              # chance of each age before a step
    for _ in range(N):
        got = sum(s * x for s, x in zip(state, h))
        total += got
        state = [got] + [state[a] * (1 - h[a]) for a in range(N)]
    alive, dist = 1.0, []
    for a in range(N + 1):
        dist.append(alive * h[a])
        alive *= 1 - h[a]
    cum = [sum(dist[:k + 1]) for k in range(N + 1)]
    return total, sum(1 - (cum[k - 1] if k else 0) for k in range(40)), next(k for k in range(N + 1) if cum[k] >= .5), cum


full = lambda a: logit(TABLE[a][1] / 100) - logit(TABLE[a][0] / 100) if a in TABLE else 0.0
print("age-only model:              ~ per poem   stanza length, cap 40   median   closed within 5/10/20")
base = expect(lambda a: 0.0)
for name, k in (("as she is", 0.0), ("half of D16's shift", 0.5), ("D16's shift", 1.0), ("1.5 x D16's shift", 1.5)):
    t, m, med, cum = expect(lambda a: k * full(a))
    print(f"  {name:<24s} {t:8.3f} ({100 * (t / base[0] - 1):+.1f}%)   {m:6.2f} ({100 * (m / base[1] - 1):+.1f}%)       {med:4d}     "
          + "/".join(f"{100 * cum[k_]:.1f}%" for k_ in (5, 10, 20)))
rate = lambda k: sum(stop[a] * expit(logit(close_stop[a] / stop[a]) + k * full(a)) for a in range(2, 6) if close_stop[a]) / sum(stop[2:6])
print("~ after a 。 at age 2-5, pointer on, if D16's shift simply adds: " + ", ".join(f"x{k}: {100 * rate(k):.1f}%" for k in (0, 0.5, 1)))
lov = [0, 0, 0, 0]
for p in poems:
    for t in range(1, N):
        if p[t] == "。":
            love = p[t - 2:t] == "愛你" and t >= 2
            lov[2 * love] += p[t + 1] == "~"
            lov[2 * love + 1] += 1
print(f"~ after 愛你。 {lov[2] / lov[3]:.3f} (n={lov[3]}), after any other 。 {lov[0] / lov[1]:.3f} (n={lov[1]}), "
      f"log odds apart {logit(lov[2] / lov[3]) - logit(lov[0] / lov[1]):.3f}")
