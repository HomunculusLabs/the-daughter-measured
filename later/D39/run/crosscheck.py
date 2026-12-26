"""D39 cross-check: the main numbers again, sharing no code with analyze.py.

ln P comes from one Daughter whose dictionaries are swapped by hand, the way D15 did it (analyze.py builds edited
copies of the weights instead). Places, labels, shares, ratios and counts are worked out character by character in plain
Python on the saved text. Intervals come from a leave-one-poem-out jackknife instead of the bootstrap.

  nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python crosscheck.py 2>/dev/null | tee crosscheck.txt"""
import gzip
import math
import os
import re
import sys

sys.dont_write_bytecode = True
RUN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(RUN)))
import torch  # noqa: E402
from tools.common import load, poem  # noqa: E402

torch.set_grad_enabled(False)
sys.stdout.reconfigure(line_buffering=True)
m = load(threads=1)
OUT = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()
FIRST = 3900001
bad = 0


def texts(name):
    with gzip.open(os.path.join(RUN, f"corpus-{name}.txt.gz"), "rt", encoding="utf8") as f:
        return [ln.rstrip("\n").replace("⏎", "\n") for ln in f]


def check(name, mine, printed, tol=0.0):
    """mine: my number, not rounded; printed: the string in output.txt. Half a unit of its last digit is allowed."""
    global bad
    digits = len(printed.split(".")[1]) if "." in printed else 0
    ok = abs(mine - float(printed)) <= max(tol, 0.5 * 10 ** -digits) + 1e-9
    bad += not ok
    print(f"{'agree ' if ok else 'DIFFER'}  {name}: here {mine:.{digits + 2}f}, output.txt {printed}")


def grab(pattern, text=OUT):
    hit = re.search(pattern, text, re.M)
    assert hit, pattern
    return hit.groups()


poems = texts("intact")
N = len(poems)
assert N == 2000 and all(len(p) == 81 for p in poems)
for s in (3900123, 3900777, 3901234, 3901999):
    assert poems[s - FIRST] == poem(m, s), s
print(f"{N} saved poems, 4 of them written again by stock generate(): the same")

# ---------- ln P with parts left out: swap the two dictionaries and the counts on one model ----------
W = m.W
TAB_IN, TAB_OUT = (W["input.meaning"] @ W["descriptors"]).T, (W["output.meaning"] @ W["descriptors"]).T
OWN_IN, OWN_OUT = W["input.word"].T, W["output.word"].T
BIAS = W["bias"].clone()
ZERO = torch.zeros_like(TAB_IN)


def scores(ids, table=1, census=1, own=1, cache=None):
    keep = m.embed, m.unembed
    m.embed, m.unembed = (TAB_IN if table else ZERO) + (OWN_IN if own else ZERO), (TAB_OUT if table else ZERO) + (OWN_OUT if own else ZERO)
    W["bias"] = BIAS if census else torch.zeros_like(BIAS)
    out = m.forward(ids, cache)
    m.embed, m.unembed = keep
    W["bias"] = BIAS
    return out


COMBOS = [(t, c, o) for t in (1, 0) for c in (1, 0) for o in (1, 0)]
rows = []                                                             # one dict per written character
for a in range(0, N, 50):
    batch = [m.encode(p) for p in poems[a:a + 50]]
    ids = torch.tensor(batch)
    cache = {}
    lp = {c: scores(ids[:, :-1], *c, cache=cache if c == (1, 1, 1) else None) for c in COMBOS}
    copy = cache["copy"]
    for j, p in enumerate(batch):
        last = 0
        best_lp = lp[1, 1, 1][j].clone()
        best_lp[:, 1] = -math.inf
        best = best_lp.argmax(-1).tolist()
        for t in range(1, 81):
            v = {c: float(lp[c][j, t - 1, p[t]]) for c in COMBOS}
            seen = copy[j, t - 1, :t].tolist()
            total = sum(seen)
            mine = sum(w for w, c in zip(seen, p[:t]) if c == p[t])
            page = math.log(max(math.exp(v[1, 1, 1]) - mine, 1e-300) / (1 - total))
            rows.append(dict(poem=a + j, t=t, c=p[t], prev=p[t - 1], place=t - last, v=v, page=page, copied=total,
                             top=[float(lp[c][j, t - 1, best[t - 1]]) for c in ((1, 1, 1), (0, 1, 1), (1, 0, 1), (1, 1, 0))]))
            if p[t] == m.id["~"]:
                last = t
FULL, NAMES = (1, 1, 1), ("dictionary", "census", "self", "nobody")


def voice(h):
    k = max(range(len(h)), key=lambda i: h[i])
    return "nobody" if h[k] <= 0 else (*NAMES[:3], "page")[k]


for r in rows:
    v = r["v"]
    r["h"] = [v[FULL] - v[c] for c in ((0, 1, 1), (1, 0, 1), (1, 1, 0))]
    r["voice"] = voice(r["h"])
    r["voice4"] = voice(r["h"] + [v[FULL] - r["page"]])
    r["voice_top"] = voice([r["top"][0] - x for x in r["top"][1:]])
    sh = []
    for i in range(3):                                                # Shapley value written out over the six orders
        tot = 0
        for order in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
            have = [0, 0, 0]
            for q in order:
                before = v[tuple(have)]
                have[q] = 1
                if q == i:
                    tot += v[tuple(have)] - before
        sh.append(tot / 6)
    r["voice_sh"] = voice(sh)
AI, NI, STOP, TILDE = (m.id[c] for c in "愛你。~")


def part(pick, key="voice"):
    sel = [r for r in rows if pick(r)]
    return len(sel), {n: 100 * sum(r[key] == n for r in sel) / len(sel) for n in (*NAMES, "page")}


def jack(num, den):
    """ratio of two shares of self-voice with a leave-one-poem-out 95% interval; also a plain share if den is None"""
    a, b = [[0, 0] for _ in range(N)], [[0, 0] for _ in range(N)]
    for r in rows:
        for st, pick in ((a, num), (b, den)):
            if pick and pick(r):
                st[r["poem"]][0] += r["voice"] == "self"
                st[r["poem"]][1] += 1
    A, B = [sum(x[k] for x in a) for k in (0, 1)], [sum(x[k] for x in b) for k in (0, 1)]
    f = lambda p, q: (p[0] / p[1]) / (q[0] / q[1])  # noqa: E731
    est = f(A, B)
    loo = [f([A[0] - x[0], A[1] - x[1]], [B[0] - y[0], B[1] - y[1]]) for x, y in zip(a, b)]
    mu = sum(loo) / N
    se = math.sqrt((N - 1) / N * sum((x - mu) ** 2 for x in loo))
    return est, est - 1.96 * se, est + 1.96 * se


print("\nthe mix")
MIX = r"dictionary (\S+)% \[\S+ \S+\], census (\S+)% \[\S+ \S+\], self (\S+)% \[\S+ \S+\], nobody (\S+)% "
PICKS = [("over all characters", r"^mix over all characters: ", lambda r: True), ("first character", r"^   first character +[\d,]+   ", lambda r: r["place"] == 1),
         ("characters 2-5", r"^   characters 2-5 +[\d,]+   ", lambda r: 2 <= r["place"] <= 5), ("6 and later", r"^   6 and later +[\d,]+   ", lambda r: r["place"] >= 6),
         ("愛", r"^   愛 +[\d,]+   ", lambda r: r["c"] == AI), ("你", r"^   你 +[\d,]+   ", lambda r: r["c"] == NI),
         ("all others", r"^   all others +[\d,]+   ", lambda r: r["c"] not in (AI, NI)), ("。", r"^   。 +[\d,]+   ", lambda r: r["c"] == STOP), ("~", r"^   ~ +[\d,]+   ", lambda r: r["c"] == TILDE),
         ("right after 愛", r"^   right after 愛 +[\d,]+   ", lambda r: r["prev"] == AI), ("right after 你", r"^   right after 你 +[\d,]+   ", lambda r: r["prev"] == NI)]
for name, head, pick in PICKS:
    n, got = part(pick)
    for k, x in zip(NAMES, grab(head + MIX)):
        check(f"{name} ({n}), {k}", got[k], x)
_, got = part(lambda r: True, "voice4")
for k, x in zip(("dictionary", "census", "self", "page", "nobody"), grab(r"^mix: dictionary (\S+)% \[\S+ \S+\], census (\S+)% \[\S+ \S+\], self (\S+)% \[\S+ \S+\], page (\S+)% \[\S+ \S+\], nobody (\S+)% ")):
    check(f"four voices, {k}", got[k], x)
for key, head in (("voice_top", r"^   a\. her most likely character +"), ("voice_sh", r"^   e\. Shapley values +")):
    _, got = part(lambda r: True, key)
    for k, x in zip(NAMES, grab(head + r"(\S+)% +(\S+)% +(\S+)% +(\S+)%")):
        check(f"{head[4:].strip(' +')}, {k}", got[k], x)

print("\nthe two ratios (jackknife interval here, bootstrap there)")
for name, head, a, b in (("T2", r"^T2, .*: ", lambda r: r["place"] == 1, lambda r: r["place"] >= 6),
                         ("T3", r"^T3, .*: ", lambda r: r["c"] in (AI, NI), lambda r: r["c"] not in (AI, NI)),
                         ("S4", r"^self-share right after either over anywhere else: ", lambda r: r["prev"] in (AI, NI), lambda r: r["prev"] not in (AI, NI))):
    got = jack(a, b)
    for what, g, x, tol in zip(("ratio", "low", "high"), got, grab(head + r"(\S+) \[(\S+), (\S+)\]"), (0, 0.02, 0.02)):
        check(f"{name}, {what}", g, x, tol)

print("\naverage hurt in nats")
for name, pick in (("everything", lambda r: True), ("first character", lambda r: r["place"] == 1), ("愛", lambda r: r["c"] == AI), ("你", lambda r: r["c"] == NI),
                   ("。", lambda r: r["c"] == STOP), ("~", lambda r: r["c"] == TILDE)):
    sel = [r for r in rows if pick(r)]
    x = grab(r"^   " + re.escape(name) + r" +[\d,]+   ([+-]\S+) \[\S+ \S+\] +([+-]\S+) \[\S+ \S+\] +([+-]\S+) \[")
    for i, k in enumerate(("table", "census", "own")):
        check(f"{name}, no {k}", sum(r['h'][i] for r in sel) / len(sel), x[i])

print("\nplace or character")
later, first = {}, {}
for r in rows:
    d = first if r["place"] == 1 else later if r["place"] >= 6 else None
    if d is not None:
        s, n = d.get(r["c"], (0, 0))
        d[r["c"]] = (s + (r["voice"] == "self"), n + 1)
use = [c for c in first if later.get(c, (0, 0))[1] >= 20]
tot = sum(first[c][1] for c in use)
here, there = 100 * sum(first[c][0] for c in use) / tot, 100 * sum(first[c][1] * later[c][0] / later[c][1] for c in use) / tot
x = grab(r"^first characters (\S+)%; the same characters, in the same proportions, at places 6 and later (\S+)%")
check("first characters", here, x[0])
check("the same characters later", there, x[1])

print("\nfree writing, counted on the saved text")
line = {c: grab(r"^   " + h + r" .*?(\d\.\d{4}) \((.*?)\) +(\S+) +(\S+) +(\S+) +(\S+) +(\S+)$") for c, h in (("intact", "nothing removed"), ("table", "no table"), ("census", "no census"), ("own", "no own"))}
base = "".join(p[1:] for p in poems)
for c in ("intact", "table", "census", "own"):
    ps = texts(c)
    body = "".join(p[1:] for p in ps)
    check(f"{c}, ~ per poem", body.count('~') / N, line[c][2])
    check(f"{c}, 愛你 per poem", sum(p.count('愛你') for p in ps) / N, line[c][3])
    check(f"{c}, distinct bigrams", sum(len(set(zip(p, p[1:]))) / 80 for p in ps) / N, line[c][4])
    if c != "intact":
        kl = sum((base.count(v) + 0.5) / (len(base) + 192) * math.log((base.count(v) + 0.5) / (body.count(v) + 0.5)) for v in m.vocab)
        check(f"{c}, KL", kl, line[c][0])
        check(f"{c}, same poem", sum(p == q for p, q in zip(ps, poems)), grab(rf"^   no {c} +(\d+) of 2000")[0])
print(f"\n{bad} disagreements")
