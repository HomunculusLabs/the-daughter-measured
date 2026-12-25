"""D36, small add-on after the third run (PREREG.md, Deviations, 12:59). Its output is appended to output.txt.

1. Could the source have been an early, much shorter collection? Fake sources that are a random part of the fake
   training text (nothing of their own), read by the same model.
2. A few sums for the brief, from displacement.tsv.
Reuses the definitions of analyze.py (gates, fake texts, model) without running its parts.
"""
import contextlib
import io
import os

_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "analyze.py")
_s = open(_path, encoding="utf8").read()


def _seg(a, b):
    i = _s.index(a)
    return _s[i:_s.index(b, i)]


_bar = "# ---------------------------------------------------------------------------------------------\n"
_code = _s[:_s.index(_bar + 'hdr("A — ')]
_code += _seg('with gzip.open(os.path.join(D19, "corpus-T1-star', "NTAIL = len(TAIL)") + "N_T = 57330\n"
_code += _seg("def pct(v, p):", "OBS = dict(")
_code += _seg('MODE = "both"', _bar + 'hdr("R1')
_code += _seg("RARE_ = {r:", "g = gen(42)")
with contextlib.redirect_stdout(io.StringIO()):
    exec(_code, globals())

hdr("X — ADD-ON (extra.py, after the third run)")
F = max((fit3(XH[SKIP:], start=st) for st in ((.05, .03), (.02, .06), (.2, .01))), key=lambda r: r["ll"])
print(f"X1. a shorter source, cut at random from the training text itself; scatter of a count of 14 (her list {F['v14']:.4f})")
g = gen(70)
M, L = PIECES["short"], LEN["short"]
for size in (51600, 43000, 30000):
    v = []
    for _ in range(12):
        perm = torch.randperm(len(M), generator=g)
        cum = L[perm].cumsum(0)
        i1, i2 = int((cum < size).sum()) + 1, int((cum < N_T).sum()) + 1
        s, t = M[perm[:i1]].sum(0), M[perm[:i2]].sum(0)
        x, _ = in_order(t, s, g)
        v.append(fit_safe(x[SKIP:])["v14"])
    print(f"    source {size:,} characters ({100 * size / N_T:.0f}% of the training text): {pct(v, .5):.3f}, lowest of 12 {min(v):.3f}")

tsv = [ln.rstrip("\n").split("\t") for ln in open(os.path.join(RUN, "displacement.tsv"), encoding="utf8")][1:]
D = {r[1]: r for r in tsv}
d49 = [r for r in tsv if r[11] == "yes"]
n1, n2 = sum(r[8] == "too rare" for r in d49), sum(r[8] == "perhaps too rare" for r in d49)
print(f"X2. D19's {len(d49)}: {n1} too rare at 0.9 or more, {n2} perhaps (0.5 to 0.9), {len(d49) - n1 - n2} within the noise ({''.join(r[1] for r in d49 if r[8] == '')})")
called_ = [r for r in tsv if r[8] == "too rare"]
print(f"    all {len(called_)} too rare: read {sum(int(r[2]) for r in called_):,} times together, their places suggest {sum(int(r[3]) for r in called_):,}")
for name, chars in (("women", "妹姊妳她女姐"), ("hair and age", "白髮頭老絲青久"), ("never read", "貓幸")):
    print(f"    {name}: " + "  ".join(f"{c} {D[c][2]}/{D[c][3]}" for c in chars) + f"   all called: {all(D[c][8] == 'too rare' for c in chars)}")
used = set("妹姊妳她女姐白髮頭老絲青久貓幸")
print("    the other too rare ones: " + "  ".join(f"{r[1]} {r[2]}/{r[3]}" for r in called_ if r[1] not in used))
print("    too common: " + "  ".join(f"{r[1]} {r[2]}/{r[3]}" for r in tsv if r[8] == "too common"))
w = json.load(open(os.path.join(RUN, "fake-pairs.json")))
nb = [q for q in w if abs(math.log(q["v"] / F["v14"])) < math.log(1.2) and not q["sup"]]
hi = pct([q["missing"] for q in nb], .975)
for name, chars in (("women", "妳她姊妹姐女"), ("hair and age", "白髮老頭青絲")):
    gap = sum(int(D[c][3]) - int(D[c][2]) for c in chars)
    rd = sum(int(D[c][2]) for c in chars)
    print(f"X3. {name} ({chars}): {gap} missing in at most {hi:,.0f} characters of missing passages, so at least {gap / hi / (rd / 57330):.1f} times as dense there as in what she read")
print(f"X4. gaps side by side: " + ", ".join(f"{c} {int(D[c][3]) - int(D[c][2])}" for c in "妹姊髮頭老絲"))
assert sha256(wpath) == SHA
print("weights sha256 unchanged")
