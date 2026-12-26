"""D45, exploratory part, last round: E7 and E8 of PREREG.md.

  nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python extra2.py 2>/dev/null | tee -a output.txt
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
code = open(os.path.join(HERE, "analyze.py"), encoding="utf8").read()
code = code[:code.index('hdr("GATES")')]
exec(compile(code[:code.rindex("# =====")], os.path.join(HERE, "analyze.py"), "exec"), globals())
PROGRESS = os.path.join(HERE, "progress-extra.log")

hdr("EXPLORATORY, LAST ROUND, E7-E8 (guesses logged in PREREG.md before the run)")
assert sha256() == SHA
X = load_gz(os.path.join(HERE, "corpus.txt.gz"))
pairs = [tuple(map(int, line.split("\t"))) for line in open(os.path.join(HERE, "pairs.tsv"), encoding="utf8").read().split("\n")[1:] if line]
NP, DP, one = len(pairs), draws(len(pairs), 2), torch.ones(len(pairs))


def swap(s, c):
    s = s.clone()
    s[-1] = c
    return s


op, rn = [X[k, :t + 1] for k, t, _ in pairs], [X[k2, :t + 1] for _, t, k2 in pairs]
ARMS = {"OPEN": op, "OPEN⏎": [swap(s, BREAK) for s in op], "RUN": rn, "RUN~": [swap(s, TILDE) for s in rn], "RUN⏎": [swap(s, BREAK) for s in rn], "RUN。": [swap(s, STOP) for s in rn]}
A = {}
print(f"\nE7. THE {NP:,} PAIRS OF THE MAIN RUN, WITH THE POINTER AND WITHOUT (expected census share)")
print("            with the pointer         pointer muted            copied share")
for name, seqs in ARMS.items():
    A[name] = measure(last(seqs, FOUR))[0]
    est = lambda key, a=A[name]: ratio(a[key], one, DP)  # noqa: E731
    print(f"   {name:6s}   {est('v census').pct()}       {est('muted').pct()}       {est('copied').s(3, '')}")
d = lambda key, a, b: ratio(A[a][key], one, DP) - ratio(A[b][key], one, DP)  # noqa: E731
print(f"   a line break in the place of her `~` changes the census share by {d('v census', 'OPEN⏎', 'OPEN').pts()} with the pointer and by {d('muted', 'OPEN⏎', 'OPEN').pts()} without it")
print(f"   gap, OPEN minus RUN: {d('v census', 'OPEN', 'RUN').pts()} with the pointer, {d('muted', 'OPEN', 'RUN').pts()} without it, {(d('muted', 'OPEN', 'RUN') / d('v census', 'OPEN', 'RUN')).s(2, '')} of it left")
log("E7 done")

print("\nE8. DOES ANYTHING BUT THE CENSUS KNOW WHICH WORDS ARE COMMON? (rank correlation with the training count over the 376 words, averaged over steps)")
X = load_gz(os.path.join(HERE, "corpus-fresh.txt.gz"))[:500]
PLACE, count = places(X), (W["bias"][0] - W["bias"][0].min()).exp().round()[WORDS]
rc = ranks(count).double()
rc = (rc - rc.mean()) / (rc - rc.mean()).norm()
out = {}
for k in range(0, len(X), CHUNK):
    ids = X[k:k + CHUNK, :-1]
    lp, _ = read(m, ids)
    p0, c0 = read(FOUR["census"], ids)
    for name, odds in (("her odds", lp), ("vocabulary without the census", (p0.exp() - c0).clamp_min(1e-300).log()), ("everything without the census", p0)):
        r = odds[..., WORDS].argsort(-1).argsort(-1).double()         # no two of 376 odds are equal, so no ties
        r = r - r.mean(-1, keepdim=True)
        out.setdefault(name, []).append((r / r.norm(dim=-1, keepdim=True)) @ rc)
for name, v in out.items():
    v = torch.cat(v)
    print(f"   {name:32s} openings {float(v[PLACE == 1].mean()):+.3f}, later {float(v[PLACE >= 6].mean()):+.3f}")
print(f"\nweights sha256 {sha256()}, unchanged: {sha256() == SHA}")
print(f"last round: {time.time() - T0:.0f} s")
log("E8 done")
