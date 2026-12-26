"""D45, closing: the pairs drawn another way, and a few sums over numbers already printed.

  nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python closing.py 2>/dev/null | tee -a output.txt
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
code = open(os.path.join(HERE, "analyze.py"), encoding="utf8").read()
code = code[:code.index('hdr("GATES")')]
exec(compile(code[:code.rindex("# =====")], os.path.join(HERE, "analyze.py"), "exec"), globals())

hdr("CLOSING")
X = load_gz(os.path.join(HERE, "corpus.txt.gz"))
PLACE = places(X)
pairs = [tuple(map(int, line.split("\t"))) for line in open(os.path.join(HERE, "pairs.tsv"), encoding="utf8").read().split("\n")[1:] if line]
NP, DP, one, g = len(pairs), draws(len(pairs), 2), torch.ones(len(pairs)), rng(21)
free = []
for k, t, _ in pairs:
    ok = PLACE[:, t] >= 6
    ok[k] = False
    ok = ok.nonzero()[:, 0]
    free.append(X[int(ok[torch.randint(len(ok), (1,), generator=g)]), :t + 1])


def swap(s, c):
    s = s.clone()
    s[-1] = c
    return s


op = [X[k, :t + 1] for k, t, _ in pairs]
sh = {n: ratio(measure(last(seqs, FOUR))[0]["v census"], one, DP) for n, seqs in
      (("OPEN", op), ("OPEN⏎", [swap(s, BREAK) for s in op]), ("RUN", free), ("RUN~", [swap(s, TILDE) for s in free]))}
gap = sh["OPEN"] - sh["RUN"]
print(f"partners drawn another way (every running place at the same step equally likely): RUN {sh['RUN'].pct()}, RUN~ {sh['RUN~'].pct()}, gap {gap.pts()}")
print(f"   T2 {((sh['RUN~'] - sh['RUN']) / gap).s(2, '')}, T3 {((sh['OPEN'] - sh['OPEN⏎']) / gap).s(2, '')}: the tests fall the same way: "
      f"{((sh['RUN~'] - sh['RUN']) / gap).v < 0.8 and ((sh['OPEN'] - sh['OPEN⏎']) / gap).v < 0.5}")
out = open(os.path.join(HERE, "output.txt"), encoding="utf8").read()
left = float(re.search(r"^share of the gap left without the pointer (\S+) ", out, re.M)[1])
print(f"the pointer's part of the gap: 1 - {left:.2f} = {1 - left:.2f}")
print(f"weights sha256 {sha256()}, unchanged: {sha256() == SHA}")
