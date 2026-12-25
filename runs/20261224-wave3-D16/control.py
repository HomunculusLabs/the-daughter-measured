"""D16, a harder control for F2: does cutting any strong link of L0H0 make her close, or only the one to the ~?

  nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python control.py 2>/dev/null >> output.txt

Run once after followup.py; appended to output.txt. Same poems, analyze.py's functions. See PREREG.md,
Deviations. No effect on the verdict. `--smoke` as in analyze.py.
"""
import sys
import time

sys.dont_write_bytecode = True
import analyze as D  # noqa: E402
import torch  # noqa: E402
from analyze import CHUNK, MAIN, READ, STOP, TILDE, W, Corpus, Est, avg, ch, final, hdr, m, norm, odds_of, qk, scores, write  # noqa: E402

torch.set_grad_enabled(False)
START = time.time()
hdr("F4 (control.py, appended) — L0H0's strongest OTHER link cut, at the same 。 (pointer off, temperature 0.85)")
M = Corpus(write(MAIN)).states()
pos, stop = M.pos, M.inp == STOP
young, grown = stop & (pos >= 1) & (pos <= 5), stop & (pos >= 6) & (pos <= 20)


def odds(ids, t=None, j=None):
    """Odds of ~ at every step; with t and j, L0H0 cannot look from step t[r] at place j[r]. Also L0H0's weights."""
    x = m.embed[ids]
    for l in (0, 1):
        h, add = norm(x), 0
        for i in (0, 1):
            n = f"layers.{l}.heads.{i}"
            s = scores(*qk(h, n), i)
            if (l, i) == (0, 0):
                look = s.softmax(-1)
                if t is not None:
                    s[torch.arange(len(ids)), t, j] = -torch.inf
            add = add + s.softmax(-1) @ (h @ W[n + ".v"].T) @ W[n + ".o"].T
        x = x + add
        if l == 0:
            x = x + (norm(x) @ W["layers.0.first"].T).relu() @ W["layers.0.second"].T
    f = final(x, (norm(x) @ READ.T).relu())
    return odds_of(TILDE, f @ m.unembed.T + W["bias"][:ids.shape[1]]), look


p, look = zip(*[odds(c) for c in M.inp.split(CHUNK)])
p, look = torch.cat(p), torch.cat(look)
gap = avg(p, grown) - avg(p, young)
print(f"gap, pos 6-20 minus pos 1-5: {gap.show('.2f', 100)} points")
for name, mask in (("pos 1-5", young), ("pos 6-20", grown)):
    who, t = torch.nonzero(mask).T
    r = torch.arange(len(who))
    row = look[who, t].clone()                                  # what L0H0 looks at from each 。
    on_tilde = row[r, t - pos[who, t]]
    row[M.inp[who] == TILDE] = -1                               # any ~ is out of the running
    weight, j = row.max(1)
    after = torch.cat([odds(M.inp[who[c]], t[c], j[c])[0][torch.arange(len(c)), t[c]] for c in r.split(CHUNK)])
    before = p[who, t]
    s = torch.zeros(len(MAIN), dtype=torch.float64).index_add_(0, who, after - before)
    n = torch.zeros(len(MAIN), dtype=torch.float64).index_add_(0, who, torch.ones(len(who), dtype=torch.float64))
    share = Est(s.sum() / n.sum(), (D.DRAWS @ s) / (D.DRAWS @ n)) / gap
    count = torch.bincount(M.inp[who, j], minlength=384)
    print(f"  {name}: {len(who)} places, L0H0's weight on the ~ {100 * float(on_tilde.mean()):.1f}%, on the strongest other place "
          f"{100 * float(weight.mean()):.1f}% (median {int((t - j).median())} back); that one cut: odds of ~ "
          f"{100 * float(before.mean()):.1f}% -> {100 * float(after.mean()):.1f}%, {share.show('.0f', 100, '%')} of the gap")
    print("    most often it is " + ", ".join(f"{ch(i)} {100 * int(count[i]) / len(who):.0f}%" for i in count.argsort(descending=True)[:6].tolist()))
same = D.file_hash() == D.HASH
print(f"weights file unchanged after the control: {same}; runtime {time.time() - START:.0f} s")
if not same:
    D.abort("weights changed")
