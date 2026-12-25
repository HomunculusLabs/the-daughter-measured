"""D34 follow-up: why does the first stanza hardly shorten? Exploratory, see PREREG.md, Deviations. No effect on the verdict.

  nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python followup.py 2>/dev/null >> output.txt

Run once after analyze.py; appended to output.txt. Uses analyze.py's functions and its saved poems. The fixed-text parts
use stock poems this run had not touched (D27's, seeds 2705001..2708000).
"""
import gzip
import os
import sys
import time
from collections import Counter

sys.dont_write_bytecode = True
import analyze as D  # noqa: E402
import torch  # noqa: E402
from analyze import (LEN, N, STOP, TILDE, V, W, WIDTH, HALF, Book, RUN, avg, ch, hdr, lines_of, m, need, opener, rms, scores,  # noqa: E402
                     tilde_odds, weights_sha)

T0 = time.time()
print("\n" + "-" * 100)
print("FOLLOW-UP (followup.py, appended; PREREG.md, Deviations). Exploratory, no effect on the verdict.")
print("-" * 100)


def load_poems(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        return [line.rstrip("\n").replace("⏎", "\n") for line in f][:N]


B = {arm: Book(torch.tensor([m.encode(x) for x in load_poems(os.path.join(RUN, f"corpus-{arm}.txt.gz"))])) for arm in ("ON", "CUT", "OFF", "OFFCUT")}
NEW = Book(torch.tensor([m.encode(x) for x in load_poems(os.path.join(os.path.dirname(RUN), "20261224-wave4-D27", "corpus-new-on.txt.gz"))]))
need(NEW.ids.shape == (N, LEN + 1), "D27's poems have the wrong shape")
for b in list(B.values()) + [NEW]:
    b.opens = opener(b.inp)                                  # where the running stanza opened; 0 = the prompt
early = lambda b, first, lo=1, hi=5: b.at(lo, hi) & ((b.opens == 0) if first else (b.opens > 0))

# ---------------------------------------------------------------------- F1
hdr("F1 — the first stanza against later ones: how often a 。 is followed by ~ (this run's poems)")
print("  arm        at 1-5: first stanza          later stanzas          at 6-10: first stanza         later stanzas")
R = {}
for arm, b in B.items():
    R[arm] = [avg(b.closed, early(b, f, lo, hi)) for lo, hi in ((1, 5), (6, 10)) for f in (True, False)]
    print(f"  {arm:<7s}    " + "   ".join(f"{x.pct():<21s}" for x in R[arm]))
for x, z in (("CUT", "ON"), ("OFFCUT", "OFF")):
    print(f"  {x} minus {z}, points: " + ", ".join(f"{name} {(a - c).pts()}" for name, a, c in zip(("1-5 first", "1-5 later", "6-10 first", "6-10 later"), R[x], R[z])))
print("  a stanza closes within 20 characters (stanzas that open at character 0 to 59 of the poem, closed or still open):")
for arm, b in B.items():
    got = {True: [0, 0], False: [0, 0]}
    one = Counter()
    for r in b.ids.tolist():
        marks = [i for i, c in enumerate(r) if c == TILDE] + [LEN + 1]
        for i, k in zip(marks, marks[1:]):
            if i <= 59:
                got[i == 0][0] += k <= LEN and k - i - 1 <= 20
                got[i == 0][1] += 1
    print(f"    {arm:<7s}  first {100 * got[True][0] / got[True][1]:.1f}% of {got[True][1]}, later {100 * got[False][0] / got[False][1]:.1f}% of {got[False][1]}")

# ---------------------------------------------------------------------- F2
hdr("F2 — what L0H0 looks for: a ~ with a 。 in front of it (D27's poems, pointer off)")
name = "layers.0.heads.0"
said = rms(m.embed)                                          # what layer 0 reads from each character
q = (said[STOP] @ W[name + ".q"].T)[:HALF]
part = (said @ W[name + ".k"].T)[:, :HALF] @ q / WIDTH ** 0.5  # what the character BEFORE a place adds to a 。's score for that place
order = [i for i in part.argsort(descending=True).tolist() if i != D.STAR]
print(f"  what the character before the ~ adds to the score of that ~ (nats; nothing before it = 0): 。 {float(part[STOP]):+.2f}, place {1 + order.index(STOP)} of 383; "
      f"median character {float(part[order].median()):+.2f}")
print("    highest: " + ", ".join(f"{ch(i)} {float(part[i]):+.2f}" for i in order[:8]) + "; lowest: " + ", ".join(f"{ch(i)} {float(part[i]):+.2f}" for i in order[::-1][:5]))
own = NEW.opens > 0
j = NEW.opens
before = torch.where(own, NEW.inp.gather(1, (j - 1).clamp_min(0)), -1)
stops = early(NEW, False)
share = avg((before == STOP).double(), stops)
print(f"  of the ~ that open a later stanza, {share.pct()} stand right after a 。 (counted at the 。 of 1-5)")

plain_cut = D.cut_links


def cut_links(s, ids, link):
    """Adds two edits of the key: the opening ~ as if nothing stood before it, or as if a 。 did."""
    if link not in ("nothing before", "。 before"):
        return plain_cut(s, ids, link)
    s = s.clone()
    b, t = (ids == STOP).nonzero(as_tuple=True)
    k = opener(ids)[b, t]
    was = torch.where(k > 0, part[ids[b, (k - 1).clamp_min(0)]], 0.0)
    s[b, t, k] += (0.0 if link == "nothing before" else float(part[STOP])) - was
    return s


D.cut_links = cut_links


def look_at_opener(ids, link=None):
    """L0H0's weight on the opening ~ at every step"""
    out = []
    for c in ids.split(D.CHUNK):
        s = cut_links(scores(rms(m.embed[c]), name, 0), c, link)
        out.append(s.softmax(-1).gather(2, opener(c)[..., None])[..., 0])
    return torch.cat(out)


looks = {k: look_at_opener(NEW.inp, k) for k in (None, "nothing before", "。 before")}
odds = {k: tilde_odds(NEW.ids, link=k)[1] for k in (None, "open", "nothing before", "。 before")}
print("  。 at 1-5                              n    L0H0 looks at the ~        odds of ~              the same with the link cut")
res = {}
for first, label in ((True, "first stanza"), (False, "later stanzas")):
    z = early(NEW, first)
    res[first] = {k: avg(v, z) for k, v in odds.items()}
    print(f"    {label:<28s} {int(z.sum()):6d}    {avg(looks[None], z).pct():<22s}     {res[first][None].pct():<20s}   {res[first]['open'].pct()}")
    other = "。 before" if first else "nothing before"
    print(f"      its ~ as if {other:<15s}         {avg(looks[other], z).pct():<22s}     {res[first][other].pct()}")
print("  age by age, first / later: L0H0's look at the ~ " + ", ".join(
    f"{a}: {100 * avg(looks[None], early(NEW, True, a, a)).v:.0f}% / {100 * avg(looks[None], early(NEW, False, a, a)).v:.0f}%" for a in range(2, 6)))
gap = res[True][None] - res[False][None]
print(f"  odds, first minus later: {gap.pts()} points; with a 。 put before the first ~ {(res[True]['。 before'] - res[False][None]).pts()}; "
      f"with nothing before the later ~ {(res[True][None] - res[False]['nothing before']).pts()}; with the link cut {(res[True]['open'] - res[False]['open']).pts()}")
print(f"  share of the difference that the character before the ~ accounts for: {((res[True][None] - res[True]['。 before']) / gap).s(2)} (first stanza changed), "
      f"{((res[False]['nothing before'] - res[False][None]) / gap).s(2)} (later stanzas changed)")

# ---------------------------------------------------------------------- F3
hdr("F3 — the one-line stanzas she closes: most common ones (this run's poems)")
for arm in ("ON", "CUT"):
    count, closed = Counter(), 0
    for r in B[arm].ids.tolist():
        for s in m.decode(r)[1:].split("~")[:-1]:
            closed += 1
            ls = [x for x, _ in lines_of("~" + s + "~")]
            if len(ls) == 1:
                count[ls[0]] += 1
    n = sum(count.values())
    lengths = Counter(min(len(x), 6) for x in count.elements())
    print(f"  {arm:<4s} {n} one-line stanzas of {closed} closed ({n / closed:.3f}), {len(count)} different; most common: " + ", ".join(f"{w} {k}" for w, k in count.most_common(14)))
    print("       by number of characters: " + ", ".join(f"{k if k < 6 else '6+'}: {100 * lengths[k] / n:.0f}%" for k in sorted(lengths)))

same = weights_sha() == D.SHA
print(f"\nweights sha256 after the follow-up: {'unchanged' if same else 'CHANGED'}; follow-up runtime {time.time() - T0:.0f} s")
need(same, "weights changed")
