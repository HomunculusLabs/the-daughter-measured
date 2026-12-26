"""D49, print-only additions (PREREG.md, Deviations). No verdict weight, no new poems, no new reading.

Written before the sheet was opened:
E1  Does a couplet read worse when the push really changed one of its ends?
E2  Is it the push that hurts, or how unlikely she finds the end it leads to?
Written after unblinding:
E3  Is what appears in the turned-up models rhyme, or a leaning towards one sound anywhere?
E4  Who helps with the used rhymes, with and without the pointer?
E5  At how many line-ends does she have a likely rhyme of her own?
E6  E2 as one number."""
import os

import torch


def main(A, L, G):
    """A the analyze module, L the names of its main(), G the names of report.main()."""
    V, ID, stock, use, rate, ARM, ready = A.V, A.ID, A.stock, L["use"], L["rate"], L["ARM"], G["ready"]
    A.hdr("EXPLORATORY E1, E2 — written before the reading, no effect on the verdict")

    def ends_of(row):
        """A.couplets with the places of the two ends"""
        out, before, cur, clean = [], None, [], True
        for t, c in enumerate(row):
            if t == 0:
                continue
            if c in A.CLOSE:
                if cur:
                    line = ([x for _, x in cur], clean, V[c] if V[c] in "。？！" else "。", cur[-1][0])
                    if before and before[1] and clean and len(before[0]) == len(cur) and 4 <= len(cur) <= 7 \
                            and len(set(before[0]) | set(line[0])) == 2 * len(cur):
                        out.append(("".join(V[x] for x in before[0]) + before[2] + "".join(V[x] for x in line[0]) + line[2],
                                    bool(A.MATE_[before[0][-1]][line[0][-1]]), before[3], line[3]))
                    before = line
                cur, clean = [], True
                if c == 0:
                    before = None
            elif c in A.WORD:
                cur.append((t, c))
            else:
                clean = clean and not cur
        return out

    print("E1. ends the push changed (her first choice was another character)")
    for arm, name in (("PUSHED", f"sheet-pushed-{use:g}"), ("FORCED", "sheet-forced-8")):
        moved, k = {}, 0
        while os.path.exists(os.path.join(A.CACHE, f"arm-{name}-{k}.pt")):
            r = torch.load(os.path.join(A.CACHE, f"arm-{name}-{k}.pt"))
            changed = {(p, t) for p, t, _, a, b in r["rec"].tolist() if a != b}
            for p, row in enumerate(r["ids"].tolist()):
                hit = next((e for e in ends_of(row) if e[1]), None)
                if hit and hit[0] not in moved:
                    moved[hit[0]] = ((p, hit[2]) in changed, (p, hit[3]) in changed)
            k += 1
        if not set(ARM[arm]) <= set(moved):
            A.blocked("E1 does not find the couplets of the sheet")
        cells = {}
        for t in ARM[arm]:
            cells.setdefault(sum(moved[t]), []).append(int(rate[t] == 2))
        for n in sorted(cells):
            print(f"  {arm}, {('neither end', 'one end', 'both ends')[n]} changed: ready {A.share_text(sum(cells[n]), len(cells[n]))}")
        some, none = [x for n, v in cells.items() if n for x in v], cells.get(0, [])
        if none:
            print(f"  {arm}: ready, some end changed minus none {A.tri(A.boot_independent(some, none, 9100))}")

    print("E2. ready by how likely she finds the less likely of the two ends (stock model, ~ + couplet, temperature 1)")
    odds = {}
    for t in {t for k in ("LUCKY", "PUSHED", "FORCED") for t in ARM[k]}:
        ids = stock.encode("~" + t)
        lp = stock.forward(torch.tensor([ids[:-1]]))[0]
        half = len(t) // 2
        odds[t] = min(float(lp[i - 1, ids[i]].exp()) for i in (half - 1, 2 * half - 1))
        assert V[ids[half - 1]] == t[half - 2] and V[ids[2 * half - 1]] == t[-2]
    bins = ((0.05, 1.01, "5% or more"), (0.01, 0.05, "1 to 5%"), (0.002, 0.01, "0.2 to 1%"), (0.0, 0.002, "below 0.2%"))
    print(f"  {'':12s}" + "".join(f"{lab:>18s}" for _, _, lab in bins) + f"{'median':>12s}")
    for k in ("LUCKY", "PUSHED", "FORCED"):
        cells = []
        for lo, hi, _ in bins:
            m = [int(rate[t] == 2) for t in ARM[k] if lo <= odds[t] < hi]
            cells.append(f"{sum(m)} of {len(m)}")
        med = sorted(odds[t] for t in ARM[k])[len(ARM[k]) // 2]
        print(f"  {k:12s}" + "".join(f"{c:>18s}" for c in cells) + f"{100 * med:>11.2f}%")
    every = list(odds)
    cells = []
    for lo, hi, _ in bins:
        m = [int(rate[t] == 2) for t in every if lo <= odds[t] < hi]
        cells.append(f"{sum(m)} of {len(m)}")
    print(f"  {'all':12s}" + "".join(f"{c:>18s}" for c in cells))
    later(A, L, G, odds, bins)


def later(A, L, G, odds, bins):
    V, N, MATES, ROW_, R, S, use, rate, ARM = A.V, A.N, A.MATES, A.ROW_, L["R"], L["S"], L["use"], L["rate"], L["ARM"]
    A.hdr("EXPLORATORY E3 to E6 — written after unblinding, no effect on the verdict")

    def lines_of(row):
        """stanzas as lists of lines, a line as its Chinese characters"""
        out, st, cur = [], [], []
        for c in row[1:]:
            if c in A.CLOSE:
                if cur:
                    st.append(cur)
                cur = []
                if c == 0:
                    if st:
                        out.append(st)
                    st = []
            elif c in A.WORD:
                cur.append(c)
        return out + [st] if st else out

    near = lambda pick: (lambda sts: [(pick(a), pick(b)) for st in sts for a, b in zip(st, st[1:])])  # noqa: E731
    PLACES = [("ends of neighbouring lines", near(lambda ln: ln[-1])),
              ("ends of lines two apart", lambda sts: [(a[-1], b[-1]) for st in sts for a, b in zip(st, st[2:])]),
              ("ends three or more lines apart, same poem",
               lambda sts: [(e[i], e[j]) for e in ([ln[-1] for st in sts for ln in st],) for i in range(len(e)) for j in range(i + 3, len(e))]),
              ("last but one, neighbouring lines", near(lambda ln: ln[-2] if len(ln) > 1 else None)),
              ("first characters, neighbouring lines", near(lambda ln: ln[0])),
              ("next to each other inside a line", lambda sts: [(a, b) for st in sts for ln in st for a, b in zip(ln, ln[1:])])]
    print("E3. pairs of different characters on one rhyme row, share / chance at random pairing, by place; each pair once per poem; 95% intervals")
    arms = ("STOCK", "x2", "x4", "x8")
    print(f"  {'':44s}" + "".join(f"{k:>26s}" for k in arms))
    for label, fn in PLACES:
        cells = []
        for k in arms:
            pk, pa, pb = [], [], []
            for p, row in enumerate(R[k]["ids"].tolist()):
                seen = set()
                for a, b in fn(lines_of(row)):
                    if a is not None and b is not None and a != b and frozenset((a, b)) not in seen:
                        seen.add(frozenset((a, b)))
                        pk.append(p)
                        pa.append(a)
                        pb.append(b)
            pk, pa, pb = torch.tensor(pk), torch.tensor(pa), torch.tensor(pb)
            one = torch.ones(len(pk), dtype=torch.float64)
            zero = lambda *d: torch.zeros(*d, dtype=torch.float64)  # noqa: E731
            s = dict(n=N, PA=zero(N, 384).index_put_((pk, pa), one, accumulate=True), PB=zero(N, 384).index_put_((pk, pb), one, accumulate=True),
                     np=zero(N).index_add_(0, pk, one), rr=zero(N).index_add_(0, pk, MATES[pa, pb].double()))
            sh, ch = A.ratio("rr", "np", s), A.chance_of(s, MATES)
            cells.append(A.tri(A.boot(lambda w: sh(w) / ch(w), N, 9200, 2000), ".2f"))
        print(f"  {label:44s}" + "".join(f"{c:>26s}" for c in cells))

    print("E4. her own odds after three or more different characters on one row in a row, pushed poems (first 500 without the pointer)")
    off = A.full_odds(f"pointer-off-push-{use:g}", R["OFFPUSH"], min(500, N), pointer=False)
    for lab, r, s, full in (("with the pointer", R[use], S[use], G["FULL"][use]), ("pointer off", R["OFFPUSH"], S["OFFPUSH"], off)):
        for kind, word in (("new", "new rhymes"), ("echo", "used rhymes")):
            n, a, c, lf = A.lift(r, s, lambda e: e["run"] >= 3, kind, 9300, 1000, full)
            print(f"  {lab}, {word}: odds {A.pct(a, 2)}, chance {A.pct(c, 2)}, lift {A.tri(lf, '.2f')} ({n:,} line-ends)")

    d, some = G["FULL"]["STOCK"]
    prev = R["STOCK"]["rec"][:len(d), 2]
    best = (d * MATES[prev]).max(1).values
    print(f"E5. line-ends of {some} STOCK poems at which her likeliest rhyme with the line before has at least this chance of her own: "
          + ", ".join(f"{lab} {A.pct(float((best >= th).double().mean()))}" for th, lab in ((0.05, "5%"), (0.01, "1%"), (0.002, "0.2%"))))

    cls = lambda t: next(i for i, (lo, hi, _) in enumerate(bins) if lo <= odds[t] < hi)  # noqa: E731
    Z = {k: torch.zeros(len(ARM[k]), len(bins), dtype=torch.float64) for k in ("LUCKY", "PUSHED", "FORCED")}
    G_ = {k: torch.zeros(len(ARM[k]), len(bins), dtype=torch.float64) for k in Z}
    for k in Z:
        for i, t in enumerate(ARM[k]):
            Z[k][i, cls(t)] = 1
            G_[k][i, cls(t)] = rate[t] == 2
    for k in ("PUSHED", "FORCED"):
        share = lambda w, x: (w @ G_[x]) / (w @ Z[x]).clamp_min(1e-9)  # noqa: E731

        def f(wa, wb):
            both = wa @ Z[k] + wb @ Z["LUCKY"]
            return ((share(wa, k) - share(wb, "LUCKY")) * both).sum(1) / both.sum(1)
        est = float(f(*(torch.ones(1, len(ARM[x]), dtype=torch.float64) for x in (k, "LUCKY")))[0])
        bs = torch.cat([f(a, b) for a, b in zip(A.weights(len(ARM[k]), A.BOOT, 9400), A.weights(len(ARM["LUCKY"]), A.BOOT, 9401))])
        print(f"E6. ready, {k} minus LUCKY inside the four classes of E2: {A.tri((est, *A.q(bs, 0.025, 0.975)))}")
