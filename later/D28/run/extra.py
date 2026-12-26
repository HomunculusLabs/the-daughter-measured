"""D28, additions after the first complete run (PREREG.md, Deviations). Exploratory, no effect on the verdict.

analyze.py calls main() at its end. Run alone, it reads the cached poems and prints only this section.
"""
import json
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402

F64 = torch.float64


def main(A, X, Y, ALT, bare, held):
    """A is the analyze module; X, Y, ALT the summarized poems; bare the model without the sheet."""
    V, CH, NCH, W, D = A.V, A.CH, A.NCH, A.W, A.D
    TAGS, SND, stock, show, q = A.TAGS, A.SND, A.stock, A.show, A.q
    SIGNS = [i for i in range(384) if i not in A.CI and i != 1]
    A.hdr("EXPLORATORY — added after the first run, no effect on the verdict")

    def on_text(mod):
        """The model reads the intact poems: average chance of every character as she would sample it
        (temperature 0.85, ＊ blocked), and the average entropy in bits (temperature 1)."""
        p, h, n = torch.zeros(384, dtype=F64), 0.0, 0
        for b in held.split(125):
            lp = mod.forward(b[:, :-1])
            h += float(torch.special.entr(lp.exp()).sum()) / 0.6931471805599453
            lp = lp.clone()
            lp[..., 1] = -torch.inf
            p += (lp / A.TEMP).softmax(-1).sum((0, 1))
            n += lp.shape[0] * lp.shape[1]
        return p / n, h / n

    base_p, base_h = on_text(stock)
    models = {"no sheet": bare}
    for name, a, b in A.BLOCKS:
        models["rows " + name] = A.edited(A.zero_rows(slice(a, b)))
    models["rows 115-127, the rest"] = A.edited(A.zero_rows(slice(115, 128)))
    read = {k: on_text(m) for k, m in models.items()}

    # ---------- E1 ----------
    print("E1. do characters that rhyme move together? both models read the same 1,000 intact poems")
    sheet = {}
    for ln in open(os.path.join(A.D15, "sheet.tsv"), encoding="utf8"):
        if not ln.startswith("# "):
            c = ln.rstrip("\n").split("\t")
            sheet[{"⏎": "\n", "␣": " "}.get(c[0], c[0])] = {int(r): float(v) for r, v in (x.split(":") for x in c[3].split())}
    own = torch.tensor([max((r for r in sheet[V[i]] if 96 <= r <= 114), key=lambda r: sheet[V[i]][r]) for i in CH])
    code = lambda key: torch.tensor([sorted({A.PY[V[i]][key] for i in CH}, key=str).index(A.PY[V[i]][key]) for i in CH])  # noqa: E731
    labels = {"rhyme row (19)": own - 96, "first consonant (22)": code("ini"), "tone (5)": code("tone")}

    def explained(lab, y, w):
        """Weighted share of the variance of y between the groups of lab."""
        k = int(lab.max()) + 1
        y = y - (w @ y) / w.sum()
        ws = torch.zeros(k, dtype=F64).index_add_(0, lab, w)
        s = torch.zeros(k, dtype=F64).index_add_(0, lab, w * y)
        return float((s.pow(2) / ws.clamp_min(1e-300)).sum() / (w * y.pow(2)).sum())

    def test(shift, w, lab, salt, reps=2000):
        g = A.gen(salt)
        nul = torch.tensor([explained(lab[torch.randperm(NCH, generator=g)], shift, w) for _ in range(reps)])
        e = explained(lab, shift, w)
        return e, float(nul.mean()), float((1 + (nul >= e).sum()) / (1 + reps))

    even = torch.ones(NCH, dtype=F64)
    shifts = {k: (read[k][0][CH] / base_p[CH]).log() for k in ("no sheet", "rows 96-114 the rhymes", "rows 115-127, the rest")}
    for k, sh in shifts.items():
        print(f"  {k}: typical shift of a character {100 * float(sh.pow(2).mean().sqrt()):.1f}%; share of the variance explained")
        for j, (ln, lab) in enumerate(labels.items()):
            e, mu, p = test(sh, even, lab, 7000 + j)
            e2, mu2, p2 = test(sh, base_p[CH], lab, 7000 + j)
            print(f"    by {ln:21s} {e:.3f} (shuffled {mu:.3f}, p {p:.4f}); characters weighted by use {e2:.3f} (shuffled {mu2:.3f}, p {p2:.4f})")
    sz, goal, got = TAGS.pow(2).sum(1), float(SND.pow(2).sum()), []
    for k in range(10):                                         # the first 10 ROWS controls, drawn as in analyze.py
        order = torch.randperm(96, generator=A.gen(5000 + k))
        rows = order[:int((sz[order].cumsum(0) - goal).abs().argmin()) + 1]
        sh = (on_text(A.edited(A.zero_rows(rows)))[0][CH] / base_p[CH]).log()
        got.append(test(sh, even, labels["rhyme row (19)"], 7100 + k, 500))
    print(f"  the first 10 ROWS controls, by rhyme row: {min(g[0] for g in got):.3f} to {max(g[0] for g in got):.3f} "
          f"(shuffled {sum(g[1] for g in got) / 10:.3f}); p below 0.05 in {sum(g[2] < 0.05 for g in got)} of 10")

    # ---------- E2 ----------
    print(f"E2. the same in the poems themselves, {X['n']:,} per condition: share of her text by rhyme row, against intact; 99% intervals")
    G = torch.zeros(384, 19, dtype=F64)
    G[torch.tensor(CH), own - 96] = 1
    xs, conds = X["A"] @ G, {"no sheet": Y, "only the rhymes gone": ALT["NORHYME"], "only the rest gone": ALT["NOREST"]}
    tab = {}
    for name, S in conds.items():
        ys = S["A"] @ G
        bs = torch.cat([((w @ ys) / (w @ xs)).log() for w in A.weights(X["n"], 4000, 7200)])
        lo, hi = torch.quantile(bs, torch.tensor([0.005, 0.995], dtype=F64), dim=0)
        tab[name] = ((ys.sum(0) / xs.sum(0)), lo.exp(), hi.exp())
    order = torch.argsort((tab["no sheet"][0].log()).abs(), descending=True).tolist()
    names = ("a", "e/uo", "ie/üe", "i", "-i", "ü", "u", "ai", "ei", "an", "ian", "en", "in", "ang", "eng", "ing", "ong", "ao", "ou")
    print(f"  {'row':>3s} {'rhyme':6s} {'share':>6s}   " + "   ".join(f"{n:26s}" for n in conds) + "   its most used characters")
    for r in order:
        mem = sorted((i for k, i in enumerate(CH) if int(own[k]) == r + 96), key=lambda i: -float(X["A"][:, i].sum()))[:8]
        print(f"  {r + 96:3d} {names[r]:6s} {100 * float(xs[:, r].sum() / X['A'].sum()):5.1f}%   " + "   ".join(
            f"{f'x{float(t[0][r]):.2f} [{float(t[1][r]):.2f}, {float(t[2][r]):.2f}]':26s}" for t in tab.values()) + "   " + "".join(V[i] for i in mem))
    clear = {n: int(((t[1] > 1) | (t[2] < 1)).sum()) for n, t in tab.items()}
    print("  rows whose interval is clear of 1: " + ", ".join(f"{n} {k} of 19" for n, k in clear.items()))
    a, b, c = (t[0].log() for t in tab.values())
    print(f"  correlation of the 19 changes with those of no sheet: only the rhymes gone {A_corr(a, b):+.2f}, only the rest gone {A_corr(a, c):+.2f}")
    sg = lambda S: S["A"][:, SIGNS].sum(1) / A.LEN  # noqa: E731
    bs = torch.cat([w @ (sg(Y) - sg(X)) / X["n"] for w in A.weights(X["n"], 2000, 7300)])
    lo, hi = q(bs, 0.025, 0.975)
    print(f"  signs (~ 。 ， ⏎ …) in her text: intact {100 * float(sg(X).mean()):.1f}%, no sheet {100 * float(sg(Y).mean()):.1f}%, change "
          f"{100 * float((sg(Y) - sg(X)).mean()):+.2f} points [{100 * lo:+.2f}, {100 * hi:+.2f}]")

    # ---------- E3 ----------
    print("E3. on the same text (the intact poems), before she writes anything different")
    print(f"  {'':44s} {'~ per poem':>10s} {'signs':>7s} {'entropy':>8s}")
    line = lambda p, h: (A.LEN * float(p[0]), 100 * float(p[SIGNS].sum()), h)  # noqa: E731
    b0 = line(base_p, base_h)
    print(f"  {'intact':44s} {b0[0]:10.3f} {b0[1]:6.1f}% {b0[2]:8.3f}")
    for k, (p, h) in read.items():
        z = line(p, h)
        print(f"  {k:44s} {z[0] - b0[0]:+10.3f} {z[1] - b0[1]:+6.1f}  {z[2] - b0[2]:+8.3f}")
    e_same, e_free = read["no sheet"][1] - base_h, float((Y["en"] - X["en"]).mean())
    print(f"  entropy: {e_same:+.3f} of the {e_free:+.3f} bits is there on the same text, {e_free - e_same:+.3f} comes with what she then writes")

    # ---------- E4 ----------
    print("E4. does the sheet help with characters that are merely close in the tag rows?")
    U = TAGS[:, CH].T / TAGS[:, CH].T.norm(dim=1, keepdim=True)
    near = (U @ U.T - 2 * torch.eye(NCH, dtype=F64)).max(1).values
    d = (A.written(stock, held) - A.written(bare, held)).flatten()
    tgt = held[:, 1:].flatten()
    cnt = torch.bincount(tgt, minlength=384).double()[CH]
    extra = torch.zeros(384, dtype=F64).index_add_(0, tgt, d)[CH] / cnt.clamp_min(1)
    use = cnt >= 20
    rk = lambda x: torch.unique(x, return_inverse=True, return_counts=True)  # noqa: E731

    def ranks(x):
        _, inv, c = rk(x)
        return (c.cumsum(0).double() - (c.double() - 1) / 2)[inv]

    r1, r2 = ranks(near[use]), ranks(extra[use])
    rho, g = A_corr(r1, r2), A.gen(7400)
    nul = torch.tensor([A_corr(r1, r2[torch.randperm(len(r2), generator=g)]) for _ in range(2000)], dtype=F64)
    lo, hi = q(nul, 0.025, 0.975)
    print(f"  {int(use.sum())} characters, rank correlation of extra loss per occurrence with closeness to the nearest neighbour {rho:+.3f} "
          f"(shuffles {lo:+.3f} to {hi:+.3f})")
    od = [k for k in torch.argsort(extra, descending=True).tolist() if bool(use[k])]
    print("  most extra loss per occurrence: " + "  ".join(f"{V[CH[k]]} {float(extra[k]):+.2f}" for k in od[:10]))
    print("  least: " + "  ".join(f"{V[CH[k]]} {float(extra[k]):+.2f}" for k in od[-10:]))
    ordinary(A, X)
    agents_text(A, bare)


def ordinary(A, X):
    """E5: how many of the random pieces move her past the same bars, at 1,000 seeds each."""
    ctl = json.load(open(os.path.join(A.CACHE, "controls.json")))
    ef = torch.tensor([r["eff"] for r in ctl], dtype=F64)
    lx = A.level(X)
    bars = [0.005, 0.1 * lx[0], 0.1 * lx[1], 0.014, 0.035, 0.005]
    print(f"E5. how ordinary is that? random pieces of the same size that move her past the same bar, of {len(ctl)}")
    for j, name in enumerate(A.MEASURES):
        up, dn = int((ef[:, j] >= bars[j]).sum()), int((ef[:, j] <= -bars[j]).sum())
        print(f"  {name:28s} {up + dn} of {len(ctl)}" + ("" if j in (0, 5) else f"  ({up} up, {dn} down)"))
    ls = [r["loss"] for r in ctl]
    print(f"  every piece costs something: loss from {min(ls):+.4f} to {max(ls):+.4f}")
    print(f"  the sheet is {100 * float(A.SND.pow(2).sum() / A.D.pow(2).sum()):.1f}% of the table's squared size")


def agents_text(A, bare):
    """E6: the Chinese the agents wrote, as quoted in OpenAI's report. List and rules are D18's (blog_texts.tsv):
    a ~ in front of every passage, unknown characters read as ＊ and not scored."""
    path = os.path.join(A.LANE, "runs", "20261224-wave3-D18", "blog_texts.tsv")
    rows = [ln.rstrip("\n").split("\t") for ln in open(path, encoding="utf8") if ln.strip() and not ln.startswith("#")]
    texts = [A.stock.encode("~" + r[4].replace("⏎", "\n")) for r in rows if r[1] in ("verse", "message")]
    n = torch.tensor([sum(c != 1 for c in t[1:]) for t in texts], dtype=F64)

    def loss(mod):
        out = []
        for t in texts:
            lp = mod.forward(torch.tensor([t[:-1]]))[0]
            out.append(-sum(float(lp[k, c]) for k, c in enumerate(t[1:]) if c != 1))
        return torch.tensor(out, dtype=F64)

    base = loss(A.stock)
    print(f"E6. text neither model wrote: {len(texts)} passages by the agents, quoted in OpenAI's report (D18's list), "
          f"{int(n.sum())} characters, intact loss {float(base.sum() / n.sum()):.3f} (D18: 682, 3.385)")
    for name, mod in (("no sheet", bare), ("without all 128 rows", A.edited(A.zero_tensors("descriptors"))),
                      ("without her own vectors", A.edited(A.zero_tensors("input.word", "output.word")))):
        d = loss(mod) - base
        bs = torch.cat([(w @ d) / (w @ n) for w in A.weights(len(texts), 4000, 7500)])
        lo, hi = A.q(bs, 0.025, 0.975)
        print(f"  {name:26s} {float(d.sum() / n.sum()):+.3f}  [{lo:+.3f}, {hi:+.3f}] over passages; worse on {int((d > 0).sum())} of {len(texts)}")
    sz, goal, got = A.TAGS.pow(2).sum(1), float(A.SND.pow(2).sum()), []
    for k in range(40):                                         # the 40 ROWS controls, drawn as in analyze.py
        order = torch.randperm(96, generator=A.gen(5000 + k))
        rows_ = order[:int((sz[order].cumsum(0) - goal).abs().argmin()) + 1]
        got.append(float((loss(A.edited(A.zero_rows(rows_))) - base).sum() / n.sum()))
    g = torch.tensor(got, dtype=F64)
    print(f"  the 40 ROWS controls on the same text: mean {float(g.mean()):+.3f}, from {float(g.min()):+.3f} to {float(g.max()):+.3f}")


def A_corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    import analyze as A
    sd = list(range(A.FIRST, A.FIRST + A.N))
    clone, bare_ = A.edited(), A.edited(A.zero_rows(A.SHEET_ROWS))
    X_, Y_ = (A.summarize(A.corpus(n, m, sd)) for n, m in (("INTACT", clone), ("NOSHEET", bare_)))
    ALT_ = {n: A.summarize(A.corpus(n, A.edited(A.zero_rows(s)), sd)) for n, s in (("NORHYME", slice(96, 115)), ("NOREST", slice(115, 128)))}
    main(A, X_, Y_, ALT_, bare_, X_["ids"][:A.NH])
