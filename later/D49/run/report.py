"""D49, the part behind the blind: results, verdict, secondary tables. analyze.py calls main() once ratings.txt and guess.txt exist."""
import gzip
import json
import math
import os
import time
from collections import Counter

import torch

F64 = torch.float64


def main(A, L):
    """A is the analyze module, L the local names of its main()."""
    V, ID, N, stock, W, MATES, ROW_, steer = A.V, A.ID, A.N, A.stock, A.W, A.MATES, A.ROW_, A.steer
    hdr, pct, tri, tri_pct, boot, ratio, paired = A.hdr, A.pct, A.tri, A.tri_pct, A.boot, A.ratio, A.paired
    R, S, LINE, UP, swap, Q0 = L["R"], L["S"], L["LINE"], L["UP"], L["swap"], L["Q0"]
    ARM, rate, guess, b_star, use, seeds = L["ARM"], L["rate"], L["guess"], L["b_star"], L["use"], L["seeds"]
    first_audible, STR = L["first_audible"], A.STRENGTHS
    X = S["STOCK"]
    name = lambda k: k if isinstance(k, str) else f"b = {k:g}"  # noqa: E731
    one = torch.ones(1, N, dtype=F64)

    # ==================================================================================
    hdr(f"ROUTE (a) — the push: {N:,} poems per arm, the same seeds, 95% intervals")
    # ==================================================================================
    some = min(500, N)
    FULL = {"STOCK": A.full_odds("STOCK", R["STOCK"], some), use: A.full_odds(f"push-{use:g}", R[use], N)}
    if use != 8:
        FULL[8] = A.full_odds("push-8", R[8], some)
    d = FULL["STOCK"][0]
    prev = R["STOCK"]["rec"][:len(d), 2]
    own = (d * MATES[prev]).sum(1)
    same = d.gather(1, prev[:, None])[:, 0]
    lift_ = lambda b: math.exp(b / A.TEMP)  # noqa: E731
    pred = {b: float((own * lift_(b) / (own * lift_(b) + 1 - own)).sum() / (1 - same / (own * lift_(b) + 1 - own)).sum())
            for b in (0,) + STR}
    print("rhyme share = neighbouring line-ends that rhyme, among those with different characters. 'If she never helps' = the same bonus put on "
          f"her own odds at the line-ends of {some} STOCK poems")
    print(f"{'arm':10s} {'rhyme share':24s} {'chance':>7s} {'18 classes':>11s} {'if she never helps':>19s} {'same character':>15s} "
          f"{'line-ends changed':>18s} {'pairs':>7s}")
    for k in ("STOCK", "REDRAW") + STR:
        s, (sh, ch, rt) = S[k], LINE[k]
        print(f"{name(k):10s} {tri_pct(sh):24s} {pct(ch):>7s} {pct(float(s['r18'].sum() / s['np'].sum())):>11s} "
              f"{pct(pred[0 if isinstance(k, str) else k]):>19s} {pct(float(s['ns'].sum() / s['na'].sum())):>15s} "
              f"{pct(float(s['changed'].sum() / s['ne'].sum())):>18s} {int(s['np'].sum()):>7,d}")
    print("share / chance: " + ", ".join(f"{name(k)} {tri(LINE[k][2], '.2f')}" for k in ("STOCK", "REDRAW") + STR))
    print(f"a bonus of b multiplies the odds of a rhyme by exp(b / {A.TEMP}): " + ", ".join(f"{b:g} -> x{lift_(b):.4g}" for b in STR))

    def cross(curve, level):
        pts, lg = sorted(curve.items()), lambda p: math.log(p / (1 - p))  # noqa: E731
        for (b0, p0), (b1, p1) in zip(pts, pts[1:]):
            if p0 < level <= p1:
                return b0 + (b1 - b0) * (lg(level) - lg(p0)) / (lg(p1) - lg(p0))
        return float("nan")

    actual = {0: LINE["STOCK"][0][0]} | {b: LINE[b][0][0] for b in STR}
    print(f"b* (lower 95% bound at 50% or more): {b_star}; first audible (lower bound at twice the STOCK share, "
          f"{pct(2 * actual[0])}): {first_audible}")
    print(f"the curve crosses 50% at b = {cross(actual, 0.5):.2f} (if she never helps: {cross(pred, 0.5):.2f}) and twice the STOCK share at b = "
          f"{cross(actual, 2 * actual[0]):.2f} (if she never helps: {cross(pred, 2 * actual[0]):.2f})")
    print(f"her own odds of a rhyme at a line-end of a STOCK poem: mean {pct(float(own.mean()))}, median {pct(float(own.median()))}; "
          f"below 1% at {pct(float((own < 0.01).double().mean()))} of them; {len(own):,} line-ends")
    gaps = {k: sum(e["prev"] >= 0 for w in S[k]["walks"] for e in w) - len(R[k]["rec"]) for k in ("STOCK", use)}
    print(f"line-ends with a line before them that the push cannot reach (a comma or space stands before the closing mark): STOCK {gaps['STOCK']} of "
          f"{int(X['na'].sum())}, {name(use)} {gaps[use]} of {int(S[use]['na'].sum())}; the line before has no rhyme row: STOCK "
          f"{pct(float(X['norow'].sum() / X['na'].sum()))}, {name(use)} {pct(float(S[use]['norow'].sum() / S[use]['na'].sum()))}")

    # ==================================================================================
    hdr("S3 — what the push does to the poems")
    # ==================================================================================
    COLS = [("distinct bigrams", "db", None, ".3f"), ("愛你 per poem", "ai", None, ".3f"), ("~ per poem", "mk", None, ".3f"),
            ("stanza length", "sl", "sc", ".2f"), ("characters per line", "lc", "nl", ".3f"), ("same character as the line before", "ns", "na", ".3f"),
            ("end used before in the stanza", "again", "na", ".3f"), ("characters in dictionary words", "wc", "wn", ".3f"),
            ("line-ends inside a word", "we", "na", ".3f"), ("log-probability of a line-end", "le", "ne", ".3f"),
            ("log-probability of a character", "lpm", None, ".3f")]
    for k in ("STOCK", "REDRAW") + STR + ("OFF", "OFFPUSH", "x2", "x4", "x8"):
        if k not in S:
            S[k] = A.summarize(R[k])
        S[k]["lpm"] = R[k]["lp"].mean(1)
    value = lambda s, a, b: float(s[a].sum() / (s[b].sum() if b else s["n"]))  # noqa: E731
    print(f"{'':34s}" + "".join(f"{(k if isinstance(k, str) else f'{k:g}'):>9s}" for k in ("STOCK", "REDRAW") + STR))
    for label, a, b, f in COLS:
        width = 34 - sum(ord(c) > 0x2E80 for c in label)
        print(f"{label:{width}s}" + "".join(f"{value(S[k], a, b):>9{f}}" for k in ("STOCK", "REDRAW") + STR))
    bars = {"db": 0.014, "mk": 0.1 * value(X, "mk", None), "sl": 0.1 * value(X, "sl", "sc"), "ai": 0.1 * value(X, "ai", None)}

    def change(k, a, b, salt):
        return paired(X, S[k], (a, b), salt, "ratio") if b else paired(X, S[k], a, salt)

    for k in dict.fromkeys((use, 8)):
        print(f"change at {name(k)} against STOCK; 'changed' = interval clear of 0 and past D28's bar, for the four measures that have one")
        for i, (label, a, b, f) in enumerate(COLS):
            c = change(k, a, b, 100 + i)
            real = (c[1] > 0 or c[2] < 0) and abs(c[0]) >= bars[a] if a in bars else None
            width = 34 - sum(ord(ch) > 0x2E80 for ch in label)
            rel = f"  {100 * c[0] / abs(value(X, a, b)):+.1f}% of STOCK"
            print(f"  {label:{width}s} {tri(c):28s}{rel:22s}" + ("" if real is None else f"  bar {bars[a]:.3f}  changed: {real}"))
    c = change(use, "le", "ne", 140)
    print(f"at {name(use)} she finds the line-ends {math.exp(-c[0]):.2f} times less likely than her own, on (geometric) average; at b = 8 "
          f"{math.exp(-change(8, 'le', 'ne', 141)[0]):.2f} times")
    rep = change(use, "db", None, 100)

    # ==================================================================================
    hdr("ROUTE (b) — the rhyme rows turned up, no bonus")
    # ==================================================================================
    D, meaning = W["descriptors"], {"reads": "input", "writes": "output"}
    for side, t in meaning.items():
        part = W[f"{t}.meaning"][:, 96:115] @ D[96:115]
        rest = W[f"{t}.word"] + W[f"{t}.meaning"] @ D - part
        print(f"share of the rhyme rows in the squared size of the vectors she {side} with: "
              + ", ".join(f"x{k} {pct(float((k * part).pow(2).sum() / (rest + k * part).pow(2).sum()))}" for k in (1,) + A.FACTORS))
    print(f"{'arm':6s} {'rhyme share':22s} {'chance':>7s}   {'share / chance':22s} {'swap test: rhymes':24s} {'the character itself':>21s}   {'loss on STOCK poems':28s}")
    held = R["STOCK"]["ids"][:500]
    read = lambda mod: torch.cat([-mod.forward(b[:, :-1]).gather(2, b[:, 1:, None])[..., 0].mean(1) for b in held.split(100)])  # noqa: E731
    base_loss, INSIDE = read(stock), {}
    for k in (1,) + A.FACTORS:
        key = "STOCK" if k == 1 else f"x{k}"
        sh, ch, rt = LINE["STOCK"] if k == 1 else A.rhyme_line(S[key], 10)
        Q = Q0 if k == 1 else swap.read(UP[k])
        sw = swap.boost(Q, "row", 200 + k)
        dl = read(UP[k]) - base_loss if k > 1 else base_loss
        ls = boot(lambda w: w @ dl / w.sum(1), len(dl), 210 + k)
        INSIDE[k] = (sh, ch, rt, sw)
        print(f"x{k:<5d} {tri_pct(sh):22s} {pct(ch):>7s}   {tri(rt, '.2f'):22s} {tri(sw):24s} {swap.itself(Q):>21.2f}   "
              + (f"{ls[0]:.3f} nats per character" if k == 1 else tri(ls)))
    for label, side in (("reading side only", "embed"), ("writing side only", "unembed")):
        for k in (4, 8):
            mod = A.edited()
            setattr(mod, side, getattr(UP[k], side))
            print(f"  swap test, x{k} on the {label}: rhymes {tri(swap.boost(swap.read(mod), 'row', 220))}")
    print("the same measures as for the push:")
    print(f"{'':34s}" + "".join(f"{k:>9s}" for k in ("STOCK", "x2", "x4", "x8")))
    for label, a, b, f in COLS:
        width = 34 - sum(ord(c) > 0x2E80 for c in label)
        print(f"{label:{width}s}" + "".join(f"{value(S[k], a, b):>9{f}}" for k in ("STOCK", "x2", "x4", "x8"))
              + ("   (by its own odds)" if a in ("le", "lpm") else ""))
    for k in ("x2", "x4", "x8"):
        n, a_, c_, lf = A.lift(R[k], S[k], lambda e: True, "new", 230, 400)
        print(f"  {k}: her own odds of ending on a new rhyme {pct(a_, 2)}, chance {pct(c_, 2)}, lift {tri(lf, '.2f')} ({n:,} line-ends)")
    tops = {k: Counter(e["end"] for w in S[k]["walks"] for e in w).most_common(8) for k in ("STOCK", "x2", "x4", "x8")}
    for k, t in tops.items():
        tot = sum(len(w) for w in S[k]["walks"])
        print(f"  commonest line-ends {k:6s}" + "  ".join(f"{V[i]} {pct(c / tot)}" for i, c in t))

    # ==================================================================================
    hdr("P3 AND S5 — does she join in? Her own odds, before any bonus, by how long the rhyme has been running")
    # ==================================================================================
    P3 = {}
    for i, k in enumerate(dict.fromkeys((use, 8))):
        n, a_, c_, lf = A.lift(R[k], S[k], lambda e: e["run"] >= 3, "new", 300 + i, A.REBUILD, FULL[k])
        P3[k] = lf
        print(f"{name(k)}, three or more different characters on one row in a row: chance of another new one {pct(a_, 2)}, by chance {pct(c_, 2)}, "
              f"lift {tri(lf, '.2f')} ({n:,} line-ends)")
    print("poems used: " + ", ".join(f"{name(k)} {FULL[k][1]:,}" for k in FULL))
    print("by length of the running rhyme (1 = nothing has rhymed yet); new = not yet a line-end in this poem, used = already one, the line before left out")
    print(f"{'arm':8s} {'length':>7s} {'line-ends':>10s}   {'new: odds':>9s} {'chance':>7s}  {'lift':20s}   {'used: odds':>10s} {'chance':>7s}  {'lift':20s}")
    for k in dict.fromkeys(("STOCK", use, 8)):
        for lab, pick in (("1", lambda e: e["run"] == 1), ("2", lambda e: e["run"] == 2), ("3", lambda e: e["run"] == 3),
                          ("4", lambda e: e["run"] == 4), ("5+", lambda e: e["run"] >= 5)):
            n, a_, c_, lf = A.lift(R[k], S[k], pick, "new", 310, 400, FULL[k])
            n2, a2, c2, l2 = A.lift(R[k], S[k], pick, "echo", 311, 400, FULL[k])
            if n >= 20:
                print(f"{name(k):8s} {lab:>7s} {n:>10,d}   {pct(a_, 2):>9s} {pct(c_, 2):>7s}  {tri(lf, '.2f'):20s}   {pct(a2, 2):>10s} {pct(c2, 2):>7s}  "
                      + (tri(l2, ".2f") if c2 > 0 else "-"))

    # ==================================================================================
    hdr("BLIND READ — D24's scale: 2 ready, 1 almost, 0 broken")
    # ==================================================================================
    ready = {k: [int(rate[t] == 2) for t in v] for k, v in ARM.items()}
    conf = {}
    by_len = {}
    for t in rate:
        by_len.setdefault(len(t), []).append(t)
    for group in by_len.values():
        ids = torch.tensor([stock.encode("~" + t) for t in group])
        lp = stock.forward(ids[:, :-1]).gather(2, ids[:, 1:, None])[..., 0]
        conf |= dict(zip(group, lp.mean(1).exp().tolist()))
    print(f"{'arm':10s} {'ready':38s} {'almost':>7s} {'broken':>7s} {'mean mark':>10s} {'her confidence':>15s} {'poems looked at':>16s}")
    for k, v in ARM.items():
        m = [rate[t] for t in v]
        print(f"{k:10s} {A.share_text(m.count(2), len(m)):38s} {m.count(1):>7d} {m.count(0):>7d} {sum(m) / len(m):>10.3f} "
              f"{sum(conf[t] for t in v) / len(v):>15.3f} {L['looked'][k]:>16,d}")
    diff = {}
    for a, b in (("PUSHED", "LUCKY"), ("FORCED", "LUCKY"), ("FORCED", "PUSHED"), ("LUCKY", "PLAIN"), ("TURNED UP", "PLAIN")):
        diff[a, b] = A.boot_independent(ready[a], ready[b])
        bad = A.boot_independent([int(rate[t] == 0) for t in ARM[a]], [int(rate[t] == 0) for t in ARM[b]], 9001)
        print(f"ready, {a} minus {b}: {tri(diff[a, b])}; broken: {tri(bad)}")
    print(f"couplets both LUCKY and PUSHED: {len(set(ARM['LUCKY']) & set(ARM['PUSHED']))}; of the {len(ARM['TURNED UP'])} TURNED UP couplets "
          f"{sum(MATES[ID[t[len(t) // 2 - 2]], ID[t[-2]]].item() for t in ARM['TURNED UP'])} rhyme")
    ends = lambda t: (t[len(t) // 2 - 2], t[-2])  # noqa: E731
    part = lambda t: sum(c in A.PARTICLES for c in ends(t))  # noqa: E731
    for k in ("LUCKY", "PUSHED", "FORCED"):
        cells = []
        for lab, test in (("no particle at the ends", lambda t: part(t) == 0), ("one", lambda t: part(t) == 1), ("two", lambda t: part(t) == 2)):
            m = [r for t, r in zip(ARM[k], ready[k]) if test(t)]
            cells.append(f"{lab} {sum(m)} of {len(m)}")
        print(f"  {k}: ready with " + ", ".join(cells))
    for k in ("LUCKY", "PUSHED", "FORCED"):
        order = sorted(ARM[k], key=lambda t: (-conf[t], t))
        half = len(order) // 2
        print(f"  {k}: ready in the half she is surer of {sum(rate[t] == 2 for t in order[:half])} of {half}, in the other half "
              f"{sum(rate[t] == 2 for t in order[half:])} of {len(order) - half}")
    right = [(g == "p") == (t in set(ARM["PUSHED"])) for t, g in guess.items()]
    print(f"S11 the guess test, pushed or lucky: right {A.share_text(sum(right), len(right))}")
    for g, lab in (("p", "pushed"), ("l", "lucky")):
        m = [t for t, x in guess.items() if x == g]
        print(f"  guessed {lab}: {len(m)}, of these ready {sum(rate[t] == 2 for t in m)}")

    # ==================================================================================
    hdr("VERDICT (rules from PREREG.md)")
    # ==================================================================================
    sense = diff["PUSHED", "LUCKY"]
    P1 = b_star is not None and sense[1] > A.SENSE_BAR and rep[1] > A.REPEAT_BAR
    print(f"P1  b* exists: {b_star is not None}; sense, lower end {sense[1]:+.3f} above {A.SENSE_BAR}: {sense[1] > A.SENSE_BAR}; distinct bigrams, lower end "
          f"{rep[1]:+.3f} above {A.REPEAT_BAR}: {rep[1] > A.REPEAT_BAR} -> {P1}")
    P2 = all(INSIDE[k][2][2] < A.INSIDE_BAR and INSIDE[k][3][2] < A.INSIDE_BAR for k in (2, 4))
    print("P2  " + "; ".join(f"x{k}: share / chance, upper end {INSIDE[k][2][2]:.2f}, swap test, upper end {INSIDE[k][3][2]:.3f}" for k in (2, 4))
          + f", all below {A.INSIDE_BAR} -> {P2}")
    P3_ = all(v[2] < A.INSIDE_BAR for v in P3.values())
    print("P3  lift, upper end " + ", ".join(f"{name(k)}: {v[2]:.2f}" for k, v in P3.items()) + f", all below {A.INSIDE_BAR} -> {P3_}")
    opened = any(INSIDE[k][0][1] >= A.AUDIBLE and INSIDE[k][2][1] >= A.OPEN_BAR for k in (2, 4))
    print(f"rhyme appears from inside (share at least 12.4% and at least twice chance, lower ends, at x2 or x4): {opened}")
    verdict = "REFUTED" if opened or b_star is None else "SUPPORTED" if P1 and P2 and P3_ else "PARTIALLY SUPPORTED"
    print(f"VERDICT on 'rhyme comes only from outside': {verdict} ({P1 + P2 + P3_} of 3 predictions hold)")

    # ==================================================================================
    hdr("S4 — what she rhymes on")
    # ==================================================================================
    for k in dict.fromkeys(("STOCK", use, 8)):
        hits = Counter({p: c for p, c in S[k]["pairs"].items() if MATES[p[0], p[1]]})
        tot = sum(hits.values())
        rows = Counter()
        for (a, _), c in hits.items():
            rows[ROW_[a]] += c
        both = sum(c for (a, b), c in hits.items() if V[a] in A.PARTICLES and V[b] in A.PARTICLES)
        print(f"{name(k)}: {tot:,} rhymes; both ends particles {pct(both / tot)}; rows " + ", ".join(
            f"{A.ROWNAME[r]} {pct(c / tot)}" for r, c in rows.most_common(8)))
        sets = Counter()
        for (a, b), c in hits.items():
            sets["".join(sorted((V[a], V[b]), key=lambda x: ID[x]))] += c
        print("  commonest pairs, either order: " + "  ".join(f"{p} {c}" for p, c in sets.most_common(14)))
        s = S[k]
        longest = Counter()
        for w in s["walks"]:
            for e in w:
                longest[min(e["run"], 5)] += e["prev"] >= 0
        print(f"  stanzas of three or more lines that rhyme from line to line throughout: {int(s['through'].sum())} of {int(s['st3'].sum())} = "
              f"{pct(float(s['through'].sum() / s['st3'].sum()))}; poems with at least one {int((s['through'] > 0).sum())} of {s['n']}")

    # ==================================================================================
    hdr("S7 — the push with the pointer off (option B writes scrolls that way)")
    # ==================================================================================
    OFF = {k: A.rhyme_line(S[k], 10) for k in ("OFF", "OFFPUSH")}
    for k, lab in (("OFF", "pointer off, no push"), ("OFFPUSH", f"pointer off, {name(use)}")):
        sh, ch, rt = OFF[k]
        print(f"{lab:28s} rhyme share {tri_pct(sh)}, chance {pct(ch)}; same character {pct(value(S[k], 'ns', 'na'))}; distinct bigrams {value(S[k], 'db', None):.3f}; "
              f"~ per poem {value(S[k], 'mk', None):.3f}; 愛你 {value(S[k], 'ai', None):.3f}; in dictionary words {value(S[k], 'wc', 'wn'):.3f}")

    # ==================================================================================
    hdr("S8 — option B: push, or write more and choose?")
    # ==================================================================================
    off_saved, again = [], 0
    for path, first in (("20261224-wave6-D47/poems-fresh-off.jsonl.gz", 4700001), ("20261224-wave5-D42/poems-off.jsonl.gz", 4200001),
                        ("20261224-wave5-D42/poems-fresh-off.jsonl.gz", 4210001)):
        with gzip.open(os.path.join(A.RUNS, path), "rt", encoding="utf8") as f:
            texts = [json.loads(ln) for ln in f][:A.N_SAVED]
        k = [0, 1, 2, len(texts) - 1]
        again += sum(stock.decode(x) == texts[i] for i, x in zip(k, steer.write(stock, [first + i for i in k], MATES, pointer=False)["ids"].tolist()))
        off_saved += [[ID[c] for c in t] for t in texts]
    print(f"saved pointer-off poems of D47 and D42 written again: {again} of 12 identical")
    clock = {}
    for lab, kw in (("plain", {}), ("pushed", dict(push=float(use)))):
        t0 = time.time()
        steer.write(stock, seeds[:200], MATES, **kw)
        clock[lab] = 1000 * (time.time() - t0) / len(seeds[:200])
    print(f"writing one poem here and now: plain {clock['plain']:.1f} ms, pushed {clock['pushed']:.1f} ms")
    print(f"{'poems':34s} {'number':>7s} {'clean couplets':>15s} {'that rhyme':>11s} {'ready share':>12s} {'ready rhymes':>13s} {'per CPU minute':>15s}   (couplets per 100 poems)")
    share = {k: sum(v) / len(v) for k, v in ready.items()}
    for lab, rows, r, ms in (("plain, choose (LUCKY)", L["saved"], "LUCKY", "plain"), (f"pushed, {name(use)} (PUSHED)", L["pushed_rows"], "PUSHED", "pushed"),
                             ("forced, b = 8 (FORCED)", L["forced_rows"], "FORCED", "pushed"), ("plain, pointer off", off_saved, None, "plain"),
                             (f"pushed, {name(use)}, pointer off", R["OFFPUSH"]["ids"].tolist(), None, "pushed")):
        cs = [c for row in rows for c in A.couplets(row)]
        n_r = 100 * sum(x for _, x in cs) / len(rows)
        tail = f"{share[r]:>12.3f} {n_r * share[r]:>13.2f} {600 * n_r * share[r] / clock[ms]:>15.0f}" if r else f"{'not read':>12s}"
        print(f"{lab:34s} {len(rows):>7,d} {100 * len(cs) / len(rows):>15.2f} {n_r:>11.2f} {tail}")
    good = sorted({t for k in ("LUCKY", "PUSHED", "FORCED") for t in ARM[k] if rate[t] == 2}, key=lambda t: (ROW_[ID[t[-2]]], -conf[t]))
    with open(os.path.join(A.OUT, "rhymed-couplets.txt"), "w", encoding="utf8") as f:
        f.write("# Rhyming couplets by the Daughter that the reader of D49 (a language model) marked 'ready', by rhyme, her surest first.\n"
                "# lucky = she rhymed by chance; pushed / forced = with a bonus of b* / 8 logits on rhymes at the end of the line. Non-commercial use only.\n")
        for t in good:
            f.write(f"{A.ROWNAME[ROW_[ID[t[-2]]]]}\t{t}\t{'+'.join(k.lower() for k in ('LUCKY', 'PUSHED', 'FORCED') if t in ARM[k])}\n")
    print(f"rhymed-couplets.txt: {len(good)} rhyming couplets marked ready, on {len({ROW_[ID[t[-2]]] for t in good})} of the 19 rhymes")

    # ==================================================================================
    hdr("S9 — commas and spaces end lines too")
    # ==================================================================================
    for k in dict.fromkeys(("STOCK", use, 8)):
        s = A.summarize(dict(ids=R[k]["ids"]), A.SOFT)
        sh, ch, rt = A.rhyme_line(s, 11)
        print(f"{name(k)}: rhyme share {tri_pct(sh)}, chance {pct(ch)}, {int(s['np'].sum()):,} pairs")

    # ==================================================================================
    hdr("THE EXAMPLE AND TWO MORE — the lowest seeds, whatever they look like")
    # ==================================================================================
    for i in range(3):
        for k in dict.fromkeys(("STOCK", use, 8)):
            row = R[k]["ids"][i].tolist()
            chain = " ".join(V[e["end"]] + ("*" if e["prev"] >= 0 and MATES[e["prev"], e["end"]] else "") + ("|" if j + 1 < len(w) and w[j + 1]["prev"] < 0 else "")
                             for w in (S[k]["walks"][i],) for j, e in enumerate(w))
            print(f"seed {seeds[i]} {name(k):6s} {A.show(stock.decode(row))}\n{'':20s} line-ends (* rhymes with the one before, | stanza ends): {chain}")
    print("\nx4, seeds " + ", ".join(str(s) for s in seeds[:3]))
    for i in range(3):
        print(f"  {A.show(stock.decode(R['x4']['ids'][i].tolist()))}")

    # ==================================================================================
    hdr("THE SHEET UNBLINDED — mark, couplet, her confidence")
    # ==================================================================================
    for k, v in ARM.items():
        print(f"{k}")
        for i in range(0, len(v), 5):
            print("  " + "   ".join(f"{rate[t]} {t} {conf[t]:.3f}" for t in v[i:i + 5]))

    extra = os.path.join(A.RUN, "extra.py")
    if os.path.exists(extra):
        import extra as E                                        # print-only additions, see PREREG deviations
        E.main(A, L, dict(locals()))
