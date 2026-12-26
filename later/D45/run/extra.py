"""D45, exploratory part: E0-E6 of PREREG.md (entry after the main run), on 4,000 new poems.

  nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python extra.py 2>/dev/null | tee -a output.txt

Definitions (models, voices, measures, writer) are those of analyze.py: its text up to the first section is executed here.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
code = open(os.path.join(HERE, "analyze.py"), encoding="utf8").read()
code = code[:code.index('hdr("GATES")')]
exec(compile(code[:code.rindex("# =====")], os.path.join(HERE, "analyze.py"), "exec"), globals())

SEEDS = list(range(4502001, 4506001))
N = len(SEEDS)
DRAWS = draws(N, 10)
PROGRESS = os.path.join(HERE, "progress-extra.log")

hdr("EXPLORATORY, E0-E6 (guesses logged in PREREG.md before the run; no weight in the verdict)")
assert sha256() == SHA
X = torch.cat([write(m, SEEDS[i:i + 500]) for i in range(0, N, 500)])
with open(os.path.join(HERE, "corpus-fresh.txt.gz"), "wb") as raw_, gzip.GzipFile(filename="", fileobj=raw_, mode="wb", mtime=0) as f:
    for r in X.tolist():
        f.write((m.decode(r).replace("\n", "⏎") + "\n").encode("utf8"))
probe = [round(i * (N - 1) / 11) for i in range(12)]
print(f"{N:,} new poems, seeds {SEEDS[0]}..{SEEDS[-1]}; {sum(m.decode(X[k].tolist()) == poem(m, SEEDS[k]) for k in probe)} of 12 checked against stock generate() are the same")
log(f"{N} poems written")

count = (W["bias"][0] - W["bias"][0].min()).exp().round() - 1
LN = (count + 1).log()                                                # ln(count + 1) of every character
READ, WROTE, PLACE = X[:, :-1], X[:, 1:], places(X)
STEP = torch.arange(LEN).expand(N, LEN)
S = {}


def put(name, k, v):
    S.setdefault(name, torch.zeros(N, LEN, dtype=F64))[k:k + len(v)] = v


for k in range(0, N, CHUNK):
    ids = X[k:k + CHUNK]
    w = ids[:, 1:, None]
    R = {name: read(d, ids[:, :-1]) for name, d in FOUR.items()}
    M, q, H, lab, lv = measure(R)
    for name in ("v census", "muted", "copied", "D(u)", "D(c)", "D(p0)", "driven"):
        put(name, k, M[name])
    put("label", k, lab.gather(2, w)[..., 0])
    for j, p in enumerate(PARTS):
        put("h " + p, k, H[..., j].gather(2, w)[..., 0])
    lvs = {p: vocab_only(R[p]) for p in PARTS}
    Hv = torch.stack([lv - lvs[p] for p in PARTS], -1)
    put("label muted", k, label(Hv).gather(2, w)[..., 0])
    for j, p in enumerate(PARTS):
        put("hv " + p, k, Hv[..., j].gather(2, w)[..., 0])
    du, dr, dc, d0 = carried(lv, lvs["census"])
    for name, v in (("D(u) muted", du), ("driven muted", dr), ("D(c) muted", dc), ("D(p0) muted", d0)):
        put(name, k, v)
    # E6: how common are the words on offer? (words only: mass and mass x ln(count + 1))
    p, p0, c0 = R["intact"][0].exp(), R["census"][0].exp(), R["census"][1]
    for name, mass in (("her odds", p), ("without census", p0), ("copies", c0), ("vocabulary", (p0 - c0).clamp_min(0))):
        put("mass " + name, k, mass[..., WORDS].sum(-1))
        put("ln " + name, k, mass[..., WORDS] @ LN[WORDS])
    put("copied without census", k, c0.sum(-1))
    if (k // CHUNK) % 20 == 19:
        log(f"   scored {k + CHUNK} of {N} poems")

LAB, LABM = S["label"].long() == CENSUS, S["label muted"].long() == CENSUS
ONE, LATER, ALL = PLACE == 1, PLACE >= 6, torch.ones(N, LEN, dtype=torch.bool)
wordz = ~IS_SIGN[WROTE]
of = lambda x, z: mean_at(x.double(), z)  # noqa: E731


def make_pairs(open_ok, run_ok, salt):
    """One opening per poem (step 5..79) and a partner poem at the same step, as in analyze.py; open_ok, run_ok [N, 80] by step."""
    g, chosen, out = rng(salt), [], []
    unused = torch.ones(N, dtype=torch.bool)
    for k in range(N):
        at = open_ok[k, 5:].nonzero()[:, 0] + 5
        if len(at):
            chosen.append((k, int(at[torch.randint(len(at), (1,), generator=g)])))
    for i in torch.randperm(len(chosen), generator=g).tolist():
        k, t = chosen[i]
        ok = run_ok[:, t] & unused
        ok[k] = False
        ok = ok.nonzero()[:, 0]
        if len(ok):                                                   # no partner left: the pair is dropped
            k2 = int(ok[torch.randint(len(ok), (1,), generator=g)])
            unused[k2] = False
            out.append((k, t, k2))
    return sorted(out)


def swap(s, c):
    s = s.clone()
    s[-1] = c
    return s


def arms(pairs):
    op, rn = [X[k, :t + 1] for k, t, _ in pairs], [X[k2, :t + 1] for _, t, k2 in pairs]
    out = {}
    for name, seqs in {"OPEN": op, "OPEN⏎": [swap(s, BREAK) for s in op], "RUN": rn, "RUN~": [swap(s, TILDE) for s in rn], "RUN⏎": [swap(s, BREAK) for s in rn]}.items():
        R = last(seqs, FOUR)
        M = measure(R)[0]
        M["odds"] = R["intact"][0].exp()
        out[name] = M
    return op, rn, out


BARE = last([torch.tensor([TILDE])], FOUR)["intact"][0].exp()[0]
tv = lambda a, b: (a - b).abs().sum(-1) / 2  # noqa: E731

# ---------------------------------------------------------------------------------------------------- E0
print("\nE0. THE MAIN NUMBERS ON THE NEW POEMS")
dr = {n: ratio((S["driven"] * z).sum(1), (S["D(u)"] * z).sum(1)) for n, z in (("openings", ONE), ("later", LATER))}
print(f"   {int(ONE.sum()):,} openings; census-voice, counted: openings {of(LAB, ONE).pct()}, later {of(LAB, LATER).pct()}, gap {(of(LAB, ONE) - of(LAB, LATER)).pts()}")
print(f"   T1, census-driven share: openings {dr['openings'].pct()}, later {dr['later'].pct()}")
pairs = make_pairs(READ == TILDE, PLACE >= 6, 11)
op, rn, A = arms(pairs)
NP, DP = len(pairs), draws(len(pairs), 12)
one = torch.ones(NP)
SH = {n: ratio(a["v census"], one, DP) for n, a in A.items()}
GAP = SH["OPEN"] - SH["RUN"]
print(f"   {NP:,} pairs: " + ", ".join(f"{n} {e.pct()}" for n, e in SH.items()))
print(f"   gap {GAP.pts()}; T2 {((SH['RUN~'] - SH['RUN']) / GAP).s(2, '')}; T3 {((SH['OPEN'] - SH['OPEN⏎']) / GAP).s(2, '')}")
print(f"   pointer muted: openings {of(S['muted'], ONE).pct()}, later {of(S['muted'], LATER).pct()}; share of the gap left "
      f"{((of(S['muted'], ONE) - of(S['muted'], LATER)) / (of(S['v census'], ONE) - of(S['v census'], LATER))).s(2, '')}")
log("E0 done")

# ---------------------------------------------------------------------------------------------------- E1
print("\nE1. A `~` WHERE SHE COULD HAVE WRITTEN ONE (both cuts right after a 。; the partner went on with a word)")
prev_stop = torch.zeros(N, LEN, dtype=torch.bool)
prev_stop[:, 1:] = READ[:, :-1] == STOP                               # the character before the last one read is a 。
is_word = ~IS_SIGN[READ] & (READ != STAR)
pairs1 = make_pairs((READ == TILDE) & prev_stop, (PLACE >= 6) & prev_stop & is_word, 13)
op1, rn1, A1 = arms(pairs1)
D1, one1 = draws(len(pairs1), 14), torch.ones(len(pairs1))
SH1 = {n: ratio(a["v census"], one1, D1) for n, a in A1.items()}
print(f"   {len(pairs1):,} pairs: " + ", ".join(f"{n} {e.pct()}" for n, e in SH1.items()))
print(f"   the forced `~` brings {((SH1['RUN~'] - SH['RUN']) / (SH1['OPEN'] - SH['RUN'])).s(2, '')} of the gap to running text in general, a forced line break {((SH1['RUN⏎'] - SH['RUN']) / (SH1['OPEN'] - SH['RUN'])).s(2, '')}")
print("   what precedes the forced `~`      cuts    census share             copied share   distance of her odds from a bare `~`")
before = torch.tensor([int(s[-2]) for s in rn])
rows = (("a word (pairs of E0)", A["RUN~"], ~IS_SIGN[before] & (before != STAR), DP), ("a 。 (pairs of E1)", A1["RUN~"], one1.bool(), D1), ("her own `~`, after a 。", A1["OPEN"], one1.bool(), D1))
for name, a, z, d in rows:
    z = z.double()
    print(f"   {name:28s} {int(z.sum()):8,d}    {ratio(a['v census'] * z, z, d).pct():22s}   {ratio(a['copied'] * z, z, d).v:.3f}          {ratio(tv(a['odds'], BARE) * z, z, d).pct()}")
log("E1 done")

# ---------------------------------------------------------------------------------------------------- E2
print("\nE2. DOES THE POINTER MAKE THE CENSUS FADE? (expected census share, with the pointer / muted, and copied share)")
for title, z0 in (("openings", ONE), ("place 6 and later", LATER)):
    for name, lo, hi in (("steps 1-20", 1, 20), ("21-40", 21, 40), ("41-60", 41, 60), ("61-79", 61, 79)):
        z = z0 & (STEP >= lo) & (STEP <= hi)
        print(f"   {title:18s} {name:11s} {of(S['v census'], z).pct():24s} / {of(S['muted'], z).pct():24s}   copied {of(S['copied'], z).v:.3f}")
for name, lo, hi in (("2-5", 2, 5), ("6-20", 6, 20), ("21-40", 21, 40), ("41-80", 41, 80)):
    z = (PLACE >= lo) & (PLACE <= hi)
    print(f"   by place           {name:11s} {of(S['v census'], z).pct():24s} / {of(S['muted'], z).pct():24s}   copied {of(S['copied'], z).v:.3f}")

# ---------------------------------------------------------------------------------------------------- E3
print("\nE3. BY THE CHARACTER JUST READ, WORDS ONLY (counted census-voice with the pointer / muted; copied share; hurts muted: census / table / own)")
SHOWN = [(show(c), READ == c) for c in (TILDE, ID[" "], STOP, BREAK, ID["，"], ID["？"])]
for name, z in SHOWN + [("any other sign than ~", IS_SIGN[READ] & (READ != TILDE)), ("a word", ~IS_SIGN[READ])]:
    z = z & wordz
    print(f"   {name:22s} {int(z.sum()):8,d}   {of(LAB, z).pct():24s} / {of(LABM, z).pct():24s}   {of(S['copied'], z).v:.3f}   "
          + " / ".join(f"{of(S['hv ' + p], z).v:+.3f}" for p in ("census", "table", "own")))

# ---------------------------------------------------------------------------------------------------- E4
print("\nE4. HER OWN LINE BREAKS, WITH AND WITHOUT AN EARLIER ONE ON THE PAGE")
nbreak, ntilde = (READ == BREAK).cumsum(1), (READ == TILDE).cumsum(1)
print("   just read              characters   census-voice (counted)    muted                     copied")
for name, z in (("⏎, the first one", (READ == BREAK) & (nbreak == 1)), ("⏎, an earlier one there", (READ == BREAK) & (nbreak > 1)),
                ("~, opening the poem", (READ == TILDE) & (ntilde == 1)), ("~, one earlier ~", (READ == TILDE) & (ntilde == 2)), ("~, two", (READ == TILDE) & (ntilde == 3)),
                ("~, three", (READ == TILDE) & (ntilde == 4)), ("~, four or more", (READ == TILDE) & (ntilde >= 5))):
    print(f"   {name:24s} {int(z.sum()):8,d}   {of(LAB, z).pct():24s}  {of(LABM, z).pct():24s}  {of(S['copied'], z).v:.3f}")
has = torch.tensor([bool((s[:-1] == BREAK).any()) for s in op])
for name, z in (("without an earlier ⏎", ~has), ("with one", has)):
    z = z.double()
    print(f"   OPEN⏎ {name:20s} {int(z.sum()):8,d}   {ratio(A['OPEN⏎']['v census'] * z, z, DP).pct()}   copied {ratio(A['OPEN⏎']['copied'] * z, z, DP).v:.3f}; the same places with her `~`: {ratio(A['OPEN']['v census'] * z, z, DP).pct()}")
after = {n: ((READ == c) & prev_stop) for n, c in (("⏎", BREAK), ("~", TILDE))}
print("   her own ⏎ stands after a 。 in " + f"{100 * float((after['⏎'].sum() / (READ == BREAK).sum())):.1f}% of cases")
log("E2-E4 done")

# ---------------------------------------------------------------------------------------------------- E5
print("\nE5. WHAT THE CENSUS BRINGS FIRST AND LAST (share of the way from knowing nothing to her odds)")
for tag, title in (("", "with the pointer"), (" muted", "pointer muted")):
    for name, z in (("openings", ONE), ("later", LATER)):
        du = (S["D(u)" + tag] * z).sum(1)
        print(f"   {title:18s} {name:10s} census first {ratio(((S['D(u)' + tag] - S['D(c)' + tag]) * z).sum(1), du).pct():22s}  census last {ratio((S['D(p0)' + tag] * z).sum(1), du).pct():22s}  "
              f"average {ratio((S['driven' + tag] * z).sum(1), du).pct()}")

# ---------------------------------------------------------------------------------------------------- E6
print("\nE6. HOW COMMON ARE THE WORDS ON OFFER? (typical training count = geometric mean of count + 1, words only)")
geo = lambda name, z: math.exp(float((S["ln " + name] * z).sum() / (S["mass " + name] * z).sum()))  # noqa: E731
for name, z in (("openings", ONE), ("later", LATER)):
    wrote = math.exp(float(LN[WROTE][z & wordz].mean()))
    print(f"   {name:10s} what she writes {wrote:.0f}; her odds {geo('her odds', z):.0f}; without the census {geo('without census', z):.0f}, of that the words copied from the page {geo('copies', z):.0f}, "
          f"the vocabulary {geo('vocabulary', z):.0f}; copied share without the census {of(S['copied without census'], z).v:.3f}")
print(f"   for scale: a word picked blindly {math.exp(float(LN[WORDS].mean())):.0f}, a word drawn from the census {math.exp(float((LN[WORDS] * (count[WORDS] + 1)).sum() / (count[WORDS] + 1).sum())):.0f}")
print(f"\nweights sha256 {sha256()}, unchanged: {sha256() == SHA}")
print(f"exploratory part: {time.time() - T0:.0f} s")
log("done")
