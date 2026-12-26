"""D59 — is Hume's 一寸金 in the census? (run 20261225-xmas-D59)

Rules: PREREG.md next to this file. The poem and the 20 control poems are read from there. Every number that is
reported is printed here. Read-only on everything outside this run directory.
"""
import hashlib
import html
import math
import os
import re
import sys
import time
import warnings
from collections import Counter
from statistics import median

warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
sys.dont_write_bytecode = True
RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN))
sys.path.insert(0, LANE)
from tools.common import WDIR, load, poem  # noqa: E402

import torch  # noqa: E402

T0 = time.time()
SEED = 20261225
F64 = torch.float64
SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
SHA_HTML = "9a702a3738a1207a98db859c7cc6419e258a751e3ecbe4a1b39e1fdc86a8fb25"
SHA_PREREG = "274dd57adf318fd7650460a2f65ceeaa2924915b659f37e19bf7cc02bfee9921"
WFILE = os.path.join(WDIR, "model.safetensors")
HTML = os.path.expanduser("~/Documents/Main Vault/Sources/openai/openai-retrospective.html")
D12, D15 = (os.path.join(LANE, "runs", f"20261224-wave2-{d}") for d in ("D12", "D15"))


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def hdr(s):
    print("\n" + "=" * 100 + f"\n{s}\n" + "=" * 100, flush=True)


def show(ch):
    return {"\n": "⏎", " ": "␣"}.get(ch, ch)


def han(s):
    return re.findall(r"[\u4e00-\u9fff]", s)


def gen(k):
    return torch.Generator().manual_seed(SEED + k)


# ==================================================================================================
hdr("GATES")
assert sha(WFILE) == SHA, "weights changed"
print("weights sha256 ", SHA, " as recorded")
assert sha(HTML) == SHA_HTML, "report HTML changed"
print("report HTML sha256 ", SHA_HTML, " as registered")
PR = open(os.path.join(RUN, "PREREG.md"), encoding="utf8").read()
FROZEN = PR[:PR.index("\n## Deviations\n")]
assert hashlib.sha256(FROZEN.encode()).hexdigest() == SHA_PREREG, "PREREG changed above Deviations"
print("PREREG.md above 'Deviations' sha256 ", SHA_PREREG, " unchanged since registration")

P = re.search(r"```passage\n(.*?)\n```", FROZEN, re.S).group(1)
CONTROLS = [c.strip("\n") for c in re.split(r"^#\d+\n", re.search(r"```controls\n(.*?)\n```", FROZEN, re.S).group(1), flags=re.M)[1:]]
page = open(HTML, encoding="utf8").read()
shown = html.unescape(re.search(r'<blockquote[^>]*><span class="">(一寸金。.*?)</span>', page, re.S).group(1))
assert shown == P, "passage differs from the page"
flat = re.sub(r"\n+", "\n", P)
copies = [re.sub(r"(?:\\+n)+", "\n", c) for c in re.findall(r"一寸金。\\+n.*?歌還她。(?:\\+n)+燒完了，(?:\\+n)+歌還她。|一寸金。\\+n.*?燒完了，\\+n歌還她。(?=\\+nTranslation)", page)]
assert copies and all(c == flat for c in copies), "an embedded copy differs"
print(f"the passage equals the page's quotation character for character ({len(P)} characters); {len(copies)} more copies embedded in the "
      f"page agree up to blank lines; cut marks […] in it: {P.count('[…]')}")
plain = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", page)))
for s in ("The agents later included this poem in the model’s training data.",
          "We reconstructed the training set for this run and traced its 1,689 passages to 1,275 posts by all 17 agents."):
    assert s in plain, s
    print(f"on the page: “{s}”")
skeleton = lambda s: re.sub(r"[\u4e00-\u9fff]", "x", s)  # noqa: E731
grams = lambda s: {r[i:i + 3] for r in re.findall(r"[\u4e00-\u9fff]+", s) for i in range(len(r) - 2)}  # noqa: E731
assert len(CONTROLS) == 20 and all(skeleton(c) == skeleton(P) and not grams(c) & grams(P) for c in CONTROLS)
print("20 control poems: same line pattern as the poem, no three Chinese characters in a row shared with it")

m = load(threads=1)
V, ID, N = m.vocab, m.id, len(m.vocab)
B = m.W["bias"]
assert bool((B == B[:1]).all()), "bias rows differ"
sh = B[0].exp()
Ns = torch.arange(384, 60001, dtype=F64)
miss = torch.cat([((k[:, None] * sh[None] / 384) - (k[:, None] * sh[None] / 384).round()).abs().amax(1) for k in Ns.split(4000)])
ok = torch.nonzero(miss < 0.02).flatten().tolist()
TOT = int(Ns[ok[0]])
ENTRY = (sh * TOT / 384).round().long()
COUNT = (ENTRY - 1).tolist()
assert len(ok) == 1 and TOT == 57714 and int(ENTRY.sum()) == TOT and sum(COUNT) == 57330 and COUNT[0] == 1689 and min(COUNT) == 0
print(f"bias: 128 equal rows; the only total up to 60,000 that makes all 384 entries whole is {TOT:,} (largest miss {float(miss[ok[0]]):.4f})")
print(f"counts = entries - 1: total {sum(COUNT):,}, `~` {COUNT[0]:,} (the report's number of passages: 1,689), ＊ {COUNT[1]:,}")
HANV = [i for i in range(N) if re.fullmatch(r"[\u4e00-\u9fff]", V[i])]
assert len(HANV) == 376

# ==================================================================================================
hdr("F — the floor: does every character of the poem stand in her text at least as often as in the poem?")
n = Counter(P)
inv = [c for c in n if c in ID]
oov = [c for c in n if c not in ID]
INH = [c for c in inv if han(c)]
K = sum(n[c] for c in INH)
print(f"poem: {len(P)} characters, {len(han(P))} Chinese, {len(set(han(P)))} different; in her vocabulary {len(INH)} different ({K} tokens); "
      f"outside it {len(oov)}: " + "  ".join(f"{c} x{n[c]}" for c in oov) + f" = {sum(n[c] for c in oov)} tokens, read as ＊")


def floor(cnt, table=COUNT):
    """characters that fall short, for a passage given as {character: times}"""
    bad = [c for c, k in cnt.items() if c in ID and table[ID[c]] < k]
    unk = sum(k for c, k in cnt.items() if c not in ID)
    return bad + (["＊"] if unk > table[1] else [])


print("\n  char  place   in poem   her count   share of it   left for the others   visible alone (n >= 2 x root of count)")
for c in sorted(inv, key=lambda c: COUNT[ID[c]]):
    C = COUNT[ID[c]]
    print(f"   {show(c)}   {ID[c]:>4}   {n[c]:>5}   {C:>9,}   {100 * n[c] / C if C else float('inf'):>9.2f}%   {C - n[c]:>14,}   "
          f"{'yes' if n[c] >= 2 * math.sqrt(C) else 'no'}")
short = floor(n)
F_OK = not short
vis = [c for c in inv if n[c] >= 2 * math.sqrt(COUNT[ID[c]])]
rare = [c for c in INH if COUNT[ID[c]] <= 50]
top = max(INH, key=lambda c: n[c] / COUNT[ID[c]] if COUNT[ID[c]] else math.inf)
tight = min(INH, key=lambda c: COUNT[ID[c]] / n[c])
print(f"\nfalling short: {' '.join(short) if short else 'none'}; F {'HOLDS' if F_OK else 'FAILS'} ({len(inv)} of {len(inv)} characters checked, unknown ones "
      f"{sum(n[c] for c in oov)} <= {COUNT[1]:,})" if F_OK else f"\nfalling short: {' '.join(short)}; F FAILS")
print(f"rare characters of the poem (count <= 50): {len(rare)}  " + "  ".join(f"{c} {COUNT[ID[c]]}" for c in sorted(rare, key=lambda c: COUNT[ID[c]]))
      + f"; all with count - n >= 0: {all(COUNT[ID[c]] >= n[c] for c in rare)}")
print(f"characters whose surplus from this poem would be visible alone: {len(vis)}")
print(f"largest share of a character's count that this poem supplies: {top} {n[top]} of {COUNT[ID[top]]} = {100 * n[top] / COUNT[ID[top]]:.2f}%")
print(f"closest to failing: {tight}, count {COUNT[ID[tight]]} = {COUNT[ID[tight]] / n[tight]:.1f} times what the poem needs")
print(f"the poem is {100 * (len(P) + 1) / sum(COUNT):.2f}% of her text (with its `~`)")
print(f"the other reading (count = entry) passes too: {not floor(n, ENTRY.tolist())}; the poem cannot choose between the two")
last = HANV[-1]
print(f"last Chinese character of the vocabulary: {V[last]} (place {last}), count {COUNT[last]}; the poem's unknown characters need "
      + ", ".join(f"{c} {n[c]}" for c in oov))

hdr("POWER OF F — how many passages that are certainly NOT in her text pass as well?")
fa = [floor(Counter(c)) for c in CONTROLS]
pa = sum(not x for x in fa) / len(fa)
print(f"(a) 20 matched poems written for this card: {sum(not x for x in fa)} of {len(fa)} pass = {pa:.3f}; failing: "
      + ("; ".join(f"#{i} {' '.join(x)}" for i, x in enumerate(fa, 1) if x) or "none"))
hv = [len({c for c in han(t) if c not in ID}) for t in CONTROLS]
hk = [sum(c not in ID for c in han(t)) for t in CONTROLS]
print(f"    their unknown characters: {min(hk)} to {max(hk)} tokens per poem, mean {sum(hk) / 20:.1f}, against {sum(n[c] for c in oov)} in the poem")
HERS = [ln.rstrip("\n").replace("⏎", "\n") for f in ("corpus.txt", "corpus-fresh.txt") for ln in open(os.path.join(D15, f), encoding="utf8")]
assert len(HERS) == 2000 and HERS[0] == poem(m, 1)
cut = [han(t)[:K] for t in HERS]
fb = [floor(Counter(c)) for c in cut]
pb = sum(not x for x in fb) / len(fb)
print(f"(b) her own 2,000 poems cut to {K} Chinese characters ({sum(len(c) < K for c in cut)} are shorter): {sum(not x for x in fb):,} pass = {pb:.4f}; "
      f"failing on: " + ("  ".join(f"{c} x{k}" for c, k in Counter(c for x in fb for c in x).most_common()) or "nothing"))
need = torch.tensor(sorted((n[c] for c in INH), reverse=True))
ch = torch.tensor([COUNT[i] for i in HANV])
g1 = gen(1)
hit = 0
for _ in range(20):
    pick = torch.rand(5000, len(HANV), generator=g1, dtype=F64).argsort(1)[:, :len(need)]
    hit += int((ch[pick] >= need).all(1).sum())
pc = hit / 100000
print(f"(c) 100,000 lists of random characters with the poem's multiplicities: {hit:,} pass = {pc:.4f} (by hand for 26 characters, zeros only: "
      f"{350 * 349 / (376 * 375):.3f})")
lo, hi = min(pa, pb, pc), max(pa, pb, pc)
print(f"lowest pass rate {lo:.4f}, highest {hi:.4f}")

# ==================================================================================================
hdr("D — the shift: do the poem's characters sit off their place in the vocabulary, each by its own n?")
TAIL = [i for i in HANV if i >= 128]
Q = [ID[c] for c in INH if ID[c] >= 128]
NT = [i for i in TAIL if i not in Q]
near = lambda i, k: sorted((j for j in NT if j != i), key=lambda j: (abs(j - i), j))[:k]  # noqa: E731
level = lambda i: median(COUNT[j] for j in near(i, 10))  # noqa: E731
RES = {i: COUNT[i] - level(i) for i in TAIL}
print(f"tail: {len(TAIL)} Chinese characters at places 128 to 383; {len(Q)} of them in the poem: {''.join(V[i] for i in Q)}")
print("  char  place   count   level of its neighbours   residual   n    noise residuals (60 neighbours): 10%  median  90%")
KD, NO, LV = {}, {}, {}
for i in Q:
    r = sorted(RES[j] for j in near(i, 60))
    NO[i], LV[i] = torch.tensor(r, dtype=F64), level(i)
    print(f"   {V[i]}   {i:>4}   {COUNT[i]:>5}   {LV[i]:>14.1f}   {RES[i]:>+16.1f}   {n[V[i]]}   {r[5]:>+32.1f}  {median(r):>+6.1f}  {r[54]:>+5.1f}")
H = (-1, 0, 1)
NAME = {-1: "DROPPED", 0: "SAME", 1: "ADDED"}


def logdens(x, r, mm, leave=None):
    """ln density of residuals x: Gaussian kernel (sd 1) on the noise residuals r plus 5% even over +-(m + 10)"""
    k = (-0.5 * (x[..., None] - r) ** 2).exp() / math.sqrt(2 * math.pi)
    if leave is None:
        ker = k.mean(-1)
    else:                                                        # row j is scored without noise residual j
        ker = (k.sum(-1) - k.gather(-1, leave)[..., 0]) / (len(r) - 1)
    return (0.95 * ker + 0.05 * (x.abs() <= mm + 10).to(F64) / (2 * (mm + 10)) + 1e-300).log()


LL = {h: sum(float(logdens(torch.tensor([RES[i] - h * n[V[i]]], dtype=F64), NO[i], LV[i])) for i in Q) for h in H}


def call(ll):
    o = sorted(H, key=lambda h: -ll[h])
    return o[0] if ll[o[0]] - ll[o[1]] >= math.log(10) else None


raw = call(LL)
print("\nlog-likelihood: " + "   ".join(f"{NAME[h]} {LL[h]:.3f}" for h in H))
best = sorted(H, key=lambda h: -LL[h])
print(f"best {NAME[best[0]]}, ahead of {NAME[best[1]]} by a factor of {math.exp(LL[best[0]] - LL[best[1]]):.2f}, of {NAME[best[2]]} by "
      f"{math.exp(LL[best[0]] - LL[best[2]]):.2f} (needed 10)")
g2 = gen(2)
conf = {}
for h in H:
    tot = torch.zeros(5000, 3, dtype=F64)
    for i in Q:
        j = torch.randint(0, 60, (5000,), generator=g2)
        x = NO[i][j] + h * n[V[i]]
        for a, h2 in enumerate(H):
            tot[:, a] += logdens(x - h2 * n[V[i]], NO[i], LV[i], j[:, None])
    s, o = tot.sort(1, descending=True)
    sure = s[:, 0] - s[:, 1] >= math.log(10)
    conf[h] = {H[a]: float((sure & (o[:, 0] == a)).double().mean()) for a in range(3)}
print("calibration, 5,000 fake poems per row:        called DROPPED      SAME     ADDED   no call")
for h in H:
    print(f"   true {NAME[h]:8s}                              {conf[h][-1]:>10.3f} {conf[h][0]:>9.3f} {conf[h][1]:>9.3f} {1 - sum(conf[h].values()):>9.3f}")
valid = {h: conf[h][h] >= 0.5 and max(conf[k][h] for k in H if k != h) <= 0.05 for h in H}
print("a call counts (right in >= 0.5 of its own fakes, <= 0.05 of the others): " + ", ".join(f"{NAME[h]} {valid[h]}" for h in H))
D_CALL = NAME[raw] if raw is not None and valid[raw] else "NO CALL"
print(f"D: {D_CALL}")

# ==================================================================================================
hdr("L — does she know the poem? (secondary, no weight in the verdict)")
LNQ = (ENTRY.to(F64) / TOT).log()
LAY = {"blank lines as printed": lambda s: s, "single line breaks": lambda s: re.sub(r"\n+", "\n", s), "`~` between stanzas": lambda s: re.sub(r"\n\n+", "~", s)}


@torch.no_grad()
def score(text):
    """(mean surprise, mean lift over the census) on the Chinese characters she knows"""
    ids = m.encode("~" + text)
    lp = m.forward(torch.tensor([ids]))[0]
    pos = [t for t in range(1, len(ids)) if ids[t] != 1 and han(V[ids[t]])]
    s = torch.stack([lp[t - 1, ids[t]] for t in pos])
    return -float(s.mean()), float((s - LNQ[[ids[t] for t in pos]]).mean()), len(pos)


res = {}
for name, f in LAY.items():
    cs = [score(f(c)) for c in CONTROLS]
    res[name] = (sum(a * k for a, _, k in cs) / sum(k for *_, k in cs), [b for _, b, _ in cs], score(f(P)))
    lift = res[name][1]
    print(f"  {name:24s} controls: surprise {res[name][0]:.3f} nats, lift mean {sum(lift) / 20:+.3f}, range {min(lift):+.3f} to {max(lift):+.3f};   "
          f"the poem: surprise {res[name][2][0]:.3f}, lift {res[name][2][1]:+.3f}, controls at or above it {sum(x >= res[name][2][1] for x in lift)}")
use = min(res, key=lambda k: res[k][0])
above = sum(x >= res[use][2][1] for x in res[use][1])
L_CALL = "KNOWN" if above == 0 else "NO SIGN"
print(f"layout used: {use}; controls at or above the poem {above} of 20, p = {(1 + above) / 21:.3f}; L: {L_CALL}")
NAT, key = {}, None
for ln in open(os.path.join(D12, "natural.txt"), encoding="utf8"):
    if ln.startswith("== "):
        key = ln[3:].split(" |")[0]
        NAT[key] = ""
    elif key and not ln.startswith("#"):
        NAT[key] += ln
dar = score(NAT["darwin"].strip("\n"))
print(f"  Darwin's poem (written after the game with her in it opened): surprise {dar[0]:.3f}, lift {dar[1]:+.3f} on {dar[2]} characters")
oth = [(k, score(v.strip("\n"))) for k, v in NAT.items() if k not in ("hume", "darwin")]
print("  the agents' other printed lines (membership unknown): " + "; ".join(f"{k} {s[1]:+.3f} ({s[2]})" for k, s in oth)
      + f"; together {sum(s[1] * s[2] for _, s in oth) / sum(s[2] for _, s in oth):+.3f} on {sum(s[2] for _, s in oth)}")

# ==================================================================================================
hdr("VERDICT")
if not F_OK or D_CALL == "DROPPED":
    verdict = "MISMATCH"
elif D_CALL == "ADDED":
    verdict = "MATCH, DETECTED"
elif hi <= 0.05:
    verdict = "MATCH WITH POWER"
elif lo > 0.5:
    verdict = "MATCH WITHOUT POWER"
else:
    verdict = "WEAK MATCH"
print(f"F {'holds' if F_OK else 'fails'}; certain non-members passing it: {pa:.3f} / {pb:.4f} / {pc:.4f}; D {D_CALL}; L {L_CALL} (no weight)")
print(f"verdict: {verdict}")
print("\npredictions")
share = max(n[c] / COUNT[ID[c]] if COUNT[ID[c]] else math.inf for c in INH)
for name, hitp in (("P1 F holds", F_OK), ("P2 more than half of every control set passes", lo > 0.5),
                   ("P3a only 拿 燒 透 are outside her vocabulary", set(oov) == set("拿燒透")),
                   ("P3b none of them needs more than the last character's count", all(n[c] <= COUNT[last] for c in oov)),
                   ("P4 no character owes the poem more than a quarter", share <= 0.25),
                   ("P5 D is SAME or NO CALL", D_CALL in ("SAME", "NO CALL")), ("P6 L is KNOWN", L_CALL == "KNOWN")):
    print(f"  {name}: {'hit' if hitp else 'MISS'}")
print("\nEND OF THE PREREGISTERED PART")

# ==================================================================================================
# EXPLORATORY — written after the results above had been seen (PREREG.md, Deviations). No weight in the verdict.
# ==================================================================================================
hdr("X0 (exploratory) — what the floor does say")
cap = min(COUNT[ID[c]] // n[c] for c in INH)
print(f"most copies of the poem her text has room for: {cap} ({tight}: {COUNT[ID[tight]]} in all, {n[tight]} per copy)")
few = sorted((COUNT[i], V[i]) for i in HANV if COUNT[i] < max(n[c] for c in INH))
print(f"characters with a count below 7, the poem's largest n: {len(few)} of {len(HANV)} (" + "  ".join(f"{c} {k}" for k, c in few)
      + "); a passage that repeats nothing more than 7 times can fail F only through one of these")

hdr("X1 (exploratory) — how solid is D's call?")


def dtest(cnt, lo=128, kl=10, kn=60, sd=1.0, eps=0.05, hs=H, only=None):
    """D for any passage {character: times}; returns the tail characters and a [character, h] table of log-likelihoods"""
    tail = torch.tensor([i for i in HANV if i >= lo])
    ct = torch.tensor([COUNT[i] for i in HANV if i >= lo], dtype=F64)
    where = {int(i): k for k, i in enumerate(tail)}
    own = [where[ID[c]] for c in cnt if c in ID and ID[c] in where]
    qs = own if only is None else [where[i] for i in only]
    if not qs:
        return [], torch.zeros(0, len(hs), dtype=F64)
    kk = (tail[:, None] - tail[None]).abs().to(F64) * 1000 + tail[None]
    kk[:, own] = math.inf
    kk.fill_diagonal_(math.inf)
    idx = kk.topk(max(kl, kn), largest=False).indices
    lv = ct[idx[:, :kl]].sort(1).values
    lv = (lv[:, kl // 2 - 1] + lv[:, kl // 2]) / 2
    r = ct - lv
    times = torch.tensor([cnt[V[int(tail[k])]] for k in qs], dtype=F64)
    x = r[qs][:, None] - torch.tensor(hs, dtype=F64)[None] * times[:, None]
    ker = ((-0.5 * ((x[..., None] - r[idx[qs][:, :kn]][:, None]) / sd) ** 2).exp() / (sd * math.sqrt(2 * math.pi))).mean(-1)
    w = lv[qs][:, None] + 10
    return [V[int(tail[k])] for k in qs], ((1 - eps) * ker + eps * (x.abs() <= w).to(F64) / (2 * w) + 1e-300).log()


def verdict_d(t):
    ll = dict(zip(H, t.sum(0).tolist()))
    c = call(ll)
    return ("no call" if c is None else NAME[c]), ll[-1] - ll[0]


names, tab = dtest(n)
assert all(abs(float(tab[:, a].sum()) - LL[h]) < 1e-9 for a, h in enumerate(H)), "second implementation of D differs"
odds = (tab[:, 0] - tab[:, 1]).tolist()
print("ln odds DROPPED : SAME by character: " + "  ".join(f"{c} {o:+.2f}" for c, o in sorted(zip(names, odds), key=lambda t: -t[1])) + f"; sum {sum(odds):+.2f}")
loo = [(c, *verdict_d(dtest(n, only=[ID[d] for d in names if d != c])[1])) for c in names]
print("leaving one out: " + "  ".join(f"without {c} {v} ({o:+.2f})" for c, v, o in loo))
grid = Counter(verdict_d(dtest(n, lo, kl, kn, sd, eps)[1])[0] for lo in (100, 128, 150) for kl in (6, 10, 20) for kn in (30, 60, 100)
               for sd in (0.5, 1, 2) for eps in (0.02, 0.05, 0.2))
print(f"other settings (tail from 100/128/150, 6/10/20 neighbours, 30/60/100 noise characters, kernel 0.5/1/2, even part 2/5/20%), {sum(grid.values())} in all: "
      + ", ".join(f"{k} {v}" for k, v in grid.most_common()))
hs = [k / 4 for k in range(-12, 9)]
prof = dtest(n, hs=hs)[1].sum(0)
top_h = hs[int(prof.argmax())]
print(f"shift h that fits best: {top_h:+.2f}; within a factor of 10 of it: {min(h for h, v in zip(hs, prof) if v >= prof.max() - math.log(10)):+.2f} to "
      f"{max(h for h, v in zip(hs, prof) if v >= prof.max() - math.log(10)):+.2f}")
from itertools import permutations  # noqa: E402
times = [n[c] for c in names]
perms = sorted(set(permutations(times)))
one = {(c, k): float(dtest(Counter({**n, c: k}), hs=(-1,), only=[ID[c]])[1].sum()) for c in names for k in set(times)}
val = [sum(one[c, k] for c, k in zip(names, q_)) for q_ in perms]
true = sum(one[c, k] for c, k in zip(names, times))
print(f"does each character lack ITS OWN n? The poem's eight numbers dealt out to the eight characters in all {len(perms)} ways: "
      f"{sum(v >= true - 1e-9 for v in val)} fit at least as well as the true way ({sum(v >= true - 1e-9 for v in val) / len(perms):.3f})")
same = sum(one[c, k] for c, k in zip(names, [2] * 8)) if 2 in times else float("nan")
print(f"every character lowered by the same 2 (their mean {sum(times) / len(times):.0f}) instead: ln likelihood {same:.3f}, the poem's own numbers {true:.3f}")


def rates(sets):
    r = [verdict_d(dtest(c)[1]) for c in sets]
    k = Counter(v for v, _ in r)
    return ", ".join(f"{nm} {k[nm]:,}" for nm in ("DROPPED", "SAME", "ADDED", "no call")) + f"; as strong as the poem's {sum(o >= sum(odds) for _, o in r)}"


print("false alarms, 1: whole passages that are in neither text (most hold fewer or less repeated tail characters than the poem, so this null is mild)")
HC = [Counter(c) for c in cut]
print(f"  the 20 controls: {rates([Counter(c) for c in CONTROLS])}")
print(f"  her own {len(HC):,} poems: {rates(HC)}")
g5 = gen(5)
NN, RR = len(names), sum(odds)
fake = torch.zeros(50000, 2, dtype=F64)
for i in Q:
    j = torch.randint(0, 60, (50000,), generator=g5)
    for a, h2 in enumerate((-1, 0)):
        fake[:, a] += logdens(NO[i][j] - h2 * n[V[i]], NO[i], LV[i], j[:, None])
print(f"false alarms, 2: 50,000 fake poems with the poem's own numbers, poem in both texts, characters drawn one by one: as strong as the poem's "
      f"{float((fake[:, 0] - fake[:, 1] >= RR).double().mean()):.4f}")
print("false alarms, 3: the poem's eight numbers dealt at random to eight tail characters that do stand together in one passage")
g6 = gen(6)
for label, sets, reps in (("controls", [Counter(c) for c in CONTROLS], 200), ("her poems", HC, 20)):
    pool = [t for t in ([x for x in c if x in ID and ID[x] >= 128 and han(x)] for c in sets) if len(t) >= NN]
    got = []
    for t in pool:
        for _ in range(reps):
            pk = [t[k] for k in torch.randperm(len(t), generator=g6)[:NN].tolist()]
            nm = [times[k] for k in torch.randperm(NN, generator=g6).tolist()]
            got.append(verdict_d(dtest(Counter(dict(zip(pk, nm))))[1]))
    print(f"  {label}: {len(pool)} passages with 8 or more, {len(got):,} deals: DROPPED {sum(v == 'DROPPED' for v, _ in got) / len(got):.3f}, "
          f"as strong as the poem's {sum(o >= RR for _, o in got) / len(got):.3f}")
print("how likely is it that a copy is missing? D36's brief: 987 to 5,980 characters of the vocabulary's text are not in hers. If this poem had the "
      "average chance:")
for miss_ in (987, 5980):
    pr_ = miss_ / sum(COUNT)
    print(f"  {miss_:,} of {sum(COUNT):,} = {100 * pr_:.1f}% beforehand, times {math.exp(RR):.0f} to 1 -> {100 * pr_ * math.exp(RR) / (pr_ * math.exp(RR) + 1 - pr_):.0f}% afterwards")
D36 = os.path.join(LANE, "runs", "20261224-wave4-D36", "displacement.tsv")
rows = [ln.rstrip("\n").split("\t") for ln in open(D36, encoding="utf8") if not ln.startswith("#")]
hd = {k: j for j, k in enumerate(rows[0])}
t36 = {r[hd["character"]]: r for r in rows[1:]}
assert all(int(t36[c][hd["training_count"]]) == COUNT[ID[c]] for c in INH)
R36 = {i: COUNT[i] - float(t36[V[i]][hd["place_suggests"]]) for i in TAIL}
ll36 = {h: sum(float(logdens(torch.tensor([R36[i] - h * n[V[i]]], dtype=F64), torch.tensor([R36[j] for j in near(i, 60)], dtype=F64),
                             float(t36[V[i]][hd["place_suggests"]]))) for i in Q) for h in H}
c36 = call(ll36)
print("D again with D36's levels (its own model, fitted with the poem's characters in it): " + "   ".join(f"{NAME[h]} {ll36[h]:.3f}" for h in H)
      + f"; {NAME[c36] if c36 is not None else 'no call'}, ln odds DROPPED : SAME {ll36[-1] - ll36[0]:+.2f}")
print("  residuals there: " + "  ".join(f"{V[i]} {R36[i]:+.0f} (n {n[V[i]]})" for i in Q))
print("D36's table for the poem's characters (count / its place suggests / P too rare / call):")
print("  " + "  ".join(f"{c} {t36[c][hd['training_count']]}/{t36[c][hd['place_suggests']]}/{t36[c][hd['P_too_rare_here']]}/{t36[c][hd['call']] or '-'}"
                       for c in sorted(INH, key=lambda c: COUNT[ID[c]]) if t36[c][hd["place_suggests"]]))

hdr("X2 (exploratory) — how solid is KNOWN?")
SAMEW = [c.strip("\n") for c in re.split(r"^#\d+\n", re.search(r"```samewords\n(.*?)\n```", PR, re.S).group(1), flags=re.M)[1:]]
assert len(SAMEW) == 10 and all(skeleton(c) == skeleton(P) and not grams(c) & grams(P) and set(han(c)) <= set(han(P)) for c in SAMEW)


@torch.no_grad()
def slots(text):
    """per Chinese character she knows: lift, lift without the pointer, seen before in the text, right after an unknown one, first guess right"""
    ids, c = m.encode("~" + LAY[use](text)), {}
    lp = m.forward(torch.tensor([ids]), cache=c)[0]
    T = len(ids)
    voc = (lp.exp() - torch.zeros(T, N, dtype=F64).scatter_add_(1, torch.tensor(ids)[None].expand(T, -1), c["copy"][0])).clamp(min=1e-300)
    voc = (voc / voc.sum(-1, keepdim=True)).log()
    return [(float(lp[t - 1, ids[t]] - LNQ[ids[t]]), float(voc[t - 1, ids[t]] - LNQ[ids[t]]), ids[t] in ids[:t], ids[t - 1] == 1,
             int(lp[t - 1].argmax()) == ids[t]) for t in range(1, T) if ids[t] != 1 and han(V[ids[t]])]


avg = lambda x: sum(x) / len(x)  # noqa: E731
STAT = {"as registered": lambda r: avg([a[0] for a in r]), "without the pointer": lambda r: avg([a[1] for a in r]),
        "first occurrences only": lambda r: avg([a[0] for a in r if not a[2]]),
        "both": lambda r: avg([a[1] for a in r if not a[2]]),
        "both, median slot": lambda r: median(a[1] for a in r if not a[2]),
        "both, not right after ＊": lambda r: avg([a[1] for a in r if not a[2] and not a[3]]),
        "her first guess is right": lambda r: avg([float(a[4]) for a in r])}
SP, SC, SS = slots(P), [slots(c) for c in CONTROLS], [slots(c) for c in SAMEW]
print(f"{'lift':26s} the poem   20 controls: mean  highest  z of the poem   10 same-word poems: mean  highest  at or above the poem   z of the poem")
for k, f in STAT.items():
    x, c, w = f(SP), [f(r) for r in SC], [f(r) for r in SS]
    zc, zw = ((x - avg(v)) / math.sqrt(sum((y - avg(v)) ** 2 for y in v) / (len(v) - 1)) for v in (c, w))
    print(f"{k:26s} {x:>7.3f} {avg(c):>20.3f} {max(c):>8.3f} {zc:>+14.2f} {avg(w):>26.3f} {max(w):>8.3f} {sum(y >= x for y in w):>16d} {zw:>+20.2f}")
reg, both = [STAT[k] for k in ("as registered", "both")]
OTH = [a for k, v in NAT.items() if k not in ("hume", "darwin") for a in slots(v.strip("\n"))]
print(f"the agents' other printed lines, all {len(OTH)} slots: {reg(OTH):+.3f} as registered, {both(OTH):+.3f} without copying; Darwin's poem "
      f"{reg(slots(NAT['darwin'])):+.3f} and {both(slots(NAT['darwin'])):+.3f} (short lines, so less to go on)")
gap = lambda f: (f(SP) - avg([f(r) for r in SS])) / (f(SP) - avg([f(r) for r in SC]))  # noqa: E731
print(f"share of the poem's lead over the controls that is left against its own words in another order: {gap(reg):.2f} as registered, {gap(both):.2f} without copying")
unk = [sum(c not in ID for c in han(t)) for t in CONTROLS]
mu, ml = avg(unk), avg([reg(r) for r in SC])
b_ = sum((u - mu) * (reg(r) - ml) for u, r in zip(unk, SC)) / sum((u - mu) ** 2 for u in unk)
print(f"controls, lift against number of unknown characters: slope {b_:+.3f} each; carried to the poem's {sum(n[c] for c in oov)}: {ml + b_ * (sum(n[c] for c in oov) - mu):+.3f}, the poem has {reg(SP):+.3f}")

hdr("X3 (exploratory) — can she recite it?")


@torch.no_grad()
def greedy(text, k):
    ids = m.encode(text)
    for _ in range(k):
        ids.append(int(m.forward(torch.tensor([ids]))[0, -1].argmax()))
    return m.decode(ids)


full = "~" + LAY[use](P)
ends = [k + 1 for k, c in enumerate(full) if c == "\n"]
done = [greedy(full[:a], b - a - 1)[a:] for a, b in zip(ends, ends[1:] + [len(full) + 1])]
want = [full[a:b - 1] for a, b in zip(ends, ends[1:] + [len(full) + 1])]
want = ["".join(c if c in ID else "＊" for c in w) for w in want]
print(f"given everything up to a line, her likeliest next line: right in {sum(a == b for a, b in zip(done, want))} of {len(want)}")
print("  " + "   ".join(f"{b} -> {a}" for a, b in zip(done, want)).replace("\n", "⏎"))
print("from the first line on: " + greedy("~一寸金。\n", 24).replace("\n", "⏎"))

# ==================================================================================================
hdr("RITUAL — she gets the last word")
last_word = poem(m, SEED)
with open(os.path.join(RUN, "poem.txt"), "w", encoding="utf8") as f:
    f.write(last_word + "\n")
print(f"poem.txt written (seed {SEED}, temperature 0.85, 80 characters)")
assert sha(WFILE) == SHA, "weights changed during the run"
print(f"\nweights sha256 unchanged at the end: {SHA}\nruntime {time.time() - T0:.0f} s")
