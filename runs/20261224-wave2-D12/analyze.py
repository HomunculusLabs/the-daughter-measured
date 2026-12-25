"""D12 — the ＊ / unknown token, id 1 (run 20261224-wave2-D12).

Preregistered in PREREG.md next to this file. Every number the brief quotes is printed here.
Convention: s is a slot, the query at position t predicts the character at t + 1.
"""
import hashlib
import math
import os
import sys
import time
from collections import Counter

sys.dont_write_bytecode = True  # wave workers may write only inside their own run dir
RUN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(RUN)))
from tools.common import WDIR, load, poem  # noqa: E402

import torch  # noqa: E402

T_START = time.time()
SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
SEED, SEEDS, BOOT = 20261224, list(range(1, 25)), 2000
STEPS, TEMP, STAR, PER_POEM = 80, 0.85, 1, 10
F64 = torch.float64
LN2 = math.log(2)

m = load(threads=1)
V, ID, N = m.vocab, m.id, len(m.vocab)
BREAK = [ID[c] for c in "~。，？！\n "]
CHAR = [i for i in range(2, N) if i not in BREAK]
MAPS = [("L0H0", "layers.0.heads.0"), ("L0H1", "layers.0.heads.1"), ("L1H0", "layers.1.heads.0"),
        ("L1H1", "layers.1.heads.1"), ("pointer", "copy")]


# ---------- small helpers ----------
def show(x):
    ch = V[x] if isinstance(x, int) else x
    return {"\n": "⏎", " ": "␣"}.get(ch, ch)


def text(ids):
    return "".join(show(i) for i in ids)


def hdr(s):
    print("\n" + "=" * 86 + f"\n{s}\n" + "=" * 86, flush=True)


def bits(p):
    return torch.special.entr(p).sum(-1) / LN2


def jsd(p, q):
    return bits((p + q) / 2) - (bits(p) + bits(q)) / 2


def without_star(p):
    q = p.clone()
    q[..., STAR] = 0
    return q / q.sum(-1, keepdim=True)


def loss(lp, y):
    """-log2 odds of y with id 1 left out and the rest rescaled."""
    return -(lp[..., y] - torch.log1p(-lp[..., STAR].exp())) / LN2


def auc(a, b):
    return float(((a[:, None] > b[None]).to(F64) + 0.5 * (a[:, None] == b[None]).to(F64)).mean())


def below(null, x):
    return float((null < x).to(F64).mean())


PICK = torch.randint(0, len(SEEDS), (BOOT, len(SEEDS)), generator=torch.Generator().manual_seed(SEED))


def quant(b):
    lo, hi = torch.quantile(b, torch.tensor([0.025, 0.975], dtype=F64))
    return float(lo), float(hi)


def ci(per_poem):
    return quant(per_poem[PICK].mean(1))


def ci_ratio(num, den):
    return quant(num[PICK].mean(1) / den[PICK].mean(1))


def stop(why):
    print(f"FATAL: {why}\nverdict: BLOCKED")
    sys.exit(1)


@torch.no_grad()
def write(seed, block=True, prompt="~", n=STEPS):
    """Daughter.generate, step for step, with the line that blocks id 1 made optional."""
    g = torch.Generator().manual_seed(seed)
    ids, window = m.encode(prompt), []
    for i in ids[:-1]:
        window = m._push(window, i)
    nxt = ids[-1]
    for _ in range(n):
        window = m._push(window, nxt)
        lp = m.forward(torch.tensor([window]))[0, -1]
        if block:
            lp[STAR] = -torch.inf
        nxt = int(torch.multinomial((lp / TEMP).softmax(-1), 1, generator=g))
        ids.append(nxt)
    return ids


torch.set_grad_enabled(False)

# ---------- checks ----------
hdr("D12 — the ＊ / unknown token (run 20261224-wave2-D12). Setup and checks")
with open(os.path.join(WDIR, "model.safetensors"), "rb") as f:
    if hashlib.sha256(f.read()).hexdigest() != SHA:
        stop("weights sha256 mismatch")
print("weights sha256 as recorded: OK")
assert V[STAR] == "＊" and m.encode("龘")[0] == STAR and len(BREAK) == 7 and len(CHAR) == 376
print(f"id 1 is {V[STAR]!r}; a character outside the vocabulary encodes to it. "
      f"BREAK {len(BREAK)} tokens, CHAR {len(CHAR)}")
POEMS = [m.encode(poem(m, s)) for s in SEEDS]
if any(write(s) != POEMS[k] for k, s in enumerate(SEEDS[:3])):
    stop("my sampling loop differs from common.poem")
print("my sampling loop, block on, equals common.poem on seeds 1-3: OK")
n_star = sum(p.count(STAR) for p in POEMS)
if n_star:
    stop(f"{n_star} ＊ in poems written with the block on")
cache = {}
LP = m.forward(torch.tensor([p[:STEPS] for p in POEMS]), cache)      # [24, 80, 384]
RAW = LP.exp()
budget = float(cache["copy"].sum(-1).mean())
worst = float((RAW.sum(-1) - 1).abs().max())
print(f"{len(POEMS)} poems, {STEPS} steps each, {n_star} ＊ in them; mean copy budget {budget:.3f} "
      f"(D01: 0.261); odds sum to 1 within {worst:.0e}")
if f"{budget:.3f}" != "0.261" or worst > 1e-9:
    stop("D01 anchor or normalisation failed")


def leave_one_out(Q, w, members):
    """Average of the rows Q[members] with weights w; every member gets the average without itself."""
    W = w[members] / w[members].sum()
    mix = W @ Q[members]
    ref = mix.expand(N, N).clone()
    ref[members] = ((mix - W[:, None] * Q[members]) / (1 - W)[:, None]).clamp_min(0)
    return mix, ref


# ---------- the 240 slots, every token tried in each ----------
g = torch.Generator().manual_seed(SEED)
SLOTS = []
for ids in POEMS:
    ok = [s for s in range(8, 69) if ids[s] in CHAR]
    SLOTS.append(sorted(ok[k] for k in torch.randperm(len(ok), generator=g)[:PER_POEM].tolist()))
P, K = len(POEMS), PER_POEM
READ = ["CHARACTER", "BREAK", "NOTHING", "GENERIC"]
D = {k: torch.zeros(P, K, N, dtype=F64) for k in READ + ["LIKE"]}
cost1, cost9, after = (torch.zeros(P, K, N, dtype=F64) for _ in range(3))
left1, left9, fill1, after_copy, slot_prior = (torch.zeros(P, K, dtype=F64) for _ in range(5))
brk = {k: torch.zeros(P, K, dtype=F64) for k in ("＊", "CHARACTER", "GENERIC", "NOTHING")}
gain = torch.zeros(N, dtype=F64)
next_star, next_char = torch.zeros(N, dtype=F64), torch.zeros(N, dtype=F64)
seen, seen_next = (torch.zeros(P, K, len(MAPS), N, dtype=F64) for _ in range(2))
own = torch.zeros(P, K, len(MAPS), 5, 2, dtype=F64)                  # buckets 0, 1, 2, 3-5, 6+
uniform = torch.ones(N, dtype=F64)
SHARE = m.W["bias"][0].softmax(0)                                    # used by E3 only
REFS = torch.zeros(P, K, 4, N, dtype=F64)                            # used by E2 only
FACT = torch.zeros(P, K, 2, dtype=F64)                               # used by E3 only
for i, ids in enumerate(POEMS):
    for j, s in enumerate(SLOTS[i]):
        batch = torch.tensor([ids[:s + 11]]).repeat(N, 1)
        batch[:, s] = torch.arange(N)
        cache = {}
        lp = m.forward(batch, cache)
        true, nxt = ids[s], ids[s + 1]
        raw, prior = lp[:, s].exp(), lp[0, s - 1].exp()
        Q, nothing = without_star(raw), without_star(prior)
        mix_c, ref_c = leave_one_out(Q, prior, CHAR)
        mix_b, ref_b = leave_one_out(Q, prior, BREAK)
        mix_g, ref_g = leave_one_out(Q, uniform, CHAR)
        REFS[i, j] = torch.stack([mix_c, mix_b, nothing, mix_g])
        for q, w in enumerate((SHARE, prior / SHARE)):               # base rate only, context only
            FACT[i, j, q] = jsd(Q[STAR], (w[CHAR] / w[CHAR].sum()) @ Q[CHAR])
        D["CHARACTER"][i, j], D["BREAK"][i, j] = jsd(Q, ref_c), jsd(Q, ref_b)
        D["NOTHING"][i, j], D["GENERIC"][i, j] = jsd(Q, nothing.expand(N, N)), jsd(Q, ref_g)
        D["LIKE"][i, j] = jsd(Q, Q[STAR].expand(N, N))
        for name, q in (("＊", Q[STAR]), ("CHARACTER", mix_c), ("GENERIC", mix_g), ("NOTHING", nothing)):
            brk[name][i, j] = q[BREAK].sum()
        gain += (Q[STAR] - mix_c) / (P * K)
        next_star += Q[STAR] / (P * K)
        next_char += mix_c / (P * K)
        # what a gap costs
        l1 = loss(lp[:, s], nxt)
        l9 = sum(loss(lp[:, q], ids[q + 1]) for q in range(s + 1, s + 10))
        cost1[i, j], cost9[i, j] = l1 - l1[true], l9 - l9[true]
        lp0 = m.forward(torch.tensor([ids[:s] + ids[s + 1:s + 11]]))[0]
        left1[i, j] = loss(lp0[s - 1], nxt) - l1[true]
        left9[i, j] = sum(loss(lp0[q - 1], ids[q + 1]) for q in range(s + 1, s + 10)) - l9[true]
        fill1[i, j] = -mix_c[nxt].log() / LN2 - l1[true]
        # ＊ after ＊
        after[i, j], after_copy[i, j] = raw[:, STAR], cache["copy"][STAR, s, s]
        slot_prior[i, j] = prior[STAR]
        # attention
        for h, (_, name) in enumerate(MAPS):
            A = cache[name]
            seen[i, j, h] = A[:, s + 1:s + 11, s].mean(1)
            seen_next[i, j, h] = A[:, s + 1:s + 11, s + 1].mean(1)
            row = A[:, s, :s + 1].flip(1)                            # offset 0, 1, 2, ...
            b = torch.stack([row[:, 0], row[:, 1], row[:, 2], row[:, 3:6].sum(1), row[:, 6:].sum(1)], 1)
            own[i, j, h, :, 0], own[i, j, h, :, 1] = b[STAR], b[CHAR].mean(0)
    print(f"poem {i + 1}/{P} done, {time.time() - T_START:.0f} s", file=sys.stderr, flush=True)

# ---------- T1 ----------
hdr("T1 — how does she read ＊ in a prompt? 240 slots, all 384 tokens tried in each")
mean_d = {k: v.mean((0, 1)) for k, v in D.items()}                   # [384] per reading
main = READ[:3]
print("mean Jensen-Shannon distance (bits) between her odds after a token and three readings of the slot")
print(f"{'token in the slot':<26s}" + "".join(f"{k:>12s}" for k in main))
print(f"{'＊':<25s}" + "".join(f"{float(mean_d[k][STAR]):12.4f}" for k in main))
print(f"{'a CHAR (mean of 376)':<26s}" + "".join(f"{float(mean_d[k][CHAR].mean()):12.4f}" for k in main))
for b in BREAK:
    print(f"{'BREAK token ' + show(b):<26s}" + "".join(f"{float(mean_d[k][b]):12.4f}" for k in main))
order = sorted(main, key=lambda k: float(mean_d[k][STAR]))
gap = (D[order[1]][..., STAR] - D[order[0]][..., STAR]).mean(1)
lo, hi = ci(gap)
print(f"closest reading {order[0]}, runner-up {order[1]}: gap {float(gap.mean()):.4f} [95% {lo:.4f}, {hi:.4f}]")
dmin = torch.stack([mean_d[k] for k in main]).min(0).values
farther = below(dmin[CHAR], dmin[STAR])
print(f"＊'s smallest distance {float(dmin[STAR]):.4f} is larger than that of {farther:.1%} of the CHARs "
      f"(STRANGER above 95%); CHARs: median {float(dmin[CHAR].median()):.4f}")
score = mean_d["BREAK"] - mean_d["CHARACTER"]
gate = auc(score[CHAR], score[BREAK])
near_c = int((mean_d["CHARACTER"][CHAR] < torch.minimum(mean_d["BREAK"], mean_d["NOTHING"])[CHAR]).sum())
near_b = [show(b) for b in BREAK if mean_d["BREAK"][b] < min(mean_d["CHARACTER"][b], mean_d["NOTHING"][b])]
print(f"validity gate: AUC of (BREAK - CHARACTER) for 376 CHARs against 7 BREAK tokens {gate:.3f} (needs 0.90)")
print(f"for scale, the same closest-reading rule calls {near_c} of 376 CHARs CHARACTER, "
      f"and these BREAK tokens BREAK: {' '.join(near_b) or 'none'}")
if gate < 0.90:
    reading = "UNDECIDED"
elif farther > 0.95:
    reading = "STRANGER"
elif lo <= 0:
    reading = "UNDECIDED"
else:
    reading = order[0]
t1 = reading == "CHARACTER"
per_slot = Counter(min(main, key=lambda k: float(D[k][i, j, STAR])) for i in range(P) for j in range(K))
print("closest reading slot by slot: " + ", ".join(f"{k} {per_slot[k]} of {P * K}" for k in main))
print(f"T1 reading: {reading} -> {'holds' if t1 else 'fails'}")

# ---------- T2 ----------
hdr("T2 — how likely is she to write ＊? Raw probability of id 1 on her own 24 poems, 1920 steps")
ps = RAW[..., STAR]
mp = float(ps.mean())
lo, hi = ci(ps.mean(1))
flat = ps.flatten()
order_c = RAW.mean((0, 1)).argsort(descending=True).tolist()
rank = order_c.index(STAR) + 1
print(f"mean P(＊) {mp:.4f} [95% {lo:.4f}, {hi:.4f}]; bar 0.01, dispatch's expectation < 0.001")
print(f"median {float(flat.median()):.4f}, 5th percentile {float(torch.quantile(flat, 0.05)):.4f}, "
      f"95th percentile {float(torch.quantile(flat, 0.95)):.4f}, largest {float(flat.max()):.4f}")
print(f"per poem: lowest {float(ps.mean(1).min()):.4f}, highest {float(ps.mean(1).max()):.4f}")
print(f"rank of ＊ by mean probability: {rank} of 384. Top twelve: "
      + "  ".join(f"{show(c)} {float(RAW[..., c].mean()):.4f}" for c in order_c[:12]))
print(f"＊ is her single likeliest next character at {int((RAW.argmax(-1) == STAR).sum())} of {flat.numel()} steps; "
      f"P(＊) above 0.10 at {int((flat > 0.10).sum())}, above 0.01 at {int((flat > 0.01).sum())}, "
      f"below 0.001 at {int((flat < 0.001).sum())}")
P85 = (LP / TEMP).softmax(-1)[..., STAR]
print(f"at temperature 0.85, what generate() would have drawn from: mean P(＊) {float(P85.mean()):.4f}, "
      f"so about {80 * float(P85.mean()):.1f} per 80 characters; no ＊ at all in a poem with chance "
      f"{float((1 - P85).log().sum(1).exp().mean()):.3f}")
t2 = mp >= 0.01
print(f"T2: mean {mp:.4f} {'>=' if t2 else '<'} 0.01 -> {'holds' if t2 else 'fails'}")

hdr("VERDICT (rules from PREREG.md)")
if t1 and t2:
    verdict = "SUPPORTED"
elif t1 or t2:
    verdict = "PARTIALLY SUPPORTED"
elif reading == "UNDECIDED" and 0.001 <= mp <= 0.01:
    verdict = "NO STRUCTURE"
else:
    verdict = "REFUTED"
print(f"T1 {'holds' if t1 else 'fails'} ({reading}), T2 {'holds' if t2 else 'fails'} ({mp:.4f})")
print(f"verdict: {verdict}")

# ---------- S1 ----------
hdr("S1 — what kind of character does she take ＊ for?")
dg = (D["GENERIC"] - D["CHARACTER"])[..., STAR].mean(1)
lo, hi = ci(dg)
word = ("guesses from context" if lo > 0 else "some character, no idea which" if hi < 0 else "cannot tell")
print(f"(i) distance to CHARACTER (weighted by context) {float(mean_d['CHARACTER'][STAR]):.4f}, to GENERIC "
      f"(unweighted) {float(mean_d['GENERIC'][STAR]):.4f}; GENERIC - CHARACTER {float(dg.mean()):+.4f} "
      f"[95% {lo:+.4f}, {hi:+.4f}] -> {word}")
gd = mean_d["GENERIC"]
print(f"(ii) {below(-gd[CHAR], -gd[STAR]):.1%} of the CHARs sit farther from GENERIC than ＊ does "
      f"(CHARs: median {float(gd[CHAR].median()):.4f}, lowest {float(gd[CHAR].min()):.4f}, "
      f"{show(CHAR[int(gd[CHAR].argmin())])})")
like = mean_d["LIKE"]
best = sorted(CHAR, key=lambda c: float(like[c]))
print("(iii) CHARs whose effect is most like ＊'s: " + "  ".join(f"{show(c)} {float(like[c]):.4f}" for c in best[:8])
      + f"   (median CHAR {float(like[CHAR].median()):.4f})")
print("      BREAK tokens for scale: " + "  ".join(f"{show(b)} {float(like[b]):.4f}" for b in BREAK))
up = gain.argsort(descending=True).tolist()
print("(iv) next characters that gain after ＊ against CHARACTER: "
      + "  ".join(f"{show(c)} {float(next_char[c]):.3f}->{float(next_star[c]):.3f}" for c in up[:6]))
print("     and lose: " + "  ".join(f"{show(c)} {float(next_char[c]):.3f}->{float(next_star[c]):.3f}" for c in up[::-1][:6]))
print("     chance that a BREAK token comes next: " + ", ".join(
    f"{k} {float(v.mean()):.3f}" for k, v in brk.items()))
lo, hi = ci((brk["＊"] - brk["CHARACTER"]).mean(1))
print(f"     ＊ - CHARACTER {float((brk['＊'] - brk['CHARACTER']).mean()):+.3f} [95% {lo:+.3f}, {hi:+.3f}]")

# ---------- S2 ----------
hdr("S2 — what a gap costs: extra bits on the poem's own text, against the untouched poem")
wrong = torch.ones(P, K, N, dtype=torch.bool)
wrong[..., [STAR] + BREAK] = False
for i, ids in enumerate(POEMS):
    for j, s in enumerate(SLOTS[i]):
        wrong[i, j, ids[s]] = False
w1 = (cost1 * wrong).sum(-1) / wrong.sum(-1)
w9 = (cost9 * wrong).sum(-1) / wrong.sum(-1)
print(f"{'in the slot':<34s}{'next character':>16s}{'the nine after':>16s}")
print(f"{'＊':<33s}{float(cost1[..., STAR].mean()):16.3f}{float(cost9[..., STAR].mean()):16.3f}")
print(f"{'a wrong CHAR (mean of 375)':<34s}{float(w1.mean()):16.3f}{float(w9.mean()):16.3f}")
print(f"{'nothing, slot closed up':<34s}{float(left1.mean()):16.3f}{float(left9.mean()):16.3f}")
print(f"{'the CHARACTER average itself':<34s}{float(fill1.mean()):16.3f}{'-':>16s}")
for lab, a, b in (("next character", cost1[..., STAR], w1), ("the nine after", cost9[..., STAR], w9)):
    d = (a - b).mean(1)
    lo, hi = ci(d)
    print(f"＊ - wrong CHAR, {lab}: {float(d.mean()):+.3f} [95% {lo:+.3f}, {hi:+.3f}]")
    if lab == "next character":
        print("  -> " + ("＊ reads as don't-know, not as a wrong character" if hi < 0 else "no softer than a wrong character"))
for lab, a, b in (("next character", cost1[..., STAR], left1), ("the nine after", cost9[..., STAR], left9)):
    d = (a - b).mean(1)
    lo, hi = ci(d)
    print(f"＊ - nothing, {lab}: {float(d.mean()):+.3f} [95% {lo:+.3f}, {hi:+.3f}]")
cw = torch.stack([(cost1[..., z] * wrong[..., z]).sum() / wrong[..., z].sum() for z in CHAR])
print(f"share of single CHARs that cost more than ＊ at the next character: {below(-cw, -cost1[..., STAR].mean()):.1%}")

# ---------- S3 ----------
hdr("S3 — does ＊ call for more ＊?")
a, b = after[..., STAR].mean(1), after[..., CHAR].mean(-1).mean(1)
true_after = torch.tensor([[float(after[i, j, POEMS[i][s]]) for j, s in enumerate(SLOTS[i])] for i in range(P)], dtype=F64)
lo, hi = ci_ratio(a, b)
r = float(a.mean() / b.mean())
print(f"P(＊) right after ＊ {float(a.mean()):.4f}; right after a CHAR in the same slot {float(b.mean()):.4f}; "
      f"after the true character {float(true_after.mean()):.4f}; ratio {r:.2f} [95% {lo:.2f}, {hi:.2f}] -> "
      + ("＊ calls for more ＊" if r >= 2 else "the reverse" if r <= 0.5 else "no clear effect by the rule"))
print(f"of it, copied from the ＊ in the prompt {float(after_copy.mean()):.4f}, vocabulary branch "
      f"{float((after[..., STAR] - after_copy).mean()):.4f}")
top_after = sorted(range(N), key=lambda z: -float(after[..., z].mean()))
print("tokens after which ＊ is likeliest: " + "  ".join(f"{show(z)} {float(after[..., z].mean()):.4f}" for z in top_after[:8]))
print("and least likely: " + "  ".join(f"{show(z)} {float(after[..., z].mean()):.4f}" for z in top_after[::-1][:8]))
print(f"P(＊) for the slot itself, one step earlier: {float(slot_prior.mean()):.4f}")

# ---------- S4 ----------
hdr("S4 — the block lifted: 24 poems, same seeds, id 1 allowed")
FREE = [write(s, block=False) for s in SEEDS]


def longest(ids):
    best_run = run = 0
    for c in ids:
        run = run + 1 if c == STAR else 0
        best_run = max(best_run, run)
    return best_run


counts = [f.count(STAR) for f in FREE]
share = sum(counts) / (len(FREE) * STEPS)
print(f"＊ written: {sum(counts)} of {len(FREE) * STEPS} characters = {share:.4f} (expected from her blocked poems: "
      f"{float(P85.mean()):.4f}, ratio {share / float(P85.mean()):.2f}); poems with at least one: "
      f"{sum(c > 0 for c in counts)} of {len(FREE)}; most in one poem {max(counts)}; longest run {max(map(longest, FREE))}")
lo, hi = ci(torch.tensor(counts, dtype=F64) / STEPS)
print(f"share per character, 95% interval [{lo:.4f}, {hi:.4f}]; counts by seed: " + " ".join(map(str, counts)))
cnt = Counter(c for f in FREE for c in f[1:])
print("her commonest characters with the block lifted: " + "  ".join(f"{show(c)} {n}" for c, n in cnt.most_common(12)))
for k in sorted(range(P), key=lambda k: -counts[k])[:3]:
    print(f"  seed {SEEDS[k]} ({counts[k]} ＊): {text(FREE[k])}")
H_raw, H_cut = bits(RAW), bits(without_star(RAW))
print(f"entropy per character on the 24 poems: {float(H_raw.mean()):.3f} bits with id 1 in, {float(H_cut.mean()):.3f} "
      f"with it left out, difference {float((H_raw - H_cut).mean()):+.3f}")
print(f"  seeds 1-20, id 1 in: {float(H_raw[:20].mean()):.3f} (D06 baseline: 4.295); left out: {float(H_cut[:20].mean()):.3f}")

# ---------- S5 ----------
hdr("S5 — does she know where an unknown character belongs? The agents' own printed verse")
TEXTS, name = {}, None
for line in open(os.path.join(RUN, "natural.txt"), encoding="utf8").read().splitlines():
    if line.startswith("#"):
        continue
    if line.startswith("== "):
        name = line[3:].split(" |")[0]
        TEXTS[name] = []
    else:
        TEXTS[name].append(line)
rows = []
print(f"{'text':<18s}{'targets':>8s}{'unknown':>8s}{'P(＊) there':>12s}{'P(＊) at CHARs':>14s}")
for name, lines in TEXTS.items():
    s = "~" + "\n".join(lines)
    ids = m.encode(s)
    cache = {}
    lp = m.forward(torch.tensor([ids]), cache)[0]
    stars = torch.tensor([float(c == STAR) for c in ids], dtype=F64)
    for t in range(len(ids) - 1):
        ch = s[t + 1]
        kind = "unknown" if ch not in ID else "char" if ID[ch] in CHAR else "break"
        copied = float(cache["copy"][0, t] @ stars)
        rows.append(dict(name=name, t=t, ch=ch, kind=kind, p=float(lp[t, STAR].exp()), voc=float(lp[t, STAR].exp()) - copied,
                         left=s[max(0, t - 7):t + 1]))
    mine = [r for r in rows if r["name"] == name]
    u, c = [r["p"] for r in mine if r["kind"] == "unknown"], [r["p"] for r in mine if r["kind"] == "char"]
    print(f"{name:<18s}{len(mine):8d}{len(u):8d}" + (f"{sum(u) / len(u):12.4f}" if u else f"{'-':>12s}")
          + (f"{sum(c) / len(c):14.4f}" if c else f"{'-':>14s}"))
unk = sorted({r["ch"] for r in rows if r["kind"] == "unknown"})
kinds = Counter(r["kind"] for r in rows)
n_uc = kinds["unknown"] + kinds["char"]
print(f"in all {len(rows)} targets: {kinds['unknown']} unknown, {kinds['char']} CHAR, {kinds['break']} BREAK; unknown share of "
      f"the characters {kinds['unknown'] / n_uc:.3f}, of all targets {kinds['unknown'] / len(rows):.3f}")
print(f"unknown characters ({len(unk)} different): {''.join(unk)}")
print(f"sum of P(＊) over all targets {sum(r['p'] for r in rows):.1f} against {kinds['unknown']} that are unknown")


def auc_test(sel, key="p"):
    a = torch.tensor([r[key] for r in rows if sel(r) and r["kind"] == "unknown"], dtype=F64)
    b = torch.tensor([r[key] for r in rows if sel(r) and r["kind"] == "char"], dtype=F64)
    obs, pool, na = auc(a, b), torch.cat([a, b]), len(a)
    rk = (pool[:, None] > pool[None]).to(F64).sum(1) + ((pool[:, None] == pool[None]).to(F64).sum(1) + 1) / 2
    g = torch.Generator().manual_seed(SEED)
    pick = torch.rand(10000, len(pool), generator=g, dtype=F64).argsort(1)[:, :na]
    null = (rk[pick].sum(1) - na * (na + 1) / 2) / (na * len(b))
    return obs, (1 + int((null >= obs - 1e-12).sum())) / 10001, na, len(b), float(a.mean()), float(b.mean())


for lab, sel, key in (("all texts", lambda r: True, "p"), ("all texts, vocabulary branch only", lambda r: True, "voc"),
                      ("darwin alone", lambda r: r["name"] == "darwin", "p"),
                      ("darwin, vocabulary branch only", lambda r: r["name"] == "darwin", "voc"),
                      ("everything but darwin", lambda r: r["name"] != "darwin", "p")):
    obs, p, na, nb, ma, mb = auc_test(sel, key)
    print(f"  {lab}: AUC {obs:.3f}, one-sided p {p:.4f} ({na} unknown, {nb} CHAR; mean P(＊) {ma:.4f} against {mb:.4f})")
    if lab == "all texts":
        print("  -> " + ("yes, she does by the rule" if obs >= 0.65 and p < 0.05 else "not shown by the rule"))
print("  where she most expects one, in these texts:")
for r in sorted((r for r in rows if r["kind"] != "break"), key=lambda r: -r["p"])[:8]:
    print(f"    {r['name']}: …{text(r['left'])} -> {r['p']:.3f}; it was {r['ch']} ({r['kind']})")
print("  her own poems, highest P(＊), one per poem:")
seen_poems = set()
for k in flat.argsort(descending=True).tolist():
    i, t = divmod(k, STEPS)
    if i in seen_poems:
        continue
    seen_poems.add(i)
    print(f"    seed {SEEDS[i]} t={t}: …{text(POEMS[i][max(0, t - 9):t + 1])} -> {float(ps[i, t]):.3f}; she wrote {show(POEMS[i][t + 1])}")
    if len(seen_poems) == 8:
        break
groups = {}
for i in range(P):
    for t in range(STEPS):
        groups.setdefault(POEMS[i][t], []).append(float(ps[i, t]))
common = sorted(((sum(v) / len(v), c, len(v)) for c, v in groups.items() if len(v) >= 20), reverse=True)
print("  mean P(＊) after each character that occurs 20 times or more, highest first: "
      + "  ".join(f"{show(c)} {p:.4f} (n {n})" for p, c, n in common))

# ---------- S6 ----------
hdr("S6 — are two ＊ the same character to her?")
g = torch.Generator().manual_seed(SEED)
two = torch.zeros(P, 4, 3, dtype=F64)                                # ＊＊, same, different
for i, ids in enumerate(POEMS):
    pairs = [(a, b) for a in range(8, 36) for b in range(a + 6, 71) if ids[a] in CHAR and ids[b] in CHAR]
    fresh = [c for c in CHAR if c not in ids]
    for j, k in enumerate(torch.randperm(len(pairs), generator=g)[:4].tolist()):
        s1, s2 = pairs[k]
        c = [fresh[q] for q in torch.randperm(len(fresh), generator=g)[:60].tolist()]
        batch = torch.tensor([ids[:s2 + 1]]).repeat(41, 1)
        batch[0, [s1, s2]] = STAR
        batch[1:21, s1] = batch[1:21, s2] = torch.tensor(c[:20])
        batch[21:, s1], batch[21:, s2] = torch.tensor(c[20:40]), torch.tensor(c[40:])
        cache = {}
        m.forward(batch, cache)
        got = cache["copy"][:, s2, s1 + 1]
        two[i, j] = torch.stack([got[0], got[1:21].mean(), got[21:].mean()])
a, b, c = (two[..., k].mean(1) for k in range(3))
num, den = a - c, b - c
share6 = float(num.mean() / den.mean())
lo, hi = ci_ratio(num, den)
print(f"copy mass on what followed the first one, 96 pairs: ＊＊ {float(a.mean()):.4f}, the same CHAR twice {float(b.mean()):.4f}, "
      f"two different CHARs {float(c.mean()):.4f}")
print(f"share {share6:.2f} [95% {lo:.2f}, {hi:.2f}] -> "
      + ("yes, two unknowns count as the same character" if share6 >= 0.5 else "no" if share6 <= 0.1 else "partly"))

# ---------- S7 ----------
hdr("S7 — named prompts (display only; raw odds, ＊ included)")


def top5(lp):
    return "  ".join(f"{show(c)} {float(lp[c].exp()):.2f}" for c in lp.argsort(descending=True)[:5].tolist())


for a, b in (("~我＊你", "~我愛你"), ("~＊我愛你", "~月我愛你"), ("~我愛＊", "~我愛你"), ("~我愛你＊", "~我愛你。"),
             ("~今夜的＊", "~今夜的月"), ("~＊", "~我"), ("~＊＊＊", "~我我我")):
    la, lb = (m.forward(torch.tensor([m.encode(x)]))[0] for x in (a, b))
    k = a.index("＊")
    print(f"{a}   after the ＊:   {top5(la[k])}   P(＊) {float(la[k, STAR].exp()):.3f}")
    print(f"{b}   same place:     {top5(lb[k])}   P(＊) {float(lb[k, STAR].exp()):.3f}")
    if len(a) - 1 > k:
        print(f"{a}   end of prompt:  {top5(la[-1])}   P(＊) {float(la[-1, STAR].exp()):.3f}")
        print(f"{b}   same place:     {top5(lb[-1])}   P(＊) {float(lb[-1, STAR].exp()):.3f}")
for prompt in ("~我＊你", "~我愛＊", "~今夜的＊"):
    for sd in (11, 12):
        print(f"  {prompt} seed {sd}: {text(write(sd, prompt=prompt, n=40))}")

# ---------- S8 ----------
hdr("S8 — geometry: ＊ among the 376 CHARs")
DESC = m.W["descriptors"]
nC = len(CHAR)
for space, side in (("embed", "input"), ("unembed", "output")):
    M = getattr(m, space)
    ownv, proj = m.W[side + ".word"].T, (m.W[side + ".meaning"] @ DESC).T
    X = M[CHAR]
    mu = X.mean(0)
    others = (nC * mu - X) / (nC - 1)
    d, ds = (X - others).norm(dim=1), float((M[STAR] - mu).norm())
    cosm = torch.cosine_similarity(X, others, dim=1)
    U = M / M.norm(dim=1, keepdim=True)
    S = U @ U.T
    S[:, :2] = -torch.inf
    S.fill_diagonal_(-torch.inf)
    best_cos = S.max(1).values
    p5 = float(torch.quantile(best_cos[CHAR], 0.05))
    near_mean, corner = below(d, ds) < 0.05, float(best_cos[STAR]) < p5
    print(f"{space}: distance to the CHAR mean {ds:.3f}, above {below(d, ds):.1%} of the CHARs (their median {float(d.median()):.3f}) "
          f"-> near the mean: {near_mean}")
    print(f"  length {float(M[STAR].norm()):.3f}, above {below(X.norm(dim=1), M[STAR].norm()):.1%} of the CHARs (median "
          f"{float(X.norm(dim=1).median()):.3f}); length of the mean itself {float(mu.norm()):.3f}; cosine to it "
          f"{float(torch.cosine_similarity(M[STAR], mu, dim=0)):+.3f}, above {below(cosm, torch.cosine_similarity(M[STAR], mu, dim=0)):.1%}")
    print(f"  best cosine {float(best_cos[STAR]):.3f}; 5th percentile of the CHARs' best {p5:.3f}, median {float(best_cos[CHAR].median()):.3f} "
          f"-> own corner: {corner}")
    for lab, Y in (("whole vector", M), ("own vector", ownv), ("descriptor part", proj)):
        Yn = Y / Y.norm(dim=1, keepdim=True).clamp_min(1e-300)
        c = Yn @ Yn[STAR]
        c[:2] = -torch.inf
        nb = c.argsort(descending=True).tolist()[:8]
        print(f"  neighbours, {lab:<16s} (length {float(Y[STAR].norm()):.3f}, above {below(Y[CHAR].norm(dim=1), Y[STAR].norm()):.1%}): "
              + "  ".join(f"{show(k)} {float(c[k]):.2f}" for k in nb))
print(f"cosine of ＊'s embed row with its own unembed row {float(torch.cosine_similarity(m.embed[STAR], m.unembed[STAR], dim=0)):.3f}; "
      f"CHARs: median {float(torch.cosine_similarity(m.embed[CHAR], m.unembed[CHAR], dim=1).median()):.3f}")

# ---------- S9 ----------
hdr("S9 — ＊'s descriptor column")
tags = DESC[:96] > 0.3
on = [r for r in range(96) if bool(tags[r, STAR])]
per_char = tags[:, CHAR].sum(0).to(F64)
print(f"tags on for ＊ in rows 0-95: {len(on)} ({', '.join(map(str, on)) or 'none'}); CHARs have {int(per_char.min())} to "
      f"{int(per_char.max())}, median {float(per_char.median()):.0f}; CHARs with none: {int((per_char == 0).sum())} -> blank: {not on}")
for r in on:
    mem = [c for c in DESC[r].argsort(descending=True).tolist() if bool(tags[r, c])]
    print(f"  row {r}: ＊ {float(DESC[r, STAR]):+.2f}; on for {len(mem)}: {text(mem)}")
print("  tags on for the BREAK tokens: " + "  ".join(
    f"{show(b)} {','.join(str(r) for r in range(96) if bool(tags[r, b])) or 'none'}" for b in BREAK))
cont, z_mean, z_sd = DESC[96:], DESC[96:][:, CHAR].mean(1), DESC[96:][:, CHAR].std(1)
z = (cont[:, STAR] - z_mean) / z_sd
far = [k for k in z.abs().argsort(descending=True).tolist() if abs(float(z[k])) > 2]
print(f"rows 96-127: {len(far)} of 32 more than 2 sd from the CHAR mean" + (": " + "  ".join(f"row {96 + k} {float(z[k]):+.1f}" for k in far) if far else ""))
print("  ＊'s values: " + " ".join(f"{float(v):+.2f}" for v in cont[:, STAR]))
print("  BREAK tokens, mean absolute z over these rows: " + "  ".join(
    f"{show(b)} {float(((cont[:, b] - z_mean) / z_sd).abs().mean()):.2f}" for b in BREAK)
    + f"   ＊ {float(z.abs().mean()):.2f}   CHARs {float(((cont[:, CHAR] - z_mean[:, None]) / z_sd[:, None]).abs().mean()):.2f}")
print(f"column length: ＊ {float(DESC[:, STAR].norm()):.3f}, CHARs {float(DESC[:, CHAR].norm(dim=0).min()):.3f} to "
      f"{float(DESC[:, CHAR].norm(dim=0).max()):.3f}, BREAK " + " ".join(f"{show(b)} {float(DESC[:, b].norm()):.3f}" for b in BREAK))
Dn = (DESC / DESC.norm(dim=0, keepdim=True).clamp_min(1e-300)).T
c = Dn @ Dn[STAR]
c[STAR] = -torch.inf
print("  nearest columns: " + "  ".join(f"{show(k)} {float(c[k]):.2f}" for k in c.argsort(descending=True)[:8].tolist()))

# ---------- S10 ----------
hdr("S10 — attention with ＊ in the slot, as a ratio to the mean CHAR there (queries 1-10 later)")
print(f"{'':<9s}{'slot: ＊':>10s}{'CHAR':>9s}{'ratio':>8s}{'95% interval':>18s}{'above':>8s}   {'place after: ＊':<15s}{'CHAR':>7s}{'ratio':>8s}")
for h, (lab, _) in enumerate(MAPS):
    a, b = seen[:, :, h, STAR].mean(1), seen[:, :, h][..., CHAR].mean(-1).mean(1)
    an, bn = seen_next[:, :, h, STAR].mean(1), seen_next[:, :, h][..., CHAR].mean(-1).mean(1)
    r, (lo, hi) = float(a.mean() / b.mean()), ci_ratio(a, b)
    each = seen[:, :, h].mean((0, 1))
    word = "looks past it" if r <= 0.5 else "singles it out" if r >= 2 else "like any character"
    print(f"{lab:<9s}{float(a.mean()):9.4f}{float(b.mean()):9.4f}{r:8.2f}{f'[{lo:.2f}, {hi:.2f}]':>18s}{below(each[CHAR], each[STAR]):8.1%}   "
          f"{float(an.mean()):<14.4f}{float(bn.mean()):7.4f}{float(an.mean() / bn.mean()):8.2f}   -> {word}")
print("where the query at the slot itself looks (share of the row; the pointer's row sums to the copy budget):")
print(f"{'':<9s}{'':<6s}" + "".join(f"{x:>8s}" for x in ("itself", "1 back", "2 back", "3-5", "6+")) + f"{'sum':>8s}")
for h, (lab, _) in enumerate(MAPS):
    for q, who in enumerate(("＊", "CHAR")):
        v = own[:, :, h, :, q].mean((0, 1))
        print(f"{lab:<9s}{who:<{5 if who == '＊' else 6}s}" + "".join(f"{float(x):8.3f}" for x in v) + f"{float(v.sum()):8.3f}")

# ---------- S11 ----------
hdr("S11 — the fixed output bias, and how far context moves ＊'s score")
B = m.W["bias"]
same = bool((B == B[:1]).all())
lse = float(torch.logsumexp(B[0], 0))
prior = B[0].softmax(0)
rk = int((B[0] > B[0, STAR]).sum()) + 1
print(f"bias identical at every position: {same}; log-sum-exp over the 384 values {lse:+.6f} -> log-frequency table: {abs(lse) <= 0.01}")
print(f"＊'s entry {float(B[0, STAR]):+.4f} = share {float(prior[STAR]):.4f}, rank {rk} of 384. Largest: "
      + "  ".join(f"{show(c)} {float(prior[c]):.4f}" for c in B[0].argsort(descending=True)[:10].tolist()))
print("smallest: " + "  ".join(f"{show(c)} {float(prior[c]):.6f}" for c in B[0].argsort()[:6].tolist()))
print(f"she gives ＊ {mp:.4f} on her own poems, {mp / float(prior[STAR]):.2f} times that share")


def final_state(ids):
    """Daughter.forward up to the state the unembedding reads."""
    W, x = m.W, m.embed[ids]
    norm = lambda y: y / (y.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()  # noqa: E731
    for l in range(2):
        h, add = norm(x), 0
        for k in range(2):
            n = f"layers.{l}.heads.{k}"
            add = add + m._scores(h, n, k).softmax(-1) @ (h @ W[n + ".v"].T) @ W[n + ".o"].T
        x = x + add
        x = x + (norm(x) @ W[f"layers.{l}.first"].T).relu() @ W[f"layers.{l}.second"].T
    return norm(x)


X = final_state(torch.tensor([p[:STEPS] for p in POEMS]))
ctx = X @ m.unembed.T                                                # [24, 80, 384]
both = torch.cat([ctx + B[:STEPS], m._scores(X, "pointer", 2)], -1).softmax(-1)
err = float((both[..., STAR] - ps).abs().max())
if err > 1e-12:
    stop(f"my final state does not give the stock P(＊): {err:.1e}")
mu_c, sd_c = ctx.mean((0, 1)), ctx.flatten(0, 1).std(0)
print(f"context part of ＊'s score (state . unembed row; reproduces P(＊) within {err:.0e}): mean {float(mu_c[STAR]):+.3f}, "
      f"above {below(mu_c[CHAR], mu_c[STAR]):.1%} of the CHARs (median {float(mu_c[CHAR].median()):+.3f}); sd across steps "
      f"{float(sd_c[STAR]):.3f}, above {below(sd_c[CHAR], sd_c[STAR]):.1%} (median {float(sd_c[CHAR].median()):.3f})")
print("\nEND OF THE PREREGISTERED PART")

# ==========================================================================================
# EXPLORATORY — written after the results above had been seen (PREREG.md, Deviations).
# Nothing below feeds the verdict.
# ==========================================================================================
hdr("E1 (exploratory) — the bias is a count of her training text")
rel = B[0].exp() / B[0].exp().min()
off = float((rel - rel.round()).abs().max())
COUNT = rel.round() - 1
total = int(COUNT.sum())
print(f"log-sum-exp {lse:.6f}; ln 384 = {math.log(N):.6f}. So the entries are ln(384 x share), not ln(share)")
print(f"in units of the smallest entry all 384 are whole numbers (largest miss {off:.4f}). Read as count + 1: {total:,} tokens")
print(f"so a character's share of the text is (count + 1) / {total + N:,}, and count = {total + N:,} / 384 x exp(bias) - 1")
print(f"`~` was counted {int(COUNT[0]):,} times; the sampler page says 1,689 excerpts")
one_byte = int(COUNT[ID[chr(10)]] + COUNT[ID[' ']])
print(f"without the `~` marks {total - int(COUNT[0]):,} characters; at 3 bytes each (1 for {one_byte:,} line breaks and spaces) "
      f"{(3 * (total - int(COUNT[0]) - one_byte) + one_byte) / 1000:.1f} KB; the sampler page says 163 KB")
print(f"＊ was counted {int(COUNT[STAR]):,} times = {float(COUNT[STAR]) / total:.2%} of the tokens, "
      f"{total / float(COUNT[STAR]):.0f} tokens apart on average; rank {rk}")
print("commonest: " + "  ".join(f"{show(c)} {int(COUNT[c]):,}" for c in COUNT.argsort(descending=True)[:10].tolist()))
print("never counted: " + " ".join(show(c) for c in range(N) if COUNT[c] == 0))

hdr("E2 (exploratory) — which half of ＊'s input vector makes it a character?")
own_v = m.W["input.word"][:, STAR].clone()
given = m.W["input.meaning"] @ DESC[:, STAR]
g = torch.Generator().manual_seed(SEED)
rnd = torch.randn(20, len(own_v), generator=g, dtype=F64)
rnd = rnd / rnd.norm(dim=1, keepdim=True) * own_v.norm()
stock = m.embed[STAR].clone()
variants = [stock, own_v, given, torch.zeros_like(stock)] + [given + v for v in rnd]
E2 = torch.zeros(P, K, len(variants), 6, dtype=F64)                  # four distances, cost, P(＊) next
QV = torch.zeros(P, K, 4, N, dtype=F64)
for v, vec in enumerate(variants):
    m.embed[STAR] = vec
    for i, ids in enumerate(POEMS):
        for j, s in enumerate(SLOTS[i]):
            lp = m.forward(torch.tensor([ids[:s] + [STAR]]))[0, -1]
            q = without_star(lp.exp())
            if v < 4:
                QV[i, j, v] = q
            E2[i, j, v, :4] = jsd(q.expand(4, N), REFS[i, j])
            E2[i, j, v, 4] = loss(lp, ids[s + 1]) - loss(LP[i, s], ids[s + 1])
            E2[i, j, v, 5] = lp[STAR].exp()
m.embed[STAR] = stock
again = m.forward(torch.tensor([p[:STEPS] for p in POEMS]))
assert torch.equal(again, LP) and torch.allclose(own_v + given, stock)
print(f"{'':<37s}" + "".join(f"{k:>10s}" for k in READ) + f"{'cost':>8s}{'P(＊) next':>10s}   closest of the first three")
tab = E2.mean((0, 1))
RND = tab[4:]
for lab, row in (("＊ as it is", tab[0]), ("its own vector only", tab[1]), ("its descriptor part only", tab[2]),
                 ("an empty input (all zeros)", tab[3]), ("descriptor + random own vector (20)", RND.mean(0))):
    print(f"{lab:<{36 if '＊' in lab else 37}s}" + "".join(f"{float(x):10.4f}" for x in row[:4]) + f"{float(row[4]):8.3f}{float(row[5]):11.4f}"
          + f"   {READ[int(row[:3].argmin())]}")
c3 = Counter(READ[int(row[:3].argmin())] for row in RND)
print("(cost = extra bits at the poem's next character, as in S2)")
print("the 20 random vectors one by one: " + ", ".join(f"{k} {n}" for k, n in c3.items())
      + f"; distance to GENERIC from {float(RND[:, 3].min()):.4f} to {float(RND[:, 3].max()):.4f}")
print(f"against ＊ as it is: {int((RND[:, 3] < tab[0, 3]).sum())} of 20 come closer to GENERIC, {int((RND[:, 1] > tab[0, 1]).sum())} of 20 sit "
      f"farther from BREAK, {int((RND[:, 4] < tab[0, 4]).sum())} of 20 cost less, {int((RND[:, 5] > tab[0, 5]).sum())} of 20 call for more ＊")
print(f"distance between her odds after ＊ and after an empty input {float(jsd(QV[:, :, 0], QV[:, :, 3]).mean()):.4f}; "
      f"after ＊ and after the CHAR most like it ({show(best[0])}) {float(like[best[0]]):.4f}")
print("model restored after the test: its odds on the 24 poems are bit-identical")

hdr("E3 (exploratory) — does she use the context to guess who is missing?")
dist4 = {"neither (GENERIC)": D["GENERIC"][..., STAR], "base rate only": FACT[..., 0],
         "context only": FACT[..., 1], "context and base rate (CHARACTER)": D["CHARACTER"][..., STAR]}
print("distance from ＊ to the average CHAR, weighted by: " + ", ".join(f"{k} {float(v.mean()):.4f}" for k, v in dist4.items()))
v4 = list(dist4.values())
for lab, a, b in (("without the base rate", v4[0], v4[2]), ("with it", v4[1], v4[3])):
    d = (a - b).mean(1)
    lo, hi = ci(d)
    print(f"  gain from context {lab}: {float(d.mean()):+.4f} [95% {lo:+.4f}, {hi:+.4f}]")

hdr("E4 (exploratory) — 200 fresh poems, seeds 101..300, blocked and free")
FS = list(range(101, 301))
blocked = [m.encode(poem(m, s)) for s in FS]
free = [write(s, block=False) for s in FS]
pick200 = torch.randint(0, 200, (BOOT, 200), generator=torch.Generator().manual_seed(SEED))


def ci200(v):
    return quant(v[pick200].mean(1))


lpb = torch.cat([m.forward(torch.tensor([p[:STEPS] for p in blocked[k:k + 50]])) for k in range(0, 200, 50)])
pb = lpb[..., STAR].exp().mean(1)
lo, hi = ci200(pb)
means = lpb.exp().mean((0, 1))
print(f"blocked: mean raw P(＊) {float(pb.mean()):.4f} [95% {lo:.4f}, {hi:.4f}], rank {int((means > means[STAR]).sum()) + 1} of 384; "
      f"at temperature 0.85 {float((lpb / TEMP).softmax(-1)[..., STAR].mean()):.4f}")
fc = torch.tensor([f.count(STAR) for f in free], dtype=F64)
lo, hi = ci200(fc / STEPS)
p85 = float((lpb / TEMP).softmax(-1)[..., STAR].mean())
print(f"free: ＊ is {float(fc.mean()) / STEPS:.4f} of the characters [95% {lo:.4f}, {hi:.4f}], {float(fc.mean()):.1f} per poem, "
      f"{float(fc.mean()) / STEPS / p85:.1f} times the blocked rate and {float(fc.mean()) / STEPS / (float(COUNT[STAR]) / total):.1f} times its share of the training text; "
      f"poems with at least one {int((fc > 0).sum())} of 200; most in one poem {int(fc.max())}; longest run {max(map(longest, free))}")
tally = {k: [0, 0] for k in ("no ＊ on the page yet", "＊ on the page, not the last character", "right after ＊")}
for f in free:
    for t in range(1, len(f)):
        k = ("right after ＊" if f[t - 1] == STAR else "＊ on the page, not the last character" if STAR in f[:t] else "no ＊ on the page yet")
        tally[k][0] += f[t] == STAR
        tally[k][1] += 1
print("rate of writing ＊: " + "; ".join(f"{k} {a / b:.4f} ({a} of {b})" for k, (a, b) in tally.items()))
CLASSIC = [c for c in range(N) if bool(tags[85, c])]


def rates(p):
    body = [c for c in p[1:] if c != STAR]
    n = len(body)
    return [body.count(ID["我"]) / n, body.count(ID["你"]) / n, body.count(ID["愛"]) / n,
            "".join(V[c] for c in p).count("愛你"), sum(c in CLASSIC for c in body) / n, body.count(ID["~"]) / n]


rb, rf = torch.tensor([rates(p) for p in blocked], dtype=F64), torch.tensor([rates(p) for p in free], dtype=F64)
print("does the block change the rest of what she writes? (shares of the characters other than ＊; 愛你 per poem)")
for q, lab in enumerate(("我", "你", "愛", "愛你 per poem", "the 'classical' tag (row 85)", "~")):
    d = rf[:, q] - rb[:, q]
    lo, hi = ci200(d)
    print(f"  {lab}: blocked {float(rb[:, q].mean()):.4f}, free {float(rf[:, q].mean()):.4f}, difference {float(d.mean()):+.4f} [95% {lo:+.4f}, {hi:+.4f}]")

hdr("E5 (exploratory) — ＊ at the opening of a passage")
top_steps = [(i, t) for i in range(P) for t in range(STEPS) if int(RAW[i, t].argmax()) == STAR]
print("first character of a poem, raw odds: " + "  ".join(f"{show(c)} {float(RAW[0, 0, c]):.3f}" for c in RAW[0, 0].argsort(descending=True)[:8].tolist()))
n_tilde = sum(POEMS[i][t] == ID["~"] for i in range(P) for t in range(STEPS))
at_t = sum(POEMS[i][t] == ID["~"] for i, t in top_steps)
print(f"of the {len(top_steps)} steps where ＊ is her first choice, {at_t} come right after a `~`; there are {n_tilde} such openings in all")

hdr("E6 (exploratory) — is a high P(＊) a sign that she is unsure?")


def ranks(x):
    r = torch.empty_like(x)
    r[x.argsort()] = torch.arange(1, len(x) + 1, dtype=x.dtype)
    return r


def pearson(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


flatP = RAW.flatten(0, 1)                                            # [1920, 384]
Hn = torch.special.entr(flatP).sum(-1)
rest = (Hn[:, None] - torch.special.entr(flatP)) / (1 - flatP) + torch.log1p(-flatP)
rho = torch.tensor([pearson(ranks(flatP[:, z]), ranks(rest[:, z])) for z in range(N)], dtype=F64)
print(f"rank correlation of P(token) with the entropy of the other 383, over 1920 steps: ＊ {float(rho[STAR]):.3f}; "
      f"CHARs median {float(rho[CHAR].median()):.3f}, 95th percentile {float(torch.quantile(rho[CHAR], 0.95)):.3f}; "
      f"＊ is above {below(rho[CHAR], rho[STAR]):.1%} of them")
logZ = (ctx[..., STAR] + B[0, STAR] - LP[..., STAR]).flatten()
cf = ctx.flatten(0, 1)
part = torch.tensor([float(torch.cov(torch.stack([-logZ, cf[:, z] - logZ]))[0, 1] / (cf[:, z] - logZ).var()) for z in range(N)], dtype=F64)
print(f"share of the swings in her log-odds for a token that comes from the competition rather than its own score: "
      f"＊ {float(part[STAR]):.2f}, CHARs median {float(part[CHAR].median()):.2f}; ＊ is above {below(part[CHAR], part[STAR]):.1%} of them")
order_h = rest[:, STAR].argsort()
q = len(order_h) // 4
print(f"mean P(＊) in the quarter of steps where she is surest {float(flatP[order_h[:q], STAR].mean()):.4f}, "
      f"in the quarter where she is least sure {float(flatP[order_h[-q:], STAR].mean()):.4f}")

hdr("E7 (exploratory) — descriptor row 127")
v = DESC[127]
members = [c for c in v.argsort(descending=True).tolist() if float(v[c]) > 0.3]
others7 = [c for c in range(N) if c not in members]
print(f"row 127 is {float(v[STAR]):+.2f} for ＊; above 0.3 for {len(members)}: {text(members)}; "
      f"all others between {float(v[others7].min()):+.3f} and {float(v[others7].max()):+.3f}")

hdr("E8 (exploratory) — after which characters does she expect ＊?")
af = after.mean((0, 1))
lc = COUNT[CHAR]
print(f"rank correlation over the 376 CHARs between P(＊) after a character and how often it was counted: "
      f"{pearson(ranks(af[CHAR]), ranks(lc + 1e-6 * torch.arange(len(CHAR), dtype=F64))):+.3f}")
MODERN = [ID[c] for c in "那呢啊就沒吧個很啦哪怎嘛"]                  # D03's list of modern particles
rest8 = [c for c in CHAR if c not in CLASSIC + MODERN]
print(f"mean P(＊) after the {len(CLASSIC)} characters of the 'classical' tag ({text(CLASSIC)}) {float(af[CLASSIC].mean()):.4f}; "
      f"after D03's {len(MODERN)} modern particles ({text(MODERN)}) {float(af[MODERN].mean()):.4f}; after the other CHARs {float(af[rest8].mean()):.4f}; "
      f"AUC classical against modern {auc(af[CLASSIC], af[MODERN]):.3f}")

hdr("E9 (exploratory) — the same control when she writes: ＊'s unembed row emptied, only the fixed bias left")
VERSE = [(name, "~" + "\n".join(lines)) for name, lines in TEXTS.items()]


def verse_scores():
    """Per target of the printed verse: kind, P(＊), bits paid for the true next character."""
    got = []
    for _, s in VERSE:
        lp = m.forward(torch.tensor([m.encode(s)]))[0]
        for t in range(len(s) - 1):
            ch = s[t + 1]
            got.append(("unknown" if ch not in ID else "char" if ID[ch] in CHAR else "break",
                        float(lp[t, STAR].exp()), -float(lp[t, ID.get(ch, STAR)]) / LN2))
    return got


row_v = m.unembed[STAR].clone()
v_full = verse_scores()
m.unembed[STAR] = 0
P0 = m.forward(torch.tensor([p[:STEPS] for p in POEMS]))[..., STAR].exp()
v_none = verse_scores()
m.unembed[STAR] = row_v
assert torch.equal(m.forward(torch.tensor([p[:STEPS] for p in POEMS])), LP)
lo, hi = ci((ps - P0).mean(1))
print(f"mean P(＊) on her 24 poems: with her row {mp:.4f}, with an empty row {float(P0.mean()):.4f}; difference {float((ps - P0).mean()):+.4f} "
      f"[95% {lo:+.4f}, {hi:+.4f}]; rank correlation between the two over 1920 steps {pearson(ranks(ps.flatten()), ranks(P0.flatten())):.3f}")
now_c = torch.tensor([p[:STEPS] for p in POEMS])
for lab, group in (("a `~`", [ID["~"]]), ("a 'classical' character", CLASSIC), ("a modern particle", MODERN)):
    sel = torch.isin(now_c, torch.tensor(group))
    print(f"  right after {lab} (n {int(sel.sum())}): with her row {float(ps[sel].mean()):.4f}, empty row {float(P0[sel].mean()):.4f}")
for lab, got in (("with her row", v_full), ("empty row", v_none)):
    u = torch.tensor([x[1] for x in got if x[0] == "unknown"], dtype=F64)
    c = torch.tensor([x[1] for x in got if x[0] == "char"], dtype=F64)
    print(f"  the agents' printed verse, {lab}: AUC {auc(u, c):.3f}; bits per target {sum(x[2] for x in got) / len(got):.3f}, "
          f"at the {len(u)} unknown ones {sum(x[2] for x in got if x[0] == 'unknown') / len(u):.3f}")
print("model restored after the test: its odds on the 24 poems are bit-identical")
print("\nEND OF OUTPUT")
print(f"runtime {time.time() - T_START:.0f} s", file=sys.stderr)
