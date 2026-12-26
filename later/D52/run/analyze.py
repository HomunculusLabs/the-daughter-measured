"""D52 — ghost words: the never-fed vocabulary (run 20261225-wave7-D52).

Preregistered in PREREG.md next to this file. Every number the brief quotes is printed here.
The weights file is only read. Card edits are worked out from the traced states and checked against fresh Daughter
instances built from an edited copy of the weights (D28's pattern).
Deterministic: same weights and seeds give the same output, run times aside.
"""
import gzip
import hashlib
import os
import resource
import sys
import time
import traceback
import warnings

sys.dont_write_bytecode = True  # leave no files outside this run dir
warnings.filterwarnings("ignore")
RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN))
D15 = os.path.join(LANE, "runs", "20261224-wave2-D15")
sys.path.insert(0, LANE)
from tools.common import WDIR, Daughter, load  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

torch.set_grad_enabled(False)
sys.stdout.reconfigure(line_buffering=True)

T0 = time.time()
SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
F64, SEED, LEN, TEMP, INF = torch.float64, 20261225, 80, 0.85, float("inf")
FIRST, N, BOOT, SLOTS, SPOTS, CARDS, SHOW = 5200001, 4000, 2000, 300, 200, 200, 200
SMOKE = os.environ.get("D52_SMOKE")              # a folder: tiny run on throwaway seeds, to catch crashes only
OUTDIR = SMOKE or RUN
if SMOKE:
    FIRST, N, BOOT, SLOTS, SPOTS, CARDS, SHOW = 9001, 60, 200, 8, 10, 12, 4
TS = [0.85, 1.0, 1.2, 1.5, 2.0]
LANE_CATS, LANE_POEMS = 47, 227299               # recount for the public repo, default settings

stock = load(threads=1)
V, ID, W = stock.vocab, stock.id, stock.W
H, ROOT = stock.c["width"] // 2, stock.c["width"] ** 0.5
D = W["descriptors"]                             # [128 rows, 384 characters]
IW, OW = W["input.word"], W["output.word"]       # her own vectors, [128, 384]
IM, OM = W["input.meaning"], W["output.meaning"]  # the shared maps that read a card, [128, 128 rows]
EMB, UNE = stock.embed, stock.unembed            # [384, 128]
WT = {k: v.T.contiguous() for k, v in W.items()}
UP = torch.ones(128, 128, dtype=torch.bool).triu(1)
BIAS = W["bias"][0]

STAR, CAT, LUCK, TIL = 1, ID["貓"], ID["幸"], ID["~"]
SIGNS = [ID[c] for c in "~＊。，？！\n "]
WORDS = [i for i in range(384) if i not in SIGNS]


def show(s):
    return "".join({"\n": "⏎", " ": "␣"}.get(c, c) for c in s)


def hdr(s):
    print("\n" + "=" * 110 + f"\n{s}\n" + "=" * 110)


def note(s):
    print(f"[{time.time() - T0:.0f} s] {s}", file=sys.stderr)
    with open(os.path.join(OUTDIR, "progress.log"), "a") as f:
        f.write(f"[{time.time() - T0:.0f} s] {s}\n")


def blocked(why):
    print(f"BLOCKED: {why}\nVERDICT: BLOCKED")
    sys.exit(1)


def gen(salt=0):
    return torch.Generator().manual_seed(SEED + salt)


def file_sha():
    with open(os.path.join(WDIR, "model.safetensors"), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def norm(x):
    return x / (x.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()


def q(x, *ps):
    return [float(v) for v in torch.quantile(x, torch.tensor(ps, dtype=F64))]


def med(x, dim=-1):
    return torch.quantile(x, 0.5, dim=dim)


# ======================================================================================
# her arithmetic, in three forms: writing many poems, reading text (any vectors), one more character
# ======================================================================================
HEADS = [f"layers.{l}.heads.{i}" for l in range(2) for i in range(2)]


def write(seeds, prompt="~", n=LEN, temp=TEMP):
    """stock.generate(prompt, n, temp, seed) for many seeds at once, keeping keys and values (D08, D28).
    Valid while prompt + n <= 128."""
    P, B = stock.encode(prompt), len(seeds)
    L = len(P) + n
    gens = [torch.Generator().manual_seed(s) for s in seeds]
    ids = torch.zeros(B, L, dtype=torch.long)
    ids[:, :len(P)] = torch.tensor(P)
    KEY = {k: torch.zeros(B, L, 2 * H, dtype=F64) for k in HEADS + ["pointer"]}
    VAL = {k: torch.zeros(B, L, 2 * H, dtype=F64) for k in HEADS}
    prev = {k: torch.zeros(B, H, dtype=F64) for k in KEY}

    def score(h, name, i, t):
        k = h @ WT[name + ".k"]
        KEY[name][:, t, :H], KEY[name][:, t, H:] = prev[name], k[:, H:]
        prev[name] = k[:, :H]
        return (KEY[name][:, :t + 1] @ (h @ WT[name + ".q"])[:, :, None])[:, :, 0] / ROOT + W[f"position.{i}"][t, :t + 1]

    for t in range(L - 1):
        x = EMB[ids[:, t]]
        for l in range(2):
            h, add = norm(x), 0
            for i in range(2):
                k = f"layers.{l}.heads.{i}"
                a = score(h, k, i, t).softmax(-1)
                VAL[k][:, t] = h @ WT[k + ".v"]
                add = add + (a[:, None] @ VAL[k][:, :t + 1])[:, 0] @ WT[k + ".o"]
            x = x + add
            x = x + (norm(x) @ WT[f"layers.{l}.first"]).relu() @ WT[f"layers.{l}.second"]
        x = norm(x)
        ps = score(x, "pointer", 2, t)
        if t + 1 < len(P):
            continue
        both = torch.cat([x @ UNE.T + W["bias"][t], ps], -1).softmax(-1)
        lp = both[:, :384].scatter_add(1, ids[:, :t + 1], both[:, 384:]).log()
        lp[:, STAR] = -INF
        pr = (lp / temp).softmax(-1)
        for b in range(B):
            ids[b, t + 1] = torch.multinomial(pr[b], 1, generator=gens[b])
    return ids


def read(E, keep=False):
    """daughter.py's forward from the character vectors E [B, T, 128] on: her last state, the pointer's raw scores and, if
    asked, the keys and values of every position."""
    T, x, kept = E.shape[1], E, {}

    def att(h, name, i):
        k0 = h @ WT[name + ".k"]
        k = torch.cat([F.pad(k0[:, :-1, :H], (0, 0, 1, 0)), k0[:, :, H:]], -1)
        if keep:
            kept[name] = (k[0], k0[0])
        s = (h @ WT[name + ".q"]) @ k.transpose(1, 2) / ROOT + W[f"position.{i}"][:T, :T]
        return s.masked_fill(UP[:T, :T], -INF)

    for l in range(2):
        h, add = norm(x), 0
        for i in range(2):
            n = f"layers.{l}.heads.{i}"
            v = h @ WT[n + ".v"]
            if keep:
                kept[n + ".v"] = v[0]
            add = add + (att(h, n, i).softmax(-1) @ v) @ WT[n + ".o"]
        x = x + add
        x = x + (norm(x) @ WT[f"layers.{l}.first"]).relu() @ WT[f"layers.{l}.second"]
    x = norm(x)
    return x, att(x, "pointer", 2), kept


def odds(x, ps, ids):
    """Unnormalised odds: vocabulary exp(logits), copies laid on their characters, and the two totals."""
    T = x.shape[1]
    ev, ep = (x @ UNE.T + W["bias"][:T]).exp(), ps.exp()
    cop = torch.zeros_like(ev).scatter_add_(2, ids[:, None, :T].expand(-1, T, -1), ep)
    return ev, cop, ev.sum(-1), ep.sum(-1)


def one_more(E, cid, prefix, kept):
    """Next-character odds after prefix + one candidate, for many candidates (vectors E, ids cid) at once."""
    t, C, x = len(prefix), len(E), E

    def sc(h, name, i):
        k, k0 = kept[name]
        own = torch.cat([k0[t - 1, :H].expand(C, H), (h @ WT[name + ".k"])[:, H:]], -1)
        qq = h @ WT[name + ".q"]
        return torch.cat([qq @ k.T, (qq * own).sum(-1, keepdim=True)], -1) / ROOT + W[f"position.{i}"][t, :t + 1]

    for l in range(2):
        h, add = norm(x), 0
        for i in range(2):
            n = f"layers.{l}.heads.{i}"
            a = sc(h, n, i).softmax(-1)
            add = add + (a[:, :t] @ kept[n + ".v"] + a[:, t:] * (h @ WT[n + ".v"])) @ WT[n + ".o"]
        x = x + add
        x = x + (norm(x) @ WT[f"layers.{l}.first"]).relu() @ WT[f"layers.{l}.second"]
    x = norm(x)
    ev, ep = (x @ UNE.T + W["bias"][t]).exp(), sc(x, "pointer", 2).exp()
    tot = (ev.sum(-1) + ep.sum(-1))[:, None]
    p = ev.scatter_add(1, torch.cat([prefix[None].expand(C, t), cid[:, None]], 1), ep) / tot
    return p, ep[:, t] / tot[:, 0]


# ======================================================================================
# cards
# ======================================================================================
SHEET = {}
for ln in open(os.path.join(D15, "sheet.tsv"), encoding="utf8"):
    if not ln.startswith("# "):
        ch, n_, tg = ln.rstrip("\n").split("\t")[:3]
        SHEET[{"⏎": "\n", "␣": " "}.get(ch, ch)] = (int(n_) - 1, [int(r) for r in tg.split(",") if r])
CNT = torch.tensor([SHEET[c][0] for c in V])
ON = D[:96] > 0.3
OFF = D[:96].min(1).values                       # the value every character without the tag has
TAGS = {i: ON[:, i].nonzero().flatten().tolist() for i in range(384)}
RARE = [i for i in range(384) if 4 <= int(CNT[i]) <= 9]
LIVING, HOUSE = 88, 89
KIN = {r: [i for i in ON[r].nonzero().flatten().tolist() if i != CAT] for r in (LIVING, HOUSE)}
CAT_ROWS, LUCK_ROWS = TAGS[CAT], TAGS[LUCK]


def card(c, how="real"):
    """The descriptor column of character c after an edit."""
    d = D[:, c].clone()
    if how == "norows":
        d[TAGS[c]] = 0
    elif how == "nocard":
        d[:] = 0
    elif how == "swap":
        d = D[:, LUCK if c == CAT else CAT].clone()
    return d


def out_vec(c, d=None, own=True):
    return (OW[:, c] if own else 0) + OM @ (D[:, c] if d is None else d)


def in_vec(c, d=None, own=True):
    return (IW[:, c] if own else 0) + IM @ (D[:, c] if d is None else d)


def edited(edit):
    """A fresh Daughter from a cloned W dict (D28). edit() changes the clone in place, never the original."""
    W2 = {k: v.clone() for k, v in W.items()}
    edit(W2)
    return Daughter(W2, {"config": stock.c, "vocab": V})


def set_card(c, how):
    def edit(W2):
        W2["descriptors"][:, c] = card(c, how)
    return edit


def main():
    # ==================================================================================
    hdr("GATES")
    # ==================================================================================
    print("D52 — ghost words (run 20261225-wave7-D52)" + ("  SMOKE TEST" if SMOKE else ""))
    if file_sha() != SHA:
        blocked("weights sha256 mismatch")
    print(f"gate 1. weights file sha256 {SHA[:12]}...{SHA[-5:]} OK; torch threads {torch.get_num_threads()}")

    own_seeds = [FIRST + (k * 997) % N for k in range(17)]
    mine = write([1, 2, 3] + own_seeds)
    same = sum(stock.decode(r) == stock.generate("~", 80, temperature=0.85, seed=s)
               for s, r in zip([1, 2, 3] + own_seeds, mine.tolist()))
    x, ps, _ = read(EMB[mine[:, :-1]])
    ev, cop, A, B = odds(x, ps, mine[:, :-1])
    gap = float((((ev + cop) / (A + B)[..., None]).log() - stock.forward(mine[:, :-1])).abs().max())
    print(f"gate 2. my batched writer gives stock generate() on {same} of 20 seeds (1-3 and 17 of the main ones); my reader against stock "
          f"forward() on these 20 poems: largest gap in ln odds {gap:.1e}")
    if same != 20 or gap > 1e-9:
        blocked("my pipeline differs from daughter.py")

    raw = (W["bias"][0].exp() * 57714 / 384 - 1)
    ok = bool((raw.round() == CNT).all()) and float((raw - raw.round()).abs().max()) < 1e-3
    rows_same = bool((W["bias"] == W["bias"][0]).all())
    print(f"gate 3. census from the raw bias = sheet.tsv minus 1 for all 384: {ok}; {int(CNT.sum()):,} characters in all; 貓 {int(CNT[CAT])}, "
          f"幸 {int(CNT[LUCK])}; bias rows all alike: {rows_same}")
    root2 = 2 ** 0.5
    built = float((D[CAT_ROWS, CAT] - OFF[CAT_ROWS] - root2).abs().max())
    print(f"        cards: 貓 rows {CAT_ROWS}, 幸 rows {LUCK_ROWS}, ＊ rows {TAGS[STAR]}; a two-tag character's tag stands {root2:.3f} above off "
          f"(largest error {built:.0e})")
    if not ok or int(CNT.sum()) != 57330 or CAT_ROWS != [88, 89] or LUCK_ROWS != [44, 47] or built > 1e-6 or len(RARE) != 29:
        blocked("the census or the cards are not what the lane recorded")

    fifty = write(list(range(FIRST, FIRST + 50))) if not SMOKE else mine
    fifty = fifty[(fifty != CAT).all(1) & (fifty != LUCK).all(1)][:, :-1]
    worst, others = 0.0, True
    x, ps, _ = read(EMB[fifty])
    ev, cop, A, B = odds(x, ps, fifty)
    for c in (CAT, LUCK):
        z = x @ out_vec(c) + BIAS[c]
        for how, own in (("norows", True), ("nocard", True), ("swap", True), ("real", False)):
            if own:
                mod = edited(set_card(c, how))
            else:
                mod = edited(lambda W2, c=c: W2["output.word"][:, c].zero_())
            changed = [k for k in W if not torch.equal(mod.W[k], W[k])]
            others &= changed == ["descriptors" if own else "output.word"]
            diff = (mod.W[changed[0]] != W[changed[0]]).any(0).nonzero().flatten().tolist()
            others &= diff == [c]
            z2 = x @ out_vec(c, card(c, how), own) + BIAS[c]
            mine_lp = z2 - (A - z.exp() + z2.exp() + B).log()
            worst = max(worst, float((mine_lp - mod.forward(fifty)[..., c]).abs().max()))
    print(f"gate 4. card edits by hand against fresh edited instances, 8 edits on {len(fifty)} poems: largest gap in ln odds {worst:.1e}; every "
          f"instance differs from the file in that one character's column only: {others}")
    if worst > 1e-9 or not others:
        blocked("card edits do not match fresh instances")

    p24 = stock.forward(write(list(range(1, 25)))[:, :-1]).exp().mean((0, 1))
    star_rank = int((p24 > p24[STAR]).sum()) + 1
    print(f"gate 5. D12: mean raw P(＊) on seeds 1..24 {float(p24[STAR]):.4f} (was 0.0250), rank {star_rank} (was 7)")
    if f"{float(p24[STAR]):.4f}" != "0.0250" or star_rank != 7:
        blocked("D12's ＊ does not come back")

    # ==================================================================================
    hdr("S1. THE CENSUS — characters she read 0 to 9 times")
    # ==================================================================================
    order = sorted([CAT, LUCK] + RARE, key=lambda i: (int(CNT[i]), V[i]))
    print("training count: characters")
    for n_ in sorted({int(CNT[i]) for i in order}):
        print(f"  {n_}: " + " ".join(f"{V[i]}({','.join(map(str, TAGS[i]))})" for i in order if int(CNT[i]) == n_))
    print(f"never read: {sum(int(c) == 0 for c in CNT)} of 384 (貓 幸); read 1 to 3 times: {sum(0 < int(c) < 4 for c in CNT)}; "
          f"read 4 to 9 times: {len(RARE)}")
    print("place in the vocabulary (1 = first): " + ", ".join(f"{V[i]} {i + 1}" for i in (CAT, LUCK)))
    print(f"output bias: 貓 {float(BIAS[CAT]):+.3f}, 幸 {float(BIAS[LUCK]):+.3f}, the RARE29 {float(BIAS[RARE].min()):+.3f} to "
          f"{float(BIAS[RARE].max()):+.3f}, ＊ {float(BIAS[STAR]):+.3f}, 你 {float(BIAS[ID['你']]):+.3f}")
    L_own, L_card = OW.norm(dim=0), (OM @ D).norm(dim=0)
    I_own, I_card = IW.norm(dim=0), (IM @ D).norm(dim=0)
    print("length of the two halves of a character's vectors (own = trained for this character alone, card = its tags and sounds through her "
          "shared map):")
    for i in (CAT, LUCK, STAR):
        print(f"  {V[i]}  output: own {float(L_own[i]):.3f}, card {float(L_card[i]):.3f};  input: own {float(I_own[i]):.3f}, card {float(I_card[i]):.3f}")
    print(f"  RARE29 medians  output: own {float(med(L_own[RARE])):.3f}, card {float(med(L_card[RARE])):.3f};  input: own "
          f"{float(med(I_own[RARE])):.3f}, card {float(med(I_card[RARE])):.3f}")

    # ==================================================================================
    hdr(f"THE TRACE — {N:,} poems, seeds {FIRST}..{FIRST + N - 1}, temp 0.85, {N * LEN:,} steps")
    # ==================================================================================
    path = os.path.join(OUTDIR, "corpus.txt.gz")
    if not os.path.exists(path):
        made = torch.cat([write(list(range(s, min(s + 500, FIRST + N)))) for s in range(FIRST, FIRST + N, 500)])
        with open(path, "wb") as raw_, gzip.GzipFile(filename="", fileobj=raw_, mode="wb", mtime=0) as f:
            for r in made.tolist():
                f.write((stock.decode(r).replace("\n", "⏎") + "\n").encode("utf8"))
        note("corpus written")
    with gzip.open(path, "rt", encoding="utf8") as f:
        ids = torch.tensor([[ID[c] for c in ln.rstrip("\n").replace("⏎", "\n")] for ln in f])
    probe = [0, N // 3, N - 1]
    if ids.shape != (N, LEN + 1) or not torch.equal(write([FIRST + k for k in probe]), ids[probe]):
        blocked("corpus.txt.gz is stale")
    used = torch.bincount(ids[:, 1:].flatten(), minlength=384)
    print(f"written: 貓 {int(used[CAT])}, 幸 {int(used[LUCK])}; the RARE29 {int(used[RARE].sum())} "
          f"({', '.join(f'{V[i]} {int(used[i])}' for i in RARE)})")

    K = [CAT, LUCK] + RARE + [STAR]              # the traced characters
    kc, kl, kr, ks = 0, 1, list(range(2, 2 + len(RARE))), len(K) - 1
    KT = torch.tensor(K)
    ranked = [("norows", out_vec(CAT, card(CAT, "norows"))), ("nocard", out_vec(CAT, card(CAT, "nocard")))]
    fam = (ON & ~torch.isin(torch.arange(384), torch.tensor([CAT, LUCK]))).double()
    fam = fam / fam.sum(1, keepdim=True)
    keep = {k: [] for k in "X Z C A B S top arg top2 rank erank kin fam mid onp".split()}
    for b in range(0, N, 100):
        i_ = ids[b:b + 100, :-1]
        x, ps, _ = read(EMB[i_])
        logits = x @ UNE.T + W["bias"][:LEN]
        ev, cop, A, B = odds(x, ps, i_)
        un = ev + cop
        free = un.clone()
        free[..., STAR] = 0                      # what she may write
        keep["X"].append(x)
        keep["Z"].append(logits[..., K])
        keep["C"].append(cop[..., K])
        keep["A"].append(A)
        keep["B"].append(B)
        keep["S"].append(torch.stack([free.pow(1 / t).sum(-1) for t in TS], -1))
        t2 = free.topk(2, -1)
        keep["top"].append(t2.values[..., 0])
        keep["top2"].append(t2.values[..., 1])
        keep["arg"].append(t2.indices[..., 0])
        keep["rank"].append(torch.stack([1 + (un > un[..., k:k + 1]).sum(-1) for k in K], -1).short())
        er = []
        for _, u in ranked:
            alt = un.clone()
            alt[..., CAT] = (x @ u + BIAS[CAT]).exp() + cop[..., CAT]
            er.append(1 + (alt > alt[..., CAT:CAT + 1]).sum(-1))
        keep["erank"].append(torch.stack(er, -1).short())
        v = ev / A[..., None]
        keep["kin"].append(torch.stack([v[..., KIN[r]].sum(-1) for r in (LIVING, HOUSE)], -1))
        mid = logits[..., WORDS].mean(-1)
        keep["mid"].append(mid)
        keep["fam"].append((logits @ fam.T - mid[..., None]).float())
        keep["onp"].append((i_[:, :, None] == KT).cummax(1).values)
    G = {k: torch.cat(v).flatten(0, 1) for k, v in keep.items()}
    del keep
    n = N * LEN
    prev = ids[:, :-1].flatten()
    steps = torch.arange(LEN).expand(N, LEN)
    last = torch.where(ids[:, :-1] == TIL, steps, torch.zeros_like(steps)).cummax(1).values
    place = (steps + 1 - last).flatten()
    OK = ~G["onp"]                               # steps where the character is not on the page yet
    note("trace done")

    def by_poem(Y):
        return Y.reshape(N, LEN, -1).sum(1)

    WB = torch.zeros(BOOT, N, dtype=F64).scatter_add_(1, torch.randint(N, (BOOT, N), generator=gen(1)), torch.ones(BOOT, N, dtype=F64))

    def before(z, k):
        """Odds from the vocabulary alone when traced character k has the logit z instead of its own ([n] or [n, m])."""
        old = G["Z"][:, k].exp()
        e = z.exp()
        return e / ((G["A"] - old)[:, None] + e) if z.dim() == 2 else e / (G["A"] - old + e)

    def sums(Y, mask, ok):
        """Per poem: sum and count inside the set, sum and count outside it."""
        a, b_ = (mask[:, None] & ok).double(), (~mask[:, None] & ok).double()
        return by_poem(Y * a), by_poem(a), by_poem(Y * b_), by_poem(b_)

    def lift(s, w=None):
        a, b_, c, d = (y.sum(0, keepdim=True) if w is None else w @ y for y in s)
        return (a / b_) / (c / d)

    VOC = torch.stack([before(G["Z"][:, j], j) for j in range(len(K))], 1)        # before the pointer
    AFT = (G["Z"].exp() + G["C"]) / (G["A"] + G["B"])[:, None]                    # after the pointer
    CH = ((G["Z"].exp() + G["C"]).pow(1 / TEMP) / G["S"][:, :1])                  # chance (＊: not allowed, set aside)

    def edit_z(c, how="real", own=True, bias=None, times=1.0):
        u = out_vec(c, card(c, how), own) if times == 1 else OW[:, c] + times * (OM @ D[:, c])
        return G["X"] @ u + (BIAS[c] if bias is None else bias)

    # ---------- the trace itself, in plain numbers
    offc = OK[:, kc]
    print("\nper step, over all steps where the character is not yet on the page:")
    print("  character  count   mean logit (sd)     odds before pointer   after pointer    chance (T 0.85)   mean rank  median  best")
    for j in (kc, kl, ks):
        o = OK[:, j]
        zz = G["Z"][o, j]
        r = G["rank"][o, j].double()
        print(f"  {V[K[j]]}        {int(CNT[K[j]]):>5}   {float(zz.mean()):+8.3f} ({float(zz.std()):.3f})   {float(VOC[o, j].mean()):.3e}         "
              f"{float(AFT[o, j].mean()):.3e}      {'(blocked)' if j == ks else f'{float(CH[o, j].mean()):.3e}'}       {float(r.mean()):6.1f}    "
              f"{float(r.median()):5.0f}   {int(r.min())}")
    rr = torch.tensor([float(G["rank"][OK[:, j], j].double().mean()) for j in kr], dtype=F64)
    print(f"  RARE29, middle one of 29:  odds before {float(med(torch.stack([VOC[OK[:, j], j].mean() for j in kr]))):.3e}, after "
          f"{float(med(torch.stack([AFT[OK[:, j], j].mean() for j in kr]))):.3e}, chance "
          f"{float(med(torch.stack([CH[OK[:, j], j].mean() for j in kr]))):.3e}, mean rank {float(med(rr)):.1f} ({float(rr.min()):.1f} to {float(rr.max()):.1f})")
    share = G["B"] / (G["A"] + G["B"])
    print(f"the pointer only takes from a word that is not on the page: its share {float(share.mean()):.4f} on average, so 貓 keeps "
          f"{float((AFT[offc, kc] / VOC[offc, kc]).mean()):.4f} of its odds; by step 1-20, 21-40, 41-60, 61-80: "
          + ", ".join(f"{float(share.view(N, LEN)[:, a:a + 20].mean()):.3f}" for a in (0, 20, 40, 60)))

    # ==================================================================================
    hdr("S2. CALIBRATION")
    # ==================================================================================
    haz = by_poem((CH[:, kc] * offc)[:, None])[:, 0]
    e0, (el, eh) = float(haz.mean()), q(WB @ haz / N, 0.025, 0.975)
    print(f"expected poems with a 貓 from the trace: {e0:.3e} per poem [{el:.3e}, {eh:.3e}] = 1 in {1 / e0:,.0f} [1 in {1 / eh:,.0f}, 1 in {1 / el:,.0f}]; the lane "
          f"counted {LANE_CATS} in {LANE_POEMS:,} = 1 in {LANE_POEMS / LANE_CATS:,.0f}; expected here {e0 * N:.2f}, found "
          f"{int((ids[:, 1:] == CAT).any(1).sum())}")
    hl = by_poem((CH[:, kl] * OK[:, kl])[:, None])[:, 0]
    print(f"幸: 1 in {1 / float(hl.mean()):,.0f}")

    # ==================================================================================
    hdr("C1. A LOTTERY, OR CONTEXTS THAT CALL FOR IT?")
    # ==================================================================================
    def head_share(j, frac, w=None):
        c = CH[:, j] * OK[:, j]
        k_ = int(round(frac * int(OK[:, j].sum())))
        return float(c.sort(descending=True).values[:k_].sum() / c.sum())

    conc = {f: [head_share(j, f) for j in range(ks)] for f in (0.01, 0.1)}
    boot = []
    c_cat = (CH[:, kc] * offc).view(N, LEN)
    for w in WB[:500]:                           # resampled poems; top 1% found anew each time
        c = c_cat[w > 0].repeat_interleave(w[w > 0].long(), 0).flatten()
        k_ = int(round(0.01 * len(c)))
        boot.append(float(c.topk(k_).values.sum() / c.sum()))
    lo, hi = q(torch.tensor(boot, dtype=F64), 0.025, 0.975)
    C1 = conc[0.01][kc] >= 0.10
    print(f"the 1% of steps with the highest chance hold {conc[0.01][kc]:.3f} [{lo:.3f}, {hi:.3f}] of 貓's summed chance (bar 0.10, uniform 0.01) -> "
          f"C1 {'PASS' if C1 else 'FAIL'}")
    print(f"  the top 10% hold {conc[0.1][kc]:.3f}; 幸: {conc[0.01][kl]:.3f} and {conc[0.1][kl]:.3f}; RARE29 (middle): "
          f"{float(med(torch.tensor([conc[0.01][j] for j in kr]))):.3f} and {float(med(torch.tensor([conc[0.1][j] for j in kr]))):.3f}")
    lc = CH[offc, kc].log()
    a5, a50, a95, a99 = q(lc[torch.randperm(len(lc), generator=gen(2))[:200000]], 0.05, 0.5, 0.95, 0.99)
    print(f"  spread of 貓's chance: middle step {float(torch.tensor(a50).exp()):.2e}, 5% to 95% of steps {float(torch.tensor(a5).exp()):.2e} to "
          f"{float(torch.tensor(a95).exp()):.2e}, 99% {float(torch.tensor(a99).exp()):.2e}; sd of ln chance {float(lc.std()):.3f}")

    # ==================================================================================
    hdr("C2. DOES 貓 GO WHERE ITS FAMILY GOES?")
    # ==================================================================================
    SLOT = {}
    for j, (r, name) in enumerate(((LIVING, "living"), (HOUSE, "house"))):
        cut = float(torch.quantile(G["kin"][:, j][torch.randperm(n, generator=gen(3))[:1_000_000 if n > 1_000_000 else n]], 0.9))
        SLOT[name] = G["kin"][:, j] >= cut
        print(f"{name} slots: {int(SLOT[name].sum()):,} steps where {show(''.join(V[i] for i in KIN[r]))} together have odds of {cut:.4f} or more")
    lifts, bl, res = {}, {}, {}
    for name, r in (("living", LIVING), ("house", HOUSE)):
        s = sums(VOC[:, :ks], SLOT[name], OK[:, :ks])
        lifts[name], bl[name] = lift(s)[0], lift(s, WB)
        cmp_ = [j for j in kr if r not in TAGS[K[j]]]
        mr, mb = float(med(lifts[name][cmp_])), med(bl[name][:, cmp_])
        lc_, lcb = float(lifts[name][kc]), bl[name][:, kc]
        ratio, rb = lc_ / mr, lcb / mb
        r_lo, r_hi = q(rb, 0.0125, 0.9875)
        good = lc_ >= 2.0 and ratio >= 1.5 and r_lo > 1
        res[name] = dict(lift=lc_, ratio=ratio, lo=r_lo, hi=r_hi, ok=good, rare=mr)
        l_lo, l_hi = q(lcb, 0.025, 0.975)
        print(f"{name} slots: lift of 貓 {lc_:.2f} [{l_lo:.2f}, {l_hi:.2f}]; middle of the {len(cmp_)} rare characters without that tag {mr:.2f} "
              f"(range {float(lifts[name][cmp_].min()):.2f} to {float(lifts[name][cmp_].max()):.2f}); ratio {ratio:.2f} [97.5% {r_lo:.2f}, {r_hi:.2f}] "
              f"-> {'PASS' if good else 'FAIL'} (bars 2.0, 1.5, interval above 1)")
        print(f"   rare characters with the tag: {', '.join(f'{V[K[j]]} {float(lifts[name][j]):.2f}' for j in kr if r in TAGS[K[j]]) or 'none'}; "
              f"幸 {float(lifts[name][kl]):.2f}; how many of the {len(cmp_)} lie above 貓: {sum(float(lifts[name][j]) > lc_ for j in cmp_)}")
    C2 = res["living"]["ok"] or res["house"]["ok"]
    pick = max((k for k in res if res[k]["ok"]), key=lambda k: res[k]["lift"], default="living")
    print(f"C2 {'PASS' if C2 else 'FAIL'}; C3 is judged on the {pick} slots")

    # ==================================================================================
    hdr("C3. IS IT THE CARD?")
    # ==================================================================================
    LUCK_CARD, NOROWS = "with 幸's card", "rows 88 and 89 at 0"
    VAR = {"as she is": edit_z(CAT), NOROWS: edit_z(CAT, "norows"), "whole card at 0": edit_z(CAT, "nocard"),
           "own vector at 0": edit_z(CAT, own=False), LUCK_CARD: edit_z(CAT, "swap")}
    VARV = {k: before(z, kc) for k, z in VAR.items()}
    print("貓's lift with its output side edited:           living slots             house slots")
    ML = {}
    for k, y in VARV.items():
        row = []
        for name in ("living", "house"):
            s = sums(y[:, None], SLOT[name], offc[:, None])
            e = float(lift(s)[0, 0])
            lo_, hi_ = q(lift(s, WB)[:, 0], 0.025, 0.975)
            ML[k, name] = e
            row.append(f"{e:6.3f} [{lo_:.3f}, {hi_:.3f}]")
        print(f"  {k:24s}             " + "   ".join(row))
    base = torch.tensor(ML["as she is", pick]).log()
    lost = lambda k: 1 - float(torch.tensor(ML[k, pick]).log() / base)  # noqa: E731
    g = gen(4)
    pairs = [(a, b_) for a in range(96) for b_ in range(a + 1, 96) if not {a, b_} & {88, 89}]
    pairs = [pairs[i] for i in torch.randperm(len(pairs), generator=g)[:CARDS].tolist()]
    Dk = D[:, CAT].repeat(CARDS, 1)
    Dk[:, [88, 89]] = OFF[[88, 89]]
    for i, (a, b_) in enumerate(pairs):
        Dk[i, a], Dk[i, b_] = OFF[a] + root2, OFF[b_] + root2
    U = OW[:, CAT][:, None] + OM @ Dk.T
    tot = {name: torch.zeros(4, CARDS, dtype=F64) for name in SLOT}
    for i in range(0, n, 20000):
        ii = slice(i, i + 20000)
        o = offc[ii].double()[:, None]
        e = (G["X"][ii] @ U + BIAS[CAT]).exp()
        y = e / ((G["A"][ii] - G["Z"][ii, kc].exp())[:, None] + e) * o
        for name in SLOT:
            m_ = SLOT[name][ii].double()[:, None]
            tot[name] += torch.stack([(y * m_).sum(0), (o * m_).sum(0).expand(CARDS), (y * (1 - m_)).sum(0), (o * (1 - m_)).sum(0).expand(CARDS)])
    RL = {name: (t[0] / t[1]) / (t[2] / t[3]) for name, t in tot.items()}
    beats = {name: float((RL[name] < ML["as she is", name]).double().mean()) for name in SLOT}
    c3a, c3b = lost("rows 88 and 89 at 0"), beats[pick]
    C3 = ML["as she is", pick] >= 1.2 and c3a >= 0.5 and c3b >= 0.95
    l_card, l_own, l_swap = lost("whole card at 0"), lost("own vector at 0"), lost(LUCK_CARD)
    print(f"(a) share of ln(lift) gone in {pick} slots: rows 88 and 89 at 0 {c3a:.3f} (bar 0.5); whole card at 0 {l_card:.3f}; own vector at 0 "
          f"{l_own:.3f}; with 幸's card {l_swap:.3f}")
    for name in SLOT:
        t3 = torch.argsort(RL[name], descending=True)[:5].tolist()
        print(f"(b) {name} slots, {CARDS} random two-tag cards on 貓: lift {q(RL[name], 0.05)[0]:.2f} / {q(RL[name], 0.5)[0]:.2f} / {q(RL[name], 0.95)[0]:.2f} "
              f"(5%, middle, 95%); its own card beats {beats[name]:.3f} of them; the best: "
              + ", ".join(f"rows {pairs[i][0]}+{pairs[i][1]} {float(RL[name][i]):.2f}" for i in t3))
    print(f"C3 on the {pick} slots: {'PASS' if C3 else 'FAIL'} (bars 0.5 and 0.95)")

    # ==================================================================================
    hdr("S3. 貓 BY CONTEXT")
    # ==================================================================================
    sets = [("after 白髮老霜 (aging)", "白髮老霜"), ("after 姊妹姐娘兒女童 (kin)", "姊妹姐娘兒女童"), ("after 年歲昔今 (time)", "年歲昔今"),
            ("after 冬雪寒 (winter)", "冬雪寒"), ("after 酒滴醉杯 (wine)", "酒滴醉杯"), ("after the house row", "".join(V[i] for i in KIN[HOUSE])),
            ("after the living row", "".join(V[i] for i in KIN[LIVING])), ("after 的", "的"), ("after 之", "之"), ("after 一 or 個", "一個"),
            ("after 我", "我"), ("after 你", "你"), ("after other signs", "。，？！\n ")]
    CTX = {name: torch.isin(prev, torch.tensor([ID[c] for c in cs])) for name, cs in sets}
    grid = ids[:, :-1]
    for name, cs in (("aging in the last 5", "白髮老霜"), ("kin in the last 5", "姊妹姐娘兒女童")):
        hit = torch.isin(grid, torch.tensor([ID[c] for c in cs])).double()
        CTX[name] = (F.pad(hit, (4, 0)).unfold(1, 5, 1).sum(-1) > 0).flatten()
    for name, a, b_ in (("place 1 (right after `~`)", 1, 1), ("places 2-3", 2, 3), ("places 4-5", 4, 5), ("places 6-10", 6, 10), ("places 11 and on", 11, 999)):
        CTX[name] = (place >= a) & (place <= b_)
    CTX["living slots"], CTX["house slots"] = SLOT["living"], SLOT["house"]
    rank = G["rank"].double()
    er = G["erank"].double()
    print(f"{'context':30s} {'steps':>8s}  貓: mean rank here / elsewhere   lift [95%]            幸 lift  rare(mid)  貓 without rows 88,89: lift  rank   without card: lift  rank")
    prof = {}
    V5 = torch.stack([VOC[:, kc], VOC[:, kl], VARV[NOROWS], VARV["whole card at 0"], VARV[LUCK_CARD],
                      before(edit_z(LUCK, "swap"), kl)], 1)
    O5 = torch.stack([offc, OK[:, kl], offc, offc, offc, OK[:, kl]], 1)
    for name, m_ in CTX.items():
        s = sums(V5, m_, O5)
        e, bb = lift(s)[0], lift(s, WB)[:, 0]
        lr = lift(sums(VOC[:, kr], m_, OK[:, kr]))[0]
        prof[name] = e
        lo_, hi_ = q(bb, 0.025, 0.975)
        inn, out = m_ & offc, ~m_ & offc
        print(f"{name:30s} {int(m_.sum()):>8,}  {float(rank[inn, kc].mean()):8.1f} / {float(rank[out, kc].mean()):6.1f}            {float(e[0]):6.2f} [{lo_:.2f}, {hi_:.2f}]"
              f"{'':>8s} {float(e[1]):6.2f}   {float(med(lr)):6.2f}     {float(e[2]):6.2f}  {float(er[inn, 0].mean()):6.1f}               {float(e[3]):6.2f}  {float(er[inn, 1].mean()):6.1f}")
    print(f"all steps: mean rank of 貓 {float(rank[offc, kc].mean()):.1f}; without rows 88 and 89 {float(er[offc, 0].mean()):.1f}; without its card "
          f"{float(er[offc, 1].mean()):.1f}; mean odds before the pointer {float(VOC[offc, kc].mean()):.3e} / {float(VARV[NOROWS][offc].mean()):.3e} / "
          f"{float(VARV['whole card at 0'][offc].mean()):.3e} / without own vector {float(VARV['own vector at 0'][offc].mean()):.3e}")
    # exploratory: which character just read calls the cat most
    cnt_prev = torch.bincount(prev[offc], minlength=384).double()
    sum_prev = torch.zeros(384, dtype=F64).index_add_(0, prev[offc], VOC[offc, kc])
    sum_no = torch.zeros(384, dtype=F64).index_add_(0, prev[offc], VARV[NOROWS][offc])
    use = [i for i in range(384) if cnt_prev[i] >= (300 if not SMOKE else 5)]
    rate = {i: float(sum_prev[i] / cnt_prev[i]) for i in use}
    allm = float(VOC[offc, kc].mean())
    top = sorted(use, key=lambda i: -rate[i])
    print(f"characters just read (at least 300 times, {len(use)} of them), by 貓's mean odds after them, times its average: "
          + " ".join(f"{show(V[i])} {rate[i] / allm:.1f}" for i in top[:15]) + "  ...  " + " ".join(f"{show(V[i])} {rate[i] / allm:.2f}" for i in top[-8:]))
    print("  the same first 15 without rows 88 and 89, times the average without them: "
          + " ".join(f"{show(V[i])} {float(sum_no[i] / cnt_prev[i]) / float(VARV[NOROWS][offc].mean()):.1f}" for i in top[:15]))

    # ==================================================================================
    hdr("S4. ALL THIRTY-TWO, SIDE BY SIDE")
    # ==================================================================================
    noown = torch.stack([before(edit_z(K[j], own=False), j) for j in range(ks)], 1)
    ln = {name: lift(sums(noown, SLOT[name], OK[:, :ks]))[0] for name in SLOT}
    print("char count  mean logit  mean rank  chance per step   top 1% holds   lift living  house   card alone: living  house")
    for j in sorted(range(len(K)), key=lambda j: (int(CNT[K[j]]), V[K[j]])):
        o = OK[:, j]
        if j == ks:
            s = sums(VOC[:, ks:], SLOT["living"], OK[:, ks:]), sums(VOC[:, ks:], SLOT["house"], OK[:, ks:])
            print(f"  {V[K[j]]}  {int(CNT[K[j]]):>5}  {float(G['Z'][o, j].mean()):+8.3f}    {float(rank[o, j].mean()):6.1f}     (blocked)         -              "
                  f"{float(lift(s[0])[0, 0]):5.2f}   {float(lift(s[1])[0, 0]):5.2f}")
            continue
        print(f"  {V[K[j]]}  {int(CNT[K[j]]):>5}  {float(G['Z'][o, j].mean()):+8.3f}    {float(rank[o, j].mean()):6.1f}     {float(CH[o, j].mean()):.2e}        {conc[0.01][j]:.3f}          "
              f"{float(lifts['living'][j]):5.2f}   {float(lifts['house'][j]):5.2f}                {float(ln['living'][j]):5.2f}   {float(ln['house'][j]):5.2f}")
    for name in SLOT:
        a, b_ = lifts[name][kr].log(), ln[name][kr].log()
        a_, b0 = a - a.mean(), b_ - b_.mean()
        print(f"  {name}: over the RARE29, ln lift with and without their own vectors correlates {float((a_ * b0).sum() / (a_.norm() * b0.norm())):+.3f}")

    # ==================================================================================
    hdr("S5. SWAPPED NAMEPLATES")
    # ==================================================================================
    names = [k for k in prof if k not in ("living slots", "house slots")]
    P5 = torch.stack([prof[k] for k in names]).log()                  # contexts x (貓, 幸, 貓 -rows, 貓 -card, 貓 in 幸's card, 幸 in 貓's card)
    rk = lambda y: y.argsort().argsort().double()  # noqa: E731

    def sp(a, b_):
        a, b_ = rk(a), rk(b_)
        a, b_ = a - a.mean(), b_ - b_.mean()
        return float((a * b_).sum() / (a.norm() * b_.norm()))
    print(f"rank correlation of lifts over {len(names)} contexts of S3:")
    print(f"  貓 in 幸's card with 幸 {sp(P5[:, 4], P5[:, 1]):+.3f}, with 貓 as she is {sp(P5[:, 4], P5[:, 0]):+.3f}")
    print(f"  幸 in 貓's card with 貓 {sp(P5[:, 5], P5[:, 0]):+.3f}, with 幸 as she is {sp(P5[:, 5], P5[:, 1]):+.3f}")
    print(f"  貓 with 幸, both as they are {sp(P5[:, 0], P5[:, 1]):+.3f}")

    # ==================================================================================
    hdr("S6. WHAT WOULD MAKE HER WRITE IT?")
    # ==================================================================================
    def per_poem(z, k, ok, ti=0, star=False):
        """Expected number per poem when each step is drawn at TS[ti], over steps where the character is not on the page."""
        e = z.exp().pow(1 / TS[ti])
        old = 0 if star else G["Z"][:, k].exp().pow(1 / TS[ti])
        return float((e / (G["S"][:, ti] - old + e) * ok).sum()) / N

    first = lambda z, k, ok: float((z.exp() > torch.where(G["arg"] == K[k], G["top2"], G["top"]))[ok].double().mean())  # noqa: E731
    print("expected number per poem of 80 characters if each step is drawn at temperature T (texts unchanged):")
    print("   T      " + "  ".join(f"{t:>10.2f}" for t in TS))
    for lab, j in (("貓", kc), ("幸", kl)):
        print(f"   {lab}      " + "  ".join(f"{per_poem(G['Z'][:, j], j, OK[:, j], i):>10.6f}" for i in range(5)))
    tb = torch.tensor([[per_poem(G["Z"][:, j], j, OK[:, j], i) for i in range(5)] for j in kr], dtype=F64)
    print("   RARE29 " + "  ".join(f"{float(v_):>10.6f}" for v_ in med(tb, 0)))
    print(f"   against T 0.85, 貓: " + ", ".join(f"{t:.2f} x{per_poem(G['Z'][:, kc], kc, offc, i) / per_poem(G['Z'][:, kc], kc, offc):.1f}" for i, t in enumerate(TS)))
    rs = G["rank"][:, kc].double() - (AFT[:, ks] > AFT[:, kc]).double()                           # rank among what she may write
    print("   steps where top-k still allows 貓 (its rank with ＊ out of the way): " + ", ".join(f"k {k_}: {float((rs[offc] <= k_).double().mean()):.4f}" for k_ in (10, 20, 40, 100, 200)))
    best = int((AFT[:, kc] * offc).argmax())
    print(f"   貓 is first at {int((G['arg'][offc] == CAT).sum())} of {int(offc.sum()):,} steps; its best rank {int(G['rank'][offc, kc].min())}, its highest odds {float(AFT[best, kc]):.4f}")
    push = lambda j: (torch.where(G["arg"] == K[j], G["top2"], G["top"]).log() - G["Z"][:, j])[OK[:, j]]  # noqa: E731
    pc, pl = push(kc), push(kl)
    pr_ = torch.tensor([[float(push(j).median()), float(push(j).min())] for j in kr], dtype=F64)
    print(f"   push in logits that makes it first: 貓 middle step {float(pc.median()):.2f}, easiest {float(pc.min()):.2f}; 幸 {float(pl.median()):.2f} and {float(pl.min()):.2f}; "
          f"RARE29 (middle of the 29) {float(med(pr_[:, 0])):.2f} and {float(med(pr_[:, 1])):.2f}")
    print("card turned up (output side), 貓 / 幸:      expected per poem            first at (share of steps)      highest odds, before the pointer")
    for t_ in (1.0, 1.5, 2.0, 3.0):
        row = []
        for c, j in ((CAT, kc), (LUCK, kl)):
            z = edit_z(c, times=t_)
            row.append((per_poem(z, j, OK[:, j]), first(z, j, OK[:, j]), float(before(z, j)[OK[:, j]].max())))
        print(f"   x{t_:.1f}                                  {row[0][0]:9.5f} / {row[1][0]:9.5f}          {row[0][1]:.5f} / {row[1][1]:.5f}               {row[0][2]:.4f} / {row[1][2]:.4f}")
    print("census neutral (bias 0, as if read 149 times), everything else as it is:")
    for c, j in ((CAT, kc), (LUCK, kl)):
        z = G["Z"][:, j] - BIAS[c]
        zc_ = edit_z(c, "nocard", bias=0.0)
        print(f"   {V[c]}: {per_poem(z, j, OK[:, j]):.4f} per poem, first at {first(z, j, OK[:, j]):.5f} of steps; with its card at 0 as well {per_poem(zc_, j, OK[:, j]):.4f} and {first(zc_, j, OK[:, j]):.5f}")
    zr = torch.tensor([[per_poem(G["Z"][:, j] - BIAS[K[j]], j, OK[:, j]), first(G["Z"][:, j] - BIAS[K[j]], j, OK[:, j])] for j in kr], dtype=F64)
    print(f"   RARE29 with a neutral census (middle): {float(med(zr[:, 0])):.4f} per poem, first at {float(med(zr[:, 1])):.5f}")
    peers = [i for i in WORDS if 100 <= int(CNT[i]) <= 200]
    fs = torch.bincount(G["arg"], minlength=384).double() / n
    print(f"   real words read 100 to 200 times ({len(peers)}: {''.join(V[i] for i in peers)}): written {float(med(used[peers].double())) / N:.4f} per poem (middle), "
          f"first at {float(med(fs[peers])):.5f} of steps")
    sw = float(BIAS[STAR] - BIAS[CAT])
    zc_, zs_ = G["Z"][:, kc] + sw, G["Z"][:, ks] - sw
    es, ez = G["Z"][:, ks].exp(), zs_.exp()
    raw_s = float((es / (G["A"] + G["B"])).mean())
    raw_w = float((ez / (G["A"] - es + ez + G["B"])).mean())
    print(f"bias swapped between 貓 and ＊ ({sw:.2f} logits): 貓 with ＊'s bias {per_poem(zc_, kc, offc):.3f} per poem, first at {first(zc_, kc, offc):.4f} of steps; "
          f"＊ raw odds {raw_s:.4f} (D12 on fresh poems: 0.0228), with 貓's bias {raw_w:.2e}; ＊ unblocked at 0.85: {per_poem(G['Z'][:, ks], ks, OK[:, ks], star=True):.3f} per poem, "
          f"with 貓's bias {per_poem(zs_, ks, OK[:, ks], star=True):.5f}")
    zb = G["Z"][:, kc] - BIAS[CAT]
    zsb = G["Z"][:, ks] - BIAS[STAR]
    print(f"   without any bias: 貓's logit {float(zb.mean()):+.3f} (sd {float(zb.std()):.3f}), 幸's {float((G['Z'][:, kl] - BIAS[LUCK]).mean()):+.3f} (sd {float((G['Z'][:, kl]).std()):.3f}), "
          f"＊'s {float(zsb.mean()):+.3f} (sd {float(zsb.std()):.3f}), RARE29 (middle) {float(med(torch.stack([(G['Z'][:, j] - BIAS[K[j]]).mean() for j in kr]))):+.3f} "
          f"(sd {float(med(torch.stack([G['Z'][:, j].std() for j in kr]))):.3f})")

    # ==================================================================================
    hdr("S8. THE TWENTY LIKELIEST PLACES FOR A 貓")
    # ==================================================================================
    c = CH[:, kc] * offc
    for bar in (1e-2, 1e-3, 1e-4):
        m_ = c >= bar
        print(f"steps with a chance of {bar:g} or more: {int(m_.sum()):,} of {int(offc.sum()):,}, holding {float(c[m_].sum() / c.sum()):.3f} of the summed chance, in "
              f"{int(m_.view(N, LEN).any(1).sum()):,} of {N:,} poems")
    o = c.sort(descending=True).indices[:max(500, 20)]
    print("text before (last 14 characters) | she wrote | chance | odds after the pointer | rank | place | without rows 88 and 89, odds")
    e_no = VAR[NOROWS].exp()
    norow = e_no / (G["A"] - G["Z"][:, kc].exp() + e_no + G["B"])
    for i in o[:20].tolist():
        b_, t = divmod(i, LEN)
        print(f"  {show(stock.decode(ids[b_, max(0, t - 13):t + 1].tolist()))} | {show(V[int(ids[b_, t + 1])])} | {float(c[i]):.4f} | {float(AFT[i, kc]):.4f} | {int(G['rank'][i, kc])} | {int(place[i])} | "
              f"{float(norow[i]):.5f}")
    if not SMOKE:
        with open(os.path.join(RUN, "almost-cats.tsv"), "w", encoding="utf8") as f:
            f.write("# the 500 steps with the highest chance of 貓 (T 0.85): seed, step, chance, odds after the pointer, rank, place after ~, text before, she wrote\n")
            for i in o.tolist():
                b_, t = divmod(i, LEN)
                f.write(f"{FIRST + b_}\t{t}\t{float(c[i]):.6f}\t{float(AFT[i, kc]):.6f}\t{int(G['rank'][i, kc])}\t{int(place[i])}\t"
                        f"{show(stock.decode(ids[b_, :t + 1].tolist()))}\t{show(V[int(ids[b_, t + 1])])}\n")

    # ==================================================================================
    hdr("S10. WHICH OF THE 96 TAG FAMILIES DOES IT FOLLOW?")
    # ==================================================================================
    Fm = G["fam"].double()
    Fz = (Fm - Fm.mean(0)) / Fm.std(0)
    own_ = lambda z: (lambda y: (y - y.mean()) / y.std())(z - G["mid"])  # noqa: E731
    for lab, z, rows_ in (("貓", G["Z"][:, kc], CAT_ROWS), ("貓 without rows 88 and 89", VAR[NOROWS], CAT_ROWS), ("貓 in 幸's card", VAR[LUCK_CARD], LUCK_ROWS), ("幸", G["Z"][:, kl], LUCK_ROWS)):
        cc = (Fz * own_(z)[:, None]).mean(0)
        od = cc.argsort(descending=True).tolist()
        print(f"  {lab:28s} first five rows: " + ", ".join(f"{r} {float(cc[r]):+.3f}" for r in od[:5]) + ";  " + ", ".join(f"row {r} is no. {od.index(r) + 1} ({float(cc[r]):+.3f})" for r in rows_))
    note("writing side done")

    # ==================================================================================
    hdr(f"C4. READING — {SLOTS} slots, every one of the 384 characters in each")
    # ==================================================================================
    g = gen(5)
    slots = []
    for b_ in range(SLOTS):
        cand = [t for t in range(8, 69) if int(ids[b_, t]) in set(WORDS)]
        slots.append((b_, cand[int(torch.randint(len(cand), (1,), generator=g))]))
    var = [(CAT, "norows", True), (CAT, "nocard", True), (CAT, "real", False), (CAT, "swap", True),
           (LUCK, "norows", True), (LUCK, "nocard", True), (LUCK, "real", False), (LUCK, "swap", True)]
    E = torch.cat([EMB, torch.stack([in_vec(c_, card(c_, how), own) for c_, how, own in var])])
    cid = torch.cat([torch.arange(384), torch.tensor([v_[0] for v_ in var])])
    ghosts = [CAT, LUCK, STAR] + list(range(384, 392))
    ent = lambda p: torch.special.entr(p).sum(-1) / 0.6931471805599453  # noqa: E731
    JS, HS, SELF = [], [], []
    worst = 0.0
    for a, (b_, t) in enumerate(slots):
        pre = ids[b_, :t]
        _, _, kept = read(EMB[pre][None], keep=True)
        p, self_ = one_more(E, cid, pre, kept)
        if a % max(1, SLOTS // 5) == 0:            # check against stock forward and against edited instances
            for c_ in (CAT, LUCK, STAR, ID["人"]):
                worst = max(worst, float((p[c_].log() - stock.forward(torch.cat([pre, torch.tensor([c_])])[None])[0, -1]).abs().max()))
            mod = edited(set_card(CAT, "norows"))
            mod.unembed = stock.unembed                                # reading side only
            worst = max(worst, float((p[384].log() - mod.forward(torch.cat([pre, torch.tensor([CAT])])[None])[0, -1]).abs().max()))
        h = ent(p)
        JS.append(ent((p[ghosts][:, None] + p[None, :384]) / 2) - (h[ghosts][:, None] + h[None, :384]) / 2)
        HS.append(h)
        SELF.append(self_)
    JS, HS, SELF = torch.stack(JS), torch.stack(HS), torch.stack(SELF)            # [slots, ghosts, 384], [slots, 392] twice
    print(f"my one-more-character reader against stock forward() and an edited instance: largest gap in ln odds {worst:.1e}")
    if worst > 1e-9:
        blocked("the slot reader differs from daughter.py")
    WS = torch.zeros(BOOT, SLOTS, dtype=F64).scatter_add_(1, torch.randint(SLOTS, (BOOT, SLOTS), generator=gen(6)), torch.ones(BOOT, SLOTS, dtype=F64)) / SLOTS
    comp = [i for i in WORDS if i not in (CAT, LUCK)]

    def auc(d, rows_):
        """d [m, 384] distances from a ghost: share of (carrier, other word) pairs in which the carrier is closer."""
        car = [i for i in comp if set(rows_) & set(TAGS[i])]
        oth = [i for i in comp if i not in set(car)]
        a, b_ = d[:, car][:, :, None], d[:, oth][:, None, :]
        return ((a < b_).double() + 0.5 * (a == b_).double()).mean((1, 2)), len(car), len(oth)

    def both_(gi, rows_):
        d = JS[:, gi]
        e, k1, k2 = auc(d.mean(0, keepdim=True), rows_)
        bs = torch.cat([auc(WS[i:i + 100] @ d, rows_)[0] for i in range(0, BOOT, 100)])
        return float(e[0]), q(bs, 0.025, 0.975), k1, k2
    e, ci, k1, k2 = both_(0, CAT_ROWS)
    C4 = e >= 0.70 and ci[0] > 0.5
    print(f"after 貓 she goes on as after the {k1} other carriers of rows 88 and 89 rather than as after the {k2} other words: AUC {e:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] "
          f"(bar 0.70) -> C4 {'PASS' if C4 else 'FAIL'}")
    c4ci = ci
    for lab, gi in (("rows 88 and 89 at 0", 3), ("whole card at 0", 4), ("own vector at 0", 5), ("with 幸's card", 6)):
        e_, ci_, _, _ = both_(gi, CAT_ROWS)
        print(f"   貓 {lab:22s} AUC {e_:.3f} [{ci_[0]:.3f}, {ci_[1]:.3f}]")
    for r in CAT_ROWS:
        e_, ci_, a_, _ = both_(0, [r])
        print(f"   貓 against the {a_} other carriers of row {r} alone: {e_:.3f} [{ci_[0]:.3f}, {ci_[1]:.3f}]")
    for lab, gi, rows_ in (("幸 against rows 44 and 47", 1, LUCK_ROWS), ("幸, those rows at 0", 7, LUCK_ROWS), ("幸 in 貓's card, against 88 and 89", 10, CAT_ROWS), ("貓 in 幸's card, against 44 and 47", 6, LUCK_ROWS)):
        e_, ci_, a_, _ = both_(gi, rows_)
        print(f"   {lab:36s} AUC {e_:.3f} [{ci_[0]:.3f}, {ci_[1]:.3f}] ({a_} carriers)")
    near = lambda gi: sorted(comp, key=lambda i: float(JS[:, gi, i].mean()))[:10]  # noqa: E731
    print(f"   read most like 貓: {''.join(V[i] for i in near(0))}; like 幸: {''.join(V[i] for i in near(1))}; like 貓 without its two rows: {''.join(V[i] for i in near(3))}")
    real = torch.tensor([int(ids[b_, t]) for b_, t in slots])
    ar = torch.arange(SLOTS)

    def mean_ci(x_):
        lo_, hi_ = q(WS @ x_, 0.025, 0.975)
        return f"{float(x_.mean()):.3f} [{lo_:.3f}, {hi_:.3f}]"
    hr = HS[ar, real]
    print("S7. entropy of the next character, bits: after the word that stood there " + mean_ci(hr) + "; 貓 " + mean_ci(HS[:, CAT]) + "; 幸 " + mean_ci(HS[:, LUCK])
          + "; ＊ " + mean_ci(HS[:, STAR]) + "; the average word " + mean_ci(HS[:, comp].mean(1)))
    print("   shift against the word that stood there: 貓 " + mean_ci(HS[:, CAT] - hr) + "; 幸 " + mean_ci(HS[:, LUCK] - hr) + "; against the average word: 貓 "
          + mean_ci(HS[:, CAT] - HS[:, comp].mean(1)) + "; 幸 " + mean_ci(HS[:, LUCK] - HS[:, comp].mean(1)) + "; ＊ " + mean_ci(HS[:, STAR] - HS[:, comp].mean(1)))
    print(f"   where 貓 stands among the {len(comp)} words by mean entropy (1 = surest): {1 + int((HS[:, comp].mean(0) < HS[:, CAT].mean()).sum())}")
    print("   chance that the pointer writes the same character again at once: 貓 " + mean_ci(SELF[:, CAT]) + "; 幸 " + mean_ci(SELF[:, LUCK]) + "; the average word "
          + mean_ci(SELF[:, comp].mean(1)))
    js_real = JS[ar, 0, real]
    print("   distance 貓 to the word that stood there " + mean_ci(js_real) + "; ＊ to it " + mean_ci(JS[ar, 2, real]) + " bits")
    note("reading done")

    # ==================================================================================
    hdr(f"C5. ECHO — {SPOTS} spots where a word comes back, a character put behind its first showing")
    # ==================================================================================
    g = gen(7)
    word = torch.zeros(384, dtype=torch.bool)
    word[WORDS] = True
    spots = []
    a0 = 300 if not SMOKE else 20
    for b_ in range(a0, a0 + SPOTS):
        r = ids[b_].tolist()
        ok_ = [(s, t) for t in range(3, LEN) for s in range(max(1, t - 40), t - 2) if r[s] == r[t] and word[r[s]]]
        if ok_:
            spots.append((b_, *ok_[int(torch.randint(len(ok_), (1,), generator=g))]))
    com_pool = [i for i in WORDS if int(CNT[i]) >= 50]
    COMMON = sorted(com_pool[i] for i in torch.randperm(len(com_pool), generator=gen(8))[:30].tolist())
    cands = [CAT, LUCK] + RARE + [STAR] + COMMON + [CAT] * 3
    Ec = EMB[torch.tensor(cands)].clone()
    Ec[-3], Ec[-2], Ec[-1] = in_vec(CAT, card(CAT, "nocard")), in_vec(CAT, None, own=False), torch.zeros(128, dtype=F64)
    CT = torch.tensor(cands)
    GAIN, POINT = [], []
    for b_, s, t in spots:
        base_p = stock.forward(ids[b_:b_ + 1, :t + 1])[0, -1].exp()
        seq = ids[b_, :t + 1].repeat(len(cands), 1)
        seq[:, s + 1] = CT
        em = EMB[seq]
        em[:, s + 1] = Ec
        x, ps, _ = read(em)
        ev, cop, A, B = odds(x, ps, seq)
        p = ((ev + cop) / (A + B)[..., None])[:, -1]
        GAIN.append(p[torch.arange(len(cands)), CT] - base_p[CT])
        POINT.append(ps[:, -1, s + 1].exp() / (A + B)[:, -1])
    GAIN, POINT = torch.stack(GAIN), torch.stack(POINT)
    S_ = len(spots)
    WS = torch.zeros(BOOT, S_, dtype=F64).scatter_add_(1, torch.randint(S_, (BOOT, S_), generator=gen(9)), torch.ones(BOOT, S_, dtype=F64)) / S_
    rr_ = list(range(2, 2 + len(RARE)))
    cm = list(range(3 + len(RARE), 3 + len(RARE) + 30))
    gm, gb = GAIN.mean(0), WS @ GAIN
    gc, gr = float(gm[0]), float(med(gm[rr_]))
    rlo, rhi = q(gb[:, 0] / med(gb[:, rr_]), 0.025, 0.975)
    glo, ghi = q(gb[:, 0], 0.025, 0.975)
    C5 = gc >= 0.05 and gc / gr >= 0.5
    print(f"{S_} spots (words that return 3 to 40 characters later). After the second showing the odds of the character that was put behind the first one rise by: "
          f"貓 {gc:.4f} [{glo:.4f}, {ghi:.4f}], 幸 {float(gm[1]):.4f}; RARE29 middle {gr:.4f} ({float(gm[rr_].min()):.4f} to {float(gm[rr_].max()):.4f}); 30 words read 50 "
          f"times or more, middle {float(med(gm[cm])):.4f}; ＊ {float(gm[2 + len(RARE)]):.4f}")
    print(f"ratio 貓 / RARE29 {gc / gr:.2f} [{rlo:.2f}, {rhi:.2f}] -> C5 {'PASS' if C5 else 'FAIL'} (bars 0.05 and 0.5)")
    print(f"   貓 with its card at 0 {float(gm[-3]):.4f}, with its own vector at 0 {float(gm[-2]):.4f}, as an empty vector {float(gm[-1]):.4f}")
    b0 = torch.stack([stock.forward(ids[b_:b_ + 1, :t + 1])[0, -1, CAT].exp() for b_, s, t in spots])
    print(f"   貓's odds at these places without the echo {float(b0.mean()):.2e} on average; with it {float(b0.mean()) + gc:.4f}, {(float(b0.mean()) + gc) / float(b0.mean()):,.0f} times; "
          f"at {float((GAIN[:, 0] + b0 > 0.5).double().mean()):.3f} of the spots it is above one half")
    print(f"   the pointer's share landing on that place: 貓 {float(POINT[:, 0].mean()):.4f}, RARE29 middle {float(med(POINT[:, rr_].mean(0))):.4f}, common words middle {float(med(POINT[:, cm].mean(0))):.4f}")

    print("S9. a few prompts:")
    for pr in ("~我的", "~我的貓。", "~我的貓。我的", "~我的花。我的", "~我的幸。我的", "~貓", "~一個貓。一個"):
        if any(c_ not in ID for c_ in pr):
            print(f"  {pr}: not all in her vocabulary")
            continue
        p = stock.forward(torch.tensor([stock.encode(pr)]))[0, -1].exp()
        t5 = p.topk(5).indices.tolist()
        print(f"  {pr:12s} next: " + ", ".join(f"{show(V[i])} {float(p[i]):.3f}" for i in t5) + f"   貓 {float(p[CAT]):.2e} (rank {1 + int((p > p[CAT]).sum())})")
    for pr, c_ in (("~我的貓。", CAT), ("~我的花。", ID["花"])):
        w_ = torch.cat([write(list(range(FIRST + 900000 + k, FIRST + 900000 + min(k + 100, SHOW))), pr) for k in range(0, SHOW, 100)])
        rest = w_[:, len(pr):]
        cnt_ = (rest == c_).sum(1).double()
        print(f"  {SHOW} poems going on from {pr}: {V[c_]} again in {float((cnt_ > 0).double().mean()):.3f} of them, {float(cnt_.mean()):.2f} times on average;"
              f" the first one: {show(stock.decode(w_[0].tolist()))}")

    # ==================================================================================
    hdr("VERDICT (rules from PREREG.md)")
    # ==================================================================================
    core = [C2, C3, C4]
    if all(core):
        verdict = "SUPPORTED"
    elif any(core):
        verdict = "PARTIALLY SUPPORTED"
    else:
        best_ = max(res, key=lambda k: res[k]["lift"])
        verdict = "REFUTED" if res[best_]["hi"] < 1.5 and c4ci[1] < 0.70 else "NO STRUCTURE"
    print(f"C1 {C1}, C2 {C2}, C3 {C3}, C4 {C4}, C5 {C5}")
    print(f"on 'a ghost word's room is not empty, its nameplate creaks' (C2, C3, C4): {sum(core)} of 3")
    print(f"VERDICT: {verdict}")
    print(f"weights file sha256 unchanged: {file_sha() == SHA}; stock tensors in memory unchanged: "
          f"{all(torch.equal(v_, W[k]) for k, v_ in load(threads=1).W.items())}")
    print(f"runtime {time.time() - T0:.0f} s, peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc(file=sys.stdout)      # stderr is discarded by the lane's run command
        sys.exit(1)
