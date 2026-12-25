"""D05 — stanza-end predictability (linear probe). Preregistered in PREREG.md.

  ~/Projects/daughter-eim1/.venv/bin/python analyze.py 2>/dev/null | tee output.txt

Every number the brief quotes is printed here. `--smoke` runs the same code on other seeds
(9001 and up), only to catch crashes; its output is thrown away.
"""
import os
import resource
import sys
import time
from types import SimpleNamespace

sys.dont_write_bytecode = True      # leave no .pyc files outside the run dir
LANE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, LANE)
from tools.common import load, poem  # noqa: E402

import torch  # noqa: E402
from daughter import rms_norm  # noqa: E402  (common.py puts the model home on sys.path)

torch.set_grad_enabled(False)
START = time.time()
m = load(threads=1)
W, CFG = m.W, m.c
DEPTHS = ["input", "after layer 0", "after layer 1", "final"]
FIXED = "~今夜的月色真好，我想你。~春風吹落梨花雪，你在哪裏？"
TILDE, STOP, UNKNOWN = m.id["~"], m.id["。"], 1
TEMP, N, TOL = 0.85, 80, 1e-6
LAMBDAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
TRAIN, TEST = range(1, 201), range(201, 301)
if "--smoke" in sys.argv:
    TRAIN, TEST = range(9001, 9041), range(9041, 9061)
N_TEST = len(TEST)


def abort(why):
    print(f"GATE FAILED: {why} -> abort, no verdict")
    sys.exit(1)


def head(text):
    print()
    print(text)


# ---------- forward(), reimplemented so the states can be recorded (from D07's analyze.py) ----------
def layer(x, l, swap=False):
    """One layer. swap=True is the deliberate mistake used as the gate's control."""
    h, add = rms_norm(x), 0
    for i in range(CFG["heads"]):
        n = f"layers.{l}.heads.{i}"
        a = m._scores(h, n, 1 - i if swap else i).softmax(-1)
        add = add + a @ (h @ W[n + ".v"].T) @ W[n + ".o"].T
    x = x + add
    act = (rms_norm(x) @ W[f"layers.{l}.first"].T).relu()
    return x + act @ W[f"layers.{l}.second"].T


def readout(final, ids):
    """Final normalised state -> log-probabilities (vocabulary + copying)."""
    T = ids.shape[1]
    logits = final @ m.unembed.T + W["bias"][:T]
    both = torch.cat([logits, m._scores(final, "pointer", CFG["heads"])], -1).softmax(-1)
    p, copy = both[..., : CFG["vocab"]], both[..., CFG["vocab"]:]
    copied = torch.zeros_like(p).scatter_add_(2, ids[:, None, :].expand(-1, T, -1), copy)
    return (p + copied).log()


def states(ids, swap=False):
    """ids [B, T] -> residual stream [B, T, 128] at the four depths, and the log-probs."""
    x = m.embed[ids]
    rec = {"input": x}
    for l in range(CFG["layers"]):
        x = layer(x, l, swap)
        rec[f"after layer {l}"] = x
    rec["final"] = rms_norm(x)
    return rec, readout(rec["final"], ids)


def gap(a, b):
    assert torch.isfinite(a).all() and torch.isfinite(b).all(), "non-finite values"
    return float((a - b).abs().max())


# ---------- AUC, with bootstrap over test poems ----------
def tidy(s):
    """Rounded, so that identical states get identical scores in spite of float noise."""
    return (s.double() * 1e9).round()


def auc(s, y):
    """Chance that a random ending outscores a random non-ending; ties count half."""
    _, inv, count = torch.unique(tidy(s), return_inverse=True, return_counts=True)
    rank = (count.cumsum(0).double() - (count.double() - 1) / 2)[inv]
    a = int(y.sum())
    return float((rank[y].sum() - a * (a + 1) / 2) / (a * (len(y) - a)))


def pair_table(s, y, g, same=None):
    """wins[i, j], pairs[i, j]: endings of test poem i against non-endings of test poem j."""
    s, p, q = tidy(s), y.nonzero()[:, 0], (~y).nonzero()[:, 0]
    win = (s[p, None] > s[None, q]).float() + 0.5 * (s[p, None] == s[None, q]).float()
    use = torch.ones_like(win) if same is None else (same[p, None] == same[None, q]).float()
    out = []
    for M in (win * use, use):
        by_row = torch.zeros(N_TEST, len(q)).index_add_(0, g[p], M)
        out.append(torch.zeros(N_TEST, N_TEST).index_add_(1, g[q], by_row).double())
    return out


picks = torch.randint(0, N_TEST, (1000, N_TEST), generator=torch.Generator().manual_seed(20261224))
DRAWS = torch.zeros(1000, N_TEST, dtype=torch.float64).scatter_add_(
    1, picks, torch.ones(1000, N_TEST, dtype=torch.float64))
code_gap = 0.0


def test_auc(s, y, g, same=None, within=False):
    """AUC on test rows, and its value in 1000 resamples of the test poems."""
    global code_gap
    wins, pairs = pair_table(s, y, g, same)
    if within:
        wins, pairs = wins.diag(), pairs.diag()
        return float(wins.sum() / pairs.sum()), (DRAWS @ wins) / (DRAWS @ pairs)
    value = float(wins.sum() / pairs.sum())
    if same is None:
        code_gap = max(code_gap, abs(value - auc(s, y)))
    return value, ((DRAWS @ wins) * DRAWS).sum(1) / ((DRAWS @ pairs) * DRAWS).sum(1)


def interval(draws):
    return draws.quantile(torch.tensor([0.025, 0.975], dtype=torch.float64)).tolist()


def show(res, sign=""):
    lo, hi = interval(res[1])
    return f"{res[0]:{sign}.3f} [{lo:{sign}.3f}, {hi:{sign}.3f}]"


def minus(a, b):
    return a[0] - b[0], a[1] - b[1]


# ---------- ridge probe ----------
def scaler(X):
    mu, sd = X.mean(0), X.std(0)
    dead = sd < 1e-9                                   # a constant feature carries nothing
    return mu, sd.masked_fill(dead, 1.0), dead


def scaled(X, s):
    return ((X - s[0]) / s[1]).masked_fill(s[2], 0.0)


def ridge(Z, y, lams):
    """min |Zw - y|² + λn|w|² in closed form, one weight vector per λ."""
    gram, b = Z.T @ Z, Z.T @ (y - y.mean())
    eye = torch.eye(Z.shape[1], dtype=Z.dtype)
    return [torch.linalg.lstsq(gram + lam * len(Z) * eye, b[:, None]).solution[:, 0] for lam in lams]


def probe(X, y, g, Xt, lam=None):
    """Fit on training rows, score test rows. λ by 5-fold cross-validation over training poems."""
    t = y.double()
    if lam is None:
        cv = [0.0] * len(LAMBDAS)
        for fold in g.remainder(5).unique():
            out = g.remainder(5) == fold
            s = scaler(X[~out])
            Zo = scaled(X[out], s)
            for i, w in enumerate(ridge(scaled(X[~out], s), t[~out], LAMBDAS)):
                cv[i] += auc(Zo @ w, y[out]) / 5
        lam = LAMBDAS[cv.index(max(cv))]
    s = scaler(X)
    return scaled(Xt, s) @ ridge(scaled(X, s), t, [lam])[0] + t.mean(), lam


def lookup(cur, y, cur_t):
    """Training rate of the label per current character, 5 pseudo-observations at the base rate."""
    base = y.double().mean()
    n = torch.bincount(cur, minlength=384).double()
    k = torch.bincount(cur, weights=y.double(), minlength=384)
    return ((k + 5 * base) / (n + 5))[cur_t]


# ---------- gates that need no corpus ----------
print("=" * 78)
print("D05 — stanza-end predictability: linear probe for next character in {~, 。}")
print("=" * 78)
head("gates (rules from PREREG.md):")
fixed = torch.tensor([m.encode(FIXED)])
assert (fixed != UNKNOWN).all(), "fixed text contains an unknown character"
stock = m.forward(fixed)
rec, lp = states(fixed)
long_ids = torch.tensor([(m.encode(FIXED) * 8)[: CFG["period"]]])
d1, d1b = gap(lp, stock), gap(states(long_ids)[1], m.forward(long_ids))
print(f"  1. max abs log-prob diff vs stock: fixed text ({fixed.shape[1]} chars) {d1:.3e}, "
      f"full context ({long_ids.shape[1]} chars) {d1b:.3e}")
if not max(d1, d1b) < TOL:
    abort("reimplementation differs from stock forward")

d2 = max(gap(readout(rms_norm(layer(rec["after layer 0"], 1)), fixed), stock),
         gap(readout(rms_norm(rec["after layer 1"]), fixed), stock))
d2b = gap(states(fixed, swap=True)[1], stock)
print(f"  2. recorded states fed back in: {d2:.3e}; control, position biases swapped between heads: {d2b:.3e}")
if not d2 < TOL < d2b:
    abort("recorded states are not the ones used, or the gate cannot see a wrong forward")

one = torch.tensor([m.encode(poem(m, TRAIN[0]))])
full, full_lp = states(one)
d3 = 0.0
for t in range(1, one.shape[1] + 1):
    part, part_lp = states(one[:, :t])
    d3 = max(d3, gap(part_lp[0, -1], full_lp[0, t - 1]),
             max(gap(part[d][0, -1], full[d][0, t - 1]) for d in DEPTHS))
print(f"  3. no peeking ahead, seed {TRAIN[0]}, prefix by prefix vs one full pass: max abs diff {d3:.3e}")
if not d3 < TOL:
    abort("full-pass states differ from the states she had while writing")

g_ = torch.Generator().manual_seed(1)
s_, y_ = torch.randint(0, 9, (400,), generator=g_).double(), torch.rand(400, generator=g_) < 0.3
brute = (s_[y_][:, None] > s_[~y_][None]).double() + 0.5 * (s_[y_][:, None] == s_[~y_][None]).double()
known = [auc(y_.double(), y_), auc(-y_.double(), y_), auc(torch.zeros(400), y_)]
d4 = abs(auc(s_, y_) - float(brute.mean()))
print(f"  4. AUC code: perfect {known[0]:.3f}, reversed {known[1]:.3f}, constant {known[2]:.3f}; "
      f"rank formula vs brute-force pairs with ties: {d4:.1e}")
if known != [1.0, 0.0, 0.5] or not d4 < 1e-9:
    abort("AUC code is wrong")


# ---------- corpus ----------
def read(ids):
    """States [poems * 80, 128] per depth, and log-probs [poems, 81, 384]."""
    parts = [states(chunk) for chunk in ids.split(25)]
    X = {d: torch.cat([r[d] for r, _ in parts])[:, :-1].reshape(-1, CFG["width"]) for d in DEPTHS}
    return X, torch.cat([p for _, p in parts])


def collect(seeds):
    """Her poems for these seeds: states, labels, her own odds, and simple counts, per position."""
    ids = torch.tensor([m.encode(poem(m, s, n=N, temperature=TEMP)) for s in seeds])
    X, lp = read(ids)
    r = SimpleNamespace(ids=ids, X=X)
    r.diff = gap(lp, torch.cat([m.forward(chunk) for chunk in ids.split(25)]))
    r.cur, r.nxt = ids[:, :-1].flatten(), ids[:, 1:].flatten()
    r.g = torch.arange(len(ids)).repeat_interleave(N)
    lp = lp[:, :-1].reshape(-1, CFG["vocab"]).clone()
    lp[:, UNKNOWN] = -torch.inf
    own = (lp / TEMP).softmax(-1)                      # exactly what generate() samples from
    r.own_line, r.own_stanza = own[:, STOP], own[:, TILDE]
    r.own = r.own_line + r.own_stanza
    r.y = (r.nxt == STOP) | (r.nxt == TILDE)
    line, stanza = torch.zeros(len(ids), N), torch.zeros(len(ids), N)
    for t in range(1, N):                              # characters since the last 。 or ~ / since the last ~
        c = ids[:, t]
        line[:, t] = torch.where((c == STOP) | (c == TILDE), 0, line[:, t - 1] + 1)
        stanza[:, t] = torch.where(c == TILDE, 0, stanza[:, t - 1] + 1)
    marks = (ids[:, :-1] == TILDE).double().cumsum(1) - 1        # ~ she wrote so far, prompt excluded
    before = torch.cat([torch.zeros(len(ids), 1), line[:, :-1]], 1)   # length of the line a 。 just closed
    r.line, r.stanza, r.marks, r.before = (v.double().flatten() for v in (line, stanza, marks, before))
    E = m.embed[ids[:, :-1]]
    r.prev = torch.cat([torch.zeros_like(E[:, :1]), E[:, :-1]], 1).reshape(-1, CFG["width"])
    r.at_stop = r.cur == STOP                          # she has just written 。
    return r


A, B = collect(TRAIN), collect(TEST)
diff = max(A.diff, B.diff)
print(f"  1b. all {len(A.ids) + len(B.ids)} poems: max abs log-prob diff vs stock {diff:.3e}")
if not diff < TOL:
    abort("reimplementation differs from stock forward on a poem")

Z = scaled(A.X["final"], scaler(A.X["final"]))
target = A.y.double() - A.y.double().mean()
augmented = torch.cat([Z, (1e-2 * len(Z)) ** 0.5 * torch.eye(Z.shape[1], dtype=Z.dtype)])
w_aug = torch.linalg.lstsq(augmented, torch.cat([target, torch.zeros(Z.shape[1])])[:, None]).solution[:, 0]
d5 = gap(ridge(Z, A.y.double(), [1e-2])[0], w_aug)
print(f"  5. ridge code: normal equations vs augmented least squares, max abs weight diff {d5:.1e}")
if not d5 < 1e-8:
    abort("ridge code is wrong")


def both(name):
    return torch.cat([getattr(A, name), getattr(B, name)])


def calibration(p, y):
    """Mean of her own odds, observed rate, and their distance in standard errors."""
    p, y = p.double(), y.double()
    return float(p.mean()), float(y.mean()), float((y - p).sum() / (p * (1 - p)).sum().sqrt())


stops = both("at_stop")
c1, c3 = calibration(both("own"), both("y")), calibration(both("own_stanza")[stops], both("nxt")[stops] == TILDE)
print(f"  6. her own odds are the ones the text was drawn from: mean P(ending) {c1[0]:.4f} vs rate {c1[1]:.4f} "
      f"({c1[2]:+.2f} standard errors);")
print(f"     after a 。, mean P(~) {c3[0]:.4f} vs rate {c3[1]:.4f} ({c3[2]:+.2f} standard errors)")
if not max(abs(c1[2]), abs(c3[2])) < 4:
    abort("her own odds do not match the text")

nxt = both("nxt")
head(f"corpus: {len(A.ids) + len(B.ids)} poems, prompt ~, {N} characters, temperature {TEMP}")
print(f"  train: seeds {TRAIN[0]}..{TRAIN[-1]}, {len(A.y)} positions, {int(A.y.sum())} followed by an ending "
      f"({100 * float(A.y.double().mean()):.1f}%)")
print(f"  test:  seeds {TEST[0]}..{TEST[-1]}, {len(B.y)} positions, {int(B.y.sum())} followed by an ending "
      f"({100 * float(B.y.double().mean()):.1f}%)")
n_line, n_stanza = int((nxt == STOP).sum()), int((nxt == TILDE).sum())
print(f"  written in all {len(nxt)} steps: 。 {n_line}, ~ {n_stanza}, ？ {int((nxt == m.id['？']).sum())}, "
      f"！ {int((nxt == m.id['！']).sum())}, ， {int((nxt == m.id['，']).sum())}, "
      f"line break {int((nxt == m.id[chr(10)]).sum())}; 。 per ~: {n_line / n_stanza:.1f}")
print(f"  ~ written right after a 。: {int(((nxt == TILDE) & stops).sum())} of {n_stanza} "
      f"({100 * int(((nxt == TILDE) & stops).sum()) / n_stanza:.1f}%)")

# ---------- H1, H2: an ending of either kind, one character ahead ----------
head("(H1, H2) next character is an ending, 。 or ~. Held-out AUC [95% interval over test poems]")
print("  score                        all positions            same current character   within one poem          λ/n")
S, R1 = {}, {}
for d in DEPTHS:
    S[d], lam = probe(A.X[d], A.y, A.g, B.X[d])
    R1[d] = test_auc(S[d], B.y, B.g)
    print(f"  probe, {d:<20s}  {show(R1[d])}     {show(test_auc(S[d], B.y, B.g, same=B.cur))}     "
          f"{show(test_auc(S[d], B.y, B.g, within=True))}     {lam:g}")
    if d == "final":
        LAM = lam
S["lookup"], S["own"] = lookup(A.cur, A.y, B.cur), B.own
for k, name in (("lookup", "lookup, current character"), ("own", "her own odds (ceiling)")):
    R1[k] = test_auc(S[k], B.y, B.g)
    print(f"  {name:<27s}  {show(R1[k])}     {show(test_auc(S[k], B.y, B.g, same=B.cur))}     "
          f"{show(test_auc(S[k], B.y, B.g, within=True))}")
gain_in, gain_look = minus(R1["final"], R1["input"]), minus(R1["final"], R1["lookup"])
print(f"  gain from context, final minus input probe:  {show(gain_in, '+')}")
print(f"  gain from context, final minus lookup table: {show(gain_look, '+')}")
print(f"  share of that gain (over the input probe) present after layer 0: "
      f"{100 * (R1['after layer 0'][0] - R1['input'][0]) / gain_in[0]:.0f}%, "
      f"after layer 1: {100 * (R1['after layer 1'][0] - R1['input'][0]) / gain_in[0]:.0f}%")
print(f"  ceiling minus final: {show(minus(R1['own'], R1['final']), '+')}; the final probe has "
      f"{100 * (R1['final'][0] - 0.5) / (R1['own'][0] - 0.5):.0f}% of the ceiling's distance from 0.5")

# ---------- H3: the stanza end proper ----------
a, b = A.at_stop, B.at_stop
ya, yb = A.nxt[a] == TILDE, B.nxt[b] == TILDE
head("(H3) she has just written 。: does ~ come next? Own probe, only these positions")
print(f"  train {int(a.sum())} positions, {int(ya.sum())} followed by ~ ({100 * float(ya.double().mean()):.1f}%); "
      f"test {int(b.sum())} positions, {int(yb.sum())} followed by ~ ({100 * float(yb.double().mean()):.1f}%)")
print("  score                        all these positions      within one poem          λ/n")
T3, R3 = {}, {}
for d in DEPTHS:
    T3[d], lam = probe(A.X[d][a], ya, A.g[a], B.X[d][b])
    R3[d] = test_auc(T3[d], yb, B.g[b])
    print(f"  probe, {d:<20s}  {show(R3[d])}     {show(test_auc(T3[d], yb, B.g[b], within=True))}     {lam:g}")
    if d == "final":
        LAM3 = lam
R3["own"] = test_auc(B.own_stanza[b], yb, B.g[b])
print(f"  her own odds (ceiling)       {show(R3['own'])}     "
      f"{show(test_auc(B.own_stanza[b], yb, B.g[b], within=True))}")
print(f"  ceiling minus final: {show(minus(R3['own'], R3['final']), '+')}; the final probe has "
      f"{100 * (R3['final'][0] - 0.5) / (R3['own'][0] - 0.5):.0f}% of the ceiling's distance from 0.5")

# ---------- controls ----------
head("(C1) shuffled training labels, final state, 20 probes")
null1, null3 = [], []
for s in range(1000, 1020):
    gen = torch.Generator().manual_seed(s)
    null1.append(auc(probe(A.X["final"], A.y[torch.randperm(len(A.y), generator=gen)], A.g, B.X["final"], LAM)[0], B.y))
    null3.append(auc(probe(A.X["final"][a], ya[torch.randperm(len(ya), generator=gen)], A.g[a],
                           B.X["final"][b], LAM3)[0], yb))
for name, v in (("either ending", null1), ("~ after 。", null3)):
    print(f"  {name}: mean {sum(v) / 20:.3f}, lowest {min(v):.3f}, highest {max(v):.3f}")

head("(C2) scrambled layers (entries of every layer matrix permuted), 10 draws, same poems, same probe")
learned, scr = dict(W), {"after layer 0": [], "final": [], "~ after 。, final": []}
for s in range(3000, 3010):
    gen = torch.Generator().manual_seed(s)
    for k, v in learned.items():
        if k.startswith("layers."):
            W[k] = v.flatten()[torch.randperm(v.numel(), generator=gen)].reshape(v.shape)
    Xa, Xb = read(A.ids)[0], read(B.ids)[0]
    for d in ("after layer 0", "final"):
        scr[d].append(auc(probe(Xa[d], A.y, A.g, Xb[d])[0], B.y))
    scr["~ after 。, final"].append(auc(probe(Xa["final"][a], ya, A.g[a], Xb["final"][b])[0], yb))
W.update(learned)
for name, v in scr.items():
    print(f"  {name}: mean {sum(v) / 10:.3f}, lowest {min(v):.3f}, highest {max(v):.3f}")
print(f"  weights restored, fixed text again: max abs diff {gap(states(fixed)[1], stock):.3e}")

# ---------- secondary ----------
head("(S0) the small split, train seeds " + f"{TRAIN[0]}..{TRAIN[15]}, test seeds {TRAIN[16]}..{TRAIN[23]}")
tr, te = A.g < 16, (A.g >= 16) & (A.g < 24)
small = [auc(probe(A.X[d][tr], A.y[tr], A.g[tr], A.X[d][te])[0], A.y[te]) for d in DEPTHS]
print("  either ending: " + ", ".join(f"{d} {v:.3f}" for d, v in zip(DEPTHS, small))
      + f"; lookup {auc(lookup(A.cur[tr], A.y[tr], A.cur[te]), A.y[te]):.3f}; her own odds {auc(A.own[te], A.y[te]):.3f}")

head("(S1) the two endings apart, each against everything else, all positions")
for name, char, own in (("next is 。", STOP, B.own_line), ("next is ~", TILDE, B.own_stanza)):
    v = [auc(probe(A.X[d], A.nxt == char, A.g, B.X[d])[0], B.nxt == char) for d in DEPTHS]
    print(f"  {name}: " + ", ".join(f"{d} {x:.3f}" for d, x in zip(DEPTHS, v))
          + f"; lookup {auc(lookup(A.cur, A.nxt == char, B.cur), B.nxt == char):.3f}; her own odds {auc(own, B.nxt == char):.3f}")


def one_hot(v, top):
    return torch.nn.functional.one_hot(v.clamp_max(top).long(), top + 1).double()


head("(S4) the same ridge on hand-made inputs, either ending")
hand = lambda r: {"current character": r.X["input"],
                  "+ previous character": torch.cat([r.X["input"], r.prev], 1),
                  "+ line length so far": torch.cat([r.X["input"], one_hot(r.line, 15)], 1),
                  "+ both": torch.cat([r.X["input"], r.prev, one_hot(r.line, 15)], 1)}
Ha, Hb = hand(A), hand(B)
for k in Ha:
    res = test_auc(probe(Ha[k], A.y, A.g, Hb[k])[0], B.y, B.g)
    print(f"  {k:<24s} {show(res)}   final state minus this: {show(minus(R1['final'], res), '+')}")
print("  after a 。, is ~ next:")
hand3 = lambda r, k: {"character before the 。": r.prev[k], "length of that line": one_hot(r.before[k], 15),
                      "stanza length so far": r.stanza[k][:, None], "~ written so far": r.marks[k][:, None]}
Ha, Hb = hand3(A, a), hand3(B, b)
Ha["all four"], Hb["all four"] = torch.cat(list(Ha.values()), 1), torch.cat(list(Hb.values()), 1)
for k in Ha:
    res = test_auc(probe(Ha[k], ya, A.g[a], Hb[k])[0], yb, B.g[b])
    print(f"  {k:<24s} {show(res)}   final state minus this: {show(minus(R3['final'], res), '+')}")

head("(S5) lead time: character t+k is an ending, positions 0..74 for every k")
at = lambda r: torch.arange(len(r.cur)).remainder(N) <= N - 6
fa, fb = at(A), at(B)
for k in range(1, 7):
    lab = lambda r: ((r.ids == STOP) | (r.ids == TILDE))[:, k: k + N - 5].flatten()
    la, lb = lab(A), lab(B)
    p = test_auc(probe(A.X["final"][fa], la, A.g[fa], B.X["final"][fb])[0], lb, B.g[fb])
    q = test_auc(lookup(A.cur[fa], la, B.cur[fb]), lb, B.g[fb])
    print(f"  k={k}: final state {show(p)}   lookup {show(q)}   difference {show(minus(p, q), '+')}")

head("(S6) mean probe score by current character (test, >= 30 positions), with the real rate of an ending next")
n = torch.bincount(B.cur, minlength=384)
mean_by = lambda v: torch.bincount(B.cur, weights=v.double(), minlength=384) / n
score, rate = mean_by(S["final"]), mean_by(B.y)
order = sorted((i for i in range(384) if n[i] >= 30), key=lambda i: -float(score[i]))
word = lambda i: f"{m.vocab[i]} {float(score[i]):.2f} / {float(rate[i]):.2f} (n={int(n[i])})"
print(f"  {len(order)} characters qualify; score / rate")
print("  highest: " + ", ".join(word(i) for i in order[:10]))
print("  lowest:  " + ", ".join(word(i) for i in order[::-1][:10]))


def spearman(u, v):
    r = []
    for x in (u, v):
        _, inv, count = torch.unique(tidy(x), return_inverse=True, return_counts=True)
        r.append((count.cumsum(0).double() - (count.double() - 1) / 2)[inv])
    u, v = r[0] - r[0].mean(), r[1] - r[1].mean()
    return float((u * v).sum() / (u.norm() * v.norm()))


head("(S7) probe score against her own odds of an ending, rank correlation on the test positions")
print("  either ending: " + ", ".join(f"{d} {spearman(S[d], B.own):.3f}" for d in DEPTHS))
print("  ~ after 。:    " + ", ".join(f"{d} {spearman(T3[d], B.own_stanza[b]):.3f}" for d in DEPTHS[1:]))

head(f"(S8) numbers for option B, all {len(A.ids) + len(B.ids)} poems unless stated")
own3, hit3, st3 = both("own_stanza")[stops], (nxt == TILDE)[stops], both("stanza")[stops]
q = own3.quantile(torch.tensor([0.1, 0.5, 0.9], dtype=torch.float64)).tolist()
print(f"  ~ follows a 。 {100 * float(hit3.double().mean()):.1f}% of the time (n={len(hit3)}); her own odds of it: "
      f"10th percentile {100 * q[0]:.1f}%, median {100 * q[1]:.1f}%, 90th {100 * q[2]:.1f}%")
print("  by stanza length so far (characters since the last ~, 。 included):")
for lo, hi in ((1, 5), (6, 10), (11, 20), (21, 40), (41, 79)):
    k = (st3 >= lo) & (st3 <= hi)
    print(f"    {lo}-{hi}: ~ follows {100 * float(hit3[k].double().mean()):.1f}% (n={int(k.sum())}), "
          f"her mean odds {100 * float(own3[k].mean()):.1f}%")


def tenths(s, y):
    order, k = s.argsort(descending=True), len(s) // 10
    return 100 * float(y[order[:k]].double().mean()), 100 * float(y[order[-k:]].double().mean()), k


for name, s, y in (("either ending", S["final"], B.y), ("~ after 。", T3["final"], yb)):
    hi, lo, k = tenths(s, y)
    print(f"  probe on the final state, {name} (test): top tenth {hi:.1f}%, bottom tenth {lo:.1f}%, "
          f"overall {100 * float(y.double().mean()):.1f}% ({k} positions per tenth)")

head("(S9) a clock? output bias over positions 0..79")
for name, i in (("~", TILDE), ("。", STOP)):
    v = W["bias"][:N, i]
    print(f"  {name}: lowest {float(v.min()):+.4f}, highest {float(v.max()):+.4f}")

# ---------- verdict ----------
head(f"AUC code cross-check over every score above (pair count vs rank formula): max gap {code_gap:.1e}")
if not code_gap < 1e-9:
    abort("the two AUC formulas disagree")
lo_in, lo_look, lo3 = interval(gain_in[1])[0], interval(gain_look[1])[0], interval(R3["final"][1])[0]
none = R1["final"][0] <= max(null1)
H1 = R1["final"][0] >= 0.70
H2 = min(gain_in[0], gain_look[0]) >= 0.05 and min(lo_in, lo_look) > 0
H3 = R3["final"][0] >= 0.60 and lo3 > 0.50
head("prediction check (rules from PREREG.md):")
print(f"  no structure: final AUC {R1['final'][0]:.3f} <= highest shuffled {max(null1):.3f} ? {none}")
print(f"  H1  final AUC {R1['final'][0]:.3f} >= 0.70 ? {H1}")
print(f"  H2  gain over the current character {gain_in[0]:+.3f} and {gain_look[0]:+.3f}, both >= 0.05, "
      f"intervals above 0 ({lo_in:+.3f}, {lo_look:+.3f}) ? {H2}")
print(f"  H3  ~ after 。: final AUC {R3['final'][0]:.3f} >= 0.60, interval above 0.50 ({lo3:.3f}) ? {H3}")
verdict = ("NO STRUCTURE" if none else "REFUTED" if not H1
           else "SUPPORTED" if H2 and H3 else "PARTIALLY SUPPORTED")
print(f"  verdict: {verdict}")

head(f"first test poem (seed {TEST[0]}); the digit is the probe's tenth after reading that character, 9 = surest of an ending next")
tenth = (S["final"].argsort().argsort() * 10 // len(B.y))[:N].tolist()
print("  " + "".join(m.vocab[c] + str(k) for c, k in zip(B.ids[0].tolist(), tenth)).replace("\n", "/"))

# ---------- added after the first run: see PREREG.md, Deviations. Fresh poems, no effect on the verdict ----------
FRESH = range(301, 501) if "--smoke" not in sys.argv else range(9061, 9101)
F = collect(FRESH)
N_TEST = len(FRESH)                                    # the test functions above now resample these poems
picks = torch.randint(0, N_TEST, (1000, N_TEST), generator=torch.Generator().manual_seed(20261224))
DRAWS = torch.zeros(1000, N_TEST, dtype=torch.float64).scatter_add_(
    1, picks, torch.ones(1000, N_TEST, dtype=torch.float64))
f = F.at_stop
yf, gf = F.nxt[f] == TILDE, F.g[f]
print()
print("-" * 78)
print("ADDED AFTER THE FIRST RUN (see PREREG.md, Deviations; no effect on the verdict)")
print("-" * 78)
print(f"fresh poems: seeds {FRESH[0]}..{FRESH[-1]}, {len(F.y)} positions; "
      f"{int(f.sum())} right after a 。, {int(yf.sum())} of them followed by ~")
print(f"  max abs log-prob diff vs stock {F.diff:.3e}")
if not F.diff < TOL:
    abort("reimplementation differs from stock forward on a fresh poem")
c1, c3 = calibration(F.own, F.y), calibration(F.own_stanza[f], yf)
print(f"  her odds vs rate: either ending {c1[0]:.4f} vs {c1[1]:.4f} ({c1[2]:+.2f} standard errors); "
      f"~ after 。 {c3[0]:.4f} vs {c3[1]:.4f} ({c3[2]:+.2f} standard errors)")

head("(E1) the same probes on the fresh poems")
Q1 = {d: test_auc(probe(A.X[d], A.y, A.g, F.X[d])[0], F.y, F.g) for d in DEPTHS}
Q1["lookup, current character"] = test_auc(lookup(A.cur, A.y, F.cur), F.y, F.g)
Q1["her own odds (ceiling)"] = test_auc(F.own, F.y, F.g)
Q3 = {d: test_auc(probe(A.X[d][a], ya, A.g[a], F.X[d][f])[0], yf, gf) for d in DEPTHS}
Q3["her own odds (ceiling)"] = test_auc(F.own_stanza[f], yf, gf)
for k in Q1:
    print(f"  {k:<26s} either ending {show(Q1[k])}" + (f"   ~ after 。 {show(Q3[k])}" if k in Q3 else ""))
g1, g2 = minus(Q1["final"], Q1["input"]), minus(Q1["final"], Q1["lookup, current character"])
print(f"  gain over the current character: {show(g1, '+')} (input probe), {show(g2, '+')} (lookup)")
again = (Q1["final"][0] >= 0.70, min(g1[0], g2[0]) >= 0.05 and min(interval(g1[1])[0], interval(g2[1])[0]) > 0,
         Q3["final"][0] >= 0.60 and interval(Q3["final"][1])[0] > 0.50)
print(f"  H1, H2, H3 on the fresh poems: {again[0]}, {again[1]}, {again[2]}")

head("(E2) hers minus scrambled layers, final state, mean over the 10 scrambles of C2, paired by poem")
mix1, mix3 = [], []
for s in range(3000, 3010):
    gen = torch.Generator().manual_seed(s)
    for k, v in learned.items():
        if k.startswith("layers."):
            W[k] = v.flatten()[torch.randperm(v.numel(), generator=gen)].reshape(v.shape)
    Xa, Xf = read(A.ids)[0]["final"], read(F.ids)[0]["final"]
    mix1.append(test_auc(probe(Xa, A.y, A.g, Xf)[0], F.y, F.g))
    mix3.append(test_auc(probe(Xa[a], ya, A.g[a], Xf[f])[0], yf, gf))
W.update(learned)
average = lambda rs: (sum(r[0] for r in rs) / len(rs), sum(r[1] for r in rs) / len(rs))
for name, hers, mix in (("either ending", Q1["final"], average(mix1)), ("~ after 。", Q3["final"], average(mix3))):
    print(f"  {name}: scrambled {show(mix)}, hers minus scrambled {show(minus(hers, mix), '+')}")
free = average(mix1)[0] - Q1["input"][0]
print(f"  of the {g1[0]:+.3f} that context adds to the input probe, scrambled layers get {free:+.3f} ({100 * free / g1[0]:.0f}%)")
print(f"  weights restored, fixed text again: max abs diff {gap(states(fixed)[1], stock):.3e}")

head("(E3) after a 。: does the pointer decide whether the stanza closes?")


def without_pointer(r):
    """Her odds of ~ with the copy branch switched off, i.e. the vocabulary branch alone (D06's cut)."""
    logits = r.X["final"] @ m.unembed.T + W["bias"][:N].repeat(len(r.ids), 1)
    logits[:, UNKNOWN] = -torch.inf
    return (logits / TEMP).softmax(-1)[:, TILDE]


def last_time(ids):
    """Per position: 0 = no earlier 。, 1 = the previous 。 was followed by ~, 2 = by something else."""
    now, out = torch.zeros(len(ids), dtype=torch.long), []
    for t in range(N):
        out.append(now)
        now = torch.where(ids[:, t] == STOP, torch.where(ids[:, t + 1] == TILDE, 1, 2), now)
    return torch.stack(out, 1).flatten()


cut, cache, chunk = without_pointer(F), {}, F.ids[:25]
p = m.forward(chunk, cache).exp()
p = p - torch.zeros_like(p).scatter_add_(2, chunk[:, None, :].expand(-1, chunk.shape[1], -1), cache["copy"])
p = p[:, :-1].clamp_min(1e-300).log()
p[..., UNKNOWN] = -torch.inf
d6 = gap((p / TEMP).softmax(-1)[..., TILDE].flatten(), cut[: 25 * N])
print(f"  pointer switched off, against stock output with the copied part subtracted (25 poems): max abs diff {d6:.1e}")
if not d6 < TOL:
    abort("pointer-off odds are wrong")


def mean_where(v, mask):
    """Mean of v over the masked fresh positions, and its bootstrap values over poems."""
    k = torch.bincount(F.g[mask], weights=v[mask].double(), minlength=N_TEST)
    n = torch.bincount(F.g[mask], minlength=N_TEST).double()
    return float(k.sum() / n.sum()), (DRAWS @ k) / (DRAWS @ n)


hit, own, before = F.nxt == TILDE, F.own_stanza, last_time(F.ids)
print("  what followed the previous 。    n     ~ follows now   her mean odds   with the pointer off")
for i, name in ((1, "~"), (2, "something else"), (0, "(no earlier 。)")):
    k = f & (before == i)
    print(f"  {name:<28s} {int(k.sum()):5d}   {100 * mean_where(hit, k)[0]:8.1f}%   "
          f"{100 * mean_where(own, k)[0]:13.1f}%   {100 * mean_where(cut, k)[0]:13.1f}%")
yes, no = f & (before == 1), f & (before == 2)
gaps = [minus(mean_where(v, yes), mean_where(v, no)) for v in (hit, own, cut)]
print("  difference, ~ minus something else: rate " + show(gaps[0], "+") + ", her odds " + show(gaps[1], "+")
      + ", pointer off " + show(gaps[2], "+"))
P1 = gaps[0][0] > 0 and gaps[2][0] <= 0.5 * gaps[1][0]
print(f"  P1  ~ more often after a ~ ({gaps[0][0]:+.3f}), and the gap in her odds at least halved without the "
      f"pointer ({gaps[1][0]:+.3f} to {gaps[2][0]:+.3f}) ? {P1}")
print("  stanza length so far             n     ~ follows now   her mean odds   with the pointer off")
for lo, hi in ((1, 5), (6, 10), (11, 20), (21, 40), (41, 79), (6, 20)):
    k = f & (F.stanza >= lo) & (F.stanza <= hi)
    print(f"  {f'{lo}-{hi}':<28s} {int(k.sum()):5d}   {100 * mean_where(hit, k)[0]:8.1f}%   "
          f"{100 * mean_where(own, k)[0]:13.1f}%   {100 * mean_where(cut, k)[0]:13.1f}%")
late, early = f & (F.stanza >= 41), f & (F.stanza >= 6) & (F.stanza <= 20)
fall = [mean_where(v, late)[0] / mean_where(v, early)[0] for v in (hit, own, cut)]
print(f"  41-79 as a share of 6-20: rate {fall[0]:.2f}, her odds {fall[1]:.2f}, pointer off {fall[2]:.2f}")
print(f"  P2  with the pointer off, at least 0.8 ? {fall[2] >= 0.8}")
budget, on_tilde = [], []
for chunk in F.ids.split(25):
    cache = {}
    m.forward(chunk, cache)
    c = cache["copy"][:, :-1]
    budget.append(c.sum(-1).flatten())
    on_tilde.append((c * (chunk == TILDE)[:, None]).sum(-1).flatten())
budget, on_tilde = torch.cat(budget), torch.cat(on_tilde)
print("  what the pointer does after a 。, by stanza length so far (temperature 1, as in D01):")
for lo, hi in ((1, 5), (6, 10), (11, 20), (21, 40), (41, 79)):
    k = f & (F.stanza >= lo) & (F.stanza <= hi)
    print(f"    {lo}-{hi}: copy budget {mean_where(budget, k)[0]:.3f}, "
          f"{100 * mean_where(on_tilde, k)[0] / mean_where(budget, k)[0]:.1f}% of it on ~")
kinds = lambda r, k: torch.nn.functional.one_hot(last_time(r.ids)[k], 3).double()
print("  AUC for ~ after a 。: her odds " + show(Q3["her own odds (ceiling)"]) + ", pointer off "
      + show(test_auc(cut[f], yf, gf)))
print("    probe on the final state " + show(Q3["final"]) + ", what followed the previous 。, nothing else "
      + show(test_auc(probe(kinds(A, a), ya, A.g[a], kinds(F, f))[0], yf, gf)))

head("(E4) how soon does the first stanza close? all poems of this run")
every = torch.cat([A.ids, B.ids, F.ids])[:, 1:] == TILDE
length = torch.where(every.any(1), every.double().argmax(1), 999)      # characters before the first ~
for top in (10, 20, 30, 40, 79):
    share = float((length <= top).double().mean())
    print(f"  within {top} characters: {100 * share:.1f}% of {len(length)} poems, one in {1 / share:.1f}")

head("(E5) she writes the same 500 seeds with the pointer off (D06's cut)")


def muted(ids, cache=None):
    """forward() with nothing to copy: the vocabulary branch gets all the mass."""
    return (states(ids)[0]["final"] @ m.unembed.T + W["bias"][: ids.shape[1]]).log_softmax(-1)


m.forward = lambda ids, cache=None: states(ids)[1]     # harness check: my forward, stock generate()
same = sum(m.encode(poem(m, TRAIN[i], n=N, temperature=TEMP)) == A.ids[i].tolist() for i in range(3))
m.forward = muted
O = collect([*TRAIN, *TEST, *FRESH])
del m.forward                                          # stock forward is back
o = O.at_stop
c5 = calibration(without_pointer(O)[o], O.nxt[o] == TILDE)
print(f"  harness: pointer on, {same} of 3 poems identical to stock; pointer-off odds of ~ after 。 vs rate in the new text "
      f"{c5[0]:.4f} vs {c5[1]:.4f} ({c5[2]:+.2f} standard errors)")
if same != 3 or not abs(c5[2]) < 4:
    abort("the pointer-off writer is not what it should be")
whole = lambda name: torch.cat([getattr(r, name) for r in (A, B, F)])
print("  ~ after a 。, by stanza length so far     pointer on             pointer off")
kept = {}
for lo, hi in ((1, 5), (6, 10), (11, 20), (21, 40), (41, 79), (6, 20)):
    cells = []
    for stop_, stanza_, nxt_ in ((whole("at_stop"), whole("stanza"), whole("nxt")), (o, O.stanza, O.nxt)):
        k = stop_ & (stanza_ >= lo) & (stanza_ <= hi)
        cells.append((float((nxt_[k] == TILDE).double().mean()), int(k.sum())))
    kept[lo, hi] = cells
    print(f"  {f'{lo}-{hi}':<38s} " + "     ".join(f"{100 * v:5.1f}% (n={c})" for v, c in cells))
steady = [kept[41, 79][i][0] / kept[6, 20][i][0] for i in (0, 1)]
print(f"  41-79 as a share of 6-20: pointer on {steady[0]:.2f}, pointer off {steady[1]:.2f}")
written = O.ids[:, 1:] == TILDE
length_off = torch.where(written.any(1), written.double().argmax(1), 999)
print("  first stanza closed within         pointer on   pointer off   difference (points, paired by seed)")
for top in (10, 20, 30, 40, 79):
    d = (length_off <= top).double() - (length <= top).double()
    half = 1.96 * float(d.std()) / len(d) ** 0.5
    if top == 40:
        P3 = steady[1] >= 0.8 and float(d.mean()) - half > 0
    print(f"  {top} characters {100 * float((length <= top).double().mean()):21.1f}%   "
          f"{100 * float((length_off <= top).double().mean()):10.1f}%   "
          f"{100 * float(d.mean()):+.1f} [{100 * (float(d.mean()) - half):+.1f}, {100 * (float(d.mean()) + half):+.1f}]")
print(f"  ~ per poem: pointer on {float(every.sum()) / len(every):.2f}, pointer off {float(written.sum()) / len(written):.2f}")
print(f"  P3  closing rate holds up in long stanzas (at least 0.8) and more first stanzas close within 40 ? {P3}")
print()
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
print(f"runtime {time.time() - START:.0f} s, peak memory {peak:.1f} GB")
