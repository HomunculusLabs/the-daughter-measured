"""D50 — Is the sound sheet load-bearing? (run 20261225-neon1-D50).

Preregistered in PREREG.md next to this file. Every number quoted in the brief is printed here.
Weights file is read-only. Each condition is a fresh Daughter built from a cloned W dict.
CPU float64, torch.set_num_threads(1), no bytecode written, no numpy/sklearn.
"""
import hashlib
import math
import os
import resource
import sys
import time
import traceback
from collections import Counter

sys.dont_write_bytecode = True
RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN))
D15_DIR = os.path.join(LANE, "runs", "20261224-wave2-D15")
D12_DIR = os.path.join(LANE, "runs", "20261224-wave2-D12")
sys.path[:0] = [LANE, D15_DIR]

import torch  # noqa: E402
from tools.common import WDIR, Daughter, load, poem  # noqa: E402
from sounds import SPECIAL, load_table  # noqa: E402

torch.set_grad_enabled(False)
sys.stdout.reconfigure(line_buffering=True)

T0 = time.time()
EXPECTED_SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
F64 = torch.float64
LN2 = math.log(2.0)
LEN = 80
TEMP = 0.85
T_PRIM = 20
N_POEMS = 400
FIRST_SEED = 50001
SEEDS = list(range(FIRST_SEED, FIRST_SEED + N_POEMS))
K_CTRL = 20
BOOT = 2000
SWAPS = 2000
BOOT_SEED = 20261225
SHEET_SLICE = slice(96, 128)

stock_disk = load(threads=1)
V = stock_disk.vocab
ID = stock_disk.id
BASE_W = {k: v.clone() for k, v in stock_disk.W.items()}
CFG = stock_disk.c
HALF = CFG["width"] // 2
ROOT = CFG["width"] ** 0.5
STAR = ID["＊"]
TILDE = ID["~"]
COLS = [i for i in range(len(V)) if i != STAR]
CH = [i for i, c in enumerate(V) if c not in SPECIAL]
SP = [i for i, c in enumerate(V) if c in SPECIAL]
CI = {i: k for k, i in enumerate(CH)}
NCH = len(CH)
FULL = {ID[c] for c in "。？！\n~"}

PY = load_table()
_r18_names = sorted({PY[V[i]]["r18"] for i in CH})
R18 = torch.tensor([_r18_names.index(PY[V[i]]["r18"]) for i in CH])
R_OFF = (R18[:, None] == R18[None]).double() * (1.0 - torch.eye(NCH, dtype=F64))


# ======================================================================================
# Helpers
# ======================================================================================
def hdr(title):
    print("\n" + "=" * 96 + f"\n{title}\n" + "=" * 96)


def show(s):
    return "".join({"\n": "⏎", " ": "␣"}.get(c, c) for c in s)


def blocked(msg):
    print(f"\nBLOCKED: {msg}")
    sys.exit(1)


def file_sha():
    with open(os.path.join(WDIR, "model.safetensors"), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def edited(edit=None):
    """Build a fresh Daughter from a cloned W dict; BASE_W is never mutated."""
    W2 = {k: v.clone() for k, v in BASE_W.items()}
    if edit is not None:
        edit(W2)
    return Daughter(W2, {"config": CFG, "vocab": V})


def zero_rows(rows):
    def edit(W2):
        W2["descriptors"][rows] = 0.0
    return edit


def rms_norm(x):
    return x / (x.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()


def write_batch(mod, seeds, temp=TEMP, n=LEN):
    """Batched equivalent of Daughter.generate('~', n, temp, seed) for n < 128.
    Returns ids [B, n+1], entropy H [B, n] (bits, temp 1), copy budget C [B, n]."""
    W_ = mod.W
    B = len(seeds)
    WT = {k: v.T.contiguous() for k, v in W_.items()}
    gens = [torch.Generator().manual_seed(s) for s in seeds]
    ids = torch.zeros(B, n + 1, dtype=torch.long)
    H = torch.zeros(B, n, dtype=F64)
    C = torch.zeros(B, n, dtype=F64)
    heads = [f"layers.{l}.heads.{h}" for l in range(2) for h in range(2)]
    KEY = {k: torch.zeros(B, n, 2 * HALF, dtype=F64) for k in heads + ["pointer"]}
    VAL = {k: torch.zeros(B, n, 2 * HALF, dtype=F64) for k in heads}
    prev = {k: torch.zeros(B, HALF, dtype=F64) for k in KEY}

    def score(h, name, i, t):
        k = h @ WT[name + ".k"]
        KEY[name][:, t, :HALF] = prev[name]
        KEY[name][:, t, HALF:] = k[:, HALF:]
        prev[name] = k[:, :HALF]
        q = h @ WT[name + ".q"]
        return (KEY[name][:, :t + 1] @ q[:, :, None])[:, :, 0] / ROOT + W_[f"position.{i}"][t, :t + 1]

    for t in range(n):
        x = mod.embed[ids[:, t]]
        for l in range(2):
            h, add = rms_norm(x), 0
            for i in range(2):
                nm = f"layers.{l}.heads.{i}"
                a = score(h, nm, i, t).softmax(-1)
                VAL[nm][:, t] = h @ WT[nm + ".v"]
                add = add + (a[:, None] @ VAL[nm][:, :t + 1])[:, 0] @ WT[nm + ".o"]
            x = x + add
            x = x + (rms_norm(x) @ WT[f"layers.{l}.first"]).relu() @ WT[f"layers.{l}.second"]
        x = rms_norm(x)
        logits = x @ mod.unembed.T + W_["bias"][t]
        both = torch.cat([logits, score(x, "pointer", 2, t)], -1).softmax(-1)
        p = both[:, :384].scatter_add(1, ids[:, :t + 1], both[:, 384:])
        C[:, t] = both[:, 384:].sum(-1)
        H[:, t] = torch.special.entr(p).sum(-1) / LN2
        lp = p.log()
        lp[:, STAR] = -torch.inf
        q = (lp / temp).softmax(-1)
        for b in range(B):
            ids[b, t + 1] = torch.multinomial(q[b], 1, generator=gens[b])
    return ids, H, C


def write_many(mod, seeds, temp=TEMP, n=LEN, batch=100):
    parts = [write_batch(mod, seeds[i:i + batch], temp, n) for i in range(0, len(seeds), batch)]
    ids, H, C = (torch.cat([p[j] for p in parts]) for j in range(3))
    return dict(ids=ids, en=H.mean(1), cb=C.mean(1))


def forward_all(mod, ids_in, batch=100):
    """Batched forward returning log_probs [N, T, 384] and copy [N, T, T]."""
    lps, copies = [], []
    for b in ids_in.split(batch):
        cache = {}
        lp = mod.forward(b, cache)
        lps.append(lp)
        copies.append(cache["copy"])
    return torch.cat(lps, 0), torch.cat(copies, 0)


def token_lp(mod, ids, batch=100):
    """Log-prob of ids[:, 1:] given ids[:, :-1], shape [N, T]."""
    out = []
    for b in ids.split(batch):
        lp = mod.forward(b[:, :-1])
        out.append(lp.gather(2, b[:, 1:, None])[..., 0])
    return torch.cat(out, 0)


# ======================================================================================
# Sound-sheet recovery (D15 / D48 exact)
# ======================================================================================
def recover_sound_sheet():
    SND = BASE_W["descriptors"][96:128]
    A = torch.cat([2.0 * SND.T, torch.ones(384, 1, dtype=F64)], 1)
    y = -(SND ** 2).sum(0)
    rho = torch.linalg.lstsq(A, y[:, None], driver="gelsd").solution[:32, 0]
    B = SND + rho[:, None]
    z = B[:, CH] / (-B[31, CH] * 377.0)
    F_ = z + z.sum(1, keepdim=True)
    F_[31] = 0.0
    sheet = torch.zeros(32, 384, dtype=F64)
    sheet[:, CH] = (F_ * 100.0).round() / 100.0
    sheet[31, SP] = 1.0
    mu = (sheet[:, CH].sum(1, keepdim=True) + sheet[:, [0]]) / 377.0
    c = sheet - mu
    c = 0.5 * c / c.norm(dim=0)
    rebuilt = c - c.mean(1, keepdim=True)
    recon_err = float((rebuilt - SND).abs().max())

    # Cross-check against D15/sheet.tsv
    tsv_sheet = torch.zeros(32, 384, dtype=F64)
    with open(os.path.join(D15_DIR, "sheet.tsv"), encoding="utf8") as f:
        for ln in f:
            if ln.startswith("#") or not ln.strip():
                continue
            parts = ln.rstrip("\n").split("\t")
            ch = "\n" if parts[0] == "⏎" else (" " if parts[0] == "␣" else parts[0])
            cid = ID[ch]
            if len(parts) >= 4 and parts[3].strip():
                for tok in parts[3].split():
                    r, val = tok.split(":")
                    tsv_sheet[int(r) - 96, cid] = float(val)
    tsv_diff = float((sheet - tsv_sheet).abs().max())

    # Build primary rhyme class: 96..114 for unique 1.00 row, 115 for er (4 chars), -1 for signs
    rhyme_cls = torch.full((384,), -1, dtype=torch.long)
    er_chars = []
    n_unique = 0
    for cid in CH:
        ones = (sheet[:19, cid] == 1.0).nonzero().flatten().tolist()
        if len(ones) == 1:
            rhyme_cls[cid] = 96 + ones[0]
            n_unique += 1
        elif len(ones) == 0:
            rhyme_cls[cid] = 115  # er class
            er_chars.append(V[cid])
        else:
            blocked(f"char {V[cid]} has multiple 1.0 rhyme rows: {ones}")

    is_ch = torch.zeros(384, dtype=torch.bool)
    is_ch[CH] = True
    is_sp = torch.zeros(384, dtype=torch.bool)
    is_sp[SP] = True
    same_rhyme = (rhyme_cls[:, None] >= 0) & (rhyme_cls[:, None] == rhyme_cls[None, :])
    pos_r = sheet[:19] > 0
    broad_rhyme = (pos_r.T.double() @ pos_r.double()) > 0
    broad_rhyme = broad_rhyme & is_ch[:, None] & is_ch[None, :]

    def cos_mat(M):
        # M is [D, 384]
        nrm = M.norm(dim=0, keepdim=True).clamp_min(1e-12)
        U = M / nrm
        return U.T @ U

    cos_all = cos_mat(SND)
    cos_rhyme = cos_mat(SND[:19])
    cos_ot = cos_mat(SND[19:30])  # rows 115..125 (onset + tone)
    return dict(
        sheet=sheet, recon_err=recon_err, tsv_diff=tsv_diff,
        rhyme_cls=rhyme_cls, er_chars=er_chars, n_unique=n_unique,
        is_ch=is_ch, is_sp=is_sp, same_rhyme=same_rhyme, broad_rhyme=broad_rhyme,
        cos_all=cos_all, cos_rhyme=cos_rhyme, cos_ot=cos_ot,
    )


# ======================================================================================
# Bootstrap & Poem Statistics (D01 / D06 / D15 / D28 exact)
# ======================================================================================
def boot_weights(n, reps=BOOT, salt=0):
    g = torch.Generator().manual_seed(BOOT_SEED + salt)
    idx = torch.randint(0, n, (reps, n), generator=g)
    w = torch.zeros(reps, n, dtype=F64)
    w.scatter_add_(1, idx, torch.ones(reps, n, dtype=F64))
    return w


def ci95_samples(vals):
    lo, hi = torch.quantile(vals, torch.tensor([0.025, 0.975], dtype=F64))
    return float(lo), float(hi)


def stanza_lines(row):
    out, st, cur = [], [], []
    for c in row:
        if c in FULL:
            if cur:
                st.append(cur)
            cur = []
            if c == TILDE:
                if st:
                    out.append(st)
                st = []
        elif c in CI:
            cur.append(CI[c])
    if st:
        out.append(st)
    return out


def summarize_poems(c):
    ids = c["ids"]
    n = len(ids)
    s = dict(n=n, en=c["en"], cb=c["cb"], ids=ids)
    s["A"] = torch.zeros(n, 384, dtype=F64).scatter_add_(1, ids[:, 1:], torch.ones(n, LEN, dtype=F64))
    s["mk"] = s["A"][:, TILDE].clone()
    code = (ids[:, :-1] * 384 + ids[:, 1:]).sort(1).values
    s["db"] = (1 + (code[:, 1:] != code[:, :-1]).sum(1)).double() / LEN
    s["dc"] = (s["A"] > 0).sum(1).double()
    li, lj, pk, pa, pb = [], [], [], [], []
    cols = ("sl", "sc", "nl", "lc", "na", "ns", "eq")
    per = {k: [0] * n for k in cols}
    for k, row in enumerate(ids.tolist()):
        run = 0
        for ch in row[1:]:
            if ch == TILDE:
                if run:
                    per["sl"][k] += run
                    per["sc"][k] += 1
                run = 0
            else:
                run += 1
        seen = set()
        for st in stanza_lines(row):
            for j, ln in enumerate(st):
                li.append(k)
                lj.append(ln[-1])
                per["nl"][k] += 1
                per["lc"][k] += len(ln)
                if j:
                    a, b = st[j - 1][-1], ln[-1]
                    per["na"][k] += 1
                    per["eq"][k] += len(st[j - 1]) == len(ln)
                    if a == b:
                        per["ns"][k] += 1
                    elif frozenset((a, b)) not in seen:
                        seen.add(frozenset((a, b)))
                        pk.append(k)
                        pa.append(a)
                        pb.append(b)
    for k in cols:
        s[k] = torch.tensor(per[k], dtype=F64)
    one = torch.ones(len(li), dtype=F64)
    s["L"] = torch.zeros(n, NCH, dtype=F64).index_put_((torch.tensor(li), torch.tensor(lj)), one, accumulate=True)
    pk, pa, pb = torch.tensor(pk), torch.tensor(pa), torch.tensor(pb)
    one = torch.ones(len(pk), dtype=F64)
    s["PA"] = torch.zeros(n, NCH, dtype=F64).index_put_((pk, pa), one, accumulate=True)
    s["PB"] = torch.zeros(n, NCH, dtype=F64).index_put_((pk, pb), one, accumulate=True)
    s["np"] = torch.zeros(n, dtype=F64).index_add_(0, pk, one)
    s["rr"] = torch.zeros(n, dtype=F64).index_add_(0, pk, R_OFF[pa, pb])
    return s


def influence(A, B):
    ta, tb = A.sum(1), B.sum(1)
    pa, pb = A.sum(0) / ta.sum(), B.sum(0) / tb.sum()
    psi = (A - ta[:, None] * pa) / ta.mean() - (B - tb[:, None] * pb) / tb.mean() + (pa - pb)
    mid = (A.sum(0) + B.sum(0) + 1.0) / (ta.sum() + tb.sum() + A.shape[1])
    return psi / mid.sqrt()


def kl_above(psi, w=None):
    n = len(psi)
    sq = psi.pow(2).sum(1)
    if w is None:
        w = torch.ones(1, n, dtype=F64)
    s, w2 = w @ psi, w.pow(2)
    return 0.5 * (s.pow(2).sum(1) - w2 @ sq) / (w.sum(1).pow(2) - w2.sum(1))


def kl_plain(ca, cb):
    pa, pb = ca + 0.5, cb + 0.5
    pa, pb = pa / pa.sum(-1, keepdim=True), pb / pb.sum(-1, keepdim=True)
    return (pa * (pa / pb).log()).sum(-1)


def swap_kl(A, B, salt):
    T_tot = (A + B).sum(0)
    Dm = A - B
    g = torch.Generator().manual_seed(BOOT_SEED + salt)
    S = (torch.randint(0, 2, (SWAPS, len(A)), generator=g).double() * 2.0 - 1.0) @ Dm
    return kl_plain((T_tot + S) / 2.0, (T_tot - S) / 2.0)


def rhyme_rate(s):
    ca, cb = s["PA"].sum(0), s["PB"].sum(0)
    r = float(s["rr"].sum() / s["np"].sum())
    e0 = float(ca @ R_OFF @ cb / (ca.sum() * cb.sum() - ca @ cb))
    return r, e0


def rhyme_excess_boot(s, w):
    ca, cb = w @ s["PA"], w @ s["PB"]
    ex = ((ca @ R_OFF) * cb).sum(1) / (ca.sum(1) * cb.sum(1) - (ca * cb).sum(1))
    return (w @ s["rr"]) / (w @ s["np"]) - ex


# ======================================================================================
# Natural verse loader (exact D12 parser)
# ======================================================================================
def load_natural():
    texts, name = {}, None
    with open(os.path.join(D12_DIR, "natural.txt"), encoding="utf8") as f:
        for line in f.read().splitlines():
            if line.startswith("#") or not line.strip():
                continue
            if line.startswith("== "):
                name = line[3:].split(" |")[0]
                texts[name] = []
            else:
                texts[name].append(line)
    out = []
    for nm, lines in texts.items():
        s = "~" + "\n".join(lines)
        ids = stock_disk.encode(s)
        if len(ids) > CFG["period"]:
            blocked(f"natural passage {nm} exceeds period {CFG['period']}: {len(ids)}")
        out.append((nm, s, torch.tensor(ids, dtype=torch.long)))
    return out


def eval_natural_lp(mod, natural):
    """Per-passage (sum_lp_all, n_all, sum_lp_invoc, n_invoc) and total lists."""
    per = []
    for nm, s, ids in natural:
        lp = mod.forward(ids[:-1][None])[0]
        tgt = ids[1:]
        tok_lp = lp[torch.arange(len(tgt)), tgt]
        invoc = tgt != STAR
        per.append((
            nm,
            float(tok_lp.sum()), int(len(tgt)),
            float(tok_lp[invoc].sum()), int(invoc.sum()),
            tok_lp, invoc,
        ))
    return per


# ======================================================================================
# Pointer induction & sound-neighbor analysis (precomputed sequence structure)
# ======================================================================================
def build_seq_struct(ids_in, SH, t_start=T_PRIM):
    """Precompute exact induction and sound-neighbor masks for a batch of sequences [N, T].
    Query positions evaluated: t in [t_start, T-1]."""
    N, T = ids_in.shape
    M_T = T - t_start
    tril_full = torch.ones(T, T, dtype=torch.bool).tril()
    tril = tril_full[t_start:T, :T]  # [M_T, T]

    # Exact induction match: j >= 1 and ids[b, j-1] == ids[b, t] and j <= t
    q_ids = ids_in[:, t_start:T]  # [N, M_T]
    prev_ids = torch.full_like(ids_in, -1)
    prev_ids[:, 1:] = ids_in[:, :-1]  # prev_ids[b, j] = ids[b, j-1] for j >= 1

    M_exact = (prev_ids[:, None, :] == q_ids[:, :, None]) & tril[None, :, :]
    M_exact[:, :, 0] = False
    ind_mask = M_exact.any(-1)  # [N, M_T]

    # Most recent exact target position j_last = max(J_exact)
    j_idx = torch.arange(T)[None, None, :].expand(N, M_T, T)
    j_last = torch.where(M_exact, j_idx, -1).amax(-1)  # [N, M_T], -1 if not induction
    c_target = ids_in.gather(1, j_last.clamp_min(0))  # [N, M_T]

    is_ch = SH["is_ch"]
    is_sp = SH["is_sp"]
    same_rhyme = SH["same_rhyme"]
    broad_rhyme = SH["broad_rhyme"]

    cand_ch = is_ch[ids_in][:, None, :].expand(N, M_T, T)
    cand_sp = is_sp[ids_in][:, None, :].expand(N, M_T, T)
    tgt_ch = is_ch[c_target][:, :, None]
    tgt_sp = is_sp[c_target][:, :, None]
    same_char_as_tgt = (ids_in[:, None, :] == c_target[:, :, None])

    non_exact = (~M_exact) & tril[None, :, :]
    cand_tgt_rhyme = same_rhyme[c_target[:, :, None], ids_in[:, None, :]]
    cand_tgt_broad = broad_rhyme[c_target[:, :, None], ids_in[:, None, :]]

    # Target-side disjoint partition of non-exact CH-to-CH distinct-char candidates
    tgt_sub_pool = non_exact & tgt_ch & cand_ch & (~same_char_as_tgt)
    M_tgt_rhyme = tgt_sub_pool & cand_tgt_rhyme
    M_tgt_other = tgt_sub_pool & (~cand_tgt_rhyme)
    M_tgt_broad = tgt_sub_pool & cand_tgt_broad

    n_tgt_r = M_tgt_rhyme.sum(-1).double()
    n_tgt_o = M_tgt_other.sum(-1).double()
    n_tgt_b = M_tgt_broad.sum(-1).double()
    n_tgt_tot = n_tgt_r + n_tgt_o
    chance_tgt = n_tgt_r / n_tgt_tot.clamp_min(1.0)
    chance_tgt_broad = n_tgt_b / n_tgt_tot.clamp_min(1.0)
    elig_d2 = ind_mask & (n_tgt_r >= 1) & (n_tgt_o >= 1)

    # Target-side anyT: matches ANY exact target character in T_exact (distinct char, CH)
    # Build T_exact indicator [N, M_T, 384]
    exact_char_in_T = torch.zeros(N, M_T, 384, dtype=torch.bool)
    # Scatter True for each j where M_exact is True
    b_nz, t_nz, j_nz = M_exact.nonzero(as_tuple=True)
    exact_char_in_T[b_nz, t_nz, ids_in[b_nz, j_nz]] = True
    # Any exact target is CH, and which rhyme rows appear among T_exact
    T_exact_ch = exact_char_in_T & is_ch[None, None, :]
    any_T_ch = T_exact_ch.any(-1)  # [N, M_T]
    # For each cand char c, does c share primary rhyme with ANY char in T_exact?
    # (T_exact_ch.double() @ same_rhyme.double()) > 0 -> [N, M_T, 384]
    rhyme_of_anyT = (T_exact_ch.double() @ same_rhyme.double()) > 0
    cand_in_T = exact_char_in_T.gather(2, ids_in[:, None, :].expand(N, M_T, T))
    cand_rhyme_anyT = rhyme_of_anyT.gather(2, ids_in[:, None, :].expand(N, M_T, T))
    anyT_pool = non_exact & any_T_ch[:, :, None] & cand_ch & (~cand_in_T)
    M_anyT_rhyme = anyT_pool & cand_rhyme_anyT
    M_anyT_other = anyT_pool & (~cand_rhyme_anyT)
    n_anyT_r = M_anyT_rhyme.sum(-1).double()
    n_anyT_tot = n_anyT_r + M_anyT_other.sum(-1).double()
    chance_anyT = n_anyT_r / n_anyT_tot.clamp_min(1.0)

    # Continuous cosine expected chance on tgt_sub_pool
    cos_all_m = SH["cos_all"][c_target[:, :, None], ids_in[:, None, :]]
    cos_rhy_m = SH["cos_rhyme"][c_target[:, :, None], ids_in[:, None, :]]
    cos_ot_m = SH["cos_ot"][c_target[:, :, None], ids_in[:, None, :]]
    ch_cos_all = torch.where(tgt_sub_pool, cos_all_m, 0.0).sum(-1) / n_tgt_tot.clamp_min(1.0)
    ch_cos_rhy = torch.where(tgt_sub_pool, cos_rhy_m, 0.0).sum(-1) / n_tgt_tot.clamp_min(1.0)
    ch_cos_ot = torch.where(tgt_sub_pool, cos_ot_m, 0.0).sum(-1) / n_tgt_tot.clamp_min(1.0)

    # Cue-side (predecessor) masks: j >= 1, not exact, ids[t] in CH, ids[j-1] in CH
    q_ch = is_ch[q_ids][:, :, None]
    prev_valid = prev_ids >= 0
    prev_safe = prev_ids.clamp_min(0)
    prev_ch = (is_ch[prev_safe] & prev_valid)[:, None, :].expand(N, M_T, T)
    cand_cue_rhyme = same_rhyme[q_ids[:, :, None], prev_safe[:, None, :]] & prev_valid[:, None, :]
    cue_pool = non_exact & q_ch & prev_ch
    M_cue_rhyme = cue_pool & cand_cue_rhyme
    M_cue_other = cue_pool & (~cand_cue_rhyme)
    n_cue_r = M_cue_rhyme.sum(-1).double()
    n_cue_o = M_cue_other.sum(-1).double()
    n_cue_tot = n_cue_r + n_cue_o
    chance_cue = n_cue_r / n_cue_tot.clamp_min(1.0)
    elig_d3 = ind_mask & (n_cue_r >= 1) & (n_cue_o >= 1)

    return dict(
        N=N, T=T, t_start=t_start, M_T=M_T, ids_in=ids_in, tril=tril,
        q_ids=q_ids, q_ch=q_ch[:, :, 0],
        M_exact=M_exact, non_exact=non_exact, ind_mask=ind_mask,
        j_last=j_last, c_target=c_target,
        same_char_as_tgt=same_char_as_tgt, tgt_ch=tgt_ch[:, :, 0], tgt_sp=tgt_sp[:, :, 0],
        cand_ch=cand_ch, cand_sp=cand_sp,
        M_tgt_rhyme=M_tgt_rhyme, M_tgt_other=M_tgt_other, M_tgt_broad=M_tgt_broad,
        n_tgt_r=n_tgt_r, n_tgt_o=n_tgt_o, chance_tgt=chance_tgt, chance_tgt_broad=chance_tgt_broad,
        elig_d2=elig_d2,
        M_anyT_rhyme=M_anyT_rhyme, M_anyT_other=M_anyT_other, chance_anyT=chance_anyT,
        cos_all_m=cos_all_m, cos_rhy_m=cos_rhy_m, cos_ot_m=cos_ot_m,
        ch_cos_all=ch_cos_all, ch_cos_rhy=ch_cos_rhy, ch_cos_ot=ch_cos_ot,
        M_cue_rhyme=M_cue_rhyme, M_cue_other=M_cue_other,
        n_cue_r=n_cue_r, n_cue_o=n_cue_o, chance_cue=chance_cue, elig_d3=elig_d3,
    )


def eval_pointer_struct(copies, S, P2, use_content_only=False):
    """Evaluate pointer metrics from copies [N, T, T] on precomputed structure S."""
    t0, T = S["t_start"], S["T"]
    C = copies[:, t0:T, :T]  # [N, M_T, T]
    tril = S["tril"]  # [M_T, T]
    P_sub = P2[t0:T, :T]  # [M_T, T]

    # Safety check: all causal entries strictly positive in float64
    if float(C[:, tril].min()) <= 0.0:
        blocked("zero copy probability in causal triangle")

    # Centered content score (cancels per-query -logZ identically to machine precision)
    raw_content = torch.where(tril[None], C.clamp_min(1e-300).log() - P_sub[None], 0.0)
    n_valid = tril.sum(-1).double()[None, :, None]
    content = torch.where(tril[None], raw_content - raw_content.sum(-1, keepdim=True) / n_valid, 0.0)
    if use_content_only:
        scores = torch.where(tril[None], content, -1e30)
        C_use = scores.softmax(-1)
        j_star = scores.argmax(-1)
    else:
        C_use = C
        j_star = torch.where(tril[None], C, -1.0).argmax(-1)

    ind = S["ind_mask"]  # [N, M_T]
    hit = S["M_exact"].gather(-1, j_star[..., None])[..., 0]
    err = ind & (~hit)

    # C1 exact-match & copy mass & content advantage
    n_ind_p = ind.sum(1).double()
    n_hit_p = (ind & hit).sum(1).double()
    n_err_p = err.sum(1).double()

    q_ch = S["q_ch"]
    n_ind_ch_p = (ind & q_ch).sum(1).double()
    n_hit_ch_p = (ind & q_ch & hit).sum(1).double()
    n_ind_sp_p = (ind & (~q_ch)).sum(1).double()
    n_hit_sp_p = (ind & (~q_ch) & hit).sum(1).double()

    B_step = C.sum(-1)  # copy budget per step [N, M_T]
    mass_ex = (C_use * S["M_exact"]).sum(-1) / C_use.sum(-1)
    sum_mass_ex_p = torch.where(ind, mass_ex, 0.0).sum(1)

    n_ex_pos = S["M_exact"].sum(-1).double()
    n_non_pos = S["non_exact"].sum(-1).double()
    elig_cadv = ind & (n_non_pos >= 1)
    c_ex = torch.where(S["M_exact"], content, 0.0).sum(-1) / n_ex_pos.clamp_min(1.0)
    c_non = torch.where(S["non_exact"], content, 0.0).sum(-1) / n_non_pos.clamp_min(1.0)
    c_adv = c_ex - c_non
    sum_cadv_p = torch.where(elig_cadv, c_adv, 0.0).sum(1)
    n_cadv_p = elig_cadv.sum(1).double()

    # D1 Target-side sound-neighbor copy errors
    is_tr = S["M_tgt_rhyme"].gather(-1, j_star[..., None])[..., 0]
    is_to = S["M_tgt_other"].gather(-1, j_star[..., None])[..., 0]
    is_tb = S["M_tgt_broad"].gather(-1, j_star[..., None])[..., 0]
    err_ch_sub = err & (is_tr | is_to)

    d1_den_p = err_ch_sub.sum(1).double()
    d1_num_p = (err_ch_sub & is_tr).sum(1).double()
    d1_ch_p = torch.where(err_ch_sub, S["chance_tgt"], 0.0).sum(1)
    d1_broad_num_p = (err_ch_sub & is_tb).sum(1).double()
    d1_broad_ch_p = torch.where(err_ch_sub, S["chance_tgt_broad"], 0.0).sum(1)

    # Full 5-way decomposition of ALL induction errors
    same_ch = S["same_char_as_tgt"].gather(-1, j_star[..., None])[..., 0]
    pick_ch = S["cand_ch"].gather(-1, j_star[..., None])[..., 0]
    pick_sp = S["cand_sp"].gather(-1, j_star[..., None])[..., 0]
    b1_same = err & same_ch
    b2_rhyme = err & is_tr
    b3_other = err & is_to
    b4_sign = err & (~same_ch) & S["tgt_sp"] & pick_sp
    b5_cross = err & (~same_ch) & (S["tgt_ch"] != pick_ch)
    if int((b1_same | b2_rhyme | b3_other | b4_sign | b5_cross).sum()) != int(err.sum()):
        blocked("5-way error decomposition does not cover all induction errors")
    if int(b1_same.sum() + b2_rhyme.sum() + b3_other.sum() + b4_sign.sum() + b5_cross.sum()) != int(err.sum()):
        blocked("5-way error decomposition overlaps")

    # anyT variant
    is_ar = S["M_anyT_rhyme"].gather(-1, j_star[..., None])[..., 0]
    is_ao = S["M_anyT_other"].gather(-1, j_star[..., None])[..., 0]
    err_anyT = err & (is_ar | is_ao)
    anyT_den_p = err_anyT.sum(1).double()
    anyT_num_p = (err_anyT & is_ar).sum(1).double()
    anyT_ch_p = torch.where(err_anyT, S["chance_anyT"], 0.0).sum(1)

    # Continuous cosine on err_ch_sub
    ca_obs = S["cos_all_m"].gather(-1, j_star[..., None])[..., 0]
    cr_obs = S["cos_rhy_m"].gather(-1, j_star[..., None])[..., 0]
    co_obs = S["cos_ot_m"].gather(-1, j_star[..., None])[..., 0]
    cos_all_obs_p = torch.where(err_ch_sub, ca_obs, 0.0).sum(1)
    cos_all_ch_p = torch.where(err_ch_sub, S["ch_cos_all"], 0.0).sum(1)
    cos_rhy_obs_p = torch.where(err_ch_sub, cr_obs, 0.0).sum(1)
    cos_rhy_ch_p = torch.where(err_ch_sub, S["ch_cos_rhy"], 0.0).sum(1)
    cos_ot_obs_p = torch.where(err_ch_sub, co_obs, 0.0).sum(1)
    cos_ot_ch_p = torch.where(err_ch_sub, S["ch_cos_ot"], 0.0).sum(1)

    # D2 Selection-free soft copy mass & content advantage (target-side)
    ed2 = S["elig_d2"]
    m_tr = (C_use * S["M_tgt_rhyme"]).sum(-1)
    m_to = (C_use * S["M_tgt_other"]).sum(-1)
    soft_share = m_tr / (m_tr + m_to).clamp_min(1e-300)
    soft_ex = soft_share - S["chance_tgt"]
    c_tr = torch.where(S["M_tgt_rhyme"], content, 0.0).sum(-1) / S["n_tgt_r"].clamp_min(1.0)
    c_to = torch.where(S["M_tgt_other"], content, 0.0).sum(-1) / S["n_tgt_o"].clamp_min(1.0)
    d2_cadv = c_tr - c_to
    d2_n_p = ed2.sum(1).double()
    d2_share_p = torch.where(ed2, soft_share, 0.0).sum(1)
    d2_ch_p = torch.where(ed2, S["chance_tgt"], 0.0).sum(1)
    d2_ex_p = torch.where(ed2, soft_ex, 0.0).sum(1)
    d2_cadv_p = torch.where(ed2, d2_cadv, 0.0).sum(1)

    # D3 Cue-side (predecessor) sound-neighbor argmax + selection-free
    is_cr = S["M_cue_rhyme"].gather(-1, j_star[..., None])[..., 0]
    is_co = S["M_cue_other"].gather(-1, j_star[..., None])[..., 0]
    err_cue = err & (is_cr | is_co)
    d3_den_p = err_cue.sum(1).double()
    d3_num_p = (err_cue & is_cr).sum(1).double()
    d3_ch_p = torch.where(err_cue, S["chance_cue"], 0.0).sum(1)

    ed3 = S["elig_d3"]
    m_cr = (C_use * S["M_cue_rhyme"]).sum(-1)
    m_co = (C_use * S["M_cue_other"]).sum(-1)
    cue_soft_share = m_cr / (m_cr + m_co).clamp_min(1e-300)
    cue_soft_ex = cue_soft_share - S["chance_cue"]
    c_cr = torch.where(S["M_cue_rhyme"], content, 0.0).sum(-1) / S["n_cue_r"].clamp_min(1.0)
    c_co = torch.where(S["M_cue_other"], content, 0.0).sum(-1) / S["n_cue_o"].clamp_min(1.0)
    d3_cadv = c_cr - c_co
    d3s_n_p = ed3.sum(1).double()
    d3s_share_p = torch.where(ed3, cue_soft_share, 0.0).sum(1)
    d3s_ch_p = torch.where(ed3, S["chance_cue"], 0.0).sum(1)
    d3s_ex_p = torch.where(ed3, cue_soft_ex, 0.0).sum(1)
    d3s_cadv_p = torch.where(ed3, d3_cadv, 0.0).sum(1)

    return dict(
        j_star=j_star, ind=ind, hit=hit, err=err, err_ch_sub=err_ch_sub, is_tr=is_tr,
        content=content, B_ind=float(B_step[ind].mean()), B_non=float(B_step[~ind].mean()),
        n_ind_p=n_ind_p, n_hit_p=n_hit_p, n_err_p=n_err_p,
        n_ind_ch_p=n_ind_ch_p, n_hit_ch_p=n_hit_ch_p,
        n_ind_sp_p=n_ind_sp_p, n_hit_sp_p=n_hit_sp_p,
        sum_mass_ex_p=sum_mass_ex_p, sum_cadv_p=sum_cadv_p, n_cadv_p=n_cadv_p,
        d1_den_p=d1_den_p, d1_num_p=d1_num_p, d1_ch_p=d1_ch_p,
        d1_broad_num_p=d1_broad_num_p, d1_broad_ch_p=d1_broad_ch_p,
        decomp=(int(b1_same.sum()), int(b2_rhyme.sum()), int(b3_other.sum()),
                int(b4_sign.sum()), int(b5_cross.sum())),
        anyT_den_p=anyT_den_p, anyT_num_p=anyT_num_p, anyT_ch_p=anyT_ch_p,
        cos_all_obs_p=cos_all_obs_p, cos_all_ch_p=cos_all_ch_p,
        cos_rhy_obs_p=cos_rhy_obs_p, cos_rhy_ch_p=cos_rhy_ch_p,
        cos_ot_obs_p=cos_ot_obs_p, cos_ot_ch_p=cos_ot_ch_p,
        d2_n_p=d2_n_p, d2_share_p=d2_share_p, d2_ch_p=d2_ch_p,
        d2_ex_p=d2_ex_p, d2_cadv_p=d2_cadv_p,
        d3_den_p=d3_den_p, d3_num_p=d3_num_p, d3_ch_p=d3_ch_p,
        d3s_n_p=d3s_n_p, d3s_share_p=d3s_share_p, d3s_ch_p=d3s_ch_p,
        d3s_ex_p=d3s_ex_p, d3s_cadv_p=d3s_cadv_p,
    )


def ratio_val(num_p, den_p):
    d = float(den_p.sum())
    return float(num_p.sum()) / d if d > 0 else float("nan")


def ratio_ci(num_p, den_p, w):
    return ci95_samples((w @ num_p) / (w @ den_p))


def diff_ratio_ci(num_b, den_b, num_a, den_a, w):
    return ci95_samples((w @ num_b) / (w @ den_b) - (w @ num_a) / (w @ den_a))


def eval_natural_pointer(mod, natural, SH, P2):
    """Evaluate pointer induction & sound-neighbor metrics on natural.txt (all t >= 1)."""
    tot = dict(n_steps=0, n_ind=0, n_hit=0, n_err=0,
               d1_den=0, d1_num=0, d1_ch=0.0,
               d2_n=0, d2_ex=0.0, d2_cadv=0.0,
               d3_den=0, d3_num=0, d3_ch=0.0,
               d3s_n=0, d3s_ex=0.0, d3s_cadv=0.0,
               decomp=[0, 0, 0, 0, 0])
    for nm, s, ids in natural:
        ids_in = ids[:-1][None]  # [1, L]
        if ids_in.shape[1] < 2:
            continue
        cache = {}
        mod.forward(ids_in, cache)
        S = build_seq_struct(ids_in, SH, t_start=1)
        R = eval_pointer_struct(cache["copy"], S, P2)
        tot["n_steps"] += ids_in.shape[1] - 1
        tot["n_ind"] += int(R["n_ind_p"].sum())
        tot["n_hit"] += int(R["n_hit_p"].sum())
        tot["n_err"] += int(R["n_err_p"].sum())
        tot["d1_den"] += int(R["d1_den_p"].sum())
        tot["d1_num"] += int(R["d1_num_p"].sum())
        tot["d1_ch"] += float(R["d1_ch_p"].sum())
        tot["d2_n"] += int(R["d2_n_p"].sum())
        tot["d2_ex"] += float(R["d2_ex_p"].sum())
        tot["d2_cadv"] += float(R["d2_cadv_p"].sum())
        tot["d3_den"] += int(R["d3_den_p"].sum())
        tot["d3_num"] += int(R["d3_num_p"].sum())
        tot["d3_ch"] += float(R["d3_ch_p"].sum())
        tot["d3s_n"] += int(R["d3s_n_p"].sum())
        tot["d3s_ex"] += float(R["d3s_ex_p"].sum())
        tot["d3s_cadv"] += float(R["d3s_cadv_p"].sum())
        for k in range(5):
            tot["decomp"][k] += R["decomp"][k]
    return tot


# ======================================================================================
# Main
# ======================================================================================
def main():
    hdr("GATES — D50: Is the sound sheet load-bearing? (run 20261225-neon1-D50)")
    sha_pre = file_sha()
    if sha_pre != EXPECTED_SHA:
        blocked(f"weights sha256 mismatch: {sha_pre}")
    if torch.get_num_threads() != 1:
        blocked(f"expected 1 torch thread, got {torch.get_num_threads()}")
    print(f"1. weights sha256 {sha_pre[:12]}...{sha_pre[-5:]} OK; torch threads {torch.get_num_threads()}; dtype {F64}")

    stock = edited()
    stripped = edited(zero_rows(SHEET_SLICE))
    stripped_in = edited()
    stripped_in.embed = stripped.embed.clone()
    stripped_out = edited()
    stripped_out.unembed = stripped.unembed.clone()

    # Gate 2: stock-match check on seeds 1-3 + batched generator check
    disk_gen = [stock_disk.generate("~", LEN, temperature=TEMP, seed=s) for s in (1, 2, 3)]
    clone_gen = [stock.generate("~", LEN, temperature=TEMP, seed=s) for s in (1, 2, 3)]
    batch_gen = [stock.decode(r) for r in write_batch(stock, [1, 2, 3])[0].tolist()]
    probe5 = list(range(FIRST_SEED, FIRST_SEED + 5))
    batch5 = [stock.decode(r) for r in write_batch(stock, probe5)[0].tolist()]
    ref5 = [stock.generate("~", LEN, temperature=TEMP, seed=s) for s in probe5]
    print("2. stock-match check (seeds 1-3 exact):")
    for s in (1, 2, 3):
        ok_c = clone_gen[s - 1] == disk_gen[s - 1]
        ok_b = batch_gen[s - 1] == disk_gen[s - 1]
        print(f"   seed {s}: clone==disk {ok_c}, batched==disk {ok_b}   {show(disk_gen[s - 1])}")
        if not (ok_c and ok_b):
            blocked(f"stock-match failed on seed {s}")
    ok5 = sum(a == b for a, b in zip(batch5, ref5))
    print(f"   batched == stock.generate() on main probe seeds {probe5[0]}..{probe5[-1]}: {ok5} of 5")
    if ok5 != 5:
        blocked("batched generator differs from stock.generate() on probe seeds")

    # Gate 3: mutation receipt against a fresh load from disk
    fresh_disk = load(threads=1).W
    changed_keys = [k for k in fresh_disk if not torch.equal(fresh_disk[k], stripped.W[k])]
    diff_mask = fresh_disk["descriptors"] != stripped.W["descriptors"]
    changed_rows = diff_mask.any(1).nonzero().flatten().tolist()
    all_zero = bool((stripped.W["descriptors"][96:128, :] == 0.0).all())
    stock_untouched = all(torch.equal(fresh_disk[k], stock.W[k]) for k in fresh_disk)
    str_a = [stripped.decode(r) for r in write_batch(stripped, [1, 2, 3])[0].tolist()]
    str_b = [stripped.decode(r) for r in write_batch(stripped, [1, 2, 3])[0].tolist()]
    str_ref = [stripped.generate("~", LEN, temperature=TEMP, seed=s) for s in (1, 2, 3)]
    str_b5 = [stripped.decode(r) for r in write_batch(stripped, probe5)[0].tolist()]
    str_r5 = [stripped.generate("~", LEN, temperature=TEMP, seed=s) for s in probe5]
    str_ok5 = sum(a == b for a, b in zip(str_b5, str_r5))
    str_same_as_stock = sum(a == b for a, b in zip(str_a, disk_gen))
    print("3. mutation receipt (stripped W vs fresh disk load):")
    print(f"   tensors changed: {changed_keys} (other {len(fresh_disk) - len(changed_keys)} bit-identical)")
    print(f"   descriptor rows changed: {changed_rows[0]}..{changed_rows[-1]} ({len(changed_rows)} rows; exact 96..127: {changed_rows == list(range(96, 128))})")
    print(f"   entries changed: {int(diff_mask.sum()):,} of {diff_mask.numel():,}; rows 96-127 all 0: {all_zero}; stock in memory untouched: {stock_untouched}")
    print(f"   stripped deterministic (seeds 1-3 twice): {str_a == str_b}; batched == stripped.generate() seeds 1-3: {str_a == str_ref}, probe 5: {str_ok5} of 5")
    print(f"   stripped seeds 1-3 identical to stock: {str_same_as_stock} of 3 (mutation is live)")
    if (changed_keys != ["descriptors"] or changed_rows != list(range(96, 128))
            or not all_zero or not stock_untouched or str_a != str_b
            or str_a != str_ref or str_ok5 != 5 or str_same_as_stock == 3):
        blocked("mutation receipt failed")

    # Gate 4: single-pass vs step-by-step copy equivalence (seeds 1-3, both conditions)
    worst_st, worst_sp = 0.0, 0.0
    for nm, mod in (("stock", stock), ("stripped", stripped)):
        w_max = 0.0
        for s in (1, 2, 3):
            ids = mod.encode(mod.generate("~", LEN, temperature=TEMP, seed=s))
            c_full = {}
            mod.forward(torch.tensor([ids[:LEN]]), c_full)
            for t in range(LEN):
                c_step = {}
                mod.forward(torch.tensor([ids[:t + 1]]), c_step)
                d = float((c_step["copy"][0, -1] - c_full["copy"][0, t, :t + 1]).abs().max())
                if d > w_max:
                    w_max = d
        if nm == "stock":
            worst_st = w_max
        else:
            worst_sp = w_max
    print(f"4. single-pass == step-by-step copy matrix (seeds 1-3): stock max diff {worst_st:.2e}, stripped max diff {worst_sp:.2e} (limit 1e-9)")
    if worst_st > 1e-9 or worst_sp > 1e-9:
        blocked("single-pass vs step-by-step copy mismatch")

    # Gate 5: sound-sheet recovery & D15/sheet.tsv verification
    SH = recover_sound_sheet()
    print(f"5. sound-sheet recovery from W['descriptors'][96:128]: recon max err {SH['recon_err']:.2e}, "
          f"vs D15/sheet.tsv max diff {SH['tsv_diff']:.2e}; unique 1.00 rhyme-row chars {SH['n_unique']}, "
          f"er chars {len(SH['er_chars'])} ({''.join(SH['er_chars'])}), signs {len(SP)}")
    if SH["recon_err"] >= 1e-6 or SH["tsv_diff"] >= 1e-9 or SH["n_unique"] != 372 or len(SH["er_chars"]) != 4 or len(SP) != 8:
        blocked("sound-sheet recovery check failed")

    # Gate 6: prior-brief anchors (D01, D06, D09, D15)
    print("6. prior-brief anchors:")
    anc40 = write_many(stock, list(range(1, 41)), batch=40)
    ids40 = anc40["ids"]
    anc_sum = summarize_poems(anc40)
    _, cop24 = forward_all(stock, ids40[:24, :LEN], batch=24)
    budget24 = float(cop24.sum(-1).mean())
    S24 = build_seq_struct(ids40[:24, :LEN], SH, t_start=T_PRIM)
    R24 = eval_pointer_struct(cop24, S24, BASE_W["position.2"])
    n_ind24, n_hit24 = int(R24["n_ind_p"].sum()), int(R24["n_hit_p"].sum())
    rate24 = n_hit24 / n_ind24
    nll40_st = float(-token_lp(stock, ids40, batch=40).mean())
    nll40_sp = float(-token_lp(stripped, ids40, batch=40).mean())
    db20 = float(anc_sum["db"][:20].mean())
    en20 = float(anc_sum["en"][:20].mean())
    anchors = [
        ("D01/D09 copy budget (seeds 1..24)", f"{budget24:.3f}", "0.261"),
        ("D09 induction events & exact-match (seeds 1..24, t=20..79)", f"{n_ind24}, {rate24:.3f}", "1032, 0.808"),
        ("D15 intact NLL (seeds 1..40)", f"{nll40_st:.3f}", "2.384"),
        ("D15 stripped NLL delta (seeds 1..40)", f"{nll40_sp - nll40_st:+.3f}", "+0.039"),
        ("D06 distinct bigrams (seeds 1..20)", f"{db20:.3f}", "0.693"),
        ("D06 entropy bits (seeds 1..20)", f"{en20:.3f}", "4.295"),
    ]
    for lab, got, want in anchors:
        ok = got == want
        print(f"   {'OK  ' if ok else 'FAIL'} {lab}: {got}" + ("" if ok else f" (expected {want})"))
        if not ok:
            blocked(f"anchor mismatch: {lab}")

    # ==================================================================================
    # PART (a) — Generated poems: 400 same-seed poems per condition (seeds 50001..50400)
    # ==================================================================================
    hdr(f"PART (a) — GENERATED POEMS ({N_POEMS} paired seeds {FIRST_SEED}..{FIRST_SEED + N_POEMS - 1}, n={LEN}, temp={TEMP})")
    raw_st = write_many(stock, SEEDS, batch=100)
    raw_sp = write_many(stripped, SEEDS, batch=100)
    X = summarize_poems(raw_st)
    Y = summarize_poems(raw_sp)
    W_BOOT = boot_weights(N_POEMS, BOOT, salt=100)

    eq_poems = (X["ids"] == Y["ids"]).all(1)
    first_div = (X["ids"] != Y["ids"]).double().argmax(1)[~eq_poems]
    print(f"identical poems: {int(eq_poems.sum())} of {N_POEMS}; median first diverging char: {int(first_div.median())}")

    # A1: Distinct bigrams
    db_st = float(X["db"].mean())
    db_sp = float(Y["db"].mean())
    db_d = db_sp - db_st
    db_lo, db_hi = ci95_samples((W_BOOT @ (Y["db"] - X["db"])) / N_POEMS)
    a1_pass = abs(db_d) >= 0.014 and (db_lo > 0 or db_hi < 0)
    print(f"A1 distinct bigrams: stock {db_st:.4f}, stripped {db_sp:.4f}, delta {db_d:+.4f} [95% {db_lo:+.4f}, {db_hi:+.4f}]  bar >=0.014 -> {a1_pass}")

    # A2: Stanza structure
    mk_st, mk_sp = float(X["mk"].mean()), float(Y["mk"].mean())
    mk_d = mk_sp - mk_st
    mk_lo, mk_hi = ci95_samples((W_BOOT @ (Y["mk"] - X["mk"])) / N_POEMS)
    mk_bar = 0.10 * mk_st
    a2_mk_pass = abs(mk_d) >= mk_bar and (mk_lo > 0 or mk_hi < 0)
    print(f"A2 ~ per poem:       stock {mk_st:.3f}, stripped {mk_sp:.3f}, delta {mk_d:+.3f} ({100 * mk_d / mk_st:+.1f}%) [95% {mk_lo:+.3f}, {mk_hi:+.3f}]  bar >=10% ({mk_bar:.3f}) -> {a2_mk_pass}")

    sl_st = float(X["sl"].sum() / X["sc"].sum())
    sl_sp = float(Y["sl"].sum() / Y["sc"].sum())
    sl_d = sl_sp - sl_st
    sl_lo, sl_hi = diff_ratio_ci(Y["sl"], Y["sc"], X["sl"], X["sc"], W_BOOT)
    sl_bar = 0.10 * sl_st
    a2_sl_pass = abs(sl_d) >= sl_bar and (sl_lo > 0 or sl_hi < 0)
    print(f"A2 stanza length:    stock {sl_st:.3f} (n={int(X['sc'].sum())}), stripped {sl_sp:.3f} (n={int(Y['sc'].sum())}), delta {sl_d:+.3f} ({100 * sl_d / sl_st:+.1f}%) [95% {sl_lo:+.3f}, {sl_hi:+.3f}]  bar >=10% ({sl_bar:.3f}) -> {a2_sl_pass}")

    # A3: Line-end char distribution KL
    psi_l = influence(X["L"], Y["L"])
    kl_l_ab = float(kl_above(psi_l)[0])
    kl_l_lo, kl_l_hi = ci95_samples(kl_above(psi_l, W_BOOT))
    kl_l_pl = float(kl_plain(X["L"].sum(0), Y["L"].sum(0)))
    nul_l = swap_kl(X["L"], Y["L"], salt=201)
    kl_l_ch = float(nul_l.mean())
    kl_l_p = float((1 + (nul_l >= kl_l_pl).sum()) / (1 + len(nul_l)))
    a3_pass = kl_l_ab >= 0.0050 and kl_l_p <= 0.01
    print(f"A3 line-end KL:      above-chance {kl_l_ab:+.4f} [95% {kl_l_lo:+.4f}, {kl_l_hi:+.4f}] (plain {kl_l_pl:.4f}, swap chance {kl_l_ch:.4f}, diff {kl_l_pl - kl_l_ch:+.4f}, swap p={kl_l_p:.4f})  bar >=0.0050 & p<=0.01 -> {a3_pass}")

    # Secondary poem metrics
    psi_a = influence(X["A"][:, COLS], Y["A"][:, COLS])
    kl_a_ab = float(kl_above(psi_a)[0])
    kl_a_lo, kl_a_hi = ci95_samples(kl_above(psi_a, W_BOOT))
    kl_a_pl = float(kl_plain(X["A"][:, COLS].sum(0), Y["A"][:, COLS].sum(0)))
    nul_a = swap_kl(X["A"][:, COLS], Y["A"][:, COLS], salt=202)
    kl_a_p = float((1 + (nul_a >= kl_a_pl).sum()) / (1 + len(nul_a)))
    print(f"secondary char KL:   above-chance {kl_a_ab:+.4f} [95% {kl_a_lo:+.4f}, {kl_a_hi:+.4f}] (plain {kl_a_pl:.4f}, swap chance {float(nul_a.mean()):.4f}, swap p={kl_a_p:.4f})")

    for lab, a_v, b_v, is_ratio, f_ in (
        ("entropy (bits)", X["en"], Y["en"], False, ".3f"),
        ("copy budget", X["cb"], Y["cb"], False, ".4f"),
        ("lines per poem", X["nl"], Y["nl"], False, ".3f"),
        ("chars per line", (X["lc"], X["nl"]), (Y["lc"], Y["nl"]), True, ".3f"),
        ("same-char adj line-ends", (X["ns"], X["na"]), (Y["ns"], Y["na"]), True, ".4f"),
    ):
        if is_ratio:
            va = float(a_v[0].sum() / a_v[1].sum())
            vb = float(b_v[0].sum() / b_v[1].sum())
            lo, hi = diff_ratio_ci(b_v[0], b_v[1], a_v[0], a_v[1], W_BOOT)
        else:
            va, vb = float(a_v.mean()), float(b_v.mean())
            lo, hi = ci95_samples((W_BOOT @ (b_v - a_v)) / N_POEMS)
        print(f"secondary {lab:24s} stock {va:{f_}}, stripped {vb:{f_}}, delta {vb - va:+{f_}} [95% {lo:+{f_}}, {hi:+{f_}}]")

    # D15 exact neighbouring line-end rhyme rate
    r_st, e_st = rhyme_rate(X)
    r_sp, e_sp = rhyme_rate(Y)
    rex_st_b = rhyme_excess_boot(X, W_BOOT)
    rex_sp_b = rhyme_excess_boot(Y, W_BOOT)
    r_d_lo, r_d_hi = ci95_samples(rex_sp_b - rex_st_b)
    print(f"secondary D15 rhyme: stock {100 * r_st:.2f}% (rand {100 * e_st:.2f}%, ex {100 * (r_st - e_st):+.2f} pp, {int(X['np'].sum())} pairs); "
          f"stripped {100 * r_sp:.2f}% (rand {100 * e_sp:.2f}%, ex {100 * (r_sp - e_sp):+.2f} pp, {int(Y['np'].sum())} pairs); "
          f"delta_ex {100 * ((r_sp - e_sp) - (r_st - e_st)):+.2f} pp [95% {100 * r_d_lo:+.2f}, {100 * r_d_hi:+.2f}]")

    print("top-10 line-end characters:")
    for nm, S_ in (("stock", X), ("stripped", Y)):
        t_cnt = S_["L"].sum(0)
        top10 = torch.argsort(t_cnt, descending=True, stable=True)[:10].tolist()
        print(f"  {nm:9s} ({int(t_cnt.sum()):,} lines): " + "  ".join(f"{V[CH[i]]} {100 * float(t_cnt[i] / t_cnt.sum()):.1f}%" for i in top10))

    # ==================================================================================
    # Prepare 20 norm-matched random tag-row controls (for Parts b, c, d)
    # ==================================================================================
    TAGS = BASE_W["descriptors"][:96]
    SND = BASE_W["descriptors"][96:128]
    GOAL = float(SND.pow(2).sum())
    TAG_SZ = TAGS.pow(2).sum(1)
    ctrl_specs = []
    for k in range(K_CTRL):
        g = torch.Generator().manual_seed(50900 + k)
        order = torch.randperm(96, generator=g)
        m_ = int((TAG_SZ[order].cumsum(0) - GOAL).abs().argmin()) + 1
        rows = sorted(order[:m_].tolist())
        ctrl_specs.append((k, rows, float(TAG_SZ[order[:m_]].sum()) / GOAL))

    # ==================================================================================
    # PART (b) — Perplexity / mean log-prob per char
    # ==================================================================================
    hdr("PART (b) — PERPLEXITY & MEAN LOG-PROB PER CHAR (held-out poems + natural.txt separately)")
    ids_st = X["ids"]
    ids_sp = Y["ids"]

    lp_st_on_st = token_lp(stock, ids_st)       # [400, 80]
    lp_sp_on_st = token_lp(stripped, ids_st)
    lp_in_on_st = token_lp(stripped_in, ids_st)
    lp_out_on_st = token_lp(stripped_out, ids_st)

    lp_st_on_sp = token_lp(stock, ids_sp)
    lp_sp_on_sp = token_lp(stripped, ids_sp)

    def print_lp_block(label, lp_a, lp_b, w_b):
        ma, mb = float(lp_a.mean()), float(lp_b.mean())
        na, nb = -ma, -mb
        d_lp = mb - ma
        d_nll = nb - na
        per_p = (lp_b - lp_a).mean(1)
        lo_lp, hi_lp = ci95_samples((w_b @ per_p) / len(per_p))
        lo_nll, hi_nll = -hi_lp, -lo_lp
        print(f"{label}")
        print(f"  stock:    mean_lp {ma:+.4f} nats/char | NLL {na:.4f} | ppl {math.exp(na):.3f}")
        print(f"  stripped: mean_lp {mb:+.4f} nats/char | NLL {nb:.4f} | ppl {math.exp(nb):.3f}")
        print(f"  delta (stripped - stock): delta_lp {d_lp:+.4f} [95% {lo_lp:+.4f}, {hi_lp:+.4f}] | "
              f"delta_nll {d_nll:+.4f} [95% {lo_nll:+.4f}, {hi_nll:+.4f}] | ppl_ratio {math.exp(d_nll):.4f}x")
        return d_nll, lo_nll, hi_nll

    b1_nll, b1_lo, b1_hi = print_lp_block(f"B1. Held-out STOCK-generated poems ({N_POEMS} poems, {N_POEMS * LEN:,} targets):", lp_st_on_st, lp_sp_on_st, W_BOOT)
    b2_nll, b2_lo, b2_hi = print_lp_block(f"B2. Held-out STRIPPED-generated poems ({N_POEMS} poems, {N_POEMS * LEN:,} targets):", lp_st_on_sp, lp_sp_on_sp, W_BOOT)

    for nm, lp_x in (("reading-only (embed stripped)", lp_in_on_st), ("writing-only (unembed stripped)", lp_out_on_st)):
        dn = float((lp_st_on_st - lp_x).mean())
        lo, hi = ci95_samples((W_BOOT @ (lp_st_on_st - lp_x).mean(1)) / N_POEMS)
        print(f"  side split on stock poems — {nm:34s}: delta_nll {dn:+.4f} [95% {lo:+.4f}, {hi:+.4f}]")

    # Natural.txt (reported separately!)
    natural = load_natural()
    nat_st = eval_natural_lp(stock, natural)
    nat_sp = eval_natural_lp(stripped, natural)
    nat_in = eval_natural_lp(stripped_in, natural)
    nat_out = eval_natural_lp(stripped_out, natural)
    n_pass = len(natural)
    W_NAT = boot_weights(n_pass, BOOT, salt=300)

    print(f"\nB3. Agents' surviving verse (natural.txt — REPORTED SEPARATELY; small sample: {n_pass} passages):")
    for scope, idx_s, idx_n in (("ALL targets (incl. unknown ＊)", 1, 2), ("IN-VOCAB targets (excl. ＊)", 3, 4)):
        sa = torch.tensor([r[idx_s] for r in nat_st], dtype=F64)
        sb = torch.tensor([r[idx_s] for r in nat_sp], dtype=F64)
        nn = torch.tensor([r[idx_n] for r in nat_st], dtype=F64)
        ma, mb = float(sa.sum() / nn.sum()), float(sb.sum() / nn.sum())
        na, nb = -ma, -mb
        d_lp, d_nll = mb - ma, nb - na
        # Passage cluster bootstrap
        dlp_b = (W_NAT @ (sb - sa)) / (W_NAT @ nn)
        lo_lp, hi_lp = ci95_samples(dlp_b)
        lo_nll, hi_nll = -hi_lp, -lo_lp
        # Token-level bootstrap (secondary reference)
        tok_a = torch.cat([r[5] if idx_s == 1 else r[5][r[6]] for r in nat_st])
        tok_b = torch.cat([r[5] if idx_s == 1 else r[5][r[6]] for r in nat_sp])
        g_tok = torch.Generator().manual_seed(BOOT_SEED + 305 + idx_s)
        idx_t = torch.randint(0, len(tok_a), (BOOT, len(tok_a)), generator=g_tok)
        t_lo, t_hi = ci95_samples((tok_a - tok_b)[idx_t].mean(1))
        print(f"  [{scope}, n={int(nn.sum())} tokens across {n_pass} passages]")
        print(f"    stock:    mean_lp {ma:+.4f} nats/char | NLL {na:.4f} | ppl {math.exp(na):.3f}")
        print(f"    stripped: mean_lp {mb:+.4f} nats/char | NLL {nb:.4f} | ppl {math.exp(nb):.3f}")
        print(f"    delta:    delta_lp {d_lp:+.4f} [passage 95% {lo_lp:+.4f}, {hi_lp:+.4f}] | "
              f"delta_nll {d_nll:+.4f} [passage 95% {lo_nll:+.4f}, {hi_nll:+.4f}] (token 95% [{t_lo:+.4f}, {t_hi:+.4f}])")
        if idx_s == 1:
            b3_nll, b3_lo, b3_hi = d_nll, lo_nll, hi_nll
            for s_nm, nat_x in (("reading-only (embed)", nat_in), ("writing-only (unembed)", nat_out)):
                sx = torch.tensor([r[1] for r in nat_x], dtype=F64)
                dnx = float((sa - sx).sum() / nn.sum())
                lx, hx = ci95_samples((W_NAT @ (sa - sx)) / (W_NAT @ nn))
                print(f"    side split ({s_nm:22s}): delta_nll {dnx:+.4f} [passage 95% {lx:+.4f}, {hx:+.4f}]")

    print("  per-passage breakdown (all targets, delta_nll = stripped - stock):")
    for ra, rb in zip(nat_st, nat_sp):
        na_i, nb_i = -ra[1] / ra[2], -rb[1] / rb[2]
        n_unk = ra[2] - ra[4]
        print(f"    {ra[0]:18s} n={ra[2]:3d} (unk={n_unk:2d}) | stock NLL {na_i:.3f} | stripped NLL {nb_i:.3f} | delta {nb_i - na_i:+.4f}")

    # ==================================================================================
    # PART (c) & (d) — Pointer copy targets & Sound-neighbor copy errors
    # ==================================================================================
    hdr(f"PART (c) & (d) — POINTER INDUCTION & SOUND-NEIGHBOR COPY ERRORS (matched {N_POEMS} stock poems, t={T_PRIM}..{LEN - 1})")
    P2 = BASE_W["position.2"]
    S_st_prim = build_seq_struct(ids_st[:, :LEN], SH, t_start=T_PRIM)
    S_st_all = build_seq_struct(ids_st[:, :LEN], SH, t_start=1)
    S_sp_prim = build_seq_struct(ids_sp[:, :LEN], SH, t_start=T_PRIM)

    _, cop_st_on_st = forward_all(stock, ids_st[:, :LEN], batch=100)
    _, cop_sp_on_st = forward_all(stripped, ids_st[:, :LEN], batch=100)
    _, cop_sp_on_sp = forward_all(stripped, ids_sp[:, :LEN], batch=100)

    R_st = eval_pointer_struct(cop_st_on_st, S_st_prim, P2)
    R_sp = eval_pointer_struct(cop_sp_on_st, S_st_prim, P2)
    R_st_con = eval_pointer_struct(cop_st_on_st, S_st_prim, P2, use_content_only=True)
    R_sp_con = eval_pointer_struct(cop_sp_on_st, S_st_prim, P2, use_content_only=True)
    R_st_all = eval_pointer_struct(cop_st_on_st, S_st_all, P2)
    R_sp_all = eval_pointer_struct(cop_sp_on_st, S_st_all, P2)
    R_sp_own = eval_pointer_struct(cop_sp_on_sp, S_sp_prim, P2)

    # Evaluate 20 norm-matched tag-row controls on matched stock poems + natural.txt
    ctrl_res = []
    for k, rows, sz_ratio in ctrl_specs:
        cmod = edited(zero_rows(rows))
        lp_c, cop_c = forward_all(cmod, ids_st[:, :LEN], batch=100)
        tok_lp_c = lp_c.gather(2, ids_st[:, 1:, None])[..., 0]
        c_nll_st = float((lp_st_on_st - tok_lp_c).mean())
        nat_c = eval_natural_lp(cmod, natural)
        c_nll_nat = float(sum(a[1] - b[1] for a, b in zip(nat_st, nat_c)) / sum(a[2] for a in nat_st))
        Rc = eval_pointer_struct(cop_c, S_st_prim, P2)
        c_emb_rms = float((cmod.embed - stock.embed).pow(2).mean().sqrt())
        c_score_rms = float((Rc["content"][:, S_st_prim["tril"]] - R_st["content"][:, S_st_prim["tril"]]).pow(2).mean().sqrt())
        ctrl_res.append(dict(
            k=k, n_rows=len(rows), sz_ratio=sz_ratio,
            d_nll_st=c_nll_st, d_nll_nat=c_nll_nat,
            exact=ratio_val(Rc["n_hit_p"], Rc["n_ind_p"]),
            d1_R=ratio_val(Rc["d1_num_p"], Rc["d1_den_p"]),
            d1_E=ratio_val(Rc["d1_num_p"] - Rc["d1_ch_p"], Rc["d1_den_p"]),
            d2_ex=ratio_val(Rc["d2_ex_p"], Rc["d2_n_p"]),
            d2_cadv=ratio_val(Rc["d2_cadv_p"], Rc["d2_n_p"]),
            d3_R=ratio_val(Rc["d3_num_p"], Rc["d3_den_p"]),
            d3_E=ratio_val(Rc["d3_num_p"] - Rc["d3_ch_p"], Rc["d3_den_p"]),
            d3_cadv=ratio_val(Rc["d3s_cadv_p"], Rc["d3s_n_p"]),
            disagree=float((Rc["j_star"] != R_st["j_star"])[S_st_prim["ind_mask"]].double().mean()),
            emb_rms=c_emb_rms, score_rms=c_score_rms,
        ))

    def ctrl_p(sheet_val, key, ref_val=0.0, two_sided=True):
        vals = [r[key] - ref_val for r in ctrl_res]
        if two_sided:
            n_ge = sum(abs(v) >= abs(sheet_val) - 1e-12 for v in vals)
        else:
            n_ge = sum(v >= sheet_val - 1e-12 for v in vals)
        p = (1 + n_ge) / (1 + len(vals))
        lo_c, hi_c = min(vals), max(vals)
        med_c = sorted(vals)[len(vals) // 2]
        return n_ge, p, med_c, lo_c, hi_c

    # Control comparison for Part (b) perplexity
    b1_ge, b1_p, b1_med, b1_min, b1_max = ctrl_p(b1_nll, "d_nll_st", two_sided=False)
    b3_ge, b3_p, b3_med, b3_min, b3_max = ctrl_p(b3_nll, "d_nll_nat", two_sided=False)
    print(f"[Part (b) specificity vs {K_CTRL} norm-matched tag controls ({min(r['n_rows'] for r in ctrl_res)}..{max(r['n_rows'] for r in ctrl_res)} rows, "
          f"norm ratio {min(r['sz_ratio'] for r in ctrl_res):.3f}..{max(r['sz_ratio'] for r in ctrl_res):.3f})]")
    print(f"  B1 stock poems delta_nll: sheet {b1_nll:+.4f} vs controls median {b1_med:+.4f} [{b1_min:+.4f}, {b1_max:+.4f}]; {b1_ge}/{K_CTRL} >= sheet (p_ctrl={b1_p:.4f})")
    print(f"  B3 natural.txt delta_nll: sheet {b3_nll:+.4f} vs controls median {b3_med:+.4f} [{b3_min:+.4f}, {b3_max:+.4f}]; {b3_ge}/{K_CTRL} >= sheet (p_ctrl={b3_p:.4f})")

    # --- PART (c): Exact-match rate ---
    print("\n--- PART (c): Pointer induction exact-match rate (D09 machinery) ---")
    n_steps = N_POEMS * (LEN - T_PRIM)
    n_ind = int(R_st["n_ind_p"].sum())
    ex_st = ratio_val(R_st["n_hit_p"], R_st["n_ind_p"])
    ex_sp = ratio_val(R_sp["n_hit_p"], R_sp["n_ind_p"])
    d_ex = ex_sp - ex_st
    ex_lo, ex_hi = diff_ratio_ci(R_sp["n_hit_p"], R_sp["n_ind_p"], R_st["n_hit_p"], R_st["n_ind_p"], W_BOOT)
    c1_ge, c1_p, c1_med, c1_min, c1_max = ctrl_p(d_ex, "exact", ref_val=ex_st, two_sided=True)
    c1_bar = abs(d_ex) >= 0.020 and (ex_lo > 0 or ex_hi < 0)
    c1_spec = c1_bar and c1_p <= 0.05
    disagree = float((R_sp["j_star"] != R_st["j_star"])[S_st_prim["ind_mask"]].double().mean())
    dis_ge, dis_p, dis_med, dis_min, dis_max = ctrl_p(disagree, "disagree", two_sided=False)
    print(f"matched stock poems (t={T_PRIM}..{LEN - 1}): {n_ind:,} induction events of {n_steps:,} queries ({100 * n_ind / n_steps:.2f}%)")
    print(f"C1 exact-match rate: stock {100 * ex_st:.2f}% ({int(R_st['n_hit_p'].sum()):,}/{n_ind:,}), "
          f"stripped {100 * ex_sp:.2f}% ({int(R_sp['n_hit_p'].sum()):,}/{n_ind:,}), "
          f"delta {100 * d_ex:+.2f} pp [95% {100 * ex_lo:+.2f}, {100 * ex_hi:+.2f}]  bar >=2.0 pp -> {c1_bar}")
    print(f"   vs controls: median {100 * c1_med:+.2f} pp [{100 * c1_min:+.2f}, {100 * c1_max:+.2f}]; {c1_ge}/{K_CTRL} |ctrl|>=|sheet| (p_ctrl={c1_p:.4f}) -> specific: {c1_spec}")
    print(f"   argmax target changes (j*_stripped != j*_stock): {100 * disagree:.2f}% of induction events "
          f"(controls median {100 * dis_med:.2f}% [{100 * dis_min:.2f}, {100 * dis_max:.2f}], {dis_ge}/{K_CTRL} >= sheet)")

    # Secondary C diagnostics
    ex_st_con = ratio_val(R_st_con["n_hit_p"], R_st_con["n_ind_p"])
    ex_sp_con = ratio_val(R_sp_con["n_hit_p"], R_sp_con["n_ind_p"])
    ex_con_lo, ex_con_hi = diff_ratio_ci(R_sp_con["n_hit_p"], R_sp_con["n_ind_p"], R_st_con["n_hit_p"], R_st_con["n_ind_p"], W_BOOT)
    print(f"   content-only exact-match: stock {100 * ex_st_con:.2f}%, stripped {100 * ex_sp_con:.2f}%, delta {100 * (ex_sp_con - ex_st_con):+.2f} pp [95% {100 * ex_con_lo:+.2f}, {100 * ex_con_hi:+.2f}]")

    mx_st, mx_sp = ratio_val(R_st["sum_mass_ex_p"], R_st["n_ind_p"]), ratio_val(R_sp["sum_mass_ex_p"], R_sp["n_ind_p"])
    mx_lo, mx_hi = diff_ratio_ci(R_sp["sum_mass_ex_p"], R_sp["n_ind_p"], R_st["sum_mass_ex_p"], R_st["n_ind_p"], W_BOOT)
    ca_st, ca_sp = ratio_val(R_st["sum_cadv_p"], R_st["n_cadv_p"]), ratio_val(R_sp["sum_cadv_p"], R_sp["n_cadv_p"])
    ca_lo, ca_hi = diff_ratio_ci(R_sp["sum_cadv_p"], R_sp["n_cadv_p"], R_st["sum_cadv_p"], R_st["n_cadv_p"], W_BOOT)
    print(f"   exact-match copy-mass share: stock {100 * mx_st:.2f}%, stripped {100 * mx_sp:.2f}%, delta {100 * (mx_sp - mx_st):+.2f} pp [95% {100 * mx_lo:+.2f}, {100 * mx_hi:+.2f}]")
    print(f"   exact-match content advantage: stock {ca_st:+.3f} nats, stripped {ca_sp:+.3f} nats, delta {ca_sp - ca_st:+.4f} nats [95% {ca_lo:+.4f}, {ca_hi:+.4f}]")
    print(f"   copy budget on matched stock poems: ind {R_st['B_ind']:.4f} -> {R_sp['B_ind']:.4f} ({R_sp['B_ind'] - R_st['B_ind']:+.4f}); "
          f"non-ind {R_st['B_non']:.4f} -> {R_sp['B_non']:.4f} ({R_sp['B_non'] - R_st['B_non']:+.4f})")
    ex_ch_st, ex_ch_sp = ratio_val(R_st["n_hit_ch_p"], R_st["n_ind_ch_p"]), ratio_val(R_sp["n_hit_ch_p"], R_sp["n_ind_ch_p"])
    ex_spq_st, ex_spq_sp = ratio_val(R_st["n_hit_sp_p"], R_st["n_ind_sp_p"]), ratio_val(R_sp["n_hit_sp_p"], R_sp["n_ind_sp_p"])
    print(f"   by query char type: Chinese (n={int(R_st['n_ind_ch_p'].sum()):,}) {100 * ex_ch_st:.2f}% -> {100 * ex_ch_sp:.2f}% ({100 * (ex_ch_sp - ex_ch_st):+.2f} pp); "
          f"signs (n={int(R_st['n_ind_sp_p'].sum()):,}) {100 * ex_spq_st:.2f}% -> {100 * ex_spq_sp:.2f}% ({100 * (ex_spq_sp - ex_spq_st):+.2f} pp)")

    # Own-generated poems & all t=1..79
    ex_own = ratio_val(R_sp_own["n_hit_p"], R_sp_own["n_ind_p"])
    ex_own_lo, ex_own_hi = diff_ratio_ci(R_sp_own["n_hit_p"], R_sp_own["n_ind_p"], R_st["n_hit_p"], R_st["n_ind_p"], W_BOOT)
    print(f"   own-generated poems (t={T_PRIM}..{LEN - 1}): stock {100 * ex_st:.2f}% (n={n_ind:,}), stripped {100 * ex_own:.2f}% (n={int(R_sp_own['n_ind_p'].sum()):,}), "
          f"delta {100 * (ex_own - ex_st):+.2f} pp [95% {100 * ex_own_lo:+.2f}, {100 * ex_own_hi:+.2f}]")
    ex_all_st, ex_all_sp = ratio_val(R_st_all["n_hit_p"], R_st_all["n_ind_p"]), ratio_val(R_sp_all["n_hit_p"], R_sp_all["n_ind_p"])
    ex_all_lo, ex_all_hi = diff_ratio_ci(R_sp_all["n_hit_p"], R_sp_all["n_ind_p"], R_st_all["n_hit_p"], R_st_all["n_ind_p"], W_BOOT)
    print(f"   all positions (t=1..{LEN - 1}, n={int(R_st_all['n_ind_p'].sum()):,}): stock {100 * ex_all_st:.2f}%, stripped {100 * ex_all_sp:.2f}%, "
          f"delta {100 * (ex_all_sp - ex_all_st):+.2f} pp [95% {100 * ex_all_lo:+.2f}, {100 * ex_all_hi:+.2f}]")

    # --- PART (d): THE KEY NUMBER — Sound-neighbor copy errors ---
    print("\n--- PART (d): THE KEY NUMBER — Sound-neighbor copy errors ---")
    # D1 Primary: Target-side CH-to-CH distinct-char substitution errors on matched stock poems
    Rsn_st = ratio_val(R_st["d1_num_p"], R_st["d1_den_p"])
    Rch_st = ratio_val(R_st["d1_ch_p"], R_st["d1_den_p"])
    Esn_st = Rsn_st - Rch_st
    Esn_st_lo, Esn_st_hi = ratio_ci(R_st["d1_num_p"] - R_st["d1_ch_p"], R_st["d1_den_p"], W_BOOT)

    Rsn_sp = ratio_val(R_sp["d1_num_p"], R_sp["d1_den_p"])
    Rch_sp = ratio_val(R_sp["d1_ch_p"], R_sp["d1_den_p"])
    Esn_sp = Rsn_sp - Rch_sp
    Esn_sp_lo, Esn_sp_hi = ratio_ci(R_sp["d1_num_p"] - R_sp["d1_ch_p"], R_sp["d1_den_p"], W_BOOT)

    d_Rsn = Rsn_sp - Rsn_st
    d_Rsn_lo, d_Rsn_hi = diff_ratio_ci(R_sp["d1_num_p"], R_sp["d1_den_p"], R_st["d1_num_p"], R_st["d1_den_p"], W_BOOT)
    d_Esn = Esn_sp - Esn_st
    d_Esn_lo, d_Esn_hi = diff_ratio_ci(R_sp["d1_num_p"] - R_sp["d1_ch_p"], R_sp["d1_den_p"],
                                       R_st["d1_num_p"] - R_st["d1_ch_p"], R_st["d1_den_p"], W_BOOT)
    d1_R_ge, d1_R_p, d1_R_med, d1_R_min, d1_R_max = ctrl_p(d_Rsn, "d1_R", ref_val=Rsn_st, two_sided=True)
    d1_E_ge, d1_E_p, d1_E_med, d1_E_min, d1_E_max = ctrl_p(d_Esn, "d1_E", ref_val=Esn_st, two_sided=True)

    d1_base_present = Esn_st >= 0.020 and Esn_st_lo > 0
    d1_bar = (abs(d_Rsn) >= 0.020 and (d_Rsn_lo > 0 or d_Rsn_hi < 0)
              and abs(d_Esn) >= 0.020 and (d_Esn_lo > 0 or d_Esn_hi < 0))
    d1_spec = d1_bar and d1_E_p <= 0.05
    d1_excluded = (d_Esn_lo > -0.020 and d_Esn_hi < 0.020)

    print("D1 PRIMARY KEY NUMBER — Target-side rhyme-row (96-114) copy errors (CH->CH distinct-char errors, matched stock poems, t=20..79):")
    print(f"  stock:    {int(R_st['d1_num_p'].sum()):4d} / {int(R_st['d1_den_p'].sum()):4d} = {100 * Rsn_st:.2f}%  (chance {100 * Rch_st:.2f}%, excess {100 * Esn_st:+.2f} pp [95% {100 * Esn_st_lo:+.2f}, {100 * Esn_st_hi:+.2f}])  baseline >=+2.0 pp -> {d1_base_present}")
    print(f"  stripped: {int(R_sp['d1_num_p'].sum()):4d} / {int(R_sp['d1_den_p'].sum()):4d} = {100 * Rsn_sp:.2f}%  (chance {100 * Rch_sp:.2f}%, excess {100 * Esn_sp:+.2f} pp [95% {100 * Esn_sp_lo:+.2f}, {100 * Esn_sp_hi:+.2f}])")
    print(f"  shift raw    delta_R_sn = {100 * d_Rsn:+.2f} pp [95% {100 * d_Rsn_lo:+.2f}, {100 * d_Rsn_hi:+.2f}]  (controls med {100 * d1_R_med:+.2f} pp [{100 * d1_R_min:+.2f}, {100 * d1_R_max:+.2f}], {d1_R_ge}/{K_CTRL}, p_ctrl={d1_R_p:.4f})")
    print(f"  shift excess delta_E_sn = {100 * d_Esn:+.2f} pp [95% {100 * d_Esn_lo:+.2f}, {100 * d_Esn_hi:+.2f}]  (controls med {100 * d1_E_med:+.2f} pp [{100 * d1_E_min:+.2f}, {100 * d1_E_max:+.2f}], {d1_E_ge}/{K_CTRL}, p_ctrl={d1_E_p:.4f})")
    print(f"  D1 bar (|delta_R_sn|>=2.0 pp & |delta_E_sn|>=2.0 pp, CIs excl 0): {d1_bar}; sound-specific (p_ctrl<=0.05): {d1_spec}; excluded inside +-2.0 pp: {d1_excluded}")

    # Full 5-way decomposition of ALL induction errors
    print("\nD1-decomp — Full 5-way mutually exclusive breakdown of ALL induction errors (j* not in J_exact):")
    for nm, R_ in (("stock   ", R_st), ("stripped", R_sp)):
        tot_e = int(R_["n_err_p"].sum())
        b1, b2, b3, b4, b5 = R_["decomp"]
        print(f"  {nm} (n_err={tot_e:,}): same-char {b1:4d} ({100 * b1 / tot_e:5.2f}%) | CH-CH same-rhyme {b2:4d} ({100 * b2 / tot_e:5.2f}%) | "
              f"CH-CH diff-rhyme {b3:4d} ({100 * b3 / tot_e:5.2f}%) | sign-sign(127) {b4:4d} ({100 * b4 / tot_e:5.2f}%) | cross-type {b5:4d} ({100 * b5 / tot_e:5.2f}%)")
    all_den_st = R_st["decomp"][1] / int(R_st["n_err_p"].sum())
    all_den_sp = R_sp["decomp"][1] / int(R_sp["n_err_p"].sum())
    print(f"  same-rhyme over ALL induction errors denom: stock {100 * all_den_st:.2f}%, stripped {100 * all_den_sp:.2f}%, delta {100 * (all_den_sp - all_den_st):+.2f} pp")

    # D1-common: events where BOTH stock and stripped make CH->CH distinct-char error
    common_err = R_st["err_ch_sub"] & R_sp["err_ch_sub"]
    c_den_p = common_err.sum(1).double()
    c_st_p = (common_err & R_st["is_tr"]).sum(1).double()
    c_sp_p = (common_err & R_sp["is_tr"]).sum(1).double()
    c_ch_p = torch.where(common_err, S_st_prim["chance_tgt"], 0.0).sum(1)
    rc_st, rc_sp, rc_ch = ratio_val(c_st_p, c_den_p), ratio_val(c_sp_p, c_den_p), ratio_val(c_ch_p, c_den_p)
    rc_lo, rc_hi = diff_ratio_ci(c_sp_p, c_den_p, c_st_p, c_den_p, W_BOOT)
    print(f"D1-common (paired both-error events, n={int(c_den_p.sum()):,}): stock {100 * rc_st:.2f}%, stripped {100 * rc_sp:.2f}% "
          f"(chance {100 * rc_ch:.2f}%), delta {100 * (rc_sp - rc_st):+.2f} pp [95% {100 * rc_lo:+.2f}, {100 * rc_hi:+.2f}]")

    # D1-own: own-generated poems
    Rsn_own = ratio_val(R_sp_own["d1_num_p"], R_sp_own["d1_den_p"])
    Rch_own = ratio_val(R_sp_own["d1_ch_p"], R_sp_own["d1_den_p"])
    Esn_own = Rsn_own - Rch_own
    own_R_lo, own_R_hi = diff_ratio_ci(R_sp_own["d1_num_p"], R_sp_own["d1_den_p"], R_st["d1_num_p"], R_st["d1_den_p"], W_BOOT)
    own_E_lo, own_E_hi = diff_ratio_ci(R_sp_own["d1_num_p"] - R_sp_own["d1_ch_p"], R_sp_own["d1_den_p"],
                                       R_st["d1_num_p"] - R_st["d1_ch_p"], R_st["d1_den_p"], W_BOOT)
    print(f"D1-own (own-generated poems, t=20..79): stock {int(R_st['d1_num_p'].sum())}/{int(R_st['d1_den_p'].sum())} = {100 * Rsn_st:.2f}% (ex {100 * Esn_st:+.2f} pp) | "
          f"stripped {int(R_sp_own['d1_num_p'].sum())}/{int(R_sp_own['d1_den_p'].sum())} = {100 * Rsn_own:.2f}% (ch {100 * Rch_own:.2f}%, ex {100 * Esn_own:+.2f} pp)")
    print(f"   own delta_R_sn {100 * (Rsn_own - Rsn_st):+.2f} pp [95% {100 * own_R_lo:+.2f}, {100 * own_R_hi:+.2f}] | "
          f"own delta_E_sn {100 * (Esn_own - Esn_st):+.2f} pp [95% {100 * own_E_lo:+.2f}, {100 * own_E_hi:+.2f}]")

    # D1 variants: anyT, broad, continuous cosine, content-only, t=1..79
    for v_lab, n_a, c_a, d_a, n_b, c_b, d_b in (
        ("D1-anyT (matches any T_exact)", R_st["anyT_num_p"], R_st["anyT_ch_p"], R_st["anyT_den_p"],
         R_sp["anyT_num_p"], R_sp["anyT_ch_p"], R_sp["anyT_den_p"]),
        ("D1-broad (any >0 in rows 96-114)", R_st["d1_broad_num_p"], R_st["d1_broad_ch_p"], R_st["d1_den_p"],
         R_sp["d1_broad_num_p"], R_sp["d1_broad_ch_p"], R_sp["d1_den_p"]),
        ("D1-content-only (no position.2)", R_st_con["d1_num_p"], R_st_con["d1_ch_p"], R_st_con["d1_den_p"],
         R_sp_con["d1_num_p"], R_sp_con["d1_ch_p"], R_sp_con["d1_den_p"]),
        ("D1-all-t (t=1..79)", R_st_all["d1_num_p"], R_st_all["d1_ch_p"], R_st_all["d1_den_p"],
         R_sp_all["d1_num_p"], R_sp_all["d1_ch_p"], R_sp_all["d1_den_p"]),
    ):
        ra, ca, rb, cb = ratio_val(n_a, d_a), ratio_val(c_a, d_a), ratio_val(n_b, d_b), ratio_val(c_b, d_b)
        ea, eb = ra - ca, rb - cb
        lo, hi = diff_ratio_ci(n_b - c_b, d_b, n_a - c_a, d_a, W_BOOT)
        print(f"  {v_lab:34s}: stock {100 * ra:.2f}% (ex {100 * ea:+.2f} pp, n={int(d_a.sum())}), "
              f"stripped {100 * rb:.2f}% (ex {100 * eb:+.2f} pp, n={int(d_b.sum())}), delta_E {100 * (eb - ea):+.2f} pp [95% {100 * lo:+.2f}, {100 * hi:+.2f}]")

    print("  D1-cos (continuous stock sound-sheet cosine on CH->CH errors, excess = obs - context_mean):")
    for clab, ok, ck in (("full sheet 96-127", "cos_all_obs_p", "cos_all_ch_p"),
                         ("rhymes     96-114", "cos_rhy_obs_p", "cos_rhy_ch_p"),
                         ("onset+tone 115-125", "cos_ot_obs_p", "cos_ot_ch_p")):
        oa, ca = ratio_val(R_st[ok], R_st["d1_den_p"]), ratio_val(R_st[ck], R_st["d1_den_p"])
        ob, cb = ratio_val(R_sp[ok], R_sp["d1_den_p"]), ratio_val(R_sp[ck], R_sp["d1_den_p"])
        lo, hi = diff_ratio_ci(R_sp[ok] - R_sp[ck], R_sp["d1_den_p"], R_st[ok] - R_st[ck], R_st["d1_den_p"], W_BOOT)
        print(f"    {clab}: stock {oa:+.4f} (ex {oa - ca:+.4f}), stripped {ob:+.4f} (ex {ob - cb:+.4f}), delta_ex {(ob - cb) - (oa - ca):+.4f} [95% {lo:+.4f}, {hi:+.4f}]")

    # --- D2: Selection-free soft copy mass & content-score advantage (target-side) ---
    print("\nD2 — Selection-free soft target-side test (ALL induction events with both same- & diff-rhyme CH candidates):")
    n_d2 = int(R_st["d2_n_p"].sum())
    d2_sh_st, d2_sh_sp = ratio_val(R_st["d2_share_p"], R_st["d2_n_p"]), ratio_val(R_sp["d2_share_p"], R_sp["d2_n_p"])
    d2_ch = ratio_val(R_st["d2_ch_p"], R_st["d2_n_p"])
    d2_ex_st, d2_ex_sp = ratio_val(R_st["d2_ex_p"], R_st["d2_n_p"]), ratio_val(R_sp["d2_ex_p"], R_sp["d2_n_p"])
    d2_ex_st_lo, d2_ex_st_hi = ratio_ci(R_st["d2_ex_p"], R_st["d2_n_p"], W_BOOT)
    d_d2_ex = d2_ex_sp - d2_ex_st
    d2_ex_lo, d2_ex_hi = diff_ratio_ci(R_sp["d2_ex_p"], R_sp["d2_n_p"], R_st["d2_ex_p"], R_st["d2_n_p"], W_BOOT)
    d2e_ge, d2e_p, d2e_med, d2e_min, d2e_max = ctrl_p(d_d2_ex, "d2_ex", ref_val=d2_ex_st, two_sided=True)
    d2_mass_bar = abs(d_d2_ex) >= 0.010 and (d2_ex_lo > 0 or d2_ex_hi < 0)
    d2_mass_spec = d2_mass_bar and d2e_p <= 0.05
    d2_mass_excl = d2_ex_lo > -0.010 and d2_ex_hi < 0.010

    d2_ca_st, d2_ca_sp = ratio_val(R_st["d2_cadv_p"], R_st["d2_n_p"]), ratio_val(R_sp["d2_cadv_p"], R_sp["d2_n_p"])
    d2_ca_st_lo, d2_ca_st_hi = ratio_ci(R_st["d2_cadv_p"], R_st["d2_n_p"], W_BOOT)
    d_d2_ca = d2_ca_sp - d2_ca_st
    d2_ca_lo, d2_ca_hi = diff_ratio_ci(R_sp["d2_cadv_p"], R_sp["d2_n_p"], R_st["d2_cadv_p"], R_st["d2_n_p"], W_BOOT)
    d2c_ge, d2c_p, d2c_med, d2c_min, d2c_max = ctrl_p(d_d2_ca, "d2_cadv", ref_val=d2_ca_st, two_sided=True)
    d2_cadv_bar = abs(d_d2_ca) >= 0.050 and (d2_ca_lo > 0 or d2_ca_hi < 0)
    d2_cadv_spec = d2_cadv_bar and d2c_p <= 0.05
    d2_cadv_excl = d2_ca_lo > -0.050 and d2_ca_hi < 0.050

    print(f"  eligible events: {n_d2:,} (identical across stock, stripped, and all {K_CTRL} controls)")
    print(f"  soft mass share: stock {100 * d2_sh_st:.2f}% (ch {100 * d2_ch:.2f}%, ex {100 * d2_ex_st:+.2f} pp [95% {100 * d2_ex_st_lo:+.2f}, {100 * d2_ex_st_hi:+.2f}]), "
          f"stripped {100 * d2_sh_sp:.2f}% (ex {100 * d2_ex_sp:+.2f} pp)")
    print(f"    delta_mass_ex = {100 * d_d2_ex:+.2f} pp [95% {100 * d2_ex_lo:+.2f}, {100 * d2_ex_hi:+.2f}]  bar >=1.0 pp -> {d2_mass_bar}; "
          f"controls med {100 * d2e_med:+.2f} pp [{100 * d2e_min:+.2f}, {100 * d2e_max:+.2f}], {d2e_ge}/{K_CTRL}, p_ctrl={d2e_p:.4f} -> specific: {d2_mass_spec}")
    print(f"  content advantage: stock {d2_ca_st:+.4f} nats [95% {d2_ca_st_lo:+.4f}, {d2_ca_st_hi:+.4f}], stripped {d2_ca_sp:+.4f} nats")
    print(f"    delta_content = {d_d2_ca:+.4f} nats [95% {d2_ca_lo:+.4f}, {d2_ca_hi:+.4f}]  bar >=0.05 nats -> {d2_cadv_bar}; "
          f"controls med {d2c_med:+.4f} [{d2c_min:+.4f}, {d2c_max:+.4f}], {d2c_ge}/{K_CTRL}, p_ctrl={d2c_p:.4f} -> specific: {d2_cadv_spec}")

    # --- D3: Cue-side (predecessor) sound-neighbor test ---
    print("\nD3 — Cue-side (predecessor) sound-neighbor test (ids[j*-1] shares rhyme row with ids[t], probing k[j][:64]):")
    Rcue_st, Ccue_st = ratio_val(R_st["d3_num_p"], R_st["d3_den_p"]), ratio_val(R_st["d3_ch_p"], R_st["d3_den_p"])
    Ecue_st = Rcue_st - Ccue_st
    Ecue_st_lo, Ecue_st_hi = ratio_ci(R_st["d3_num_p"] - R_st["d3_ch_p"], R_st["d3_den_p"], W_BOOT)
    Rcue_sp, Ccue_sp = ratio_val(R_sp["d3_num_p"], R_sp["d3_den_p"]), ratio_val(R_sp["d3_ch_p"], R_sp["d3_den_p"])
    Ecue_sp = Rcue_sp - Ccue_sp
    Ecue_sp_lo, Ecue_sp_hi = ratio_ci(R_sp["d3_num_p"] - R_sp["d3_ch_p"], R_sp["d3_den_p"], W_BOOT)
    d_Ecue = Ecue_sp - Ecue_st
    d_Ecue_lo, d_Ecue_hi = diff_ratio_ci(R_sp["d3_num_p"] - R_sp["d3_ch_p"], R_sp["d3_den_p"],
                                         R_st["d3_num_p"] - R_st["d3_ch_p"], R_st["d3_den_p"], W_BOOT)
    d3e_ge, d3e_p, d3e_med, d3e_min, d3e_max = ctrl_p(d_Ecue, "d3_E", ref_val=Ecue_st, two_sided=True)
    d3_err_bar = abs(d_Ecue) >= 0.020 and (d_Ecue_lo > 0 or d_Ecue_hi < 0)
    d3_err_spec = d3_err_bar and d3e_p <= 0.05
    d3_err_excl = d_Ecue_lo > -0.020 and d_Ecue_hi < 0.020

    n_d3s = int(R_st["d3s_n_p"].sum())
    d3_ca_st, d3_ca_sp = ratio_val(R_st["d3s_cadv_p"], R_st["d3s_n_p"]), ratio_val(R_sp["d3s_cadv_p"], R_sp["d3s_n_p"])
    d3_ca_st_lo, d3_ca_st_hi = ratio_ci(R_st["d3s_cadv_p"], R_st["d3s_n_p"], W_BOOT)
    d_d3_ca = d3_ca_sp - d3_ca_st
    d3_ca_lo, d3_ca_hi = diff_ratio_ci(R_sp["d3s_cadv_p"], R_sp["d3s_n_p"], R_st["d3s_cadv_p"], R_st["d3s_n_p"], W_BOOT)
    d3c_ge, d3c_p, d3c_med, d3c_min, d3c_max = ctrl_p(d_d3_ca, "d3_cadv", ref_val=d3_ca_st, two_sided=True)
    d3_cadv_bar = abs(d_d3_ca) >= 0.050 and (d3_ca_lo > 0 or d3_ca_hi < 0)
    d3_cadv_spec = d3_cadv_bar and d3c_p <= 0.05
    d3_cadv_excl = d3_ca_lo > -0.050 and d3_ca_hi < 0.050

    d3_sh_st, d3_sh_sp = ratio_val(R_st["d3s_share_p"], R_st["d3s_n_p"]), ratio_val(R_sp["d3s_share_p"], R_sp["d3s_n_p"])
    d3_sch = ratio_val(R_st["d3s_ch_p"], R_st["d3s_n_p"])
    d3_sex_st, d3_sex_sp = ratio_val(R_st["d3s_ex_p"], R_st["d3s_n_p"]), ratio_val(R_sp["d3s_ex_p"], R_sp["d3s_n_p"])
    d3_sex_lo, d3_sex_hi = diff_ratio_ci(R_sp["d3s_ex_p"], R_sp["d3s_n_p"], R_st["d3s_ex_p"], R_st["d3s_n_p"], W_BOOT)

    print(f"  argmax cue-rhyme errors: stock {int(R_st['d3_num_p'].sum())}/{int(R_st['d3_den_p'].sum())} = {100 * Rcue_st:.2f}% (ch {100 * Ccue_st:.2f}%, ex {100 * Ecue_st:+.2f} pp [95% {100 * Ecue_st_lo:+.2f}, {100 * Ecue_st_hi:+.2f}])")
    print(f"                           stripped {int(R_sp['d3_num_p'].sum())}/{int(R_sp['d3_den_p'].sum())} = {100 * Rcue_sp:.2f}% (ch {100 * Ccue_sp:.2f}%, ex {100 * Ecue_sp:+.2f} pp [95% {100 * Ecue_sp_lo:+.2f}, {100 * Ecue_sp_hi:+.2f}])")
    print(f"    delta_E_cue = {100 * d_Ecue:+.2f} pp [95% {100 * d_Ecue_lo:+.2f}, {100 * d_Ecue_hi:+.2f}]  bar >=2.0 pp -> {d3_err_bar}; "
          f"controls med {100 * d3e_med:+.2f} pp [{100 * d3e_min:+.2f}, {100 * d3e_max:+.2f}], {d3e_ge}/{K_CTRL}, p_ctrl={d3e_p:.4f} -> specific: {d3_err_spec}")
    print(f"  selection-free cue-rhyme (n={n_d3s:,}): soft share stock {100 * d3_sh_st:.2f}% (ch {100 * d3_sch:.2f}%, ex {100 * d3_sex_st:+.2f} pp), "
          f"stripped {100 * d3_sh_sp:.2f}% (ex {100 * d3_sex_sp:+.2f} pp), delta_ex {100 * (d3_sex_sp - d3_sex_st):+.2f} pp [95% {100 * d3_sex_lo:+.2f}, {100 * d3_sex_hi:+.2f}]")
    print(f"  cue content advantage: stock {d3_ca_st:+.4f} nats [95% {d3_ca_st_lo:+.4f}, {d3_ca_st_hi:+.4f}], stripped {d3_ca_sp:+.4f} nats")
    print(f"    delta_cue_content = {d_d3_ca:+.4f} nats [95% {d3_ca_lo:+.4f}, {d3_ca_hi:+.4f}]  bar >=0.05 nats -> {d3_cadv_bar}; "
          f"controls med {d3c_med:+.4f} [{d3c_min:+.4f}, {d3c_max:+.4f}], {d3c_ge}/{K_CTRL}, p_ctrl={d3c_p:.4f} -> specific: {d3_cadv_spec}")

    # --- D4: Agents' surviving verse pointer metrics (small, reported separately) ---
    print("\nD4 — Agents' surviving verse (natural.txt, all t>=1 — small sample, reported separately):")
    np_st = eval_natural_pointer(stock, natural, SH, P2)
    np_sp = eval_natural_pointer(stripped, natural, SH, P2)
    for nm, np_ in (("stock   ", np_st), ("stripped", np_sp)):
        ex_r = 100 * np_["n_hit"] / np_["n_ind"] if np_["n_ind"] else float("nan")
        d1_r = 100 * np_["d1_num"] / np_["d1_den"] if np_["d1_den"] else float("nan")
        d1_c = 100 * np_["d1_ch"] / np_["d1_den"] if np_["d1_den"] else float("nan")
        d3_r = 100 * np_["d3_num"] / np_["d3_den"] if np_["d3_den"] else float("nan")
        d3_c = 100 * np_["d3_ch"] / np_["d3_den"] if np_["d3_den"] else float("nan")
        d2_ca = np_["d2_cadv"] / np_["d2_n"] if np_["d2_n"] else float("nan")
        d3_ca = np_["d3s_cadv"] / np_["d3s_n"] if np_["d3s_n"] else float("nan")
        print(f"  {nm}: ind {np_['n_ind']}/{np_['n_steps']}, exact {np_['n_hit']}/{np_['n_ind']} ({ex_r:.2f}%) | "
              f"D1 target-rhyme {np_['d1_num']}/{np_['d1_den']} ({d1_r:.2f}%, ch {d1_c:.2f}%) | "
              f"D3 cue-rhyme {np_['d3_num']}/{np_['d3_den']} ({d3_r:.2f}%, ch {d3_c:.2f}%) | "
              f"D2 cadv {d2_ca:+.4f} (n={np_['d2_n']}), D3 cadv {d3_ca:+.4f} (n={np_['d3s_n']})")

    # --- D5: Direct embed & pointer-score perturbation magnitude ---
    print("\nD5 — Direct perturbation magnitude (embed & pointer content scores, sheet vs 20 tag controls):")
    emb_rms_all = float((stripped.embed - stock.embed).pow(2).mean().sqrt())
    emb_rms_ch = float((stripped.embed[CH] - stock.embed[CH]).pow(2).mean().sqrt())
    emb_rms_sp = float((stripped.embed[SP] - stock.embed[SP]).pow(2).mean().sqrt())
    base_emb_rms = float(stock.embed.pow(2).mean().sqrt())
    score_rms = float((R_sp["content"][:, S_st_prim["tril"]] - R_st["content"][:, S_st_prim["tril"]]).pow(2).mean().sqrt())
    er_ge, _, er_med, er_min, er_max = ctrl_p(emb_rms_all, "emb_rms", two_sided=False)
    sr_ge, _, sr_med, sr_min, sr_max = ctrl_p(score_rms, "score_rms", two_sided=False)
    print(f"  embed RMS shift: all {emb_rms_all:.4f} ({100 * emb_rms_all / base_emb_rms:.2f}% of stock RMS {base_emb_rms:.4f}), "
          f"CH {emb_rms_ch:.4f}, signs {emb_rms_sp:.4f} | controls med {er_med:.4f} [{er_min:.4f}, {er_max:.4f}] ({er_ge}/{K_CTRL} >= sheet)")
    print(f"  pointer content-score RMS shift (nats): sheet {score_rms:.4f} | controls med {sr_med:.4f} [{sr_min:.4f}, {sr_max:.4f}] ({sr_ge}/{K_CTRL} >= sheet)")

    # ==================================================================================
    # VERDICT (rules from PREREG.md)
    # ==================================================================================
    hdr("VERDICT (preregistered rules from PREREG.md)")
    other_spec = [nm for nm, ok in (
        ("C1 exact-match", c1_spec),
        ("D2 soft mass", d2_mass_spec),
        ("D2 content adv", d2_cadv_spec),
        ("D3 cue argmax", d3_err_spec),
        ("D3 cue content adv", d3_cadv_spec),
    ) if ok]
    if d1_spec:
        verdict = "SUPPORTED"
    elif d1_bar or other_spec:
        verdict = "PARTIALLY SUPPORTED"
    else:
        verdict = "NO STRUCTURE"
    all_excluded = d1_excluded and d2_mass_excl and d2_cadv_excl and d3_err_excl and d3_cadv_excl
    print(f"D1 primary key number passed bar (>=2.0 pp raw & excess, CIs excl 0): {d1_bar}; sound-specific (p_ctrl<=0.05): {d1_spec}")
    print(f"other pointer tests passing bar & sound-specific: {other_spec or 'none'}")
    print(f"all sound-neighbor CIs strictly inside preregistered bars (excluded): {all_excluded}")
    print(f"PREREGISTERED VERDICT: {verdict}" + (" (decorative geometry for the pointer — effects excluded at preregistered scale)" if verdict == "NO STRUCTURE" and all_excluded else ""))

    if os.path.exists(os.path.join(RUN, "extra.py")):
        if RUN not in sys.path:
            sys.path.insert(0, RUN)
        import extra
        extra.run_exploratory(sys.modules["__main__"], stock, stripped, ids_st, SH, S_st_prim, R_st, R_sp, ctrl_specs, W_BOOT)

    # ==================================================================================
    # END & POST-RUN INTEGRITY CHECKS
    # ==================================================================================
    hdr("END & POST-RUN INTEGRITY")
    sha_post = file_sha()
    stock_still_ok = all(torch.equal(fresh_disk[k], stock.W[k]) for k in fresh_disk)
    print(f"weights sha256 post-run unchanged: {sha_post == EXPECTED_SHA} ({sha_post[:12]}...{sha_post[-5:]})")
    print(f"stock tensors in memory unchanged: {stock_still_ok}")
    print(f"runtime {time.time() - T0:.1f} s, peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB")
    if sha_post != EXPECTED_SHA or not stock_still_ok:
        blocked("post-run integrity check failed")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(file=sys.stdout)
        sys.exit(1)
