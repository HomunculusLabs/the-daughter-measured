"""D63 — Independent clean-room replication of D50 strip anchor and E2 anti-collision.

Preregistered in PREREG.md (frozen before execution; SHA-256 logged in output.txt).
Weights file ~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors is strictly
read-only and verified by SHA-256 before and after measurement.
CPU float64, torch.set_num_threads(1), no bytecode written.
"""
import hashlib
import json
import os
import resource
import sys
import time
import traceback

sys.dont_write_bytecode = True

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

torch.set_grad_enabled(False)
torch.set_num_threads(1)
sys.stdout.reconfigure(line_buffering=True)

T_START = time.time()
RUN_DIR = os.path.dirname(os.path.abspath(__file__))
LANE_DIR = os.path.dirname(os.path.dirname(RUN_DIR))
MODEL_ROOT = os.path.expanduser("~/Projects/daughter-eim1")
WEIGHTS_DIR = os.path.join(MODEL_ROOT, "weights", "daughter-eim1")
WEIGHTS_PATH = os.path.join(WEIGHTS_DIR, "model.safetensors")
CONFIG_PATH = os.path.join(WEIGHTS_DIR, "config.json")
SHEET_TSV_PATH = "Sources/descriptor-sheet/sheet.tsv"
PREREG_PATH = os.path.join(RUN_DIR, "PREREG.md")

EXPECTED_WEIGHTS_SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
DTYPE = torch.float64

# Preregistered corpus & evaluation parameters (matching D50)
N_POEMS = 400
FIRST_SEED = 50001
SEEDS = list(range(FIRST_SEED, FIRST_SEED + N_POEMS))
GEN_LEN = 80
TEMP = 0.85
T_PRIM = 20
K_CTRL = 20
CTRL_SEED_BASE = 50900
D15_PARTICLES = set("了呢啊呀嗎吧啦嘛也兮的著過麼")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def section(title):
    print("\n" + "=" * 96)
    print(title)
    print("=" * 96)


def rms_norm(x):
    return x / (x.pow(2).mean(dim=-1, keepdim=True) + 1e-6).sqrt()


class CleanDaughter:
    """Clean-room PyTorch implementation of the Daughter architecture directly from weights."""

    def __init__(self, weights_dict, config_obj):
        self.W = {k: v.to(dtype=DTYPE).clone() for k, v in weights_dict.items()}
        self.cfg = dict(config_obj["config"])
        self.vocab = list(config_obj["vocab"])
        self.char_to_id = {ch: idx for idx, ch in enumerate(self.vocab)}
        self.width = self.cfg["width"]
        self.half = self.width // 2
        self.inv_sqrt_d = self.width ** -0.5
        self.layers = self.cfg["layers"]
        self.heads = self.cfg["heads"]
        self.period = self.cfg["period"]
        self.n_vocab = self.cfg["vocab"]
        self.embed = (self.W["input.word"] + self.W["input.meaning"] @ self.W["descriptors"]).T.contiguous()
        self.unembed = (self.W["output.word"] + self.W["output.meaning"] @ self.W["descriptors"]).T.contiguous()

    def encode(self, text):
        return [self.char_to_id.get(ch, 1) for ch in text]

    def decode(self, ids):
        return "".join(self.vocab[i] for i in ids)

    def _causal_scores(self, h, prefix, pos_idx):
        """Return (raw_content_scores, full_causal_scores) of shape [B, T, T]."""
        T = h.shape[1]
        q = h @ self.W[f"{prefix}.q"].T
        k = h @ self.W[f"{prefix}.k"].T
        k_prev = F.pad(k[:, :-1, :self.half], (0, 0, 1, 0))
        k_shifted = torch.cat([k_prev, k[:, :, self.half:]], dim=-1)
        raw_content = (q @ k_shifted.transpose(1, 2)) * self.inv_sqrt_d
        total = raw_content + self.W[f"position.{pos_idx}"][:T, :T]
        mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=h.device))
        return raw_content, total.masked_fill(~mask, -torch.inf)

    def forward_full(self, ids):
        """Run full forward pass on ids [B, T <= 128].
        Returns dict with log_probs [B, T, V], copy [B, T, T], ptr_raw [B, T, T].
        """
        T = ids.shape[1]
        if T > self.period:
            raise ValueError(f"sequence length {T} exceeds period {self.period}")
        x = self.embed[ids]
        for l in range(self.layers):
            h = rms_norm(x)
            attn_out = torch.zeros_like(x)
            for head_i in range(self.heads):
                nm = f"layers.{l}.heads.{head_i}"
                _, sc = self._causal_scores(h, nm, head_i)
                w = sc.softmax(dim=-1)
                v = h @ self.W[f"{nm}.v"].T
                attn_out = attn_out + (w @ v) @ self.W[f"{nm}.o"].T
            x = x + attn_out
            mlp_h = (rms_norm(x) @ self.W[f"layers.{l}.first"].T).relu()
            x = x + mlp_h @ self.W[f"layers.{l}.second"].T
        h_final = rms_norm(x)
        vocab_logits = h_final @ self.unembed.T + self.W["bias"][:T]
        ptr_raw, ptr_scores = self._causal_scores(h_final, "pointer", self.heads)
        joint = torch.cat([vocab_logits, ptr_scores], dim=-1).softmax(dim=-1)
        p_vocab = joint[..., :self.n_vocab]
        p_copy = joint[..., self.n_vocab:]
        p_copied = torch.zeros_like(p_vocab).scatter_add_(2, ids[:, None, :].expand(-1, T, -1), p_copy)
        return dict(log_probs=(p_vocab + p_copied).log(), copy=p_copy, ptr_raw=ptr_raw)

    def generate_batch(self, seeds, prompt="~", n=GEN_LEN, temperature=TEMP):
        """KV-cached batched generation for len(prompt) + n <= period."""
        p_ids = self.encode(prompt)
        if len(p_ids) != 1 or n >= self.period:
            raise ValueError("generate_batch expects 1-char prompt and n < period")
        B = len(seeds)
        gens = [torch.Generator().manual_seed(s) for s in seeds]
        ids = torch.zeros((B, n + 1), dtype=torch.long)
        ids[:, 0] = p_ids[0]

        head_names = [f"layers.{l}.heads.{i}" for l in range(self.layers) for i in range(self.heads)]
        all_attn = head_names + ["pointer"]
        K_cache = {nm: torch.zeros((B, n, self.width), dtype=DTYPE) for nm in all_attn}
        V_cache = {nm: torch.zeros((B, n, self.width), dtype=DTYPE) for nm in head_names}
        K_prev = {nm: torch.zeros((B, self.half), dtype=DTYPE) for nm in all_attn}
        W_T = {k: v.T.contiguous() for k, v in self.W.items()}
        unembed_T = self.unembed.T.contiguous()

        def step_scores(h_t, nm, pos_idx, t):
            k_cur = h_t @ W_T[f"{nm}.k"]
            K_cache[nm][:, t, :self.half] = K_prev[nm]
            K_cache[nm][:, t, self.half:] = k_cur[:, self.half:]
            K_prev[nm] = k_cur[:, :self.half]
            q_cur = h_t @ W_T[f"{nm}.q"]
            dot = torch.bmm(K_cache[nm][:, :t + 1, :], q_cur.unsqueeze(-1)).squeeze(-1) * self.inv_sqrt_d
            return dot + self.W[f"position.{pos_idx}"][t, :t + 1]

        for t in range(n):
            x = self.embed[ids[:, t]]
            for l in range(self.layers):
                h = rms_norm(x)
                add = torch.zeros_like(x)
                for head_i in range(self.heads):
                    nm = f"layers.{l}.heads.{head_i}"
                    a = step_scores(h, nm, head_i, t).softmax(dim=-1)
                    V_cache[nm][:, t, :] = h @ W_T[f"{nm}.v"]
                    ctx = torch.bmm(a.unsqueeze(1), V_cache[nm][:, :t + 1, :]).squeeze(1)
                    add = add + ctx @ W_T[f"{nm}.o"]
                x = x + add
                act = (rms_norm(x) @ W_T[f"layers.{l}.first"]).relu()
                x = x + act @ W_T[f"layers.{l}.second"]
            h_f = rms_norm(x)
            v_logits = h_f @ unembed_T + self.W["bias"][t]
            p_scores = step_scores(h_f, "pointer", self.heads, t)
            joint = torch.cat([v_logits, p_scores], dim=-1).softmax(dim=-1)
            probs = joint[:, :self.n_vocab].scatter_add(1, ids[:, :t + 1], joint[:, self.n_vocab:])
            lp = probs.log()
            lp[:, 1] = -torch.inf  # mask ＊ (id 1)
            q_dist = (lp / temperature).softmax(dim=-1)
            for b in range(B):
                ids[b, t + 1] = int(torch.multinomial(q_dist[b], 1, generator=gens[b]))
        return ids


def make_variant(base_weights, config_obj, zero_row_indices=None):
    w_copy = {k: v.clone() for k, v in base_weights.items()}
    if zero_row_indices is not None:
        w_copy["descriptors"][zero_row_indices, :] = 0.0
    return CleanDaughter(w_copy, config_obj)


def recover_sound_sheet_from_weights(descriptors, vocab, sheet_tsv_path):
    """Independently invert row-centering + column-norm-0.5 transform on rows 96..127."""
    S = descriptors[96:128, :].to(DTYPE)  # [32, 384]
    # Identify sign tokens directly from row 127 (index 31): highest-value cluster
    r31 = S[31, :]
    max_r31 = float(r31.max())
    sp_ids = [i for i in range(len(vocab)) if float(r31[i]) > max_r31 - 1e-4]
    ch_ids = [i for i in range(len(vocab)) if i not in sp_ids]

    # Solve 2 * S^T @ rho + c = -||S||^2 for row-mean offset rho (since ||S + rho||^2 = 0.25)
    design = torch.cat([2.0 * S.T, torch.ones((len(vocab), 1), dtype=DTYPE)], dim=1)
    rhs = -(S.pow(2).sum(dim=0, keepdim=True).T)
    sol = torch.linalg.lstsq(design, rhs, driver="gelsd").solution[:, 0]
    rho = sol[:32]
    v = S + rho[:, None]  # column-normalized vectors of norm 0.5

    # Invert scaling for Chinese chars using row 31: F[31, ch] = 0 => u[31, ch] = -1/377
    u_ch = v[:, ch_ids] / (-377.0 * v[31, ch_ids])
    # Sum_{c in CH} u[r, c] = mu[r] for r = 0..30 (since F[r, 0] = 0 for sign 0)
    mu_est = u_ch.sum(dim=1, keepdim=True)
    F_ch = u_ch + mu_est
    F_ch[31, :] = 0.0

    sheet = torch.zeros((32, len(vocab)), dtype=DTYPE)
    sheet[:, ch_ids] = torch.round(F_ch * 100.0) / 100.0
    sheet[31, sp_ids] = 1.0

    # Forward-reconstruct S from recovered 2-decimal sheet to check inversion accuracy
    mu_fwd = (sheet[:, ch_ids].sum(dim=1, keepdim=True) + sheet[:, [sp_ids[0]]]) / 377.0
    centered = sheet - mu_fwd
    normed = 0.5 * centered / centered.norm(dim=0, keepdim=True)
    rebuilt = normed - normed.mean(dim=1, keepdim=True)
    recon_max_err = float((rebuilt - S).abs().max())

    # Cross-check against Sources/descriptor-sheet/sheet.tsv
    char_to_id = {ch: i for i, ch in enumerate(vocab)}
    tsv_sheet = torch.zeros((32, len(vocab)), dtype=DTYPE)
    with open(sheet_tsv_path, "r", encoding="utf8") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.rstrip("\n").split("\t")
            ch = "\n" if parts[0] == "⏎" else (" " if parts[0] == "␣" else parts[0])
            cid = char_to_id[ch]
            if len(parts) >= 4 and parts[3].strip():
                for item in parts[3].split():
                    r_str, v_str = item.split(":")
                    tsv_sheet[int(r_str) - 96, cid] = float(v_str)
    tsv_max_diff = float((sheet - tsv_sheet).abs().max())

    # Primary rhyme classes: 96..114 for unique 1.00 row, 115 for er (no 1.00), -1 for signs
    rhyme_cls = torch.full((len(vocab),), -1, dtype=torch.long)
    n_unique = 0
    er_chars = []
    for cid in ch_ids:
        ones = (sheet[:19, cid] == 1.0).nonzero(as_tuple=False).flatten().tolist()
        if len(ones) == 1:
            rhyme_cls[cid] = 96 + ones[0]
            n_unique += 1
        elif len(ones) == 0:
            rhyme_cls[cid] = 115
            er_chars.append(vocab[cid])
        else:
            raise RuntimeError(f"Character {vocab[cid]} has multiple 1.00 rhyme rows: {ones}")

    is_ch = torch.zeros(len(vocab), dtype=torch.bool)
    is_ch[ch_ids] = True
    is_sp = torch.zeros(len(vocab), dtype=torch.bool)
    is_sp[sp_ids] = True
    same_rhyme = (rhyme_cls[:, None] >= 0) & (rhyme_cls[:, None] == rhyme_cls[None, :])

    return dict(
        sheet=sheet,
        sp_ids=sp_ids,
        ch_ids=ch_ids,
        rhyme_cls=rhyme_cls,
        is_ch=is_ch,
        is_sp=is_sp,
        same_rhyme=same_rhyme,
        n_unique=n_unique,
        er_chars=er_chars,
        recon_max_err=recon_max_err,
        tsv_max_diff=tsv_max_diff,
    )


def build_induction_masks(ids_in, sh_info, t_start=T_PRIM):
    """Build exact-induction and cue-side (D3) masks for ids_in [N, T], queries t in t_start..T-1."""
    N, T = ids_in.shape
    M_T = T - t_start
    tril = torch.tril(torch.ones((T, T), dtype=torch.bool))[t_start:T, :T]  # [M_T, T]

    q_ids = ids_in[:, t_start:T]  # [N, M_T]
    prev_ids = torch.full_like(ids_in, -1)
    prev_ids[:, 1:] = ids_in[:, :-1]  # prev_ids[b, j] = ids_in[b, j-1] for j >= 1
    prev_valid = prev_ids >= 0
    prev_safe = prev_ids.clamp_min(0)

    M_exact = (prev_ids[:, None, :] == q_ids[:, :, None]) & tril[None, :, :]
    M_exact[:, :, 0] = False
    ind_mask = M_exact.any(dim=-1)  # [N, M_T]
    non_exact = (~M_exact) & tril[None, :, :]

    is_ch = sh_info["is_ch"]
    same_rhyme = sh_info["same_rhyme"]
    q_ch = is_ch[q_ids]  # [N, M_T]
    prev_ch = (is_ch[prev_safe] & prev_valid)[:, None, :].expand(N, M_T, T)

    cue_pool = non_exact & q_ch[:, :, None] & prev_ch
    cand_same = same_rhyme[q_ids[:, :, None], prev_safe[:, None, :]] & prev_valid[:, None, :]
    M_cue_rhyme = cue_pool & cand_same
    M_cue_other = cue_pool & (~cand_same)

    n_cue_r = M_cue_rhyme.sum(dim=-1).to(DTYPE)
    n_cue_o = M_cue_other.sum(dim=-1).to(DTYPE)
    elig_d3 = ind_mask & (n_cue_r >= 1) & (n_cue_o >= 1)

    return dict(
        N=N, T=T, t_start=t_start, M_T=M_T,
        tril=tril, q_ids=q_ids, prev_safe=prev_safe,
        q_ch=q_ch, M_exact=M_exact, non_exact=non_exact, ind_mask=ind_mask,
        M_cue_rhyme=M_cue_rhyme, M_cue_other=M_cue_other,
        n_cue_r=n_cue_r, n_cue_o=n_cue_o, elig_d3=elig_d3,
    )


def evaluate_pointer(model, ids_in, masks, pos2, batch_size=100):
    """Run forward in batches and return exact-match and D3 cue-side discrimination metrics."""
    copies_list, raw_list = [], []
    for chunk in ids_in.split(batch_size):
        out = model.forward_full(chunk)
        copies_list.append(out["copy"])
        raw_list.append(out["ptr_raw"])
    copies = torch.cat(copies_list, dim=0)
    ptr_raw = torch.cat(raw_list, dim=0)

    t0, T = masks["t_start"], masks["T"]
    tril = masks["tril"]
    C = copies[:, t0:T, :T]
    P_sub = pos2[t0:T, :T]
    n_valid = tril.sum(dim=-1, keepdim=True).to(DTYPE)[None, :, :]

    # Centered content score from log(copy) - position.2
    raw_from_copy = torch.where(tril[None], C.clamp_min(1e-300).log() - P_sub[None], 0.0)
    content = torch.where(tril[None], raw_from_copy - raw_from_copy.sum(dim=-1, keepdim=True) / n_valid, 0.0)

    # Independent check against direct q @ k^T / sqrt(width) centered
    raw_direct = torch.where(tril[None], ptr_raw[:, t0:T, :T], 0.0)
    content_direct = torch.where(tril[None], raw_direct - raw_direct.sum(dim=-1, keepdim=True) / n_valid, 0.0)
    score_identity_err = float((content - content_direct).abs().max())

    j_star = torch.where(tril[None], C, -1.0).argmax(dim=-1)
    hit = masks["M_exact"].gather(-1, j_star.unsqueeze(-1)).squeeze(-1)

    ind = masks["ind_mask"]
    q_ch = masks["q_ch"]
    n_ind = int(ind.sum())
    n_hit = int((ind & hit).sum())
    n_ind_ch = int((ind & q_ch).sum())
    n_hit_ch = int((ind & q_ch & hit).sum())
    n_ind_sp = int((ind & (~q_ch)).sum())
    n_hit_sp = int((ind & (~q_ch) & hit).sum())

    c_rhyme = torch.where(masks["M_cue_rhyme"], content, 0.0).sum(dim=-1) / masks["n_cue_r"].clamp_min(1.0)
    c_other = torch.where(masks["M_cue_other"], content, 0.0).sum(dim=-1) / masks["n_cue_o"].clamp_min(1.0)
    adv = c_rhyme - c_other

    return dict(
        content=content,
        adv=adv,
        score_identity_err=score_identity_err,
        n_ind=n_ind, n_hit=n_hit, rate_all=n_hit / n_ind,
        n_ind_ch=n_ind_ch, n_hit_ch=n_hit_ch, rate_ch=n_hit_ch / n_ind_ch,
        n_ind_sp=n_ind_sp, n_hit_sp=n_hit_sp, rate_sp=n_hit_sp / n_ind_sp,
        d3_all=float(adv[masks["elig_d3"]].mean()),
    )


def cosine_similarity_matrix(M_cols):
    """M_cols: [D, V] -> [V, V] cosine matrix across columns."""
    norms = M_cols.norm(dim=0, keepdim=True).clamp_min(1e-12)
    U = M_cols / norms
    return U.T @ U


def pointer_first_half_bilinear(E_rows, W_q, W_k):
    """E_rows: [V, 128] -> [V, V] matrix of (rms_norm(E) @ Wq.T)[:, :64] @ (rms_norm(E) @ Wk.T)[:, :64].T / sqrt(128)."""
    H = rms_norm(E_rows)
    half = W_q.shape[0] // 2
    scale = W_q.shape[0] ** -0.5
    Q1 = (H @ W_q.T)[:, :half]
    K1 = (H @ W_k.T)[:, :half]
    return (Q1 @ K1.T) * scale


def eval_pairwise_on_d3(M, masks):
    """Average M[q_id, prev_id] over cue_rhyme vs cue_other on the exact elig_d3 events."""
    q_exp = masks["q_ids"][:, :, None]
    p_exp = masks["prev_safe"][:, None, :]
    vals = M[q_exp, p_exp]
    vr = torch.where(masks["M_cue_rhyme"], vals, 0.0).sum(dim=-1) / masks["n_cue_r"].clamp_min(1.0)
    vo = torch.where(masks["M_cue_other"], vals, 0.0).sum(dim=-1) / masks["n_cue_o"].clamp_min(1.0)
    ed3 = masks["elig_d3"]
    r_mean = float(vr[ed3].mean())
    o_mean = float(vo[ed3].mean())
    d_mean = float((vr - vo)[ed3].mean())
    return r_mean, o_mean, d_mean


def eval_pairwise_unweighted(M, ch_ids, same_rhyme):
    """Unweighted average over all 376 x 375 distinct Chinese character pairs."""
    ch_t = torch.tensor(ch_ids, dtype=torch.long)
    sub = M[ch_t][:, ch_t]
    sr = same_rhyme[ch_t][:, ch_t]
    off = ~torch.eye(len(ch_ids), dtype=torch.bool)
    m_sr = sr & off
    m_dr = (~sr) & off
    r_mean = float(sub[m_sr].mean())
    o_mean = float(sub[m_dr].mean())
    return r_mean, o_mean, r_mean - o_mean, int(m_sr.sum()), int(m_dr.sum())


def main():
    section("CARD D63 — INDEPENDENT REPLICATION OF D50 STRIP ANCHOR & E2 ANTI-COLLISION")
    print(f"run_dir: {RUN_DIR}")
    print(f"reference_run: runs/20261225-neon1-D50")
    print("path_note: prompt named 20261225-wave7-D50 (absent on disk); unique D50 run on disk is 20261225-neon1-D50")

    # ------------------------------------------------------------------
    # Pre-measurement Integrity Gates (G1 - G4)
    # ------------------------------------------------------------------
    section("PRE-MEASUREMENT INTEGRITY GATES (G1 - G4)")
    gates_ok = True

    # G1: Weights SHA-256 and threads
    sha_pre = sha256_file(WEIGHTS_PATH)
    n_threads = torch.get_num_threads()
    g1_ok = (sha_pre == EXPECTED_WEIGHTS_SHA) and (n_threads == 1)
    print(f"G1 weights_sha256_pre : {sha_pre}  (match={sha_pre == EXPECTED_WEIGHTS_SHA})")
    print(f"G1 torch_num_threads  : {n_threads}  dtype={DTYPE}  PASS={g1_ok}")
    gates_ok &= g1_ok

    # G2: PREREG freeze hash
    prereg_sha = sha256_file(PREREG_PATH)
    g2_ok = os.path.isfile(PREREG_PATH) and len(prereg_sha) == 64
    print(f"G2 prereg_sha256      : {prereg_sha}  PASS={g2_ok}")
    gates_ok &= g2_ok

    # Load raw weights & config directly from disk
    with open(CONFIG_PATH, "r", encoding="utf8") as f:
        config_obj = json.load(f)
    raw_weights_disk = {k: v.to(dtype=DTYPE) for k, v in load_file(WEIGHTS_PATH).items()}
    vocab = config_obj["vocab"]
    char_to_id = {ch: i for i, ch in enumerate(vocab)}

    # G3: Independent sound-sheet recovery from W["descriptors"][96:128]
    sh_info = recover_sound_sheet_from_weights(raw_weights_disk["descriptors"], vocab, SHEET_TSV_PATH)
    expected_sp = set("~＊。，？！\n ")
    got_sp = {vocab[i] for i in sh_info["sp_ids"]}
    g3_ok = (
        sh_info["recon_max_err"] < 1e-6
        and sh_info["tsv_max_diff"] < 1e-9
        and len(sh_info["sp_ids"]) == 8
        and got_sp == expected_sp
        and len(sh_info["ch_ids"]) == 376
        and sh_info["n_unique"] == 372
        and len(sh_info["er_chars"]) == 4
    )
    print(
        f"G3 sound_sheet_recovery: recon_err={sh_info['recon_max_err']:.2e} (<1e-6), "
        f"vs_sheet_tsv_diff={sh_info['tsv_max_diff']:.2e} (<1e-9), "
        f"signs={len(sh_info['sp_ids'])}, CH={len(sh_info['ch_ids'])}, "
        f"unique_1.00={sh_info['n_unique']}, er={len(sh_info['er_chars'])} ({''.join(sh_info['er_chars'])})  PASS={g3_ok}"
    )
    gates_ok &= g3_ok

    # G4: Clean-room model vs canonical Daughter.load() + mutation receipt
    stock = make_variant(raw_weights_disk, config_obj, zero_row_indices=None)
    stripped = make_variant(raw_weights_disk, config_obj, zero_row_indices=slice(96, 128))
    no_rhymes = make_variant(raw_weights_disk, config_obj, zero_row_indices=slice(96, 115))
    no_rest = make_variant(raw_weights_disk, config_obj, zero_row_indices=slice(115, 128))

    # Mutation receipt against raw disk tensors
    changed_tensors = [k for k in raw_weights_disk if not torch.equal(raw_weights_disk[k], stripped.W[k])]
    diff_mask = raw_weights_disk["descriptors"] != stripped.W["descriptors"]
    changed_rows = diff_mask.any(dim=1).nonzero(as_tuple=False).flatten().tolist()
    all_zero_96_127 = bool((stripped.W["descriptors"][96:128, :] == 0.0).all())
    stock_eq_disk = all(torch.equal(raw_weights_disk[k], stock.W[k]) for k in raw_weights_disk)

    # Cross-check CleanDaughter against canonical tools/common.py Daughter.load()
    if LANE_DIR not in sys.path:
        sys.path.insert(0, LANE_DIR)
    from tools.common import load as load_canonical  # noqa: E402
    canon = load_canonical(threads=1)

    probe_seeds = [1, 2, 3, 50001, 50002, 50003, 50004, 50005]
    clean_batch_ids = stock.generate_batch(probe_seeds, prompt="~", n=GEN_LEN, temperature=TEMP)
    clean_strs = [stock.decode(row.tolist()) for row in clean_batch_ids]
    canon_strs = [canon.generate("~", GEN_LEN, temperature=TEMP, seed=s) for s in probe_seeds]
    n_gen_match = sum(a == b for a, b in zip(clean_strs, canon_strs))

    # Forward numerical equivalence on probe batch
    c_cache = {}
    lp_canon = canon.forward(clean_batch_ids[:, :GEN_LEN], c_cache)
    out_clean = stock.forward_full(clean_batch_ids[:, :GEN_LEN])
    max_lp_diff = float((out_clean["log_probs"] - lp_canon).abs().max())
    max_copy_diff = float((out_clean["copy"] - c_cache["copy"]).abs().max())

    # Verify stripped differs from stock on probe seeds 1..3
    strip_probe_ids = stripped.generate_batch([1, 2, 3], prompt="~", n=GEN_LEN, temperature=TEMP)
    n_strip_diff = sum(
        stripped.decode(strip_probe_ids[i].tolist()) != clean_strs[i]
        for i in range(3)
    )

    g4_ok = (
        changed_tensors == ["descriptors"]
        and changed_rows == list(range(96, 128))
        and int(diff_mask.sum()) == 12288
        and all_zero_96_127
        and stock_eq_disk
        and n_gen_match == len(probe_seeds)
        and max_lp_diff <= 1e-12
        and max_copy_diff <= 1e-12
        and n_strip_diff >= 1
    )
    print(
        f"G4 mutation_receipt   : changed_tensors={changed_tensors}, rows={changed_rows[0]}..{changed_rows[-1]} "
        f"({len(changed_rows)} rows, {int(diff_mask.sum())}/{diff_mask.numel()} entries), all_zero={all_zero_96_127}, stock_untouched={stock_eq_disk}"
    )
    print(
        f"G4 clean_vs_canonical : probe_gen_match={n_gen_match}/{len(probe_seeds)}, "
        f"max_lp_diff={max_lp_diff:.2e}, max_copy_diff={max_copy_diff:.2e}, strip_live_diff={n_strip_diff}/3  PASS={g4_ok}"
    )
    gates_ok &= g4_ok

    if not gates_ok:
        print("\nFINAL VERDICT: FAILED (pre-measurement integrity gate failed)")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Generate Fixed Matched Stock Corpus (N=400, seeds 50001..50400)
    # ------------------------------------------------------------------
    section("CORPUS GENERATION — 400 STOCK POEMS (seeds 50001..50400, n=80, temp=0.85)")
    chunks = []
    for start in range(0, N_POEMS, 100):
        chunks.append(stock.generate_batch(SEEDS[start:start + 100], prompt="~", n=GEN_LEN, temperature=TEMP))
    ids_stock = torch.cat(chunks, dim=0)  # [400, 81]
    ids_in = ids_stock[:, :GEN_LEN]       # [400, 80]
    corpus_sha = hashlib.sha256(ids_stock.numpy().tobytes() if hasattr(ids_stock, "numpy") else bytes(ids_stock.flatten().tolist())).hexdigest() if False else hashlib.sha256(
        ",".join(str(x) for x in ids_stock.flatten().tolist()).encode("ascii")
    ).hexdigest()
    print(f"generated_shape       : {tuple(ids_stock.shape)} (input prefix {tuple(ids_in.shape)})")
    print(f"corpus_ids_sha256     : {corpus_sha}")

    # Build induction and D3 masks on matched stock text (t = 20..79)
    masks = build_induction_masks(ids_in, sh_info, t_start=T_PRIM)
    pos2 = raw_weights_disk["position.2"]

    # Evaluate stock, stripped, no_rhymes, no_rest
    res_stock = evaluate_pointer(stock, ids_in, masks, pos2)
    res_strip = evaluate_pointer(stripped, ids_in, masks, pos2)
    res_nrhy = evaluate_pointer(no_rhymes, ids_in, masks, pos2)
    res_nrst = evaluate_pointer(no_rest, ids_in, masks, pos2)

    score_id_ok = (res_stock["score_identity_err"] <= 1e-11) and (res_strip["score_identity_err"] <= 1e-11)
    print(
        f"G4b score_identity_err: stock={res_stock['score_identity_err']:.2e}, "
        f"stripped={res_strip['score_identity_err']:.2e} (limit 1e-11)  PASS={score_id_ok}"
    )
    gates_ok &= score_id_ok

    # 20 norm-matched random tag-row controls (D15/D28/D50 exact seed rule: 50900 + k)
    tags_block = raw_weights_disk["descriptors"][:96, :]
    snd_block = raw_weights_disk["descriptors"][96:128, :]
    goal_norm2 = float(snd_block.pow(2).sum())
    tag_row_norm2 = tags_block.pow(2).sum(dim=1)

    ctrl_delta_exact_ch = []
    ctrl_delta_d3_all = []
    for k in range(K_CTRL):
        g = torch.Generator().manual_seed(CTRL_SEED_BASE + k)
        order = torch.randperm(96, generator=g)
        m_rows = int((tag_row_norm2[order].cumsum(0) - goal_norm2).abs().argmin()) + 1
        rows = sorted(order[:m_rows].tolist())
        c_mod = make_variant(raw_weights_disk, config_obj, zero_row_indices=rows)
        c_res = evaluate_pointer(c_mod, ids_in, masks, pos2)
        ctrl_delta_exact_ch.append(100.0 * (c_res["rate_ch"] - res_stock["rate_ch"]))
        ctrl_delta_d3_all.append(c_res["d3_all"] - res_stock["d3_all"])

    # ------------------------------------------------------------------
    # PHASE 1 — ANCHOR
    # ------------------------------------------------------------------
    section("PHASE 1 — ANCHOR (D50 STRIP RESULT: EXACT-MATCH & POINTER DISCRIMINATION)")

    # A1: Exact-match rates
    st_ch_pct = 100.0 * res_stock["rate_ch"]
    sp_ch_pct = 100.0 * res_strip["rate_ch"]
    d_ch_pp = sp_ch_pct - st_ch_pct
    d_nrhy_ch_pp = 100.0 * (res_nrhy["rate_ch"] - res_stock["rate_ch"])
    d_nrst_ch_pp = 100.0 * (res_nrst["rate_ch"] - res_stock["rate_ch"])

    st_all_pct = 100.0 * res_stock["rate_all"]
    sp_all_pct = 100.0 * res_strip["rate_all"]
    d_all_pp = sp_all_pct - st_all_pct

    st_sp_pct = 100.0 * res_stock["rate_sp"]
    sp_sp_pct = 100.0 * res_strip["rate_sp"]
    d_sp_pp = sp_sp_pct - st_sp_pct

    ctrl_ch_ge = sum(abs(v) >= abs(d_ch_pp) - 1e-12 for v in ctrl_delta_exact_ch)
    ctrl_ch_med = sorted(ctrl_delta_exact_ch)[len(ctrl_delta_exact_ch) // 2]

    a1_checks = [
        ("n_ind_ch == 10828", res_stock["n_ind_ch"] == 10828, f"{res_stock['n_ind_ch']} vs 10828"),
        ("stock_ch_pct == 81.188 (±0.001)", abs(st_ch_pct - 81.188) <= 0.001, f"{st_ch_pct:.6f}% vs 81.188%"),
        ("stripped_ch_pct == 79.313 (±0.001)", abs(sp_ch_pct - 79.313) <= 0.001, f"{sp_ch_pct:.6f}% vs 79.313%"),
        ("delta_exact_ch == -1.875 pp (±0.001)", abs(d_ch_pp - (-1.875)) <= 0.001, f"{d_ch_pp:+.6f} pp vs -1.875 pp"),
        ("n_ind_all == 17370", res_stock["n_ind"] == 17370, f"{res_stock['n_ind']} vs 17370"),
        ("stock_hits_all == 14106", res_stock["n_hit"] == 14106, f"{res_stock['n_hit']} vs 14106"),
        ("stripped_hits_all == 13932", res_strip["n_hit"] == 13932, f"{res_strip['n_hit']} vs 13932"),
        ("n_ind_sp == 6542", res_stock["n_ind_sp"] == 6542, f"{res_stock['n_ind_sp']} vs 6542"),
        ("delta_exact_sp == +0.443 pp (±0.001)", abs(d_sp_pp - 0.443) <= 0.001, f"{d_sp_pp:+.6f} pp vs +0.443 pp"),
        ("no_rhymes_ch == -1.330 pp (±0.001)", abs(d_nrhy_ch_pp - (-1.330)) <= 0.001, f"{d_nrhy_ch_pp:+.6f} pp vs -1.330 pp"),
        ("no_rest_ch == -0.646 pp (±0.001)", abs(d_nrst_ch_pp - (-0.646)) <= 0.001, f"{d_nrst_ch_pp:+.6f} pp vs -0.646 pp"),
    ]
    a1_pass = all(ok for _, ok, _ in a1_checks)

    print("A1. Pointer exact-match performance change (matched 400 stock poems, t=20..79):")
    print(f"  Chinese queries (n={res_stock['n_ind_ch']:,}): stock {st_ch_pct:.3f}% ({res_stock['n_hit_ch']:,}/{res_stock['n_ind_ch']:,}) -> stripped {sp_ch_pct:.3f}% ({res_strip['n_hit_ch']:,}/{res_strip['n_ind_ch']:,}) | delta {d_ch_pp:+.3f} pp (exact {d_ch_pp:+.6f} pp)")
    print(f"    row-block split (CH): rhymes-only (96-114) {d_nrhy_ch_pp:+.3f} pp | rest-only (115-127) {d_nrst_ch_pp:+.3f} pp")
    print(f"    vs 20 norm-matched tag controls: median {ctrl_ch_med:+.3f} pp [{min(ctrl_delta_exact_ch):+.3f}, {max(ctrl_delta_exact_ch):+.3f}], |ctrl|>=|sheet|: {ctrl_ch_ge}/20")
    print(f"  All queries     (n={res_stock['n_ind']:,}): stock {st_all_pct:.2f}% ({res_stock['n_hit']:,}/{res_stock['n_ind']:,}) -> stripped {sp_all_pct:.2f}% ({res_strip['n_hit']:,}/{res_strip['n_ind']:,}) | delta {d_all_pp:+.2f} pp")
    print(f"  Sign queries    (n={res_stock['n_ind_sp']:,}): stock {st_sp_pct:.3f}% ({res_stock['n_hit_sp']:,}/{res_stock['n_ind_sp']:,}) -> stripped {sp_sp_pct:.3f}% ({res_strip['n_hit_sp']:,}/{res_strip['n_ind_sp']:,}) | delta {d_sp_pp:+.3f} pp")
    for lbl, ok, detail in a1_checks:
        print(f"    [{'PASS' if ok else 'FAIL'}] A1 {lbl}: {detail}")

    # A2: Cue-side pointer discrimination (D3 & E1 subsets)
    ed3 = masks["elig_d3"]
    q_rcls = sh_info["rhyme_cls"][masks["q_ids"]]
    part_ids = {char_to_id[c] for c in D15_PARTICLES}
    is_part = torch.tensor([i in part_ids for i in range(len(vocab))], dtype=torch.bool)
    q_part = is_part[masks["q_ids"]]

    m_all = ed3
    m_row97 = ed3 & (q_rcls == 97)
    m_ex97 = ed3 & (q_rcls != 97)
    m_ex_part = ed3 & (~q_part)
    m_ex97_part = ed3 & (q_rcls != 97) & (~q_part)

    def subset_d3(mask):
        n_e = int(mask.sum())
        va = float(res_stock["adv"][mask].mean())
        vb = float(res_strip["adv"][mask].mean())
        return n_e, va, vb, vb - va

    n_d3, d3_st, d3_sp, d3_del = subset_d3(m_all)
    n_97, r97_st, r97_sp, r97_del = subset_d3(m_row97)
    n_ex97, ex97_st, ex97_sp, ex97_del = subset_d3(m_ex97)
    n_exp, exp_st, exp_sp, exp_del = subset_d3(m_ex_part)
    n_ex97p, ex97p_st, ex97p_sp, ex97p_del = subset_d3(m_ex97_part)

    d3_nrhy_del = res_nrhy["d3_all"] - res_stock["d3_all"]
    d3_nrst_del = res_nrst["d3_all"] - res_stock["d3_all"]

    ctrl_d3_ge = sum(abs(v) >= abs(d3_del) - 1e-12 for v in ctrl_delta_d3_all)
    ctrl_d3_p = (1 + ctrl_d3_ge) / (1 + K_CTRL)
    ctrl_d3_med = sorted(ctrl_delta_d3_all)[len(ctrl_delta_d3_all) // 2]

    a2_checks = [
        ("n_d3 == 7822", n_d3 == 7822, f"{n_d3} vs 7822"),
        ("d3_all_stock == -0.1842 (±0.0001)", abs(d3_st - (-0.1842)) <= 0.0001, f"{d3_st:+.6f} vs -0.1842"),
        ("d3_all_stripped == -0.3394 (±0.0001)", abs(d3_sp - (-0.3394)) <= 0.0001, f"{d3_sp:+.6f} vs -0.3394"),
        ("d3_all_delta == -0.1552 (±0.0001)", abs(d3_del - (-0.1552)) <= 0.0001, f"{d3_del:+.6f} vs -0.1552"),
        ("n_excl97 == 4724", n_ex97 == 4724, f"{n_ex97} vs 4724"),
        ("d3_excl97_stock == -0.0775 (±0.0001)", abs(ex97_st - (-0.0775)) <= 0.0001, f"{ex97_st:+.6f} vs -0.0775"),
        ("d3_excl97_stripped == -0.3286 (±0.0001)", abs(ex97_sp - (-0.3286)) <= 0.0001, f"{ex97_sp:+.6f} vs -0.3286"),
        ("d3_excl97_delta == -0.2511 (±0.0001)", abs(ex97_del - (-0.2511)) <= 0.0001, f"{ex97_del:+.6f} vs -0.2511"),
        ("n_excl97_part == 4418", n_ex97p == 4418, f"{n_ex97p} vs 4418"),
        ("d3_excl97_part_stock == -0.0133 (±0.0001)", abs(ex97p_st - (-0.0133)) <= 0.0001, f"{ex97p_st:+.6f} vs -0.0133"),
        ("d3_excl97_part_stripped == -0.2616 (±0.0001)", abs(ex97p_sp - (-0.2616)) <= 0.0001, f"{ex97p_sp:+.6f} vs -0.2616"),
        ("d3_excl97_part_delta == -0.2483 (±0.0001)", abs(ex97p_del - (-0.2483)) <= 0.0001, f"{ex97p_del:+.6f} vs -0.2483"),
        ("d3_no_rhymes_delta == -0.1816 (±0.0001)", abs(d3_nrhy_del - (-0.1816)) <= 0.0001, f"{d3_nrhy_del:+.6f} vs -0.1816"),
        ("d3_no_rest_delta == +0.0276 (±0.0001)", abs(d3_nrst_del - 0.0276) <= 0.0001, f"{d3_nrst_del:+.6f} vs +0.0276"),
        ("d3_controls_ge == 0/20", ctrl_d3_ge == 0, f"{ctrl_d3_ge}/20 (p_ctrl={ctrl_d3_p:.4f})"),
    ]
    a2_pass = all(ok for _, ok, _ in a2_checks)

    print("\nA2. Pointer cue-side discrimination change (D3 / E1, nats):")
    print(f"  all elig_d3                   (n={n_d3:4d}): stock {d3_st:+.4f} -> stripped {d3_sp:+.4f} | delta {d3_del:+.4f} nats (exact {d3_del:+.6f})")
    print(f"  excluding row 97 (E1 -0.25)   (n={n_ex97:4d}): stock {ex97_st:+.4f} -> stripped {ex97_sp:+.4f} | delta {ex97_del:+.4f} nats (exact {ex97_del:+.6f})")
    print(f"  excl row 97 & particles (-0.25)(n={n_ex97p:4d}): stock {ex97p_st:+.4f} -> stripped {ex97p_sp:+.4f} | delta {ex97p_del:+.4f} nats (exact {ex97p_del:+.6f})")
    print(f"  row 97 only                   (n={n_97:4d}): stock {r97_st:+.4f} -> stripped {r97_sp:+.4f} | delta {r97_del:+.4f} nats")
    print(f"  excluding D15 particles       (n={n_exp:4d}): stock {exp_st:+.4f} -> stripped {exp_sp:+.4f} | delta {exp_del:+.4f} nats")
    print(f"  row-block split (all elig_d3) : rhymes-only (96-114) {d3_nrhy_del:+.4f} nats | rest-only (115-127) {d3_nrst_del:+.4f} nats")
    print(f"  vs 20 norm-matched controls   : median {ctrl_d3_med:+.4f} [{min(ctrl_delta_d3_all):+.4f}, {max(ctrl_delta_d3_all):+.4f}], |ctrl|>=|sheet|: {ctrl_d3_ge}/20 (p_ctrl={ctrl_d3_p:.4f})")

    neg_cls, pos_cls = 0, 0
    for rc in range(96, 116):
        rm = ed3 & (q_rcls == rc)
        cnt = int(rm.sum())
        if cnt < 20:
            continue
        if float((res_strip["adv"] - res_stock["adv"])[rm].mean()) < 0:
            neg_cls += 1
        else:
            pos_cls += 1
    print(f"  per-rhyme-class sign (n>=20)  : {neg_cls} negative, {pos_cls} positive of {neg_cls + pos_cls}")

    for lbl, ok, detail in a2_checks:
        print(f"    [{'PASS' if ok else 'FAIL'}] A2 {lbl}: {detail}")

    anchor_pass = gates_ok and a1_pass and a2_pass
    print(f"\nPHASE 1 ANCHOR RESULT: {'PASS' if anchor_pass else 'FAIL'} (gates={gates_ok}, A1={a1_pass}, A2={a2_pass})")

    # ------------------------------------------------------------------
    # PHASE 2 — REPLICATION (D50 E2 anti-collision from raw weights)
    # ------------------------------------------------------------------
    section("PHASE 2 — REPLICATION (D50 E2 ANTI-COLLISION DERIVED FROM WEIGHTS)")

    W_iw = raw_weights_disk["input.word"]          # [128, 384]
    W_im = raw_weights_disk["input.meaning"]       # [128, 128]
    W_desc = raw_weights_disk["descriptors"]       # [128, 384]
    W_pq = raw_weights_disk["pointer.q"]           # [128, 128]
    W_pk = raw_weights_disk["pointer.k"]           # [128, 128]

    E_tags = (W_im[:, :96] @ W_desc[:96, :]).T
    E_sound = (W_im[:, 96:128] @ W_desc[96:128, :]).T
    E_iword = W_iw.T
    E_stock = stock.embed
    E_strip = stripped.embed

    matrices = [
        ("tag cosine (rows 0-95)", cosine_similarity_matrix(W_desc[:96, :])),
        ("sound cosine (rows 96-127)", cosine_similarity_matrix(W_desc[96:128, :])),
        ("input.word cosine", cosine_similarity_matrix(W_iw)),
        ("full embed cosine (stock)", cosine_similarity_matrix(E_stock.T)),
        ("full embed cosine (stripped)", cosine_similarity_matrix(E_strip.T)),
        ("direct q_first.k_first (stock embed)", pointer_first_half_bilinear(E_stock, W_pq, W_pk)),
        ("direct q_first.k_first (stripped embed)", pointer_first_half_bilinear(E_strip, W_pq, W_pk)),
        ("direct q_first.k_first (input.word only)", pointer_first_half_bilinear(E_iword, W_pq, W_pk)),
        ("direct q_first.k_first (tags proj only)", pointer_first_half_bilinear(E_tags, W_pq, W_pk)),
        ("direct q_first.k_first (sound proj only)", pointer_first_half_bilinear(E_sound, W_pq, W_pk)),
    ]

    e2a_results = {}
    print("(a) On exact 7,822 elig_d3 poem events — mean(cue_rhyme) vs mean(cue_other):")
    for label, M in matrices:
        r_m, o_m, d_m = eval_pairwise_on_d3(M, masks)
        e2a_results[label] = (r_m, o_m, d_m)
        print(f"  {label:42s}: rhyme {r_m:+.4f}, other {o_m:+.4f}, diff {d_m:+.4f}  (exact diff {d_m:+.6f})")

    e2b_results = {}
    print("\n(b) Pure weights — unweighted across ALL 141,000 distinct Chinese char pairs (7,500 same-rhyme, 133,500 diff-rhyme):")
    for label, M in matrices:
        r_m, o_m, d_m, n_sr, n_dr = eval_pairwise_unweighted(M, sh_info["ch_ids"], sh_info["same_rhyme"])
        e2b_results[label] = (r_m, o_m, d_m, n_sr, n_dr)
        print(f"  {label:42s}: same-rhyme {r_m:+.4f}, diff-rhyme {o_m:+.4f}, diff {d_m:+.4f}  (n_sr={n_sr}, n_dr={n_dr})")

    # E2(c)-(d): Tag-confound checks
    tag_on = W_desc[:96, :] > (W_desc[:96, :].min(dim=1, keepdim=True).values + 0.05)
    shared_tags = tag_on.to(DTYPE).T @ tag_on.to(DTYPE)
    q_exp = masks["q_ids"][:, :, None]
    p_exp = masks["prev_safe"][:, None, :]
    st_pair = shared_tags[q_exp, p_exp]
    mean_st_r = float((torch.where(masks["M_cue_rhyme"], st_pair, 0.0).sum(dim=-1) / masks["n_cue_r"].clamp_min(1.0))[ed3].mean())
    mean_st_o = float((torch.where(masks["M_cue_other"], st_pair, 0.0).sum(dim=-1) / masks["n_cue_o"].clamp_min(1.0))[ed3].mean())
    print("\n(c)-(d) Tag-confound controls on elig_d3:")
    print(f"  mean shared binary tags: cue_rhyme {mean_st_r:.3f} vs cue_other {mean_st_o:.3f}")
    for t_label, cond in (("0 shared tags", st_pair == 0), (">=1 shared tags", st_pair >= 1)):
        mr = masks["M_cue_rhyme"] & cond
        mo = masks["M_cue_other"] & cond
        el = ed3 & (mr.sum(dim=-1) >= 1) & (mo.sum(dim=-1) >= 1)
        nr = mr.sum(dim=-1).to(DTYPE).clamp_min(1.0)
        no = mo.sum(dim=-1).to(DTYPE).clamp_min(1.0)
        a_st = (torch.where(mr, res_stock["content"], 0.0).sum(dim=-1) / nr - torch.where(mo, res_stock["content"], 0.0).sum(dim=-1) / no)[el]
        a_sp = (torch.where(mr, res_strip["content"], 0.0).sum(dim=-1) / nr - torch.where(mo, res_strip["content"], 0.0).sum(dim=-1) / no)[el]
        print(f"  stratified ({t_label:15s}, n={int(el.sum()):5d}): stock {float(a_st.mean()):+.4f}, stripped {float(a_sp.mean()):+.4f}, delta {float((a_sp - a_st).mean()):+.4f} nats")

    # Check Phase-2 preregistered targets
    snd_r, snd_o, snd_d = e2a_results["direct q_first.k_first (sound proj only)"]
    iwc_r, iwc_o, iwc_d = e2a_results["input.word cosine"]
    iwb_r, iwb_o, iwb_d = e2a_results["direct q_first.k_first (input.word only)"]

    snd_u_r, snd_u_o, snd_u_d, n_sr_chk, n_dr_chk = e2b_results["direct q_first.k_first (sound proj only)"]
    iwc_u_r, iwc_u_o, iwc_u_d, _, _ = e2b_results["input.word cosine"]
    iwb_u_r, iwb_u_o, iwb_u_d, _, _ = e2b_results["direct q_first.k_first (input.word only)"]

    p2a_checks = [
        ("sound_bleed_diff == +1.6312 (±0.0001)", abs(snd_d - 1.6312) <= 0.0001, f"{snd_d:+.6f} vs +1.6312"),
        ("sound_bleed_rhyme == +1.4945 (±0.0001)", abs(snd_r - 1.4945) <= 0.0001, f"{snd_r:+.6f} vs +1.4945"),
        ("sound_bleed_other == -0.1367 (±0.0001)", abs(snd_o - (-0.1367)) <= 0.0001, f"{snd_o:+.6f} vs -0.1367"),
        ("sound_bleed_unweighted_diff == +1.6596 (±0.0001)", abs(snd_u_d - 1.6596) <= 0.0001, f"{snd_u_d:+.6f} vs +1.6596"),
    ]
    p2a_pass = all(ok for _, ok, _ in p2a_checks)

    p2b_checks = [
        ("iword_cos_rhyme == -0.0451 (±0.0001)", abs(iwc_r - (-0.0451)) <= 0.0001, f"{iwc_r:+.6f} vs -0.0451"),
        ("iword_cos_other == -0.0036 (±0.0001)", abs(iwc_o - (-0.0036)) <= 0.0001, f"{iwc_o:+.6f} vs -0.0036"),
        ("iword_cos_diff == -0.0415 (±0.0001)", abs(iwc_d - (-0.0415)) <= 0.0001, f"{iwc_d:+.6f} vs -0.0415"),
        ("iword_bilin_rhyme == -0.1536 (±0.0001)", abs(iwb_r - (-0.1536)) <= 0.0001, f"{iwb_r:+.6f} vs -0.1536"),
        ("iword_bilin_other == +0.0742 (±0.0001)", abs(iwb_o - 0.0742) <= 0.0001, f"{iwb_o:+.6f} vs +0.0742"),
        ("iword_bilin_diff == -0.2277 (±0.0001)", abs(iwb_d - (-0.2277)) <= 0.0001, f"{iwb_d:+.6f} vs -0.2277"),
        ("iword_cos_unweighted_diff == -0.0133 (±0.0001)", abs(iwc_u_d - (-0.0133)) <= 0.0001, f"{iwc_u_d:+.6f} vs -0.0133"),
        ("iword_bilin_unweighted_diff == -0.0374 (±0.0001)", abs(iwb_u_d - (-0.0374)) <= 0.0001, f"{iwb_u_d:+.6f} vs -0.0374"),
        ("pair_counts == (7500, 133500)", (n_sr_chk == 7500 and n_dr_chk == 133500), f"({n_sr_chk}, {n_dr_chk}) vs (7500, 133500)"),
    ]
    p2b_pass = all(ok for _, ok, _ in p2b_checks)

    print("\nPhase-2 Preregistered Target Checks:")
    for lbl, ok, detail in p2a_checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] P2(a) {lbl}: {detail}")
    for lbl, ok, detail in p2b_checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] P2(b) {lbl}: {detail}")
    print(f"PHASE 2 P2(a) RESULT: {'PASS' if p2a_pass else 'FAIL'}")
    print(f"PHASE 2 P2(b) RESULT: {'PASS' if p2b_pass else 'FAIL'}")

    # ------------------------------------------------------------------
    # Verdict & Post-run Integrity
    # ------------------------------------------------------------------
    section("VERDICT & POST-RUN INTEGRITY")
    if not anchor_pass:
        verdict = "FAILED"
    elif p2a_pass and p2b_pass:
        verdict = "REPLICATED"
    elif p2a_pass or p2b_pass:
        verdict = "PARTIALLY"
    else:
        verdict = "FAILED (Phase 2)"

    sha_post = sha256_file(WEIGHTS_PATH)
    prereg_sha_post = sha256_file(PREREG_PATH)
    stock_still_clean = all(torch.equal(raw_weights_disk[k], stock.W[k]) for k in raw_weights_disk)
    post_ok = (sha_post == EXPECTED_WEIGHTS_SHA) and (prereg_sha_post == prereg_sha) and stock_still_clean
    if not post_ok:
        verdict = "FAILED"

    print(f"PREREG_SHA256         : {prereg_sha_post} (unchanged={prereg_sha_post == prereg_sha})")
    print(f"WEIGHTS_SHA256_POST   : {sha_post} (unchanged={sha_post == EXPECTED_WEIGHTS_SHA})")
    print(f"STOCK_MEM_UNCHANGED   : {stock_still_clean}")
    print(f"PHASE_1_ANCHOR        : {'PASS' if anchor_pass else 'FAIL'}")
    print(f"PHASE_2_P2A_BLEED     : {'PASS' if p2a_pass else 'FAIL'}")
    print(f"PHASE_2_P2B_IWORD     : {'PASS' if p2b_pass else 'FAIL'}")
    print(f"FINAL VERDICT         : {verdict}")
    print(f"runtime_sec           : {time.time() - T_START:.2f}")
    print(f"peak_rss_mb           : {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.1f}")

    if not post_ok:
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(file=sys.stdout)
        sys.exit(1)
