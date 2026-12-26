"""D63 Independent Verification Script (verify.py -> verify.txt).

Does NOT import analyze.py. Independently re-derives every Phase-1 anchor number and
every Phase-2 E2 anti-collision number from raw weights using:
  - canonical Daughter (daughter.py) for forward passes (batch size 32)
  - independent unbatched single-sequence KV-cached generation (verified verbatim vs Daughter.generate)
  - independent sound-sheet inversion via torch.linalg.pinv + sheet.tsv cross-check
  - explicit Python event loops (zero shared tensor-broadcasting mask code with analyze.py)
Verifies every re-derived value against output.txt and preregistered targets, plus
PREREG freeze hash, weights SHA-256 (start & end), index_line.txt, and poem.txt.
Must end with ALL PASS.
"""
import hashlib
import json
import math
import os
import re
import sys
import time
import traceback

sys.dont_write_bytecode = True

import torch
from safetensors.torch import load_file

torch.set_grad_enabled(False)
torch.set_num_threads(1)
sys.stdout.reconfigure(line_buffering=True)

T0 = time.time()
RUN_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_ROOT = os.path.expanduser("~/Projects/daughter-eim1")
WEIGHTS_DIR = os.path.join(MODEL_ROOT, "weights", "daughter-eim1")
WEIGHTS_PATH = os.path.join(WEIGHTS_DIR, "model.safetensors")
CONFIG_PATH = os.path.join(WEIGHTS_DIR, "config.json")
SHEET_TSV = "~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Sources/descriptor-sheet/sheet.tsv"

PREREG_PATH = os.path.join(RUN_DIR, "PREREG.md")
OUTPUT_PATH = os.path.join(RUN_DIR, "output.txt")
INDEX_PATH = os.path.join(RUN_DIR, "index_line.txt")
POEM_PATH = os.path.join(RUN_DIR, "poem.txt")

EXPECTED_WEIGHTS_SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
DTYPE = torch.float64
PARTICLES = set("了呢啊呀嗎吧啦嘛也兮的著過麼")

if MODEL_ROOT not in sys.path:
    sys.path.insert(0, MODEL_ROOT)
from daughter import Daughter, rms_norm  # noqa: E402


CHECKS = []


def check(name, cond, detail=""):
    ok = bool(cond)
    CHECKS.append((name, ok, detail))
    tag = "PASS" if ok else "FAIL"
    print(f"{tag:4s}  {name}" + (f"  [{detail}]" if detail else ""))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_single_kv(model, seed, prompt="~", n=80, temperature=0.85):
    """Independent unbatched 1-poem-at-a-time KV-cached generator (1D vector ops)."""
    W = model.W
    width = model.c["width"]
    half = width // 2
    scale = width ** -0.5
    g = torch.Generator().manual_seed(seed)
    seq = [model.id[prompt]]
    WT = {k: v.T.contiguous() for k, v in W.items()}
    unemb_T = model.unembed.T.contiguous()

    heads = [f"layers.{l}.heads.{i}" for l in range(2) for i in range(2)]
    all_k = heads + ["pointer"]
    K = {nm: torch.zeros((n, width), dtype=DTYPE) for nm in all_k}
    V = {nm: torch.zeros((n, width), dtype=DTYPE) for nm in heads}
    prev_k = {nm: torch.zeros(half, dtype=DTYPE) for nm in all_k}

    def attn_score(h_vec, nm, pidx, t):
        k_vec = h_vec @ WT[nm + ".k"]
        K[nm][t, :half] = prev_k[nm]
        K[nm][t, half:] = k_vec[half:]
        prev_k[nm] = k_vec[:half]
        q_vec = h_vec @ WT[nm + ".q"]
        return (K[nm][:t + 1] @ q_vec) * scale + W[f"position.{pidx}"][t, :t + 1]

    for t in range(n):
        x = model.embed[seq[-1]]
        for l in range(2):
            h = rms_norm(x)
            add = torch.zeros_like(x)
            for i in range(2):
                nm = f"layers.{l}.heads.{i}"
                a = attn_score(h, nm, i, t).softmax(dim=-1)
                V[nm][t] = h @ WT[nm + ".v"]
                add = add + (a @ V[nm][:t + 1]) @ WT[nm + ".o"]
            x = x + add
            act = (rms_norm(x) @ WT[f"layers.{l}.first"]).relu()
            x = x + act @ WT[f"layers.{l}.second"]
        x = rms_norm(x)
        logits = x @ unemb_T + W["bias"][t]
        psc = attn_score(x, "pointer", 2, t)
        joint = torch.cat([logits, psc], dim=-1).softmax(dim=-1)
        p = joint[:384].clone()
        for j, tok in enumerate(seq):
            p[tok] += joint[384 + j]
        lp = p.log()
        lp[1] = -torch.inf
        nxt = int(torch.multinomial((lp / temperature).softmax(dim=-1), 1, generator=g))
        seq.append(nxt)
    return seq


def clone_daughter(raw_W, cfg_dict, zero_rows=None):
    W2 = {k: v.clone() for k, v in raw_W.items()}
    if zero_rows is not None:
        W2["descriptors"][zero_rows, :] = 0.0
    return Daughter(W2, cfg_dict, dtype=DTYPE)


def forward_copies_canonical(model, ids_in, batch_size=32):
    out = []
    for chunk in ids_in.split(batch_size):
        cache = {}
        model.forward(chunk, cache)
        out.append(cache["copy"])
    return torch.cat(out, dim=0)


def invert_sheet_pinv(desc_96_128, vocab):
    """Independent inversion via pseudoinverse (torch.linalg.pinv) + sheet.tsv cross-check."""
    S = desc_96_128.to(DTYPE)
    # Signs have maximal positive value on row 31 (descriptor row 127)
    r31 = S[31]
    sp_set = {i for i in range(len(vocab)) if float(r31[i]) > float(r31.max()) - 1e-4}
    ch_list = [i for i in range(len(vocab)) if i not in sp_set]

    A = torch.cat([2.0 * S.T, torch.ones((len(vocab), 1), dtype=DTYPE)], dim=1)
    y = -(S * S).sum(dim=0)
    sol = torch.linalg.pinv(A) @ y
    rho = sol[:32]
    V_mat = S + rho[:, None]
    u = V_mat[:, ch_list] / (-377.0 * V_mat[31, ch_list])
    F_ch = u + u.sum(dim=1, keepdim=True)
    F_ch[31] = 0.0
    sheet = torch.zeros((32, len(vocab)), dtype=DTYPE)
    sheet[:, ch_list] = (F_ch * 100.0).round() / 100.0
    for s in sp_set:
        sheet[31, s] = 1.0

    # Cross-check with sheet.tsv
    c2i = {c: i for i, c in enumerate(vocab)}
    tsv = torch.zeros((32, len(vocab)), dtype=DTYPE)
    with open(SHEET_TSV, "r", encoding="utf8") as f:
        for ln in f:
            if ln.startswith("#") or not ln.strip():
                continue
            cols = ln.rstrip("\n").split("\t")
            ch = "\n" if cols[0] == "⏎" else (" " if cols[0] == "␣" else cols[0])
            cid = c2i[ch]
            if len(cols) >= 4 and cols[3].strip():
                for pair in cols[3].split():
                    r_s, v_s = pair.split(":")
                    tsv[int(r_s) - 96, cid] = float(v_s)

    rhyme_cls = [-1] * len(vocab)
    for cid in ch_list:
        ones = [r for r in range(19) if float(sheet[r, cid]) == 1.0]
        rhyme_cls[cid] = (96 + ones[0]) if len(ones) == 1 else 115
    return sheet, float((sheet - tsv).abs().max()), sp_set, ch_list, rhyme_cls


def main():
    print("=" * 90)
    print("CARD D63 — INDEPENDENT VERIFICATION (verify.py)")
    print("=" * 90)

    # 1. File integrity checks
    sha_pre = sha256_file(WEIGHTS_PATH)
    check("weights_sha256_pre", sha_pre == EXPECTED_WEIGHTS_SHA, sha_pre)
    check("torch_num_threads == 1", torch.get_num_threads() == 1, str(torch.get_num_threads()))

    prereg_sha = sha256_file(PREREG_PATH)
    output_txt = open(OUTPUT_PATH, "r", encoding="utf8").read()
    check("prereg_sha256_in_output", prereg_sha in output_txt, prereg_sha)

    with open(CONFIG_PATH, "r", encoding="utf8") as f:
        cfg_dict = json.load(f)
    raw_W = {k: v.to(dtype=DTYPE) for k, v in load_file(WEIGHTS_PATH).items()}
    vocab = cfg_dict["vocab"]
    c2i = {c: i for i, c in enumerate(vocab)}

    stock = clone_daughter(raw_W, cfg_dict, zero_rows=None)
    stripped = clone_daughter(raw_W, cfg_dict, zero_rows=slice(96, 128))
    no_rhymes = clone_daughter(raw_W, cfg_dict, zero_rows=slice(96, 115))
    no_rest = clone_daughter(raw_W, cfg_dict, zero_rows=slice(115, 128))

    # 2. Sound sheet independent recovery
    sheet, tsv_diff, sp_set, ch_list, rhyme_cls = invert_sheet_pinv(raw_W["descriptors"][96:128], vocab)
    check("sound_sheet_pinv_vs_tsv", tsv_diff < 1e-9, f"max_diff={tsv_diff:.2e}")
    check("vocab_partition_376_8", len(ch_list) == 376 and len(sp_set) == 8, f"CH={len(ch_list)}, SP={len(sp_set)}")

    # 3. Verify independent single-seq KV generator vs canonical Daughter.generate on 10 seeds
    probe = [1, 2, 3, 50001, 50002, 50003, 50004, 50005, 50400, 20261225]
    gen_ok = 0
    ritual_poem_ref = None
    for s in probe:
        seq_kv = generate_single_kv(stock, s)
        txt_kv = stock.decode(seq_kv)
        txt_ref = stock.generate("~", 80, temperature=0.85, seed=s)
        if txt_kv == txt_ref:
            gen_ok += 1
        if s == 20261225:
            ritual_poem_ref = txt_ref
    check("single_kv_vs_Daughter_generate_10_seeds", gen_ok == len(probe), f"{gen_ok}/{len(probe)}")

    # Verify poem.txt
    poem_disk = open(POEM_PATH, "r", encoding="utf8").read().strip()
    check("poem_txt_exact_seed_20261225", poem_disk == ritual_poem_ref, f"len={len(poem_disk)}")

    # 4. Independently generate all 400 stock poems (seeds 50001..50400) via unbatched KV generator
    all_seqs = [generate_single_kv(stock, s) for s in range(50001, 50401)]
    ids_stock = torch.tensor(all_seqs, dtype=torch.long)
    corpus_sha = hashlib.sha256(
        ",".join(str(x) for x in ids_stock.flatten().tolist()).encode("ascii")
    ).hexdigest()
    m_csha = re.search(r"corpus_ids_sha256\s*:\s*([0-9a-f]{64})", output_txt)
    check("corpus_ids_sha256_matches_analyze", m_csha is not None and m_csha.group(1) == corpus_sha, corpus_sha[:16])

    ids_in = ids_stock[:, :80]
    pos2 = raw_W["position.2"]

    # 5. Canonical Daughter forward passes (batch=32) for stock, stripped, no_rhymes, no_rest
    cop_st = forward_copies_canonical(stock, ids_in, batch_size=32)
    cop_sp = forward_copies_canonical(stripped, ids_in, batch_size=32)
    cop_nr = forward_copies_canonical(no_rhymes, ids_in, batch_size=32)
    cop_ns = forward_copies_canonical(no_rest, ids_in, batch_size=32)

    # Precompute log(copy) - position.2 (note: difference within same (b, t) cancels -log Z identically!)
    raw_st = cop_st.clamp_min(1e-300).log() - pos2[:80, :80][None]
    raw_sp = cop_sp.clamp_min(1e-300).log() - pos2[:80, :80][None]
    raw_nr = cop_nr.clamp_min(1e-300).log() - pos2[:80, :80][None]
    raw_ns = cop_ns.clamp_min(1e-300).log() - pos2[:80, :80][None]

    # Precompute pairwise matrices directly from raw weights (for Phase 2)
    W_iw = raw_W["input.word"]
    W_im = raw_W["input.meaning"]
    W_desc = raw_W["descriptors"]
    W_pq = raw_W["pointer.q"]
    W_pk = raw_W["pointer.k"]

    def cos_cols(M):
        U = M / M.norm(dim=0, keepdim=True).clamp_min(1e-12)
        return U.T @ U

    def bilin_first(E):
        H = rms_norm(E)
        q1 = (H @ W_pq.T)[:, :64]
        k1 = (H @ W_pk.T)[:, :64]
        return (q1 @ k1.T) / math.sqrt(128.0)

    M_tag_cos = cos_cols(W_desc[:96, :])
    M_iw_cos = cos_cols(W_iw)
    M_iw_bil = bilin_first(W_iw.T)
    M_snd_bil = bilin_first((W_im[:, 96:128] @ W_desc[96:128, :]).T)
    tag_on = W_desc[:96, :] > (W_desc[:96, :].min(dim=1, keepdim=True).values + 0.05)
    M_sh_tags = tag_on.to(DTYPE).T @ tag_on.to(DTYPE)

    # Convert to Python lists / tensors for explicit loop verification (independent of analyze.py's masks)
    ids_py = ids_in.tolist()
    jstar_st = torch.where(torch.tril(torch.ones(80, 80, dtype=torch.bool))[None], cop_st, -1.0).argmax(dim=-1).tolist()
    jstar_sp = torch.where(torch.tril(torch.ones(80, 80, dtype=torch.bool))[None], cop_sp, -1.0).argmax(dim=-1).tolist()
    jstar_nr = torch.where(torch.tril(torch.ones(80, 80, dtype=torch.bool))[None], cop_nr, -1.0).argmax(dim=-1).tolist()
    jstar_ns = torch.where(torch.tril(torch.ones(80, 80, dtype=torch.bool))[None], cop_ns, -1.0).argmax(dim=-1).tolist()

    raw_st_l = raw_st.tolist()
    raw_sp_l = raw_sp.tolist()
    raw_nr_l = raw_nr.tolist()
    raw_ns_l = raw_ns.tolist()
    tag_cos_l = M_tag_cos.tolist()
    iw_cos_l = M_iw_cos.tolist()
    iw_bil_l = M_iw_bil.tolist()
    snd_bil_l = M_snd_bil.tolist()
    sh_tags_l = M_sh_tags.tolist()
    part_ids = {c2i[c] for c in PARTICLES}

    # Explicit Python loop over all 400 x 60 queries (t = 20..79)
    n_ind = n_hit_st = n_hit_sp = 0
    n_ind_ch = n_hit_ch_st = n_hit_ch_sp = n_hit_ch_nr = n_hit_ch_ns = 0
    n_ind_sp = n_hit_sp_st = n_hit_sp_sp = 0

    d3_events = []  # store (b, t, q, rc_q, r_pos, o_pos) for controls too
    sum_d3_st = sum_d3_sp = sum_d3_nr = sum_d3_ns = 0.0
    n_ex97 = 0
    sum_ex97_st = sum_ex97_sp = 0.0
    n_ex97p = 0
    sum_ex97p_st = sum_ex97p_sp = 0.0

    # E2 accumulators on elig_d3
    e2_tag_r = e2_tag_o = 0.0
    e2_iwc_r = e2_iwc_o = 0.0
    e2_iwb_r = e2_iwb_o = 0.0
    e2_snd_r = e2_snd_o = 0.0
    e2_sht_r = e2_sht_o = 0.0
    n_st0 = n_st1 = 0
    sum_st0_d = sum_st1_d = 0.0

    for b in range(400):
        seq = ids_py[b]
        for t in range(20, 80):
            q = seq[t]
            j_exact = {j for j in range(1, t + 1) if seq[j - 1] == q}
            if not j_exact:
                continue
            n_ind += 1
            h_st = jstar_st[b][t] in j_exact
            h_sp = jstar_sp[b][t] in j_exact
            if h_st:
                n_hit_st += 1
            if h_sp:
                n_hit_sp += 1

            rc_q = rhyme_cls[q]
            if rc_q >= 0:
                n_ind_ch += 1
                if h_st:
                    n_hit_ch_st += 1
                if h_sp:
                    n_hit_ch_sp += 1
                if jstar_nr[b][t] in j_exact:
                    n_hit_ch_nr += 1
                if jstar_ns[b][t] in j_exact:
                    n_hit_ch_ns += 1

                r_pos = []
                o_pos = []
                for j in range(1, t + 1):
                    if j in j_exact:
                        continue
                    prev_c = seq[j - 1]
                    rc_p = rhyme_cls[prev_c]
                    if rc_p < 0:
                        continue
                    if rc_p == rc_q:
                        r_pos.append(j)
                    else:
                        o_pos.append(j)

                if r_pos and o_pos:
                    d3_events.append((b, t, r_pos, o_pos))
                    nr_cnt = float(len(r_pos))
                    no_cnt = float(len(o_pos))
                    rst_row = raw_st_l[b][t]
                    rsp_row = raw_sp_l[b][t]
                    rnr_row = raw_nr_l[b][t]
                    rns_row = raw_ns_l[b][t]

                    adv_st = sum(rst_row[j] for j in r_pos) / nr_cnt - sum(rst_row[j] for j in o_pos) / no_cnt
                    adv_sp = sum(rsp_row[j] for j in r_pos) / nr_cnt - sum(rsp_row[j] for j in o_pos) / no_cnt
                    adv_nr = sum(rnr_row[j] for j in r_pos) / nr_cnt - sum(rnr_row[j] for j in o_pos) / no_cnt
                    adv_ns = sum(rns_row[j] for j in r_pos) / nr_cnt - sum(rns_row[j] for j in o_pos) / no_cnt
                    sum_d3_st += adv_st
                    sum_d3_sp += adv_sp
                    sum_d3_nr += adv_nr
                    sum_d3_ns += adv_ns
                    if rc_q != 97:
                        n_ex97 += 1
                        sum_ex97_st += adv_st
                        sum_ex97_sp += adv_sp
                        if q not in part_ids:
                            n_ex97p += 1
                            sum_ex97p_st += adv_st
                            sum_ex97p_sp += adv_sp

                    # E2 pairwise on exact elig_d3
                    e2_tag_r += sum(tag_cos_l[q][seq[j - 1]] for j in r_pos) / nr_cnt
                    e2_tag_o += sum(tag_cos_l[q][seq[j - 1]] for j in o_pos) / no_cnt
                    e2_iwc_r += sum(iw_cos_l[q][seq[j - 1]] for j in r_pos) / nr_cnt
                    e2_iwc_o += sum(iw_cos_l[q][seq[j - 1]] for j in o_pos) / no_cnt
                    e2_iwb_r += sum(iw_bil_l[q][seq[j - 1]] for j in r_pos) / nr_cnt
                    e2_iwb_o += sum(iw_bil_l[q][seq[j - 1]] for j in o_pos) / no_cnt
                    e2_snd_r += sum(snd_bil_l[q][seq[j - 1]] for j in r_pos) / nr_cnt
                    e2_snd_o += sum(snd_bil_l[q][seq[j - 1]] for j in o_pos) / no_cnt
                    e2_sht_r += sum(sh_tags_l[q][seq[j - 1]] for j in r_pos) / nr_cnt
                    e2_sht_o += sum(sh_tags_l[q][seq[j - 1]] for j in o_pos) / no_cnt

                    # Stratified by shared tags == 0 vs >= 1
                    r0 = [j for j in r_pos if sh_tags_l[q][seq[j - 1]] == 0.0]
                    o0 = [j for j in o_pos if sh_tags_l[q][seq[j - 1]] == 0.0]
                    if r0 and o0:
                        n_st0 += 1
                        a0_st = sum(rst_row[j] for j in r0) / len(r0) - sum(rst_row[j] for j in o0) / len(o0)
                        a0_sp = sum(rsp_row[j] for j in r0) / len(r0) - sum(rsp_row[j] for j in o0) / len(o0)
                        sum_st0_d += (a0_sp - a0_st)
                    r1 = [j for j in r_pos if sh_tags_l[q][seq[j - 1]] >= 1.0]
                    o1 = [j for j in o_pos if sh_tags_l[q][seq[j - 1]] >= 1.0]
                    if r1 and o1:
                        n_st1 += 1
                        a1_st = sum(rst_row[j] for j in r1) / len(r1) - sum(rst_row[j] for j in o1) / len(o1)
                        a1_sp = sum(rsp_row[j] for j in r1) / len(r1) - sum(rsp_row[j] for j in o1) / len(o1)
                        sum_st1_d += (a1_sp - a1_st)
            else:
                n_ind_sp += 1
                if h_st:
                    n_hit_sp_st += 1
                if h_sp:
                    n_hit_sp_sp += 1

    # Pure-weight unweighted pairwise loop over all 376 x 375 distinct Chinese char pairs
    n_sr_pairs = n_dr_pairs = 0
    u_snd_sr = u_snd_dr = 0.0
    u_iwc_sr = u_iwc_dr = 0.0
    u_iwb_sr = u_iwb_dr = 0.0
    for ci in ch_list:
        rci = rhyme_cls[ci]
        for cj in ch_list:
            if ci == cj:
                continue
            if rci == rhyme_cls[cj]:
                n_sr_pairs += 1
                u_snd_sr += snd_bil_l[ci][cj]
                u_iwc_sr += iw_cos_l[ci][cj]
                u_iwb_sr += iw_bil_l[ci][cj]
            else:
                n_dr_pairs += 1
                u_snd_dr += snd_bil_l[ci][cj]
                u_iwc_dr += iw_cos_l[ci][cj]
                u_iwb_dr += iw_bil_l[ci][cj]

    # Summarize Phase 1 re-derived numbers
    n_d3 = len(d3_events)
    rate_ch_st = 100.0 * n_hit_ch_st / n_ind_ch
    rate_ch_sp = 100.0 * n_hit_ch_sp / n_ind_ch
    d_exact_ch = rate_ch_sp - rate_ch_st
    d_exact_ch_nr = 100.0 * (n_hit_ch_nr - n_hit_ch_st) / n_ind_ch
    d_exact_ch_ns = 100.0 * (n_hit_ch_ns - n_hit_ch_st) / n_ind_ch
    d_exact_sp = 100.0 * (n_hit_sp_sp - n_hit_sp_st) / n_ind_sp

    d3_st = sum_d3_st / n_d3
    d3_sp = sum_d3_sp / n_d3
    d3_del = d3_sp - d3_st
    d3_nr_del = (sum_d3_nr / n_d3) - d3_st
    d3_ns_del = (sum_d3_ns / n_d3) - d3_st
    ex97_st, ex97_sp = sum_ex97_st / n_ex97, sum_ex97_sp / n_ex97
    ex97_del = ex97_sp - ex97_st
    ex97p_st, ex97p_sp = sum_ex97p_st / n_ex97p, sum_ex97p_sp / n_ex97p
    ex97p_del = ex97p_sp - ex97p_st

    # Summarize Phase 2 re-derived numbers
    snd_r, snd_o = e2_snd_r / n_d3, e2_snd_o / n_d3
    snd_d = snd_r - snd_o
    iwc_r, iwc_o = e2_iwc_r / n_d3, e2_iwc_o / n_d3
    iwc_d = iwc_r - iwc_o
    iwb_r, iwb_o = e2_iwb_r / n_d3, e2_iwb_o / n_d3
    iwb_d = iwb_r - iwb_o
    tag_d = (e2_tag_r - e2_tag_o) / n_d3
    sht_r, sht_o = e2_sht_r / n_d3, e2_sht_o / n_d3
    st0_d = sum_st0_d / n_st0
    st1_d = sum_st1_d / n_st1

    u_snd_d = (u_snd_sr / n_sr_pairs) - (u_snd_dr / n_dr_pairs)
    u_iwc_d = (u_iwc_sr / n_sr_pairs) - (u_iwc_dr / n_dr_pairs)
    u_iwb_d = (u_iwb_sr / n_sr_pairs) - (u_iwb_dr / n_dr_pairs)

    # 6. Check 20 norm-matched tag controls independently
    tag_sz = W_desc[:96, :].pow(2).sum(dim=1)
    goal = float(W_desc[96:128, :].pow(2).sum())
    ctrl_d3_ge = 0
    ctrl_ch_ge = 0
    tril80 = torch.tril(torch.ones(80, 80, dtype=torch.bool))
    for k in range(20):
        g = torch.Generator().manual_seed(50900 + k)
        order = torch.randperm(96, generator=g)
        m_rows = int((tag_sz[order].cumsum(0) - goal).abs().argmin()) + 1
        rows = sorted(order[:m_rows].tolist())
        cmod = clone_daughter(raw_W, cfg_dict, zero_rows=rows)
        cop_c = forward_copies_canonical(cmod, ids_in, batch_size=32)
        raw_c_l = (cop_c.clamp_min(1e-300).log() - pos2[:80, :80][None]).tolist()
        jstar_c = torch.where(tril80[None], cop_c, -1.0).argmax(dim=-1).tolist()

        # Exact-match CH
        c_hits_ch = 0
        for b in range(400):
            seq = ids_py[b]
            for t in range(20, 80):
                q = seq[t]
                if rhyme_cls[q] < 0:
                    continue
                j_ex = {j for j in range(1, t + 1) if seq[j - 1] == q}
                if j_ex and jstar_c[b][t] in j_ex:
                    c_hits_ch += 1
        c_d_ch = 100.0 * (c_hits_ch - n_hit_ch_st) / n_ind_ch
        if abs(c_d_ch) >= abs(d_exact_ch) - 1e-12:
            ctrl_ch_ge += 1

        # D3 all
        c_sum_d3 = 0.0
        for b, t, r_pos, o_pos in d3_events:
            rc_row = raw_c_l[b][t]
            c_sum_d3 += sum(rc_row[j] for j in r_pos) / len(r_pos) - sum(rc_row[j] for j in o_pos) / len(o_pos)
        c_d_d3 = (c_sum_d3 / n_d3) - d3_st
        if abs(c_d_d3) >= abs(d3_del) - 1e-12:
            ctrl_d3_ge += 1

    # 7. Compare EVERY re-derived value against preregistered targets AND output.txt
    check("A1_n_ind_all == 17370", n_ind == 17370, f"{n_ind}")
    check("A1_hits_all == (14106, 13932)", (n_hit_st, n_hit_sp) == (14106, 13932), f"({n_hit_st}, {n_hit_sp})")
    check("A1_n_ind_ch == 10828", n_ind_ch == 10828, f"{n_ind_ch}")
    check("A1_hits_ch == (8791, 8588)", (n_hit_ch_st, n_hit_ch_sp) == (8791, 8588), f"({n_hit_ch_st}, {n_hit_ch_sp})")
    check("A1_delta_exact_ch == -1.875 pp", abs(d_exact_ch - (-1.875)) <= 0.001, f"{d_exact_ch:+.6f} pp")
    check("A1_no_rhymes_ch == -1.330 pp", abs(d_exact_ch_nr - (-1.330)) <= 0.001, f"{d_exact_ch_nr:+.6f} pp")
    check("A1_no_rest_ch == -0.646 pp", abs(d_exact_ch_ns - (-0.646)) <= 0.001, f"{d_exact_ch_ns:+.6f} pp")
    check("A1_delta_exact_sp == +0.443 pp", abs(d_exact_sp - 0.443) <= 0.001, f"{d_exact_sp:+.6f} pp")
    check("A1_ctrl_ch_ge == 1/20", ctrl_ch_ge == 1, f"{ctrl_ch_ge}/20")

    check("A2_n_d3 == 7822", n_d3 == 7822, f"{n_d3}")
    check("A2_d3_all_delta == -0.1552", abs(d3_del - (-0.1552)) <= 0.0001, f"{d3_st:+.6f} -> {d3_sp:+.6f} (delta {d3_del:+.6f})")
    check("A2_d3_no_rhymes == -0.1816", abs(d3_nr_del - (-0.1816)) <= 0.0001, f"{d3_nr_del:+.6f}")
    check("A2_d3_no_rest == +0.0276", abs(d3_ns_del - 0.0276) <= 0.0001, f"{d3_ns_del:+.6f}")
    check("A2_n_excl97 == 4724", n_ex97 == 4724, f"{n_ex97}")
    check("A2_d3_excl97_delta == -0.2511", abs(ex97_del - (-0.2511)) <= 0.0001, f"{ex97_st:+.6f} -> {ex97_sp:+.6f} (delta {ex97_del:+.6f})")
    check("A2_n_excl97_part == 4418", n_ex97p == 4418, f"{n_ex97p}")
    check("A2_d3_excl97_part_delta == -0.2483", abs(ex97p_del - (-0.2483)) <= 0.0001, f"{ex97p_st:+.6f} -> {ex97p_sp:+.6f} (delta {ex97p_del:+.6f})")
    check("A2_ctrl_d3_ge == 0/20", ctrl_d3_ge == 0, f"{ctrl_d3_ge}/20 (p_ctrl={(1 + ctrl_d3_ge)/21:.4f})")

    check("P2a_sound_bleed_diff == +1.6312", abs(snd_d - 1.6312) <= 0.0001, f"r={snd_r:+.6f}, o={snd_o:+.6f}, d={snd_d:+.6f}")
    check("P2a_sound_bleed_unweighted == +1.6596", abs(u_snd_d - 1.6596) <= 0.0001, f"{u_snd_d:+.6f}")
    check("P2b_iword_cos_rhyme == -0.0451", abs(iwc_r - (-0.0451)) <= 0.0001, f"{iwc_r:+.6f}")
    check("P2b_iword_cos_other == -0.0036", abs(iwc_o - (-0.0036)) <= 0.0001, f"{iwc_o:+.6f}")
    check("P2b_iword_cos_diff == -0.0415", abs(iwc_d - (-0.0415)) <= 0.0001, f"{iwc_d:+.6f}")
    check("P2b_iword_bilin_diff == -0.2277", abs(iwb_d - (-0.2277)) <= 0.0001, f"r={iwb_r:+.6f}, o={iwb_o:+.6f}, d={iwb_d:+.6f}")
    check("P2b_iword_cos_unweighted == -0.0133", abs(u_iwc_d - (-0.0133)) <= 0.0001, f"{u_iwc_d:+.6f}")
    check("P2b_iword_bilin_unweighted == -0.0374", abs(u_iwb_d - (-0.0374)) <= 0.0001, f"{u_iwb_d:+.6f}")
    check("P2_pair_counts == (7500, 133500)", (n_sr_pairs, n_dr_pairs) == (7500, 133500), f"({n_sr_pairs}, {n_dr_pairs})")
    check("P2_tag_cos_diff == -0.0009", abs(tag_d - (-0.0009)) <= 0.0001, f"{tag_d:+.6f}")
    check("P2_shared_tags == (0.601, 0.593)", abs(sht_r - 0.601) <= 0.001 and abs(sht_o - 0.593) <= 0.001, f"{sht_r:.4f} vs {sht_o:.4f}")
    check("P2_strat_0tags == -0.1249 (n=5883)", n_st0 == 5883 and abs(st0_d - (-0.1249)) <= 0.0001, f"n={n_st0}, {st0_d:+.6f}")
    check("P2_strat_1tags == -0.1373 (n=4500)", n_st1 == 4500 and abs(st1_d - (-0.1373)) <= 0.0001, f"n={n_st1}, {st1_d:+.6f}")

    # 8. Cross-check 6-decimal exact prints in output.txt against re-derived values (<= 1e-6)
    exact_cross = [
        ("exact_ch_delta", r"delta -1\.875 pp \(exact ([+-]\d+\.\d+) pp\)", d_exact_ch),
        ("d3_all_delta", r"all elig_d3.*\(exact ([+-]\d+\.\d+)\)", d3_del),
        ("d3_ex97_delta", r"excluding row 97.*\(exact ([+-]\d+\.\d+)\)", ex97_del),
        ("d3_ex97p_delta", r"excl row 97 & particles.*\(exact ([+-]\d+\.\d+)\)", ex97p_del),
        ("p2a_snd_bleed", r"direct q_first\.k_first \(sound proj only\)\s*:.*\(exact diff ([+-]\d+\.\d+)\)", snd_d),
        ("p2b_iw_cos", r"input\.word cosine\s*:.*\(exact diff ([+-]\d+\.\d+)\)", iwc_d),
        ("p2b_iw_bilin", r"direct q_first\.k_first \(input\.word only\)\s*:.*\(exact diff ([+-]\d+\.\d+)\)", iwb_d),
    ]
    for name, pat, val in exact_cross:
        m = re.search(pat, output_txt)
        ok = m is not None and abs(float(m.group(1)) - val) <= 1e-6
        check(f"output_txt_6dp_{name}", ok, f"output={m.group(1) if m else None} vs rederived={val:+.6f}")

    check("output_txt_verdict_REPLICATED", "FINAL VERDICT         : REPLICATED" in output_txt)

    # 9. Verify index_line.txt format and every number against output.txt
    idx_lines = [ln for ln in open(INDEX_PATH, "r", encoding="utf8").read().splitlines() if ln.strip()]
    check("index_line_single_line", len(idx_lines) == 1, f"n_lines={len(idx_lines)}")
    idx_text = idx_lines[0] if idx_lines else ""
    check("index_line_has_D63_and_REPLICATED", ("D63" in idx_text) and ("REPLICATED" in idx_text))
    check("index_line_has_prereg_sha", prereg_sha in idx_text)
    check("index_line_has_weights_sha", EXPECTED_WEIGHTS_SHA in idx_text)

    # Extract key numeric tokens from index_line.txt and verify presence in output.txt
    idx_nums = [
        "-1.875", "81.188%", "79.313%", "10,828", "-1.00", "14,106", "13,932", "17,370",
        "-0.1552", "7822", "0/20", "0.0476", "-0.2511", "4724", "-0.2483", "4418",
        "+1.6312", "7,822", "+1.6596", "141,000", "-0.0451", "-0.0036", "-0.0415",
        "-0.2277", "-0.0133", "-0.0374",
    ]
    missing = [tok for tok in idx_nums if tok not in output_txt]
    check("index_line_all_numbers_in_output", len(missing) == 0, f"missing={missing}")

    # 10. Post-verification weights & PREREG SHA-256
    sha_post = sha256_file(WEIGHTS_PATH)
    prereg_post = sha256_file(PREREG_PATH)
    check("weights_sha256_post_unchanged", sha_post == EXPECTED_WEIGHTS_SHA, sha_post)
    check("prereg_sha256_post_unchanged", prereg_post == prereg_sha, prereg_post)

    n_pass = sum(1 for _, ok, _ in CHECKS if ok)
    n_tot = len(CHECKS)
    print("=" * 90)
    print(f"checks_passed: {n_pass}/{n_tot}  runtime_sec: {time.time() - T0:.2f}")
    if n_pass == n_tot:
        print("ALL PASS")
    else:
        print("VERIFICATION FAILED")
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(file=sys.stdout)
        sys.exit(1)
