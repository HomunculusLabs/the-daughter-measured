"""Exploratory follow-up E1-E3 for D50 (post-hoc, logged in PREREG.md Deviations).

Does not modify any preregistered computation or the preregistered verdict.
"""
import torch

F64 = torch.float64


def run_exploratory(mod, stock, stripped, ids_st, SH, S_st_prim, R_st, R_sp, ctrl_specs, W_BOOT):
    mod.hdr("EXPLORATORY (E1-E3, post-hoc — logged in PREREG.md Deviations; no effect on verdict)")
    P2 = mod.BASE_W["position.2"]
    TAGS = mod.BASE_W["descriptors"][:96]
    SND = mod.BASE_W["descriptors"][96:128]
    CH = mod.CH
    V = mod.V
    N_POEMS = mod.N_POEMS

    # ------------------------------------------------------------------
    # E1: Row-block decomposition (96-114 vs 115-127) & row-97 / particle isolation
    # ------------------------------------------------------------------
    print("E1. Decomposing D3 cue-side content advantage (-0.1552 nats) by row block and rhyme family:")
    no_rhy = mod.edited(mod.zero_rows(slice(96, 115)))
    no_rst = mod.edited(mod.zero_rows(slice(115, 128)))
    _, cop_nr = mod.forward_all(no_rhy, ids_st[:, :mod.LEN], batch=100)
    _, cop_ns = mod.forward_all(no_rst, ids_st[:, :mod.LEN], batch=100)
    R_nr = mod.eval_pointer_struct(cop_nr, S_st_prim, P2)
    R_ns = mod.eval_pointer_struct(cop_ns, S_st_prim, P2)

    base_d3 = mod.ratio_val(R_st["d3s_cadv_p"], R_st["d3s_n_p"])
    for lab, R_ in (("full sheet gone (96-127)", R_sp),
                    ("rhymes only gone (96-114)", R_nr),
                    ("onset/tone/part/sign gone (115-127)", R_ns)):
        v = mod.ratio_val(R_["d3s_cadv_p"], R_["d3s_n_p"])
        lo, hi = mod.diff_ratio_ci(R_["d3s_cadv_p"], R_["d3s_n_p"], R_st["d3s_cadv_p"], R_st["d3s_n_p"], W_BOOT)
        e_ch = mod.ratio_val(R_["n_hit_ch_p"], R_["n_ind_ch_p"])
        e_ch0 = mod.ratio_val(R_st["n_hit_ch_p"], R_st["n_ind_ch_p"])
        e_sp = mod.ratio_val(R_["n_hit_sp_p"], R_["n_ind_sp_p"])
        e_sp0 = mod.ratio_val(R_st["n_hit_sp_p"], R_st["n_ind_sp_p"])
        print(f"  {lab:36s}: D3 cadv {v:+.4f} (delta {v - base_d3:+.4f} [95% {lo:+.4f}, {hi:+.4f}]) | "
              f"exact CH {100 * (e_ch - e_ch0):+.2f} pp, signs {100 * (e_sp - e_sp0):+.2f} pp")

    # Subset checks on D3 cue content advantage: excl row 97, excl particles, per rhyme class
    ed3 = S_st_prim["elig_d3"]
    q_ids = S_st_prim["q_ids"]  # [N, 60]
    rcls = SH["rhyme_cls"]
    q_rcls = rcls[q_ids]  # [N, 60]
    c_cr_st = torch.where(S_st_prim["M_cue_rhyme"], R_st["content"], 0.0).sum(-1) / S_st_prim["n_cue_r"].clamp_min(1.0)
    c_co_st = torch.where(S_st_prim["M_cue_other"], R_st["content"], 0.0).sum(-1) / S_st_prim["n_cue_o"].clamp_min(1.0)
    adv_st = c_cr_st - c_co_st
    c_cr_sp = torch.where(S_st_prim["M_cue_rhyme"], R_sp["content"], 0.0).sum(-1) / S_st_prim["n_cue_r"].clamp_min(1.0)
    c_co_sp = torch.where(S_st_prim["M_cue_other"], R_sp["content"], 0.0).sum(-1) / S_st_prim["n_cue_o"].clamp_min(1.0)
    adv_sp = c_cr_sp - c_co_sp
    adv_d = adv_sp - adv_st

    particles = {mod.ID[c] for c in "了呢啊呀嗎吧啦嘛也兮的著過麼"}
    is_part = torch.tensor([i in particles for i in range(384)], dtype=torch.bool)
    q_part = is_part[q_ids]

    for slab, smask in (
        ("all elig_d3", ed3),
        ("row 97 only (我/的/了/...)", ed3 & (q_rcls == 97)),
        ("excluding row 97", ed3 & (q_rcls != 97)),
        ("excluding D15 particles as query", ed3 & (~q_part)),
        ("excluding row 97 AND particles", ed3 & (q_rcls != 97) & (~q_part)),
    ):
        n_s = int(smask.sum())
        np_p = smask.sum(1).double()
        sa_p = torch.where(smask, adv_st, 0.0).sum(1)
        sb_p = torch.where(smask, adv_sp, 0.0).sum(1)
        va, vb = mod.ratio_val(sa_p, np_p), mod.ratio_val(sb_p, np_p)
        lo, hi = mod.diff_ratio_ci(sb_p, np_p, sa_p, np_p, W_BOOT)
        print(f"  subset {slab:34s} (n={n_s:5d}): stock {va:+.4f}, stripped {vb:+.4f}, delta {vb - va:+.4f} [95% {lo:+.4f}, {hi:+.4f}]")

    # Per rhyme-row sign consistency
    neg_rows, pos_rows = 0, 0
    row_lines = []
    for rc in list(range(96, 116)):
        rm = ed3 & (q_rcls == rc)
        n_r = int(rm.sum())
        if n_r < 20:
            continue
        va = float(adv_st[rm].mean())
        vb = float(adv_sp[rm].mean())
        d = vb - va
        if d < 0:
            neg_rows += 1
        else:
            pos_rows += 1
        tag = "er" if rc == 115 else str(rc)
        row_lines.append((tag, n_r, va, vb, d))
    print(f"  per-rhyme-class sign (classes with n>=20): {neg_rows} negative, {pos_rows} positive of {neg_rows + pos_rows}")
    for tag, n_r, va, vb, d in row_lines:
        print(f"    row {tag:>3s} (n={n_r:4d}): stock {va:+.3f} -> stripped {vb:+.3f} (delta {d:+.3f})")

    # ------------------------------------------------------------------
    # E2: Why is stripped -0.3394 (below zero)? Tag confound vs learned anti-collision
    # ------------------------------------------------------------------
    print("\nE2. Why is D3 cue content advantage negative in stock (-0.1842) and more negative in stripped (-0.3394)?")
    def cos_m(M):
        nrm = M.norm(dim=0, keepdim=True).clamp_min(1e-12)
        U = M / nrm
        return U.T @ U

    cos_tag = cos_m(TAGS)
    cos_snd = cos_m(SND)
    cos_iword = cos_m(mod.BASE_W["input.word"])
    cos_emb_st = cos_m(stock.embed.T)
    cos_emb_sp = cos_m(stripped.embed.T)
    # Also check L2 dot products in embed space and direct pointer bilinear form on embeddings
    # In daughter.py, pointer scores are q(x) . k_prev(x) / sqrt(128) where x = rms_norm(...)
    # Test direct embed-level bilinear form: (rms_norm(E) @ Wq.T)[:, :64] @ (rms_norm(E) @ Wk.T)[:, :64].T / sqrt(128)
    Wq = mod.BASE_W["pointer.q"]
    Wk = mod.BASE_W["pointer.k"]
    H_half = mod.HALF

    def direct_bilin(E):
        h = mod.rms_norm(E)
        q = (h @ Wq.T)[:, :H_half]
        kp = (h @ Wk.T)[:, :H_half]
        return (q @ kp.T) / mod.ROOT

    bilin_st = direct_bilin(stock.embed)
    bilin_sp = direct_bilin(stripped.embed)
    bilin_iw = direct_bilin(mod.BASE_W["input.word"].T)
    bilin_tag = direct_bilin((mod.BASE_W["input.meaning"][:, :96] @ TAGS).T)
    bilin_snd = direct_bilin((mod.BASE_W["input.meaning"][:, 96:128] @ SND).T)

    # Evaluate on the exact 7,822 elig_d3 events: mean(M_cue_rhyme) - mean(M_cue_other)
    prev_ids = torch.full_like(S_st_prim["ids_in"], -1)
    prev_ids[:, 1:] = S_st_prim["ids_in"][:, :-1]
    prev_safe = prev_ids.clamp_min(0)
    q_exp = q_ids[:, :, None]
    p_exp = prev_safe[:, None, :]

    print("  (a) On the exact 7,822 elig_d3 poem events — mean(cue_rhyme) minus mean(cue_other):")
    for nm, M in (
        ("tag cosine (rows 0-95)", cos_tag),
        ("sound cosine (rows 96-127)", cos_snd),
        ("input.word cosine", cos_iword),
        ("full embed cosine (stock)", cos_emb_st),
        ("full embed cosine (stripped)", cos_emb_sp),
        ("direct q_first.k_first (stock embed)", bilin_st),
        ("direct q_first.k_first (stripped embed)", bilin_sp),
        ("direct q_first.k_first (input.word only)", bilin_iw),
        ("direct q_first.k_first (tags proj only)", bilin_tag),
        ("direct q_first.k_first (sound proj only)", bilin_snd),
    ):
        vals = M[q_exp, p_exp]
        vr = torch.where(S_st_prim["M_cue_rhyme"], vals, 0.0).sum(-1) / S_st_prim["n_cue_r"].clamp_min(1.0)
        vo = torch.where(S_st_prim["M_cue_other"], vals, 0.0).sum(-1) / S_st_prim["n_cue_o"].clamp_min(1.0)
        print(f"    {nm:42s}: rhyme {float(vr[ed3].mean()):+.4f}, other {float(vo[ed3].mean()):+.4f}, diff {float((vr - vo)[ed3].mean()):+.4f}")

    # Evaluate unweighted across ALL 376 x 375 distinct Chinese character pairs!
    ch_t = torch.tensor(CH)
    sr_ch = SH["same_rhyme"][ch_t][:, ch_t]
    off_diag = ~torch.eye(len(CH), dtype=torch.bool)
    m_sr = sr_ch & off_diag
    m_dr = (~sr_ch) & off_diag
    print(f"  (b) Unweighted across ALL {int(off_diag.sum()):,} distinct Chinese char pairs ({int(m_sr.sum()):,} same-rhyme, {int(m_dr.sum()):,} diff-rhyme):")
    for nm, M in (
        ("tag cosine (rows 0-95)", cos_tag),
        ("sound cosine (rows 96-127)", cos_snd),
        ("input.word cosine", cos_iword),
        ("full embed cosine (stock)", cos_emb_st),
        ("full embed cosine (stripped)", cos_emb_sp),
        ("direct q_first.k_first (stock embed)", bilin_st),
        ("direct q_first.k_first (stripped embed)", bilin_sp),
        ("direct q_first.k_first (input.word only)", bilin_iw),
        ("direct q_first.k_first (tags proj only)", bilin_tag),
        ("direct q_first.k_first (sound proj only)", bilin_snd),
    ):
        sub = M[ch_t][:, ch_t]
        vr, vo = float(sub[m_sr].mean()), float(sub[m_dr].mean())
        print(f"    {nm:42s}: same-rhyme {vr:+.4f}, diff-rhyme {vo:+.4f}, diff {vr - vo:+.4f}")

    # Also check controlled same-rhyme vs diff-rhyme pairs with IDENTICAL tag cosine (~0 or matched) in full forward pass!
    # Check actual pointer content score on elig_d3 stratified by whether q and prev share >=1 tag!
    tag_pos = TAGS > 0.01  # active tag indicators (since tags are mean-centered, >0 means active; verify)
    # Better: recover binary tag membership (values above row minimum + 0.01)
    tag_on = TAGS > (TAGS.min(dim=1, keepdim=True).values + 0.05)
    shared_tags = (tag_on.double().T @ tag_on.double())  # [384, 384]
    st_m = shared_tags[q_exp, p_exp]
    # Stratify pairs inside elig_d3 by shared_tags == 0 vs shared_tags >= 1
    for tlab, tcond in (("0 shared tags", st_m == 0), (">=1 shared tags", st_m >= 1)):
        mr = S_st_prim["M_cue_rhyme"] & tcond
        mo = S_st_prim["M_cue_other"] & tcond
        elig_t = ed3 & (mr.sum(-1) >= 1) & (mo.sum(-1) >= 1)
        nr_t, no_t = mr.sum(-1).double().clamp_min(1.0), mo.sum(-1).double().clamp_min(1.0)
        a_st = (torch.where(mr, R_st["content"], 0.0).sum(-1) / nr_t - torch.where(mo, R_st["content"], 0.0).sum(-1) / no_t)[elig_t]
        a_sp = (torch.where(mr, R_sp["content"], 0.0).sum(-1) / nr_t - torch.where(mo, R_sp["content"], 0.0).sum(-1) / no_t)[elig_t]
        print(f"  (c) Stratified by tag overlap ({tlab:15s}, n={int(elig_t.sum()):5d}): "
              f"stock {float(a_st.mean()):+.4f}, stripped {float(a_sp.mean()):+.4f}, delta {float((a_sp - a_st).mean()):+.4f} nats")

    # Also check how much of stock's positive/negative D3 comes from the actual frequency-weighted pairs vs unweighted
    # Check correlation of tag_cosine with cue content score!
    print(f"  (d) Mean shared tags on elig_d3: cue_rhyme "
          f"{float((torch.where(S_st_prim['M_cue_rhyme'], st_m, 0.0).sum(-1) / S_st_prim['n_cue_r'].clamp_min(1.0))[ed3].mean()):.3f} vs "
          f"cue_other {float((torch.where(S_st_prim['M_cue_other'], st_m, 0.0).sum(-1) / S_st_prim['n_cue_o'].clamp_min(1.0))[ed3].mean()):.3f}")

    # ------------------------------------------------------------------
    # E3: Chinese-only exact-match & tag-twin exact-match vs 20 norm-matched tag controls
    # ------------------------------------------------------------------
    print("\nE3. Chinese-only exact-match (n=10,828) and tag-twin exact-match vs 20 norm-matched tag controls:")
    # Identify tag-twins (D15/D28 exact definition: Chinese chars sharing exact tags 0-95 with another CH char of different sound)
    TG = TAGS[:, CH].T
    SG = SND[:, CH].T
    apart = lambda M: (M[:, None] - M[None]).abs().amax(-1)
    TW = (apart(TG) < 1e-6) & (apart(SG) >= 1e-6)
    is_tw_ch = TW.any(1)
    is_tw = torch.zeros(384, dtype=torch.bool)
    for idx_c, cid in enumerate(CH):
        is_tw[cid] = bool(is_tw_ch[idx_c])
    q_tw = is_tw[q_ids]
    q_ntw = S_st_prim["q_ch"] & (~q_tw)

    def ch_stats(R_):
        ind = S_st_prim["ind_mask"]
        q_ch = S_st_prim["q_ch"]
        hit = R_["hit"]
        # Exact-match content advantage restricted to Chinese queries
        n_ex = S_st_prim["M_exact"].sum(-1).double()
        n_no = S_st_prim["non_exact"].sum(-1).double()
        elig_ch = ind & q_ch & (n_no >= 1)
        c_ex = torch.where(S_st_prim["M_exact"], R_["content"], 0.0).sum(-1) / n_ex.clamp_min(1.0)
        c_no = torch.where(S_st_prim["non_exact"], R_["content"], 0.0).sum(-1) / n_no.clamp_min(1.0)
        cadv_ch = float((c_ex - c_no)[elig_ch].mean())
        return dict(
            ex_ch=mod.ratio_val(R_["n_hit_ch_p"], R_["n_ind_ch_p"]),
            ex_sp=mod.ratio_val(R_["n_hit_sp_p"], R_["n_ind_sp_p"]),
            ex_tw=float(hit[ind & q_tw].double().mean()),
            ex_ntw=float(hit[ind & q_ntw].double().mean()),
            cadv_ch=cadv_ch,
        )

    st_s = ch_stats(R_st)
    sp_s = ch_stats(R_sp)
    nr_s = ch_stats(R_nr)
    ns_s = ch_stats(R_ns)

    ctrl_ch = []
    for k, rows, _ in ctrl_specs:
        cmod = mod.edited(mod.zero_rows(rows))
        _, cop_c = mod.forward_all(cmod, ids_st[:, :mod.LEN], batch=100)
        Rc = mod.eval_pointer_struct(cop_c, S_st_prim, P2)
        ctrl_ch.append(ch_stats(Rc))

    def show_e3(nm, key, scale=100.0, unit="pp"):
        d_sp = (sp_s[key] - st_s[key]) * scale
        d_nr = (nr_s[key] - st_s[key]) * scale
        d_ns = (ns_s[key] - st_s[key]) * scale
        c_vals = [(r[key] - st_s[key]) * scale for r in ctrl_ch]
        n_ge_abs = sum(abs(v) >= abs(d_sp) - 1e-12 for v in c_vals)
        n_le = sum(v <= d_sp + 1e-12 for v in c_vals)
        med = sorted(c_vals)[len(c_vals) // 2]
        print(f"  {nm:28s}: stock {st_s[key] * scale:+.3f} -> stripped {sp_s[key] * scale:+.3f} (delta {d_sp:+.3f} {unit}; "
              f"rhymes-only {d_nr:+.3f}, rest-only {d_ns:+.3f}) | "
              f"controls med {med:+.3f} [{min(c_vals):+.3f}, {max(c_vals):+.3f}] (|ctrl|>=|sheet|: {n_ge_abs}/20, ctrl<=sheet: {n_le}/20)")

    print(f"  tag-twins in CH: {int(is_tw_ch.sum())} of {len(CH)} chars; induction queries on twins {int((S_st_prim['ind_mask'] & q_tw).sum()):,}, non-twin CH {int((S_st_prim['ind_mask'] & q_ntw).sum()):,}")
    show_e3("exact-match CH (%)", "ex_ch", 100.0, "pp")
    show_e3("exact-match signs (%)", "ex_sp", 100.0, "pp")
    show_e3("exact-match tag-twins (%)", "ex_tw", 100.0, "pp")
    show_e3("exact-match non-twin CH (%)", "ex_ntw", 100.0, "pp")
    show_e3("exact-match cadv CH (nats)", "cadv_ch", 1.0, "nats")
