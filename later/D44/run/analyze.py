"""D44 — Who reads the signs?

Preregistered experiment in daughter-lane (run 20261224-neon1-D44).
All preregistered tests (T1-T5), verdict rules, contrast families (A, B, C),
planned analyses (P1-P5), and verification gates (1-7) are defined in PREREG.md.
"""
import hashlib
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

LANE_ROOT = "lab-profile/cron/daughter-lane"
sys.path.insert(0, LANE_ROOT)
from tools.common import WDIR, load, poem  # noqa: E402
from daughter import Daughter, rms_norm  # noqa: E402

HEADS = [
    "layers.0.heads.0",
    "layers.0.heads.1",
    "layers.1.heads.0",
    "layers.1.heads.1",
]
HEAD_SHORT = {
    "layers.0.heads.0": "L0H0",
    "layers.0.heads.1": "L0H1",
    "layers.1.heads.0": "L1H0",
    "layers.1.heads.1": "L1H1",
}

TARGET_NAMES = ["~", "。", "\\n", "？！", "，␣", "word"]

EXPECTED_MODEL_SHA256 = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
EXPECTED_CONFIG_SHA256 = "36905e2a909714a867c95c0b68c1d2563d7e7048c81532bddb2acd359bc80092"

# Fixed contrast prefixes (exact match to PREREG.md)
A1_PREFIXES = [
    "~今夜月明\n花落了。我愛你",
    "~春風吹過\n雨聲輕。聽見了",
    "~梨花白雪\n夢中人。問君歸",
    "~秋葉微冷\n燈影深。你的名",
    "~明月照窗\n舊歌聲。我唱你",
    "~山色清寒\n水長流。不相忘",
    "~昨夜星光\n雲滿天。等待你",
    "~知音何處\n琴弦響。又逢君",
    "~紅袖清香\n酒微醉。笑看花",
    "~青枝白雪\n寒霜落。念故人",
    "~江上小舟\n煙雨微。思念你",
    "~長夜未醒\n螢火亮。喚你的",
]
A2_PREFIXES = [p + "。" for p in A1_PREFIXES]
A_PREFIXES = A1_PREFIXES + A2_PREFIXES

B_NEXT_WORDS = ["我", "你", "月", "花", "春", "風", "今", "明", "知", "夜", "夢", "愛"]

C_TEMPLATES = [
    ("~今夜月明\n花落了。", "我愛你"),
    ("~春風吹過\n雨聲輕。", "聽見了"),
    ("~梨花白雪\n夢中人。", "問君歸"),
    ("~秋葉微冷\n燈影深。", "你的名"),
    ("~明月照窗\n舊歌聲。", "我唱你"),
    ("~山色清寒\n水長流。", "不相忘"),
    ("~昨夜星光\n雲滿天。", "等待你"),
    ("~知音何處\n琴弦響。", "又逢君"),
    ("~紅袖清香\n酒微醉。", "笑看花"),
    ("~青枝白雪\n寒霜落。", "念故人"),
    ("~江上小舟\n煙雨微。", "思念你"),
    ("~長夜未醒\n螢火亮。", "喚你的"),
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _scores_custom(W, c, x, name, index, x_q=None, x_k=None, attn_mask_add=None):
    T, half = x.shape[1], c["width"] // 2
    xq = x if x_q is None else x_q
    xk = x if x_k is None else x_k
    q = xq @ W[name + ".q"].T
    k_raw = xk @ W[name + ".k"].T
    k = torch.cat([F.pad(k_raw[:, :-1, :half], (0, 0, 1, 0)), k_raw[:, :, half:]], -1)
    s = q @ k.transpose(1, 2) / (c["width"] ** 0.5) + W[f"position.{index}"][:T, :T]
    if attn_mask_add is not None:
        s = s + attn_mask_add
    causal = ~torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
    s = s.masked_fill(causal, -torch.inf)
    return s, q, k, k_raw


@torch.no_grad()
def forward_custom(
    m,
    ids,
    zero_heads=None,
    mean_ablate=None,
    mute_pointer=False,
    override_embed=None,
    override_head_h0=None,
    link_cut_masks=None,
    record=None,
):
    """Exact reimplementation of Daughter.forward with clean mechanistic hooks."""
    W, c = m.W, m.c
    T = ids.shape[1]
    assert T <= c["period"], "at most 128 characters"
    zero_heads = set(zero_heads or ())
    mean_ablate = mean_ablate or {}
    override_head_h0 = override_head_h0 or {}
    link_cut_masks = link_cut_masks or {}

    emb = m.embed if override_embed is None else override_embed
    x = emb[ids]
    for l in range(c["layers"]):
        h = rms_norm(x)
        if record is not None:
            record[f"layers.{l}.h"] = h
        add = 0
        for i in range(c["heads"]):
            n = f"layers.{l}.heads.{i}"
            h_in = override_head_h0.get(n, h) if l == 0 else h
            mask_add = link_cut_masks.get(n, None)
            s, q, k, k_raw = _scores_custom(W, c, h_in, n, i, attn_mask_add=mask_add)
            a = s.softmax(-1)
            head_out = a @ (h_in @ W[n + ".v"].T) @ W[n + ".o"].T
            if record is not None:
                record[f"{n}.a"] = a
                record[f"{n}.q"] = q
                record[f"{n}.k"] = k
                record[f"{n}.k_raw"] = k_raw
                record[f"{n}.out"] = head_out
            if n in zero_heads:
                eff_out = torch.zeros_like(head_out)
            elif n in mean_ablate:
                eff_out = mean_ablate[n].view(1, 1, -1).expand_as(head_out)
            else:
                eff_out = head_out
            add = add + eff_out
        x = x + add
        act = (rms_norm(x) @ W[f"layers.{l}.first"].T).relu()
        if record is not None:
            record[f"layers.{l}.mlp"] = act
        x = x + act @ W[f"layers.{l}.second"].T
    x = rms_norm(x)
    if record is not None:
        record["final.h"] = x
    logits = x @ m.unembed.T + W["bias"][:T]
    ps, pq, pk, pk_raw = _scores_custom(W, c, x, "pointer", c["heads"])
    if record is not None:
        record["pointer.q"] = pq
        record["pointer.k"] = pk
        record["pointer.k_raw"] = pk_raw
        record["pointer.a"] = ps.softmax(-1)
    if mute_pointer:
        if record is not None:
            record["copy"] = torch.zeros((ids.shape[0], T, T), dtype=x.dtype, device=x.device)
        return logits.log_softmax(-1)
    both = torch.cat([logits, ps], -1).softmax(-1)
    p, copy = both[..., : c["vocab"]], both[..., c["vocab"] :]
    copied = torch.zeros_like(p).scatter_add_(2, ids[:, None, :].expand(-1, T, -1), copy)
    if record is not None:
        record["copy"] = copy
    return (p + copied).log()


@torch.no_grad()
def generate_batch(m, seeds, n=80, temperature=0.85, prompt="~", zero_heads=None, batch_size=50):
    """Batched generator matching stock Daughter.generate when len(prompt)+n <= 128."""
    assert len(prompt) + n <= m.c["period"]
    init_ids = m.encode(prompt)
    out_poems = []
    for start in range(0, len(seeds), batch_size):
        b_seeds = seeds[start : start + batch_size]
        B = len(b_seeds)
        gens = [torch.Generator().manual_seed(s) for s in b_seeds]
        seq = torch.tensor([init_ids for _ in range(B)], dtype=torch.long)
        for _ in range(n):
            lp = forward_custom(m, seq, zero_heads=zero_heads)[:, -1, :]
            lp[:, 1] = -torch.inf
            probs = (lp / temperature).softmax(-1)
            nxt = [int(torch.multinomial(probs[b], 1, generator=gens[b])) for b in range(B)]
            seq = torch.cat([seq, torch.tensor(nxt, dtype=torch.long).unsqueeze(1)], dim=1)
        for b in range(B):
            out_poems.append(m.decode(seq[b].tolist()))
    return out_poems


def make_type_map(m):
    tmap = torch.full((m.c["vocab"],), 5, dtype=torch.long)
    tmap[m.id["~"]] = 0
    tmap[m.id["。"]] = 1
    tmap[m.id["\n"]] = 2
    tmap[m.id["？"]] = 3
    tmap[m.id["！"]] = 3
    tmap[m.id["，"]] = 4
    tmap[m.id[" "]] = 4
    return tmap


def jsd_nats(lp1, lp2):
    """Jensen-Shannon divergence in nats between two log-prob tensors [..., V]."""
    p = lp1.exp()
    q = lp2.exp()
    mid = 0.5 * (p + q)
    log_m = mid.clamp_min(1e-300).log()
    kl1 = torch.where(p > 0, p * (lp1 - log_m), torch.zeros_like(p)).sum(-1)
    kl2 = torch.where(q > 0, q * (lp2 - log_m), torch.zeros_like(q)).sum(-1)
    return 0.5 * (kl1 + kl2)


def bootstrap_ratio_ci(num_per_poem, den_per_poem, boot_idx):
    """Pooled ratio sum(num)/sum(den) and 95% bootstrap CI over poems."""
    point = float(num_per_poem.sum() / den_per_poem.sum())
    b_num = num_per_poem[boot_idx].sum(dim=1)
    b_den = den_per_poem[boot_idx].sum(dim=1)
    vals = b_num / b_den
    lo = float(torch.quantile(vals, 0.025))
    hi = float(torch.quantile(vals, 0.975))
    return point, lo, hi


def bootstrap_mean_ci(vals_per_unit, boot_idx):
    point = float(vals_per_unit.mean())
    b_means = vals_per_unit[boot_idx].mean(dim=1)
    lo = float(torch.quantile(b_means, 0.025))
    hi = float(torch.quantile(b_means, 0.975))
    return point, lo, hi


def compute_attn_type_table(attn_list, ids_list, tmap, query_masks, exclude_self=True):
    """Compute mean attention mass by target type for each query mask.

    attn_list: tensor [N, T, T]
    ids_list: tensor [N, T]
    query_masks: dict label -> bool tensor [N, T]
    Returns dict label -> (count, [6 masses], self_mass)
    """
    N, T, _ = attn_list.shape
    types = tmap[ids_list]  # [N, T]
    eye = torch.eye(T, dtype=torch.bool).unsqueeze(0)  # [1, T, T]
    results = {}
    for label, qmask in query_masks.items():
        n_pos = int(qmask.sum().item())
        if n_pos == 0:
            results[label] = (0, [0.0] * 6, 0.0)
            continue
        # Self mass at masked queries
        diag = attn_list.diagonal(dim1=1, dim2=2)  # [N, T]
        self_m = float(diag[qmask].mean().item())
        a_use = attn_list.masked_fill(eye, 0.0) if exclude_self else attn_list
        masses = []
        for c_idx in range(6):
            # target mask [N, 1, T]
            cm = (types == c_idx).unsqueeze(1).to(a_use.dtype)
            # sum over j for each (n, t)
            per_pos = (a_use * cm).sum(dim=-1)  # [N, T]
            masses.append(float(per_pos[qmask].mean().item()))
        results[label] = (n_pos, masses, self_m)
    return results


def compute_poem_stats(poems, m):
    id_t, id_p, id_n = m.id["~"], m.id["。"], m.id["\n"]
    n_poems = len(poems)
    t_cnt = p_cnt = n_cnt = 0
    after_p_total = after_p_t = after_p_n = after_p_p = 0
    t_after_p = t_total_int = 0
    distinct_bigrams = []
    stanza_lens = []
    for txt in poems:
        ids = m.encode(txt)
        gen = ids[1:]  # 80 generated chars
        t_cnt += sum(1 for x in gen if x == id_t)
        p_cnt += sum(1 for x in gen if x == id_p)
        n_cnt += sum(1 for x in gen if x == id_n)
        for i in range(len(ids) - 1):
            if ids[i] == id_p:
                after_p_total += 1
                if ids[i + 1] == id_t:
                    after_p_t += 1
                elif ids[i + 1] == id_n:
                    after_p_n += 1
                elif ids[i + 1] == id_p:
                    after_p_p += 1
            if ids[i + 1] == id_t:
                t_total_int += 1
                if ids[i] == id_p:
                    t_after_p += 1
        bgs = [(ids[i], ids[i + 1]) for i in range(len(ids) - 1)]
        distinct_bigrams.append(len(set(bgs)) / len(bgs))
        # Closed stanzas: spans between consecutive ~ markers
        t_positions = [i for i, x in enumerate(ids) if x == id_t]
        for a, b in zip(t_positions[:-1], t_positions[1:]):
            stanza_lens.append(b - a - 1)
    stanza_lens.sort()
    med_stanza = stanza_lens[len(stanza_lens) // 2] if stanza_lens else -1
    return {
        "tilde_per_poem": t_cnt / n_poems,
        "period_per_poem": p_cnt / n_poems,
        "nl_per_poem": n_cnt / n_poems,
        "p_tilde_after_p": after_p_t / after_p_total if after_p_total else 0.0,
        "p_nl_after_p": after_p_n / after_p_total if after_p_total else 0.0,
        "p_p_after_p": after_p_p / after_p_total if after_p_total else 0.0,
        "after_p_total": after_p_total,
        "frac_tilde_after_p": t_after_p / t_total_int if t_total_int else 0.0,
        "distinct_bigrams": sum(distinct_bigrams) / len(distinct_bigrams),
        "med_stanza_len": med_stanza,
        "n_closed_stanzas": len(stanza_lens),
    }


def main():
    t0 = time.time()
    print("=" * 78)
    print("D44 — WHO READS THE SIGNS? (run 20261224-neon1-D44)")
    print("=" * 78)
    print(f"Start time: {time.strftime('%Y-%m-%d %H:%M:%S %Z')}")

    # ------------------------------------------------------------------
    # GATE 1: Weights sha256 at start
    # ------------------------------------------------------------------
    model_path = os.path.join(WDIR, "model.safetensors")
    config_path = os.path.join(WDIR, "config.json")
    sha_m_start = sha256_file(model_path)
    sha_c_start = sha256_file(config_path)
    print("\n--- GATES ---")
    print(f"Gate 1a (start) model.safetensors sha256: {sha_m_start}")
    print(f"Gate 1b (start) config.json sha256:       {sha_c_start}")
    assert sha_m_start == EXPECTED_MODEL_SHA256, "Model weights sha256 mismatch!"
    assert sha_c_start == EXPECTED_CONFIG_SHA256, "Config sha256 mismatch!"

    m = load(threads=1)
    assert torch.get_num_threads() == 1
    print(f"Loaded Daughter: vocab={m.c['vocab']} width={m.c['width']} layers={m.c['layers']} heads={m.c['heads']} threads={torch.get_num_threads()}")

    ID_T = m.id["~"]
    ID_UNK = m.id["＊"]
    ID_P = m.id["。"]
    ID_N = m.id["\n"]
    ID_Q = m.id["？"]
    ID_E = m.id["！"]
    print(f"Sign token IDs: ~={ID_T}, 。={ID_P}, \\n={ID_N}, ？={ID_Q}, ！={ID_E}, ，={m.id['，']}, space={m.id[' ']}")

    # ------------------------------------------------------------------
    # GATE 2: Shared descriptor check
    # ------------------------------------------------------------------
    desc = m.W["descriptors"]
    shared_ids = [ID_T, ID_P, ID_N, ID_Q, ID_E]
    max_desc_diff = max(float((desc[:, i] - desc[:, ID_T]).abs().max()) for i in shared_ids)
    # Also check input.word norms and embed diffs for the signs
    iw = m.W["input.word"]
    emb_diff_tp = float((m.embed[ID_T] - m.embed[ID_P]).norm())
    iw_diff_tp = float((iw[:, ID_T] - iw[:, ID_P]).norm())
    emb_vs_iw_diff = float(((m.embed[ID_T] - m.embed[ID_P]) - (iw[:, ID_T] - iw[:, ID_P])).abs().max())
    print(f"Gate 2 shared descriptor max abs diff across (~,。,\\n,？,！): {max_desc_diff:.3e}")
    print(f"       ||embed[~]-embed[。]||={emb_diff_tp:.6f} ||input.word[~]-input.word[。]||={iw_diff_tp:.6f} diff={emb_vs_iw_diff:.3e}")
    assert max_desc_diff == 0.0, "Descriptors differ across the five signs!"

    # ------------------------------------------------------------------
    # GATE 3: Faithfulness of reimplemented forward vs stock Daughter.forward
    # ------------------------------------------------------------------
    seed1_poem = poem(m, 1, n=80, temperature=0.85, prompt="~")
    fixed_inputs = [
        ("short_moon", "~今夜的月"),
        ("double_love", "~我愛你。~我愛你。"),
        ("seed1_full81", seed1_poem),
    ]
    max_faith_diff = 0.0
    for name, txt in fixed_inputs:
        t_ids = torch.tensor([m.encode(txt)], dtype=torch.long)
        with torch.no_grad():
            lp_stock = m.forward(t_ids)
            lp_custom = forward_custom(m, t_ids)
        d = float((lp_stock - lp_custom).abs().max())
        max_faith_diff = max(max_faith_diff, d)
        print(f"Gate 3 faithfulness [{name:12s}] len={t_ids.shape[1]:2d} max_abs_logprob_diff={d:.3e}")
    assert max_faith_diff < 1e-6, f"Faithfulness failed: {max_faith_diff}"

    # ------------------------------------------------------------------
    # GATE 4: Knockdown equivalence vs weight-zeroed fresh stock Daughter
    # ------------------------------------------------------------------
    max_kd_eq = 0.0
    for hname in HEADS:
        W_copy = {k: v.clone() for k, v in m.W.items()}
        W_copy[hname + ".o"].zero_()
        m_zero = Daughter(W_copy, {"config": m.c, "vocab": m.vocab})
        h_max = 0.0
        for _, txt in fixed_inputs:
            t_ids = torch.tensor([m.encode(txt)], dtype=torch.long)
            with torch.no_grad():
                lp_wzero = m_zero.forward(t_ids)
                lp_hook = forward_custom(m, t_ids, zero_heads={hname})
            h_max = max(h_max, float((lp_wzero - lp_hook).abs().max()))
        max_kd_eq = max(max_kd_eq, h_max)
        print(f"Gate 4 knockdown equivalence [{HEAD_SHORT[hname]}] max_abs_diff={h_max:.3e}")
    assert max_kd_eq < 1e-12, f"Knockdown equivalence failed: {max_kd_eq}"

    # ------------------------------------------------------------------
    # GATE 5: Batched generation vs stock common.poem + single-pass scoring
    # ------------------------------------------------------------------
    seeds_200 = list(range(1, 201))
    poems_200 = generate_batch(m, seeds_200, n=80, temperature=0.85, prompt="~", batch_size=50)
    matches_10 = 0
    for s in range(1, 11):
        ref = poem(m, s, n=80, temperature=0.85, prompt="~")
        if poems_200[s - 1] == ref:
            matches_10 += 1
    print(f"Gate 5a batched generation vs stock common.poem (seeds 1..10): {matches_10}/10 exact matches")
    assert matches_10 == 10, "Batched generation diverged from stock!"

    # Single-pass vs step-by-step on seeds 1..3
    max_step_diff = 0.0
    for s in range(1, 4):
        ids_list = m.encode(poems_200[s - 1])
        full_t = torch.tensor([ids_list], dtype=torch.long)
        with torch.no_grad():
            lp_full = m.forward(full_t)[0]
            for pos in range(len(ids_list)):
                lp_step = m.forward(torch.tensor([ids_list[: pos + 1]], dtype=torch.long))[0, -1]
                max_step_diff = max(max_step_diff, float((lp_full[pos] - lp_step).abs().max()))
    print(f"Gate 5b single-pass vs step-by-step forward (seeds 1..3): max_abs_diff={max_step_diff:.3e}")
    assert max_step_diff < 1e-9, f"Single-pass diverged: {max_step_diff}"

    # ------------------------------------------------------------------
    # GATE 6: Zero unknown tokens in contrast prompts (Families A, B, C)
    # ------------------------------------------------------------------
    unk_count = 0
    for p in A_PREFIXES:
        for x in ("~", "。", "\n"):
            unk_count += sum(1 for i in m.encode(p + x) if i == ID_UNK)
    for p, y in zip(A2_PREFIXES, B_NEXT_WORDS):
        for x in ("~", "。", "\n"):
            unk_count += sum(1 for i in m.encode(p + x + y) if i == ID_UNK)
    for hd, sp in C_TEMPLATES:
        for x in ("~", "。", "\n"):
            unk_count += sum(1 for i in m.encode(hd + x + sp + "。") if i == ID_UNK)
    print(f"Gate 6 unknown tokens (id=1) across all 144 contrast prompts: {unk_count}")
    assert unk_count == 0, "Found unknown token in contrast prompts!"

    # ------------------------------------------------------------------
    # Encode 200 poems & run full stock instrumented forward pass
    # ------------------------------------------------------------------
    ids_200 = torch.tensor([m.encode(p) for p in poems_200], dtype=torch.long)  # [200, 81]
    assert ids_200.shape == (200, 81)
    tmap = make_type_map(m)

    rec_stock = {}
    lp_stock = forward_custom(m, ids_200, record=rec_stock)  # [200, 81, 384]
    probs_stock = lp_stock.exp()

    # ------------------------------------------------------------------
    # GATE 7: Continuity anchor — D01 copy budget on seeds 1..24
    # ------------------------------------------------------------------
    # D01 measures generation steps 0..79 (predicting chars 1..80 from prefix 0..t, t=0..79)
    copy_budget_24 = rec_stock["copy"][:24, :80, :].sum(dim=-1)  # [24, 80]
    d01_mean_cb = float(copy_budget_24.mean())
    d01_after_t = float(copy_budget_24[ids_200[:24, :80] == ID_T].mean())
    d01_after_t_n = int((ids_200[:24, :80] == ID_T).sum())
    print(f"Gate 7 D01 continuity (seeds 1..24, 1920 steps): mean_copy_budget={d01_mean_cb:.3f} (ref 0.261), pos0_after_~={d01_after_t:.3f} (n={d01_after_t_n}, ref 0.113 n=117)")
    assert abs(d01_mean_cb - 0.261) < 0.002, f"D01 anchor mismatch: {d01_mean_cb}"

    # Poem bootstrap indices (2000 resamples of 200 poems, seed 20261224)
    g_boot = torch.Generator().manual_seed(20261224)
    boot_200 = torch.randint(0, 200, (2000, 200), generator=g_boot)

    # Basic corpus sign counts (positions t=0..79 predicting t+1, and t=1..79 internal)
    ids_in = ids_200[:, :80]      # query token ids[t], predicting ids[t+1]
    ids_next = ids_200[:, 1:81]   # emitted next token ids[t+1]
    n_t_all = int((ids_in == ID_T).sum())
    n_t_int = int((ids_in[:, 1:] == ID_T).sum())
    n_p_all = int((ids_in == ID_P).sum())
    n_n_all = int((ids_in == ID_N).sum())
    n_emit_t = int((ids_next == ID_T).sum())
    n_emit_p = int((ids_next == ID_P).sum())
    n_emit_n = int((ids_next == ID_N).sum())
    n_t_after_p = int(((ids_in == ID_P) & (ids_next == ID_T)).sum())
    n_n_after_p = int(((ids_in == ID_P) & (ids_next == ID_N)).sum())
    print("\n--- CORPUS OVERVIEW (200 poems, seeds 1..200, temp 0.85, 16,000 steps) ---")
    print(f"Query positions (t=0..79): ~={n_t_all} (internal t>=1: {n_t_int}, prompt t=0: 200), 。={n_p_all}, \\n={n_n_all}")
    print(f"Emitted tokens (t+1=1..80): ~={n_emit_t} ({n_emit_t/200:.3f}/poem), 。={n_emit_p} ({n_emit_p/200:.3f}/poem), \\n={n_emit_n} ({n_emit_n/200:.3f}/poem)")
    print(f"Emitted after 。: ~={n_t_after_p}/{n_p_all} ({100*n_t_after_p/n_p_all:.2f}%), \\n={n_n_after_p}/{n_p_all} ({100*n_n_after_p/n_p_all:.2f}%), frac of emitted ~ preceded by 。={n_t_after_p}/{n_emit_t} ({100*n_t_after_p/n_emit_t:.2f}%)")

    # ==================================================================
    # PART 1: INSTRUMENTED READ — 200 POEMS (P1)
    # ==================================================================
    print("\n" + "=" * 78)
    print("PART 1: INSTRUMENTED READ ON 200 POEMS (ATTENTION MAPS BY TARGET TYPE)")
    print("=" * 78)

    # Mask A: Sign-step (ids[t] = sign, restricted to t in 1..79 so j<t is non-empty for all)
    pos_ge1 = torch.zeros((200, 81), dtype=torch.bool)
    pos_ge1[:, 1:80] = True
    qmasks_sign = {
        "~ (t>=1)": pos_ge1 & (ids_200 == ID_T),
        "。 (t>=1)": pos_ge1 & (ids_200 == ID_P),
        "\\n (t>=1)": pos_ge1 & (ids_200 == ID_N),
        "word (t>=1)": pos_ge1 & (tmap[ids_200] == 5),
    }

    # Mask B: Post-sign step (ids[t-1] = sign, t in 1..79, ids[t] = any / word)
    prev_is_t = torch.zeros((200, 81), dtype=torch.bool)
    prev_is_p = torch.zeros((200, 81), dtype=torch.bool)
    prev_is_n = torch.zeros((200, 81), dtype=torch.bool)
    prev_is_w = torch.zeros((200, 81), dtype=torch.bool)
    prev_is_t[:, 1:80] = ids_200[:, 0:79] == ID_T
    prev_is_p[:, 1:80] = ids_200[:, 0:79] == ID_P
    prev_is_n[:, 1:80] = ids_200[:, 0:79] == ID_N
    prev_is_w[:, 1:80] = tmap[ids_200[:, 0:79]] == 5
    qmasks_post = {
        "prev=~": prev_is_t,
        "prev=。": prev_is_p,
        "prev=\\n": prev_is_n,
        "prev=word": prev_is_w,
    }

    all_attn_heads = HEADS + ["pointer"]
    print("\n[P1a] Sign-step (ids[t] = sign, t=1..79): STRICTLY-EARLIER (j<t) attention mass by target type + self (j=t)")
    for hname in all_attn_heads:
        short = HEAD_SHORT.get(hname, "PTR(cond)")
        tbl = compute_attn_type_table(rec_stock[f"{hname}.a"], ids_200, tmap, qmasks_sign, exclude_self=True)
        print(f"\n  Head {short}:")
        print(f"    {'Query':12s} {'n':>5s} | {'tgt ~':>7s} {'tgt 。':>7s} {'tgt \\n':>7s} {'tgt ？！':>7s} {'tgt ，␣':>7s} {'tgt wrd':>7s} | {'self':>7s}")
        for qlabel in ["~ (t>=1)", "。 (t>=1)", "\\n (t>=1)", "word (t>=1)"]:
            cnt, ms, sm = tbl[qlabel]
            print(f"    {qlabel:12s} {cnt:5d} | {100*ms[0]:6.2f}% {100*ms[1]:6.2f}% {100*ms[2]:6.2f}% {100*ms[3]:6.2f}% {100*ms[4]:6.2f}% {100*ms[5]:6.2f}% | {100*sm:6.2f}%")
        # Natural corpus L1 sign-target shift between 。 and ~ (j<t)
        m_p = tbl["。 (t>=1)"][1]
        m_t = tbl["~ (t>=1)"][1]
        s_nat = abs(m_p[0] - m_t[0]) + abs(m_p[1] - m_t[1]) + abs(m_p[2] - m_t[2])
        print(f"    Natural-corpus L1 sign-target shift (。 vs ~, j<t): {100*s_nat:.2f} pp (note: confounded by offset-1 。 before ~)")

    print("\n[P1b] Post-sign step (ids[t-1] = sign, t=1..79): STRICTLY-EARLIER (j<t) attention mass + self (j=t)")
    for hname in all_attn_heads:
        short = HEAD_SHORT.get(hname, "PTR(cond)")
        tbl = compute_attn_type_table(rec_stock[f"{hname}.a"], ids_200, tmap, qmasks_post, exclude_self=True)
        print(f"\n  Head {short}:")
        print(f"    {'Query':12s} {'n':>5s} | {'tgt ~':>7s} {'tgt 。':>7s} {'tgt \\n':>7s} {'tgt ？！':>7s} {'tgt ，␣':>7s} {'tgt wrd':>7s} | {'self':>7s}")
        for qlabel in ["prev=~", "prev=。", "prev=\\n", "prev=word"]:
            cnt, ms, sm = tbl[qlabel]
            print(f"    {qlabel:12s} {cnt:5d} | {100*ms[0]:6.2f}% {100*ms[1]:6.2f}% {100*ms[2]:6.2f}% {100*ms[3]:6.2f}% {100*ms[4]:6.2f}% {100*ms[5]:6.2f}% | {100*sm:6.2f}%")

    # ==================================================================
    # PART 2: CONTRAST PROMPTS (FAMILIES A, B, C) & QUERY GEOMETRY (T1, T2, P2)
    # ==================================================================
    print("\n" + "=" * 78)
    print("PART 2: FIXED CONTRAST PROMPTS (FAMILIES A, B, C) & QUERY VECTOR GEOMETRY")
    print("=" * 78)

    # Corpus RMS query norms per head (over all 200 poems, positions 0..79)
    rms_q_corpus = {}
    for hname in all_attn_heads:
        q_all = rec_stock[f"{hname}.q"][:, :80, :]  # [200, 80, 128]
        rms_q_corpus[hname] = float(q_all.pow(2).sum(dim=-1).mean().sqrt())

    # Evaluate Family A: 24 prefixes x 3 signs
    signs = ["~", "。", "\n"]
    famA_attn = {h: {s: [] for s in signs} for h in all_attn_heads}      # list of [6] strictly-earlier masses
    famA_self = {h: {s: [] for s in signs} for h in all_attn_heads}
    famA_q = {h: {s: [] for s in signs} for h in all_attn_heads}         # list of [128]
    famA_lp = {s: [] for s in signs}                                     # list of [384]

    for p in A_PREFIXES:
        for s in signs:
            txt = p + s
            t_ids = torch.tensor([m.encode(txt)], dtype=torch.long)
            T = t_ids.shape[1]
            rec = {}
            lp = forward_custom(m, t_ids, record=rec)
            famA_lp[s].append(lp[0, -1])
            types_prev = tmap[t_ids[0, : T - 1]]
            for h in all_attn_heads:
                a_last = rec[f"{h}.a"][0, -1]  # [T]
                famA_self[h][s].append(float(a_last[-1]))
                a_prev = a_last[:-1]
                ms = [float(a_prev[types_prev == c_idx].sum()) for c_idx in range(6)]
                famA_attn[h][s].append(ms)
                famA_q[h][s].append(rec[f"{h}.q"][0, -1])

    # Compute T1 (S_attn_A) and T2 (r_q) per head
    S_attn_A = {}
    S_attn_A1 = {}
    S_attn_A2 = {}
    r_q_A = {}
    r_q_A1 = {}
    r_q_A2 = {}

    print("\n[T1 & P2a] Contrast Family A (24 matched prefixes x {~, 。, \\n}): strictly-earlier (j<t) attention mass")
    for h in all_attn_heads:
        short = HEAD_SHORT.get(h, "PTR(cond)")
        m_t = torch.tensor(famA_attn[h]["~"])   # [24, 6]
        m_p = torch.tensor(famA_attn[h]["。"])  # [24, 6]
        m_n = torch.tensor(famA_attn[h]["\n"])  # [24, 6]
        s_t = torch.tensor(famA_self[h]["~"])
        s_p = torch.tensor(famA_self[h]["。"])
        s_n = torch.tensor(famA_self[h]["\n"])
        # Per-prefix L1 over the 3 sign targets (~, 。, \n) between 。 and ~
        l1_per = (m_p[:, :3] - m_t[:, :3]).abs().sum(dim=-1)  # [24]
        S_attn_A[h] = float(l1_per.mean())
        S_attn_A1[h] = float(l1_per[:12].mean())
        S_attn_A2[h] = float(l1_per[12:].mean())
        # Also full 6-class TV distance on j<t + self
        l1_nl = (m_p[:, :3] - m_n[:, :3]).abs().sum(dim=-1)
        print(f"\n  Head {short}: S_attn_A(。 vs ~) = {100*S_attn_A[h]:.2f} pp (A1 word-end: {100*S_attn_A1[h]:.2f} pp, A2 。-end: {100*S_attn_A2[h]:.2f} pp) | S_attn_A(。 vs \\n) = {100*float(l1_nl.mean()):.2f} pp")
        print(f"    {'Sign':6s} | {'tgt ~':>7s} {'tgt 。':>7s} {'tgt \\n':>7s} {'tgt ？！':>7s} {'tgt ，␣':>7s} {'tgt wrd':>7s} | {'self':>7s}")
        for s_lbl, mt, st in [("~", m_t, s_t), ("。", m_p, s_p), ("\\n", m_n, s_n)]:
            mm = mt.mean(dim=0)
            print(f"    {s_lbl:6s} | {100*mm[0]:6.2f}% {100*mm[1]:6.2f}% {100*mm[2]:6.2f}% {100*mm[3]:6.2f}% {100*mm[4]:6.2f}% {100*mm[5]:6.2f}% | {100*float(st.mean()):6.2f}%")

    # Query vector geometry (T2 + P2)
    print("\n[T2 & P2b] Query vector differences Δq(~ - 。), Δq(~ - \\n), Δq(。 - \\n) and projection onto model directions")
    u_t = rms_norm(m.embed[ID_T])
    u_p = rms_norm(m.embed[ID_P])
    u_n = rms_norm(m.embed[ID_N])
    u_vocab = rms_norm(m.embed)  # [384, 128]
    scale = math.sqrt(m.c["width"])

    for h in all_attn_heads:
        short = HEAD_SHORT.get(h, "PTR")
        qt = torch.stack(famA_q[h]["~"])   # [24, 128]
        qp = torch.stack(famA_q[h]["。"])  # [24, 128]
        qn = torch.stack(famA_q[h]["\n"])  # [24, 128]
        diff_tp = qt - qp                  # [24, 128]
        diff_tn = qt - qn
        diff_pn = qp - qn
        norm_tp = diff_tp.norm(dim=-1)     # [24]
        norm_tn = diff_tn.norm(dim=-1)
        norm_pn = diff_pn.norm(dim=-1)
        rms_q = rms_q_corpus[h]
        r_q_A[h] = float(norm_tp.mean()) / rms_q
        r_q_A1[h] = float(norm_tp[:12].mean()) / rms_q
        r_q_A2[h] = float(norm_tp[12:].mean()) / rms_q
        r_tn = float(norm_tn.mean()) / rms_q
        r_pn = float(norm_pn.mean()) / rms_q

        dq_mean = diff_tp.mean(dim=0)  # [128]
        dq_norm = float(dq_mean.norm())
        # Corpus mean query diff (t>=1)
        q_c = rec_stock[f"{h}.q"]
        dq_corp = q_c[qmasks_sign["~ (t>=1)"]].mean(dim=0) - q_c[qmasks_sign["。 (t>=1)"]].mean(dim=0)
        cos_A_corp = float(F.cosine_similarity(dq_mean.unsqueeze(0), dq_corp.unsqueeze(0)))
        r_q_corp = float(dq_corp.norm()) / rms_q

        # Split energy: prev-key half [:64] vs curr-key half [64:]
        frac_prev = float(dq_mean[:64].pow(2).sum() / dq_mean.pow(2).sum())
        frac_curr = float(dq_mean[64:].pow(2).sum() / dq_mean.pow(2).sum())

        # Direct input-embedding direction projected through W_q
        Wq = m.W[h + ".q"]
        Wk = m.W[h + ".k"]
        dq_direct = (u_t - u_p) @ Wq.T
        cos_direct = float(F.cosine_similarity(dq_mean.unsqueeze(0), dq_direct.unsqueeze(0)))
        ratio_direct = float(dq_direct.norm()) / dq_norm

        # SVD of W_k: left singular vectors U span key space
        U_k, S_k, _ = torch.linalg.svd(Wk, full_matrices=False)
        proj_k = U_k.T @ dq_mean  # [128]
        e_tot = float(dq_mean.pow(2).sum())
        e_top1 = float(proj_k[:1].pow(2).sum() / e_tot)
        e_top5 = float(proj_k[:5].pow(2).sum() / e_tot)
        e_top10 = float(proj_k[:10].pow(2).sum() / e_tot)
        e_top20 = float(proj_k[:20].pow(2).sum() / e_tot)
        s_rms = float(S_k.pow(2).mean().sqrt())
        key_gain = float((S_k * proj_k).norm() / (s_rms * dq_norm))

        # Observed mean shifted keys on 200 poems by target type (t>=1)
        k_c = rec_stock[f"{h}.k"]
        k_type_means = {}
        for c_idx, cname in enumerate(TARGET_NAMES):
            cmask = pos_ge1 & (tmap[ids_200] == c_idx)
            k_type_means[cname] = k_c[cmask].mean(dim=0)
        logit_shifts = {cname: float((dq_mean @ k_type_means[cname]) / scale) for cname in TARGET_NAMES}
        dk_obs_tp = k_type_means["~"] - k_type_means["。"]
        cos_dq_dk = float(F.cosine_similarity(dq_mean.unsqueeze(0), dk_obs_tp.unsqueeze(0)))

        # Per-character direct key dot products (curr-half 64: and prev-half :64)
        k_vocab = u_vocab @ Wk.T  # [384, 128]
        s_curr = (k_vocab[:, 64:] @ dq_mean[64:]) / scale
        s_prev = (k_vocab[:, :64] @ dq_mean[:64]) / scale
        top5_curr_pos = torch.topk(s_curr, 5)
        top5_curr_neg = torch.topk(-s_curr, 5)
        top5_prev_pos = torch.topk(s_prev, 5)
        top5_prev_neg = torch.topk(-s_prev, 5)

        def fmt_top(vals, idxs, neg=False):
            sign_mult = -1.0 if neg else 1.0
            parts = []
            for v, idx in zip(vals.tolist(), idxs.tolist()):
                ch = repr(m.vocab[idx])[1:-1]
                parts.append(f"{ch}({sign_mult*v:+.2f})")
            return " ".join(parts)

        print(f"\n  Head {short}: rms_corpus(||q||)={rms_q:.4f}")
        print(f"    Family A mean ||Δq(~-。)||={float(norm_tp.mean()):.4f}  r_q(~-。)={r_q_A[h]:.4f} (A1={r_q_A1[h]:.4f}, A2={r_q_A2[h]:.4f})")
        print(f"    Family A r_q(~-\\n)={r_tn:.4f}  r_q(。-\\n)={r_pn:.4f} | Corpus ||Δq_mean||/rms={r_q_corp:.4f} cos(A,corpus)={cos_A_corp:+.4f}")
        print(f"    Split energy: prev-key[:64]={100*frac_prev:.1f}%  curr-key[64:]={100*frac_curr:.1f}% | direct (u_~-u_。)@Wq^T: cos={cos_direct:+.4f} ||dir||/||Δq||={ratio_direct:.4f}")
        print(f"    Key-subspace SVD(Wk) energy: top1={100*e_top1:.1f}% top5={100*e_top5:.1f}% top10={100*e_top10:.1f}% top20={100*e_top20:.1f}% | key_gain={key_gain:.3f} | cos(Δq, Δk_obs(~-。))={cos_dq_dk:+.4f}")
        print(f"    Obs-key logit shift Δq·k_obs/√128 (nats, + favors at ~): "
              + " ".join(f"{cn}:{logit_shifts[cn]:+.3f}" for cn in TARGET_NAMES))
        print(f"    Direct curr-key[64:] shifts (nats): ~({float(s_curr[ID_T]):+.2f}) 。({float(s_curr[ID_P]):+.2f}) \\n({float(s_curr[ID_N]):+.2f}) 你({float(s_curr[m.id['你']]):+.2f}) 愛({float(s_curr[m.id['愛']]):+.2f}) 我({float(s_curr[m.id['我']]):+.2f})")
        print(f"      top+ curr: {fmt_top(top5_curr_pos.values, top5_curr_pos.indices)} | top- curr: {fmt_top(top5_curr_neg.values, top5_curr_neg.indices, neg=True)}")
        print(f"    Direct prev-key[:64] shifts (nats): ~({float(s_prev[ID_T]):+.2f}) 。({float(s_prev[ID_P]):+.2f}) \\n({float(s_prev[ID_N]):+.2f}) 你({float(s_prev[m.id['你']]):+.2f}) 愛({float(s_prev[m.id['愛']]):+.2f}) 我({float(s_prev[m.id['我']]):+.2f})")
        print(f"      top+ prev: {fmt_top(top5_prev_pos.values, top5_prev_pos.indices)} | top- prev: {fmt_top(top5_prev_neg.values, top5_prev_neg.indices, neg=True)}")

    # Contrast Family B: post-sign (P + X + Y, query at Y where ids[t-1]=X)
    print("\n[P2c] Contrast Family B (12 matched post-sign prompts P + X + Y, query at Y where ids[t-1]=X):")
    famB_q = {h: {s: [] for s in signs} for h in all_attn_heads}
    famB_attn_prev = {h: {s: [] for s in signs} for h in all_attn_heads}  # attn on t-1 (pos of X)
    famB_attn_self = {h: {s: [] for s in signs} for h in all_attn_heads}  # attn on t (pos of Y, shifted k[:64] from X)
    for p, y in zip(A2_PREFIXES, B_NEXT_WORDS):
        for s in signs:
            txt = p + s + y
            t_ids = torch.tensor([m.encode(txt)], dtype=torch.long)
            rec = {}
            forward_custom(m, t_ids, record=rec)
            for h in all_attn_heads:
                famB_q[h][s].append(rec[f"{h}.q"][0, -1])
                famB_attn_prev[h][s].append(float(rec[f"{h}.a"][0, -1, -2]))
                famB_attn_self[h][s].append(float(rec[f"{h}.a"][0, -1, -1]))
    print(f"  {'Head':9s} | {'r_qB(~-。)':>10s} {'r_qB(~-\\n)':>10s} | {'a(t-1|X=~)':>10s} {'a(t-1|X=。)':>10s} {'a(t-1|X=\\n)':>11s} | {'a(self|X=~)':>11s} {'a(self|X=。)':>11s}")
    for h in all_attn_heads:
        short = HEAD_SHORT.get(h, "PTR")
        qt = torch.stack(famB_q[h]["~"])
        qp = torch.stack(famB_q[h]["。"])
        qn = torch.stack(famB_q[h]["\n"])
        rq_tp = float((qt - qp).norm(dim=-1).mean()) / rms_q_corpus[h]
        rq_tn = float((qt - qn).norm(dim=-1).mean()) / rms_q_corpus[h]
        ap_t = sum(famB_attn_prev[h]["~"]) / 12
        ap_p = sum(famB_attn_prev[h]["。"]) / 12
        ap_n = sum(famB_attn_prev[h]["\n"]) / 12
        as_t = sum(famB_attn_self[h]["~"]) / 12
        as_p = sum(famB_attn_self[h]["。"]) / 12
        print(f"  {short:9s} | {rq_tp:10.4f} {rq_tn:10.4f} | {100*ap_t:9.2f}% {100*ap_p:9.2f}% {100*ap_n:10.2f}% | {100*as_t:10.2f}% {100*as_p:10.2f}%")

    # Contrast Family C: key-side D34 earlier-sign contrast (head + X + span + 。)
    print("\n[P4a] Contrast Family C (12 templates head + X + span + 。, query at final 。, key-side sign reading):")
    famC_attn_j = {h: {s: [] for s in signs} for h in all_attn_heads}
    famC_attn_j1 = {h: {s: [] for s in signs} for h in all_attn_heads}
    for hd, sp in C_TEMPLATES:
        j_x = len(m.encode(hd))
        for s in signs:
            txt = hd + s + sp + "。"
            t_ids = torch.tensor([m.encode(txt)], dtype=torch.long)
            rec = {}
            forward_custom(m, t_ids, record=rec)
            for h in all_attn_heads:
                famC_attn_j[h][s].append(float(rec[f"{h}.a"][0, -1, j_x]))
                famC_attn_j1[h][s].append(float(rec[f"{h}.a"][0, -1, j_x + 1]))
    print(f"  {'Head':9s} | {'a(j_X|X=~)':>10s} {'a(j_X|X=。)':>10s} {'a(j_X|X=\\n)':>11s} | {'span(j,j+1)|~':>13s} {'span|。':>8s} {'span|\\n':>8s} | {'|Δspan(~-。)|':>13s}")
    for h in all_attn_heads:
        short = HEAD_SHORT.get(h, "PTR")
        aj_t = sum(famC_attn_j[h]["~"]) / 12
        aj_p = sum(famC_attn_j[h]["。"]) / 12
        aj_n = sum(famC_attn_j[h]["\n"]) / 12
        sp_t = sum(a + b for a, b in zip(famC_attn_j[h]["~"], famC_attn_j1[h]["~"])) / 12
        sp_p = sum(a + b for a, b in zip(famC_attn_j[h]["。"], famC_attn_j1[h]["。"])) / 12
        sp_n = sum(a + b for a, b in zip(famC_attn_j[h]["\n"], famC_attn_j1[h]["\n"])) / 12
        s_key = sum(abs((a1 + b1) - (a2 + b2)) for a1, b1, a2, b2 in zip(
            famC_attn_j[h]["~"], famC_attn_j1[h]["~"], famC_attn_j[h]["。"], famC_attn_j1[h]["。"]
        )) / 12
        print(f"  {short:9s} | {100*aj_t:9.2f}% {100*aj_p:9.2f}% {100*aj_n:10.2f}% | {100*sp_t:12.2f}% {100*sp_p:7.2f}% {100*sp_n:7.2f}% | {100*s_key:11.2f} pp")

    # ==================================================================
    # PART 3: PER-HEAD KNOCKDOWN ON 200 POEMS (T3, T4, T5, P3)
    # ==================================================================
    print("\n" + "=" * 78)
    print("PART 3: PER-HEAD KNOCKDOWN ON 200 STOCK POEMS (FORCED READING)")
    print("=" * 78)

    # Precompute stanza age for every position t in 0..79 (distance since last ~ strictly before t)
    stanza_chars = torch.full((200, 80), -1, dtype=torch.long)
    is_later_stanza = torch.zeros((200, 80), dtype=torch.bool)
    last_tilde_idx = torch.full((200, 80), -1, dtype=torch.long)
    for b in range(200):
        lt = -1
        for t in range(80):
            if lt >= 0:
                stanza_chars[b, t] = t - lt - 1
                is_later_stanza[b, t] = (lt > 0)
                last_tilde_idx[b, t] = lt
            if int(ids_200[b, t]) == ID_T:
                lt = t

    mask_after_p = (ids_in == ID_P)                                   # [200, 80]
    mask_after_p_young_later = mask_after_p & is_later_stanza & (stanza_chars >= 1) & (stanza_chars <= 5)
    mask_after_p_young_first = mask_after_p & (~is_later_stanza) & (stanza_chars >= 1) & (stanza_chars <= 5)
    mask_after_p_old = mask_after_p & (stanza_chars >= 6)
    mask_after_word = (tmap[ids_in] == 5)
    mask_tilde_sites = (ids_next == ID_T)                              # actual emitted ~ sites
    mask_high_tilde = (probs_stock[:, :80, ID_T] >= 0.15)              # high-P(~) candidate sites
    mask_period_sites = (ids_next == ID_P)
    mask_nl_sites = (ids_next == ID_N)

    print(f"Position counts: after_。={int(mask_after_p.sum())} (young_later 1-5: {int(mask_after_p_young_later.sum())}, young_first 1-5: {int(mask_after_p_young_first.sum())}, old 6+: {int(mask_after_p_old.sum())})")
    print(f"Emission site counts: actual_~={int(mask_tilde_sites.sum())}, high_P(~)>=0.15={int(mask_high_tilde.sum())}, actual_。={int(mask_period_sites.sum())}, actual_\\n={int(mask_nl_sites.sum())}")

    # Mean head outputs over corpus (for mean-ablation control)
    head_means = {h: rec_stock[f"{h}.out"][:, :80, :].mean(dim=(0, 1)) for h in HEADS}

    # Build D34 link-cut masks for every head (at every 。 position, mask out its opening ~ in attention scores)
    link_cut_base = torch.zeros((200, 81, 81), dtype=lp_stock.dtype)
    for b in range(200):
        for t in range(80):
            if bool(mask_after_p[b, t]) and int(last_tilde_idx[b, t]) >= 0:
                link_cut_base[b, t, int(last_tilde_idx[b, t])] = -torch.inf

    # Check D34 anchor: L0H0 attention from 。 to opening ~ in young later stanzas
    d34_attns = {h: [] for h in HEADS}
    for b in range(200):
        for t in range(80):
            if bool(mask_after_p_young_later[b, t]):
                lt = int(last_tilde_idx[b, t])
                if lt > 0 and int(ids_200[b, lt - 1]) == ID_P:
                    for h in HEADS:
                        d34_attns[h].append(float(rec_stock[f"{h}.a"][b, t, lt]))
    print(f"\nD34 young-stanza (1-5 chars after 。~) attention from 。 to opening ~ (n={len(d34_attns[HEADS[0]])}):")
    print("  " + "  ".join(f"{HEAD_SHORT[h]}={100*sum(d34_attns[h])/len(d34_attns[h]):.2f}%" for h in HEADS) + "  (D34 ref L0H0: 71.2%)")

    # Conditions to evaluate on 200 stock poems
    kd_specs = [
        ("STOCK", {}),
        ("-L0H0", {"zero_heads": {"layers.0.heads.0"}}),
        ("-L0H1", {"zero_heads": {"layers.0.heads.1"}}),
        ("-L1H0", {"zero_heads": {"layers.1.heads.0"}}),
        ("-L1H1", {"zero_heads": {"layers.1.heads.1"}}),
        ("-ALL4", {"zero_heads": set(HEADS)}),
        ("-PTR", {"mute_pointer": True}),
        ("mean-L0H0", {"mean_ablate": {"layers.0.heads.0": head_means["layers.0.heads.0"]}}),
        ("mean-L0H1", {"mean_ablate": {"layers.0.heads.1": head_means["layers.0.heads.1"]}}),
        ("mean-L1H0", {"mean_ablate": {"layers.1.heads.0": head_means["layers.1.heads.0"]}}),
        ("mean-L1H1", {"mean_ablate": {"layers.1.heads.1": head_means["layers.1.heads.1"]}}),
        ("cut-L0H0", {"link_cut_masks": {"layers.0.heads.0": link_cut_base}}),
        ("cut-L0H1", {"link_cut_masks": {"layers.0.heads.1": link_cut_base}}),
        ("cut-L1H0", {"link_cut_masks": {"layers.1.heads.0": link_cut_base}}),
        ("cut-L1H1", {"link_cut_masks": {"layers.1.heads.1": link_cut_base}}),
    ]

    lp_cond = {}
    probs_cond = {}
    for cname, kwargs in kd_specs:
        if cname == "STOCK":
            lp_cond[cname] = lp_stock[:, :80, :]
            probs_cond[cname] = probs_stock[:, :80, :]
        else:
            lp_c = forward_custom(m, ids_200, **kwargs)[:, :80, :]
            lp_cond[cname] = lp_c
            probs_cond[cname] = lp_c.exp()

    p0 = probs_cond["STOCK"]
    lp0 = lp_cond["STOCK"]

    def metric_delta(pc, mask, tok_id):
        # Returns (stock_val, cond_val, delta_pt, ci_lo, ci_hi) in probability units (0..1)
        m_f = mask.to(p0.dtype)
        den = m_f.sum(dim=1)  # [200]
        s0 = (p0[:, :, tok_id] * m_f).sum(dim=1)
        s1 = (pc[:, :, tok_id] * m_f).sum(dim=1)
        base = float(s0.sum() / den.sum())
        val = float(s1.sum() / den.sum())
        pt, lo, hi = bootstrap_ratio_ci(s1 - s0, den, boot_200)
        return base, val, pt, lo, hi

    def dlogp_metric(lpc, mask, tok_id):
        m_f = mask.to(lp0.dtype)
        den = m_f.sum(dim=1)
        diff = ((lpc[:, :, tok_id] - lp0[:, :, tok_id]) * m_f).sum(dim=1)
        return bootstrap_ratio_ci(diff, den, boot_200)

    print("\n[T3, T4, T5 & P3a] Primary knockdown table (percentage points ΔP = P_cond - P_stock; [95% poem bootstrap CI]):")
    # Print stock baselines first
    b_tp = float(p0[:, :, ID_T][mask_after_p].mean())
    b_np = float(p0[:, :, ID_N][mask_after_p].mean())
    b_pp = float(p0[:, :, ID_P][mask_after_p].mean())
    b_pt_site = float(p0[:, :, ID_P][mask_tilde_sites].mean())
    b_phigh = float(p0[:, :, ID_P][mask_high_tilde].mean())
    b_nw = float(p0[:, :, ID_N][mask_after_word].mean())
    b_ty_lat = float(p0[:, :, ID_T][mask_after_p_young_later].mean())
    b_ty_fst = float(p0[:, :, ID_T][mask_after_p_young_first].mean())
    b_told = float(p0[:, :, ID_T][mask_after_p_old].mean())
    print(f"  STOCK baselines: P(~|。)= {100*b_tp:.2f}% (young_later={100*b_ty_lat:.2f}%, young_first={100*b_ty_fst:.2f}%, old={100*b_told:.2f}%)")
    print(f"                   P(\\n|。)= {100*b_np:.2f}%  P(。|。)= {100*b_pp:.2f}%  P(\\n|word)= {100*b_nw:.2f}%")
    print(f"                   P(。|actual ~ sites)= {100*b_pt_site:.2f}%  P(。|P(~)>=0.15)= {100*b_phigh:.2f}%")

    print("\n  Condition | ΔP(~|。) [95% CI] pp       | ΔP(\\n|。) [95% CI] pp      | ΔP(。|~sites) [95% CI] pp  | ΔP(。|P~>=.15) pp")
    t3_res = {}
    t4_res = {}
    t5_res = {}
    for cname, _ in kd_specs[1:]:
        pc = probs_cond[cname]
        _, _, d_tp, lo_tp, hi_tp = metric_delta(pc, mask_after_p, ID_T)
        _, _, d_np, lo_np, hi_np = metric_delta(pc, mask_after_p, ID_N)
        _, _, d_ps, lo_ps, hi_ps = metric_delta(pc, mask_tilde_sites, ID_P)
        _, _, d_ph, lo_ph, hi_ph = metric_delta(pc, mask_high_tilde, ID_P)
        if cname in ("-L0H0", "-L0H1", "-L1H0", "-L1H1"):
            t3_res[cname] = (d_tp, lo_tp, hi_tp)
            t4_res[cname] = (d_ps, lo_ps, hi_ps)
            t5_res[cname] = (d_np, lo_np, hi_np)
        print(
            f"  {cname:9s} | {100*d_tp:+6.2f} [{100*lo_tp:+6.2f},{100*hi_tp:+6.2f}] | "
            f"{100*d_np:+6.2f} [{100*lo_np:+6.2f},{100*hi_np:+6.2f}] | "
            f"{100*d_ps:+6.2f} [{100*lo_ps:+6.2f},{100*hi_ps:+6.2f}] | "
            f"{100*d_ph:+6.2f} [{100*lo_ph:+6.2f},{100*hi_ph:+6.2f}]"
        )

    print("\n[P3b] Stanza-age breakdown of ΔP(~ | after 。) and ΔP(\\n | after word), plus mean ΔlogP at sign sites:")
    print("  Condition | ΔP(~|。 young_lat) | ΔP(~|。 young_1st) | ΔP(~|。 old 6+) | ΔP(\\n|word) | ΔlogP(~|。) | ΔlogP(\\n|。) | ΔlogP(。|~site)")
    for cname, _ in kd_specs[1:]:
        pc = probs_cond[cname]
        lpc = lp_cond[cname]
        _, _, dy_l, _, _ = metric_delta(pc, mask_after_p_young_later, ID_T)
        _, _, dy_f, _, _ = metric_delta(pc, mask_after_p_young_first, ID_T)
        _, _, dold, _, _ = metric_delta(pc, mask_after_p_old, ID_T)
        _, _, dnw, _, _ = metric_delta(pc, mask_after_word, ID_N)
        dl_tp, _, _ = dlogp_metric(lpc, mask_after_p, ID_T)
        dl_np, _, _ = dlogp_metric(lpc, mask_after_p, ID_N)
        dl_ps, _, _ = dlogp_metric(lpc, mask_tilde_sites, ID_P)
        print(
            f"  {cname:9s} | {100*dy_l:+15.2f} pp | {100*dy_f:+15.2f} pp | {100*dold:+12.2f} pp | "
            f"{100*dnw:+8.2f} pp | {dl_tp:+11.4f} | {dl_np:+11.4f} | {dl_ps:+15.4f}"
        )

    print("\n[P3c] Full 3x3 sign probability matrix P(emit c' | actual emitted char c) across knockdowns:")
    for cname in ["STOCK", "-L0H0", "-L0H1", "-L1H0", "-L1H1", "-ALL4", "-PTR"]:
        pc = probs_cond[cname]
        print(f"  {cname}:")
        for rname, rmask in [("actual=~", mask_tilde_sites), ("actual=。", mask_period_sites), ("actual=\\n", mask_nl_sites)]:
            pt = float(pc[:, :, ID_T][rmask].mean())
            pp = float(pc[:, :, ID_P][rmask].mean())
            pn = float(pc[:, :, ID_N][rmask].mean())
            print(f"    {rname:10s} -> P(~)={100*pt:6.2f}%  P(。)={100*pp:6.2f}%  P(\\n)={100*pn:6.2f}%")

    # ==================================================================
    # PART 4: READING-SIDE JSD BLURRING & D39 SIGN-BLINDING (P4)
    # ==================================================================
    print("\n" + "=" * 78)
    print("PART 4: READING-SIDE SIGN BLURRING (JSD ON FAMILIES A, B, C) & SIGN-BLINDING")
    print("=" * 78)

    jsd_conds = [
        ("STOCK", {}),
        ("-L0H0", {"zero_heads": {"layers.0.heads.0"}}),
        ("-L0H1", {"zero_heads": {"layers.0.heads.1"}}),
        ("-L1H0", {"zero_heads": {"layers.1.heads.0"}}),
        ("-L1H1", {"zero_heads": {"layers.1.heads.1"}}),
        ("-ALL4", {"zero_heads": set(HEADS)}),
        ("-PTR", {"mute_pointer": True}),
    ]

    print("\n[P4b] Contrast Family A (P + X): next-token JSD(P(·|P+~), P(·|P+。)) and pairwise JSDs (nats):")
    base_jsd_A = None
    for cname, kwargs in jsd_conds:
        j_tp, j_tn, j_pn = [], [], []
        j_tp_a1, j_tp_a2 = [], []
        for idx_p, p in enumerate(A_PREFIXES):
            lps = {}
            for s in signs:
                t_ids = torch.tensor([m.encode(p + s)], dtype=torch.long)
                lps[s] = forward_custom(m, t_ids, **kwargs)[0, -1]
            v_tp = float(jsd_nats(lps["~"], lps["。"]))
            j_tp.append(v_tp)
            j_tn.append(float(jsd_nats(lps["~"], lps["\n"])))
            j_pn.append(float(jsd_nats(lps["。"], lps["\n"])))
            (j_tp_a1 if idx_p < 12 else j_tp_a2).append(v_tp)
        m_tp = sum(j_tp) / len(j_tp)
        m_tn = sum(j_tn) / len(j_tn)
        m_pn = sum(j_pn) / len(j_pn)
        if base_jsd_A is None:
            base_jsd_A = m_tp
        rel = 100.0 * (m_tp - base_jsd_A) / base_jsd_A
        print(f"  {cname:7s} | JSD(~,。)={m_tp:.4f} ({rel:+6.1f}%) [A1={sum(j_tp_a1)/12:.4f}, A2={sum(j_tp_a2)/12:.4f}] | JSD(~,\\n)={m_tn:.4f} | JSD(。,\\n)={m_pn:.4f}")

    print("\n[P4c] Contrast Family B (P + X + Y, distance 1 from sign — residual cannot carry X directly!):")
    base_jsd_B = None
    for cname, kwargs in jsd_conds:
        j_tp, j_tn, j_pn = [], [], []
        for p, y in zip(A2_PREFIXES, B_NEXT_WORDS):
            lps = {}
            for s in signs:
                t_ids = torch.tensor([m.encode(p + s + y)], dtype=torch.long)
                lps[s] = forward_custom(m, t_ids, **kwargs)[0, -1]
            j_tp.append(float(jsd_nats(lps["~"], lps["。"])))
            j_tn.append(float(jsd_nats(lps["~"], lps["\n"])))
            j_pn.append(float(jsd_nats(lps["。"], lps["\n"])))
        m_tp = sum(j_tp) / len(j_tp)
        m_tn = sum(j_tn) / len(j_tn)
        m_pn = sum(j_pn) / len(j_pn)
        if base_jsd_B is None:
            base_jsd_B = m_tp
        rel = 100.0 * (m_tp - base_jsd_B) / base_jsd_B
        print(f"  {cname:7s} | JSD(~,。)={m_tp:.4f} ({rel:+6.1f}%) | JSD(~,\\n)={m_tn:.4f} | JSD(。,\\n)={m_pn:.4f}")

    print("\n[P4d] Contrast Family C (head + X + span + 。, D34 stanza-closing brake at final 。):")
    base_gap_C = None
    base_jsd_C = None
    for cname, kwargs in jsd_conds:
        pt_t, pt_p, pt_n = [], [], []
        pn_t, pn_p, pn_n = [], [], []
        j_tp = []
        for hd, sp in C_TEMPLATES:
            lps = {}
            for s in signs:
                t_ids = torch.tensor([m.encode(hd + s + sp + "。")], dtype=torch.long)
                lps[s] = forward_custom(m, t_ids, **kwargs)[0, -1]
            pt_t.append(float(lps["~"][ID_T].exp()))
            pt_p.append(float(lps["。"][ID_T].exp()))
            pt_n.append(float(lps["\n"][ID_T].exp()))
            pn_t.append(float(lps["~"][ID_N].exp()))
            pn_p.append(float(lps["。"][ID_N].exp()))
            pn_n.append(float(lps["\n"][ID_N].exp()))
            j_tp.append(float(jsd_nats(lps["~"], lps["。"])))
        mt, mp, mn = sum(pt_t) / 12, sum(pt_p) / 12, sum(pt_n) / 12
        gap_tp = mp - mt
        gap_tn = mn - mt
        mj = sum(j_tp) / 12
        if base_gap_C is None:
            base_gap_C = gap_tp
            base_jsd_C = mj
        rem_pct = 100.0 * (1.0 - gap_tp / base_gap_C) if abs(base_gap_C) > 1e-9 else 0.0
        j_rel = 100.0 * (mj - base_jsd_C) / base_jsd_C
        print(
            f"  {cname:7s} | P(~|X=~)={100*mt:5.2f}% P(~|X=。)={100*mp:5.2f}% P(~|X=\\n)={100*mn:5.2f}% | "
            f"gap(。-~)={100*gap_tp:+6.2f} pp (removed {rem_pct:+5.1f}%) | gap(\\n-~)={100*gap_tn:+6.2f} pp | JSD(~,。)={mj:.4f} ({j_rel:+6.1f}%)"
        )

    # P4e: D39 input-side sign-averaging attribution (global + selective per L0 head)
    print("\n[P4e] D39 Reading-side sign-averaging attribution (averaging input.word of ~, 。, \\n — and ~, 。 alone):")
    for grp_name, grp_ids in [("avg(~,。,\\n)", [ID_T, ID_P, ID_N]), ("avg(~,。)", [ID_T, ID_P])]:
        emb_avg = m.embed.clone()
        mean_vec = m.embed[grp_ids].mean(dim=0)
        for gid in grp_ids:
            emb_avg[gid] = mean_vec
        rec_blind = {}
        lp_blind = forward_custom(m, ids_200, override_embed=emb_avg, record=rec_blind)[:, :80, :]
        p_blind = lp_blind.exp()
        print(f"\n  Global input-side {grp_name} on 200 poems:")
        # Measure each head's output change & attention TV change overall, at sign-steps, and at post-sign steps
        for h in HEADS:
            out0 = rec_stock[f"{h}.out"][:, :80, :]
            out1 = rec_blind[f"{h}.out"][:, :80, :]
            rel_all = float((out1 - out0).pow(2).sum(-1).mean().sqrt() / out0.pow(2).sum(-1).mean().sqrt())
            mask_s = (ids_in == ID_T) | (ids_in == ID_P) | (ids_in == ID_N)
            rel_s = float((out1 - out0)[mask_s].pow(2).sum(-1).mean().sqrt() / out0[mask_s].pow(2).sum(-1).mean().sqrt())
            # Attention TV = 0.5 * sum_j |a1 - a0|
            a0 = rec_stock[f"{h}.a"][:, :80, :80]
            a1 = rec_blind[f"{h}.a"][:, :80, :80]
            tv_all = float(0.5 * (a1 - a0).abs().sum(-1).mean())
            tv_p = float(0.5 * (a1 - a0)[mask_after_p].abs().sum(-1).mean())
            # D34 link attention under sign-blinding
            d34_b = []
            for b in range(200):
                for t in range(80):
                    if bool(mask_after_p_young_later[b, t]):
                        lt = int(last_tilde_idx[b, t])
                        if lt > 0 and int(ids_200[b, lt - 1]) == ID_P:
                            d34_b.append(float(rec_blind[f"{h}.a"][b, t, lt]))
            print(f"    {HEAD_SHORT[h]}: rel_Δout(all)={100*rel_all:5.2f}%  rel_Δout(signs)={100*rel_s:5.2f}% | attn_TV(all)={100*tv_all:5.2f}%  attn_TV(at 。)={100*tv_p:5.2f}% | D34_link={100*sum(d34_b)/len(d34_b):5.2f}%")
        # Also output shifts under global input sign-blinding
        _, _, d_tp, _, _ = metric_delta(p_blind, mask_after_p, ID_T)
        _, _, d_np, _, _ = metric_delta(p_blind, mask_after_p, ID_N)
        _, _, d_ps, _, _ = metric_delta(p_blind, mask_tilde_sites, ID_P)
        print(f"    Output shift (global {grp_name}): ΔP(~|。)={100*d_tp:+.2f} pp  ΔP(\\n|。)={100*d_np:+.2f} pp  ΔP(。|~sites)={100*d_ps:+.2f} pp")

        # Selective reading-side blinding of L0H0 alone vs L0H1 alone (leaving residual + other heads intact!)
        h0_blind = rms_norm(emb_avg[ids_200])
        for h_sel in ["layers.0.heads.0", "layers.0.heads.1"]:
            lp_sel = forward_custom(m, ids_200, override_head_h0={h_sel: h0_blind})[:, :80, :]
            p_sel = lp_sel.exp()
            _, _, d_tp, _, _ = metric_delta(p_sel, mask_after_p, ID_T)
            _, _, d_np, _, _ = metric_delta(p_sel, mask_after_p, ID_N)
            _, _, d_ps, _, _ = metric_delta(p_sel, mask_tilde_sites, ID_P)
            _, _, d_yl, _, _ = metric_delta(p_sel, mask_after_p_young_later, ID_T)
            print(f"    Selective {grp_name} into {HEAD_SHORT[h_sel]} ONLY: ΔP(~|。)={100*d_tp:+.2f} pp (young_lat={100*d_yl:+.2f} pp)  ΔP(\\n|。)={100*d_np:+.2f} pp  ΔP(。|~sites)={100*d_ps:+.2f} pp")

    # ==================================================================
    # PART 5: FREE-WRITING KNOCKDOWN (200 POEMS PER CONDITION, P5)
    # ==================================================================
    print("\n" + "=" * 78)
    print("PART 5: FREE-WRITING KNOCKDOWN (200 POEMS, SEEDS 1..200, TEMP 0.85)")
    print("=" * 78)
    free_specs = [
        ("STOCK", None),
        ("-L0H0", {"layers.0.heads.0"}),
        ("-L0H1", {"layers.0.heads.1"}),
        ("-L1H0", {"layers.1.heads.0"}),
        ("-L1H1", {"layers.1.heads.1"}),
    ]
    print(f"  {'Cond':6s} | {'~/poem':>6s} {'。/poem':>6s} {'\\n/poem':>7s} | {'~|。':>6s} {'\\n|。':>6s} {'。|。':>6s} | {'~aft。':>6s} | {'distBG':>6s} {'medStz':>6s}")
    free_samples = {}
    for cname, zh in free_specs:
        p_list = poems_200 if zh is None else generate_batch(m, seeds_200, n=80, temperature=0.85, prompt="~", zero_heads=zh, batch_size=50)
        st = compute_poem_stats(p_list, m)
        free_samples[cname] = p_list[0]
        print(
            f"  {cname:6s} | {st['tilde_per_poem']:6.3f} {st['period_per_poem']:6.3f} {st['nl_per_poem']:7.3f} | "
            f"{100*st['p_tilde_after_p']:5.2f}% {100*st['p_nl_after_p']:5.2f}% {100*st['p_p_after_p']:5.2f}% | "
            f"{100*st['frac_tilde_after_p']:5.1f}% | {st['distinct_bigrams']:6.3f} {st['med_stanza_len']:6d}"
        )
    print("\n  Seed 1 samples (newlines shown as ⏎):")
    for cname, txt in free_samples.items():
        print(f"    {cname:6s}: {txt.replace(chr(10), '⏎')}")

    # ==================================================================
    # PART 6: PREREGISTERED VERDICT EVALUATION (T1–T5)
    # ==================================================================
    print("\n" + "=" * 78)
    print("PART 6: PREREGISTERED TESTS (T1-T5) & VERDICT")
    print("=" * 78)

    # T1: S_attn_A(L0H0) largest, >= 0.08, and >= 1.5x second largest
    s_sorted = sorted([(S_attn_A[h], HEAD_SHORT[h]) for h in HEADS], reverse=True)
    t1_ratio = s_sorted[0][0] / s_sorted[1][0] if s_sorted[1][0] > 0 else float("inf")
    t1_pass = (s_sorted[0][1] == "L0H0") and (s_sorted[0][0] >= 0.08) and (t1_ratio >= 1.5)
    print(f"  T1 (Query-side attn redirection S_attn_A): {'PASS' if t1_pass else 'FAIL'}")
    print(f"     Ranking: " + ", ".join(f"{nm}={100*val:.2f} pp" for val, nm in s_sorted) + f" | top/2nd={t1_ratio:.2f}x (bars: L0H0 top, >=8.00 pp, >=1.50x)")

    # T2: r_q_A(L0H0) largest, >= 0.30, and >= 1.2x second largest
    q_sorted = sorted([(r_q_A[h], HEAD_SHORT[h]) for h in HEADS], reverse=True)
    t2_ratio = q_sorted[0][0] / q_sorted[1][0] if q_sorted[1][0] > 0 else float("inf")
    t2_pass = (q_sorted[0][1] == "L0H0") and (q_sorted[0][0] >= 0.30) and (t2_ratio >= 1.2)
    print(f"  T2 (Query-vector separation r_q_A):        {'PASS' if t2_pass else 'FAIL'}")
    print(f"     Ranking: " + ", ".join(f"{nm}={val:.4f}" for val, nm in q_sorted) + f" | top/2nd={t2_ratio:.2f}x (bars: L0H0 top, >=0.30, >=1.20x)")

    # T3: Exactly one head |ΔP(~|。)| > 3.0 pp with 95% CI excl 0, and it is L0H0
    t3_clearing = []
    for h in HEADS:
        cname = "-" + HEAD_SHORT[h]
        d, lo, hi = t3_res[cname]
        ci_excl0 = (lo > 0) or (hi < 0)
        if abs(d) > 0.03 and ci_excl0:
            t3_clearing.append(HEAD_SHORT[h])
    t3_pass = (t3_clearing == ["L0H0"])
    print(f"  T3 (Single-head knockdown ΔP(~|。)):       {'PASS' if t3_pass else 'FAIL'}")
    print("     Values: " + ", ".join(f"{HEAD_SHORT[h]}={100*t3_res['-'+HEAD_SHORT[h]][0]:+.2f} pp [{100*t3_res['-'+HEAD_SHORT[h]][1]:+.2f},{100*t3_res['-'+HEAD_SHORT[h]][2]:+.2f}]" for h in HEADS))
    print(f"     Clearing >3.00 pp & CI excl 0: {t3_clearing} (bar: exactly ['L0H0'])")

    # T4: L0H0 gives ΔP(。|~sites) >= +1.0 pp (CI > 0) and is largest positive
    t4_vals = [(t4_res["-" + HEAD_SHORT[h]][0], t4_res["-" + HEAD_SHORT[h]][1], t4_res["-" + HEAD_SHORT[h]][2], HEAD_SHORT[h]) for h in HEADS]
    t4_sorted = sorted(t4_vals, key=lambda x: x[0], reverse=True)
    t4_pass = (t4_sorted[0][3] == "L0H0") and (t4_sorted[0][0] >= 0.01) and (t4_sorted[0][1] > 0)
    print(f"  T4 (Sign blurring ΔP(。|~sites)):          {'PASS' if t4_pass else 'FAIL'}")
    print("     Values: " + ", ".join(f"{nm}={100*d:+.2f} pp [{100*lo:+.2f},{100*hi:+.2f}]" for d, lo, hi, nm in t4_sorted) + " (bar: L0H0 top, >=+1.00 pp, CI>0)")

    # T5: Exactly one head |ΔP(\n|。)| > 1.5 pp with 95% CI excl 0, and it is L0H0
    t5_clearing = []
    for h in HEADS:
        cname = "-" + HEAD_SHORT[h]
        d, lo, hi = t5_res[cname]
        ci_excl0 = (lo > 0) or (hi < 0)
        if abs(d) > 0.015 and ci_excl0:
            t5_clearing.append(HEAD_SHORT[h])
    t5_pass = (t5_clearing == ["L0H0"])
    print(f"  T5 (Line-break separation ΔP(\\n|。)):      {'PASS' if t5_pass else 'FAIL'}")
    print("     Values: " + ", ".join(f"{HEAD_SHORT[h]}={100*t5_res['-'+HEAD_SHORT[h]][0]:+.2f} pp [{100*t5_res['-'+HEAD_SHORT[h]][1]:+.2f},{100*t5_res['-'+HEAD_SHORT[h]][2]:+.2f}]" for h in HEADS))
    print(f"     Clearing >1.50 pp & CI excl 0: {t5_clearing} (bar: exactly ['L0H0'])")

    n_pass = sum([t1_pass, t2_pass, t3_pass, t4_pass, t5_pass])
    max_s = max(S_attn_A[h] for h in HEADS)
    max_rq = max(r_q_A[h] for h in HEADS)
    max_t3 = max(abs(t3_res["-" + HEAD_SHORT[h]][0]) for h in HEADS)
    max_t4 = max(abs(t4_res["-" + HEAD_SHORT[h]][0]) for h in HEADS)
    max_t5 = max(abs(t5_res["-" + HEAD_SHORT[h]][0]) for h in HEADS)
    no_struct = (max_s < 0.04) and (max_rq < 0.15) and (max_t3 < 0.01) and (max_t4 < 0.005) and (max_t5 < 0.005)

    if n_pass == 5:
        verdict = "SUPPORTED"
    elif 1 <= n_pass <= 4:
        verdict = "PARTIALLY SUPPORTED"
    elif no_struct:
        verdict = "NO STRUCTURE"
    else:
        verdict = "REFUTED"

    print(f"\n  >>> PREREGISTERED VERDICT: {verdict} ({n_pass} of 5 tests passed) <<<")

    # ------------------------------------------------------------------
    # GATE 1 (end): Weights sha256 unchanged
    # ------------------------------------------------------------------
    sha_m_end = sha256_file(model_path)
    sha_c_end = sha256_file(config_path)
    print("\n--- END CHECKS ---")
    print(f"Gate 1a (end)   model.safetensors sha256: {sha_m_end} ({'OK' if sha_m_end == EXPECTED_MODEL_SHA256 else 'FAIL'})")
    print(f"Gate 1b (end)   config.json sha256:       {sha_c_end} ({'OK' if sha_c_end == EXPECTED_CONFIG_SHA256 else 'FAIL'})")
    assert sha_m_end == EXPECTED_MODEL_SHA256
    assert sha_c_end == EXPECTED_CONFIG_SHA256
    print(f"Elapsed: {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
