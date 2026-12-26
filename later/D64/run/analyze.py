"""D64 — Independent-Engine Replication of D48 ("Rhyme by echo" Null & Seed-Coupling Collapse).

Independent re-implementation from first principles against daughter.py and W['descriptors'][96:128].
Preregistered in PREREG.md (frozen before running; sha256 verified at start and end).
Weights file is strictly read-only; bytecode writing is disabled.
"""
import hashlib
import os
import resource
import sys
import time
import traceback
from collections import Counter

sys.dont_write_bytecode = True

RUN_DIR = os.path.dirname(os.path.abspath(__file__))
LANE_DIR = os.path.dirname(os.path.dirname(RUN_DIR))
sys.path.insert(0, LANE_DIR)

import torch  # noqa: E402
from tools.common import WDIR, load  # noqa: E402

torch.set_num_threads(1)
torch.set_grad_enabled(False)
sys.stdout.reconfigure(line_buffering=True)

T0 = time.time()

EXPECTED_WEIGHTS_SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
EXPECTED_PREREG_SHA = "88868b133c8319cf2ca86c29a4a7ec1b01027337b1298230a635f395270b88fb"

N_GEN = 80
TEMP = 0.85
COUPLED_SEEDS = list(range(4801, 4811))        # Phase 1: 10 coupled seeds/prime (D48 T1)
UNPRIMED_SEEDS = list(range(48001, 48241))     # Phase 1: 240 unprimed '~' baseline poems
IND_BASE_D48 = 480000                          # Phase 2: D48 E1 independent per-prime seeds
IND_BASE_FRESH = 640000                        # Phase 2b: fresh unseen independent seeds
N_SEEDS = 10

N_BOOT = 2000
BOOT_SEED = 20261225
BOOT_SEED_23 = 20261248
N_SHUF = 2000
SHUF_SEED = 20261226

DELIMS = frozenset("。，~\n")
EXPECTED_SIGNS = frozenset("~＊。，？！\n ")

# Anchor targets from run 20261225-neon1-D48
D48_T1_R = 0.06412605349945035   # 175/2729 (6.41%)
D48_T1_C = 0.047352721849366146  # 127/2682 (4.74%)
D48_T1_D = D48_T1_R - D48_T1_C   # +1.68 pp (+0.016773)
D48_E1_R = 0.06594634873323398   # 177/2684 (6.59%)
D48_E1_C = 0.0656158357771261    # 179/2728 (6.56%)
D48_E1_D = D48_E1_R - D48_E1_C   # +0.03 pp (+0.000331)
ANCHOR_TOL = 0.0025              # +/- 0.25 pp preregistered tolerance

# Exact 24 matched prime pairs from D48 (8 rhyme families x 3 delimiter styles)
PRIME_PAIRS = [
    ("100-a", 100, "period", "~日生一寸夜夢春時。春風吹衣秋雨如絲。白髮成舟明月成詩。春衣還君又見春時。", "~夜夢春時日生一寸。秋雨如絲春風吹衣。明月成詩白髮成舟。又見春時春衣還君。"),
    ("100-b", 100, "comma",  "~今夜春時，花落新枝。我心相思，你來相知，", "~春時今夜，新枝花落。相思我心，相知你來，"),
    ("100-c", 100, "nl",     "~明月照日\n白髮成絲\n紅燈寫字\n長歌成詩\n", "~照日明月\n成絲白髮\n寫字紅燈\n成詩長歌\n"),
    ("103-a", 103, "period", "~春風吹來。梨花早開。明月猶在。我心相愛。", "~吹來春風。早開梨花。猶在明月。相愛我心。"),
    ("103-b", 103, "comma",  "~秋霜初白，故人未還。長夜相待，舊夢猶懷，", "~初白秋霜，未還故人。相待長夜，猶懷舊夢，"),
    ("103-c", 103, "nl",     "~春花初開\n清風再來\n金玉能買\n青絲輕帶\n", "~初開春花\n再來清風\n能買金玉\n輕帶青絲\n"),
    ("104-a", 104, "period", "~秋風輕吹。青雲遠飛。故人未歸。今夜相隨。", "~輕吹秋風。遠飛青雲。未歸故人。相隨今夜。"),
    ("104-b", 104, "comma",  "~寒江流水，春花落淚。長夜又醉，此情為誰，", "~流水寒江，落淚春花。又醉長夜，為誰此情，"),
    ("104-c", 104, "nl",     "~清酒滿杯\n寒燈已睡\n白髮多歲\n春山早回\n", "~滿杯清酒\n已睡寒燈\n多歲白髮\n早回春山\n"),
    ("106-a", 106, "period", "~別離幾年。與君初見。星光照天。此歌長念。", "~幾年別離。初見與君。照天星光。長念此歌。"),
    ("106-b", 106, "comma",  "~秋風過原，白雲江邊。清歌一弦，此情長戀，", "~過原秋風，江邊白雲。一弦清歌，長戀此情，"),
    ("106-c", 106, "nl",     "~寒雨落點\n長路行遠\n燈火窗前\n君心所願\n", "~落點寒雨\n行遠長路\n窗前燈火\n所願君心\n"),
    ("109-a", 109, "period", "~明月入窗。梨花生香。秋風過江。此情未忘。", "~入窗明月。生香梨花。過江秋風。未忘此情。"),
    ("109-b", 109, "comma",  "~我歌輕唱，寒星初亮。秋雨成霜，今夜猶望，", "~輕唱我歌，初亮寒星。成霜秋雨，猶望今夜，"),
    ("109-c", 109, "nl",     "~玉燈微光\n青絲初長\n金鈴輕響\n我心猶想\n", "~微光玉燈\n初長青絲\n輕響金鈴\n猶想我心\n"),
    ("110-a", 110, "period", "~秋山清風。小窗寒燈。故人初逢。今夜有夢。", "~清風秋山。寒燈小窗。初逢故人。有夢今夜。"),
    ("110-b", 110, "comma",  "~白雪初冷，青草重生。聽你歌聲，花前久等，", "~初冷白雪，重生青草。歌聲聽你，久等花前，"),
    ("110-c", 110, "nl",     "~玉杯未冷\n春花已成\n夜歌餘聲\n我心輕疼\n", "~未冷玉杯\n已成春花\n餘聲夜歌\n輕疼我心\n"),
    ("111-a", 111, "period", "~秋夜月明。寒江水清。桃花風輕。故人未醒。", "~月明秋夜。水清寒江。風輕桃花。未醒故人。"),
    ("111-b", 111, "comma",  "~你歌我聽，我記你名。春山初青，不忘此情，", "~我聽你歌，你名我記。初青春山，此情不忘，"),
    ("111-c", 111, "nl",     "~明月照影\n秋風過鈴\n燈火流螢\n君字留名\n", "~照影明月\n過鈴秋風\n流螢燈火\n留名君字\n"),
    ("114-a", 114, "period", "~寒江水流。白雲輕舟。寒山初秋。故人長留。", "~水流寒江。輕舟白雲。初秋寒山。長留故人。"),
    ("114-b", 114, "comma",  "~玉杯清酒，青衣紅袖。夜雪白頭，此情長久，", "~清酒玉杯，紅袖青衣。白頭夜雪，長久此情，"),
    ("114-c", 114, "nl",     "~花枝依舊\n清歌相候\n寒夜暖手\n秋山同走\n", "~依舊花枝\n相候清歌\n暖手寒夜\n同走秋山\n"),
]
TARGET_ROWS = sorted({r for _, r, _, _, _ in PRIME_PAIRS})


def banner(title):
    print("\n" + "=" * 96)
    print(title)
    print("=" * 96)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fail_gate(msg):
    print(f"\nGATE FAILURE -> VERDICT: FAILED ({msg})")
    sys.exit(1)


def fmt_pct(x):
    return f"{100.0 * x:.2f}%"


def fmt_pp(x):
    return f"{100.0 * x:+.2f} pp"


def vis(text):
    return text.replace("\n", "⏎").replace(" ", "␣")


def invert_sound_descriptors(model):
    """Recover the 32x384 frozen pronunciation sheet directly from W['descriptors'][96:128].

    Each raw column s_j was mean-centered across (376 Chinese + 1 sign) to form c_j,
    rescaled to Euclidean norm 0.5, then row-centered across all 384 vocab tokens to form
    D_j = c_j - rho. Hence ||D_j + rho||^2 = 0.25 -> 2 D_j^T rho + (||rho||^2 - 0.25) = -||D_j||^2.
    """
    D = model.W["descriptors"][96:128].to(torch.float64)  # [32, 384]
    # Identify the 8 non-Chinese signs directly from row 127 (index 31) positive outliers
    sign_ids = [i for i in range(D.shape[1]) if float(D[31, i]) > 0.0]
    sign_chars = frozenset(model.vocab[i] for i in sign_ids)
    if sign_chars != EXPECTED_SIGNS or len(sign_ids) != 8:
        fail_gate(f"row-127 signs mismatch: got {sorted(sign_chars)}")
    ch_ids = [i for i in range(D.shape[1]) if i not in set(sign_ids)]

    # Solve linear system for shift rho
    design = torch.cat([2.0 * D.T, torch.ones(D.shape[1], 1, dtype=torch.float64)], dim=1)
    rhs = -(D.pow(2).sum(dim=0, keepdim=True).T)
    sol = torch.linalg.lstsq(design, rhs, driver="gelsd").solution
    rho = sol[:32, 0]
    C_rec = D + rho[:, None]

    # Row 31 equals 0 for all Chinese chars, so C_rec[31, ch] = -0.5 * (1/377) / ||s_ch - mu||
    scale_ch = 1.0 / (-C_rec[31, ch_ids] * 377.0)
    Z = C_rec[:, ch_ids] * scale_ch[None, :]
    # Since sum(Z_ch) = sum(s_ch) - 376*mu and 377*mu = sum(s_ch) + s_sign0,
    # for rows 0..30 (where s_sign0 = 0): sum(Z_ch) = mu!
    S_ch = Z + Z.sum(dim=1, keepdim=True)
    S_ch[31, :] = 0.0

    sheet = torch.zeros(32, 384, dtype=torch.float64)
    sheet[:, ch_ids] = torch.round(S_ch * 100.0) / 100.0
    sheet[31, sign_ids] = 1.0

    # Rebuild D from recovered 2-decimal sheet and compute max absolute error
    mu_rec = (sheet[:, ch_ids].sum(dim=1, keepdim=True) + sheet[:, [sign_ids[0]]]) / 377.0
    centered = sheet - mu_rec
    normed = 0.5 * centered / centered.norm(dim=0, keepdim=True)
    rebuilt = normed - normed.mean(dim=1, keepdim=True)
    max_err = float((rebuilt - D).abs().max())

    # Assign primary rhyme row: 96..114 for unique 1.00, -1 for er chars, -2 for non-Chinese signs
    row_of_id = torch.full((384,), -2, dtype=torch.long)
    for cid in ch_ids:
        ones = (sheet[:19, cid] == 1.0).nonzero(as_tuple=False).flatten().tolist()
        if len(ones) == 1:
            row_of_id[cid] = 96 + ones[0]
        elif len(ones) == 0:
            row_of_id[cid] = -1
        else:
            fail_gate(f"multiple 1.00 rhyme rows for {model.vocab[cid]}: {ones}")

    return sheet, row_of_id, ch_ids, sign_ids, max_err


class BatchedDaughterSampler:
    """Independent incremental KV-cache autoregressive sampler matching daughter.py exactly.

    Valid for equal-length prompt batches satisfying L + n_gen <= config['period'] (128).
    """

    def __init__(self, model):
        self.model = model
        self.W = model.W
        self.n_layers = model.c["layers"]
        self.n_heads = model.c["heads"]
        self.width = model.c["width"]
        self.half = self.width // 2
        self.inv_sqrt_d = self.width ** -0.5
        self.vocab_size = model.c["vocab"]
        self.period = model.c["period"]
        self.embed = model.embed
        self.unembed_t = model.unembed.T.contiguous()
        self.bias = self.W["bias"]
        self.pos = [self.W[f"position.{i}"] for i in range(self.n_heads + 1)]
        # Pre-transpose linear weights once
        self.wt = {k: v.T.contiguous() for k, v in self.W.items() if v.ndim == 2}

    @staticmethod
    def _rms(x):
        return x / (x.pow(2).mean(dim=-1, keepdim=True) + 1e-6).sqrt()

    def sample_batch(self, prompts, seeds, n_gen=N_GEN, temperature=TEMP):
        bsz = len(prompts)
        assert bsz == len(seeds) and bsz > 0
        encoded = [self.model.encode(p) for p in prompts]
        plen = len(encoded[0])
        assert all(len(e) == plen for e in encoded), "batch prompts must share equal length"
        assert plen + n_gen <= self.period, "window slide not supported in incremental sampler"

        steps = plen - 1 + n_gen
        seq = torch.zeros(bsz, plen + n_gen, dtype=torch.long)
        seq[:, :plen] = torch.tensor(encoded, dtype=torch.long)
        gens = [torch.Generator().manual_seed(int(s)) for s in seeds]

        head_names = [f"layers.{l}.heads.{h}" for l in range(self.n_layers) for h in range(self.n_heads)]
        k_buf = {nm: torch.zeros(bsz, steps, self.width, dtype=torch.float64) for nm in head_names + ["pointer"]}
        v_buf = {nm: torch.zeros(bsz, steps, self.width, dtype=torch.float64) for nm in head_names}
        prev_k_first = {nm: torch.zeros(bsz, self.half, dtype=torch.float64) for nm in head_names + ["pointer"]}

        def attn_logits(h_in, name, pos_idx, t_step):
            k_now = h_in @ self.wt[name + ".k"]
            k_buf[name][:, t_step, :self.half] = prev_k_first[name]
            k_buf[name][:, t_step, self.half:] = k_now[:, self.half:]
            prev_k_first[name] = k_now[:, :self.half]
            q_now = h_in @ self.wt[name + ".q"]
            dot = torch.bmm(k_buf[name][:, :t_step + 1, :], q_now.unsqueeze(-1)).squeeze(-1)
            return dot * self.inv_sqrt_d + self.pos[pos_idx][t_step, :t_step + 1]

        for t in range(steps):
            x = self.embed[seq[:, t]]
            for l in range(self.n_layers):
                h_norm = self._rms(x)
                attn_sum = torch.zeros_like(x)
                for h_idx in range(self.n_heads):
                    nm = f"layers.{l}.heads.{h_idx}"
                    w = attn_logits(h_norm, nm, h_idx, t).softmax(dim=-1)
                    v_buf[nm][:, t, :] = h_norm @ self.wt[nm + ".v"]
                    ctx = torch.bmm(w.unsqueeze(1), v_buf[nm][:, :t + 1, :]).squeeze(1)
                    attn_sum = attn_sum + ctx @ self.wt[nm + ".o"]
                x = x + attn_sum
                mlp_h = (self._rms(x) @ self.wt[f"layers.{l}.first"]).relu()
                x = x + mlp_h @ self.wt[f"layers.{l}.second"]

            x_out = self._rms(x)
            ptr_scores = attn_logits(x_out, "pointer", self.n_heads, t)

            if t >= plen - 1:
                v_logits = x_out @ self.unembed_t + self.bias[t]
                joint = torch.cat([v_logits, ptr_scores], dim=-1).softmax(dim=-1)
                p_total = joint[:, :self.vocab_size].clone()
                p_total.scatter_add_(1, seq[:, :t + 1], joint[:, self.vocab_size:])
                log_p = p_total.log()
                log_p[:, 1] = -torch.inf
                draw_p = (log_p / temperature).softmax(dim=-1)
                for b in range(bsz):
                    seq[b, t + 1] = torch.multinomial(draw_p[b], 1, generator=gens[b])
        return seq


def parse_line_ends(id_seq, prompt_len, delim_ids, tilde_id, row_of_id):
    """Extract all closed clause-final Chinese characters, dropping any trailing unclosed fragment."""
    records = []
    stanza = 0
    last_pos, last_cid = None, None
    for pos, cid in enumerate(id_seq):
        if cid in delim_ids:
            if last_cid is not None:
                records.append(dict(
                    pos=last_pos,
                    ch_id=last_cid,
                    delim_pos=pos,
                    delim_id=cid,
                    stanza_id=stanza,
                    is_subseq=(last_pos >= prompt_len),
                ))
            last_pos, last_cid = None, None
            if pos > 0 and cid == tilde_id:
                stanza += 1
        elif int(row_of_id[cid]) >= -1:
            last_pos, last_cid = pos, cid
    return records


def build_bootstrap_indices(n_clusters, n_boot, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, n_clusters, (n_boot, n_clusters), generator=g)


def build_shuffled_rows(row_of_id, ch_ids, n_shuf, seed):
    g = torch.Generator().manual_seed(seed)
    ch_t = torch.tensor(ch_ids, dtype=torch.long)
    true_rows = row_of_id[ch_t]
    mat = row_of_id.unsqueeze(0).repeat(n_shuf, 1)
    for b in range(n_shuf):
        perm = torch.randperm(len(ch_ids), generator=g)
        mat[b, ch_t] = true_rows[perm]
    return mat


def paired_cluster_bootstrap(num_r, den_r, num_c, den_c, picks):
    nr = torch.tensor(num_r, dtype=torch.float64)
    dr = torch.tensor(den_r, dtype=torch.float64)
    nc = torch.tensor(num_c, dtype=torch.float64)
    dc = torch.tensor(den_c, dtype=torch.float64)
    r_obs = float(nr.sum() / dr.sum()) if float(dr.sum()) > 0 else float("nan")
    c_obs = float(nc.sum() / dc.sum()) if float(dc.sum()) > 0 else float("nan")
    d_obs = r_obs - c_obs
    b_dr = dr[picks].sum(dim=1)
    b_dc = dc[picks].sum(dim=1)
    valid = (b_dr > 0) & (b_dc > 0)
    b_r = nr[picks][valid].sum(dim=1) / b_dr[valid]
    b_c = nc[picks][valid].sum(dim=1) / b_dc[valid]
    b_d = b_r - b_c
    qs = torch.tensor([0.025, 0.975], dtype=torch.float64)
    r_ci = tuple(float(v) for v in torch.quantile(b_r, qs))
    c_ci = tuple(float(v) for v in torch.quantile(b_c, qs))
    d_ci = tuple(float(v) for v in torch.quantile(b_d, qs))
    return dict(
        R=r_obs, R_ci=r_ci, nR=int(nr.sum()), dR=int(dr.sum()),
        C=c_obs, C_ci=c_ci, nC=int(nc.sum()), dC=int(dc.sum()),
        D=d_obs, D_ci=d_ci,
    )


def pair_shuffle_null(pairs, row_of_id, shuf_rows):
    if not pairs:
        return float("nan"), float("nan"), float("nan"), float("nan")
    a = torch.tensor([p["a"] for p in pairs], dtype=torch.long)
    b = torch.tensor([p["b"] for p in pairs], dtype=torch.long)
    obs = float((row_of_id[a] == row_of_id[b]).to(torch.float64).mean())
    null_vals = (shuf_rows[:, a] == shuf_rows[:, b]).to(torch.float64).mean(dim=1)
    p_val = float((1 + (null_vals >= obs).sum()) / (shuf_rows.shape[0] + 1))
    q95 = float(torch.quantile(null_vals, 0.95))
    return obs, float(null_vals.mean()), q95, p_val


def target_shuffle_null(line_ends, row_of_id, shuf_rows):
    if not line_ends:
        return float("nan"), float("nan"), float("nan"), float("nan")
    c = torch.tensor([le["ch_id"] for le in line_ends], dtype=torch.long)
    t = torch.tensor([le["target"] for le in line_ends], dtype=torch.long)
    obs = float((row_of_id[c] == t).to(torch.float64).mean())
    null_vals = (shuf_rows[:, c] == t.unsqueeze(0)).to(torch.float64).mean(dim=1)
    p_val = float((1 + (null_vals >= obs).sum()) / (shuf_rows.shape[0] + 1))
    q95 = float(torch.quantile(null_vals, 0.95))
    return obs, float(null_vals.mean()), q95, p_val


def generate_condition_set(sampler, meta_list, seed_fn, cond_map=("R", "C")):
    """Generate sequences grouped by prompt length. Returns dict[cond][prime_idx][s_idx] -> id list."""
    out = {c: [[None] * N_SEEDS for _ in range(len(PRIME_PAIRS))] for c in cond_map}
    lengths = sorted({pm["L"] for pm in meta_list})
    for plen in lengths:
        jobs = []
        for cond in cond_map:
            for pm in meta_list:
                if pm["L"] != plen:
                    continue
                prompt_txt = pm["R_txt"] if cond == "R" else pm["C_txt"]
                for s_idx in range(N_SEEDS):
                    jobs.append((cond, pm["idx"], s_idx, prompt_txt, seed_fn(pm["idx"], s_idx)))
        seq_batch = sampler.sample_batch([j[3] for j in jobs], [j[4] for j in jobs], n_gen=N_GEN, temperature=TEMP)
        for row_k, (cond, p_idx, s_idx, _, _) in enumerate(jobs):
            out[cond][p_idx][s_idx] = seq_batch[row_k].tolist()
    return out


def extract_dataset_records(seqs_dict, meta_list, delim_ids, tilde_id, row_of_id):
    """Extract subsequent line-ends and within-stanza neighbouring pairs for R and C."""
    le_by_cond = {"R": [], "C": []}
    pr_by_cond = {"R": [], "C": []}
    for cond in ("R", "C"):
        for cl_idx, pm in enumerate(meta_list):
            for s_idx in range(N_SEEDS):
                seq = seqs_dict[cond][pm["idx"]][s_idx]
                les = parse_line_ends(seq, pm["L"], delim_ids, tilde_id, row_of_id)
                sub_rank = 0
                for j, le in enumerate(les):
                    if not le["is_subseq"]:
                        continue
                    sub_rank += 1
                    le_by_cond[cond].append(dict(
                        cl_idx=cl_idx,
                        prime_idx=pm["idx"],
                        seed_idx=s_idx,
                        target=pm["target"],
                        style=pm["style"],
                        stanza_id=le["stanza_id"],
                        sub_rank=sub_rank,
                        ch_id=le["ch_id"],
                        row=int(row_of_id[le["ch_id"]]),
                        in_R_ends=(le["ch_id"] in pm["R_ends"]),
                        in_C_ends=(le["ch_id"] in pm["C_ends"]),
                        in_prompt=(le["ch_id"] in pm["prompt_ch"]),
                    ))
                    if j > 0 and les[j - 1]["stanza_id"] == le["stanza_id"]:
                        a, b = les[j - 1]["ch_id"], le["ch_id"]
                        pr_by_cond[cond].append(dict(
                            cl_idx=cl_idx,
                            prime_idx=pm["idx"],
                            seed_idx=s_idx,
                            target=pm["target"],
                            style=pm["style"],
                            stanza_id=le["stanza_id"],
                            from_prompt=(not les[j - 1]["is_subseq"]),
                            a=a,
                            b=b,
                            same_char=(a == b),
                            same_row=(int(row_of_id[a]) == int(row_of_id[b])),
                        ))
    return le_by_cond, pr_by_cond


def eval_pair_metric(pr_by_cond, n_clusters, pred_fn, picks, row_of_id, shuf_rows):
    nr, dr, nc, dc = [], [], [], []
    sub_r, sub_c = [], []
    for cl in range(n_clusters):
        pr_r = [p for p in pr_by_cond["R"] if p["cl_idx"] == cl and pred_fn(p)]
        pr_c = [p for p in pr_by_cond["C"] if p["cl_idx"] == cl and pred_fn(p)]
        sub_r.extend(pr_r)
        sub_c.extend(pr_c)
        nr.append(sum(p["same_row"] for p in pr_r))
        dr.append(len(pr_r))
        nc.append(sum(p["same_row"] for p in pr_c))
        dc.append(len(pr_c))
    res = paired_cluster_bootstrap(nr, dr, nc, dc, picks)
    _, sh_r_m, sh_r_95, sh_r_p = pair_shuffle_null(sub_r, row_of_id, shuf_rows)
    _, sh_c_m, sh_c_95, sh_c_p = pair_shuffle_null(sub_c, row_of_id, shuf_rows)
    res.update(shR_m=sh_r_m, shR_95=sh_r_95, shR_p=sh_r_p, shC_m=sh_c_m, shC_95=sh_c_95, shC_p=sh_c_p)
    return res


def eval_target_metric(le_by_cond, n_clusters, pred_fn, hit_fn, picks, row_of_id, shuf_rows, do_shuf=True):
    nr, dr, nc, dc = [], [], [], []
    sub_r, sub_c = [], []
    for cl in range(n_clusters):
        lr = [le for le in le_by_cond["R"] if le["cl_idx"] == cl and pred_fn(le)]
        lc = [le for le in le_by_cond["C"] if le["cl_idx"] == cl and pred_fn(le)]
        sub_r.extend(lr)
        sub_c.extend(lc)
        nr.append(sum(hit_fn(le) for le in lr))
        dr.append(len(lr))
        nc.append(sum(hit_fn(le) for le in lc))
        dc.append(len(lc))
    res = paired_cluster_bootstrap(nr, dr, nc, dc, picks)
    if do_shuf:
        _, sh_r_m, sh_r_95, sh_r_p = target_shuffle_null(sub_r, row_of_id, shuf_rows)
        _, sh_c_m, sh_c_95, sh_c_p = target_shuffle_null(sub_c, row_of_id, shuf_rows)
    else:
        sh_r_m = sh_r_95 = sh_r_p = sh_c_m = sh_c_95 = sh_c_p = float("nan")
    res.update(shR_m=sh_r_m, shR_95=sh_r_95, shR_p=sh_r_p, shC_m=sh_c_m, shC_95=sh_c_95, shC_p=sh_c_p)
    return res


def print_metric_block(label, res, u_ref=None, c_label="C"):
    print(f"  {label}:")
    sh_r = f"   shuf_null={fmt_pct(res['shR_m'])} (95th {fmt_pct(res['shR_95'])}, p={res['shR_p']:.4f})" if res["shR_p"] == res["shR_p"] else ""
    sh_c = f"   shuf_null={fmt_pct(res['shC_m'])} (95th {fmt_pct(res['shC_95'])}, p={res['shC_p']:.4f})" if res["shC_p"] == res["shC_p"] else ""
    print(f"    R:      {res['nR']:4d}/{res['dR']:4d} = {fmt_pct(res['R'])} [95% {fmt_pct(res['R_ci'][0])}, {fmt_pct(res['R_ci'][1])}]{sh_r}")
    c_lbl = c_label.strip().rstrip(":")
    print(f"    {c_lbl + ':':6s}  {res['nC']:4d}/{res['dC']:4d} = {fmt_pct(res['C'])} [95% {fmt_pct(res['C_ci'][0])}, {fmt_pct(res['C_ci'][1])}]{sh_c}")
    u_str = f"   R - U({fmt_pct(u_ref)}): {fmt_pp(res['R'] - u_ref)}" if u_ref is not None else ""
    print(f"    R - {c_lbl}:  {fmt_pp(res['D'])} [95% {fmt_pp(res['D_ci'][0])}, {fmt_pp(res['D_ci'][1])}]{u_str}")


def main():
    banner("D64 — INDEPENDENT-ENGINE REPLICATION OF D48 ('RHYME BY ECHO' NULL & SEED-COUPLING COLLAPSE)")
    prereg_path = os.path.join(RUN_DIR, "PREREG.md")
    prereg_sha_start = sha256_file(prereg_path)
    print(f"run_dir:    {RUN_DIR}")
    print(f"engine:     agy gemini-4-neon | torch {torch.__version__}, threads={torch.get_num_threads()}")
    print(f"settings:   n_gen={N_GEN}, temperature={TEMP}, dtype=float64, primes={len(PRIME_PAIRS)}, seeds/prime={N_SEEDS}")
    print(f"PREREG.md sha256: {prereg_sha_start}")
    if prereg_sha_start != EXPECTED_PREREG_SHA:
        fail_gate(f"PREREG.md sha256 mismatch: {prereg_sha_start} vs {EXPECTED_PREREG_SHA}")
    print("PREREG.md frozen digest check: MATCH OK")

    # ==================================================================================
    banner("GATES (PRE-MEASUREMENT)")
    # ==================================================================================
    weights_path = os.path.join(WDIR, "model.safetensors")
    weights_sha_start = sha256_file(weights_path)
    if weights_sha_start != EXPECTED_WEIGHTS_SHA:
        fail_gate(f"pre-run weights sha256 mismatch: {weights_sha_start}")
    print(f"Gate 1: pre-run weights sha256 = {weights_sha_start} OK")

    model = load(threads=1)
    V, ID = model.vocab, model.id
    TILDE_ID = ID["~"]
    DELIM_IDS = {ID[c] for c in DELIMS}

    # Gate 2: Direct algebraic recovery of sound sheet from W['descriptors'][96:128]
    sheet, row_of_id, ch_ids, sign_ids, recon_err = invert_sound_descriptors(model)
    n_r19 = int((row_of_id >= 96).sum())
    n_er = int((row_of_id == -1).sum())
    n_sp = int((row_of_id == -2).sum())
    if recon_err >= 1e-6 or (n_r19, n_er, n_sp) != (372, 4, 8):
        fail_gate(f"sound sheet gate failed: recon_err={recon_err:.2e}, split={(n_r19, n_er, n_sp)}")
    er_chars = "".join(V[i] for i in range(384) if int(row_of_id[i]) == -1)
    for ch in ("時", "絲", "詩"):
        cid = ID[ch]
        if int(row_of_id[cid]) != 100 or float(sheet[100 - 96, cid]) != 1.0:
            fail_gate(f"{ch} does not carry 1.00 on row 100")
    print(f"Gate 2: direct sound-sheet inversion from W['descriptors'][96:128]: max_recon_err={recon_err:.2e} (< 1e-6) OK")
    print(f"        vocab split: {n_r19} unique 1.00 rows (96-114), {n_er} er ({er_chars}), {n_sp} signs (row 127) OK")
    print("        parents' poem ends 時 絲 詩: all primary_row=100 at weight 1.00 OK")

    # Gate 3: Validate all 24 matched prime pairs against all 6 static constraints
    prime_meta = []
    for idx, (pid, tgt_row, style, r_txt, c_txt) in enumerate(PRIME_PAIRS):
        oov = [c for c in (r_txt + c_txt) if c not in ID]
        if oov:
            fail_gate(f"{pid} OOV chars: {oov}")
        if Counter(r_txt) != Counter(c_txt):
            fail_gate(f"{pid} character multiset mismatch")
        if len(r_txt) != len(c_txt) or len(r_txt) > 37:
            fail_gate(f"{pid} length constraint failed: {len(r_txt)}, {len(c_txt)}")
        d_r = [(p, c) for p, c in enumerate(r_txt) if c in DELIMS]
        d_c = [(p, c) for p, c in enumerate(c_txt) if c in DELIMS]
        if d_r != d_c or r_txt[0] != "~" or r_txt[-1] not in DELIMS:
            fail_gate(f"{pid} delimiter constraint failed")
        r_ids, c_ids = model.encode(r_txt), model.encode(c_txt)
        r_les = parse_line_ends(r_ids, len(r_ids), DELIM_IDS, TILDE_ID, row_of_id)
        c_les = parse_line_ends(c_ids, len(c_ids), DELIM_IDS, TILDE_ID, row_of_id)
        r_rows = [int(row_of_id[e["ch_id"]]) for e in r_les]
        c_rows = [int(row_of_id[e["ch_id"]]) for e in c_les]
        if len(r_les) != 4 or any(r != tgt_row for r in r_rows):
            fail_gate(f"{pid} R clause-ends mismatch: {r_rows}")
        if len(c_les) != 4 or len(set(c_rows)) != 4 or tgt_row in c_rows:
            fail_gate(f"{pid} C clause-ends mismatch: {c_rows}")
        prime_meta.append(dict(
            idx=idx, pid=pid, target=tgt_row, style=style,
            R_txt=r_txt, C_txt=c_txt, L=len(r_ids),
            R_ends={e["ch_id"] for e in r_les},
            C_ends={e["ch_id"] for e in c_les},
            prompt_ch={cid for cid in r_ids if int(row_of_id[cid]) >= -1},
        ))
    print(f"Gate 3: all {len(prime_meta)} matched prime pairs passed all 6 static constraints OK")

    # Gate 4: Independent BatchedDaughterSampler vs stock Daughter.generate on 18 spot checks
    sampler = BatchedDaughterSampler(model)
    spot_checks = [
        (PRIME_PAIRS[0][3], 4801), (PRIME_PAIRS[0][4], 4801),       # 100-a L=37 period (Phase 1)
        (PRIME_PAIRS[1][3], 4801), (PRIME_PAIRS[1][4], 4801),       # 100-b L=21 comma  (Phase 1)
        (PRIME_PAIRS[2][3], 4801), (PRIME_PAIRS[2][4], 4801),       # 100-c L=21 nl     (Phase 1)
        (PRIME_PAIRS[3][3], 4801), (PRIME_PAIRS[3][4], 4801),       # 103-a L=21 period (Phase 1)
        (PRIME_PAIRS[14][3], 481400), (PRIME_PAIRS[14][4], 481400), # 109-c L=21 nl     (Phase 2)
        (PRIME_PAIRS[19][3], 481905), (PRIME_PAIRS[19][4], 481905), # 111-b L=21 comma  (Phase 2)
        (PRIME_PAIRS[0][3], 480009), (PRIME_PAIRS[0][4], 480009),   # 100-a L=37 period (Phase 2)
        (PRIME_PAIRS[23][3], 642300), (PRIME_PAIRS[23][4], 642300), # 114-c L=21 nl     (Phase 2b)
        ("~", 48001), ("~", 20261225),                              # L=1 unprimed + ritual seed
    ]
    grouped_spots = {}
    for p_txt, s in spot_checks:
        grouped_spots.setdefault(len(p_txt), []).append((p_txt, s))
    n_spot_ok = 0
    for plen, items in grouped_spots.items():
        b_seq = sampler.sample_batch([x[0] for x in items], [x[1] for x in items], n_gen=N_GEN, temperature=TEMP)
        for row_ids, (p_txt, s) in zip(b_seq.tolist(), items):
            stock = model.generate(p_txt, N_GEN, temperature=TEMP, seed=s)
            ours = model.decode(row_ids)
            if ours != stock:
                fail_gate(f"Gate 4 mismatch on prompt={vis(p_txt)} seed={s}")
            n_spot_ok += 1
    print(f"Gate 4: independent BatchedDaughterSampler equals stock Daughter.generate verbatim on {n_spot_ok}/{len(spot_checks)} spot checks OK")

    # ==================================================================================
    banner("GENERATION — PHASE 1 (COUPLED), PHASE 2 (INDEPENDENT E1), PHASE 2b (FRESH), PHASE 2c (Cx)")
    # ==================================================================================
    # Phase 1: coupled seeds 4801..4810 + 240 unprimed baseline poems
    p1_seqs = generate_condition_set(sampler, prime_meta, lambda p_idx, s_idx: COUPLED_SEEDS[s_idx])
    u_seqs = sampler.sample_batch(["~"] * len(UNPRIMED_SEEDS), UNPRIMED_SEEDS, n_gen=N_GEN, temperature=TEMP).tolist()

    # Phase 2: independent per-prime seeds 480000 + 100*prime_idx + s_idx (D48 E1)
    p2_seqs = generate_condition_set(sampler, prime_meta, lambda p_idx, s_idx: IND_BASE_D48 + 100 * p_idx + s_idx)

    # Phase 2b: fresh unseen independent per-prime seeds 640000 + 100*prime_idx + s_idx
    p2b_seqs = generate_condition_set(sampler, prime_meta, lambda p_idx, s_idx: IND_BASE_FRESH + 100 * p_idx + s_idx)

    # Phase 2c: D48 E2 clause-identical cross-family non-rhyming control C_x on the 23 4-char primes
    meta23 = [pm for pm in prime_meta if pm["L"] == 21]
    cx_txt_by_idx = {}
    cx_ends_by_idx = {}
    for st in ("period", "comma", "nl"):
        grp = [pm for pm in meta23 if pm["style"] == st]
        mg = len(grp)
        clauses = [[pm["R_txt"][1 + 5 * k:1 + 5 * (k + 1)] for k in range(4)] for pm in grp]
        for j, pm in enumerate(grp):
            cx = "~" + "".join(clauses[(j + k) % mg][k] for k in range(4))
            cx_les = parse_line_ends(model.encode(cx), 21, DELIM_IDS, TILDE_ID, row_of_id)
            cx_rows = [int(row_of_id[e["ch_id"]]) for e in cx_les]
            assert len(cx) == 21 and len(cx_rows) == 4 and len(set(cx_rows)) == 4
            cx_txt_by_idx[pm["idx"]] = cx
            cx_ends_by_idx[pm["idx"]] = {e["ch_id"] for e in cx_les}

    cx_jobs = [(pm["idx"], s_idx, cx_txt_by_idx[pm["idx"]], IND_BASE_D48 + 100 * pm["idx"] + s_idx)
               for pm in meta23 for s_idx in range(N_SEEDS)]
    cx_batch = sampler.sample_batch([j[2] for j in cx_jobs], [j[3] for j in cx_jobs], n_gen=N_GEN, temperature=TEMP)
    p2c_seqs = {"R": p2_seqs["R"], "C": [[None] * N_SEEDS for _ in range(len(PRIME_PAIRS))]}
    for row_k, (p_idx, s_idx, _, _) in enumerate(cx_jobs):
        p2c_seqs["C"][p_idx][s_idx] = cx_batch[row_k].tolist()

    # Gate 5: Zero unknown tokens (id=1) across all 1,910 generated sequences
    all_seqs = (
        [p1_seqs[c][i][s] for c in ("R", "C") for i in range(len(PRIME_PAIRS)) for s in range(N_SEEDS)]
        + u_seqs
        + [p2_seqs[c][i][s] for c in ("R", "C") for i in range(len(PRIME_PAIRS)) for s in range(N_SEEDS)]
        + [p2b_seqs[c][i][s] for c in ("R", "C") for i in range(len(PRIME_PAIRS)) for s in range(N_SEEDS)]
        + [p2c_seqs["C"][pm["idx"]][s] for pm in meta23 for s in range(N_SEEDS)]
    )
    n_unk = sum(1 for seq in all_seqs if 1 in seq)
    if n_unk != 0 or len(all_seqs) != 1910:
        fail_gate(f"Gate 5 failed: total_seqs={len(all_seqs)}, seqs_with_unk={n_unk}")
    print(f"Gate 5: corpus integrity OK — {len(all_seqs)} total sequences generated, 0 unknown tokens (elapsed {time.time() - T0:.1f} s)")

    # Shared bootstrap picks and shuffled rhyme-row assignments
    picks_24 = build_bootstrap_indices(len(PRIME_PAIRS), N_BOOT, BOOT_SEED)
    picks_23 = build_bootstrap_indices(len(meta23), N_BOOT, BOOT_SEED_23)
    shuf_rows = build_shuffled_rows(row_of_id, ch_ids, N_SHUF, SHUF_SEED)

    # ==================================================================================
    banner("PHASE 1 — ANCHOR: D48 T1 COUPLED-SEED REPRODUCTION (seeds 4801..4810)")
    # ==================================================================================
    # Unprimed '~' baseline U (240 poems, seeds 48001..48240)
    u_les, u_pairs = [], []
    for k_u, seq in enumerate(u_seqs):
        les = parse_line_ends(seq, 1, DELIM_IDS, TILDE_ID, row_of_id)
        for j, le in enumerate(les):
            u_les.append(dict(ch_id=le["ch_id"], row=int(row_of_id[le["ch_id"]])))
            if j > 0 and les[j - 1]["stanza_id"] == le["stanza_id"]:
                a, b = les[j - 1]["ch_id"], le["ch_id"]
                u_pairs.append(dict(a=a, b=b, same_char=(a == b), same_row=(int(row_of_id[a]) == int(row_of_id[b]))))
    u_dist = [p for p in u_pairs if not p["same_char"]]
    u_pair_rate = sum(p["same_row"] for p in u_dist) / len(u_dist)
    u_same_char = sum(p["same_char"] for p in u_pairs) / len(u_pairs)
    _, u_sh_m, u_sh_95, u_sh_p = pair_shuffle_null(u_dist, row_of_id, shuf_rows)
    u_tgt_mean = sum(sum(le["row"] == r for le in u_les) / len(u_les) for r in TARGET_ROWS) / len(TARGET_ROWS)

    print(f"Unprimed '~' baseline U (240 poems, seeds 48001..48240):")
    print(f"  T1 (a != b): {sum(p['same_row'] for p in u_dist)}/{len(u_dist)} = {fmt_pct(u_pair_rate)} "
          f"(shuf_null={fmt_pct(u_sh_m)}, 95th {fmt_pct(u_sh_95)}, p={u_sh_p:.4f}; exact repeat {fmt_pct(u_same_char)})")
    print(f"  Mean target-row rate across 8 primed rows: {fmt_pct(u_tgt_mean)} ({len(u_les)} line-ends)\n")

    p1_le, p1_pr = extract_dataset_records(p1_seqs, prime_meta, DELIM_IDS, TILDE_ID, row_of_id)
    print(f"Phase 1 subsequent line-ends: R={len(p1_le['R'])} ({len(p1_le['R'])/240:.2f}/cont), "
          f"C={len(p1_le['C'])} ({len(p1_le['C'])/240:.2f}/cont)")

    p1_t1_all = eval_pair_metric(p1_pr, 24, lambda p: not p["same_char"], picks_24, row_of_id, shuf_rows)
    p1_t1_s0  = eval_pair_metric(p1_pr, 24, lambda p: (not p["same_char"]) and p["stanza_id"] == 0, picks_24, row_of_id, shuf_rows)
    p1_t1_s1  = eval_pair_metric(p1_pr, 24, lambda p: (not p["same_char"]) and p["stanza_id"] >= 1, picks_24, row_of_id, shuf_rows)
    p1_t1_p2c = eval_pair_metric(p1_pr, 24, lambda p: (not p["same_char"]) and p["from_prompt"], picks_24, row_of_id, shuf_rows)
    p1_t1_inc = eval_pair_metric(p1_pr, 24, lambda p: True, picks_24, row_of_id, shuf_rows)

    p1_t2_all = eval_target_metric(p1_le, 24, lambda le: True, lambda le: le["row"] == le["target"], picks_24, row_of_id, shuf_rows, True)
    p1_t2_s0  = eval_target_metric(p1_le, 24, lambda le: le["stanza_id"] == 0, lambda le: le["row"] == le["target"], picks_24, row_of_id, shuf_rows, True)
    p1_t2_re  = eval_target_metric(p1_le, 24, lambda le: True, lambda le: le["in_R_ends"], picks_24, row_of_id, shuf_rows, False)
    p1_t2_nov = eval_target_metric(p1_le, 24, lambda le: True, lambda le: le["row"] == le["target"] and (not le["in_prompt"]), picks_24, row_of_id, shuf_rows, False)

    print_metric_block("Phase 1 T1 all subsequent pairs (a != b) [HEADLINE ANCHOR]", p1_t1_all, u_ref=u_pair_rate)
    print_metric_block("Phase 1 T1 primed stanza only (stanza 0, a != b)", p1_t1_s0, u_ref=u_pair_rate)
    print_metric_block("Phase 1 T1 post-'~' stanzas (stanza >= 1, a != b)", p1_t1_s1, u_ref=u_pair_rate)
    print_metric_block("Phase 1 T1 prime-last -> 1st cont line-end (a != b)", p1_t1_p2c, u_ref=u_pair_rate)
    print_metric_block("Phase 1 T1 all pairs inclusive (incl. a == b)", p1_t1_inc)
    print()
    print_metric_block("Phase 1 T2 target-row propagation P(row == r*) [all cont]", p1_t2_all, u_ref=u_tgt_mean)
    print_metric_block("Phase 1 T2 target-row propagation [stanza 0]", p1_t2_s0, u_ref=u_tgt_mean)
    print_metric_block("Phase 1 T2 decomp: prime R-end verbatim echo (c in R_ends)", p1_t2_re)
    print_metric_block("Phase 1 T2 decomp: truly novel row-r* (c not in prompt)", p1_t2_nov)

    # Anchor comparison vs D48 original
    err_p1_r = abs(p1_t1_all["R"] - D48_T1_R)
    err_p1_c = abs(p1_t1_all["C"] - D48_T1_C)
    err_p1_d = abs(p1_t1_all["D"] - D48_T1_D)
    print("\nPhase 1 Anchor vs Original D48 T1:")
    print(f"  R:     ours={fmt_pct(p1_t1_all['R'])} ({p1_t1_all['nR']}/{p1_t1_all['dR']})  D48=6.41% (175/2729)  |diff|={100*err_p1_r:.4f} pp (tol <= 0.25 pp)")
    print(f"  C:     ours={fmt_pct(p1_t1_all['C'])} ({p1_t1_all['nC']}/{p1_t1_all['dC']})  D48=4.74% (127/2682)  |diff|={100*err_p1_c:.4f} pp (tol <= 0.25 pp)")
    print(f"  R - C: ours={fmt_pp(p1_t1_all['D'])}  D48=+1.68 pp  |diff|={100*err_p1_d:.4f} pp (tol <= 0.25 pp)")

    # ==================================================================================
    banner("PHASE 2 — REPLICATION: D48 E1 INDEPENDENT PER-PRIME SEEDS (480000 + 100*i + s)")
    # ==================================================================================
    p2_le, p2_pr = extract_dataset_records(p2_seqs, prime_meta, DELIM_IDS, TILDE_ID, row_of_id)
    print(f"Phase 2 subsequent line-ends: R={len(p2_le['R'])} ({len(p2_le['R'])/240:.2f}/cont), "
          f"C={len(p2_le['C'])} ({len(p2_le['C'])/240:.2f}/cont)")

    p2_t1_all = eval_pair_metric(p2_pr, 24, lambda p: not p["same_char"], picks_24, row_of_id, shuf_rows)
    p2_t1_s0  = eval_pair_metric(p2_pr, 24, lambda p: (not p["same_char"]) and p["stanza_id"] == 0, picks_24, row_of_id, shuf_rows)
    p2_t1_s1  = eval_pair_metric(p2_pr, 24, lambda p: (not p["same_char"]) and p["stanza_id"] >= 1, picks_24, row_of_id, shuf_rows)

    p2_t2_all = eval_target_metric(p2_le, 24, lambda le: True, lambda le: le["row"] == le["target"], picks_24, row_of_id, shuf_rows, True)
    p2_t2_s0  = eval_target_metric(p2_le, 24, lambda le: le["stanza_id"] == 0, lambda le: le["row"] == le["target"], picks_24, row_of_id, shuf_rows, True)
    p2_t2_re  = eval_target_metric(p2_le, 24, lambda le: True, lambda le: le["in_R_ends"], picks_24, row_of_id, shuf_rows, False)
    p2_t2_nov = eval_target_metric(p2_le, 24, lambda le: True, lambda le: le["row"] == le["target"] and (not le["in_prompt"]), picks_24, row_of_id, shuf_rows, False)

    print_metric_block("Phase 2 T1 all subsequent pairs (a != b) [HEADLINE E1 COLLAPSE]", p2_t1_all, u_ref=u_pair_rate)
    print_metric_block("Phase 2 T1 primed stanza only (stanza 0, a != b)", p2_t1_s0, u_ref=u_pair_rate)
    print_metric_block("Phase 2 T1 post-'~' stanzas (stanza >= 1, a != b)", p2_t1_s1, u_ref=u_pair_rate)
    print()
    print_metric_block("Phase 2 T2 target-row propagation P(row == r*) [all cont]", p2_t2_all, u_ref=u_tgt_mean)
    print_metric_block("Phase 2 T2 target-row propagation [stanza 0]", p2_t2_s0, u_ref=u_tgt_mean)
    print_metric_block("Phase 2 T2 decomp: prime R-end verbatim echo (c in R_ends)", p2_t2_re)
    print_metric_block("Phase 2 T2 decomp: truly novel row-r* (c not in prompt)", p2_t2_nov)

    err_p2_r = abs(p2_t1_all["R"] - D48_E1_R)
    err_p2_c = abs(p2_t1_all["C"] - D48_E1_C)
    err_p2_d = abs(p2_t1_all["D"] - D48_E1_D)
    collapse_drop = p1_t1_all["D"] - p2_t1_all["D"]
    print("\nPhase 2 Replication vs Original D48 E1:")
    print(f"  R:     ours={fmt_pct(p2_t1_all['R'])} ({p2_t1_all['nR']}/{p2_t1_all['dR']})  D48=6.59% (177/2684)  |diff|={100*err_p2_r:.4f} pp (tol <= 0.25 pp)")
    print(f"  C:     ours={fmt_pct(p2_t1_all['C'])} ({p2_t1_all['nC']}/{p2_t1_all['dC']})  D48=6.56% (179/2728)  |diff|={100*err_p2_c:.4f} pp (tol <= 0.25 pp)")
    print(f"  R - C: ours={fmt_pp(p2_t1_all['D'])}  D48=+0.03 pp  |diff|={100*err_p2_d:.4f} pp (tol <= 0.25 pp)")
    print(f"  Seed-coupling collapse drop (Delta_Phase1 - Delta_Phase2): {fmt_pp(collapse_drop)} (bar >= +1.00 pp)")

    # ==================================================================================
    banner("VERDICT (EXACT PREREGISTERED DECISION RULES FROM PREREG.md)")
    # ==================================================================================
    p1_tol_ok = (err_p1_r <= ANCHOR_TOL) and (err_p1_c <= ANCHOR_TOL) and (err_p1_d <= ANCHOR_TOL)
    p1_dir_ok = (p1_t1_all["D"] > 0.0) and (p1_t1_all["D_ci"][0] > 0.0)
    p1_null_ok = (p1_t1_all["R"] < 0.085) and (p1_t1_all["shR_p"] > 0.01) and ((p1_t1_all["R"] - u_pair_rate) < 0.020)
    p1_bar_pass = (
        p1_t1_all["R"] >= 0.085
        and (p1_t1_all["R"] - u_pair_rate) >= 0.020
        and p1_t1_all["D"] >= 0.015
        and p1_t1_all["D_ci"][0] > 0.0
        and p1_t1_all["shR_p"] <= 0.01
    )
    anchor_pass = p1_tol_ok and p1_dir_ok and p1_null_ok and (not p1_bar_pass)

    p2_tol_ok = (err_p2_r <= ANCHOR_TOL) and (err_p2_c <= ANCHOR_TOL) and (err_p2_d <= ANCHOR_TOL)
    p2_mag_ok = abs(p2_t1_all["D"]) <= 0.0050
    p2_drop_ok = collapse_drop >= 0.0100
    p2_ci_zero = (p2_t1_all["D_ci"][0] < 0.0) and (p2_t1_all["D_ci"][1] > 0.0)
    p2_null_ok = (p2_t1_all["R"] < 0.085) and (p2_t1_all["shR_p"] > 0.01)
    phase2_pass = p2_tol_ok and p2_mag_ok and p2_drop_ok and p2_ci_zero and p2_null_ok

    if not anchor_pass:
        verdict = "FAILED"
    elif phase2_pass:
        verdict = "REPLICATED"
    else:
        verdict = "PARTIALLY"

    print("Phase 1 Anchor checks:")
    print(f"  [1] Within +/-0.25 pp of D48 T1 (6.41%, 4.74%, +1.68 pp):   {p1_tol_ok}")
    print(f"  [2] Positive direction & 95% CI > 0:                        {p1_dir_ok} (D={fmt_pp(p1_t1_all['D'])}, CI=[{fmt_pp(p1_t1_all['D_ci'][0])}, {fmt_pp(p1_t1_all['D_ci'][1])}])")
    print(f"  [3] Fails D48 propagation bar (R<8.5%, p_shuf>0.01, R-U<2): {p1_null_ok} (R={fmt_pct(p1_t1_all['R'])}, p={p1_t1_all['shR_p']:.4f}, R-U={fmt_pp(p1_t1_all['R'] - u_pair_rate)})")
    print(f"  -> PHASE 1 ANCHOR PASS: {anchor_pass}")
    print("Phase 2 Replication checks:")
    print(f"  [1] Within +/-0.25 pp of D48 E1 (6.59%, 6.56%, +0.03 pp):   {p2_tol_ok}")
    print(f"  [2] Collapse magnitude |Delta_E1| <= 0.50 pp:               {p2_mag_ok} (|{fmt_pp(p2_t1_all['D'])}|)")
    print(f"  [3] Collapse drop (Delta_P1 - Delta_P2) >= +1.00 pp:        {p2_drop_ok} ({fmt_pp(collapse_drop)})")
    print(f"  [4] 95% CI straddles 0:                                     {p2_ci_zero} ([{fmt_pp(p2_t1_all['D_ci'][0])}, {fmt_pp(p2_t1_all['D_ci'][1])}])")
    print(f"  [5] Null bar holds (R<8.5%, p_shuf>0.01):                   {p2_null_ok} (R={fmt_pct(p2_t1_all['R'])}, p={p2_t1_all['shR_p']:.4f})")
    print(f"  -> PHASE 2 COLLAPSE PASS: {phase2_pass}")
    print(f"\n>>> VERDICT: {verdict} <<<")

    # ==================================================================================
    banner("SECONDARY ROBUSTNESS CHECKS (PREREGISTERED — DO NOT ALTER PRIMARY VERDICT)")
    # ==================================================================================
    # Phase 2b: Fresh unseen independent seeds 640000 + 100*i + s
    print("Phase 2b. Fresh unseen independent per-prime seeds (640000 + 100*i + s, 240 R + 240 C):")
    p2b_le, p2b_pr = extract_dataset_records(p2b_seqs, prime_meta, DELIM_IDS, TILDE_ID, row_of_id)
    p2b_t1_all = eval_pair_metric(p2b_pr, 24, lambda p: not p["same_char"], picks_24, row_of_id, shuf_rows)
    p2b_t1_s0  = eval_pair_metric(p2b_pr, 24, lambda p: (not p["same_char"]) and p["stanza_id"] == 0, picks_24, row_of_id, shuf_rows)
    p2b_t2_all = eval_target_metric(p2b_le, 24, lambda le: True, lambda le: le["row"] == le["target"], picks_24, row_of_id, shuf_rows, True)
    p2b_t2_re  = eval_target_metric(p2b_le, 24, lambda le: True, lambda le: le["in_R_ends"], picks_24, row_of_id, shuf_rows, False)
    p2b_t2_nov = eval_target_metric(p2b_le, 24, lambda le: True, lambda le: le["row"] == le["target"] and (not le["in_prompt"]), picks_24, row_of_id, shuf_rows, False)
    print_metric_block("Phase 2b T1 all subsequent pairs (a != b)", p2b_t1_all, u_ref=u_pair_rate)
    print_metric_block("Phase 2b T1 primed stanza only (stanza 0, a != b)", p2b_t1_s0, u_ref=u_pair_rate)
    print_metric_block("Phase 2b T2 target-row propagation [all cont]", p2b_t2_all, u_ref=u_tgt_mean)
    print_metric_block("Phase 2b T2 decomp: prime R-end echo", p2b_t2_re)
    print_metric_block("Phase 2b T2 decomp: truly novel row-r*", p2b_t2_nov)

    # Phase 2c: D48 E2 cross-family clause-identical non-rhyming control C_x (23 4-char primes)
    print("\nPhase 2c. D48 E2 clause-identical cross-family non-rhyming control C_x (23 4-char primes, independent seeds):")
    r23_t = torch.tensor([model.encode(pm["R_txt"]) for pm in meta23], dtype=torch.long)
    cx_t = torch.tensor([model.encode(cx_txt_by_idx[pm["idx"]]) for pm in meta23], dtype=torch.long)
    r23_nll = float(-model.forward(r23_t[:, :-1]).gather(2, r23_t[:, 1:, None]).mean())
    cx_nll = float(-model.forward(cx_t[:, :-1]).gather(2, cx_t[:, 1:, None]).mean())
    print(f"  Prompt NLL (23 4-char primes): R_23 = {r23_nll:.3f}   C_x = {cx_nll:.3f}   (R_23 - C_x = {r23_nll - cx_nll:+.3f})")

    p2c_le, p2c_pr = extract_dataset_records(p2c_seqs, meta23, DELIM_IDS, TILDE_ID, row_of_id)
    p2c_t1_all = eval_pair_metric(p2c_pr, 23, lambda p: not p["same_char"], picks_23, row_of_id, shuf_rows)
    p2c_t1_s0  = eval_pair_metric(p2c_pr, 23, lambda p: (not p["same_char"]) and p["stanza_id"] == 0, picks_23, row_of_id, shuf_rows)
    print_metric_block("Phase 2c T1 all subsequent pairs (a != b): R_23 vs C_x", p2c_t1_all, c_label="Cx:")
    print_metric_block("Phase 2c T1 primed stanza only (stanza 0, a != b): R_23 vs C_x", p2c_t1_s0, c_label="Cx:")

    # Own-4 prime-ends echo rate for R_23 vs C_x
    for lab, s0_only in (("Phase 2c Own 4 prime-ends echo (all cont)", False),
                         ("Phase 2c Own 4 prime-ends echo (stanza 0)", True)):
        nr, dr, nx, dx = [], [], [], []
        for cl_idx, pm in enumerate(meta23):
            lr = [le for le in p2c_le["R"] if le["cl_idx"] == cl_idx and (not s0_only or le["stanza_id"] == 0)]
            lx = [le for le in p2c_le["C"] if le["cl_idx"] == cl_idx and (not s0_only or le["stanza_id"] == 0)]
            nr.append(sum(le["ch_id"] in pm["R_ends"] for le in lr))
            dr.append(len(lr))
            nx.append(sum(le["ch_id"] in cx_ends_by_idx[pm["idx"]] for le in lx))
            dx.append(len(lx))
        bt_own = paired_cluster_bootstrap(nr, dr, nx, dx, picks_23)
        bt_own.update(shR_m=float("nan"), shR_95=float("nan"), shR_p=float("nan"),
                      shC_m=float("nan"), shC_95=float("nan"), shC_p=float("nan"))
        print_metric_block(lab, bt_own, c_label="Cx:")

    # ==================================================================================
    banner("END & INTEGRITY CHECK")
    # ==================================================================================
    weights_sha_end = sha256_file(weights_path)
    prereg_sha_end = sha256_file(prereg_path)
    if weights_sha_end != EXPECTED_WEIGHTS_SHA:
        fail_gate(f"post-run weights sha256 changed: {weights_sha_end}")
    if prereg_sha_end != EXPECTED_PREREG_SHA:
        fail_gate(f"post-run PREREG.md sha256 changed: {prereg_sha_end}")
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    print(f"post-run weights sha256 unchanged: {weights_sha_end == EXPECTED_WEIGHTS_SHA} ({weights_sha_end})")
    print(f"post-run PREREG.md sha256 unchanged: {prereg_sha_end == EXPECTED_PREREG_SHA} ({prereg_sha_end})")
    print(f"deviations: None")
    print(f"runtime: {time.time() - T0:.2f} s, peak RSS: {rss_mb:.1f} MB")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(file=sys.stdout)
        sys.exit(1)
