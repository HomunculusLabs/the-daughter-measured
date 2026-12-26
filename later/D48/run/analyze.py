"""D48 — Rhyme by echo (run 20261225-neon1-D48).

Preregistered in PREREG.md next to this file. Every number quoted in the brief is printed here.
Weights file is read-only. Uses torch (1 thread) + safetensors + stdlib only; writes no bytecode.
"""
import hashlib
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
sys.path[:0] = [LANE, D15_DIR]

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from tools.common import WDIR, load, poem  # noqa: E402
from sounds import SPECIAL, load_table  # noqa: E402

torch.set_grad_enabled(False)
sys.stdout.reconfigure(line_buffering=True)

T_START = time.time()
EXPECTED_SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
N_GEN = 80
TEMP = 0.85
PRIME_SEEDS = list(range(4801, 4811))        # 10 seeds per prime -> 240 continuations/condition
UNPRIMED_SEEDS = list(range(48001, 48241))   # 240 fresh unprimed '~' baseline poems
BOOT = 2000
BOOT_SEED = 20261225
SHUF = 2000
SHUF_SEED = 20261226
DELIM_CHARS = set("。，~\n")
FULL_D15 = set("。？！\n~")
PARTICLES = set("了呢啊呀嗎吧啦嘛也兮的著過麼")

# 24 preregistered matched prime pairs (8 rhyme families x 3 delimiter styles)
PRIMES = [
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
TARGET_FAMILIES = sorted({row for _, row, _, _, _ in PRIMES})


def hdr(title):
    print("\n" + "=" * 96 + f"\n{title}\n" + "=" * 96)


def show(s):
    return "".join({"\n": "⏎", " ": "␣"}.get(c, c) for c in s)


def file_sha():
    with open(os.path.join(WDIR, "model.safetensors"), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def blocked(msg):
    print(f"\nBLOCKED: {msg}")
    sys.exit(1)


def rms_norm(x):
    return x / (x.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()


def recover_sound_sheet(m):
    """Recover D15's exact two-decimal pronunciation sheet directly from W['descriptors'][96:128]."""
    SND = m.W["descriptors"][96:128]
    CH = [i for i, c in enumerate(m.vocab) if c not in SPECIAL]
    SP = [i for i, c in enumerate(m.vocab) if c in SPECIAL]
    A = torch.cat([2 * SND.T, torch.ones(384, 1, dtype=torch.float64)], 1)
    y = -(SND ** 2).sum(0)
    rho = torch.linalg.lstsq(A, y[:, None], driver="gelsd").solution[:32, 0]
    B = SND + rho[:, None]
    z = B[:, CH] / (-B[31, CH] * 377)
    F_ = z + z.sum(1, keepdim=True)
    F_[31] = 0
    sheet = torch.zeros(32, 384, dtype=torch.float64)
    sheet[:, CH] = (F_ * 100).round() / 100
    sheet[31, SP] = 1.0
    # Verify reconstruction error against raw SND
    mu = (sheet[:, CH].sum(1, keepdim=True) + sheet[:, [0]]) / 377
    c = sheet - mu
    c = 0.5 * c / c.norm(dim=0)
    rebuilt = c - c.mean(1, keepdim=True)
    recon_err = float((rebuilt - SND).abs().max())
    return sheet, recon_err, CH, SP


def load_d15_sheet_tsv(m):
    tsv_sheet = torch.zeros(32, 384, dtype=torch.float64)
    counts = {}
    with open(os.path.join(D15_DIR, "sheet.tsv"), encoding="utf8") as f:
        for ln in f:
            if ln.startswith("#") or not ln.strip():
                continue
            ch, cnt, _, snd = ln.rstrip("\n").split("\t")
            ch_real = {"⏎": "\n", "␣": " "}.get(ch, ch)
            cid = m.id[ch_real]
            counts[cid] = int(cnt) - 1
            for kv in snd.split():
                r, v = kv.split(":")
                tsv_sheet[int(r) - 96, cid] = float(v)
    return tsv_sheet, counts


def generate_batch(mod, prompts, seeds, n=N_GEN, temp=TEMP):
    """Exact batched KV-cache equivalent of mod.generate(prompt, n, temp, seed) for equal-length
    prompts with len(prompt) + n <= 128 (zero window slide)."""
    W_ = mod.W
    WT = {k: v.T.contiguous() for k, v in W_.items()}
    HALF = mod.c["width"] // 2
    ROOT = mod.c["width"] ** 0.5
    B = len(prompts)
    enc = [mod.encode(p) for p in prompts]
    L = len(enc[0])
    assert all(len(e) == L for e in enc) and L + n <= mod.c["period"]
    total_steps = L - 1 + n
    ids = torch.zeros(B, L + n, dtype=torch.long)
    ids[:, :L] = torch.tensor(enc, dtype=torch.long)
    gens = [torch.Generator().manual_seed(s) for s in seeds]
    heads = [f"layers.{l}.heads.{h}" for l in range(2) for h in range(2)]
    KEY = {k: torch.zeros(B, total_steps, 2 * HALF, dtype=torch.float64) for k in heads + ["pointer"]}
    VAL = {k: torch.zeros(B, total_steps, 2 * HALF, dtype=torch.float64) for k in heads}
    prev = {k: torch.zeros(B, HALF, dtype=torch.float64) for k in KEY}

    def score(h, name, i, t):
        k = h @ WT[name + ".k"]
        KEY[name][:, t, :HALF], KEY[name][:, t, HALF:] = prev[name], k[:, HALF:]
        prev[name] = k[:, :HALF]
        q = h @ WT[name + ".q"]
        return (KEY[name][:, :t + 1] @ q[:, :, None])[:, :, 0] / ROOT + W_[f"position.{i}"][t, :t + 1]

    for t in range(total_steps):
        x = mod.embed[ids[:, t]]
        for l in range(2):
            h, add = rms_norm(x), 0
            for i in range(2):
                k = f"layers.{l}.heads.{i}"
                a = score(h, k, i, t).softmax(-1)
                VAL[k][:, t] = h @ WT[k + ".v"]
                add = add + (a[:, None] @ VAL[k][:, :t + 1])[:, 0] @ WT[k + ".o"]
            x = x + add
            x = x + (rms_norm(x) @ WT[f"layers.{l}.first"]).relu() @ WT[f"layers.{l}.second"]
        x = rms_norm(x)
        ptr_s = score(x, "pointer", 2, t)
        if t >= L - 1:
            logits = x @ mod.unembed.T + W_["bias"][t]
            both = torch.cat([logits, ptr_s], -1).softmax(-1)
            p = both[:, :384].scatter_add(1, ids[:, :t + 1], both[:, 384:])
            lp = p.log()
            lp[:, 1] = -torch.inf
            q = (lp / temp).softmax(-1)
            for b in range(B):
                ids[b, t + 1] = torch.multinomial(q[b], 1, generator=gens[b])
    return ids


def forward_with_branches(mod, ids):
    """Exact replica of mod.forward(ids, cache) returning (log_probs, copy, p_vocab, p_copied)."""
    W_, c = mod.W, mod.c
    T = ids.shape[1]
    assert T <= c["period"]
    x = mod.embed[ids]
    for l in range(c["layers"]):
        h, add = rms_norm(x), 0
        for i in range(c["heads"]):
            n = f"layers.{l}.heads.{i}"
            a = mod._scores(h, n, i).softmax(-1)
            add = add + a @ (h @ W_[n + ".v"].T) @ W_[n + ".o"].T
        x = x + add
        act = (rms_norm(x) @ W_[f"layers.{l}.first"].T).relu()
        x = x + act @ W_[f"layers.{l}.second"].T
    x = rms_norm(x)
    logits = x @ mod.unembed.T + W_["bias"][:T]
    both = torch.cat([logits, mod._scores(x, "pointer", c["heads"])], -1).softmax(-1)
    p_vocab, copy = both[..., : c["vocab"]], both[..., c["vocab"] :]
    p_copied = torch.zeros_like(p_vocab).scatter_add_(2, ids[:, None, :].expand(-1, T, -1), copy)
    return (p_vocab + p_copied).log(), copy, p_vocab, p_copied


def extract_line_ends(id_list, prompt_len, delim_ids, tilde_id, row_of_id):
    """Extract all closed clause-final Chinese characters.
    Each record: dict(pos, ch_id, delim_pos, delim_id, stanza_id, is_subseq).
    Trailing unclosed fragment cut off at generation end is dropped (matching D15/D28).
    """
    out = []
    stanza_id = 0
    last_pos, last_id = None, None
    for p, cid in enumerate(id_list):
        if cid in delim_ids:
            if last_id is not None:
                out.append(dict(pos=last_pos, ch_id=last_id, delim_pos=p, delim_id=cid,
                                stanza_id=stanza_id, is_subseq=(last_pos >= prompt_len)))
            last_pos, last_id = None, None
            if p > 0 and cid == tilde_id:
                stanza_id += 1
        elif int(row_of_id[cid]) >= -1:
            last_pos, last_id = p, cid
    return out


def make_boot_picks(n_clusters=24, n_boot=BOOT, seed=BOOT_SEED):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, n_clusters, (n_boot, n_clusters), generator=g)


def boot_ratio_pair(num_R, den_R, num_C, den_C, picks):
    """Prime-cluster paired bootstrap for pooled ratios R, C, and R - C."""
    nR = torch.tensor(num_R, dtype=torch.float64)
    dR = torch.tensor(den_R, dtype=torch.float64)
    nC = torch.tensor(num_C, dtype=torch.float64)
    dC = torch.tensor(den_C, dtype=torch.float64)
    obs_R = float(nR.sum() / dR.sum()) if float(dR.sum()) > 0 else float("nan")
    obs_C = float(nC.sum() / dC.sum()) if float(dC.sum()) > 0 else float("nan")
    obs_D = obs_R - obs_C
    bR_d = dR[picks].sum(1)
    bC_d = dC[picks].sum(1)
    ok = (bR_d > 0) & (bC_d > 0)
    bR = nR[picks][ok].sum(1) / bR_d[ok]
    bC = nC[picks][ok].sum(1) / bC_d[ok]
    bD = bR - bC
    qs = torch.tensor([0.025, 0.975], dtype=torch.float64)
    r_lo, r_hi = [float(x) for x in torch.quantile(bR, qs)]
    c_lo, c_hi = [float(x) for x in torch.quantile(bC, qs)]
    d_lo, d_hi = [float(x) for x in torch.quantile(bD, qs)]
    return dict(R=obs_R, R_ci=(r_lo, r_hi), C=obs_C, C_ci=(c_lo, c_hi),
                D=obs_D, D_ci=(d_lo, d_hi), nR=float(nR.sum()), dR=float(dR.sum()),
                nC=float(nC.sum()), dC=float(dC.sum()))


def boot_ratio_single(num, den, picks):
    n_ = torch.tensor(num, dtype=torch.float64)
    d_ = torch.tensor(den, dtype=torch.float64)
    obs = float(n_.sum() / d_.sum()) if float(d_.sum()) > 0 else float("nan")
    bd = d_[picks].sum(1)
    ok = bd > 0
    bv = n_[picks][ok].sum(1) / bd[ok]
    lo, hi = [float(x) for x in torch.quantile(bv, torch.tensor([0.025, 0.975], dtype=torch.float64))]
    return obs, (lo, hi)


def fmt_pct(x):
    return f"{100.0 * x:.2f}%"


def fmt_pp(x):
    return f"{100.0 * x:+.2f} pp"


def main():
    torch.set_num_threads(1)
    hdr("D48 — RHYME BY ECHO (run 20261225-neon1-D48)")
    print(f"torch {torch.__version__}, threads={torch.get_num_threads()}, n_gen={N_GEN}, temp={TEMP}")
    print(f"primes per condition: {len(PRIMES)} (8 rhyme families x 3 delimiter styles), seeds/prime: {len(PRIME_SEEDS)}")

    # ==================================================================================
    hdr("GATES")
    # ==================================================================================
    sha0 = file_sha()
    if sha0 != EXPECTED_SHA:
        blocked(f"weights sha256 mismatch: {sha0}")
    print(f"Gate 1: pre-run weights sha256 {sha0[:12]}...{sha0[-5:]} OK")

    m = load(threads=1)
    V, ID, W = m.vocab, m.id, m.W
    TILDE = ID["~"]
    DELIM_IDS = {ID[c] for c in DELIM_CHARS}
    FULL_D15_IDS = {ID[c] for c in FULL_D15}
    PARTICLE_IDS = {ID[c] for c in PARTICLES}

    # Gate 2: direct sound sheet recovery and verification of 時 絲 詩
    sheet, recon_err, CH, SP = recover_sound_sheet(m)
    tsv_sheet, train_counts = load_d15_sheet_tsv(m)
    tsv_diff = float((sheet - tsv_sheet).abs().max())
    if recon_err > 1e-6 or tsv_diff > 1e-6:
        blocked(f"sound sheet mismatch: recon_err={recon_err:.2e}, tsv_diff={tsv_diff:.2e}")

    ROW_OF_ID = torch.full((384,), -2, dtype=torch.long)
    for cid in CH:
        r19 = sheet[:19, cid]
        ones = (r19 == 1.0).nonzero().flatten().tolist()
        if len(ones) == 1:
            ROW_OF_ID[cid] = 96 + ones[0]
        elif len(ones) == 0:
            ROW_OF_ID[cid] = -1  # er class: 兒 而 耳 二
        else:
            blocked(f"multiple 1.0 rhyme rows for {V[cid]}: {ones}")
    n_r19 = int((ROW_OF_ID >= 96).sum())
    n_er = int((ROW_OF_ID == -1).sum())
    n_sp = int((ROW_OF_ID == -2).sum())
    if (n_r19, n_er, n_sp) != (372, 4, 8):
        blocked(f"unexpected row counts: {(n_r19, n_er, n_sp)}")

    print(f"Gate 2: sound sheet recovered from W['descriptors'][96:128]: recon_err={recon_err:.2e}, "
          f"vs D15/sheet.tsv max_diff={tsv_diff:.2e} OK")
    print(f"        vocab split: {n_r19} chars with unique 1.00 row in 96-114, {n_er} er chars "
          f"({''.join(V[i] for i in range(384) if int(ROW_OF_ID[i]) == -1)}), {n_sp} signs (row 127)")
    print("        verification of parents' quoted poem ends (時 絲 詩 時) directly from model table:")
    SND_RAW = W["descriptors"][96:128]
    for ch in ("時", "絲", "詩"):
        cid = ID[ch]
        nz = [(96 + r, float(sheet[r, cid])) for r in range(32) if float(sheet[r, cid]) != 0.0]
        raw_r100 = float(SND_RAW[100 - 96, cid])
        print(f"          {ch} (id={cid:3d}, train_cnt={train_counts[cid]:3d}): primary_row={int(ROW_OF_ID[cid])} "
              f"(raw D[100]={raw_r100:+.4f}); sheet=" + " ".join(f"{r}:{v:.2f}" for r, v in nz))
        if int(ROW_OF_ID[cid]) != 100 or float(sheet[100 - 96, cid]) != 1.0:
            blocked(f"{ch} does not have row 100 == 1.00")
    shared_100 = all(int(ROW_OF_ID[ID[c]]) == 100 for c in ("時", "絲", "詩"))
    print(f"        時 絲 詩 all share primary rhyme row 100 at weight 1.00: {shared_100} OK")

    # Gate 3: validate all 24 matched prime pairs
    prime_meta = []
    for idx, (pid, target_row, style, R_txt, C_txt) in enumerate(PRIMES):
        oov = [c for c in R_txt + C_txt if c not in ID]
        if oov:
            blocked(f"OOV chars in {pid}: {oov}")
        if Counter(R_txt) != Counter(C_txt):
            blocked(f"character multiset mismatch in {pid}")
        if len(R_txt) != len(C_txt) or len(R_txt) > 37:
            blocked(f"length error in {pid}: {len(R_txt)}, {len(C_txt)}")
        dR = [(p, c) for p, c in enumerate(R_txt) if c in DELIM_CHARS]
        dC = [(p, c) for p, c in enumerate(C_txt) if c in DELIM_CHARS]
        if dR != dC or R_txt[0] != "~" or R_txt[-1] not in DELIM_CHARS:
            blocked(f"delimiter mismatch in {pid}")
        R_ids, C_ids = m.encode(R_txt), m.encode(C_txt)
        eR = extract_line_ends(R_ids, len(R_ids), DELIM_IDS, TILDE, ROW_OF_ID)
        eC = extract_line_ends(C_ids, len(C_ids), DELIM_IDS, TILDE, ROW_OF_ID)
        rrR = [int(ROW_OF_ID[e["ch_id"]]) for e in eR]
        rrC = [int(ROW_OF_ID[e["ch_id"]]) for e in eC]
        if len(eR) != 4 or any(r != target_row for r in rrR):
            blocked(f"R ends mismatch in {pid}: {rrR}")
        if len(eC) != 4 or len(set(rrC)) != 4 or target_row in rrC:
            blocked(f"C ends mismatch in {pid}: {rrC}")
        prime_meta.append(dict(
            idx=idx, pid=pid, target=target_row, style=style,
            R_txt=R_txt, C_txt=C_txt, L=len(R_ids),
            R_ends_ids={e["ch_id"] for e in eR},
            C_ends_ids={e["ch_id"] for e in eC},
            R_end_positions={e["pos"] for e in eR},
            C_end_positions={e["pos"] for e in eC},
            all_ch_ids={cid for cid in R_ids if int(ROW_OF_ID[cid]) >= -1},
        ))
    print(f"Gate 3: all {len(PRIMES)} matched prime pairs passed all 6 static constraints OK")

    # Gate 4: batched generator vs stock m.generate on 15 spot checks
    spot_checks = [
        (PRIMES[0][3], 4801), (PRIMES[0][4], 4801),   # 100-a (L=37)
        (PRIMES[1][3], 4801), (PRIMES[1][4], 4801),   # 100-b (L=21, comma)
        (PRIMES[2][3], 4801), (PRIMES[2][4], 4801),   # 100-c (L=21, nl)
        (PRIMES[3][3], 4801), (PRIMES[3][4], 4801),   # 103-a (L=21, period)
        (PRIMES[19][3], 4801), (PRIMES[19][4], 4801), # 111-b (L=21, comma)
        (PRIMES[23][3], 4801), (PRIMES[23][4], 4801), # 114-c (L=21, nl)
        ("~", 1), ("~", 2), ("~", 3),                 # stock ~ (L=1)
    ]
    by_len = {}
    for p_txt, s in spot_checks:
        by_len.setdefault(len(p_txt), []).append((p_txt, s))
    spot_ok = 0
    for L_val, items in by_len.items():
        ps = [x[0] for x in items]
        ss = [x[1] for x in items]
        b_ids = generate_batch(m, ps, ss, n=N_GEN, temp=TEMP)
        for row_ids, (p_txt, s) in zip(b_ids.tolist(), items):
            stock_txt = m.generate(p_txt, N_GEN, temperature=TEMP, seed=s)
            if m.decode(row_ids) != stock_txt:
                blocked(f"batched generator mismatch on prompt={show(p_txt)} seed={s}")
            spot_ok += 1
    print(f"Gate 4: batched generator equals stock m.generate verbatim on {spot_ok}/{len(spot_checks)} spot checks OK")

    # Gate 5: single-pass forward & forward_with_branches vs step-by-step forward
    max_copy_diff = 0.0
    max_lp_diff = 0.0
    for p_txt in (PRIMES[0][3], PRIMES[0][4], PRIMES[1][3], PRIMES[1][4]):
        seq_ids = generate_batch(m, [p_txt], [4801], n=N_GEN, temp=TEMP)[0]
        T_seq = len(seq_ids) - 1
        cache_all = {}
        lp_stock = m.forward(seq_ids[:T_seq][None], cache_all)
        lp_br, copy_br, p_voc, p_cop = forward_with_branches(m, seq_ids[:T_seq][None])
        max_lp_diff = max(max_lp_diff, float((lp_stock - lp_br).abs().max()))
        max_copy_diff = max(max_copy_diff, float((cache_all["copy"] - copy_br).abs().max()))
        # Check step-by-step at 12 positions across prompt and continuation
        for t in (0, 5, len(p_txt) - 1, len(p_txt), len(p_txt) + 10, len(p_txt) + 40, T_seq - 1):
            c_step = {}
            lp_step = m.forward(seq_ids[:t + 1][None], c_step)
            max_copy_diff = max(max_copy_diff, float((c_step["copy"][0, -1] - copy_br[0, t, :t + 1]).abs().max()))
            max_lp_diff = max(max_lp_diff, float((lp_step[0, -1] - lp_br[0, t]).abs().max()))
    if max_copy_diff > 1e-9 or max_lp_diff > 1e-9:
        blocked(f"forward equivalence failed: copy_diff={max_copy_diff:.2e}, lp_diff={max_lp_diff:.2e}")
    print(f"Gate 5: single-pass vs step-by-step forward max_copy_diff={max_copy_diff:.2e}, "
          f"max_lp_diff={max_lp_diff:.2e} (< 1e-9) OK")

    # Gate 6: continuity anchors (D01/D09 copy budget 0.261 on seeds 1..24; D15 6.16% on seeds 1..400)
    ids24 = generate_batch(m, ["~"] * 24, list(range(1, 25)), n=80, temp=0.85)
    c24 = {}
    m.forward(ids24[:, :-1], c24)
    budget24 = float(c24["copy"].sum(-1).mean())
    if f"{budget24:.3f}" != "0.261":
        blocked(f"D01/D09 copy budget anchor mismatch: {budget24:.4f} vs 0.261")

    d15_corpus_path = os.path.join(D15_DIR, "corpus.txt")
    d15_poems = [ln.rstrip("\n").replace("⏎", "\n") for ln in open(d15_corpus_path, encoding="utf8")]
    assert len(d15_poems) == 400
    for s_chk in (1, 200, 400):
        if d15_poems[s_chk - 1] != poem(m, s_chk):
            blocked(f"D15 corpus mismatch on seed {s_chk}")
    PY = load_table()
    r18_names = sorted({PY[V[i]]["r18"] for i in CH})
    R18_OF_ID = torch.full((384,), -2, dtype=torch.long)
    for cid in CH:
        R18_OF_ID[cid] = r18_names.index(PY[V[cid]]["r18"])
    # Reproduce D15's exact pair count and rhyme rate (FULL, r18, deduplicated unordered pair per poem)
    d15_n_pairs = 0
    d15_n_rhyme = 0
    d15_d48_pairs_a, d15_d48_pairs_b = [], []
    for txt in d15_poems:
        ids_p = m.encode(txt)
        les_full = extract_line_ends(ids_p, 1, FULL_D15_IDS, TILDE, ROW_OF_ID)
        seen = set()
        for prev, curr in zip(les_full, les_full[1:]):
            if prev["stanza_id"] != curr["stanza_id"]:
                continue
            a, b = prev["ch_id"], curr["ch_id"]
            if a == b:
                continue
            key = (min(a, b), max(a, b))
            if key not in seen:
                seen.add(key)
                d15_n_pairs += 1
                if int(R18_OF_ID[a]) == int(R18_OF_ID[b]):
                    d15_n_rhyme += 1
        # Also under D48 exact definition (DELIMS = {。, ，, ~, \n}, rows 96-114, all distinct-char pairs)
        les_d48 = extract_line_ends(ids_p, 1, DELIM_IDS, TILDE, ROW_OF_ID)
        for prev, curr in zip(les_d48, les_d48[1:]):
            if prev["stanza_id"] == curr["stanza_id"] and prev["ch_id"] != curr["ch_id"]:
                d15_d48_pairs_a.append(prev["ch_id"])
                d15_d48_pairs_b.append(curr["ch_id"])
    d15_rate = d15_n_rhyme / d15_n_pairs
    d15_d48_rate = float((ROW_OF_ID[torch.tensor(d15_d48_pairs_a)] == ROW_OF_ID[torch.tensor(d15_d48_pairs_b)]).double().mean())
    if d15_n_pairs != 3168 or f"{d15_rate:.4f}" != "0.0616":
        blocked(f"D15 rhyme anchor mismatch: {d15_n_pairs}, {d15_rate:.4f} (expected 3168, 0.0616)")
    print(f"Gate 6: D01/D09 copy budget seeds 1..24 = {budget24:.3f} (anchor 0.261) OK")
    print(f"        D15 exact rhyme anchor seeds 1..400 = {d15_n_rhyme}/{d15_n_pairs} = {d15_rate:.4f} ({100*d15_rate:.2f}%, anchor 0.0616) OK")
    print(f"        D15 seeds 1..400 under D48 metric (DELIMS={{。,，,~,⏎}}, rows 96-114, no dedup): "
          f"{int((ROW_OF_ID[torch.tensor(d15_d48_pairs_a)] == ROW_OF_ID[torch.tensor(d15_d48_pairs_b)]).sum())}/{len(d15_d48_pairs_a)} = {100*d15_d48_rate:.2f}%")

    # ==================================================================================
    hdr("GENERATION — 240 RHYMING + 240 MATCHED CONTROL + 240 UNPRIMED BASELINE")
    # ==================================================================================
    # Generate R and C continuations grouped by prompt length (L=37 for 100-a, L=21 for the other 23)
    # Store as lists indexed by [cond]["R"|"C"][prime_idx][seed_idx] -> dict(ids, copy, p_vocab, p_copied, prompt_nll)
    DATA = {"R": [[None] * len(PRIME_SEEDS) for _ in range(len(PRIMES))],
            "C": [[None] * len(PRIME_SEEDS) for _ in range(len(PRIMES))]}

    for L_val in sorted({pm["L"] for pm in prime_meta}):
        jobs = []
        for cond in ("R", "C"):
            for pm in prime_meta:
                if pm["L"] != L_val:
                    continue
                txt = pm["R_txt"] if cond == "R" else pm["C_txt"]
                for s_idx, s in enumerate(PRIME_SEEDS):
                    jobs.append((cond, pm["idx"], s_idx, txt, s))
        prompts_b = [j[3] for j in jobs]
        seeds_b = [j[4] for j in jobs]
        ids_b = generate_batch(m, prompts_b, seeds_b, n=N_GEN, temp=TEMP)
        # Forward in chunks of 120 to keep peak memory tiny
        for start in range(0, len(jobs), 120):
            end = min(start + 120, len(jobs))
            sub_ids = ids_b[start:end]
            lp_b, copy_b, pvoc_b, pcop_b = forward_with_branches(m, sub_ids[:, :-1])
            for k in range(end - start):
                cond, p_idx, s_idx, _, _ = jobs[start + k]
                seq = sub_ids[k]
                # NLL on prompt tokens (predicting positions 1..L-1)
                prompt_lp = lp_b[k, :L_val - 1].gather(1, seq[1:L_val, None]).squeeze(1)
                cont_lp = lp_b[k, L_val - 1:].gather(1, seq[L_val:, None]).squeeze(1)
                DATA[cond][p_idx][s_idx] = dict(
                    ids=seq.tolist(),
                    L=L_val,
                    copy=copy_b[k],
                    p_vocab=pvoc_b[k],
                    p_copied=pcop_b[k],
                    prompt_nll=float(-prompt_lp.mean()),
                    cont_nll=float(-cont_lp.mean()),
                )

    # Generate 240 fresh unprimed '~' baseline poems
    ids_U = generate_batch(m, ["~"] * len(UNPRIMED_SEEDS), UNPRIMED_SEEDS, n=N_GEN, temp=TEMP)
    print(f"generated 240 rhyming continuations, 240 matched control continuations, and 240 unprimed '~' poems "
          f"(elapsed {time.time() - T_START:.1f} s)")

    # Verify zero unknown tokens in all generated continuations
    unk_R = sum(1 for p in range(len(PRIMES)) for s in range(len(PRIME_SEEDS)) if 1 in DATA["R"][p][s]["ids"])
    unk_C = sum(1 for p in range(len(PRIMES)) for s in range(len(PRIME_SEEDS)) if 1 in DATA["C"][p][s]["ids"])
    unk_U = int((ids_U == 1).sum())
    if unk_R or unk_C or unk_U:
        blocked(f"unknown tokens generated: R={unk_R}, C={unk_C}, U={unk_U}")
    print(f"corpus integrity: 0 unknown tokens across all 720 sequences (R={unk_R}, C={unk_C}, U={unk_U}) OK")

    # ==================================================================================
    hdr("PROMPT BALANCE & CONTINUATION STRUCTURE DIAGNOSTICS")
    # ==================================================================================
    r_pnll = [DATA["R"][i][0]["prompt_nll"] for i in range(len(PRIMES))]
    c_pnll = [DATA["C"][i][0]["prompt_nll"] for i in range(len(PRIMES))]
    r_cnll = [DATA["R"][i][s]["cont_nll"] for i in range(len(PRIMES)) for s in range(len(PRIME_SEEDS))]
    c_cnll = [DATA["C"][i][s]["cont_nll"] for i in range(len(PRIMES)) for s in range(len(PRIME_SEEDS))]
    r_imm_tilde = sum(DATA["R"][i][s]["ids"][prime_meta[i]["L"]] == TILDE
                      for i in range(len(PRIMES)) for s in range(len(PRIME_SEEDS)))
    c_imm_tilde = sum(DATA["C"][i][s]["ids"][prime_meta[i]["L"]] == TILDE
                      for i in range(len(PRIMES)) for s in range(len(PRIME_SEEDS)))
    r_le_cnts = [train_counts[cid] for pm in prime_meta for cid in [m.encode(pm["R_txt"])[p] for p in pm["R_end_positions"]]]
    c_le_cnts = [train_counts[cid] for pm in prime_meta for cid in [m.encode(pm["C_txt"])[p] for p in pm["C_end_positions"]]]
    print(f"mean prompt NLL (nats/char):       R = {sum(r_pnll)/len(r_pnll):.3f}   C = {sum(c_pnll)/len(c_pnll):.3f}   "
          f"(R - C = {(sum(r_pnll)-sum(c_pnll))/len(r_pnll):+.3f})")
    print(f"mean continuation NLL (nats/char): R = {sum(r_cnll)/len(r_cnll):.3f}   C = {sum(c_cnll)/len(c_cnll):.3f}   "
          f"(R - C = {(sum(r_cnll)-sum(c_cnll))/len(r_cnll):+.3f})")
    print(f"mean prompt line-end train count:  R = {sum(r_le_cnts)/len(r_le_cnts):.1f}   C = {sum(c_le_cnts)/len(c_le_cnts):.1f}")
    print(f"immediate '~' as 1st gen char:     R = {r_imm_tilde}/240 ({100*r_imm_tilde/240:.1f}%)   "
          f"C = {c_imm_tilde}/240 ({100*c_imm_tilde/240:.1f}%)")
    for st in ("period", "comma", "nl"):
        r_st = sum(DATA["R"][i][s]["ids"][prime_meta[i]["L"]] == TILDE
                   for i in range(len(PRIMES)) if prime_meta[i]["style"] == st for s in range(len(PRIME_SEEDS)))
        c_st = sum(DATA["C"][i][s]["ids"][prime_meta[i]["L"]] == TILDE
                   for i in range(len(PRIMES)) if prime_meta[i]["style"] == st for s in range(len(PRIME_SEEDS)))
        print(f"  style={st:6s} immediate '~':      R = {r_st}/80 ({100*r_st/80:.1f}%)   C = {c_st}/80 ({100*c_st/80:.1f}%)")

    # ==================================================================================
    # EXTRACT ALL LINE-END RECORDS AND PAIR RECORDS
    # ==================================================================================
    # For R and C, extract line ends, pairs, and continuation stats
    LE = {"R": [], "C": []}       # list of dicts per subsequent line-end
    PAIRS = {"R": [], "C": []}    # list of dicts per within-stanza neighbouring pair (prev, curr) with curr.is_subseq
    for cond in ("R", "C"):
        for i, pm in enumerate(prime_meta):
            L_val = pm["L"]
            for s_idx in range(len(PRIME_SEEDS)):
                seq = DATA[cond][i][s_idx]["ids"]
                les = extract_line_ends(seq, L_val, DELIM_IDS, TILDE, ROW_OF_ID)
                DATA[cond][i][s_idx]["les"] = les
                sub_rank = 0
                for k, le in enumerate(les):
                    if not le["is_subseq"]:
                        continue
                    sub_rank += 1
                    rec = dict(
                        prime_idx=i, seed_idx=s_idx, target=pm["target"], style=pm["style"],
                        pos=le["pos"], ch_id=le["ch_id"], delim_pos=le["delim_pos"],
                        delim_id=le["delim_id"], stanza_id=le["stanza_id"], sub_rank=sub_rank,
                        row=int(ROW_OF_ID[le["ch_id"]]),
                        in_R_ends=(le["ch_id"] in pm["R_ends_ids"]),
                        in_C_ends=(le["ch_id"] in pm["C_ends_ids"]),
                        in_prompt=(le["ch_id"] in pm["all_ch_ids"]),
                    )
                    LE[cond].append(rec)
                    if k > 0 and les[k - 1]["stanza_id"] == le["stanza_id"]:
                        prev = les[k - 1]
                        PAIRS[cond].append(dict(
                            prime_idx=i, seed_idx=s_idx, target=pm["target"], style=pm["style"],
                            stanza_id=le["stanza_id"],
                            from_prompt=(not prev["is_subseq"]),
                            a=prev["ch_id"], b=le["ch_id"],
                            same_char=(prev["ch_id"] == le["ch_id"]),
                            same_row=(int(ROW_OF_ID[prev["ch_id"]]) == int(ROW_OF_ID[le["ch_id"]])),
                            both_target=(int(ROW_OF_ID[prev["ch_id"]]) == pm["target"] and int(ROW_OF_ID[le["ch_id"]]) == pm["target"]),
                        ))

    # Extract unprimed '~' baseline records
    U_LES = []
    U_PAIRS = []
    for k_u in range(len(UNPRIMED_SEEDS)):
        les = extract_line_ends(ids_U[k_u].tolist(), 1, DELIM_IDS, TILDE, ROW_OF_ID)
        for j, le in enumerate(les):
            U_LES.append(dict(poem_idx=k_u, ch_id=le["ch_id"], row=int(ROW_OF_ID[le["ch_id"]]),
                              stanza_id=le["stanza_id"]))
            if j > 0 and les[j - 1]["stanza_id"] == le["stanza_id"]:
                a, b = les[j - 1]["ch_id"], le["ch_id"]
                U_PAIRS.append(dict(poem_idx=k_u, a=a, b=b, same_char=(a == b),
                                    same_row=(int(ROW_OF_ID[a]) == int(ROW_OF_ID[b]))))

    U_dist_pairs = [p for p in U_PAIRS if not p["same_char"]]
    U_pair_rate = sum(p["same_row"] for p in U_dist_pairs) / len(U_dist_pairs)
    U_same_char_rate = sum(p["same_char"] for p in U_PAIRS) / len(U_PAIRS)
    U_tgt_by_fam = {fam: sum(le["row"] == fam for le in U_LES) / len(U_LES) for fam in TARGET_FAMILIES}
    U_tgt_mean = sum(U_tgt_by_fam.values()) / len(TARGET_FAMILIES)

    print(f"\nsubsequent line-ends extracted:    R = {len(LE['R'])} ({len(LE['R'])/240:.2f}/cont)   "
          f"C = {len(LE['C'])} ({len(LE['C'])/240:.2f}/cont)   U = {len(U_LES)} ({len(U_LES)/240:.2f}/poem)")
    r_s0_n = sum(le["stanza_id"] == 0 for le in LE["R"])
    c_s0_n = sum(le["stanza_id"] == 0 for le in LE["C"])
    print(f"  in primed stanza (stanza 0):     R = {r_s0_n} ({r_s0_n/240:.2f}/cont)   C = {c_s0_n} ({c_s0_n/240:.2f}/cont)")
    print(f"  after first '~' (stanza >= 1):   R = {len(LE['R'])-r_s0_n}   C = {len(LE['C'])-c_s0_n}")

    # Build shared bootstrap picks and shuffled row assignments
    PICKS = make_boot_picks(len(PRIMES), BOOT, BOOT_SEED)
    g_shuf = torch.Generator().manual_seed(SHUF_SEED)
    CH_T = torch.tensor(CH, dtype=torch.long)
    TRUE_CH_ROWS = ROW_OF_ID[CH_T]
    SHUF_ROWS = torch.empty(SHUF, 384, dtype=torch.long)
    SHUF_ROWS[:, :] = ROW_OF_ID[None, :]
    for b in range(SHUF):
        perm = torch.randperm(len(CH), generator=g_shuf)
        SHUF_ROWS[b, CH_T] = TRUE_CH_ROWS[perm]

    def shuf_pair_null(pair_list):
        if not pair_list:
            return float("nan"), float("nan"), float("nan"), float("nan")
        a = torch.tensor([p["a"] for p in pair_list], dtype=torch.long)
        b = torch.tensor([p["b"] for p in pair_list], dtype=torch.long)
        obs = float((ROW_OF_ID[a] == ROW_OF_ID[b]).double().mean())
        vals = (SHUF_ROWS[:, a] == SHUF_ROWS[:, b]).double().mean(1)
        p_val = float((1 + (vals >= obs).sum()) / (SHUF + 1))
        q95 = float(torch.quantile(vals, 0.95))
        return obs, float(vals.mean()), q95, p_val

    def shuf_tgt_null(le_list):
        if not le_list:
            return float("nan"), float("nan"), float("nan"), float("nan")
        c = torch.tensor([le["ch_id"] for le in le_list], dtype=torch.long)
        t = torch.tensor([le["target"] for le in le_list], dtype=torch.long)
        obs = float((ROW_OF_ID[c] == t).double().mean())
        vals = (SHUF_ROWS[:, c] == t[None, :]).double().mean(1)
        p_val = float((1 + (vals >= obs).sum()) / (SHUF + 1))
        q95 = float(torch.quantile(vals, 0.95))
        return obs, float(vals.mean()), q95, p_val

    def eval_pair_slice(label, pred_fn):
        nR, dR, nC, dC = [], [], [], []
        subR, subC = [], []
        for i in range(len(PRIMES)):
            pr = [p for p in PAIRS["R"] if p["prime_idx"] == i and pred_fn(p)]
            pc = [p for p in PAIRS["C"] if p["prime_idx"] == i and pred_fn(p)]
            subR.extend(pr)
            subC.extend(pc)
            nR.append(sum(p["same_row"] for p in pr))
            dR.append(len(pr))
            nC.append(sum(p["same_row"] for p in pc))
            dC.append(len(pc))
        bt = boot_ratio_pair(nR, dR, nC, dC, PICKS)
        _, shR_m, shR_95, shR_p = shuf_pair_null(subR)
        _, shC_m, shC_95, shC_p = shuf_pair_null(subC)
        bt.update(shR_m=shR_m, shR_95=shR_95, shR_p=shR_p, shC_m=shC_m, shC_95=shC_95, shC_p=shC_p, label=label)
        return bt

    def eval_tgt_slice(label, pred_fn, hit_fn=lambda le: le["row"] == le["target"], run_shuf=True):
        nR, dR, nC, dC = [], [], [], []
        subR, subC = [], []
        for i in range(len(PRIMES)):
            lr = [le for le in LE["R"] if le["prime_idx"] == i and pred_fn(le)]
            lc = [le for le in LE["C"] if le["prime_idx"] == i and pred_fn(le)]
            subR.extend(lr)
            subC.extend(lc)
            nR.append(sum(hit_fn(le) for le in lr))
            dR.append(len(lr))
            nC.append(sum(hit_fn(le) for le in lc))
            dC.append(len(lc))
        bt = boot_ratio_pair(nR, dR, nC, dC, PICKS)
        if run_shuf:
            _, shR_m, shR_95, shR_p = shuf_tgt_null(subR)
            _, shC_m, shC_95, shC_p = shuf_tgt_null(subC)
        else:
            shR_m = shR_95 = shR_p = shC_m = shC_95 = shC_p = float("nan")
        bt.update(shR_m=shR_m, shR_95=shR_95, shR_p=shR_p, shC_m=shC_m, shC_95=shC_95, shC_p=shC_p, label=label)
        return bt

    # ==================================================================================
    hdr("PRIMARY RESULT — T1: NEIGHBOURING SUBSEQUENT LINE-END RHYME-ROW SHARING (a != b)")
    # ==================================================================================
    T1_all = eval_pair_slice("All subsequent pairs (a != b)", lambda p: not p["same_char"])
    T1_s0  = eval_pair_slice("Primed stanza only (stanza 0, a != b)", lambda p: (not p["same_char"]) and p["stanza_id"] == 0)
    T1_s1  = eval_pair_slice("Post-'~' stanzas (stanza >= 1, a != b)", lambda p: (not p["same_char"]) and p["stanza_id"] >= 1)
    T1_p2c = eval_pair_slice("Prime-last -> 1st cont line-end (a != b)", lambda p: (not p["same_char"]) and p["from_prompt"])
    T1_c2c = eval_pair_slice("Cont -> Cont within stanza (a != b)", lambda p: (not p["same_char"]) and (not p["from_prompt"]))
    T1_inc = eval_pair_slice("All subsequent pairs (incl. a == b)", lambda p: True)

    # Exact same-character repeat rate P(a == b)
    rep_nR = [sum(p["same_char"] for p in PAIRS["R"] if p["prime_idx"] == i) for i in range(len(PRIMES))]
    rep_dR = [sum(1 for p in PAIRS["R"] if p["prime_idx"] == i) for i in range(len(PRIMES))]
    rep_nC = [sum(p["same_char"] for p in PAIRS["C"] if p["prime_idx"] == i) for i in range(len(PRIMES))]
    rep_dC = [sum(1 for p in PAIRS["C"] if p["prime_idx"] == i) for i in range(len(PRIMES))]
    T1_rep = boot_ratio_pair(rep_nR, rep_dR, rep_nC, rep_dC, PICKS)

    u_obs, u_shm, u_sh95, u_shp = shuf_pair_null(U_dist_pairs)
    print(f"Reference baselines (a != b):")
    print(f"  D15 stock (400 poems, FULL, r18, dedup):          6.16% (6.2%; shuffled 5.8%)")
    print(f"  Fresh unprimed '~' U (240 poems, D48 metric):     {fmt_pct(U_pair_rate)} ({sum(p['same_row'] for p in U_dist_pairs)}/{len(U_dist_pairs)}; "
          f"shuffled row null {fmt_pct(u_shm)}, 95th {fmt_pct(u_sh95)}, p={u_shp:.4f}; exact-char repeat {fmt_pct(U_same_char_rate)})")
    print()
    for res in (T1_all, T1_s0, T1_s1, T1_p2c, T1_c2c, T1_inc):
        print(f"{res['label']}:")
        print(f"  Rhyming R: {int(res['nR']):4d}/{int(res['dR']):4d} = {fmt_pct(res['R'])} "
              f"[95% {fmt_pct(res['R_ci'][0])}, {fmt_pct(res['R_ci'][1])}]   "
              f"shuf_null={fmt_pct(res['shR_m'])} (95th {fmt_pct(res['shR_95'])}, p={res['shR_p']:.4f})")
        print(f"  Control C: {int(res['nC']):4d}/{int(res['dC']):4d} = {fmt_pct(res['C'])} "
              f"[95% {fmt_pct(res['C_ci'][0])}, {fmt_pct(res['C_ci'][1])}]   "
              f"shuf_null={fmt_pct(res['shC_m'])} (95th {fmt_pct(res['shC_95'])}, p={res['shC_p']:.4f})")
        print(f"  R - C:     {fmt_pp(res['D'])} [95% {fmt_pp(res['D_ci'][0])}, {fmt_pp(res['D_ci'][1])}]   "
              f"R - U({fmt_pct(U_pair_rate)}): {fmt_pp(res['R'] - U_pair_rate)}")
    print(f"Exact same-character neighbouring repeat P(a == b):")
    print(f"  R = {int(T1_rep['nR'])}/{int(T1_rep['dR'])} = {fmt_pct(T1_rep['R'])} [{fmt_pct(T1_rep['R_ci'][0])}, {fmt_pct(T1_rep['R_ci'][1])}]   "
          f"C = {int(T1_rep['nC'])}/{int(T1_rep['dC'])} = {fmt_pct(T1_rep['C'])} [{fmt_pct(T1_rep['C_ci'][0])}, {fmt_pct(T1_rep['C_ci'][1])}]   "
          f"R - C = {fmt_pp(T1_rep['D'])} [{fmt_pp(T1_rep['D_ci'][0])}, {fmt_pp(T1_rep['D_ci'][1])}]")

    # ==================================================================================
    hdr("PRIMARY RESULT — T2: TARGET-ROW PROPAGATION RATE P(row(c) == r*)")
    # ==================================================================================
    T2_all = eval_tgt_slice("All subsequent line-ends", lambda le: True)
    T2_s0  = eval_tgt_slice("Primed stanza only (stanza 0)", lambda le: le["stanza_id"] == 0)
    T2_s1  = eval_tgt_slice("Post-'~' stanzas (stanza >= 1)", lambda le: le["stanza_id"] >= 1)
    T2_1st = eval_tgt_slice("First continuation line-end only (sub_rank == 1)", lambda le: le["sub_rank"] == 1)
    T2_1st_s0 = eval_tgt_slice("First cont line-end inside primed stanza (sub_rank == 1, stanza 0)",
                               lambda le: le["sub_rank"] == 1 and le["stanza_id"] == 0)

    # Exact decomposition of T2_all and T2_s0 into:
    # (1) Echo of R's 4 prime line-end chars, (2) Echo of other prompt chars on row r*, (3) Truly novel row-r* chars (not in prompt)
    T2_echo_Re = eval_tgt_slice("Decomp (1) Prime R-line-end echo (c in R_ends)", lambda le: True,
                                hit_fn=lambda le: le["in_R_ends"], run_shuf=False)
    T2_echo_mid = eval_tgt_slice("Decomp (2) Prime mid-clause row-r* echo", lambda le: True,
                                 hit_fn=lambda le: (le["row"] == le["target"]) and le["in_prompt"] and (not le["in_R_ends"]), run_shuf=False)
    T2_novel_all = eval_tgt_slice("Decomp (3) Truly novel row-r* (c not in prompt, /all)", lambda le: True,
                                  hit_fn=lambda le: (le["row"] == le["target"]) and (not le["in_prompt"]), run_shuf=False)
    T2_novel_cond = eval_tgt_slice("Novel-only conditional P(row == r* | c not in prompt)",
                                   lambda le: not le["in_prompt"], hit_fn=lambda le: le["row"] == le["target"], run_shuf=True)
    T2_echo_Ce = eval_tgt_slice("Symmetric control: echo of C's 4 line-ends (c in C_ends)", lambda le: True,
                                hit_fn=lambda le: le["in_C_ends"], run_shuf=False)

    # Same decomposition restricted to primed stanza (stanza 0)
    T2s0_echo_Re = eval_tgt_slice("Stanza 0 decomp (1) Prime R-line-end echo (c in R_ends)",
                                  lambda le: le["stanza_id"] == 0, hit_fn=lambda le: le["in_R_ends"], run_shuf=False)
    T2s0_novel_all = eval_tgt_slice("Stanza 0 decomp (3) Truly novel row-r* (c not in prompt, /stanza0)",
                                    lambda le: le["stanza_id"] == 0,
                                    hit_fn=lambda le: (le["row"] == le["target"]) and (not le["in_prompt"]), run_shuf=False)
    T2s0_novel_cond = eval_tgt_slice("Stanza 0 novel-only P(row == r* | c not in prompt)",
                                     lambda le: (le["stanza_id"] == 0) and (not le["in_prompt"]),
                                     hit_fn=lambda le: le["row"] == le["target"], run_shuf=True)
    T2s0_echo_Ce = eval_tgt_slice("Stanza 0 symmetric control: echo of C's 4 line-ends (c in C_ends)",
                                  lambda le: le["stanza_id"] == 0, hit_fn=lambda le: le["in_C_ends"], run_shuf=False)

    print(f"Unprimed '~' baseline mean rate across the 8 target rows: {fmt_pct(U_tgt_mean)}")
    print("  per target row in U: " + "  ".join(f"r{fam}:{fmt_pct(U_tgt_by_fam[fam])}" for fam in TARGET_FAMILIES))
    print()
    for res in (T2_all, T2_s0, T2_s1, T2_1st, T2_1st_s0):
        print(f"{res['label']}:")
        print(f"  Rhyming R: {int(res['nR']):4d}/{int(res['dR']):4d} = {fmt_pct(res['R'])} "
              f"[95% {fmt_pct(res['R_ci'][0])}, {fmt_pct(res['R_ci'][1])}]   "
              f"shuf_null={fmt_pct(res['shR_m'])} (95th {fmt_pct(res['shR_95'])}, p={res['shR_p']:.4f})")
        print(f"  Control C: {int(res['nC']):4d}/{int(res['dC']):4d} = {fmt_pct(res['C'])} "
              f"[95% {fmt_pct(res['C_ci'][0])}, {fmt_pct(res['C_ci'][1])}]   "
              f"shuf_null={fmt_pct(res['shC_m'])} (95th {fmt_pct(res['shC_95'])}, p={res['shC_p']:.4f})")
        print(f"  R - C:     {fmt_pp(res['D'])} [95% {fmt_pp(res['D_ci'][0])}, {fmt_pp(res['D_ci'][1])}]   "
              f"R - U({fmt_pct(U_tgt_mean)}): {fmt_pp(res['R'] - U_tgt_mean)}")

    print("\n--- Verbatim Echo vs Truly Novel Rhyme Decomposition ---")
    for res in (T2_echo_Re, T2_echo_mid, T2_novel_all, T2_novel_cond, T2_echo_Ce,
                T2s0_echo_Re, T2s0_novel_all, T2s0_novel_cond, T2s0_echo_Ce):
        sh_str = f"   shuf_null={fmt_pct(res['shR_m'])} (p={res['shR_p']:.4f})" if res["shR_p"] == res["shR_p"] else ""
        print(f"{res['label']}:")
        print(f"  R = {int(res['nR']):4d}/{int(res['dR']):4d} ({fmt_pct(res['R'])})   "
              f"C = {int(res['nC']):4d}/{int(res['dC']):4d} ({fmt_pct(res['C'])})   "
              f"R - C = {fmt_pp(res['D'])} [95% {fmt_pp(res['D_ci'][0])}, {fmt_pp(res['D_ci'][1])}]{sh_str}")

    # ==================================================================================
    hdr("PRIMARY MECHANISM CHECK — T3: POINTER COPY PATH (D09 INDUCTION MACHINERY)")
    # ==================================================================================
    P2 = W["position.2"]

    def collect_pointer_stats(cond):
        # Per-prime accumulators for bootstrap
        S = {k: [0.0] * len(PRIMES) for k in (
            # T3a: predicting subsequent line-ends (t = pos(le) - 1)
            "le_n", "le_top_tgt", "le_top_Re", "le_top_Ce", "le_top_novel_tgt",
            "le_top_from_ple", "le_top_match", "le_budget", "le_mass_tgt", "le_mass_tgt_share",
            "le_pvoc_tgt", "le_pcop_tgt", "le_pvoc_Re", "le_pcop_Re", "le_pvoc_nov", "le_pcop_nov",
            "le_adv_all_sum", "le_adv_all_n", "le_adv_nomatch_sum", "le_adv_nomatch_n",
            "le_adv_ple_sum", "le_adv_ple_n",
            # Primed stanza (stanza 0) T3a
            "s0_le_n", "s0_le_top_tgt", "s0_le_top_Re", "s0_le_top_Ce",
            "s0_le_mass_tgt_share", "s0_le_pvoc_tgt", "s0_le_pcop_tgt",
            "s0_le_pvoc_nov", "s0_le_pcop_nov", "s0_le_pvoc_Re", "s0_le_pcop_Re",
            # T3b-1: standing ON a subsequent line-end (t = pos(le), predicting delimiter)
            "on_n", "on_top_delim", "on_top_prev_samerow", "on_top_prev_samerow_diffch", "on_top_prev_samech",
            # T3b-2: standing ON delimiter right after a line-end (t = delim_pos, t >= L-1)
            "aft_n", "aft_top_tgt", "aft_mass_tgt_share", "aft_top_Re", "aft_top_Ce",
            # T3b-3: all continuation steps (t = L-1 .. L+N_GEN-2)
            "all_n", "all_budget", "all_top_tgt", "all_mass_tgt_share", "all_top_match",
        )}
        for i, pm in enumerate(prime_meta):
            L_val = pm["L"]
            tgt = pm["target"]
            R_ends = pm["R_ends_ids"]
            C_ends = pm["C_ends_ids"]
            all_p_ch = pm["all_ch_ids"]
            ple_pos = pm["R_end_positions"]  # identical positions for R and C
            # Masks over vocab (384) for exact branch attribution
            m_tgt = (ROW_OF_ID == tgt).double()
            m_Re = torch.zeros(384, dtype=torch.float64)
            for cid in R_ends:
                m_Re[cid] = 1.0
            m_nov = m_tgt.clone()
            for cid in all_p_ch:
                m_nov[cid] = 0.0

            for s_idx in range(len(PRIME_SEEDS)):
                rec = DATA[cond][i][s_idx]
                seq = rec["ids"]
                seq_t = torch.tensor(seq, dtype=torch.long)
                copy_m = rec["copy"]      # [T, T] where T = L + N_GEN - 1
                pvoc_m = rec["p_vocab"]   # [T, 384]
                pcop_m = rec["p_copied"]  # [T, 384]
                les = rec["les"]
                T_tot = len(seq) - 1

                # T3b-3: all continuation steps t = L-1 .. T_tot-1
                for t in range(L_val - 1, T_tot):
                    row_c = copy_m[t, :t + 1]
                    B_t = float(row_c.sum())
                    j_top = int(row_c.argmax())
                    ctx_rows = ROW_OF_ID[seq_t[:t + 1]]
                    tgt_mask = (ctx_rows == tgt)
                    S["all_n"][i] += 1
                    S["all_budget"][i] += B_t
                    S["all_top_tgt"][i] += int(int(ROW_OF_ID[seq[j_top]]) == tgt)
                    S["all_mass_tgt_share"][i] += float(row_c[tgt_mask].sum()) / B_t if B_t > 0 else 0.0
                    S["all_top_match"][i] += int(j_top >= 1 and seq[j_top - 1] == seq[t])

                # Step right after prime's final line-end (t = L_val - 1, standing on prime's final delimiter)
                # plus every continuation delimiter (t = le["delim_pos"] < T_tot)
                delim_steps = [L_val - 1] + [le["delim_pos"] for le in les if le["is_subseq"] and le["delim_pos"] < T_tot]
                for t in delim_steps:
                    row_c = copy_m[t, :t + 1]
                    B_t = float(row_c.sum())
                    j_top = int(row_c.argmax())
                    ctx_rows = ROW_OF_ID[seq_t[:t + 1]]
                    S["aft_n"][i] += 1
                    S["aft_top_tgt"][i] += int(int(ROW_OF_ID[seq[j_top]]) == tgt)
                    S["aft_top_Re"][i] += int(seq[j_top] in R_ends)
                    S["aft_top_Ce"][i] += int(seq[j_top] in C_ends)
                    S["aft_mass_tgt_share"][i] += float(row_c[ctx_rows == tgt].sum()) / B_t if B_t > 0 else 0.0

                # T3a and T3b-1 over subsequent line-ends
                for le in les:
                    if not le["is_subseq"]:
                        continue
                    pos = le["pos"]
                    t_pred = pos - 1  # step predicting the line-end character seq[pos]
                    row_c = copy_m[t_pred, :t_pred + 1]
                    B_t = float(row_c.sum())
                    j_top = int(row_c.argmax())
                    top_ch = seq[j_top]
                    ctx_ids = seq_t[:t_pred + 1]
                    ctx_rows = ROW_OF_ID[ctx_ids]
                    tgt_mask = (ctx_rows == tgt)
                    mass_tgt = float(row_c[tgt_mask].sum())
                    mass_share = mass_tgt / B_t if B_t > 0 else 0.0

                    pv_tgt = float(pvoc_m[t_pred] @ m_tgt)
                    pc_tgt = float(pcop_m[t_pred] @ m_tgt)
                    pv_Re = float(pvoc_m[t_pred] @ m_Re)
                    pc_Re = float(pcop_m[t_pred] @ m_Re)
                    pv_nov = float(pvoc_m[t_pred] @ m_nov)
                    pc_nov = float(pcop_m[t_pred] @ m_nov)

                    S["le_n"][i] += 1
                    S["le_top_tgt"][i] += int(int(ROW_OF_ID[top_ch]) == tgt)
                    S["le_top_Re"][i] += int(top_ch in R_ends)
                    S["le_top_Ce"][i] += int(top_ch in C_ends)
                    S["le_top_novel_tgt"][i] += int(int(ROW_OF_ID[top_ch]) == tgt and (top_ch not in all_p_ch))
                    S["le_top_from_ple"][i] += int(j_top in ple_pos)
                    S["le_top_match"][i] += int(j_top >= 1 and seq[j_top - 1] == seq[t_pred])
                    S["le_budget"][i] += B_t
                    S["le_mass_tgt"][i] += mass_tgt
                    S["le_mass_tgt_share"][i] += mass_share
                    S["le_pvoc_tgt"][i] += pv_tgt
                    S["le_pcop_tgt"][i] += pc_tgt
                    S["le_pvoc_Re"][i] += pv_Re
                    S["le_pcop_Re"][i] += pc_Re
                    S["le_pvoc_nov"][i] += pv_nov
                    S["le_pcop_nov"][i] += pc_nov

                    # D09 content score = log(copy) - position.2
                    content = row_c.clamp_min(1e-300).log() - P2[t_pred, :t_pred + 1]
                    ch_mask = (ctx_rows >= -1)
                    other_ch = ch_mask & (~tgt_mask)
                    if bool(tgt_mask.any()) and bool(other_ch.any()):
                        S["le_adv_all_sum"][i] += float(content[tgt_mask].mean() - content[other_ch].mean())
                        S["le_adv_all_n"][i] += 1
                    # Non-induction-match Chinese targets only (remove exact bigram replay)
                    match_m = torch.zeros(t_pred + 1, dtype=torch.bool)
                    if t_pred >= 1:
                        match_m[1:] = (ctx_ids[:-1] == seq[t_pred])
                    nm_tgt = tgt_mask & (~match_m)
                    nm_oth = other_ch & (~match_m)
                    if bool(nm_tgt.any()) and bool(nm_oth.any()):
                        S["le_adv_nomatch_sum"][i] += float(content[nm_tgt].mean() - content[nm_oth].mean())
                        S["le_adv_nomatch_n"][i] += 1
                    # Prime line-end positions vs prime mid-clause Chinese positions (within prompt < L_val)
                    ple_m = torch.zeros(t_pred + 1, dtype=torch.bool)
                    for p_pos in ple_pos:
                        ple_m[p_pos] = True
                    pmid_m = (torch.arange(t_pred + 1) < L_val) & ch_mask & (~ple_m)
                    if bool(ple_m.any()) and bool(pmid_m.any()):
                        S["le_adv_ple_sum"][i] += float(content[ple_m].mean() - content[pmid_m].mean())
                        S["le_adv_ple_n"][i] += 1

                    if le["stanza_id"] == 0:
                        S["s0_le_n"][i] += 1
                        S["s0_le_top_tgt"][i] += int(int(ROW_OF_ID[top_ch]) == tgt)
                        S["s0_le_top_Re"][i] += int(top_ch in R_ends)
                        S["s0_le_top_Ce"][i] += int(top_ch in C_ends)
                        S["s0_le_mass_tgt_share"][i] += mass_share
                        S["s0_le_pvoc_tgt"][i] += pv_tgt
                        S["s0_le_pcop_tgt"][i] += pc_tgt
                        S["s0_le_pvoc_Re"][i] += pv_Re
                        S["s0_le_pcop_Re"][i] += pc_Re
                        S["s0_le_pvoc_nov"][i] += pv_nov
                        S["s0_le_pcop_nov"][i] += pc_nov

                    # T3b-1: standing ON the subsequent line-end (t = pos, predicting delimiter)
                    if pos < T_tot:
                        row_on = copy_m[pos, :pos + 1]
                        j_on = int(row_on.argmax())
                        S["on_n"][i] += 1
                        S["on_top_delim"][i] += int(seq[j_on] in DELIM_IDS)
                        if j_on >= 1:
                            prev_ch = seq[j_on - 1]
                            cur_ch = seq[pos]
                            same_r = (int(ROW_OF_ID[prev_ch]) == int(ROW_OF_ID[cur_ch])) and (int(ROW_OF_ID[cur_ch]) >= -1)
                            S["on_top_prev_samerow"][i] += int(same_r)
                            S["on_top_prev_samerow_diffch"][i] += int(same_r and (prev_ch != cur_ch))
                            S["on_top_prev_samech"][i] += int(prev_ch == cur_ch)
        return S

    PR = collect_pointer_stats("R")
    PC = collect_pointer_stats("C")

    def ptr_line(label, num_key, den_key, is_pct=True, unit=""):
        bt = boot_ratio_pair(PR[num_key], PR[den_key], PC[num_key], PC[den_key], PICKS)
        if is_pct:
            print(f"  {label:52s} R={fmt_pct(bt['R']):>7s} [{fmt_pct(bt['R_ci'][0])},{fmt_pct(bt['R_ci'][1])}]  "
                  f"C={fmt_pct(bt['C']):>7s}  R-C={fmt_pp(bt['D']):>9s} [{fmt_pp(bt['D_ci'][0])},{fmt_pp(bt['D_ci'][1])}]")
        else:
            print(f"  {label:52s} R={bt['R']:+.4f}{unit} [{bt['R_ci'][0]:+.4f},{bt['R_ci'][1]:+.4f}]  "
                  f"C={bt['C']:+.4f}{unit}  R-C={bt['D']:+.4f} [{bt['D_ci'][0]:+.4f},{bt['D_ci'][1]:+.4f}]")
        return bt

    print("T3a. Predicting subsequent line-ends (t = pos(subseq_le) - 1):")
    T3a_all = ptr_line("Top copy target on target row r* (all cont)", "le_top_tgt", "le_n")
    T3a_s0  = ptr_line("Top copy target on target row r* (stanza 0)", "s0_le_top_tgt", "s0_le_n")
    ptr_line("Top copy target in R's 4 prime line-ends (all)", "le_top_Re", "le_n")
    ptr_line("Top copy target in C's 4 prime line-ends (all)", "le_top_Ce", "le_n")
    ptr_line("Top copy target in R's 4 prime line-ends (stanza 0)", "s0_le_top_Re", "s0_le_n")
    ptr_line("Top copy target in C's 4 prime line-ends (stanza 0)", "s0_le_top_Ce", "s0_le_n")
    ptr_line("Top copy target on novel row-r* char (not prompt)", "le_top_novel_tgt", "le_n")
    ptr_line("Top copy target sits at a prime line-end position", "le_top_from_ple", "le_n")
    ptr_line("Top copy target is D09 induction match", "le_top_match", "le_n")
    ptr_line("Share of copy mass on row r* (all cont)", "le_mass_tgt_share", "le_n")
    ptr_line("Share of copy mass on row r* (stanza 0)", "s0_le_mass_tgt_share", "s0_le_n")
    ptr_line("Mean copy budget B(t) at line-end pred", "le_budget", "le_n", is_pct=False)

    print("\nT3a-branches. Exact probability mass on row r* at line-end pred steps (p_vocab vs p_copied):")
    ptr_line("P_vocab(row == r*)  [all cont]", "le_pvoc_tgt", "le_n")
    ptr_line("P_copied(row == r*) [all cont]", "le_pcop_tgt", "le_n")
    ptr_line("P_vocab(R_ends)     [all cont]", "le_pvoc_Re", "le_n")
    ptr_line("P_copied(R_ends)    [all cont]", "le_pcop_Re", "le_n")
    ptr_line("P_vocab(novel r*)   [all cont]", "le_pvoc_nov", "le_n")
    ptr_line("P_copied(novel r*)  [all cont]", "le_pcop_nov", "le_n")
    ptr_line("P_vocab(row == r*)  [stanza 0]", "s0_le_pvoc_tgt", "s0_le_n")
    ptr_line("P_copied(row == r*) [stanza 0]", "s0_le_pcop_tgt", "s0_le_n")
    ptr_line("P_vocab(R_ends)     [stanza 0]", "s0_le_pvoc_Re", "s0_le_n")
    ptr_line("P_copied(R_ends)    [stanza 0]", "s0_le_pcop_Re", "s0_le_n")
    ptr_line("P_vocab(novel r*)   [stanza 0]", "s0_le_pvoc_nov", "s0_le_n")
    ptr_line("P_copied(novel r*)  [stanza 0]", "s0_le_pcop_nov", "s0_le_n")

    print("\nT3a-content. D09 pointer content-score advantage (log copy - position.2, nats):")
    ptr_line("Content adv: row-r* vs other Chinese (all pos)", "le_adv_all_sum", "le_adv_all_n", is_pct=False)
    ptr_line("Content adv: row-r* vs other (non-match only)", "le_adv_nomatch_sum", "le_adv_nomatch_n", is_pct=False)
    ptr_line("Content adv: prime line-ends vs prime mid-clause", "le_adv_ple_sum", "le_adv_ple_n", is_pct=False)

    print("\nT3b. At & immediately after line-end positions + all continuation steps:")
    ptr_line("ON line-end: top target is a delimiter", "on_top_delim", "on_n")
    ptr_line("ON line-end: j*-1 shares row with cur (all)", "on_top_prev_samerow", "on_n")
    ptr_line("ON line-end: j*-1 shares row, DIFF char", "on_top_prev_samerow_diffch", "on_n")
    ptr_line("ON line-end: j*-1 is SAME char (exact D09 match)", "on_top_prev_samech", "on_n")
    ptr_line("AFTER line-end (on delim): top target on row r*", "aft_top_tgt", "aft_n")
    ptr_line("AFTER line-end (on delim): copy mass share on r*", "aft_mass_tgt_share", "aft_n")
    ptr_line("AFTER line-end (on delim): top target in R_ends", "aft_top_Re", "aft_n")
    ptr_line("AFTER line-end (on delim): top target in C_ends", "aft_top_Ce", "aft_n")
    ptr_line("ALL cont steps: mean copy budget", "all_budget", "all_n", is_pct=False)
    ptr_line("ALL cont steps: top copy target on row r*", "all_top_tgt", "all_n")
    ptr_line("ALL cont steps: copy mass share on row r*", "all_mass_tgt_share", "all_n")
    ptr_line("ALL cont steps: D09 induction match share", "all_top_match", "all_n")

    # ==================================================================================
    hdr("VERDICT (EXACT RULES FROM PREREG.md)")
    # ==================================================================================
    def check_T1(res):
        pass_bar = (res["R"] >= 0.085 and (res["R"] - U_pair_rate) >= 0.020
                    and res["D"] >= 0.015 and res["D_ci"][0] > 0.0 and res["shR_p"] <= 0.01)
        opp_bar = (res["D"] <= -0.015 and res["D_ci"][1] < 0.0)
        return pass_bar, opp_bar

    def check_T2(res):
        pass_bar = (res["R"] >= 0.090 and (res["R"] - U_tgt_mean) >= 0.025
                    and res["D"] >= 0.020 and res["D_ci"][0] > 0.0 and res["shR_p"] <= 0.01)
        opp_bar = (res["D"] <= -0.020 and res["D_ci"][1] < 0.0)
        return pass_bar, opp_bar

    def check_T3a(res):
        return (res["D"] >= 0.020 and res["D_ci"][0] > 0.0)

    t1_pass, t1_opp = check_T1(T1_all)
    t2_pass, t2_opp = check_T2(T2_all)
    t3a_pass = check_T3a(T3a_all)

    t1_s0_pass, t1_s0_opp = check_T1(T1_s0)
    t2_s0_pass, t2_s0_opp = check_T2(T2_s0)
    t3a_s0_pass = check_T3a(T3a_s0)

    print(f"Full 80-char continuation:")
    print(f"  T1 (neighbouring a!=b): R={fmt_pct(T1_all['R'])} (>=8.5%:{T1_all['R']>=0.085}), "
          f"R-U={fmt_pp(T1_all['R']-U_pair_rate)} (>=+2.0:{T1_all['R']-U_pair_rate>=0.020}), "
          f"R-C={fmt_pp(T1_all['D'])} [{fmt_pp(T1_all['D_ci'][0])},{fmt_pp(T1_all['D_ci'][1])}] (>=+1.5 & CI>0:{T1_all['D']>=0.015 and T1_all['D_ci'][0]>0}), "
          f"p_shuf={T1_all['shR_p']:.4f} (<=0.01:{T1_all['shR_p']<=0.01}) -> PASS={t1_pass}, OPP={t1_opp}")
    print(f"  T2 (target row r*):     R={fmt_pct(T2_all['R'])} (>=9.0%:{T2_all['R']>=0.090}), "
          f"R-U={fmt_pp(T2_all['R']-U_tgt_mean)} (>=+2.5:{T2_all['R']-U_tgt_mean>=0.025}), "
          f"R-C={fmt_pp(T2_all['D'])} [{fmt_pp(T2_all['D_ci'][0])},{fmt_pp(T2_all['D_ci'][1])}] (>=+2.0 & CI>0:{T2_all['D']>=0.020 and T2_all['D_ci'][0]>0}), "
          f"p_shuf={T2_all['shR_p']:.4f} (<=0.01:{T2_all['shR_p']<=0.01}) -> PASS={t2_pass}, OPP={t2_opp}")
    print(f"  T3a (pointer line-end): R={fmt_pct(T3a_all['R'])}, C={fmt_pct(T3a_all['C'])}, "
          f"R-C={fmt_pp(T3a_all['D'])} [{fmt_pp(T3a_all['D_ci'][0])},{fmt_pp(T3a_all['D_ci'][1])}] -> PASS={t3a_pass}")
    print(f"Primed stanza only (stanza 0, before first '~'):")
    print(f"  T1_s0: R={fmt_pct(T1_s0['R'])}, C={fmt_pct(T1_s0['C'])}, R-C={fmt_pp(T1_s0['D'])} "
          f"[{fmt_pp(T1_s0['D_ci'][0])},{fmt_pp(T1_s0['D_ci'][1])}], p_shuf={T1_s0['shR_p']:.4f} -> PASS={t1_s0_pass}, OPP={t1_s0_opp}")
    print(f"  T2_s0: R={fmt_pct(T2_s0['R'])}, C={fmt_pct(T2_s0['C'])}, R-C={fmt_pp(T2_s0['D'])} "
          f"[{fmt_pp(T2_s0['D_ci'][0])},{fmt_pp(T2_s0['D_ci'][1])}], p_shuf={T2_s0['shR_p']:.4f} -> PASS={t2_s0_pass}, OPP={t2_s0_opp}")
    print(f"  T3a_s0: R={fmt_pct(T3a_s0['R'])}, C={fmt_pct(T3a_s0['C'])}, R-C={fmt_pp(T3a_s0['D'])} "
          f"[{fmt_pp(T3a_s0['D_ci'][0])},{fmt_pp(T3a_s0['D_ci'][1])}] -> PASS={t3a_s0_pass}")

    if t1_pass and t2_pass:
        verdict = "SUPPORTED"
    elif ((t1_pass != t2_pass) and (not t1_opp) and (not t2_opp)) or (t1_s0_pass and t2_s0_pass and t3a_s0_pass):
        verdict = "PARTIALLY SUPPORTED"
    elif (not t1_pass and not t2_pass and not (t1_s0_pass and t2_s0_pass and t3a_s0_pass)
          and not t1_opp and not t2_opp and not t1_s0_opp and not t2_s0_opp):
        verdict = "NO STRUCTURE"
    else:
        verdict = "REFUTED"
    print(f"\n>>> PREREGISTERED VERDICT: {verdict} <<<")

    # ==================================================================================
    hdr("SECONDARY BREAKDOWNS — BY DELIMITER STYLE, BY RHYME FAMILY, AND AGENTS' 100-a")
    # ==================================================================================
    print("By delimiter style (T1 a!=b and T2 target-row, all cont and stanza 0):")
    print(f"  {'style':8s} {'T1_R':>7s} {'T1_C':>7s} {'T1_diff':>9s} | {'T2_R':>7s} {'T2_C':>7s} {'T2_diff':>9s} | "
          f"{'T2s0_R':>7s} {'T2s0_C':>7s} {'T2s0_diff':>10s}")
    for st in ("period", "comma", "nl"):
        pR = [p for p in PAIRS["R"] if (not p["same_char"]) and p["style"] == st]
        pC = [p for p in PAIRS["C"] if (not p["same_char"]) and p["style"] == st]
        lR = [le for le in LE["R"] if le["style"] == st]
        lC = [le for le in LE["C"] if le["style"] == st]
        s0R = [le for le in lR if le["stanza_id"] == 0]
        s0C = [le for le in lC if le["stanza_id"] == 0]
        r1 = sum(p["same_row"] for p in pR) / len(pR)
        c1 = sum(p["same_row"] for p in pC) / len(pC)
        r2 = sum(le["row"] == le["target"] for le in lR) / len(lR)
        c2 = sum(le["row"] == le["target"] for le in lC) / len(lC)
        rs0 = sum(le["row"] == le["target"] for le in s0R) / len(s0R) if s0R else float("nan")
        cs0 = sum(le["row"] == le["target"] for le in s0C) / len(s0C) if s0C else float("nan")
        print(f"  {st:8s} {fmt_pct(r1):>7s} {fmt_pct(c1):>7s} {fmt_pp(r1-c1):>9s} | "
              f"{fmt_pct(r2):>7s} {fmt_pct(c2):>7s} {fmt_pp(r2-c2):>9s} | "
              f"{fmt_pct(rs0):>7s} {fmt_pct(cs0):>7s} {fmt_pp(rs0-cs0):>10s}")

    print("\nBy rhyme family (rows 96-114; T1 a!=b, T2 target-row, and novel target-row):")
    print(f"  {'row':>4s} {'U_tgt':>7s} | {'T1_R':>7s} {'T1_C':>7s} {'diff':>8s} | "
          f"{'T2_R':>7s} {'T2_C':>7s} {'diff':>8s} | {'Re_R':>6s} {'Re_C':>6s} | {'nov_R':>6s} {'nov_C':>6s}")
    for fam in TARGET_FAMILIES:
        pR = [p for p in PAIRS["R"] if (not p["same_char"]) and p["target"] == fam]
        pC = [p for p in PAIRS["C"] if (not p["same_char"]) and p["target"] == fam]
        lR = [le for le in LE["R"] if le["target"] == fam]
        lC = [le for le in LE["C"] if le["target"] == fam]
        r1 = sum(p["same_row"] for p in pR) / len(pR)
        c1 = sum(p["same_row"] for p in pC) / len(pC)
        r2 = sum(le["row"] == fam for le in lR) / len(lR)
        c2 = sum(le["row"] == fam for le in lC) / len(lC)
        reR = sum(le["in_R_ends"] for le in lR) / len(lR)
        reC = sum(le["in_R_ends"] for le in lC) / len(lC)
        nvR = sum(le["row"] == fam and (not le["in_prompt"]) for le in lR) / len(lR)
        nvC = sum(le["row"] == fam and (not le["in_prompt"]) for le in lC) / len(lC)
        print(f"  {fam:4d} {fmt_pct(U_tgt_by_fam[fam]):>7s} | {fmt_pct(r1):>7s} {fmt_pct(c1):>7s} {fmt_pp(r1-c1):>8s} | "
              f"{fmt_pct(r2):>7s} {fmt_pct(c2):>7s} {fmt_pp(r2-c2):>8s} | {fmt_pct(reR):>6s} {fmt_pct(reC):>6s} | "
              f"{fmt_pct(nvR):>6s} {fmt_pct(nvC):>6s}")

    # Specific spotlight on 100-a (agents' 時 絲 詩 時 prime)
    lR_100a = [le for le in LE["R"] if le["prime_idx"] == 0]
    lC_100a = [le for le in LE["C"] if le["prime_idx"] == 0]
    pR_100a = [p for p in PAIRS["R"] if (not p["same_char"]) and p["prime_idx"] == 0]
    pC_100a = [p for p in PAIRS["C"] if (not p["same_char"]) and p["prime_idx"] == 0]
    print(f"\nAgents' own pattern spotlight (prime 100-a: 時 絲 詩 時, 10 seeds):")
    print(f"  T1 (a!=b):     R={sum(p['same_row'] for p in pR_100a)}/{len(pR_100a)} ({fmt_pct(sum(p['same_row'] for p in pR_100a)/len(pR_100a))})   "
          f"C={sum(p['same_row'] for p in pC_100a)}/{len(pC_100a)} ({fmt_pct(sum(p['same_row'] for p in pC_100a)/len(pC_100a))})")
    print(f"  T2 (row 100):  R={sum(le['row']==100 for le in lR_100a)}/{len(lR_100a)} ({fmt_pct(sum(le['row']==100 for le in lR_100a)/len(lR_100a))})   "
          f"C={sum(le['row']==100 for le in lC_100a)}/{len(lC_100a)} ({fmt_pct(sum(le['row']==100 for le in lC_100a)/len(lC_100a))})")
    print(f"  Echo 時/絲/詩:  R={sum(le['in_R_ends'] for le in lR_100a)}/{len(lR_100a)} ({fmt_pct(sum(le['in_R_ends'] for le in lR_100a)/len(lR_100a))})   "
          f"C={sum(le['in_R_ends'] for le in lC_100a)}/{len(lC_100a)} ({fmt_pct(sum(le['in_R_ends'] for le in lC_100a)/len(lC_100a))})")
    print(f"  Novel row 100: R={sum(le['row']==100 and not le['in_prompt'] for le in lR_100a)}/{len(lR_100a)}   "
          f"C={sum(le['row']==100 and not le['in_prompt'] for le in lC_100a)}/{len(lC_100a)}")

    # ==================================================================================
    hdr("SENSITIVITY CHECKS — PARTICLES EXCLUDED, D15 FULL+r18+DEDUP")
    # ==================================================================================
    T1_nopart = eval_pair_slice("T1 (a != b, D15 particles excluded)",
                                lambda p: (not p["same_char"]) and (p["a"] not in PARTICLE_IDS) and (p["b"] not in PARTICLE_IDS))
    T2_nopart = eval_tgt_slice("T2 (D15 particles excluded)",
                               lambda le: le["ch_id"] not in PARTICLE_IDS)
    for res in (T1_nopart, T2_nopart):
        print(f"  {res['label']:40s} R={fmt_pct(res['R'])}  C={fmt_pct(res['C'])}  "
              f"R-C={fmt_pp(res['D'])} [{fmt_pp(res['D_ci'][0])},{fmt_pp(res['D_ci'][1])}]  shuf_p={res['shR_p']:.4f}")

    # D15 exact FULL + r18 + unordered-pair deduplication per continuation
    d15s_nR, d15s_dR, d15s_nC, d15s_dC = [], [], [], []
    for i, pm in enumerate(prime_meta):
        for cond, nl, dl in (("R", d15s_nR, d15s_dR), ("C", d15s_nC, d15s_dC)):
            hits = tot = 0
            for s_idx in range(len(PRIME_SEEDS)):
                seq = DATA[cond][i][s_idx]["ids"]
                les_f = extract_line_ends(seq, pm["L"], FULL_D15_IDS, TILDE, ROW_OF_ID)
                seen = set()
                for prev, curr in zip(les_f, les_f[1:]):
                    if not curr["is_subseq"] or prev["stanza_id"] != curr["stanza_id"]:
                        continue
                    a, b = prev["ch_id"], curr["ch_id"]
                    if a == b:
                        continue
                    key = (min(a, b), max(a, b))
                    if key not in seen:
                        seen.add(key)
                        tot += 1
                        hits += int(int(R18_OF_ID[a]) == int(R18_OF_ID[b]))
            nl.append(hits)
            dl.append(tot)
    bt_d15s = boot_ratio_pair(d15s_nR, d15s_dR, d15s_nC, d15s_dC, PICKS)
    print(f"  {'T1 under D15 exact (FULL, r18, dedup)':40s} R={fmt_pct(bt_d15s['R'])} ({int(bt_d15s['nR'])}/{int(bt_d15s['dR'])})  "
          f"C={fmt_pct(bt_d15s['C'])} ({int(bt_d15s['nC'])}/{int(bt_d15s['dC'])})  "
          f"R-C={fmt_pp(bt_d15s['D'])} [{fmt_pp(bt_d15s['D_ci'][0])},{fmt_pp(bt_d15s['D_ci'][1])}]")

    # ==================================================================================
    hdr("QUALITATIVE EXAMPLES — SEED 4801 FOR 100-a, 100-b, 103-a, 109-c")
    # ==================================================================================
    for pid_ex in ("100-a", "100-b", "103-a", "109-c"):
        i_ex = next(pm["idx"] for pm in prime_meta if pm["pid"] == pid_ex)
        L_ex = prime_meta[i_ex]["L"]
        tgt_ex = prime_meta[i_ex]["target"]
        for cond in ("R", "C"):
            seq = DATA[cond][i_ex][0]["ids"]
            p_str = show(m.decode(seq[:L_ex]))
            c_str = show(m.decode(seq[L_ex:]))
            sub_ends = [(V[le["ch_id"]], int(ROW_OF_ID[le["ch_id"]]), le["stanza_id"])
                        for le in DATA[cond][i_ex][0]["les"] if le["is_subseq"]]
            hits_str = " ".join(f"{ch}(r{r}{'*' if r==tgt_ex else ''},s{st})" for ch, r, st in sub_ends)
            print(f"[{pid_ex} {cond} seed 4801] PROMPT: {p_str}")
            print(f"  CONT: {c_str}")
            print(f"  SUBSEQ ENDS: {hits_str}")

    # ==================================================================================
    # EXPLORATORY — added after the preregistered results above had been seen (PREREG.md,
    # Deviations). Nothing below feeds the verdict; the preregistered analysis above is unchanged.
    # ==================================================================================
    hdr("EXPLORATORY — added after preregistered verdict (PREREG.md, Deviations)")

    # Helper for pointer-off batched generation (same exact arithmetic, copy branch zeroed)
    def generate_batch_no_ptr(mod, prompts, seeds, n=N_GEN, temp=TEMP):
        W_ = mod.W
        WT = {k: v.T.contiguous() for k, v in W_.items()}
        HALF = mod.c["width"] // 2
        ROOT = mod.c["width"] ** 0.5
        B = len(prompts)
        enc = [mod.encode(p) for p in prompts]
        L = len(enc[0])
        assert all(len(e) == L for e in enc) and L + n <= mod.c["period"]
        total_steps = L - 1 + n
        ids = torch.zeros(B, L + n, dtype=torch.long)
        ids[:, :L] = torch.tensor(enc, dtype=torch.long)
        gens = [torch.Generator().manual_seed(s) for s in seeds]
        heads = [f"layers.{l}.heads.{h}" for l in range(2) for h in range(2)]
        KEY = {k: torch.zeros(B, total_steps, 2 * HALF, dtype=torch.float64) for k in heads}
        VAL = {k: torch.zeros(B, total_steps, 2 * HALF, dtype=torch.float64) for k in heads}
        prev = {k: torch.zeros(B, HALF, dtype=torch.float64) for k in KEY}

        def score(h, name, i, t):
            k = h @ WT[name + ".k"]
            KEY[name][:, t, :HALF], KEY[name][:, t, HALF:] = prev[name], k[:, HALF:]
            prev[name] = k[:, :HALF]
            q = h @ WT[name + ".q"]
            return (KEY[name][:, :t + 1] @ q[:, :, None])[:, :, 0] / ROOT + W_[f"position.{i}"][t, :t + 1]

        for t in range(total_steps):
            x = mod.embed[ids[:, t]]
            for l in range(2):
                h, add = rms_norm(x), 0
                for i in range(2):
                    k = f"layers.{l}.heads.{i}"
                    a = score(h, k, i, t).softmax(-1)
                    VAL[k][:, t] = h @ WT[k + ".v"]
                    add = add + (a[:, None] @ VAL[k][:, :t + 1])[:, 0] @ WT[k + ".o"]
                x = x + add
                x = x + (rms_norm(x) @ WT[f"layers.{l}.first"]).relu() @ WT[f"layers.{l}.second"]
            x = rms_norm(x)
            if t >= L - 1:
                logits = x @ mod.unembed.T + W_["bias"][t]
                lp = logits.log_softmax(-1)
                lp[:, 1] = -torch.inf
                q = (lp / temp).softmax(-1)
                for b in range(B):
                    ids[b, t + 1] = torch.multinomial(q[b], 1, generator=gens[b])
        return ids

    # E1: Independent per-prime seeds (eliminating cross-prime RNG coupling from shared seeds 4801..4810)
    print("E1. Independent per-prime seeds (seed = 480000 + 100*prime_idx + s, paired R vs C within each prime):")
    IND_DATA = {"R": [[None] * len(PRIME_SEEDS) for _ in range(len(PRIMES))],
                "C": [[None] * len(PRIME_SEEDS) for _ in range(len(PRIMES))]}
    for L_val in sorted({pm["L"] for pm in prime_meta}):
        jobs = []
        for cond in ("R", "C"):
            for pm in prime_meta:
                if pm["L"] != L_val:
                    continue
                txt = pm["R_txt"] if cond == "R" else pm["C_txt"]
                for s_idx in range(len(PRIME_SEEDS)):
                    jobs.append((cond, pm["idx"], s_idx, txt, 480000 + 100 * pm["idx"] + s_idx))
        ids_b = generate_batch(m, [j[3] for j in jobs], [j[4] for j in jobs], n=N_GEN, temp=TEMP)
        for k, (cond, p_idx, s_idx, _, _) in enumerate(jobs):
            IND_DATA[cond][p_idx][s_idx] = ids_b[k].tolist()

    def summarize_ind(data_dict, meta_list, picks_use):
        le_d, pr_d = {"R": [], "C": []}, {"R": [], "C": []}
        for cond in ("R", "C"):
            for k_idx, pm in enumerate(meta_list):
                for s_idx in range(len(PRIME_SEEDS)):
                    seq = data_dict[cond][pm["idx"]][s_idx]
                    les = extract_line_ends(seq, pm["L"], DELIM_IDS, TILDE, ROW_OF_ID)
                    for j, le in enumerate(les):
                        if not le["is_subseq"]:
                            continue
                        le_d[cond].append(dict(
                            k_idx=k_idx, target=pm["target"], stanza_id=le["stanza_id"],
                            ch_id=le["ch_id"], row=int(ROW_OF_ID[le["ch_id"]]),
                            in_R_ends=(le["ch_id"] in pm["R_ends_ids"]),
                            in_C_ends=(le["ch_id"] in pm["C_ends_ids"]),
                            in_prompt=(le["ch_id"] in pm["all_ch_ids"]),
                        ))
                        if j > 0 and les[j - 1]["stanza_id"] == le["stanza_id"]:
                            a, b = les[j - 1]["ch_id"], le["ch_id"]
                            pr_d[cond].append(dict(
                                k_idx=k_idx, stanza_id=le["stanza_id"], a=a, b=b,
                                same_char=(a == b), same_row=(int(ROW_OF_ID[a]) == int(ROW_OF_ID[b])),
                            ))
        n_cl = len(meta_list)

        def pair_bt(pred):
            nR = [sum(p["same_row"] for p in pr_d["R"] if p["k_idx"] == i and pred(p)) for i in range(n_cl)]
            dR = [sum(1 for p in pr_d["R"] if p["k_idx"] == i and pred(p)) for i in range(n_cl)]
            nC = [sum(p["same_row"] for p in pr_d["C"] if p["k_idx"] == i and pred(p)) for i in range(n_cl)]
            dC = [sum(1 for p in pr_d["C"] if p["k_idx"] == i and pred(p)) for i in range(n_cl)]
            return boot_ratio_pair(nR, dR, nC, dC, picks_use), [p for p in pr_d["R"] if pred(p)]

        def le_bt(pred, hit):
            nR = [sum(hit(le) for le in le_d["R"] if le["k_idx"] == i and pred(le)) for i in range(n_cl)]
            dR = [sum(1 for le in le_d["R"] if le["k_idx"] == i and pred(le)) for i in range(n_cl)]
            nC = [sum(hit(le) for le in le_d["C"] if le["k_idx"] == i and pred(le)) for i in range(n_cl)]
            dC = [sum(1 for le in le_d["C"] if le["k_idx"] == i and pred(le)) for i in range(n_cl)]
            return boot_ratio_pair(nR, dR, nC, dC, picks_use), [le for le in le_d["R"] if pred(le)]

        return pair_bt, le_bt, pr_d, le_d

    ind_pbt, ind_lbt, _, _ = summarize_ind(IND_DATA, prime_meta, PICKS)
    for lab, fn in (
        ("E1 T1 all cont (a != b)", lambda: ind_pbt(lambda p: not p["same_char"])),
        ("E1 T1 stanza 0 (a != b)", lambda: ind_pbt(lambda p: (not p["same_char"]) and p["stanza_id"] == 0)),
    ):
        bt, subR = fn()
        _, shm, _, shp = shuf_pair_null(subR)
        print(f"  {lab:44s} R={fmt_pct(bt['R'])} ({int(bt['nR'])}/{int(bt['dR'])})  "
              f"C={fmt_pct(bt['C'])} ({int(bt['nC'])}/{int(bt['dC'])})  "
              f"R-C={fmt_pp(bt['D'])} [{fmt_pp(bt['D_ci'][0])},{fmt_pp(bt['D_ci'][1])}]  shuf_p={shp:.4f}")
    for lab, pred, hit, do_sh in (
        ("E1 T2 all cont (row == r*)", lambda le: True, lambda le: le["row"] == le["target"], True),
        ("E1 T2 stanza 0 (row == r*)", lambda le: le["stanza_id"] == 0, lambda le: le["row"] == le["target"], True),
        ("E1 Decomp prime R-ends echo (all)", lambda le: True, lambda le: le["in_R_ends"], False),
        ("E1 Decomp truly novel r* (all, /all)", lambda le: True, lambda le: le["row"] == le["target"] and (not le["in_prompt"]), False),
        ("E1 Decomp novel-only P(r*|not prompt)", lambda le: not le["in_prompt"], lambda le: le["row"] == le["target"], True),
        ("E1 Decomp prime R-ends echo (stanza 0)", lambda le: le["stanza_id"] == 0, lambda le: le["in_R_ends"], False),
        ("E1 Decomp truly novel r* (stanza 0)", lambda le: le["stanza_id"] == 0, lambda le: le["row"] == le["target"] and (not le["in_prompt"]), False),
        ("E1 Symmetric control: C-ends echo (all)", lambda le: True, lambda le: le["in_C_ends"], False),
    ):
        bt, subR = ind_lbt(pred, hit)
        sh_s = f"  shuf_p={shuf_tgt_null(subR)[3]:.4f}" if do_sh else ""
        print(f"  {lab:44s} R={fmt_pct(bt['R'])} ({int(bt['nR'])}/{int(bt['dR'])})  "
              f"C={fmt_pct(bt['C'])} ({int(bt['nC'])}/{int(bt['dC'])})  "
              f"R-C={fmt_pp(bt['D'])} [{fmt_pp(bt['D_ci'][0])},{fmt_pp(bt['D_ci'][1])}]{sh_s}")

    # E2: Clause-identical cross-family non-rhyming control (C_x) on the 23 4-char primes (zero grammar/NLL gap!)
    print("\nE2. Clause-identical cross-family non-rhyming control C_x (23 4-char primes, exact same 92 clauses, independent seeds):")
    meta23 = [pm for pm in prime_meta if pm["L"] == 21]
    Cx_txt_by_idx = {}
    Cx_ends_by_idx = {}
    for st in ("period", "comma", "nl"):
        grp = [pm for pm in meta23 if pm["style"] == st]
        M_g = len(grp)
        # Split each 21-char prime "~" + 4 clauses of 5 chars each (4 Chinese + 1 delim)
        clauses = [[pm["R_txt"][1 + 5 * k:1 + 5 * (k + 1)] for k in range(4)] for pm in grp]
        for j, pm in enumerate(grp):
            cx = "~" + "".join(clauses[(j + k) % M_g][k] for k in range(4))
            assert len(cx) == 21
            cx_les = extract_line_ends(m.encode(cx), 21, DELIM_IDS, TILDE, ROW_OF_ID)
            cx_rows = [int(ROW_OF_ID[e["ch_id"]]) for e in cx_les]
            assert len(cx_rows) == 4 and len(set(cx_rows)) == 4
            Cx_txt_by_idx[pm["idx"]] = cx
            Cx_ends_by_idx[pm["idx"]] = {e["ch_id"] for e in cx_les}
    # Check NLL balance of R_23 vs C_x
    r23_prompts = [pm["R_txt"] for pm in meta23]
    cx_prompts = [Cx_txt_by_idx[pm["idx"]] for pm in meta23]
    r23_t = torch.tensor([m.encode(p) for p in r23_prompts], dtype=torch.long)
    cx_t = torch.tensor([m.encode(p) for p in cx_prompts], dtype=torch.long)
    r23_nll = float(-m.forward(r23_t[:, :-1]).gather(2, r23_t[:, 1:, None]).mean())
    cx_nll = float(-m.forward(cx_t[:, :-1]).gather(2, cx_t[:, 1:, None]).mean())
    print(f"  prompt NLL (23 4-char primes): R_23 = {r23_nll:.3f}   C_x = {cx_nll:.3f}   (R_23 - C_x = {r23_nll - cx_nll:+.3f})")

    # Generate C_x on the exact same independent seeds as E1
    cx_jobs = [(pm["idx"], s_idx, Cx_txt_by_idx[pm["idx"]], 480000 + 100 * pm["idx"] + s_idx)
               for pm in meta23 for s_idx in range(len(PRIME_SEEDS))]
    cx_ids_b = generate_batch(m, [j[2] for j in cx_jobs], [j[3] for j in cx_jobs], n=N_GEN, temp=TEMP)
    CX_DATA = {"R": IND_DATA["R"], "C": [[None] * len(PRIME_SEEDS) for _ in range(len(PRIMES))]}
    for k, (p_idx, s_idx, _, _) in enumerate(cx_jobs):
        CX_DATA["C"][p_idx][s_idx] = cx_ids_b[k].tolist()

    PICKS23 = make_boot_picks(len(meta23), BOOT, BOOT_SEED + 23)
    cx_pbt, _, cx_prd, cx_led = summarize_ind(CX_DATA, meta23, PICKS23)
    for lab, pred in (
        ("E2 T1 all cont (a != b): R_23 vs C_x", lambda p: not p["same_char"]),
        ("E2 T1 stanza 0 (a != b): R_23 vs C_x", lambda p: (not p["same_char"]) and p["stanza_id"] == 0),
        ("E2 T1 prime->cont1 (a != b): R_23 vs C_x", lambda p: (not p["same_char"]) and p["stanza_id"] == 0),
    ):
        if "prime->cont1" in lab:
            continue
        bt, subR = cx_pbt(pred)
        _, shm, _, shp = shuf_pair_null(subR)
        print(f"  {lab:44s} R={fmt_pct(bt['R'])} ({int(bt['nR'])}/{int(bt['dR'])})  "
              f"Cx={fmt_pct(bt['C'])} ({int(bt['nC'])}/{int(bt['dC'])})  "
              f"R-Cx={fmt_pp(bt['D'])} [{fmt_pp(bt['D_ci'][0])},{fmt_pp(bt['D_ci'][1])}]  shuf_p={shp:.4f}")
    # Compare exact prime line-end echo rate: P(c in prompt's own 4 line-ends) in R_23 vs C_x!
    for lab, s0_only in (("E2 Own 4 prime-ends echo (all cont)", False), ("E2 Own 4 prime-ends echo (stanza 0)", True)):
        nR, dR, nX, dX = [], [], [], []
        for k_idx, pm in enumerate(meta23):
            lr = [le for le in cx_led["R"] if le["k_idx"] == k_idx and (not s0_only or le["stanza_id"] == 0)]
            lx = [le for le in cx_led["C"] if le["k_idx"] == k_idx and (not s0_only or le["stanza_id"] == 0)]
            nR.append(sum(le["ch_id"] in pm["R_ends_ids"] for le in lr))
            dR.append(len(lr))
            nX.append(sum(le["ch_id"] in Cx_ends_by_idx[pm["idx"]] for le in lx))
            dX.append(len(lx))
        bt = boot_ratio_pair(nR, dR, nX, dX, PICKS23)
        print(f"  {lab:44s} R={fmt_pct(bt['R'])} ({int(bt['nR'])}/{int(bt['dR'])})  "
              f"Cx={fmt_pct(bt['C'])} ({int(bt['nC'])}/{int(bt['dC'])})  "
              f"R-Cx={fmt_pp(bt['D'])} [{fmt_pp(bt['D_ci'][0])},{fmt_pp(bt['D_ci'][1])}]")
    # Also check D15 exact (FULL, r18, dedup) for R_23 vs C_x
    e2_d15_nR, e2_d15_dR, e2_d15_nX, e2_d15_dX = [], [], [], []
    for pm in meta23:
        for cond, nl, dl in (("R", e2_d15_nR, e2_d15_dR), ("C", e2_d15_nX, e2_d15_dX)):
            hits = tot = 0
            for s_idx in range(len(PRIME_SEEDS)):
                seq = CX_DATA[cond][pm["idx"]][s_idx]
                les_f = extract_line_ends(seq, pm["L"], FULL_D15_IDS, TILDE, ROW_OF_ID)
                seen = set()
                for prev, curr in zip(les_f, les_f[1:]):
                    if not curr["is_subseq"] or prev["stanza_id"] != curr["stanza_id"]:
                        continue
                    a, b = prev["ch_id"], curr["ch_id"]
                    if a == b:
                        continue
                    key = (min(a, b), max(a, b))
                    if key not in seen:
                        seen.add(key)
                        tot += 1
                        hits += int(int(R18_OF_ID[a]) == int(R18_OF_ID[b]))
            nl.append(hits)
            dl.append(tot)
    bt_e2d15 = boot_ratio_pair(e2_d15_nR, e2_d15_dR, e2_d15_nX, e2_d15_dX, PICKS23)
    print(f"  {'E2 T1 under D15 exact (FULL,r18,dedup)':44s} R={fmt_pct(bt_e2d15['R'])} ({int(bt_e2d15['nR'])}/{int(bt_e2d15['dR'])})  "
          f"Cx={fmt_pct(bt_e2d15['C'])} ({int(bt_e2d15['nC'])}/{int(bt_e2d15['dC'])})  "
          f"R-Cx={fmt_pp(bt_e2d15['D'])} [{fmt_pp(bt_e2d15['D_ci'][0])},{fmt_pp(bt_e2d15['D_ci'][1])}]")

    # E3: Why did unprimed U have 8.45% under D48 metric? Check particles (的/了/我/...) in U!
    print("\nE3. Unprimed U baseline breakdown (explaining 8.45% D48 metric vs 6.16% D15 metric):")
    U_nopart = [p for p in U_dist_pairs if (p["a"] not in PARTICLE_IDS) and (p["b"] not in PARTICLE_IDS)]
    U_r97 = [p for p in U_dist_pairs if p["same_row"] and int(ROW_OF_ID[p["a"]]) == 97]
    U_d15_hits = U_d15_tot = 0
    for k_u in range(len(UNPRIMED_SEEDS)):
        les_f = extract_line_ends(ids_U[k_u].tolist(), 1, FULL_D15_IDS, TILDE, ROW_OF_ID)
        seen = set()
        for prev, curr in zip(les_f, les_f[1:]):
            if prev["stanza_id"] != curr["stanza_id"]:
                continue
            a, b = prev["ch_id"], curr["ch_id"]
            if a == b:
                continue
            key = (min(a, b), max(a, b))
            if key not in seen:
                seen.add(key)
                U_d15_tot += 1
                U_d15_hits += int(int(R18_OF_ID[a]) == int(R18_OF_ID[b]))
    print(f"  U (240 poems) D48 metric (all):            {sum(p['same_row'] for p in U_dist_pairs)}/{len(U_dist_pairs)} = {fmt_pct(U_pair_rate)} "
          f"(of which row 97 我/的/了/歌/... = {len(U_r97)}/{sum(p['same_row'] for p in U_dist_pairs)} = {100*len(U_r97)/sum(p['same_row'] for p in U_dist_pairs):.1f}%)")
    print(f"  U (240 poems) D48 metric (no particles):   {sum(p['same_row'] for p in U_nopart)}/{len(U_nopart)} = {fmt_pct(sum(p['same_row'] for p in U_nopart)/len(U_nopart))}")
    print(f"  U (240 poems) D15 exact (FULL,r18,dedup):  {U_d15_hits}/{U_d15_tot} = {fmt_pct(U_d15_hits/U_d15_tot)}")

    # E4: Causal pointer-OFF ablation on the exact same 24 (R, C) pairs with independent seeds
    print("\nE4. Pointer-OFF causal ablation on the 24 (R, C) pairs (independent seeds, copy branch switched off):")
    NOPTR_DATA = {"R": [[None] * len(PRIME_SEEDS) for _ in range(len(PRIMES))],
                  "C": [[None] * len(PRIME_SEEDS) for _ in range(len(PRIMES))]}
    for L_val in sorted({pm["L"] for pm in prime_meta}):
        jobs = []
        for cond in ("R", "C"):
            for pm in prime_meta:
                if pm["L"] != L_val:
                    continue
                txt = pm["R_txt"] if cond == "R" else pm["C_txt"]
                for s_idx in range(len(PRIME_SEEDS)):
                    jobs.append((cond, pm["idx"], s_idx, txt, 480000 + 100 * pm["idx"] + s_idx))
        ids_b = generate_batch_no_ptr(m, [j[3] for j in jobs], [j[4] for j in jobs], n=N_GEN, temp=TEMP)
        for k, (cond, p_idx, s_idx, _, _) in enumerate(jobs):
            NOPTR_DATA[cond][p_idx][s_idx] = ids_b[k].tolist()

    np_pbt, np_lbt, _, _ = summarize_ind(NOPTR_DATA, prime_meta, PICKS)
    for lab, pred in (
        ("E4 Pointer-OFF T1 all cont (a != b)", lambda p: not p["same_char"]),
        ("E4 Pointer-OFF T1 stanza 0 (a != b)", lambda p: (not p["same_char"]) and p["stanza_id"] == 0),
    ):
        bt, subR = np_pbt(pred)
        _, shm, _, shp = shuf_pair_null(subR)
        print(f"  {lab:44s} R={fmt_pct(bt['R'])} ({int(bt['nR'])}/{int(bt['dR'])})  "
              f"C={fmt_pct(bt['C'])} ({int(bt['nC'])}/{int(bt['dC'])})  "
              f"R-C={fmt_pp(bt['D'])} [{fmt_pp(bt['D_ci'][0])},{fmt_pp(bt['D_ci'][1])}]  shuf_p={shp:.4f}")
    for lab, pred, hit in (
        ("E4 Pointer-OFF T2 all cont (row == r*)", lambda le: True, lambda le: le["row"] == le["target"]),
        ("E4 Pointer-OFF T2 stanza 0 (row == r*)", lambda le: le["stanza_id"] == 0, lambda le: le["row"] == le["target"]),
        ("E4 Pointer-OFF prime R-ends echo (all)", lambda le: True, lambda le: le["in_R_ends"]),
        ("E4 Pointer-OFF prime R-ends echo (stanza 0)", lambda le: le["stanza_id"] == 0, lambda le: le["in_R_ends"]),
        ("E4 Pointer-OFF truly novel r* (all)", lambda le: True, lambda le: le["row"] == le["target"] and (not le["in_prompt"])),
    ):
        bt, _ = np_lbt(pred, hit)
        print(f"  {lab:44s} R={fmt_pct(bt['R'])} ({int(bt['nR'])}/{int(bt['dR'])})  "
              f"C={fmt_pct(bt['C'])} ({int(bt['nC'])}/{int(bt['dC'])})  "
              f"R-C={fmt_pp(bt['D'])} [{fmt_pp(bt['D_ci'][0])},{fmt_pp(bt['D_ci'][1])}]")

    # ==================================================================================
    hdr("END & INTEGRITY CHECK")
    # ==================================================================================
    sha1 = file_sha()
    if sha1 != EXPECTED_SHA:
        blocked(f"post-run weights sha256 changed: {sha1}")
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    print(f"post-run weights sha256 unchanged: {sha1 == EXPECTED_SHA} ({sha1[:12]}...{sha1[-5:]})")
    print(f"runtime: {time.time() - T_START:.2f} s, peak RSS: {rss_mb:.1f} MB")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(file=sys.stdout)
        sys.exit(1)
