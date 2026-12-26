"""Independent crosscheck for D44 (no shared code with analyze.py).

Uses ONLY stock Daughter.forward (with cache) and fresh weight-zeroed Daughter copies
to verify every headline number reported in output.txt and the D44 brief.
"""
import math
import sys
import torch

sys.path.insert(0, "lab-profile/cron/daughter-lane")
from tools.common import load  # noqa: E402
from daughter import Daughter, rms_norm  # noqa: E402

HEADS = [
    ("L0H0", "layers.0.heads.0"),
    ("L0H1", "layers.0.heads.1"),
    ("L1H0", "layers.1.heads.0"),
    ("L1H1", "layers.1.heads.1"),
]

A1 = [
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
A_ALL = A1 + [p + "。" for p in A1]
B_Y = ["我", "你", "月", "花", "春", "風", "今", "明", "知", "夜", "夢", "愛"]
C_T = [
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


def make_zeroed(m, head_names):
    W2 = {k: v.clone() for k, v in m.W.items()}
    for hn in head_names:
        W2[hn + ".o"].zero_()
    return Daughter(W2, {"config": m.c, "vocab": m.vocab})


def jsd(lp1, lp2):
    p, q = lp1.exp(), lp2.exp()
    mid = 0.5 * (p + q)
    lm = mid.clamp_min(1e-300).log()
    k1 = torch.where(p > 0, p * (lp1 - lm), torch.zeros_like(p)).sum()
    k2 = torch.where(q > 0, q * (lp2 - lm), torch.zeros_like(q)).sum()
    return float(0.5 * (k1 + k2))


@torch.no_grad()
def get_queries_from_stock(m, ids):
    """Independently compute layer-0 and layer-1 query tensors using stock weights & cache."""
    cache = {}
    m.forward(ids, cache=cache)
    x = m.embed[ids]
    h0 = rms_norm(x)
    qs = {}
    add0 = 0
    for i in range(2):
        n = f"layers.0.heads.{i}"
        qs[n] = h0 @ m.W[n + ".q"].T
        add0 = add0 + cache[n] @ (h0 @ m.W[n + ".v"].T) @ m.W[n + ".o"].T
    x = x + add0
    x = x + cache["layers.0.mlp"] @ m.W["layers.0.second"].T
    h1 = rms_norm(x)
    for i in range(2):
        n = f"layers.1.heads.{i}"
        qs[n] = h1 @ m.W[n + ".q"].T
    return qs, cache


@torch.no_grad()
def main():
    m = load(threads=1)
    id_t, id_p, id_n = m.id["~"], m.id["。"], m.id["\n"]

    # Generate 200 poems using STOCK Daughter.generate (unbatched, 100% stock!)
    #Wait: check speed — 200 poems x 80 steps unbatched? Let's time 10 first or run batched with stock m.forward!
    # Using stock m.forward directly (no forward_custom!) with batch=50:
    seqs = []
    for start in range(1, 201, 50):
        b_seeds = list(range(start, start + 50))
        gens = [torch.Generator().manual_seed(s) for s in b_seeds]
        seq = torch.full((50, 1), id_t, dtype=torch.long)
        for _ in range(80):
            lp = m.forward(seq)[:, -1, :]
            lp[:, 1] = -torch.inf
            pr = (lp / 0.85).softmax(-1)
            nxt = [int(torch.multinomial(pr[b], 1, generator=gens[b])) for b in range(50)]
            seq = torch.cat([seq, torch.tensor(nxt, dtype=torch.long).unsqueeze(1)], dim=1)
        seqs.append(seq)
    ids_200 = torch.cat(seqs, dim=0)  # [200, 81]

    # Verify against pure stock m.generate on 5 random-spread seeds
    for s in [1, 42, 100, 150, 200]:
        g_txt = m.generate("~", 80, temperature=0.85, seed=s)
        assert m.decode(ids_200[s - 1].tolist()) == g_txt, f"Mismatch on seed {s}"
    print("Crosscheck gen vs pure stock m.generate (seeds 1,42,100,150,200): 5/5 EXACT")

    # Stock forward + queries
    qs_200, cache_200 = get_queries_from_stock(m, ids_200)
    lp0 = m.forward(ids_200)[:, :80, :]
    p0 = lp0.exp()

    ids_in = ids_200[:, :80]
    ids_nx = ids_200[:, 1:81]
    m_after_p = ids_in == id_p
    m_tilde_site = ids_nx == id_t

    checks = []

    def check(label, got, expected, tol=1e-4):
        ok = abs(got - expected) <= tol
        checks.append((label, got, expected, ok))
        status = "OK" if ok else "DIFF"
        print(f"  [{status}] {label:38s}: got={got:+.6f}  ref={expected:+.6f}  diff={abs(got-expected):.2e}")

    print("\n1. Corpus counts & stock baselines:")
    check("n_after_period", float(m_after_p.sum()), 2846.0, 0.0)
    check("n_actual_tilde_sites", float(m_tilde_site.sum()), 754.0, 0.0)
    check("stock P(~|。) %", 100 * float(p0[:, :, id_t][m_after_p].mean()), 18.54, 0.01)
    check("stock P(\\n|。) %", 100 * float(p0[:, :, id_n][m_after_p].mean()), 8.97, 0.01)
    check("stock P(。|~sites) %", 100 * float(p0[:, :, id_p][m_tilde_site].mean()), 2.77, 0.01)

    print("\n2. Single-head & ALL4 knockdowns via fresh weight-zeroed stock Daughter:")
    ref_kd = {
        "L0H0": (+8.04, +2.75, -0.39),
        "L0H1": (+0.09, +1.20, -0.37),
        "L1H0": (+0.17, +0.60, -0.01),
        "L1H1": (+2.00, -1.37, -0.06),
        "ALL4": (+1.04, -1.54, -0.27),
    }
    models = {sh: make_zeroed(m, [hn]) for sh, hn in HEADS}
    models["ALL4"] = make_zeroed(m, [hn for _, hn in HEADS])
    for sh, mk in models.items():
        pk = mk.forward(ids_200)[:, :80, :].exp()
        d_tp = 100 * float((pk[:, :, id_t] - p0[:, :, id_t])[m_after_p].mean())
        d_np = 100 * float((pk[:, :, id_n] - p0[:, :, id_n])[m_after_p].mean())
        d_ps = 100 * float((pk[:, :, id_p] - p0[:, :, id_p])[m_tilde_site].mean())
        r1, r2, r3 = ref_kd[sh]
        check(f"-{sh} ΔP(~|。) pp", d_tp, r1, 0.01)
        check(f"-{sh} ΔP(\\n|。) pp", d_np, r2, 0.01)
        check(f"-{sh} ΔP(。|~sites) pp", d_ps, r3, 0.01)

    print("\n3. Family A S_attn_A and r_q_A:")
    rms_q = {hn: float(qs_200[hn][:, :80, :].pow(2).sum(-1).mean().sqrt()) for _, hn in HEADS}
    ref_t1 = {"L0H0": 6.43, "L0H1": 3.78, "L1H0": 7.03, "L1H1": 4.76}
    ref_t2 = {"L0H0": 0.5462, "L0H1": 0.5019, "L1H0": 0.8046, "L1H1": 1.1897}
    s_acc = {sh: [] for sh, _ in HEADS}
    q_acc = {sh: [] for sh, _ in HEADS}
    for pref in A_ALL:
        t_t = torch.tensor([m.encode(pref + "~")], dtype=torch.long)
        t_p = torch.tensor([m.encode(pref + "。")], dtype=torch.long)
        qt, ct = get_queries_from_stock(m, t_t)
        qp, cp = get_queries_from_stock(m, t_p)
        prev_ids = t_t[0, :-1]
        for sh, hn in HEADS:
            at = ct[hn][0, -1, :-1]
            ap = cp[hn][0, -1, :-1]
            l1 = sum(abs(float(ap[prev_ids == tid].sum()) - float(at[prev_ids == tid].sum())) for tid in (id_t, id_p, id_n))
            s_acc[sh].append(l1)
            q_acc[sh].append(float((qt[hn][0, -1] - qp[hn][0, -1]).norm()) / rms_q[hn])
    for sh, _ in HEADS:
        check(f"T1 S_attn_A {sh} pp", 100 * sum(s_acc[sh]) / 24, ref_t1[sh], 0.01)
        check(f"T2 r_q_A {sh}", sum(q_acc[sh]) / 24, ref_t2[sh], 0.0001)

    print("\n4. Family A/B/C JSDs & Family C closing brake:")
    for cname, mk in [("STOCK", m), ("-L0H0", models["L0H0"]), ("-L1H0", models["L1H0"]), ("-ALL4", models["ALL4"])]:
        ja = sum(jsd(mk.forward(torch.tensor([m.encode(p + "~")]))[0, -1],
                     mk.forward(torch.tensor([m.encode(p + "。")]))[0, -1]) for p in A_ALL) / 24
        jb = sum(jsd(mk.forward(torch.tensor([m.encode(p + "~" + y)]))[0, -1],
                     mk.forward(torch.tensor([m.encode(p + "。" + y)]))[0, -1])
                 for p, y in zip([x + "。" for x in A1], B_Y)) / 12
        ct_l, cp_l = [], []
        for hd, sp in C_T:
            ct_l.append(float(mk.forward(torch.tensor([m.encode(hd + "~" + sp + "。")]))[0, -1, id_t].exp()))
            cp_l.append(float(mk.forward(torch.tensor([m.encode(hd + "。" + sp + "。")]))[0, -1, id_t].exp()))
        gap_c = 100 * (sum(cp_l) - sum(ct_l)) / 12
        refs = {
            "STOCK": (0.1368, 0.0154, +10.77),
            "-L0H0": (0.1382, 0.0080, -15.65),
            "-L1H0": (0.1682, 0.0110, +14.50),
            "-ALL4": (0.1244, 0.0000, -9.94),
        }[cname]
        check(f"{cname} Family A JSD", ja, refs[0], 0.0001)
        check(f"{cname} Family B JSD", jb, refs[1], 0.0001)
        check(f"{cname} Family C gap pp", gap_c, refs[2], 0.01)

    n_ok = sum(1 for _, _, _, ok in checks if ok)
    print(f"\nCROSSCHECK SUMMARY: {n_ok}/{len(checks)} checks passed!")
    assert n_ok == len(checks), "Crosscheck found a discrepancy!"


if __name__ == "__main__":
    main()
