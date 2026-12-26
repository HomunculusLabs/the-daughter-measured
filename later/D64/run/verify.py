"""Verify D64 deliverables, hashes, arithmetic, index_line.txt, poem.txt, and live spot generation.

Exits 0 and prints ALL PASS iff every check succeeds.
Run: nice -n 15 taskset -c 8-15 ~/Projects/daughter-eim1/.venv/bin/python -B verify.py | tee verify.txt
"""
import hashlib
import os
import re
import sys

sys.dont_write_bytecode = True

RUN_DIR = os.path.dirname(os.path.abspath(__file__))
LANE_DIR = os.path.dirname(os.path.dirname(RUN_DIR))
sys.path.insert(0, LANE_DIR)
sys.path.insert(0, RUN_DIR)

import torch  # noqa: E402
from tools.common import WDIR, load  # noqa: E402
import analyze as d64  # noqa: E402

torch.set_num_threads(1)
torch.set_grad_enabled(False)

EXPECTED_WEIGHTS_SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
EXPECTED_PREREG_SHA = "88868b133c8319cf2ca86c29a4a7ec1b01027337b1298230a635f395270b88fb"

failures = 0


def check(label, condition):
    global failures
    if not condition:
        failures += 1
    print(("PASS  " if condition else "FAIL  ") + label)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    # 1. Deliverables exist and are non-empty
    for fname in ("PREREG.md", "analyze.py", "output.txt", "index_line.txt", "poem.txt"):
        fpath = os.path.join(RUN_DIR, fname)
        check(f"file {fname} exists & non-empty", os.path.isfile(fpath) and os.path.getsize(fpath) > 0)

    prereg_txt = open(os.path.join(RUN_DIR, "PREREG.md"), encoding="utf8").read()
    out_txt = open(os.path.join(RUN_DIR, "output.txt"), encoding="utf8").read()
    idx_txt = open(os.path.join(RUN_DIR, "index_line.txt"), encoding="utf8").read().strip()
    poem_txt = open(os.path.join(RUN_DIR, "poem.txt"), encoding="utf8").read()

    # 2. Weights and PREREG sha256 immutability
    w_sha = sha256_file(os.path.join(WDIR, "model.safetensors"))
    p_sha = sha256_file(os.path.join(RUN_DIR, "PREREG.md"))
    check("weights sha256 matches expected", w_sha == EXPECTED_WEIGHTS_SHA)
    check("output.txt records pre-run weights sha256 OK", f"Gate 1: pre-run weights sha256 = {EXPECTED_WEIGHTS_SHA} OK" in out_txt)
    check("output.txt records post-run weights sha256 unchanged", f"post-run weights sha256 unchanged: True ({EXPECTED_WEIGHTS_SHA})" in out_txt)
    check("PREREG.md sha256 matches frozen digest", p_sha == EXPECTED_PREREG_SHA)
    check("output.txt records frozen PREREG.md sha256", f"PREREG.md sha256: {EXPECTED_PREREG_SHA}" in out_txt)
    check("output.txt records post-run PREREG.md unchanged", f"post-run PREREG.md sha256 unchanged: True ({EXPECTED_PREREG_SHA})" in out_txt)
    check("zero PREREG deviations recorded", "## Deviations\n- None." in prereg_txt and "deviations: None" in out_txt)

    # 3. All 5 gates passed
    check("Gate 2 sound-sheet inversion OK", "Gate 2: direct sound-sheet inversion from W['descriptors'][96:128]: max_recon_err=5.59e-08 (< 1e-6) OK" in out_txt)
    check("Gate 3 all 24 prime pairs OK", "Gate 3: all 24 matched prime pairs passed all 6 static constraints OK" in out_txt)
    check("Gate 4 18/18 spot checks OK", "Gate 4: independent BatchedDaughterSampler equals stock Daughter.generate verbatim on 18/18 spot checks OK" in out_txt)
    check("Gate 5 1910 sequences 0 unk OK", "Gate 5: corpus integrity OK — 1910 total sequences generated, 0 unknown tokens" in out_txt)

    # 4. Parse and independently verify headline Phase 1, Phase 2, Phase 2b, Phase 2c arithmetic & verdict
    m_p1 = re.search(
        r"Phase 1 T1 all subsequent pairs \(a != b\) \[HEADLINE ANCHOR\]:\n"
        r"\s+R:\s+(\d+)/(\d+) = ([\d.]+)% \[95% ([\d.]+)%, ([\d.]+)%\]\s+shuf_null=[\d.]+% \(95th [\d.]+%, p=([\d.]+)\)\n"
        r"\s+C:\s+(\d+)/(\d+) = ([\d.]+)% \[95% ([\d.]+)%, ([\d.]+)%\]\s+shuf_null=[\d.]+% \(95th [\d.]+%, p=([\d.]+)\)\n"
        r"\s+R - C:\s+([-+][\d.]+) pp \[95% ([-+][\d.]+) pp, ([-+][\d.]+) pp\]\s+R - U\(([\d.]+)%\): ([-+][\d.]+) pp",
        out_txt,
    )
    check("parsed Phase 1 T1 block from output.txt", m_p1 is not None)
    if m_p1:
        nR, dR, pctR, _, _, pR, nC, dC, pctC, _, _, _, diff_pp, ci_lo, ci_hi, u_pct, ru_pp = m_p1.groups()
        r1 = int(nR) / int(dR)
        c1 = int(nC) / int(dC)
        d1 = r1 - c1
        check("Phase 1 T1 R exact fraction (175/2729 = 6.41%)", (int(nR), int(dR)) == (175, 2729) and f"{100*r1:.2f}" == pctR == "6.41")
        check("Phase 1 T1 C exact fraction (127/2682 = 4.74%)", (int(nC), int(dC)) == (127, 2682) and f"{100*c1:.2f}" == pctC == "4.74")
        check("Phase 1 T1 R-C exact (+1.68 pp, CI > 0)", f"{100*d1:+.2f}" == diff_pp == "+1.68" and float(ci_lo) > 0)
        check("Phase 1 T1 fails D48 bar (R < 8.5%, p > 0.01, R-U < +2.0)", r1 < 0.085 and float(pR) > 0.01 and float(ru_pp) < 2.0)

    m_p2 = re.search(
        r"Phase 2 T1 all subsequent pairs \(a != b\) \[HEADLINE E1 COLLAPSE\]:\n"
        r"\s+R:\s+(\d+)/(\d+) = ([\d.]+)% \[95% ([\d.]+)%, ([\d.]+)%\]\s+shuf_null=[\d.]+% \(95th [\d.]+%, p=([\d.]+)\)\n"
        r"\s+C:\s+(\d+)/(\d+) = ([\d.]+)% \[95% ([\d.]+)%, ([\d.]+)%\]\s+shuf_null=[\d.]+% \(95th [\d.]+%, p=([\d.]+)\)\n"
        r"\s+R - C:\s+([-+][\d.]+) pp \[95% ([-+][\d.]+) pp, ([-+][\d.]+) pp\]",
        out_txt,
    )
    check("parsed Phase 2 E1 block from output.txt", m_p2 is not None)
    if m_p2 and m_p1:
        nR2, dR2, pctR2, _, _, pR2, nC2, dC2, pctC2, _, _, _, diff2_pp, ci2_lo, ci2_hi = m_p2.groups()
        r2 = int(nR2) / int(dR2)
        c2 = int(nC2) / int(dC2)
        d2 = r2 - c2
        drop = d1 - d2
        check("Phase 2 E1 R exact fraction (177/2684 = 6.59%)", (int(nR2), int(dR2)) == (177, 2684) and f"{100*r2:.2f}" == pctR2 == "6.59")
        check("Phase 2 E1 C exact fraction (179/2728 = 6.56%)", (int(nC2), int(dC2)) == (179, 2728) and f"{100*c2:.2f}" == pctC2 == "6.56")
        check("Phase 2 E1 R-C collapse (+0.03 pp, |D|<=0.50, CI straddles 0)", f"{100*d2:+.2f}" == diff2_pp == "+0.03" and abs(d2) <= 0.005 and float(ci2_lo) < 0 < float(ci2_hi))
        check("Phase 2 collapse drop >= +1.00 pp (+1.64 pp)", drop >= 0.01 and f"{100*drop:+.2f}" == "+1.64")
        check("Phase 2 E1 null holds (R < 8.5%, p > 0.01)", r2 < 0.085 and float(pR2) > 0.01)

    m_p2b = re.search(
        r"Phase 2b T1 all subsequent pairs \(a != b\):\n"
        r"\s+R:\s+(\d+)/(\d+) = ([\d.]+)%.*p=([\d.]+)\)\n"
        r"\s+C:\s+(\d+)/(\d+) = ([\d.]+)%.*\n"
        r"\s+R - C:\s+([-+][\d.]+) pp \[95% ([-+][\d.]+) pp, ([-+][\d.]+) pp\]",
        out_txt,
    )
    check("parsed Phase 2b fresh-seed block from output.txt", m_p2b is not None)
    if m_p2b:
        nRb, dRb, pctRb, pRb, nCb, dCb, pctCb, diffb, cib_lo, cib_hi = m_p2b.groups()
        rb, cb = int(nRb) / int(dRb), int(nCb) / int(dCb)
        check("Phase 2b fresh-seed arithmetic & null CI straddles 0",
              f"{100*rb:.2f}" == pctRb and f"{100*cb:.2f}" == pctCb and f"{100*(rb-cb):+.2f}" == diffb
              and float(cib_lo) < 0 < float(cib_hi) and float(pRb) > 0.01)

    m_p2c = re.search(
        r"Phase 2c T1 all subsequent pairs \(a != b\): R_23 vs C_x:\n"
        r"\s+R:\s+(\d+)/(\d+) = ([\d.]+)%.*\n"
        r"\s+Cx:\s+(\d+)/(\d+) = ([\d.]+)%.*\n"
        r"\s+R - Cx:\s+([-+][\d.]+) pp \[95% ([-+][\d.]+) pp, ([-+][\d.]+) pp\]",
        out_txt,
    )
    check("parsed Phase 2c Cx block from output.txt", m_p2c is not None)
    if m_p2c:
        nRc, dRc, pctRc, nCc, dCc, pctCc, diffc, cic_lo, cic_hi = m_p2c.groups()
        rc, cc = int(nRc) / int(dRc), int(nCc) / int(dCc)
        check("Phase 2c Cx arithmetic & null CI straddles 0",
              f"{100*rc:.2f}" == pctRc and f"{100*cc:.2f}" == pctCc and f"{100*(rc-cc):+.2f}" == diffc
              and float(cic_lo) < 0 < float(cic_hi))

    check("verdict line is REPLICATED", ">>> VERDICT: REPLICATED <<<" in out_txt)

    # 5. Every number token in index_line.txt appears in output.txt
    idx_clean = idx_txt
    for pat in (
        r"2026-12-25",
        r"20261225-xmas-D64",
        r"\bD\d+\b",
        r"\bE1\b",
        r"gemini-4-neon",
        EXPECTED_PREREG_SHA,
        r"4801\.\.4810",
        r"Phase [12]",
    ):
        idx_clean = re.sub(pat, " ", idx_clean)
    num_tokens = sorted(set(re.findall(r"(?<![\w.,])[-+]?\d+(?:\.\d+)?%?", idx_clean)))
    for tok in num_tokens:
        bare = tok.lstrip("+") if tok.startswith("+") else tok
        pat_out = r"(?<![\d.,])" + (r"[-+]?" if bare[0] not in "+-" else "") + re.escape(bare) + r"(?![\d%]|\.\d)"
        check(f"index_line number {tok} in output.txt", re.search(pat_out, out_txt) is not None)
    print(f"      {len(num_tokens)} distinct index_line number tokens checked")
    check("index_line contains PREREG sha256", EXPECTED_PREREG_SHA in idx_txt)
    check("index_line contains REPLICATED", "REPLICATED" in idx_txt)

    # 6. Ritual poem.txt matches stock Daughter.generate("~", 80, temperature=0.85, seed=20261225)
    model = load(threads=1)
    expected_poem = model.generate("~", 80, temperature=0.85, seed=20261225) + "\n"
    check("poem.txt matches stock Daughter seed 20261225 verbatim", poem_txt == expected_poem)

    # 7. Independent live spot re-verification of BatchedDaughterSampler vs stock Daughter.generate
    sampler = d64.BatchedDaughterSampler(model)
    live_spots = [
        ("100-a R seed 4801", d64.PRIME_PAIRS[0][3], 4801),
        ("100-a C seed 4801", d64.PRIME_PAIRS[0][4], 4801),
        ("103-a R seed 480300", d64.PRIME_PAIRS[3][3], 480300),
        ("114-c C seed 482309", d64.PRIME_PAIRS[23][4], 482309),
    ]
    for label, prompt, seed in live_spots:
        stock_txt = model.generate(prompt, 80, temperature=0.85, seed=seed)
        batch_ids = sampler.sample_batch([prompt], [seed], n_gen=80, temperature=0.85)[0].tolist()
        check(f"live spot match: {label}", model.decode(batch_ids) == stock_txt)

    # 8. No __pycache__ or .pyc files in RUN_DIR
    pyc_files = []
    for root, dirs, files in os.walk(RUN_DIR):
        if "__pycache__" in dirs:
            pyc_files.append(os.path.join(root, "__pycache__"))
        for fn in files:
            if fn.endswith(".pyc"):
                pyc_files.append(os.path.join(root, fn))
    check("no bytecode/__pycache__ in run dir", len(pyc_files) == 0)

    print("ALL PASS" if failures == 0 else f"{failures} FAILED")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
