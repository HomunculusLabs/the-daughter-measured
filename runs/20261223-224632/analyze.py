"""D01 — copy circuit vs stanza boundaries (tick 20261223-224632).

Preregistered in runs/20261223-224632/PREREG.md. Every number printed here is
the ground truth the brief quotes.
"""
import os
import sys
from collections import Counter

LANE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(LANE, "tools"))
from common import load, poem  # noqa: E402

import torch

N_POEMS = 24
SEEDS = list(range(1, N_POEMS + 1))
GEN_N = 80
TEMP = 0.85
PROMPT = "~"

m = load()
V = m.vocab
TILDE = m.id["~"]


def gen_instrumented(seed, n=GEN_N, temperature=TEMP, prompt=PROMPT):
    """Replicate Daughter.generate step-for-step, recording the total copy
    budget (pointer-softmax mass) at every generation step. The cache dict
    only records activations; it never alters the computation."""
    g = torch.Generator().manual_seed(seed)
    ids = m.encode(prompt)
    window = []
    for i in ids[:-1]:
        window = m._push(window, i)
    nxt = ids[-1]
    steps = []  # (sampled char id, total copy mass at this step)
    with torch.no_grad():
        for _ in range(n):
            window = m._push(window, nxt)
            cache = {}
            lp = m.forward(torch.tensor([window]), cache=cache)[0, -1]
            copy_mass = float(cache["copy"][0, -1].sum())
            lp[1] = -torch.inf  # never sample the unknown character
            nxt = int(torch.multinomial((lp / temperature).softmax(-1), 1,
                                        generator=g))
            steps.append((nxt, copy_mass))
    text = m.decode(ids + [c for c, _ in steps])
    return text, steps


# ---------- determinism check (preregistered; abort on mismatch) ----------
for s in (1, 2, 3):
    mine, _ = gen_instrumented(s)
    ref = poem(m, s, n=GEN_N, temperature=TEMP, prompt=PROMPT)
    if mine != ref:
        print(f"FATAL: instrumented generation diverges from common.poem at seed {s}")
        sys.exit(1)
print("determinism check: seeds 1-3 instrumented == common.poem -> OK")

# ---------- corpus + geometry ----------
rows = []          # dicts: p, cid, cm, pis, dte, is_term
poem_texts = []
for s in SEEDS:
    text, steps = gen_instrumented(s)
    poem_texts.append(text)
    full = m.encode(text)                 # full[0] = prompt '~', len 81
    assert len(full) == 1 + GEN_N
    tilde_pos = [j for j, c in enumerate(full) if c == TILDE]
    for p in range(1, len(full)):
        cid, cm = steps[p - 1]
        assert full[p] == cid
        prev_t = max(j for j in tilde_pos if j <= p - 1)   # prompt guarantees one
        pis = (p - 1) - prev_t
        is_term = cid == TILDE
        nxt_t = next((j for j in tilde_pos if j >= p), None)
        dte = None if (is_term or nxt_t is None) else nxt_t - p
        rows.append(dict(p=p, cid=cid, cm=cm, pis=pis, dte=dte, is_term=is_term))

n_steps = len(rows)
all_cm = [r["cm"] for r in rows]
term_cm = [r["cm"] for r in rows if r["is_term"]]
nonterm_cm = [r["cm"] for r in rows if not r["is_term"]]
internal_tildes = sum(r["is_term"] for r in rows)
mean = lambda v: sum(v) / len(v) if v else float("nan")

print()
print("=" * 64)
print("D01 — copy budget vs stanza position")
print("=" * 64)
print(f"poems: {N_POEMS} (seeds 1..{N_POEMS}), {GEN_N} chars each, "
      f"temp {TEMP}, prompt '~'")
print(f"generation steps analyzed: {n_steps}")
print(f"internal '~' stanza markers: {internal_tildes} "
      f"({internal_tildes / N_POEMS:.1f}/poem, prompt markers excluded)")

# stanza lengths (complete stanzas only; last stanza of each poem may be truncated)
stanza_lens = []
truncated = 0
for text in poem_texts:
    body = text[1:]  # drop prompt '~'
    parts = body.split("~")
    for i, part in enumerate(parts):
        if i < len(parts) - 1:
            if part:
                stanza_lens.append(len(part))
        else:
            if part:
                truncated += 1  # runs to the poem's end: no closing '~'
stanza_lens.sort()
print(f"complete stanzas: {len(stanza_lens)}; mean length "
      f"{mean(stanza_lens):.1f}, median "
      f"{stanza_lens[len(stanza_lens) // 2]}, max {max(stanza_lens)}; "
      f"truncated end-stanzas: {truncated}")

# ---------- overall + terminator split ----------
print()
print(f"overall mean copy budget: {mean(all_cm):.3f}  (evening-1 anchor: 0.35)")
print(f"on '~' terminator steps: mean {mean(term_cm):.3f}  (n={len(term_cm)})")
print(f"on non-'~' steps:        mean {mean(nonterm_cm):.3f}  (n={len(nonterm_cm)})")

# ---------- profile by pos_in_stanza ----------
print()
print("mean copy budget by pos_in_stanza (0 = first char after '~'):")
profile = []
for pis in range(16):
    v = [r["cm"] for r in rows if r["pis"] == pis]
    profile.append((pis, v))
v16 = [r["cm"] for r in rows if r["pis"] >= 16]
profile.append(("16+", v16))
for pis, v in profile:
    tag = f"pos {pis}" if isinstance(pis, int) else f"pos {pis}"
    if v:
        print(f"  {tag:>6s}: mean {mean(v):.3f}  n={len(v)}")
    else:
        print(f"  {tag:>6s}: n=0")

# ---------- profile by dist_to_end ----------
print()
print("mean copy budget by dist_to_end (chars until the closing '~'; "
      "non-'~' chars with a later '~' only):")
for lo, hi in [(1, 2), (3, 4), (5, 7), (8, 12), (13, 10**9)]:
    v = [r["cm"] for r in rows if r["dte"] is not None and lo <= r["dte"] <= hi]
    lab = f"{lo}-{hi}" if hi < 10**9 else f"{lo}+"
    if v:
        print(f"  dte {lab:>5s}: mean {mean(v):.3f}  n={len(v)}")
    else:
        print(f"  dte {lab:>5s}: n=0")
censored = sum(1 for r in rows if not r["is_term"] and r["dte"] is None)
print(f"  censored (non-'~' char, no later '~' in poem): {censored}")

# ---------- preregistered verdict ----------
print()
print("prediction check (rules from PREREG.md):")
corpus_mean = mean(all_cm)
m0 = [r["cm"] for r in rows if r["pis"] == 0]
m1 = [r["cm"] for r in rows if r["pis"] == 1]
mean0, mean1 = mean(m0), mean(m1)
print(f"  (a) mean pos0 {mean0:.3f} < corpus {corpus_mean:.3f} ? "
      f"{mean0 < corpus_mean} ; mean pos1 {mean1:.3f} < corpus "
      f"{corpus_mean:.3f} ? {mean1 < corpus_mean}")
elig = [(pis, mean(v)) for pis, v in profile
        if isinstance(pis, int) and 2 <= pis <= 15 and len(v) >= 30]
if elig:
    pis_max, cm_max = max(elig, key=lambda t: t[1])
    print(f"  (b) max over pos 2..15 (n>=30): {cm_max:.3f} at pos {pis_max}; "
          f"ratio to pos0 = {cm_max / mean0:.2f} (need >= 1.30)")
else:
    pis_max, cm_max = None, float("nan")
    print("  (b) no position 2..15 with n>=30")
flat = all(abs(mean(v) - corpus_mean) <= 0.10 * corpus_mean
           for pis, v in profile
           if len(v) >= 30)
print(f"  flat profile (all n>=30 buckets within +-10% of corpus mean)? {flat}")
a_ok = mean0 < corpus_mean and mean1 < corpus_mean
b_ok = (elig is not None and len(elig) > 0 and cm_max >= 1.3 * mean0
        and pis_max is not None and 2 <= pis_max <= 15)
if flat or not a_ok:
    verdict = "REFUTED (flat profile)" if flat else "REFUTED"
elif a_ok and b_ok:
    verdict = "SUPPORTED"
elif a_ok:
    verdict = "PARTIALLY SUPPORTED (collapse only, no mid-stanza peak)"
else:
    verdict = "REFUTED"
print(f"  verdict: {verdict}")

# ---------- sample stanzas for the brief's flavor ----------
print()
print("first poem (seed 1), for reference:")
print(poem_texts[0])
