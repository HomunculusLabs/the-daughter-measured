"""D29 — Lares Lab's descriptor table against ours (run 20261224-wave4-D29).

Rules in PREREG.md next to this file. Every number the brief quotes is printed here.
Input: raw/ (their published files), blind-matches.tsv and rubric.tsv (my judgements), D15's sheet and
themes, D15's 2,000 poems, three pronunciation sources that are already on this machine.
"""
import hashlib
import json
import os
import random
import re
import resource
import struct
import subprocess
import sys
import time
from collections import Counter
from itertools import permutations
from math import comb, log

sys.dont_write_bytecode = True
RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN))
D15 = os.path.join(LANE, "runs", "20261224-wave2-D15")
D13RAW = os.path.join(LANE, "runs", "20261224-wave2-D13", "raw")
D18 = os.path.join(LANE, "runs", "20261224-wave3-D18")
sys.path[:0] = [LANE, RUN, D15]
from tools.common import WDIR  # noqa: E402
from blind import D13, RAW, lares, order, stdlogits  # noqa: E402
import readings  # noqa: E402
import sounds  # noqa: E402

import torch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

torch.set_num_threads(1)
T0 = time.time()
SEED = 20261224
SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
WFILE = os.path.join(WDIR, "model.safetensors")
SIGNS = "~＊。，？！\n "
WORD = {"A": "AGREE", "P": "PARTLY", "D": "DISAGREE"}


def show(s):
    return "".join({"\n": "⏎", " ": "␣"}.get(c, c) for c in s)


def hdr(s):
    print("\n" + "=" * 96 + f"\n{s}\n" + "=" * 96)


def sha_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def auc(score, member):
    """chance that a random member scores higher than a random non-member; ties count half"""
    items = sorted((score[c], c in member) for c in score)
    n1 = sum(m for _, m in items)
    n0 = len(items) - n1
    s, i = 0.0, 0
    while i < len(items):
        j = i
        while j < len(items) and items[j][0] == items[i][0]:
            j += 1
        s += (i + j + 1) / 2 * sum(m for _, m in items[i:j])
        i = j
    return (s - n1 * (n1 + 1) / 2) / (n1 * n0)


def hyper_tail(k, n, K, N):
    """P(at least k marked among n drawn from N of which K are marked)"""
    return sum(comb(K, i) * comb(N - K, n - i) for i in range(k, min(n, K) + 1)) / comb(N, n)


# ==================================================================================================
hdr("GATES")
# ==================================================================================================
sha0 = sha_file(WFILE)
print(f"weights sha256 {sha0} {'as recorded' if sha0 == SHA else 'MISMATCH'}")
VOC = json.load(open(os.path.join(WDIR, "config.json"), encoding="utf8"))["vocab"]
ID = {c: i for i, c in enumerate(VOC)}
D = load_file(WFILE)["descriptors"].double()
ON = [frozenset(VOC[i] for i in range(384) if float(D[r, i]) > 0.3) for r in range(96)]
HAN = [c for c in VOC if c not in SIGNS]
SHEET, TAGS, COUNT = {}, {}, {}
for ln in open(os.path.join(D15, "sheet.tsv"), encoding="utf8"):
    if ln.startswith("#"):
        continue
    c, n, tags, snd = ln.rstrip("\n").split("\t")
    c = {"⏎": "\n", "␣": " "}.get(c, c)
    COUNT[c] = int(n) - 1                       # D17: the sheet is one too high per character
    TAGS[c] = {int(t) for t in tags.split(",") if t}
    SHEET[c] = {int(p.split(":")[0]): float(p.split(":")[1]) for p in snd.split()}
same = sum(ON[r] == {c for c in VOC if r in TAGS[c]} for r in range(96))
L, L2 = lares(), lares("vgel-DESCRIPTORS.md")
S, S_OLD = stdlogits(), stdlogits(D13)
raw_fc, end, size = readings.fcitx_raw()
gate = [sha0 == SHA, same == 96, end == size]
print(f"marks read from the raw weights equal D15's sheet.tsv in {same} of 96 rows; marks in all {sum(map(len, ON)):,}")
print(f"their README and their DESCRIPTORS.md hold the same table: {L == L2}; rows {len(L)}")
print(f"stdlogits: {len(S)} labels today, the same as in D13's copy: {S == S_OLD}")
print(f"py_table.mb parsed {end:,} of {size:,} bytes, {len(raw_fc):,} characters")
if not all(gate):
    print("BLOCKED")
    sys.exit(1)
themes = {}
for ln in open(os.path.join(D15, "themes.tsv"), encoding="utf8"):
    if ln.strip() and not ln.startswith("#"):
        themes[int(ln.split("\t")[0])] = ln.rstrip("\n").split("\t")[1]

# ==================================================================================================
hdr("G — do they read the same numbers? (no weights downloaded)")
# ==================================================================================================
blob = open(WFILE, "rb").read()
hl = struct.unpack("<Q", blob[:8])[0]
head = json.loads(blob[8:8 + hl])
meta = json.load(open(os.path.join(RAW, "vgel-daughter-meta.json"), encoding="utf8"))
h, tot = hashlib.sha256(), 0
for name, shape in meta["weights"]:
    assert head[name]["shape"] == shape and head[name]["dtype"] == "F32", name
    a, b = head[name]["data_offsets"]
    h.update(blob[8 + hl + a:8 + hl + b])
    tot += b - a
lfs = {f["path"]: (f.get("lfs") or {}).get("oid") for f in json.load(open(os.path.join(RAW, "vgel-tree.json")))}
print(f"our 31 tensors laid out in their order ({len(meta['weights'])} tensors, {tot:,} bytes): sha256 {h.hexdigest()}")
print(f"the Hub's sha256 for their daughter-packed.f32:                    {lfs['daughter-packed.f32']}")
SAME = h.hexdigest() == lfs["daughter-packed.f32"]
print(f"the same numbers: {SAME}; same vocabulary in the same order: {meta['page'] == ''.join(VOC)}")
del blob

# ==================================================================================================
hdr("A — the same characters? (rows 0-95)")
# ==================================================================================================
back = {"␠": " ", "⏎": "\n"}
okA = okN = okO = 0
small = sum(1 for r in range(96) for i in range(384) if 0 < float(D[r, i]) <= 0.3)
for r in range(96):
    theirs = [back.get(c, c) for c in L[r]["chars"]]
    vals = [float(D[r, ID[c]]) for c in theirs]
    a = set(theirs) == ON[r] and len(theirs) == len(set(theirs))
    okA += a
    okN += L[r]["n"] == len(ON[r])
    okO += all(x >= y - 1e-6 for x, y in zip(vals, vals[1:]))
    if not a:
        print(f"  row {r}: only theirs {show(set(theirs) - ON[r])}; only ours {show(ON[r] - set(theirs))}")
print(f"the same set of characters in {okA} of 96 rows; their count column right in {okN} of 96; their order "
      f"runs from strongest to weakest in {okO} of 96")
print(f"values between 0 and our cut of 0.3: {small}, so 'positive' (theirs) and 'above 0.3' (ours) are the same rule")
A_PASS = okA >= 95
print(f"A: {'PASS' if A_PASS else 'FAIL'}")

# ==================================================================================================
hdr("B1 — the blind test (labels only, shuffled, matched to D15's table before the reveal)")
# ==================================================================================================
mine = {}
for ln in open(os.path.join(RUN, "blind-matches.tsv"), encoding="utf8"):
    if ln[0] in "VS":
        k, a, b = (ln.rstrip("\n").split("\t") + [""])[:3]
        mine[k] = (int(a), int(b) if b else None)
print(f"blind-matches.tsv sha256 {sha_file(os.path.join(RUN, 'blind-matches.tsv'))[:16]}...")
HIT, B1 = {}, {}
for tag, salt, seen, lab, who in (("V", 1, {48, 57, 58, 59, 60, 61, 94}, {r: L[r]["label"] for r in range(96)}, "Lares Lab"),
                                  ("S", 2, {48, 83, 84}, dict(enumerate(S[:96])), "stdlogits")):
    od = order(salt)
    hit = {od[int(k[1:])]: v[0] == od[int(k[1:])] for k, v in mine.items() if k[0] == tag}
    top2 = {od[int(k[1:])]: od[int(k[1:])] in v for k, v in mine.items() if k[0] == tag}
    HIT[tag] = hit
    new = [r for r in range(96) if r not in seen]
    B1[tag] = sum(hit[r] for r in new) / len(new)
    print(f"{who}: right row on the first choice for {sum(hit[r] for r in new)} of {len(new)} unseen labels "
          f"({100 * B1[tag]:.1f}%), with the second choice {sum(top2[r] for r in new)}; all 96 labels: {sum(hit.values())}")
    for k, v in sorted(mine.items()):
        if k[0] == tag and v[0] != od[int(k[1:])]:
            r = od[int(k[1:])]
            print(f"  miss: row {r} \"{lab[r]}\" -> I chose row {v[0]} ({themes[v[0]]}), second "
                  f"{v[1]}; ours for row {r}: {themes[r]}")
print(f"by guessing, one label in {96} would land on its row")

# ==================================================================================================
hdr("B2 — verdicts by eye (rubric.tsv)")
# ==================================================================================================
RUB = {}
for ln in open(os.path.join(RUN, "rubric.tsv"), encoding="utf8"):
    if ln.startswith("#") or not ln.strip():
        continue
    f = ln.rstrip("\n").split("\t")
    assert len(f) == 9, f
    RUB[int(f[0])] = dict(v=dict(zip(("OL", "OS", "LS"), f[1:4])), m=dict(zip(("OL", "OS", "LS"), f[4:7])),
                          b={"ours-LL": "OL", "ours-S": "OS", "LL-S": "LS"}, flag=f[7], why=f[8])
assert sorted(RUB) == list(range(96))
PAIR = {"OL": "ours and Lares Lab", "OS": "ours and stdlogits", "LS": "Lares Lab and stdlogits"}
NAME = {"OL": "ours-LL", "OS": "ours-S", "LS": "LL-S"}
TALLY = {}
for p in PAIR:
    c = Counter(RUB[r]["v"][p] for r in range(96))
    TALLY[p] = c
    flagged = [r for r in range(96) if NAME[p] in RUB[r]["flag"].split(",")]
    worst = c["A"] - sum(RUB[r]["v"][p] == "A" for r in flagged)
    print(f"{PAIR[p]}: AGREE {c['A']}, PARTLY {c['P']}, DISAGREE {c['D']} of 96; borderline rows {len(flagged)} "
          f"({' '.join(map(str, flagged))}); AGREE if every one of them went the other way: {worst}")
    for r in range(96):
        m = RUB[r]["m"][p]
        v = RUB[r]["v"][p]
        if m != "-":
            assert set(m) <= ON[r] and len(set(m)) == len(m), (r, p, m)
            sh = len(m) / len(ON[r])
            if v == "A":
                assert sh <= 1 / 3 + 1e-9 or r in flagged, (r, p, sh)
            elif v == "P":
                assert sh > 1 / 3 or r in flagged, (r, p, sh)
        if v != "A":
            t = f"{len(m)} of {len(ON[r])} fit only one label ({m})" if m != "-" else "judged by use, see the tests below"
            print(f"  row {r} {WORD[v]}: {t}. {RUB[r]['why']}")
odd = [r for r in range(96) if not HIT["V"][r] and RUB[r]["v"]["OL"] == "A"]
print(f"rows that failed the blind test and still got AGREE (ours and Lares Lab): {odd if odd else 'none'}")
print(f"rows that passed the blind test and did not get AGREE: "
      f"{[r for r in range(96) if HIT['V'][r] and RUB[r]['v']['OL'] != 'A']}")
B_PASS = [B1["V"] >= 0.80, TALLY["OL"]["A"] >= 80]
print(f"B: blind {'PASS' if B_PASS[0] else 'FAIL'} (bar 80%), by eye {'PASS' if B_PASS[1] else 'FAIL'} (bar 80 of 96)")

# ==================================================================================================
hdr("C — the sound rows (96-127)")
# ==================================================================================================
PY = sounds.load_table()
assert list(PY) == HAN
OUR_S = {96: "-a", 97: "-e, -uo", 98: "-ie, -üe", 99: "-i", 100: "-i after z c s zh ch sh r", 101: "-ü", 102: "-u",
         103: "-ai", 104: "-ei, -ui", 105: "-an, -uan", 106: "-ian, -üan", 107: "-en, -un", 108: "-in, -ün",
         109: "-ang", 110: "-eng", 111: "-ing", 112: "-ong", 113: "-ao", 114: "-ou, -iu",
         115: "lips (+), back of the mouth (-)", 116: "starts with a full closure", 117: "hissing",
         118: "tongue curled back", 119: "nasal, or l and r", 120: "puff of air", 121: "i or ü in the final",
         122: "rounded lips, u or ü", 123: "tones 1 and 2", 124: "tones 1 and 4", 125: "tones 1 and 3",
         126: "toneless words", 127: "signs without a sound"}
MAIN = {96: "a ia ua", 97: "e uo", 98: "ie üe", 99: "i", 100: "ï", 101: "ü", 102: "u", 103: "ai uai", 104: "ei uei",
        105: "an uan", 106: "ian", 107: "en uen", 108: "in", 109: "ang iang uang", 110: "eng", 111: "ing",
        112: "ong iong", 113: "ao iao", 114: "ou iou"}          # what the outsiders' labels name on 96-114
IMED = "ia ie iao iou ian iang iong in ing"
UMED = "ua uo uai uei uan uen uang"
INIT = {"LL": {115: "b p m f", 116: "d z zh j", 117: "z c s zh ch sh j q x", 118: "zh ch sh", 119: "m n l r", 120: "t k c ch q"},
        "S": {115: "b p m f", 116: "d t n l z c s g k h", 117: "z c s zh ch sh j q x", 118: "zh ch sh r", 119: "m n l r",
              120: "p t k c ch q"}}
FINS = {"LL": {121: IMED, 122: UMED}, "S": {121: IMED + " üe üan ün", 122: UMED}}
TONE = {"LL": {123: (1, 2), 124: (1, 4), 125: (1, 3)}, "S": {123: (1, 2), 124: (4,), 125: (1, 3)}}
STONE = {}
for c in HAN:
    k = tuple(int(SHEET[c].get(r, 0) != 0) for r in (123, 124, 125))
    STONE[c] = {(1, 1, 1): 1, (1, 0, 0): 2, (0, 0, 1): 3, (0, 1, 0): 4, (0, 0, 0): 5}[k]


def row_set(r):
    """characters that really have weight on the row, from D15's recovered sheet (96-114: full weight)"""
    if r <= 114:
        return {c for c in HAN if SHEET[c].get(r) == 1.0}
    return {c for c in VOC if SHEET[c].get(r, 0) != 0}


def label_set(who, r):
    if r <= 114:
        return {c for c in HAN if PY[c]["fin"] in MAIN[r].split()}
    if r <= 120:
        return {c for c in HAN if PY[c]["ini"] in INIT[who][r].split()}
    if r <= 122:
        return {c for c in HAN if PY[c]["fin"] in FINS[who][r].split()}
    if r <= 125:
        return {c for c in HAN if STONE[c] in TONE[who][r]}
    return {c for c in HAN if STONE[c] == 5} if r == 126 else set(SIGNS)


SV = {"LL": {}, "S": {}}
print("row  on   left out by the label: Lares Lab     stdlogits        named but off: Lares Lab, stdlogits")
for r in range(96, 128):
    O = row_set(r)
    line = f"{r}  {len(O):3d}  "
    wrong = []
    for who in ("LL", "S"):
        lab = label_set(who, r)
        out, bad = O - lab, lab - O
        sh = len(out) / len(O)
        v = "D" if r == 116 else "P" if sh > 1 / 3 else "A"
        SV[who][r] = v
        line += f"{len(out):3d} ({100 * sh:4.1f}%) {WORD[v]:9s}  "
        wrong.append(f"{len(bad)}" + (f" ({'/'.join(sorted({PY[c]['ini'] for c in bad}))})" if bad and 115 <= r <= 120 else ""))
    print(line + "  " + ", ".join(wrong))
neg = [c for c in HAN if SHEET[c].get(115, 0) < 0]
print(f"row 115: {sum(SHEET[c].get(115, 0) > 0 for c in HAN)} characters with positive weight, {len(neg)} with negative weight "
      f"({' '.join(sorted({PY[c]['ini'] for c in neg}))}); neither outside label mentions the negative side")
strict = {}
for who, extra in (("LL", ""), ("S", "üe üan")):
    med = set("ia ie iao iou ian iang iong".split()) | set(extra.split())
    O = row_set(121)
    strict[who] = sum(PY[c]["fin"] not in med for c in O) / len(O)
print(f"row 121 if in, ing and ün are not counted as having a medial: Lares Lab leaves out {100 * strict['LL']:.1f}%, "
      f"stdlogits {100 * strict['S']:.1f}%")
O = row_set(122)
print(f"row 122: a plain u or ong would have to count as 'medial u' to bring the share down: then "
      f"{100 * sum(PY[c]['fin'] in ('ü', 'üe', 'üan', 'ün') for c in O) / len(O):.1f}% are left out")
near = {96: "ang", 98: "ian", 101: "i", 102: "ü ou", 105: "ian", 106: "an", 107: "in", 108: "ing", 110: "ing ong",
        111: "eng", 112: "eng", 114: "ao"}
good = n_near = 0
for r, fs in near.items():
    for f in fs.split():
        w = {SHEET[c].get(r, 0) for c in HAN if PY[c]["fin"] == f}
        n_near += 1
        good += len(w) == 1 and 0 < min(w) < 1
print(f"stdlogits also names {n_near} near rhymes on 96-114 (row 96 '-a / -ang'); {good} of them have the smaller weight the "
      f"sheet gives them. Lares Lab names only the main rhyme")
cC = Counter(SV["LL"].values())
cS = Counter(SV["S"].values())
print(f"Lares Lab: AGREE {cC['A']}, PARTLY {cC['P']}, DISAGREE {cC['D']} of 32; stdlogits: AGREE {cS['A']}, PARTLY {cS['P']}, "
      f"DISAGREE {cS['D']}")
print("\ntheir top-12 lists")
bad, ties, exact = [], [], []
for r in range(96, 128):
    v, ix = torch.sort(D[r], descending=True, stable=True)
    lst = [back.get(c, c) for c in L[r]["chars"]]
    assert len(set(lst)) == 12
    if min(float(D[r, ID[c]]) for c in lst) < float(v[11]) - 1e-6:
        bad.append(r)
    if float(v[11] - v[12]) < 1e-6:
        ties.append(r)
        exact.append(float(v[11] - v[12]))
print(f"lists that are a valid top 12: {32 - len(bad)} of 32" + (f"; not valid: {bad}" if bad else ""))
print(f"rows where places 12 and 13 tie (within 1e-6): {ties}, differences " + " ".join(f"{x:.1e}" for x in exact)
      + "; their card lists 101, 111, 117, 118")
for r in ties:
    v = torch.sort(D[r], descending=True).values[11]
    print(f"  row {r}: tied at the cutoff {show([VOC[i] for i in range(384) if abs(float(D[r, i] - v)) < 1e-6])}; theirs ends in {L[r]['chars'][-2:]}")
C_PASS = cC["A"] >= 30
print("the 12 characters shown on the card against the whole row: " + "; ".join(
    f"row {r} label fits {len(set(L[r]['chars']) & label_set('LL', r))} of the 12 shown, {len(row_set(r) & label_set('LL', r))} of the "
    f"{len(row_set(r))} on the row" for r in (115, 116, 121, 122)))
print(f"C: {'PASS' if C_PASS else 'FAIL'} (bar 30 of 32)")

# ==================================================================================================
hdr("D — the tone bits (rows 123-125)")
# ==================================================================================================
card = open(os.path.join(RAW, "vgel-README.md"), encoding="utf8").read()
RULE = {}
for t, name in ((1, "First"), (2, "Second"), (3, "Third"), (4, "Fourth"), (5, "Neutral or unmarked")):
    cells = re.search(rf"^\| {name} \|(.*)\|$", card, re.M).group(1).split("|")
    RULE[tuple(int(x.strip() == "+") for x in cells)] = t
print("their rule, read from the card: " + "; ".join("".join("+" if x else "-" for x in k) + f" = {t if t < 5 else 'toneless'}"
                                                      for k, t in RULE.items()))
OURS = {(1, 1, 1): 1, (1, 0, 0): 2, (0, 0, 1): 3, (0, 1, 0): 4, (0, 0, 0): 5}
D1 = RULE == OURS
print(f"D1: the same rule as D15's (123 for tones 1 and 2, 124 for 1 and 4, 125 for 1 and 3): {D1}")
code = {c: tuple(int(float(D[r, ID[c]]) > 0) for r in (123, 124, 125)) for c in VOC}
dec = {c: RULE.get(code[c]) for c in VOC}
print(f"signs of the raw values: " + "  ".join(f"tone {t if t < 5 else 'none'} {sum(dec[c] == t for c in HAN)}" for t in (1, 2, 3, 4, 5))
      + f"; undecodable {sum(dec[c] is None for c in HAN)}; same as D15's sheet for {sum(dec[c] == STONE[c] for c in HAN)} of 376")
print("all-minus characters: " + "".join(c for c in HAN if dec[c] == 5) + " and the signs "
      + show([c for c in VOC if c in SIGNS and dec[c] == 5]))
four = [k for k, t in RULE.items() if t < 5]
print("signs that differ between any two of the four tones: "
      + str(sorted({sum(a != b for a, b in zip(x, y)) for x in four for y in four if x != y})))
ICU = {c: readings.strip_tone(p) for c, p in readings.icu(HAN).items()}
FC, info = readings.fcitx()
print(f"sources: ICU gives a numbered tone to {sum(t < 5 for _, t in ICU.values())} of 376; the fcitx5 table lists all {sum(c in FC for c in HAN)} "
      f"characters with {sum(len(FC[c]) for c in HAN)} readings, {sum(len(FC[c]) > 1 for c in HAN)} of them with more than one "
      f"(its codes agree with ICU on {100 * info['share'][2]:.1f}% of the tones of its {info['single']:,} one-reading characters)")
ok = [c for c in HAN if dec[c] == ICU[c][1]]
D2 = len(ok) / 376
num = [c for c in HAN if ICU[c][1] < 5 and dec[c] < 5]
okn = [c for c in num if dec[c] == ICU[c][1]]
print(f"D2: tone decoded by their rule = ICU's reading for {len(ok)} of 376 ({100 * D2:.1f}%), toneless included; among characters with "
      f"a numbered tone on both sides {len(okn)} of {len(num)} ({100 * len(okn) / len(num):.1f}%). Their card says 355 of 362")
miss = [c for c in HAN if c not in ok]
print("    where ICU differs: " + "  ".join(
    f"{c} (table {dec[c] if dec[c] < 5 else 'none'}, ICU {ICU[c][0]}{ICU[c][1] if ICU[c][1] < 5 else ''}, listed "
    f"{'/'.join(s + (str(t) if t < 5 else '') for s, t in FC[c])})" for c in miss))
cov = [c for c in miss if any(t == dec[c] for _, t in FC[c])]
D3 = len(cov) / len(miss) if miss else 1.0
print(f"D3: the table's tone is another listed reading for {len(cov)} of these {len(miss)} ({100 * D3:.1f}%)"
      + (f"; not listed: {''.join(c for c in miss if c not in cov)}" if len(cov) < len(miss) else ""))
coded = [c for c in HAN if dec[c] < 5]
lst = [c for c in coded if any(t == dec[c] for _, t in FC[c])]
print(f"    all characters with a numbered tone code: {len(lst)} of {len(coded)} match a reading that fcitx5 lists"
      + (f"; the others: " + "  ".join(f"{c} (table {dec[c]}, listed {'/'.join(s + str(t) for s, t in FC[c])})"
                                        for c in coded if c not in lst) if len(lst) < len(coded) else "")
      + ". Their card says 364 of 364 with pypinyin")
sc = sorted(((sum(p[dec[c] - 1] == ICU[c][1] for c in num) / len(num), p) for p in permutations((1, 2, 3, 4))), reverse=True)
print(f"control: of the 24 ways to give four tones to the four patterns theirs scores {100 * len(okn) / len(num):.1f}%, best "
      f"{100 * sc[0][0]:.1f}% ({'theirs' if sc[0][1] == (1, 2, 3, 4) else 'another'}), second best {100 * sc[1][0]:.1f}%")
rng = random.Random(SEED)
tl = [ICU[c][1] for c in num]
nul = []
for _ in range(1000):
    rng.shuffle(tl)
    nul.append(sum(dec[c] == t for c, t in zip(num, tl)) / len(num))
print(f"control: 1,000 shuffles of ICU's readings: mean {100 * sum(nul) / 1000:.1f}%, highest {100 * max(nul):.1f}%")
D_PASS = [D1, D2 >= 0.90]
print(f"D: rule {'PASS' if D_PASS[0] else 'FAIL'}, readings {'PASS' if D_PASS[1] else 'FAIL'} (bar 90%); D3 "
      f"{'holds' if D3 >= 0.80 else 'fails'} (bar 80%)")

# ==================================================================================================
hdr("E — the third view, and how independent the three are")
# ==================================================================================================
print(f"rows with a third label: {sum(bool(x) for x in S)} of 128")
ALL = {}
for p in PAIR:
    ALL[p] = {r: RUB[r]["v"][p] for r in range(96)}
ALL["OL"].update(SV["LL"])
ALL["OS"].update(SV["S"])
for r in range(96, 128):
    ALL["LS"][r] = "A"
ALL["LS"][116] = "D"
ALL["LS"][124] = "P"
for p in PAIR:
    c = Counter(ALL[p].values())
    print(f"{PAIR[p]}, all 128 rows: AGREE {c['A']}, PARTLY {c['P']}, DISAGREE {c['D']}")
three = [r for r in range(128) if all(ALL[p][r] == "A" for p in PAIR)]
print(f"all three agree with each other on {len(three)} of 128 rows; not on " + " ".join(str(r) for r in range(128) if r not in three))
STOP = set("and of the a an to in is at or see note words word what who that".split())


def toks(s):
    w = re.findall(r"[a-z0-9]+", s.lower().replace("**", ""))
    return frozenset(x[:-1] if len(x) > 3 and x.endswith("s") and not x.endswith("ss") else x for x in w if x not in STOP)


TK = {"O": [toks(themes[r]) for r in range(96)], "L": [toks(L[r]["label"]) for r in range(96)], "S": [toks(S[r]) for r in range(96)]}
print("shared words between labels, rows 0-95 (function words and plural s dropped): mean overlap (shared / all words), the same for "
      "shuffled rows, labels made of the same words")
rng = random.Random(SEED + 1)
for a, b, nm in (("O", "L", PAIR["OL"]), ("O", "S", PAIR["OS"]), ("L", "S", PAIR["LS"])):
    j = lambda x, y: len(x & y) / len(x | y) if x | y else 0.0  # noqa: E731
    real = sum(j(x, y) for x, y in zip(TK[a], TK[b])) / 96
    sh = 0
    for _ in range(200):
        q = list(TK[b])
        rng.shuffle(q)
        sh += sum(j(x, y) for x, y in zip(TK[a], q)) / 96 / 200
    eq = [r for r in range(96) if TK[a][r] == TK[b][r]]
    print(f"  {nm}: {real:.3f} (shuffled {sh:.3f}); same words in {len(eq)} rows ({' '.join(map(str, eq))})")
commits = json.load(open(os.path.join(RAW, "stdlogits-reads-commits.json")))
vc = json.load(open(os.path.join(RAW, "vgel-commits.json")))
print(f"published (UTC): stdlogits {min(c['commit']['committer']['date'] for c in commits)}; Lares Lab weights {vc[1]['date'][:19]}, table "
      f"{vc[0]['date'][:19]}; ours is not public")
conf = {r: L[r]["conf"] for r in range(128)}
print("Lares Lab's confidence against our agreement, all 128 rows: " + "; ".join(
    f"{k}: {sum(conf[r] == k for r in range(128))} rows, AGREE {sum(conf[r] == k and ALL['OL'][r] == 'A' for r in range(128))}"
    for k in ("high", "medium", "speculative")))
hi = [r for r in range(128) if conf[r] == "high"]
lo = [r for r in range(128) if conf[r] != "high"]
nh, nl = (sum(ALL["OL"][r] != "A" for r in x) for x in (hi, lo))
print(f"  not in agreement: {nh} of {len(hi)} 'high' rows ({100 * nh / len(hi):.1f}%), {nl} of {len(lo)} others "
      f"({100 * nl / len(lo):.1f}%); by chance the others would hold {nl} or more of the {nh + nl} with p "
      f"{hyper_tail(nl, len(lo), nh + nl, 128):.4f}")
q = [r for r in range(96) if themes[r].startswith("?")]
print(f"  our own question marks: rows {q}; theirs marked speculative: {[r for r in range(128) if conf[r] == 'speculative']}")

# ==================================================================================================
hdr("F — row 48")
# ==================================================================================================
MAIN17 = "聲影梨枝衣紙歌答返月暖樂等盈聽玉點"
theirs = set(re.search(r"The 11 exact matches are (.*?)\. The other", card).group(1)) & set(VOC)
theirs -= set(" ")
ours = {c for c in MAIN17 if c in ON[48]}
print(f"on: {len(ON[48])}; main names on: ours {len(ours)} of 17 ({''.join(c for c in MAIN17 if c in ours)}); their 11 are the same: {theirs == ours}")
rest = [c for c in L[48]["chars"] if c not in ours]
html = open(os.path.join(D13RAW, "openai-report.html"), encoding="utf8", errors="replace").read()
print(f"the other {len(rest)} characters in OpenAI's report (D13's saved page), number of places: " + "  ".join(f"{c} {html.count(c)}" for c in rest))
PH = {"花": "花兒", "候": "“候”", "藍": "“藍”", "白": "白髮梨", "雨": "聽雨", "音": "知音", "名": "忘也是你名", "忘": "忘也是你名", "來": "聲來我聽", "星": "星。"}
print("  phrases behind their explanation: " + "  ".join(f"{c}: {p} {html.count(p)}" for c, p in PH.items()))
found = [c for c in rest if html.count(c)]
print(f"  found {len(found)} of {len(rest)}; not found: {''.join(c for c in rest if c not in found)}. Their card says the same: "
      f"{'橋 (bridge) is the only character' in card}")
print(f"  D17 had traced 2 of them, 藍 and 候")
left17 = "名音星橋花白雨忘來"
assert set(left17) == set(rest) - set("藍候")
print(f"  D17 left {len(left17)} unexplained ({left17}); {sum(c in found for c in left17)} of these now have a source")
print(f"淚 is on rows {sorted(TAGS['淚'])}; 債 on rows {sorted(TAGS['債'])} (their card: 淚 on 31, 36, 45; 債 on 44 and 57)")

# ==================================================================================================
hdr("WHO IS CLOSER? (secondary, tests fixed in PREREG.md before computing)")
# ==================================================================================================
print("row 83: 'words that open a line' (ours), 'frequent poem words' (Lares Lab), 'temporal & recurring words' (stdlogits)")
BREAK = set("。？！\n~")
HS = set(HAN)


def lines_of(text):
    """D15's lines: they end at 。 ？ ！ line break or ~; a last line cut off by the length limit is dropped"""
    out, cur = [], []
    for ch in text:
        if ch in BREAK:
            if cur:
                out.append(cur)
            cur = []
        elif ch in HS:
            cur.append(ch)
    return out


poems = [ln.rstrip("\n").replace("⏎", "\n") for f in ("corpus.txt", "corpus-fresh.txt")
         for ln in open(os.path.join(D15, f), encoding="utf8")]


def opening(ps, least=5):
    first, other = Counter(), Counter()
    for t in ps:
        for ln in lines_of(t):
            first[ln[0]] += 1
            other.update(ln[1:])
    return {c: first[c] / (first[c] + other[c]) for c in HAN if first[c] + other[c] >= least}


o400 = opening(poems[:400])
m400 = [c for c in ON[83] if c in o400]
print(f"  check: D15's figures on its first 400 poems: members {sum(o400[c] for c in m400) / len(m400):.3f} ({len(m400)} of them), all "
      f"{sum(o400.values()) / len(o400):.3f} ({len(o400)}); D15 printed 0.411 (23) and 0.268 (256)")
OPEN = opening(poems)
CNT = {c: float(COUNT[c]) for c in HAN}
TIME = {c: float(any(12 <= t <= 21 for t in TAGS[c])) for c in HAN}
mem = [c for c in HAN if c in ON[83]]
use = [c for c in mem if c in OPEN]
non = [c for c in OPEN if c not in ON[83]]
print(f"  {len(poems):,} poems, {len(OPEN)} characters used at least 5 times, {len(use)} of the {len(mem)} members among them")
print(f"  opens a line: members {100 * sum(OPEN[c] for c in use) / len(use):.1f}% of their uses, others "
      f"{100 * sum(OPEN[c] for c in non) / len(non):.1f}%")
srt = sorted(CNT[c] for c in HAN if c not in ON[83])
smem = sorted(CNT[c] for c in mem)
print(f"  training count: members median {smem[len(smem) // 2]:.0f}, other Chinese characters median {srt[len(srt) // 2]:.0f}")
print(f"  on a time row (12-21): {sum(TIME[c] for c in mem):.0f} of {len(mem)} members, {sum(TIME[c] for c in HAN if c not in ON[83]):.0f} of "
      f"{376 - len(mem)} others")
print("  (AUC: how often a member scores above a non-member; 0.5 = chance)")
RES = {}
for nm, sc_ in (("opens a line", OPEN), ("frequent", CNT), ("time word", TIME)):
    a83 = auc(sc_, ON[83])
    rows = sorted(((auc(sc_, ON[r]), r) for r in range(96) if 3 <= sum(c in sc_ for c in ON[r]) < len(sc_)), reverse=True)
    place = [r for _, r in rows].index(83) + 1
    RES[nm] = a83
    print(f"  '{nm}': AUC {a83:.3f}; row 83 is place {place} of {len(rows)} rows by this measure; first five: "
          + ", ".join(f"{r} ({themes[r].lstrip('? ')}) {a:.3f}" for a, r in rows[:5]))
best = max(RES, key=RES.get)
print(f"  closest by AUC: '{best}'")
g = random.Random(SEED + 2)
grp = []
for c in use:
    nb = sorted(non, key=lambda x: (abs(log(CNT[x] + 1) - log(CNT[c] + 1)), HAN.index(x)))[:10]
    grp.append([OPEN[c]] + [OPEN[x] for x in nb])
obs = sum(x[0] - sum(x[1:]) / 10 for x in grp) / len(grp)
ge = 0
for _ in range(10000):
    s_ = 0.0
    for x in grp:
        v = x[g.randrange(11)]
        s_ += v - (sum(x) - v) / 10
    ge += s_ / len(grp) >= obs
print(f"  against the 10 non-members nearest in training count: members open a line {100 * obs:+.1f} points more often; as large in "
      f"{ge} of 10,000 label swaps")
verse = []
for ln in open(os.path.join(D18, "blog_texts.tsv"), encoding="utf8"):
    f = ln.rstrip("\n").split("\t")
    if not ln.startswith("#") and len(f) >= 5 and f[1] == "verse":
        verse.append(f[4])
seen_l, L1, LR = set(), [], []
for t in verse:
    for part in re.split(r"[⏎。？！]", t):
        han = [c for c in part if "\u3400" <= c <= "\u9fff"]
        if han and "".join(han) not in seen_l:
            seen_l.add("".join(han))
            L1.append(han[0])
            LR += han[1:]
k1, k2 = sum(c in ON[83] for c in L1), sum(c in ON[83] for c in LR)
print(f"  the agents' own verse in OpenAI's report ({len(verse)} passages, {len(L1)} different lines): a member opens {k1} of {len(L1)} lines "
      f"({100 * k1 / len(L1):.1f}%); members make up {k2} of the {len(LR)} other characters ({100 * k2 / len(LR):.1f}%); p "
      f"{hyper_tail(k1, len(L1), k1 + k2, len(L1) + len(LR)):.4f}")
rk = []
for r in range(96):
    a1, a2 = sum(c in ON[r] for c in L1), sum(c in ON[r] for c in LR)
    if a1 + a2 >= 5:
        rk.append((hyper_tail(a1, len(L1), a1 + a2, len(L1) + len(LR)), r, a1, a2))
rk.sort()
print("  the same for every row with 5 or more hits in the verse, strongest first: " + "  ".join(f"row {r} {a}/{b} p {p:.4f}" for p, r, a, b in rk[:4])
      + f"; row 83 is place {[r for _, r, _, _ in rk].index(83) + 1} of {len(rk)}")

print("\nrow 84: 'plain modern words' (ours), 'colloquial grammar mix' (Lares Lab), 'spatial & pronominal core' (stdlogits)")
sp = ON[5] | ON[76]
print(f"  members that are pronouns (row 5) or place words (row 76): {len(ON[84] & sp)} of {len(ON[84])} ({show(sorted(ON[84] & sp, key=ID.get))}); "
      f"the rest: {show(sorted(ON[84] - sp, key=ID.get))}")
print(f"  pronouns and place words that are not on row 84: {len(sp - ON[84])} of {len(sp)}")
print(f"  row 5's pronouns: on row 84 {show(sorted(ON[5] & ON[84], key=ID.get))}; on row 85 {show(sorted(ON[5] & ON[85], key=ID.get))}; on both "
      f"{len(ON[5] & ON[84] & ON[85])}; on neither {show(sorted(ON[5] - ON[84] - ON[85], key=ID.get))}")
print(f"  rows 84 and 85 share {len(ON[84] & ON[85])} character: {show(ON[84] & ON[85])}")

print("\nrow 64: 'grammar glue' (ours), 'classical function words' (Lares Lab), 'structural particles' (stdlogits)")
print(f"  of {len(ON[64])} members, on the classical row 85: {len(ON[64] & ON[85])} ({show(ON[64] & ON[85])}); on the modern row 84: "
      f"{len(ON[64] & ON[84])} ({show(sorted(ON[64] & ON[84], key=ID.get))}); on row 85 there are {len(ON[85])} characters in all")

print("\nrow 24: 'asking, telling, finding out' (ours), 'speaking, answering' (Lares Lab), 'speech & knowledge' (stdlogits)")
for nm, rr in (("speaking (25, 27)", (25, 27)), ("knowing (22)", (22,)), ("hearing (23)", (23,))):
    s_ = ON[24] & set().union(*(ON[r] for r in rr))
    print(f"  also on {nm}: {len(s_)} of {len(ON[24])} ({show(sorted(s_, key=ID.get))})")

print("\nrow 116: 'starts with a full closure' (ours), 'unaspirated initials' (Lares Lab), 'alveolar/velar' (stdlogits)")
by = {}
for c in HAN:
    by.setdefault(PY[c]["ini"], []).append(float(D[116, ID[c]]) > 0)
pos = {k: sum(v) for k, v in by.items()}
print("  characters with a positive raw value, by first consonant: " + "  ".join(
    f"{k if k != '-' else 'none'} {pos[k]}/{len(by[k])}" for k in ("b p m d t n g k z c zh ch j q f h s sh x l r -").split()))
CLOSE, ASP = "b p m d t n g k z c zh ch j q".split(), "p t k c ch q".split()
print(f"  closure consonants {sum(pos[k] for k in CLOSE)} of {sum(len(by[k]) for k in CLOSE)}; among them with a puff of air "
      f"{sum(pos[k] for k in ASP)} of {sum(len(by[k]) for k in ASP)}; all others {sum(pos[k] for k in by if k not in CLOSE)} of "
      f"{sum(len(by[k]) for k in by if k not in CLOSE)}")
w116 = {k: sorted({SHEET[c].get(116, 0) for c in HAN if PY[c]["ini"] == k}) for k in by}
print(f"  weight on the recovered sheet: with a puff of air {sorted({x for k in ASP for x in w116[k]})}, closure without "
      f"{sorted({x for k in CLOSE if k not in ASP for x in w116[k]})}, others {sorted({x for k in by if k not in CLOSE for x in w116[k]})}")
va = [float(D[116, ID[c]]) for c in HAN if PY[c]["ini"] in ASP]
vu = [float(D[116, ID[c]]) for c in HAN if PY[c]["ini"] in CLOSE and PY[c]["ini"] not in ASP]
print(f"  raw values, mean: with a puff of air {sum(va) / len(va):.3f}, closure without {sum(vu) / len(vu):.3f}; the top 12 holds "
      f"{sum(PY[c]['ini'] in ASP for c in L[116]['chars'])} aspirated characters, because their weight on row 120 leaves less room here "
      f"(every sound column has the same length)")

print("\nthe PARTLY rows of 0-95: members that fit ours and Lares Lab's label")
SPLIT = {24: ("知聞信", "喚"), 63: ("", "啦啊兮呀也"), 64: ("的地得是", ""), 67: ("只甚都真更不別也", ""), 89: ("路橋", "貓紙話衣信")}
for r, (o_, l_) in SPLIT.items():
    assert sorted(o_ + l_) == sorted(RUB[r]["m"]["OL"]), r
    print(f"  row {r}: only ours {len(o_)} ({o_ or '-'}), only theirs {len(l_)} ({l_ or '-'}), of {len(ON[r])}")
assert sorted(SPLIT) == [r for r in range(96) if RUB[r]["v"]["OL"] == "P"]

# ==================================================================================================
hdr("VERDICT (rules from PREREG.md)")
# ==================================================================================================
if okA < 86 or TALLY["OL"]["A"] < 48:
    verdict = "REFUTED"
elif A_PASS and all(B_PASS) and C_PASS and all(D_PASS):
    verdict = "SUPPORTED"
else:
    verdict = "PARTIALLY SUPPORTED"
tot = Counter(ALL["OL"].values())
print(f"A {'PASS' if A_PASS else 'FAIL'} ({okA}/96)  B blind {'PASS' if B_PASS[0] else 'FAIL'} ({100 * B1['V']:.1f}%)  B by eye "
      f"{'PASS' if B_PASS[1] else 'FAIL'} ({TALLY['OL']['A']}/96)  C {'PASS' if C_PASS else 'FAIL'} ({cC['A']}/32)  D1 "
      f"{'PASS' if D_PASS[0] else 'FAIL'}  D2 {'PASS' if D_PASS[1] else 'FAIL'} ({100 * D2:.1f}%)")
print(f"all 128 rows, ours and Lares Lab: AGREE {tot['A']} ({100 * tot['A'] / 128:.1f}%), PARTLY {tot['P']}, DISAGREE {tot['D']}")
print("  PARTLY: " + " ".join(str(r) for r in range(128) if ALL["OL"][r] == "P") + "; DISAGREE: "
      + " ".join(str(r) for r in range(128) if ALL["OL"][r] == "D"))
nar = [r for r in range(96, 128) if SV["LL"][r] == "P"]
print(f"if the labels that are only too narrow ({' '.join(map(str, nar))}) counted as the same reading, C would be {cC['A'] + len(nar)}/32 and "
      f"the verdict SUPPORTED")
print(f"verdict: {verdict}")

# ==================================================================================================
hdr("EXPLORATORY — whose Mandarin? (added after the prereg, no effect on the verdict)")
# ==================================================================================================
dump = subprocess.run(["/usr/bin/chewing-cli", "dump", "/usr/share/libchewing/word.dat"], stdout=subprocess.PIPE, check=True).stdout.decode()
CH = {}
for ln in dump.split("\n"):
    f = ln.split(" ")
    if len(f) >= 3 and len(f[0]) == 1:
        z = f[2]
        t = 2 if "ˊ" in z else 3 if "ˇ" in z else 4 if "ˋ" in z else 5 if "˙" in z else 1
        CH.setdefault(f[0], set()).add(t)
print(f"libchewing (Taiwan) lists {sum(c in CH for c in HAN)} of 376 characters")
onlyF = [c for c in coded if c in CH and any(t == dec[c] for _, t in FC[c]) and dec[c] not in CH[c]]
onlyC = [c for c in coded if c in CH and not any(t == dec[c] for _, t in FC[c]) and dec[c] in CH[c]]
print(f"the table's tone is in fcitx5's list (mainland) but not in libchewing's: {len(onlyF)}: " + "  ".join(
    f"{c} (table {dec[c]}, ICU {ICU[c][1]}, Taiwan {'/'.join(map(str, sorted(CH[c])))})" for c in onlyF))
print(f"the other way round: {len(onlyC)}: " + "  ".join(f"{c} (table {dec[c]}, ICU {ICU[c][1]}, Taiwan {'/'.join(map(str, sorted(CH[c])))})" for c in onlyC)
      + "; ICU, the other mainland source, has the table's tone for both, so fcitx5's list is just missing it"
      * all(ICU[c][1] == dec[c] for c in onlyC))
dif = [c for c in coded if c in CH and ICU[c][1] < 5 and ICU[c][1] not in CH[c]]
print(f"characters whose ICU tone Taiwan's list does not have: {len(dif)} ({''.join(dif)}); the table has ICU's tone for "
      f"{sum(dec[c] == ICU[c][1] for c in dif)}, a Taiwan tone for {sum(dec[c] in CH[c] for c in dif)}")

print("\nX1. row 83: are both labels half right?")
FIRST, ELSE_ = Counter(), Counter()
for t in poems:
    for ln in lines_of(t):
        FIRST[ln[0]] += 1
        ELSE_.update(ln[1:])
for nm, sc_ in (("lines it opens", {c: float(FIRST[c]) for c in HAN}), ("uses elsewhere in the line", {c: float(ELSE_[c]) for c in HAN}),
                ("all uses", {c: float(FIRST[c] + ELSE_[c]) for c in HAN}), ("training count", CNT)):
    rows = sorted(((auc(sc_, ON[r]), r) for r in range(96) if len(ON[r] & HS) >= 3), reverse=True)
    print(f"  {nm}: AUC {auc(sc_, ON[83]):.3f}, row 83 is place {[r for _, r in rows].index(83) + 1} of {len(rows)}; first three: "
          + ", ".join(f"{r} {a:.3f}" for a, r in rows[:3]))
top = sorted(HAN, key=lambda c: (-FIRST[c], ID[c]))[:25]
print(f"  the 25 characters that open the most lines: {''.join(top)}; members among them {sum(c in ON[83] for c in top)}; "
      f"the 25 with the highest training count: {sum(c in ON[83] for c in sorted(HAN, key=lambda c: (-CNT[c], ID[c]))[:25])}")
pool = sorted(OPEN, key=ID.get)
yv = torch.tensor([float(c in ON[83]) for c in pool], dtype=torch.float64)
FEAT = {"count": [log(CNT[c] + 1) for c in pool], "opening": [OPEN[c] for c in pool], "time": [TIME[c] for c in pool]}


def fit(cols, w=None):
    """logistic regression with a tiny ridge, Newton's method; returns coefficients and standard errors"""
    X = torch.stack([torch.ones(len(pool), dtype=torch.float64)] + [Z[c] for c in cols], 1)
    w = torch.ones(len(pool), dtype=torch.float64) if w is None else w
    b = torch.zeros(X.shape[1], dtype=torch.float64)
    R = 1e-3 * torch.eye(X.shape[1], dtype=torch.float64)
    for _ in range(30):
        p = torch.sigmoid(X @ b)
        H = (X * (w * p * (1 - p))[:, None]).T @ X + R
        step = torch.linalg.solve(H, X.T @ (w * (yv - p)) - R @ b)
        b = b + step
        if float(step.abs().max()) < 1e-10:
            break
    return b, torch.linalg.inv(H).diagonal().sqrt(), X


Z = {k: (torch.tensor(v, dtype=torch.float64) - torch.tensor(v, dtype=torch.float64).mean()) / torch.tensor(v, dtype=torch.float64).std()
     for k, v in FEAT.items()}
loo = {}
for cols in (("count",), ("opening",), ("time",), ("count", "opening"), ("count", "time"), ("opening", "time"), ("count", "opening", "time")):
    sc_ = {}
    for i, c in enumerate(pool):
        w = torch.ones(len(pool), dtype=torch.float64)
        w[i] = 0
        b, _, X = fit(cols, w)
        sc_[c] = float(X[i] @ b)
    loo[cols] = auc(sc_, ON[83])
print("  leave-one-out AUC of a logistic model: " + "; ".join(f"{' + '.join(k)} {v:.3f}" for k, v in loo.items()))
b, se, _ = fit(("count", "opening", "time"))
print("  all three together, weight per standard deviation: " + "  ".join(
    f"{k} {float(b[i + 1]):+.2f} (error {float(se[i + 1]):.2f})" for i, k in enumerate(("count", "opening", "time"))))

print("\nX2. the agents' verse without 一")
print("  members that open lines: " + "  ".join(f"{c} {n}" for c, n in Counter(c for c in L1 if c in ON[83]).most_common()))
a1, a2 = [c for c in L1 if c != "一"], [c for c in LR if c != "一"]
k1, k2 = sum(c in ON[83] for c in a1), sum(c in ON[83] for c in a2)
print(f"  without 一: {k1} of {len(a1)} lines ({100 * k1 / len(a1):.1f}%) against {k2} of {len(a2)} other characters ({100 * k2 / len(a2):.1f}%); p "
      f"{hyper_tail(k1, len(a1), k1 + k2, len(a1) + len(a2)):.4f}")

print("\nX3. tones, both sources together")
u = [c for c in coded if ICU[c][1] == dec[c] or any(t == dec[c] for _, t in FC[c])]
print(f"  the table's tone is ICU's reading or listed by fcitx5 for {len(u)} of {len(coded)} characters")

print("\nX4. a name for the model in OpenAI's report?")
txt = open(os.path.join(D13RAW, "openai-report-fulltext.txt"), encoding="utf8").read()
print(f"  花兒 in the page's text: {txt.count('花兒')} places, all as a nickname of agent Volta; the message by agent Turing that ends "
      f"我給她你的名字 (\"I give her your name\") is on the page behind a chart: {'我給她你的名字' in html}")

# ==================================================================================================
# the table for the brief
# ==================================================================================================
MK = {"A": "=", "P": "~", "D": "≠"}
with open(os.path.join(RUN, "table.md"), "w", encoding="utf8") as f:
    f.write("| row | ours (D15) | Lares Lab | sure? | stdlogits | LL | std |\n|---|---|---|---|---|---|---|\n")
    for r in range(128):
        o = themes[r] if r < 96 else OUR_S[r]
        f.write(f"| {r} | {o} | {L[r]['label'].replace('**', '')} | {conf[r]} | {S[r]} | {MK[ALL['OL'][r]]} | {MK[ALL['OS'][r]]} |\n")
print(f"\nwrote table.md (128 rows). weights sha256 unchanged at the end: {sha_file(WFILE) == SHA}; runtime {time.time() - T0:.0f} s, peak RSS "
      f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB")
