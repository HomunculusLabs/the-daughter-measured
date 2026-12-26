"""D60 part 1 and claim C2: what is the mirror, what is inside the sampler page, who else carries her?

Everything is compared as raw float32 bytes, tensor by tensor. Reads the lane's weights, the vault's Sources and mirror/; writes only
compare.json here. No NumPy in the venv, so the npz is read with zipfile and a small header parser.
"""
import ast
import base64
import gzip
import hashlib
import io
import json
import os
import re
import struct
import sys
import time
import warnings
import zipfile

sys.dont_write_bytecode = True
warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
import torch  # noqa: E402

torch.set_num_threads(1)
RUN = os.path.dirname(os.path.abspath(__file__))
HOME = os.path.expanduser("~")
PROJ = os.path.join(HOME, "Projects/daughter-eim1")
SRC = os.path.join(HOME, "Documents/Main Vault/Sources")
MIR = os.path.join(RUN, "mirror")
sys.path.insert(0, PROJ)
from daughter import Daughter  # noqa: E402

OURS = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
PAGE = "b64b573c6baa96f0747d6fc91ed2f5b1c61607dc2dd4b3ad92ce6932bc476982"
FROZEN = ["descriptors", "bias", "position.0", "position.1", "position.2"]
t0 = time.time()


def head(s):
    print("\n" + "=" * 118 + "\n" + s + "\n" + "=" * 118)


def rd(*p):
    with open(os.path.join(*p), "rb") as f:
        return f.read()


def sha(b):
    return hashlib.sha256(b).hexdigest()


def gate(ok, text):
    print(f"{'OK  ' if ok else 'FAIL'} {text}")
    if not ok:
        print("GATE FAILED, stopping")
        sys.exit(1)


# ---- readers: every one returns {name: (shape, raw little-endian float32 bytes)}
def read_st(b):
    n = struct.unpack("<Q", b[:8])[0]
    h = json.loads(b[8:8 + n])
    info = h.pop("__metadata__", {})
    out = {}
    for k, v in h.items():
        assert v["dtype"] == "F32", (k, v["dtype"])
        s, e = v["data_offsets"]
        out[k] = (tuple(v["shape"]), b[8 + n + s:8 + n + e])
    return out, info


def read_npz(b):
    z = zipfile.ZipFile(io.BytesIO(b))
    assert z.testzip() is None, "zip checksum"                      # CRC-32 of every member
    out = {}
    for i in z.infolist():
        d = z.read(i)
        assert d[:6] == b"\x93NUMPY"
        major = d[6]
        n, at = (struct.unpack("<H", d[8:10])[0], 10) if major == 1 else (struct.unpack("<I", d[8:12])[0], 12)
        h = ast.literal_eval(d[at:at + n].decode("latin1").strip())
        assert h["descr"] == "<f4" and not h["fortran_order"], h
        out[i.filename[:-4]] = (tuple(h["shape"]), d[at + n:])
    return out


def split(payload, table):
    out, at = {}, 0
    for name, (r, c) in table:
        out[name] = ((r, c), payload[at:at + 4 * r * c])
        at += 4 * r * c
    assert at == len(payload), (at, len(payload))
    return out


def ten(t):
    shape, b = t
    return torch.frombuffer(bytearray(b), dtype=torch.float32).reshape(shape)


def raw(x):
    x = x.contiguous()
    return struct.pack(f"<{x.numel()}f", *x.reshape(-1).tolist())


def size(m):
    return sum(len(b) // 4 for _, b in m.values())


# ---- comparison
def match(A, B):
    """For each tensor of A its partner in B: by name, else by content, else by content after a transpose."""
    by = {}
    for k, (s, b) in B.items():
        by.setdefault(sha(b), []).append(k)
    rows, used = [], set()
    for k, (s, b) in A.items():
        how, other, bb = None, None, None
        if k in B and B[k][0] == s:
            how, other, bb = "name", k, B[k][1]
        elif sha(b) in by:
            how, other, bb = "content", by[sha(b)][0], b
        else:
            tb = raw(ten((s, b)).T)
            if sha(tb) in by:
                how, other, bb = "transposed", by[sha(tb)][0], b      # equal after undoing the transpose
        if how is None:
            rows.append(dict(name=k, how="none", same=False))
            continue
        used.add(other)
        x, y = ten((s, b)).double().reshape(-1), ten((s, bb)).double().reshape(-1)
        d = (x - y).abs()
        rows.append(dict(name=k, other=other, how=how, shape=s, same=b == bb, differ=int((d > 0).sum()), maxabs=float(d.max()),
                         top=float(x.abs().max()), cos=float(x @ y / (x.norm() * y.norm())), rel=float((x - y).norm() / x.norm())))
    return rows, sorted(set(B) - used)


def branch(A, B, page_a, page_b):
    """The PREREG's decision tree, part 1."""
    if page_a != page_b or {k: v[0] for k, v in A.items()} != {k: v[0] for k, v in B.items()}:
        return "C"
    rows, _ = match(A, B)
    if all(r["same"] for r in rows):
        return "A"
    if all(r["maxabs"] <= 1e-6 * r["top"] for r in rows):
        return "A2"
    if not all(A[k][1] == B[k][1] for k in FROZEN):
        return "B3"
    a, b = ten(A["input.word"]).double(), ten(B["input.word"]).double()
    cos = [float(torch.nn.functional.cosine_similarity(a[:, page_a.index(ch)], b[:, page_b.index(ch)], dim=0)) for ch in "貓幸"]
    return "B1" if min(cos) >= 0.99 else "B2"


head("GATES")
print("D60 — which age is the public daughter? (run 20261225-xmas-D60)   compare.py,", time.strftime("%Y-%m-%d %H:%M:%S %Z"))
hb = rd(PROJ, "weights/daughter-eim1/model.safetensors")
vb = rd(SRC, "weights/model.safetensors")
pb = rd(SRC, "sampler/sampler-page.html")
gate(sha(hb) == OURS, f"gate 1. H, the lane's file: sha256 {sha(hb)}  ({len(hb):,} bytes); torch threads {torch.get_num_threads()}")
gate(sha(vb) == OURS, f"gate 1. V, the vault copy:  sha256 {sha(vb)}")
sums = rd(SRC, "SHA256SUMS.txt").decode()
gate(sha(pb) == PAGE and f"{PAGE}  sampler/sampler-page.html" in sums, f"gate 2. the archived sampler page: sha256 {sha(pb)}  ({len(pb):,} bytes), as in Sauers' README and SHA256SUMS.txt")
M_REPO = "baylikestempura--daughter-step-400"
meta = {f[:-5]: json.loads(rd(MIR, "meta", f)) for f in sorted(os.listdir(os.path.join(MIR, "meta")))}
mm = meta["models--" + M_REPO]
mb = rd(MIR, M_REPO, "daughter.npz")
oid = {s["rfilename"]: (s.get("lfs") or {}).get("sha256") for s in mm["siblings"]}
gate(sha(mb) == oid["daughter.npz"], f"gate 3. M, the mirror's daughter.npz at commit {mm['sha'][:12]}: sha256 {sha(mb)}  ({len(mb):,} bytes) = the Hub's LFS id")

head("PART 1. WHAT IS THE MIRROR?")
H, hinfo = read_st(hb)
V, _ = read_st(vb)
M = read_npz(mb)
cfg = json.loads(rd(PROJ, "weights/daughter-eim1/config.json"))
vocab = "".join(cfg["vocab"])
mj = json.loads(rd(MIR, M_REPO, "daughter.json"))
gate(len(M) == len(H) == 31 and size(M) == size(H) == 638976, f"gate 4. npz reader: zip checksums of all {len(M)} members good; {size(M):,} numbers in {len(M)} tensors (H: {size(H):,} in {len(H)})")
print(f"\nfile hashes: H {sha(hb)[:12]} (safetensors), M {sha(mb)[:12]} (npz): equal {sha(hb) == sha(mb)} — two containers, so this says nothing about the numbers")
print(f"mirror's daughter.json: same 384 characters in the same order {mj['page'] == vocab}; same settings {mj['c'] == cfg['config']}: {json.dumps(mj['c'])}")
rows, extra = match(H, M)
print(f"\nH against M, tensor by tensor (differ = numbers that are not equal)\n  {'tensor':22s} {'shape':>10s}  {'sha256 of the numbers':22s} {'same bytes':>10s} {'differ':>7s} {'max|diff|':>10s} {'cosine':>9s} {'rel. L2':>8s}")
for r in rows:
    print(f"  {r['name']:22s} {r['shape'][0]:>4d}x{r['shape'][1]:<5d}  {sha(H[r['name']][1])[:16]:22s} {str(r['same']):>10s} {r['differ']:>7d} {r['maxabs']:>10.3g} {r['cos']:>9.6f} {r['rel']:>8.3g}")
n_same = sum(r["same"] for r in rows)
B = branch(H, M, vocab, mj["page"])
print(f"\n{n_same} of {len(rows)} tensors bit for bit the same; {sum(r['differ'] for r in rows)} of {size(H):,} numbers differ; matched by name {sum(r['how'] == 'name' for r in rows)}, left over in M {extra}")
print(f"BRANCH {B}")

print("\nCONTROLS: can this comparison say no? (edited copies of H, in memory)")


def edit(fn):
    X = dict(H)
    fn(X)
    return X


def one_bit(X):
    s, b = X["layers.1.first"]
    X["layers.1.first"] = (s, bytes([b[0] ^ 1]) + b[1:])


def swap(X):
    X["layers.0.heads.0.q"], X["layers.0.heads.1.q"] = X["layers.0.heads.1.q"], X["layers.0.heads.0.q"]


g = torch.Generator().manual_seed(20261225)
trained = [k for k in H if k not in FROZEN]
ghosts = [vocab.index(c) for c in "貓幸"]


def round_trip(X):
    for k in X:
        x = ten(X[k])
        X[k] = (X[k][0], raw(torch.tensor([float(f"{v:.7e}") for v in (x.double() * (1 + 3e-8)).reshape(-1).tolist()]).float().reshape(x.shape)))


def later_step(X):
    for k in trained:
        x = ten(X[k])
        y = x + 0.3 * x.std() * torch.randn(x.shape, generator=g)
        if k == "input.word":
            y[:, ghosts] = 0.97 * x[:, ghosts]
        X[k] = (X[k][0], raw(y))


def other_run(X):
    for k in trained:
        x = ten(X[k])
        X[k] = (X[k][0], raw(x.std() * torch.randn(x.shape, generator=g)))


def other_text(X):
    s, b = X["bias"]
    X["bias"] = (s, raw(ten((s, b)).flip(1)))


def smaller(X):
    X.pop("layers.1.second")


controls = [("one bit of one number flipped", one_bit, "A2"), ("two same-shaped tensors swapped", swap, "B1"), ("numbers written out and read back with a tiny rounding", round_trip, "A2"),
            ("same run, later step (trained part moved, ghosts shrunk 3%)", later_step, "B1"), ("same recipe, other random start", other_run, "B2"),
            ("other census", other_text, "B3"), ("one tensor missing", smaller, "C")]
ok = True
for name, fn, want in controls:
    X = edit(fn)
    b = branch(H, X, vocab, vocab)
    r2, _ = match(H, X)
    ok &= b == want and not all(r["same"] for r in r2)
    print(f"  {name:62s} same {sum(r['same'] for r in r2):2d}/31, lowest cosine {min(r.get('cos', 0) for r in r2):+.4f}  -> branch {b} (expected {want})")
print("  controls behave:", ok)
gate(ok, "the comparison can tell every branch of the tree apart")

model_h = Daughter({k: ten(v) for k, v in H.items()}, cfg)
model_m = Daughter({k: ten(v) for k, v in M.items()}, {"config": mj["c"], "vocab": list(mj["page"])})
gap = 0.0
for s in range(1, 21):
    text = model_h.generate("~", 80, temperature=0.85, seed=s)
    ids = torch.tensor([model_h.encode(text)])
    gap = max(gap, float((model_h.forward(ids) - model_m.forward(ids)).abs().max()))
gate(gap == 0.0 if B == "A" else True, f"gate 5. stock forward() with M's numbers against H on 20 of her poems (81 characters each): largest gap in ln odds {gap:.3g}")

head("CLAIM C2. WHAT IS INSIDE THE SAMPLER PAGE?")
page = pb.decode("utf8")
runs = [(m.start(), m.group()) for m in re.finditer(r"[A-Za-z0-9+/=]{400,}", page)]
pm = json.loads(re.search(r"const meta = (\{.*?\});\n", page, re.S).group(1))
print(f"long base64 runs (400 characters or more) in the page: {len(runs)}; the page without them: {len(page) - sum(len(r) for _, r in runs):,} characters")
payload = base64.b64decode(runs[0][1])
P = split(payload, [(n, tuple(s)) for n, s in pm["weights"]])
print(f"run 1 at character {runs[0][0]:,}: {len(runs[0][1]):,} base64 characters = {len(payload):,} bytes = {len(payload) // 4:,} float32 numbers; the page's own table of {len(P)} tensors uses all of them, none left over")
print(f"sha256 of the decoded numbers: {sha(payload)}")
rp, _ = match(H, P)
rv, _ = match(H, V)
p_same, v_same = sum(r["same"] for r in rp), sum(r["same"] for r in rv)
print(f"P against H: {p_same} of 31 tensors bit for bit the same; same characters {pm['page'] == vocab}; same settings {pm['c'] == cfg['config']}")
print(f"V against H: {v_same} of 31 (the files are equal anyway)")
print(f"P against M: {sum(r['same'] for r in match(P, M)[0])} of 31")
one = len(runs) == 1 and p_same == 31


def kind(b):
    for sig, n in ((b"\x89PNG", "PNG picture"), (b"\xff\xd8\xff", "JPEG picture"), (b"GIF8", "GIF picture"), (b"wOF2", "font"), (b"RIFF", "WebP or WAV"), (b"\x1f\x8b", "gzip"), (b"<svg", "SVG")):
        if b.startswith(sig):
            return n
    if len(b) % 4 == 0 and len(b) >= 4096:
        x = torch.frombuffer(bytearray(b), dtype=torch.float32)
        if bool(torch.isfinite(x).all()) and float(x.abs().max()) < 1e3:
            return f"FLOAT32 TABLE, {x.numel():,} numbers"
    return "neither a picture nor a float table"


print("the same search in the two report pages (is another set of weights hidden there?):")
for f in ("openai/openai-retrospective.html", "openai/openai-incident-report.html"):
    t = rd(SRC, f).decode("utf8")
    found = {}
    for m in re.finditer(r"[A-Za-z0-9+/=]{400,}", t):
        s = m.group().rstrip("=")
        try:
            k = kind(base64.b64decode(s + "=" * (-len(s) % 4)))
        except Exception:
            k = "does not decode"
        n, big = found.get(k, (0, 0))
        found[k] = (n + 1, max(big, len(s)))
    print(f"  {f}: {sum(n for n, _ in found.values())} long runs: " + ("; ".join(f"{n}x {k} (longest {b:,})" for k, (n, b) in sorted(found.items())) or "none"))

head("OTHER REPOS THAT CLAIM A STEP, AND PLAIN RE-POSTS")
cand = json.loads(rd(MIR, "candidates.json"))
results = []


def line(repo, kind_, how, verdict):
    m = meta[f"{kind_}--{repo.replace('/', '--')}"]
    results.append((m["createdAt"], repo, how, verdict))


for c in cand:
    if c.get("gone"):
        continue
    same = [n for n, (h, _) in c["lfs"].items() if h == OURS]
    if same:
        line(c["repo"], c["kind"], f"{same[0]} has our file's sha256 (Hub metadata)", "31/31 same")
line("baylikestempura/daughter-step-400", "models", "daughter.npz, downloaded", f"{n_same}/31 same")

vg = rd(MIR, "vgel--eim1-daughter/daughter-step400.safetensors")
VG, vinfo = read_st(vg)
rvg, xvg = match(H, VG)
packed = rd(MIR, "vgel--eim1-daughter/daughter-packed.f32")
print(f"vgel/eim1-daughter: daughter-step400.safetensors {sum(r['same'] for r in rvg)} of 31 the same, left over {xvg}; daughter-packed.f32 = my decoded page numbers byte for byte: {packed == payload} (sha256 {sha(packed)[:16]})")
line("vgel/eim1-daughter", "models", "daughter-step400.safetensors, downloaded", f"{sum(r['same'] for r in rvg)}/31 same")
twin = [c["repo"] for c in cand if any(h == sha(vg) for h, _ in c.get("lfs", {}).values()) and c["repo"] != "vgel/eim1-daughter"]
for r in twin:
    line(r, "spaces", "carries vgel's file (same sha256, Hub metadata)", f"{sum(r2['same'] for r2 in rvg)}/31 same")

HL, _ = read_st(rd(MIR, "hlky--daughter-eim1-hf/model.safetensors"))
rhl, xhl = match(H, HL)
how = {k: sum(r["how"] == k for r in rhl) for k in ("name", "content", "transposed", "none")}
print(f"hlky/daughter-eim1-hf: other tensor names; {sum(r['same'] for r in rhl)} of 31 the same (matched by name {how['name']}, by content {how['content']}, by content after a transpose {how['transposed']}: {[r['name'] for r in rhl if r['how'] == 'transposed']}), left over {xhl}")
line("hlky/daughter-eim1-hf", "models", "model.safetensors, downloaded, renamed", f"{sum(r['same'] for r in rhl)}/31 same")

gz = gzip.decompress(rd(MIR, "HuggingFaceAlignment--daughter-poetry-sampler/weights.gz"))
gh = None
if gz == payload:
    gh = "the decoded page numbers"
elif gz == hb:
    gh = "our safetensors file"
else:
    try:
        gh = f"a safetensors file, {sum(r['same'] for r in match(H, read_st(gz)[0])[0])} of 31 the same"
    except Exception:
        gh = "something else"
print(f"HuggingFaceAlignment/daughter-poetry-sampler (Space): weights.gz unpacks to {len(gz):,} bytes = {gh}")
line("HuggingFaceAlignment/daughter-poetry-sampler", "spaces", "weights.gz, downloaded, unpacked", "31/31 same" if gz in (payload, hb) else gh)
print("\npublic copies found on the Hub that carry numbers, by upload time (UTC):")
for when, repo, how_, verdict in sorted(results):
    print(f"  {when[:16]}  {repo:46s} {verdict:12s} {how_}")
print(f"copies {len(results)}, with other numbers than ours {sum(v != '31/31 same' for *_, v in results)}")
print("\nnot copies of her, not compared:")
notes = {"Abduali/daughter-arabic": "fine-tuned further on Arabic by the uploader (its own steps)", "Abduali/daughter-arabic-hamasa": "fine-tuned further on Arabic by the uploader (its own steps)",
         "Abduali/EIM1-daughter": "empty, only .gitattributes", "sksq96/Daughter-600K": "another person's English model (D13), card D61", "internalstate/poeti-600k": "another person's English model (D13), card D61",
         "stdlogits/rs-lenses-daughter": "analysis files by their names, not opened", "stdlogits/neuron-lens-daughter": "analysis files by their names, not opened",
         "hugging-apps/daughter-eim1-poetry": "app without weights", "wcgw/openai-eim1-safety-case": "text about the safety case"}
listed = {r[1] for r in results}
for c in cand:
    if c.get("speaks_of_her") and c["repo"] not in listed:
        print(f"  {c['repo']:46s} {c['created'][:16]}  {notes.get(c['repo'], 'UNSORTED')}")

head("WHERE DO THE UPLOADERS' LABELS COME FROM?")
print(f"H itself: the header of our safetensors file says {json.dumps(hinfo)} — written by the uploader who made the file, not by OpenAI")
readme = rd(MIR, M_REPO, "README.md").decode()
for want in ("since inference runs entirely in your browser, the complete model weights are embedded in the page", "All 638,976 parameters are preserved byte-for-byte", "This is her oldest available checkpoint", "I only extracted and repackaged the weights"):
    print(f"mirror's README: \"{want}\" — found {want in readme}")

end = sha(rd(PROJ, "weights/daughter-eim1/model.safetensors"))
gate(end == OURS, f"gate 1, end of compare.py: H sha256 {end}; {time.time() - t0:.0f} s")
with open(os.path.join(RUN, "compare.json"), "w") as f:
    json.dump(dict(branch=B, same=n_same, differ=sum(r["differ"] for r in rows), forward_gap=gap, page_same=p_same, page_runs=len(runs), one_model=one, payload_sha=sha(payload),
                   copies=len(results), copies_other=sum(v != "31/31 same" for *_, v in results), mirror_sha=sha(mb), controls=ok), f, indent=1)
