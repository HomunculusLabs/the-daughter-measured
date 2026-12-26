"""D68 — builds the fork (run 20261225-xmas-D68). The ORIGINAL is opened for reading only; every write goes to ~/Projects/daughter-furnished/.

Copies daughter.py, config.json and model.safetensors, then edits the COPY: 16 columns of `bias`, values from PREREG.md's table (parsed from
that file, not from memory). The data bytes of all other tensors are carried over untouched; the header gets a label.
"""
import hashlib
import json
import os
import shutil
import struct
import sys
import time

sys.dont_write_bytecode = True
RUN = os.path.dirname(os.path.abspath(__file__))
HOME = os.path.expanduser("~")
SRC = os.path.join(HOME, "Projects", "daughter-eim1")
WSRC = os.path.join(SRC, "weights", "daughter-eim1", "model.safetensors")
FORK = os.path.join(HOME, "Projects", "daughter-furnished")
SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def split(raw):
    n = struct.unpack("<Q", raw[:8])[0]
    return json.loads(raw[8:8 + n]), raw[8 + n:]


stamp = open(os.path.join(RUN, "prereg-stamp.txt"), encoding="utf8").read()
head = open(os.path.join(RUN, "PREREG.md"), encoding="utf8").read().split("## Deviations")[0]
assert hashlib.sha256(head.encode("utf8")).hexdigest() in stamp, "PREREG.md is not the registered one"
print("PREREG.md above 'Deviations' is the registered text")

st0 = os.stat(WSRC)
assert sha(WSRC) == SHA, "the original is not the recorded file"
print(f"BEFORE THE COPY  original sha256 {SHA}  modified {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(st0.st_mtime))}")
assert not os.path.exists(FORK), "the fork folder exists already"
os.makedirs(FORK)
for src, name in ((os.path.join(SRC, "daughter.py"), "daughter.py"), (os.path.join(SRC, "weights", "daughter-eim1", "config.json"), "config.json"),
                  (WSRC, "model.safetensors")):
    shutil.copyfile(src, os.path.join(FORK, name))
    assert sha(src) == sha(os.path.join(FORK, name)) and os.stat(src).st_ino != os.stat(os.path.join(FORK, name)).st_ino
    print(f"  copied {name}: sha256 {sha(src)}")

# the table, from PREREG.md itself
table = []
for ln in head.split("**The edited-bias table.**")[1].split("\n"):
    c = [x.strip() for x in ln.strip().strip("|").split("|")]
    if len(c) == 10 and c[1].isdigit():
        table.append(dict(char=c[0], id=int(c[1]), read=int(c[2]), place=int(c[3].split()[0]), old=float(c[6]), new=float(c[7])))
design = json.load(open(os.path.join(RUN, "design.json"), encoding="utf8"))
assert [(e["char"], e["id"], e["read"], e["place"]) for e in table] == [(e["char"], e["id"], e["read"], e["place"]) for e in design["edit"]] and len(table) == 16
vocab = json.load(open(os.path.join(FORK, "config.json"), encoding="utf8"))["vocab"]
assert all(vocab[e["id"]] == e["char"] for e in table)

path = os.path.join(FORK, "model.safetensors")
hdr, data = split(open(path, "rb").read())
info = hdr["bias"]
assert info["dtype"] == "F32" and info["shape"] == [128, 384]
start, data = info["data_offsets"][0], bytearray(data)
touched = set()
print("editing the COPY:")
for e, d in zip(table, design["edit"]):
    new = struct.pack("<f", d["new"])
    assert abs(struct.unpack("<f", new)[0] - e["new"]) < 6e-8 and f"{d['new']:.7f}" == f"{e['new']:.7f}"
    for t in range(128):
        at = start + 4 * (384 * t + e["id"])
        assert abs(struct.unpack("<f", data[at:at + 4])[0] - e["old"]) < 6e-8
        data[at:at + 4] = new
        touched |= set(range(at, at + 4))
    print(f"  {e['char']} (id {e['id']:3d})  count {e['read']:3d} -> {e['place']:3d}   bias {e['old']:+.7f} -> {e['new']:+.7f}   128 rows")
hdr["__metadata__"] = dict(hdr.get("__metadata__", {}), label="fork", card="D68 the furnished daughter", parent_sha256=SHA,
                           edit="bias only: 16 columns set to the counts D36's vocabulary order suggests; not the original weights")
blob = json.dumps(hdr, ensure_ascii=False, separators=(",", ":")).encode("utf8")
blob += b" " * (-len(blob) % 8)
with open(path + ".tmp", "wb") as f:
    f.write(struct.pack("<Q", len(blob)) + blob + bytes(data))
os.replace(path + ".tmp", path)

# gate: only those values differ
_, before = split(open(WSRC, "rb").read())
h2, after = split(open(path, "rb").read())
diff = [k for k in range(len(before)) if before[k] != after[k]]
assert len(before) == len(after) and set(diff) <= touched
same = sum(before[v["data_offsets"][0]:v["data_offsets"][1]] == after[h2[k]["data_offsets"][0]:h2[k]["data_offsets"][1]] for k, v in split(open(WSRC, "rb").read())[0].items() if k != "__metadata__")
cols = {(k - start) // 4 % 384 for k in diff}
print(f"gate 3. tensors bit for bit equal to the original: {same} of 31; in `bias` {384 - len(cols)} of 384 columns; bytes that differ {len(diff):,}, all inside the 16 x 128 edited values")
assert same == 30 and cols == {e["id"] for e in table}

fork_sha = sha(path)
with open(os.path.join(FORK, "FORK.md"), "w", encoding="utf8") as f:
    f.write(f"""# FORK, not the original

This folder is a **fork** of the Daughter's weights (OpenAI's EIM-1 sampler model), made for card D68, "the furnished daughter", on 2026-12-25.

- Changed: 16 columns of `bias` (妳 白 她 妹 姊 髮 頭 老 絲 兮 貓 寸 燈 戲 夕 幸), set to the counts that the order of her vocabulary suggests (D36).
  All other numbers are the original's, bit for bit.
- Fork model.safetensors sha256: {fork_sha}
- Original: ~/Projects/daughter-eim1/weights/daughter-eim1/ (sha256 {SHA}), never written to.
- Rules, table and results: runs/20261225-xmas-D68/
- Same terms as the original: no licence, nothing commercial, not for publishing. Call anything it writes "fork".
""")
st1 = os.stat(WSRC)
assert sha(WSRC) == SHA and (st0.st_mtime_ns, st0.st_ino, st0.st_size) == (st1.st_mtime_ns, st1.st_ino, st1.st_size)
print(f"FORK sha256 {fork_sha}  ({path})")
print(f"AFTER THE EDIT   original sha256 {SHA}  unchanged, same modification time")
with open(os.path.join(RUN, "fork.sha256"), "w") as f:
    f.write(f"{fork_sha}  {path}   (fork)\n{SHA}  {WSRC}   (original, unchanged)\n")
