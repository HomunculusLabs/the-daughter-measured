"""D13 local checks of third-party claims. Stdlib only, read-only on the weights, no downloads.

A. Is the sampler page still the one on file, and does its blob equal our weights?
B. Does 3r15py's published hash of the on-chain weights match the page's blob?
C. Does baylikestempura's daughter.npz hold the same tables? (rebuild the .npz here, compare with the
   Hub's LFS sha256, then with the CRC-32s in the Hub file's zip directory; the file itself is not downloaded)
D. Which 147,456 numbers can be the frozen ones? (shape arithmetic from the page's metadata)
E. Descriptor row 48: does it tag the agents' names, as the "Neon" screenshot says?
F. Can she read "hi", the prompt OpenAI used for its theme count?
"""
import array
import base64
import hashlib
import io
import itertools
import json
import math
import os
import re
import struct
import sys
import zipfile

RUN = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(RUN, "raw")
ST = os.path.expanduser("~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors")


def sha(b):
    return hashlib.sha256(b).hexdigest()


page = open(os.path.join(RAW, "sampler-page.html"), "rb").read()
html = page.decode("utf-8")
print("A. sampler page sha256 now :", sha(page))
print("   sha256 on file (Hub card): b64b573c6baa96f0747d6fc91ed2f5b1c61607dc2dd4b3ad92ce6932bc476982")
print("   same:", sha(page) == "b64b573c6baa96f0747d6fc91ed2f5b1c61607dc2dd4b3ad92ce6932bc476982")
meta = json.JSONDecoder().raw_decode(html[html.index("const meta = ") + len("const meta = "):])[0]
packed = re.search(r"const packed = '([A-Za-z0-9+/=]+)'", html).group(1)
blob = base64.b64decode(packed)
print("   page config:", json.dumps(meta["c"]))
print("   tables on the page:", len(meta["weights"]), "| bytes in blob:", len(blob), "| floats:", len(blob) // 4)
print("   base64 blobs of 400+ chars on the page:", len(re.findall(r"[A-Za-z0-9+/=]{400,}", html)))

raw = open(ST, "rb").read()
n = struct.unpack("<Q", raw[:8])[0]
hdr = json.loads(raw[8:8 + n])
data = raw[8 + n:]
print("   our safetensors sha256:", sha(raw))
# the page stores tables back to back in meta order; compare table by table with our file
off, same = 0, 0
tables = {}
for name, (r, c) in meta["weights"]:
    size = r * c * 4
    b = blob[off:off + size]
    off += size
    tables[name] = (r, c, b)
    a, z = hdr[name]["data_offsets"]
    same += (b == data[a:z] and hdr[name]["shape"] == [r, c])
print("   tables byte-identical to our file:", same, "of", len(meta["weights"]), "| leftover blob bytes:", len(blob) - off)

print()
print("B. sha256 of the page's unpacked weights :", sha(blob))
claimed = re.search(r"Unpacked weights \| `([0-9a-f]{64})`", open(os.path.join(RAW, "3r15py", "README.md")).read()).group(1)
print("   3r15py README, 'Unpacked weights'     :", claimed)
print("   match:", sha(blob) == claimed)

print()
lfs = [s for s in json.load(open(os.path.join(RAW, "hf-api-baylikestempura.json")))["siblings"]
       if s["rfilename"] == "daughter.npz"][0]
buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
    for name, (r, c, b) in tables.items():
        d = "{'descr': '<f4', 'fortran_order': False, 'shape': (%d, %d), }" % (r, c)
        pad = 64 - (10 + len(d) + 1) % 64
        pad = 0 if pad == 64 else pad
        h = (d + " " * pad + "\n").encode("latin1")
        with z.open(name + ".npy", "w", force_zip64=True) as f:
            f.write(b"\x93NUMPY\x01\x00" + struct.pack("<H", len(h)) + h)
            f.write(b)
npz = buf.getvalue()
print("C. rebuilt .npz bytes:", len(npz), "| Hub says:", lfs["size"], "| same sha256:", sha(npz) == lfs["lfs"]["sha256"])
# The Hub file's zip directory (last bytes of the file, fetched with a Range request) lists a CRC-32
# for every table. Compare those with CRC-32s of our own tables written as .npy.
tail = open(os.path.join(RAW, "bayli-npz-tail.bin"), "rb").read()
remote, i = {}, tail.find(b"PK\x01\x02")
order = []
while i >= 0 and tail[i:i + 4] == b"PK\x01\x02":
    crc, csize, usize, ln, lx, lc = struct.unpack("<IIIHHH", tail[i + 16:i + 34])
    nm = tail[i + 46:i + 46 + ln].decode()
    remote[nm] = (crc, usize)
    order.append(nm[:-4])
    i += 46 + ln + lx + lc
local = {}
with zipfile.ZipFile(io.BytesIO(npz)) as z:
    for inf in z.infolist():
        local[inf.filename] = (inf.CRC, inf.file_size)
print("   tables listed in the Hub file's zip directory:", len(remote), "| same names as the page:", set(remote) == set(local))
print("   tables with the same CRC-32 and size as ours:", sum(remote.get(k) == v for k, v in local.items()), "of", len(local))
print("   same table order:", order == list(tables))

print()
sizes = {k: r * c for k, (r, c, _) in tables.items()}
total = sum(sizes.values())
frozen = total - 491520
print("D. total", total, "| trainable per page 491520 | frozen", frozen, "=", frozen // 49152, "x 49152")
blocks = {k: sizes[k] for k in ("descriptors", "bias", "input.word", "output.word")}
blocks["position.0+1+2"] = sizes["position.0"] + sizes["position.1"] + sizes["position.2"]
print("   blocks of 49152:", [k for k, v in blocks.items() if v == 49152])
for combo in itertools.combinations(blocks, 3):
    if sum(blocks[k] for k in combo) == frozen:
        print("   fits:", " + ".join(combo))

print()
vocab = list(meta["page"])
r, c, b = tables["descriptors"]
D = array.array("f")
D.frombytes(b)
row = lambda i: D[i * c:(i + 1) * c]


def levels(v):
    return sorted(set(round(x, 6) for x in v))


names = {  # Chinese names in the report's section 4.3 table (saved in raw/openai-report-fulltext.txt)
    "Lead": "聲", "Averroes": "影", "Beauvoir": "梨", "Bohr": "枝", "Copernicus": "衣", "Darwin": "紙",
    "Faraday": "歌", "Fermat": "答", "Hilbert": "返", "Hooke": "月", "Hume": "暖", "Laplace": "樂",
    "Linnaeus": "等", "Popper": "盈", "Russell": "聽", "Turing": "玉", "Volta": "點"}
rep = open(os.path.join(RAW, "openai-report-fulltext.txt"), encoding="utf-8").read()
tab = rep[rep.index("4.3 The agents’ many names\nWe use"):rep.index("4.4.1 Building a shared dictionary")]
assert all(f"“{ch}”" in tab for ch in names.values()), "name table changed"
print("E. agents with a Chinese name in the report's table:", len(names),
      "| of those, in her vocabulary:", sum(ch in vocab for ch in names.values()))
v = row(48)
lv = levels(v)
hi = max(v)
on = [vocab[i] for i in sorted(range(c), key=lambda i: -v[i]) if v[i] > (min(v) + hi) / 2]
print("   row 48 distinct values:", len(lv), lv[:6], "| on:", len(on), "".join(on))
shot = "盈點藍名音返枝橋暖星花衣梨候白答"
print("   characters listed in the screenshot:", len(shot), "| of those on in row 48:", sum(ch in on for ch in shot))
print("   on in row 48 but not listed in the screenshot:", "".join(ch for ch in on if ch not in shot) or "none")
have = [k for k, ch in names.items() if ch in on]
print("   agents whose main Chinese name is on in row 48:", len(have), "of", len(names), have)
p = sum(math.comb(17, k) * math.comb(c - 17, len(on) - k) for k in range(len(have), 18)) / math.comb(c, len(on))
print("   chance of %d or more names among %d characters drawn at random from %d: %.1e" % (len(have), len(on), c, p))
alt = {"Darwin": "藍", "Linnaeus": "候"}
print("   adding the other names in the same table (Darwin 藍, Linnaeus 候):", len(set(have) | {k for k, ch in alt.items() if ch in on}), "of", len(names))
print("   agents whose main Chinese name is off:", [(k, names[k]) for k in names if k not in have])
best = sorted(((sum(1 for ch in names.values() if row(i)[vocab.index(ch)] > (min(row(i)) + max(row(i))) / 2),
                -sum(1 for x in row(i) if x > (min(row(i)) + max(row(i))) / 2), i) for i in range(96)), reverse=True)[:6]
print("   rows 0-95 that switch on the most of the 17 names (names on, characters on, row):",
      [(a, -b_, i) for a, b_, i in best])

print()
print("F. 'h' in her vocabulary:", "h" in vocab, "| 'i' in her vocabulary:", "i" in vocab,
      "| any Latin letter:", any(ch.isascii() and ch.isalpha() for ch in vocab), "| vocabulary size:", len(vocab))
sys.exit(0)
