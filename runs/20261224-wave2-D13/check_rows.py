"""D13 local check 2: do descriptor rows 96-127 really carry sound, as two outside readings say?
Stdlib only, read-only. Prints the strongest characters per row next to stdlogits' label for that row."""
import array
import json
import os
import re
import struct

RUN = os.path.dirname(os.path.abspath(__file__))
ST = os.path.expanduser("~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors")
raw = open(ST, "rb").read()
n = struct.unpack("<Q", raw[:8])[0]
hdr = json.loads(raw[8:8 + n])
a, z = hdr["descriptors"]["data_offsets"]
D = array.array("f")
D.frombytes(raw[8 + n:][a:z])
vocab = json.load(open(os.path.expanduser("~/Projects/daughter-eim1/config.json"), encoding="utf-8"))["vocab"]
src = open(os.path.join(RUN, "raw/neuron-lens/neuron_lens_daughter_reads.py"), encoding="utf-8").read()
block = src[src.index("DESCRIPTOR_LABELS: list[str] = ["):src.index("assert len(DESCRIPTOR_LABELS)")]
labels = re.findall(r'"([^"]+)"', block)
print("labels:", len(labels), "| rhyme rows:", sum(x.startswith("rhyme") for x in labels),
      "| initial/glide rows:", sum(x.startswith(("initial", "glide")) for x in labels),
      "| tone/punctuation rows:", sum(x.startswith("tone") or x.startswith("non-hanzi") for x in labels))
print("stdlogits' label for row 48:", labels[48])
for i in range(96, 128):
    v = D[i * 384:(i + 1) * 384]
    top = sorted(range(384), key=lambda j: -v[j])[:12]
    print(i, labels[i], "|", "".join(repr(vocab[j])[1:-1] if vocab[j] in "\n " else vocab[j] for j in top))
