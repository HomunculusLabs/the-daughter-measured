"""D60 verify: the headline numbers again with separate code (no torch, no shared functions), then every number and quote of the index line
against output.txt. Prints PASS or FAIL per check; the last line is ALL PASS only if nothing failed.
"""
import array
import base64
import gzip
import hashlib
import json
import math
import os
import re
import sys
import zipfile
from html.parser import HTMLParser

RUN = os.path.dirname(os.path.abspath(__file__))
HOME = os.path.expanduser("~")
W = HOME + "/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors"
SRC = HOME + "/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Sources/"
MIR = RUN + "/mirror/"
OURS = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
fails = 0


def check(ok, what):
    global fails
    fails += not ok
    print(("PASS  " if ok else "FAIL  ") + what)


def h(path_or_bytes):
    b = path_or_bytes if isinstance(path_or_bytes, bytes) else open(path_or_bytes, "rb").read()
    return hashlib.sha256(b).hexdigest()


def text(p):
    return open(p, encoding="utf8").read()


out = text(RUN + "/output.txt")

# 1. files
check(h(W) == OURS, "weights sha256 at the start of verify: " + h(W))
check(h(SRC + "weights/model.safetensors") == OURS, "vault copy has the same sha256")
stamp = text(RUN + "/prereg-stamp.txt")
check(h(RUN + "/PREREG-as-registered.md") in stamp, "PREREG-as-registered.md has the stamped sha256")
reg, now = text(RUN + "/PREREG-as-registered.md"), text(RUN + "/PREREG.md")
body = reg[:reg.index("## Deviations")]
check(now.startswith(body), "PREREG.md: everything above Deviations is unchanged since registration")
t_reg = re.search(r"\d\d:\d\d:\d\d", stamp).group()
t_get = re.search(r"\d\d:\d\d:\d\d", text(MIR + "fetch-log.txt")).group()
check(t_reg < t_get, f"registered {t_reg}, first download {t_get}")

# 2. the mirror against our file, bytes only
raw = open(W, "rb").read()
n = int.from_bytes(raw[:8], "little")
head = json.loads(raw[8:8 + n])
head.pop("__metadata__")
ours = {k: raw[8 + n + v["data_offsets"][0]:8 + n + v["data_offsets"][1]] for k, v in head.items()}
with zipfile.ZipFile(MIR + "baylikestempura--daughter-step-400/daughter.npz") as z:
    theirs = {}
    for name in z.namelist():
        d = z.read(name)
        theirs[name.removesuffix(".npy")] = d[10 + int.from_bytes(d[8:10], "little"):]
same = sum(theirs.get(k) == v for k, v in ours.items())
check(set(ours) == set(theirs) and len(ours) == 31, "same 31 tensor names in both files")
check(same == 31, f"{same} of 31 tensors have the same bytes")
check(sum(map(len, ours.values())) == 638976 * 4, "together 638,976 float32 numbers")
api = json.load(open(MIR + "meta/models--baylikestempura--daughter-step-400.json"))
lfs = [s["lfs"]["sha256"] for s in api["siblings"] if s.get("lfs")][0]
old = json.load(open(SRC + "huggingface/baylikestempura--daughter-step-400__api.json"))
check(h(MIR + "baylikestempura--daughter-step-400/daughter.npz") == lfs, "downloaded npz has the Hub's LFS sha256 " + lfs[:16])
check(old["sha"] == api["sha"], "the mirror is still at the commit that the vault archived: " + api["sha"][:12])

# 3. the sampler page
pg = text(SRC + "sampler/sampler-page.html")
check(pg.count("const packed = '") == 1 and pg.count("const meta = ") == 1, "one weight blob and one table in the page")
blob = base64.b64decode(pg.split("const packed = '")[1].split("'")[0])
order = [w[0] for w in json.loads(pg.split("const meta = ")[1].split(";\nconst packed")[0])["weights"]]
check(b"".join(ours[k] for k in order) == blob, "our tensors in the page's order are the blob, byte for byte")
theirs_say = [s["lfs"]["sha256"] for s in json.load(open(MIR + "meta/models--vgel--eim1-daughter.json"))["siblings"] if s["rfilename"] == "daughter-packed.f32"][0]
check(h(blob) == theirs_say, "vgel's hash of the unpacked page numbers (Hub metadata) is the one I get: " + theirs_say[:16])
check(h(blob) in text(SRC + "x-posts-d13/3r15py/README.md"), "3r15py's README gives the same hash")
check(len(re.findall(r"Step&nbsp;400", pg)) == 1, "“Step 400” stands once in the page")

# 4. the other copies
metas = {f: json.load(open(MIR + "meta/" + f)) for f in os.listdir(MIR + "meta")}
byhash = sorted(m["id"] for m in metas.values() for s in m.get("siblings", []) if (s.get("lfs") or {}).get("sha256") == OURS)
check(byhash == ["Ozeg/daughter-eim1", "Sauers/daughter-eim1", "SuperLogic/daughter-eim1", "leonsarmiento/daughter-eim1-mlx"], f"{len(byhash)} repos carry our very file: {byhash}")
vg = [s["lfs"]["sha256"] for s in metas["models--vgel--eim1-daughter.json"]["siblings"] if s["rfilename"] == "daughter-step400.safetensors"][0]
tw = [s["lfs"]["sha256"] for s in metas["spaces--hugging-apps--eim1-daughter.json"]["siblings"] if s["rfilename"] == "daughter-step400.safetensors"][0]
check(vg == tw, "hugging-apps/eim1-daughter carries vgel's file")


def parts(b):
    k = int.from_bytes(b[:8], "little")
    j = json.loads(b[8:8 + k])
    j.pop("__metadata__", None)
    return {a: (v["shape"], b[8 + k + v["data_offsets"][0]:8 + k + v["data_offsets"][1]]) for a, v in j.items()}


v = parts(open(MIR + "vgel--eim1-daughter/daughter-step400.safetensors", "rb").read())
check({k: b for k, (_, b) in v.items()} == ours, "vgel: 31 tensors with our names and bytes")
hl = parts(open(MIR + "hlky--daughter-eim1-hf/model.safetensors", "rb").read())


def turned(shape, b):
    """The transpose, by hand."""
    a, (r, c) = array.array("f", b), shape
    return array.array("f", (a[i * c + j] for j in range(c) for i in range(r))).tobytes()


bag = sorted(h(turned(s, b) if s == [384, 128] else b) for s, b in hl.values())
check(bag == sorted(h(b) for b in ours.values()), "hlky: the same 31 tensors once its three 384x128 tables are turned back")
check(gzip.decompress(open(MIR + "HuggingFaceAlignment--daughter-poetry-sampler/weights.gz", "rb").read()) == blob, "HuggingFaceAlignment Space: weights.gz unpacks to the blob")
check("copies 9, with other numbers than ours 0" in out, "output.txt counts 9 copies = 4 with our file + mirror, vgel, its twin, hlky, the Space")


# 5. OpenAI's sentences, read with an HTML parser
class Text(HTMLParser):
    def __init__(self):
        super().__init__()
        self.t, self.skip = [], 0

    def handle_starttag(self, tag, a):
        self.skip += tag in ("script", "style")

    def handle_endtag(self, tag):
        self.skip -= tag in ("script", "style")

    def handle_data(self, d):
        if not self.skip:
            self.t.append(d)


def flat(s):
    return re.sub(r"\s+", "", s)


p = Text()
rep = text(SRC + "openai/openai-retrospective.html")
p.feed(rep)
art = flat("".join(p.t))
for s in ("In the wedding game, players could talk to one of these models at five different “ages”. Each age corresponded to a checkpoint from the same training run.",
          "We examined the oldest version available in the game, the checkpoint saved after 400 training steps. It had 638,976 parameters",
          "described successive training checkpoints as different “ages.”", "They assigned the first checkpoint produced by the team’s software an age of just over a month.",
          "at five different “ages,” each corresponding to a different stage of training.", "we’ve made the model they later used in their wedding game (see §1.7) available for interactive sampling.",
          "finding that the best reduced the estimated encoding length from 44 bits with equally likely characters to 34.5 bits, a 22% reduction."):
    check(flat(s) in art, "in the article: “" + s[:95] + ("…" if len(s) > 95 else "") + "”")
hidden = "in arithmetic codes (~38 bits at age 我我我, 44 in uniform prior, 35 in 開花)."
note = text(SRC + "openai/OpenAI retrospective - messages embedded in the page.md")
ln = [x for x in note.split("\n") if hidden in x]
check(len(ln) == 1 and "◆" in ln[0] and flat(hidden) not in art and rep.count(hidden) == 1, "Turing's line on 我我我 and 開花 is in the page's data once, marked hidden in the archiver's note, and not in the article")
check(rep.count("The agents described training progress as the girl’s age.") >= 1, "“The agents described training progress as the girl’s age.” is in the page's data")
steps = set(re.findall(r"(?i)\b\d[\d,]* (?:training )?steps?\b", " ".join(p.t)))
check(steps == {"400 training steps"}, f"the only step count in the article: {steps}")

# 6. the census and the arithmetic
bias = array.array("f", ours["bias"])[:384]
vocab = json.load(open(os.path.dirname(W) + "/config.json", encoding="utf8"))["vocab"]
cnt = {c: round(math.exp(x - min(bias))) - 1 for c, x in zip(vocab, bias)}
check(cnt["~"] == 1689 and sum(cnt.values()) == 57330, f"census: {cnt['~']:,} poems, {sum(cnt.values()):,} characters with the marks")
check(638976 - sum(len(ours[k]) // 4 for k in ("descriptors", "bias", "position.0", "position.1", "position.2")) == 491520, "638,976 minus the five frozen tables = 491,520 trainable")
check(400 * 8 * 128 == 409600 and f"{409600 / 57330:.2f}" == "7.14", "400 x 8 x 128 = 409,600 = 7.14 times 57,330")
check(f"{(44 - 38) / (44 - 34.5):.2f}" == "0.63" and 44 / 11 == 4, "ladder: 44 bits / 11 words = 4 bits each; 6 of 9.5 bits = 0.63")
with gzip.open(os.path.dirname(RUN) + "/20261225-wave7-D53/poems.jsonl.gz", "rt", encoding="utf8") as f:
    poems = [json.loads(x) for x in f]
c = sum("我我我" in x for x in poems)
check(f"我我我: {c:,} ({c / len(poems):.3%})" in out and len(poems) == 290000, f"我我我 in {c:,} of {len(poems):,} poems")

# 7. output.txt and the index line
check(not re.search(r"Traceback|NOT FOUND|UNSORTED|GATE FAILED|MISMATCH|NO MATCH", out), "output.txt has no failed gate, no missing quote, nothing unsorted")
for g in ("gate 1. H, the lane's file", "gate 1. V, the vault copy", "gate 2. the archived sampler page", "gate 3. M, the mirror's daughter.npz", "gate 4. npz reader", "gate 5. stock forward()",
          "the comparison can tell every branch of the tree apart", "gate 1, end of compare.py", "gate 1, end: weights"):
    check(len(re.findall(r"^OK   " + re.escape(g), out, re.M)) == 1, "output.txt, OK line for: " + g)
check(out.count("matches the Hub's hashes: True") == 2 and "hashes: False" not in out and not re.search(r"^FAIL ", out, re.M),
      "both fetch logs end with gate 3 True, and no line of output.txt starts with FAIL")
check("“The public daughter is the step-400 checkpoint”: SUPPORTED" in out, "verdict line in output.txt: SUPPORTED")
idx = text(RUN + "/index_line.txt")
core = idx.split("]] ", 1)[1].replace("runs/20261225-xmas-D60", "").replace("baylikestempura/daughter-step-400", "")
for x in sorted(set(re.findall(r"\d[\d,.]*\d|\d", core)), key=lambda s: (len(s), s)):
    check(re.search(r"(?<![\d.,])" + re.escape(x) + r"(?![\d]|[.,]\d)", out) is not None, "index line, number " + x)
for q in re.findall(r"“([^”]+)”", core):
    check(flat(q) in flat(out.replace("&nbsp;", " ")), "index line, quote “" + q + "”")
check(idx.count("\n") == 1 and idx.startswith("- 2026-12-25 [["), "index line is one line in the lane's form")
check(text(RUN + "/poem.txt") == text(os.path.dirname(RUN) + "/20261225-wave7-D52/poem.txt"), "poem.txt is seed 20261225, the same text as D52's")
check(h(W) == OURS, "weights sha256 at the end of verify: " + h(W))
print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(bool(fails))
