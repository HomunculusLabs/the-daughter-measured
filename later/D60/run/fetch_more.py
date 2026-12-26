"""D60 step 0b: the other repos that claim a daughter checkpoint at a stated step but pack it in another file (rule in PREREG).

Re-posts whose LFS sha256 IS our file's sha256 are proved equal by the hash alone and are not downloaded. huggingface.co only.
"""
import hashlib
import json
import os
import sys
import time
import urllib.parse
import urllib.request

RUN = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(RUN, "mirror")
WANT = [("models", "vgel/eim1-daughter", ["daughter-step400.safetensors", "daughter-packed.f32"]),
        ("models", "hlky/daughter-eim1-hf", ["model.safetensors", "config.json"]),
        ("spaces", "HuggingFaceAlignment/daughter-poetry-sampler", ["weights.gz"])]
log = []


def say(*a):
    line = " ".join(str(x) for x in a)
    print(line, flush=True)
    log.append(line)


say("D60 fetch_more,", time.strftime("%Y-%m-%d %H:%M:%S %Z"))
bad = 0
for kind, repo, names in WANT:
    m = json.load(open(os.path.join(OUT, "meta", f"{kind}--{repo.replace('/', '--')}.json")))
    say(f"\n[{kind} {repo}] commit {m['sha']}  created {m['createdAt']}")
    for s in m["siblings"]:
        if s["rfilename"] not in names:
            continue
        url = f"https://huggingface.co/{'spaces/' if kind == 'spaces' else ''}{repo}/resolve/{m['sha']}/{urllib.parse.quote(s['rfilename'])}"
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "daughter-lane-D60 (research, read-only)"}), timeout=60) as r:
            data, host = r.read(), urllib.parse.urlparse(r.geturl()).netloc
        lfs = s.get("lfs")
        want, have = ((lfs["sha256"], hashlib.sha256(data).hexdigest()) if lfs
                      else (s["blobId"], hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()))
        good = want == have and len(data) == s["size"]
        bad += not good
        path = os.path.join(OUT, repo.replace("/", "--"), s["rfilename"])
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(data)
        say(f"  {s['rfilename']:30s} {len(data):>9,} bytes  {'sha256' if lfs else 'git id'} {have}  {'OK' if good else 'MISMATCH'}  (served by {host})")
say("gate 3, every extra file matches the Hub's hashes:", bad == 0)
with open(os.path.join(OUT, "fetch-more-log.txt"), "w") as f:
    f.write("\n".join(log) + "\n")
sys.exit(1 if bad else 0)
