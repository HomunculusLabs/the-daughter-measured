"""D60 step 0: fetch the mirror and look for other step mirrors. huggingface.co only (and the file host it redirects to).

Writes into mirror/ in this run dir. Pinned to the commit the Hub reports; every file is checked against the Hub's own hashes
(LFS files: sha256; small files: git blob id = sha1 of "blob <size>\\0" + bytes).
"""
import hashlib
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request

RUN = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(RUN, "mirror")
HUB = "https://huggingface.co"
MIRROR = "baylikestempura/daughter-step-400"
SKIP = {"sksq96/Daughter-600K", "internalstate/poeti-600k"}          # card D61
HOME = "Sauers/daughter-eim1"                                        # where our file comes from: metadata only
BORN = "2026-12-17"                                                  # nothing older can be hers
os.makedirs(OUT, exist_ok=True)
log = []


def say(*a):
    line = " ".join(str(x) for x in a)
    print(line, flush=True)
    log.append(line)


def get(url, tries=3):
    host = urllib.parse.urlparse(url).netloc
    assert host == "huggingface.co", host
    for t in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "daughter-lane-D60 (research, read-only)"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read(), urllib.parse.urlparse(r.geturl()).netloc
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404):
                return None, f"HTTP {e.code}"
            if t == tries - 1:
                raise
        except Exception:
            if t == tries - 1:
                raise
        time.sleep(3)


def save(name, data):
    path = os.path.join(OUT, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return path


def blob_id(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def meta(repo, kind="models"):
    raw, host = get(f"{HUB}/api/{kind}/{repo}?blobs=true")
    if raw is None:
        return None
    save(f"meta/{kind}--{repo.replace('/', '--')}.json", raw)
    return json.loads(raw)


def fetch_repo(repo):
    """Download every file of a model repo at its current commit, checked against the Hub's hashes."""
    d = meta(repo)
    say(f"\n[{repo}] commit {d['sha']}  created {d['createdAt']}  last modified {d['lastModified']}")
    ok = True
    for s in d["siblings"]:
        name = s["rfilename"]
        data, host = get(f"{HUB}/{repo}/resolve/{d['sha']}/{urllib.parse.quote(name)}")
        lfs = s.get("lfs")
        want, have = (lfs["sha256"], hashlib.sha256(data).hexdigest()) if lfs else (s["blobId"], blob_id(data))
        good = want == have and len(data) == s["size"]
        ok &= good
        save(f"{repo.replace('/', '--')}/{name}", data)
        say(f"  {name:16s} {len(data):>9,} bytes  {'sha256' if lfs else 'git id'} {have}  {'OK' if good else 'MISMATCH, Hub says ' + want}  (served by {host})")
    return d, ok


say("D60 fetch,", time.strftime("%Y-%m-%d %H:%M:%S %Z"))

# 1. the mirror
d, ok = fetch_repo(MIRROR)
say("gate 3, every file of the mirror matches the Hub's hashes:", ok)

# 2. other step mirrors: search the Hub's index, keep what was created since her birth and speaks of her
queries = {"models": ["daughter", "daughter step", "daughter-step", "step-400", "eim1", "eim-1", "EIM", "heart of the lake", "poeti", "女兒"],
           "datasets": ["daughter", "eim1", "eim-1"], "spaces": ["daughter", "eim1", "eim-1"]}
found = {}
for kind, qs in queries.items():
    for q in qs:
        raw, _ = get(f"{HUB}/api/{kind}?search={urllib.parse.quote(q)}&limit=500&full=true")
        rows = json.loads(raw)
        save(f"search/{kind}--{re.sub(r'[^A-Za-z0-9-]+', '_', q) or 'nv-er'}.json", raw)
        new = [r for r in rows if r.get("createdAt", "9999") >= BORN]
        for r in new:
            found.setdefault((kind, r["id"]), set()).add(q)
        say(f"search {kind:8s} '{q}': {len(rows)} hits, {len(new)} created since {BORN}")
authors = sorted({"baylikestempura", "Sauers", "hlky", "SuperLogic", "vgel", "stdlogits"})
for a in authors:
    raw, _ = get(f"{HUB}/api/models?author={a}&limit=1000&full=true")
    rows = json.loads(raw)
    new = [r for r in rows if r.get("createdAt", "9999") >= BORN]
    save(f"search/author--{a}.json", raw)
    for r in new:
        found.setdefault(("models", r["id"]), set()).add("author " + a)
    say(f"author {a}: {len(rows)} models, {len(new)} created since {BORN}")

# 3. card and file list of each candidate that could concern her
say(f"\ncandidates created since {BORN}: {len(found)}")
table = []
for (kind, repo), why in sorted(found.items()):
    m = meta(repo, kind)
    if m is None:
        table.append({"kind": kind, "repo": repo, "why": sorted(why), "gone": True})
        continue
    prefix = {"models": "", "datasets": "datasets/", "spaces": "spaces/"}[kind]
    card, _ = get(f"{HUB}/{prefix}{repo}/raw/main/README.md")
    text = (card or b"").decode("utf8", "replace")
    if card:
        save(f"cards/{kind}--{repo.replace('/', '--')}.md.txt", card)
    names = [s["rfilename"] for s in m.get("siblings", [])]
    lfs = {s["rfilename"]: [s["lfs"]["sha256"], s["lfs"]["size"]] for s in m.get("siblings", []) if s.get("lfs")}
    table.append({"kind": kind, "repo": repo, "why": sorted(why), "created": m.get("createdAt"), "files": names, "lfs": lfs,
                  "params": (m.get("safetensors") or {}).get("total"),
                  "speaks_of_her": bool(re.search(r"(?i)eim-?1|daughter|花兒|heart of the lake", repo + " " + text))})
    time.sleep(0.15)
save("candidates.json", json.dumps(table, ensure_ascii=False, indent=1).encode())
for t in table:
    if t.get("gone") or t["speaks_of_her"]:
        say(f"  {t['kind']:8s} {t['repo']:55s} {'GONE' if t.get('gone') else t['created'][:16]}  files {len(t.get('files', []))}  params {t.get('params')}")
save("fetch-log.txt", ("\n".join(log) + "\n").encode())
sys.exit(0 if ok else 1)
