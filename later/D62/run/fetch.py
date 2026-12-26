"""D62 step 3 and 4: fetch the recordings from the addresses in listing.json and save them.

One at a time, original bytes, no conversion, up to 3 tries each. Every try is logged. A failure stays a gap.
Writes to Sources/report-recordings/ (new folder) and fetch.json in this folder. curl does the transfer, so status, headers and error
text are curl's own.
"""
import collections
import datetime
import hashlib
import json
import os
import re
import subprocess
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DEST = "Sources/report-recordings"
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/143.0.0.0 Safari/537.36"

rec = json.load(open(os.path.join(HERE, "listing.json")))
clash = {n for n, c in collections.Counter(r["name"] for r in rec).items() if c > 1}
os.makedirs(DEST, exist_ok=True)
log = []
for i, r in enumerate(rec, 1):
    stem, ext = os.path.splitext(r["name"])
    name = f"{stem}__{r['asset'][:6]}{ext}" if r["name"] in clash else r["name"]
    path = os.path.join(DEST, name)
    tries = []
    for t in range(1, 4):
        fd, tmp = tempfile.mkstemp(prefix="d62-", dir=os.environ.get("TMPDIR"))
        os.close(fd)
        hdr = tmp + ".hdr"
        when = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        p = subprocess.run(["curl", "-sS", "-L", "-A", UA, "--max-time", "120", "-D", hdr, "-o", tmp,
                            "-w", "%{http_code}\t%{size_download}\t%{url_effective}\t%{num_redirects}\t%{errormsg}", r["url"]],
                           capture_output=True, text=True)
        code, size, eff, redir, err = (p.stdout.split("\t") + [""] * 5)[:5]
        h = {}
        if os.path.exists(hdr):
            last = re.split(r"\r?\n\r?\n", open(hdr, encoding="latin-1").read().strip())[-1]
            for ln in last.splitlines()[1:]:
                k, _, v = ln.partition(":")
                if k.lower() in ("content-type", "content-length", "etag", "last-modified", "server", "x-cache", "age", "cache-control"):
                    h[k.lower()] = v.strip()
            os.unlink(hdr)
        got = open(tmp, "rb").read()
        os.unlink(tmp)
        ok = p.returncode == 0 and code == "200" and len(got) == int(h.get("content-length", len(got)))
        tries.append(dict(attempt=t, utc=when, status=code, curl_exit=p.returncode, error=(err or p.stderr).strip(), bytes=len(got),
                          effective_url=eff, redirects=redir, headers=h, ok=ok))
        if ok:
            break
        time.sleep(3 * t)
    row = dict(n=i, url=r["url"], asset=r["asset"], original_name=r["name"], saved_as=name if tries[-1]["ok"] else None, tries=tries)
    if tries[-1]["ok"]:
        # never overwrite: a file already there must hold the same bytes
        if os.path.exists(path):
            assert open(path, "rb").read() == got, f"{path} exists with other bytes"
        else:
            with open(path, "xb") as f:
                f.write(got)
        row["bytes"], row["sha256"] = len(got), hashlib.sha256(got).hexdigest()
    log.append(row)
    x = tries[-1]
    print(f"[{i:02d}] {r['name']:<34} status {x['status']} tries {len(tries)} bytes {x['bytes']:>9} "
          f"content-length {x['headers'].get('content-length')} type {x['headers'].get('content-type')} -> {row['saved_as']} {x['error']}", flush=True)
    time.sleep(0.5)

json.dump(log, open(os.path.join(HERE, "fetch.json"), "w"), ensure_ascii=False, indent=1)
good = [r for r in log if r["saved_as"]]
print(f"\nsaved {len(good)} of {len(log)}, {sum(r['bytes'] for r in good)} bytes; failed: {[r['original_name'] for r in log if not r['saved_as']]}")
