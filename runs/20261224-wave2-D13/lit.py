"""Search/fetch helpers for D13. Every call is logged to searches.txt (query or URL, time,
result URLs). Page bodies and API responses go to raw/. GET only."""
import datetime
import hashlib
import json
import os
import re
import subprocess

RUN = "/home/t3rpz/.hermes/profiles/maple/cron/daughter-lane/runs/20261224-wave2-D13"
LOG = os.path.join(RUN, "searches.txt")
RAW = os.path.join(RUN, "raw")
UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/141.0.0.0 Safari/537.36")


def now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def log(text):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(text.rstrip("\n") + "\n")


def slug(s, n=70):
    return re.sub(r"[^A-Za-z0-9]+", "-", s).strip("-")[:n] or hashlib.sha1(s.encode()).hexdigest()[:12]


def save(name, data):
    path = os.path.join(RAW, name)
    mode = "wb" if isinstance(data, bytes) else "w"
    kw = {} if mode == "wb" else {"encoding": "utf-8"}
    with open(path, mode, **kw) as f:
        f.write(data)
    return path


def fetch(url, name=None, timeout=60, headers=None, note=""):
    """GET a URL with curl, save the body, log status, size and sha256."""
    name = name or slug(url) + ".txt"
    path = os.path.join(RAW, name)
    cmd = ["curl", "-sL", "-m", str(timeout), "-A", UA, "-w", "%{http_code} %{url_effective} %{content_type}",
           "-o", path]
    for h in headers or []:
        cmd += ["-H", h]
    cmd.append(url)
    p = subprocess.run(cmd, capture_output=True, text=True)
    meta = p.stdout.strip()
    body = b""
    if os.path.exists(path):
        with open(path, "rb") as f:
            body = f.read()
    sha = hashlib.sha256(body).hexdigest()
    status = meta.split(" ")[0] if meta else f"curl-exit-{p.returncode}"
    log(f"[{now()}] FETCH {url}\n    status={status} bytes={len(body)} sha256={sha} saved=raw/{name}"
        + (f"\n    effective={meta}" if meta else "") + (f"\n    note={note}" if note else ""))
    return status, body, path


def log_search(engine, query, results, note=""):
    lines = [f"[{now()}] SEARCH engine={engine} query={query!r} results={len(results)}"
             + (f" note={note}" if note else "")]
    for r in results:
        lines.append(f"    - {r.get('url','')} | {(r.get('title') or '')[:140]}")
    log("\n".join(lines))
    save(f"search-{slug(engine, 12)}-{slug(query, 50)}-{hashlib.sha1((engine+query).encode()).hexdigest()[:6]}.json",
         json.dumps({"engine": engine, "query": query, "time": now(), "results": results},
                    ensure_ascii=False, indent=1))


def J(name):
    with open(os.path.join(RAW, name), encoding="utf-8") as f:
        return json.load(f)


def clean(s):
    import html as _h
    return re.sub(r"<[^>]+>", " ", _h.unescape(s or "")).replace("\n", " ")


def F(job):
    st, body, path = fetch(job[0], job[1])
    return st, len(body), job[1]


def S(q, limit=10, note=""):
    """Agent web_search, logged."""
    from hermes_tools import web_search
    try:
        r = web_search(q, limit=limit)
        res = (r.get("data") or {}).get("web") or []
        log_search("web_search", q, res, note=note)
        return q, res, None if res else r
    except Exception as e:
        log(f"[{now()}] SEARCH engine=web_search query={q!r} ERROR {e!r}")
        return q, [], repr(e)


def X(url, name, limit=400000):
    """Agent web_extract, logged; returns text."""
    from hermes_tools import web_extract
    try:
        r = web_extract([url], char_limit=limit)["results"][0]
        c = r.get("content") or ""
        save(name, c)
        log(f"[{now()}] EXTRACT {url}\n    chars={len(c)} error={r.get('error')} saved=raw/{name}")
        return c, r.get("error"), r.get("title")
    except Exception as e:
        log(f"[{now()}] EXTRACT {url} ERROR {e!r}")
        return "", repr(e), None


def XX(u):
    c, e, t = X(u[0], u[1])
    return u, len(c), e, t


def rd(name):
    with open(os.path.join(RAW, name), encoding="utf-8", errors="replace") as f:
        return f.read()


def kw(text, pat, w=220, maxn=12):
    hits = [m.start() for m in re.finditer(pat, text, re.I)]
    print(f"--- /{pat}/ hits={len(hits)}")
    last, n = -10 ** 9, 0
    for i in hits:
        if i - last < w:
            continue
        print("   @", i, text[max(0, i - w):i + w].replace("\n", " "))
        last = i
        n += 1
        if n >= maxn:
            break


def oembed(user, id_):
    """X's documented public embed API: text, author and date of one public post."""
    post = f"https://x.com/{user}/status/{id_}"
    st, b, p = fetch(f"https://publish.x.com/oembed?url={post}&omit_script=1", f"x-oembed-{id_}.json",
                     note=f"X post {post} via oEmbed")
    try:
        d = json.loads(b)
        return post, d.get("author_name"), clean(d.get("html"))
    except Exception as e:
        return post, None, f"{st} {len(b)} {e!r}"
