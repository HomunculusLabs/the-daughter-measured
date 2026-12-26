"""Read the archived OpenAI pages. Used by analyze.py only; verify.py has its own code.

Three depths in the retrospective's HTML, from open to buried:
  text  - rendered text nodes
  label - only in aria-label attributes (the chart dots' hover / screen-reader text)
  data  - only in the page's embedded script data (React flight rows, or a gzip blob inside it)
"""
import base64, gzip, html, json, re
from html.parser import HTMLParser

SRC = ("~/Documents/Main Vault/50-59 Action/50 - Active Projects/"
       "Daughter EIM1/Sources/")
FILES = {
    "A": "openai/openai-retrospective.html",
    "A-note": "openai/OpenAI retrospective - messages embedded in the page.md",
    "A-text": "openai/OpenAI retrospective - a sonnet for another machine.md",
    "B": "sampler/sampler-page.html",
    "B-js": "sampler/translation.js",
    "B-css": "sampler/bilingual.css",
    "B-notice": "sampler/mt/NOTICE.txt",
    "C": "openai/openai-incident-report.html",
}


def read(key):
    return open(SRC + FILES[key], encoding="utf8").read()


class Page(HTMLParser):
    BLOCK = {"p", "div", "li", "br", "td", "tr", "figcaption", "blockquote", "pre",
             "h1", "h2", "h3", "h4", "h5", "button", "span"}

    def __init__(self, text):
        super().__init__(convert_charrefs=True)
        self.skip, self.text, self.labels = [], [], []
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript", "template"):
            self.skip.append(tag)
        for k, v in attrs:
            if v and k in ("aria-label", "alt", "title", "placeholder"):
                self.labels.append((k, tag, v))
        if tag in self.BLOCK:
            self.text.append("\n")

    def handle_endtag(self, tag):
        if self.skip and tag == self.skip[-1]:
            self.skip.pop()

    def handle_data(self, data):
        if not self.skip:
            self.text.append(data)


def flight_rows(page):
    """The page's data stream: rows 'id:json' or 'id:T<hex length>,text'."""
    parts = []
    for m in re.finditer(r"self\.__next_f\.push\((\[.*?\])\)</script>", page, re.S):
        a = json.loads(m.group(1))
        if len(a) > 1 and isinstance(a[1], str):
            parts.append(a[1])
    b, i, rows = "".join(parts).encode("utf8"), 0, {}
    while i < len(b):
        j = b.find(b":", i)
        if j < 0:
            break
        rid = b[i:j].decode("utf8", "replace")
        if b[j + 1:j + 2] == b"T":
            k = b.find(b",", j)
            n = int(b[j + 2:k], 16)
            rows[rid] = ("T", b[k + 1:k + 1 + n].decode("utf8"))
            i = k + 1 + n
        else:
            k = b.find(b"\n", j)
            k = len(b) if k < 0 else k
            rows[rid] = ("J", b[j + 1:k].decode("utf8"))
            i = k + 1
    return rows


def components(rows):
    """name -> data of every WeddingTimeline / WeddingFigure / reader component."""
    out = {}

    def walk(x):
        if isinstance(x, list):
            if len(x) == 4 and x[0] == "$" and isinstance(x[3], dict) and "data" in x[3]:
                data = x[3]["data"]
                name = data.get("figure") if isinstance(data, dict) else None
                out[name or x[3].get("reactComponent")] = data
            for y in x:
                walk(y)
        elif isinstance(x, dict):
            for y in x.values():
                walk(y)

    for kind, value in rows.values():
        if kind == "J" and value[:1] in "[{":
            walk(json.loads(value))
    return out


def fable(page):
    """'While we wait', the interactive story: gzip + base64 inside the page data."""
    blobs = re.findall(r"H4sI[A-Za-z0-9+/=]{1000,}", page)
    return [json.loads(gzip.decompress(base64.b64decode(b)).decode("utf8")) for b in blobs]


def deref(value, rows):
    """'$165' in the data points to a text row."""
    if isinstance(value, str) and re.fullmatch(r"\$[0-9a-f]+", value) and value[1:] in rows:
        return rows[value[1:]][1]
    return value


def clock(minute):
    s = int(minute * 60 + 1e-6)          # cut, not rounded: this gives the times the page prints itself
    return f"{s // 3600 % 24:02d}:{s // 60 % 60:02d}:{s % 60:02d}"


def items():
    """Every text the page's data separates, with who, when and where."""
    A = read("A")
    rows = flight_rows(A)
    comp = components(rows)
    out = []

    def add(iid, group, where, agent, when, channel, text, note=""):
        out.append(dict(id=iid, group=group, where=where, agent=agent or "?", when=when,
                        channel=channel, text=html.unescape(text), note=note))

    timeline = comp["WeddingTimeline"]["events"]
    n = 0
    for e in timeline:
        if e.get("text") and e["type"] != "addArtifact":
            n += 1
            kind = {"addBoardMessage": "message board", "addUserMessage": "employee",
                    "addAgentReply": "to the employee", "addNote": "note",
                    "endSession": "OpenAI"}.get(e["type"], e["type"])
            add(f"M{n:03d}", "message", "A data: session explorer (WeddingTimeline)",
                e.get("speaker"), e["timestamp"][5:19].replace("T", " "),
                kind + (f" / {e['kind']}" if e.get("kind") else ""), e["text"])
    n = 0
    stamp = {e["sourceId"]: e["timestamp"][5:19].replace("T", " ") for e in timeline if e.get("timestamp")}
    posted = {e["sourceId"] for e in timeline if e["type"] == "addBoardMessage"}
    for e in timeline:
        for it in e.get("items", []) if e["type"] == "addArtifact" else []:
            if it.get("content"):
                n += 1
                add(f"W{n:02d}", "work", "A data: works in the session explorer",
                    e.get("author"), stamp[e["sourceId"]], f"{it.get('source')} '{it.get('title')}'" + (", a board post" if e["sourceId"] in posted else ""),
                    deref(it["content"], rows))
    for fig, code in (("drift", "D"), ("flags", "P"), ("encoded", "C")):
        n = 0
        for key, lst in comp[fig]["values"]["excerpts"].items():
            for q in lst:
                n += 1
                add(f"{code}{n:03d}", "excerpt", f"A data: chart '{fig}'", q.get("agent"),
                    q.get("time"), q.get("channel"), q["text"])
    # chart 'reasons': one dot per agent, minute and reason; the same message can be cut several ways
    R = comp["reasons"]["values"]
    seen = {}
    for r in R["rows"]:
        for ti, lst in enumerate(r["times"]):
            for q in lst:
                k = (r["agent"], round(q["minute"], 4))
                seen.setdefault(k, dict(source=q["source"], cuts=[], reasons=[]))
                if q["quote"] not in seen[k]["cuts"]:
                    seen[k]["cuts"].append(q["quote"])
                seen[k]["reasons"].append(R["reasons"][ti])
    dots = sum(len(l) for r in R["rows"] for l in r["times"])
    for e in R["events"]:
        for q in e["excerpts"]:
            k = (q["agent"], round(q["minute"], 4))
            seen.setdefault(k, dict(source=q["source"], cuts=[], reasons=["(event line)"]))
            if q["quote"] not in seen[k]["cuts"]:
                seen[k]["cuts"].append(q["quote"])
    for n, ((agent, minute), s) in enumerate(sorted(seen.items(), key=lambda t: t[0][1]), 1):
        cuts = [c for c in s["cuts"] if not any(c != o and c in o for o in s["cuts"])]
        add(f"R{n:03d}", "reason", "A labels: chart 'Why agents said they trained their daughter'",
            agent, clock(minute), s["source"], "\n".join(cuts),
            "; ".join(sorted(set(s["reasons"]))))
    # OpenAI's own sentences behind the event marks of two charts
    n = 0
    for e in R["events"]:
        n += 1
        add(f"N{n:03d}", "openai", "A labels: event marks of the chart 'Why agents said they trained their daughter'", "OpenAI",
            "12-18 " + clock(e["minute"]), f"event '{e['name']}'", e["summary"])
    return A, rows, comp, out, dots


def norm(x):
    return "".join(c.lower() for c in x if c.isalnum())


def lines(text):
    """The lines of an item without OpenAI's own [brackets] and cuts."""
    out = []
    for l in re.sub(r"\*", "", text).split("\n"):
        l = norm(re.sub(r"\[…\]|\[\.\.\.\]", "", l))
        if l:
            out.append(l)
    return out


def pieces(text):
    """Lines cut further at every [bracket] and […]."""
    out = []
    for l in re.sub(r"\*", "", text).split("\n"):
        for f in re.split(r"\[[^\]]*\]", l):
            f = norm(f)
            if len(f) >= 4:
                out.append(f)
    return out or lines(text)
