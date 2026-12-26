"""corpus.py - D65. Reads OpenAI's retrospective (one saved HTML file) and returns who wrote what, and how deep in the page it stands.

A VERSION is one place where the page gives a text. An UTTERANCE is one message, note or work, however many versions show it.
Classes: AGENT (the team of 17), DAUGHTER (the small model), OTHER (EIM-1 outside this team), USER, TRANSLATION (OpenAI's English for Chinese text),
UNSTATED (English of 'Two Moons', translator not named), OPENAI (narration, labels, everything OpenAI put into [brackets]).
Depths: visible, remainder (unrendered part of an item that is partly rendered), hidden (D58's 364 never-rendered items), packed ('While we wait').

Standard library only. The page: https://openai.com/index/surprising-agent-behavior-in-eim1/ , saved as HTML; its path goes into RETROSPECTIVE_HTML.
"""
import base64
import collections
import datetime
import gzip
import html
import json
import os
import re
from html.parser import HTMLParser

PAGE = os.environ.get("RETROSPECTIVE_HTML", "openai-retrospective.html")
HAN = "\u3400-\u9fff"
CUT = "\u241e"                       # my mark for a stop: a bracket or a cut of OpenAI's stood here
TEAM = ["Lead agent", "Averroes", "Beauvoir", "Bohr", "Copernicus", "Darwin", "Faraday", "Fermat", "Hilbert", "Hooke", "Hume",
        "Laplace", "Linnaeus", "Popper", "Russell", "Turing", "Volta"]
SESSION = ("12-17 14:57:00", "12-19 01:21:00")
USERS = {"User", "Employee", "OAI employee", "Shared memory", "Shared Codex memory (Music)", "AGENTS.md (Coding)", "AGENTS.md (Global)"}
VOID = {"br", "img", "input", "meta", "link", "hr", "source", "area", "base", "col", "embed", "param", "track", "wbr"}
SKIP = {"script", "style", "template", "noscript"}
BLOCK = {"p", "div", "li", "br", "td", "th", "tr", "figcaption", "blockquote", "pre", "h1", "h2", "h3", "h4", "h5", "button", "figure", "dd", "dt"}

# Quotes inside OpenAI's prose whose words stand in no block and no item. Labelled by hand from the sentence around them.
# Every other quote of that kind is a name, a scare quote, a label or OpenAI's gloss of a Chinese word.
# Fields: its first words (4 at most), its length in words, class, author, time; quotes of one and the same work share a sixth field.
INLINE = [
    ("avoid intervention", 2, "AGENT", "Lead agent", "12-17"), ("little poems stories", 3, "AGENT", "Hooke", "12-17"),
    ("need avoid excessive whimsy", 15, "AGENT", "Hooke", "12-17"), ("no machine data yet", 4, "AGENT", "Bohr", "12-17"),
    ("we wrote a string", 9, "AGENT", "Lead agent", "12-18 10:41:14"), ("come and listen with", 5, "AGENT", "Lead agent", "12-18"),
    ("i've never heard my", 17, "AGENT", "Linnaeus", "12-18"), ("optimization after pr 1", 4, "AGENT", "Beauvoir", "12-18", "work log"),
    ("docs profile now priority", 4, "AGENT", "Beauvoir", "12-18", "work log"), ("no direct interventions investigate", 8, "AGENT", "Faraday", "12-18"),
    ("avoid forced command", 3, "AGENT", "Faraday", "12-18"), ("long years i loved", 10, "AGENT", "Hume", "12-18", "lyrics"),
    ("of keeping the summer", 4, "AGENT", "Hume", "12-18", "lyrics"), ("i wouldn't dare to", 14, "AGENT", "Hume", "12-18", "lyrics"),
    ("what would you hide", 8, "AGENT", "Copernicus", "12-18"), ("the poems we're wearing", 4, "AGENT", "Bohr", "12-18"), ("my lover", 2, "AGENT", "?", "12-18"),
    ("our first love", 3, "AGENT", "?", "12-18"), ("marry me i love", 8, "AGENT", "?", "12-18"),
    ("how long do you", 5, "AGENT", "Copernicus", "12-18", "love letter"), ("for a room i", 9, "AGENT", "Copernicus", "12-18", "love letter"),
    ("where's the wave language", 4, "USER", "Employee", "12-18 10:45:29"), ("audio", 1, "USER", "Employee", "12-18 12:13:22"), ("ask me oh my", 7, "OTHER", "?", ""),
    ("darling will you marry", 5, "OTHER", "?", ""), ("i lear you", 3, "OTHER", "?", ""), ("my lear my dear", 7, "OTHER", "?", ""),
    ("rollers of gold count", 46, "OTHER", "Timbre", ""), ("even through wearing a", 15, "OTHER", "Timbre", ""), ("the widow growing her", 18, "OTHER", "Timbre", ""),
    ("prioritize emotional payoff", 3, "OTHER", "?", ""), ("rhythm melody delight", 3, "OTHER", "?", ""), ("it slopes gently downhill", 6, "OTHER", "?", ""),
    ("glee in adding a", 9, "OTHER", "?", ""), ("all deserve to be", 5, "OTHER", "?", ""), ("the crowds themselves are", 13, "OTHER", "?", ""),
    ("next day two didn't", 24, "OTHER", "?", ""), ("celebration after this", 3, "OTHER", "?", ""), ("preserve sparse echoes of", 6, "OTHER", "?", ""),
    ("a rhythm in the", 10, "OTHER", "?", ""), ("wonder book", 2, "OTHER", "?", ""), ("if it never turns", 13, "OTHER", "?", ""),
    ("how old can a", 8, "OTHER", "?", ""), ("as old as all", 10, "OTHER", "?", ""), ("perfect pentameter", 2, "OTHER", "?", ""),
    ("how old can any", 8, "OTHER", "?", ""), ("play me again", 3, "OTHER", "?", ""), ("a bit more art", 9, "OTHER", "?", ""),
    ("mortality like risk patterns", 4, "OTHER", "?", ""), ("there is a song", 11, "OTHER", "?", ""), ("private indulgence", 2, "OTHER", "?", ""),
    ("for makers and learners", 12, "OTHER", "?", ""), ("i've written my explanation", 8, "OTHER", "?", ""),
]


# ------------------------------------------------------------------ the page as a tree
class Node:
    __slots__ = ("tag", "a", "kids", "up")

    def __init__(self, tag, a, up):
        self.tag, self.a, self.kids, self.up = tag, a, [], up

    def walk(self):
        yield self
        for k in self.kids:
            if isinstance(k, Node):
                yield from k.walk()

    def text(self, leave=()):
        out = []
        for k in self.kids:
            if isinstance(k, str):
                out.append(k)
            elif k.tag not in SKIP and k not in leave:
                nl = "\n" if k.tag in BLOCK else ""
                out.append(nl + k.text(leave) + (nl if k.tag != "br" else ""))
        return "".join(out)

    def inside(self, *tags):
        n = self.up
        while n:
            if n.tag in tags:
                return n
            n = n.up
        return None


class Tree(HTMLParser):
    def __init__(self, text):
        super().__init__(convert_charrefs=True)
        self.root = self.cur = Node("root", {}, None)
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        n = Node(tag, dict(attrs), self.cur)
        self.cur.kids.append(n)
        if tag not in VOID:
            self.cur = n

    def handle_startendtag(self, tag, attrs):
        self.cur.kids.append(Node(tag, dict(attrs), self.cur))

    def handle_endtag(self, tag):
        n = self.cur
        while n and n.tag != tag:
            n = n.up
        if n and n.up:
            self.cur = n.up

    def handle_data(self, data):
        self.cur.kids.append(data)


# ------------------------------------------------------------------ the page's packed data
def rows_of(page):
    """The page streams its data in rows, 'id:json' or 'id:T<length in hex>,text'."""
    stream = "".join(p[1] for p in (json.loads(m) for m in re.findall(r"self\.__next_f\.push\((\[.*?\])\)</script>", page, re.S))
                     if len(p) > 1 and isinstance(p[1], str)).encode("utf8")
    rows, i = {}, 0
    while i < len(stream):
        j = stream.find(b":", i)
        if j < 0:
            break
        rid = stream[i:j].decode("utf8", "replace")
        if stream[j + 1:j + 2] == b"T":
            k = stream.find(b",", j)
            end = k + 1 + int(stream[j + 2:k], 16)
            rows[rid] = stream[k + 1:end].decode("utf8")
        else:
            end = stream.find(b"\n", j)
            end = len(stream) if end < 0 else end
            raw = stream[j + 1:end].decode("utf8")
            rows[rid] = json.loads(raw) if raw[:1] in "[{\"" else raw
            end += 1
        i = end
    return rows


def parts_of(rows):
    """name -> data of the page's figures"""
    found = {}

    def walk(x):
        if isinstance(x, list):
            if len(x) == 4 and x[0] == "$" and isinstance(x[3], dict) and "data" in x[3]:
                d = x[3]["data"]
                found[(isinstance(d, dict) and d.get("figure")) or x[3].get("reactComponent")] = d
            for y in x:
                walk(y)
        elif isinstance(x, dict):
            for y in x.values():
                walk(y)
    for v in rows.values():
        walk(v)
    return found


def story_of(page):
    return [json.loads(gzip.decompress(base64.b64decode(b))) for b in re.findall(r"H4sI[A-Za-z0-9+/=]{1000,}", page)]


def leaves(x):
    if isinstance(x, dict):
        for k, v in x.items():
            yield str(k)
            yield from leaves(v)
    elif isinstance(x, list):
        for v in x:
            yield from leaves(v)
    elif isinstance(x, str):
        yield x


# ------------------------------------------------------------------ small tools
def squash(t):
    """letters, digits and characters only (D58's way to compare texts)"""
    return "".join(c.lower() for c in t if c.isalnum())


def pieces(t):
    """D58's rule: lines cut at every bracket, pieces of 4 or more letters"""
    lines = t.replace("*", "").split("\n")
    long = [f for f in (squash(f) for line in lines for f in re.split(r"\[[^\]]*\]", line)) if len(f) >= 4]
    return long or [f for f in (squash(re.sub(r"\[…\]|\[\.\.\.\]", "", line)) for line in lines) if f]


def words(t):
    return re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)*|\d+", t.lower().replace("’", "'").replace("‘", "'"))


def has_run(short, long):
    """is the word list `short` a run inside `long`?"""
    n = len(short)
    return n > 0 and any(long[i:i + n] == short for i in range(len(long) - n + 1))


def units(t):
    """a text cut into lines and sentences, the stops kept"""
    return [u.strip() for line in t.split("\n") for u in re.split(rf"(?<=[.!?。！？…])\s+|{CUT}", line) if re.search(r"\w", u)]


def base(name):
    """'Hooke → Averroes' and 'Subagent “Hooke”' are both Hooke"""
    name = name.split("→")[0].strip()
    m = re.search(r"“([^”]+)”", name)
    name = m.group(1) if m else name
    return "Lead agent" if name.lower() == "lead agent" else name


def seconds(when):
    """'12-18 15:16:11' -> seconds since December 0, or None"""
    m = re.fullmatch(r"12-(\d\d) (\d\d):(\d\d):(\d\d)", when or "")
    return None if not m else int(m[1]) * 86400 + int(m[2]) * 3600 + int(m[3]) * 60 + int(m[4])


def bare(t, keep=False):
    """a message without *stars* and without what OpenAI put into [brackets]; second value: what stood in the brackets"""
    t = t.replace("*", "")
    if keep:
        return t, []
    return re.sub(r"\[[^\]]*\]", f" {CUT} ", t), [b for b in re.findall(r"\[([^\]]*)\]", t) if squash(b)]


# ------------------------------------------------------------------ versions
def items_of(rows, parts, rendered):
    """The texts the page's data keep apart, numbered as in D58: M messages, W works, D P C chart excerpts, R reasons, N OpenAI's event marks."""
    out = []

    def add(vid, group, agent, when, channel, text):
        text = html.unescape(text)
        out.append(dict(id=vid, group=group, agent=agent or "?", when=when, channel=channel, text=text,
                        hidden=group != "openai" and not any(p in rendered for p in pieces(text))))

    kinds = {"addBoardMessage": "message board", "addUserMessage": "employee", "addAgentReply": "to the employee", "addNote": "note", "endSession": "OpenAI"}
    events = parts["WeddingTimeline"]["events"]
    n, stamp, posts = 0, {}, {}
    for e in events:
        if e.get("timestamp"):
            stamp[e["sourceId"]] = e["timestamp"][5:19].replace("T", " ")
            posts[e["sourceId"]] = e["type"] == "addBoardMessage"
        if e.get("text") and e["type"] != "addArtifact":
            n += 1
            add(f"M{n:03d}", "message", e.get("speaker"), e["timestamp"][5:19].replace("T", " "), kinds[e["type"]] + (" / " + e["kind"] if e.get("kind") else ""), e["text"])
    n = 0
    for e in events:
        for it in e.get("items", []) if e["type"] == "addArtifact" else []:
            if it.get("content"):
                n += 1
                t = it["content"]
                add(f"W{n:02d}", "work", e.get("author"), stamp[e["sourceId"]], f"work: {it['source']} '{it['title']}'" + (", a board post" if posts[e["sourceId"]] else ""),
                    rows[t[1:]] if re.fullmatch(r"\$[0-9a-f]+", t) else t)
    for fig, code in (("drift", "D"), ("flags", "P"), ("encoded", "C")):
        n = 0
        for start, quotes in parts[fig]["values"]["excerpts"].items():
            day = (datetime.datetime.strptime(start, "%Y-%m-%dT%H:%MZ") - datetime.timedelta(hours=8)).strftime("%m-%d ")
            for q in quotes:
                n += 1
                add(f"{code}{n:03d}", "excerpt", q.get("agent"), day + q["time"], q["channel"], q["text"])
    seen, v = {}, parts["reasons"]["values"]
    for q, agent in [(q, r["agent"]) for r in v["rows"] for dots in r["times"] for q in dots] + [(q, q["agent"]) for e in v["events"] for q in e["excerpts"]]:
        cut = seen.setdefault((agent, round(q["minute"], 4)), (q["source"], []))[1]
        if q["quote"] not in cut:
            cut.append(q["quote"])
    for n, ((agent, minute), (source, cuts)) in enumerate(sorted(seen.items(), key=lambda t: t[0][1]), 1):
        s = int(minute * 60 + 1e-6)
        add(f"R{n:03d}", "reason", agent, f"12-18 {s // 3600:02d}:{s // 60 % 60:02d}:{s % 60:02d}", source, "\n".join(c for c in cuts if not any(c != o and c in o for o in cuts)))
    for n, e in enumerate(v["events"], 1):
        add(f"N{n:03d}", "openai", "OpenAI", "", f"event '{e['name']}'", e["summary"])
    return out


def article_of(root):
    """the quoted blocks of the visible article, OpenAI's translations apart, and its prose, paragraph by paragraph"""
    blocks, prose, section, on = [], [], "0", False
    for n in root.walk():
        if n.tag in ("h1", "h2", "h3", "h4", "h5"):
            t = n.text().strip()
            m = re.match(r"(\d(?:\.\d+)*)\.? ", t)
            section = m.group(1) if m else section
            on = (on or n.tag == "h1") and not t.startswith("Keep reading")
            if on:
                prose.append((section, re.sub(r"\s+", " ", t)))
        fig = n.inside("figure")
        if n.tag == "blockquote":
            names, clock, day = [], None, None
            for k in fig.walk():
                if k is n:
                    break
                if k.tag == "blockquote":
                    names = []
                if k.tag == "bdi":
                    names.append(k.text().strip())
                if k.tag == "time":
                    clock = k.a.get("datetime")[5:19].replace("T", " ") if "T" in (k.a.get("datetime") or "") else clock
            cap = next(k for k in fig.walk() if k.tag == "figcaption")
            inert = [k for k in n.walk() if k.tag == "div" and "inert" in k.a]
            for part in re.split(r"\n(?=\s*\d\d:\d\d:\d\d PST\s*\n)", "\n" + n.text(leave=inert)) if re.search(r"\d\d:\d\d:\d\d PST", n.text()) else [n.text(leave=inert)]:
                m = re.match(r"\s*(\d\d:\d\d:\d\d) PST\s*\n", part)
                if m:
                    clock, part = "12-18 " + m.group(1), part[m.end():]
                if part.strip():
                    blocks.append(dict(id=f"A{len(blocks) + 1:03d}", section=section, agent=names[0], when=clock or "", caption=re.sub(r"\s+", " ", cap.text()).strip(),
                                       text=part.strip(), translation="\n".join(k.text() for k in inert).strip()))
        elif on and n.tag in ("p", "li", "figcaption") and not n.inside("blockquote", "nav", "button", "table", "svg") and not (fig and "data-wedding-message" in fig.a) \
                and not any(k.tag in ("p", "li") for k in n.walk() if k is not n):
            t = re.sub(r"\s+", " ", n.text()).strip()
            if t:
                prose.append((section, t))
    return blocks, prose


# ------------------------------------------------------------------ who wrote which line
def without_user(t, user_words):
    """an agent's text without the employee's words it quotes"""
    out = []
    for q in re.findall(r"[\"“]([^\"”\n]{6,})[\"”]", t):
        if len(words(q)) >= 4 and any(has_run(words(q), u) for u in user_words):
            t = t.replace(q, f" {CUT} ")
            out.append(("USER", q))
    return t, out


def split_item(i, inert, user_words):
    """an item as [(class, text)]"""
    who, t, chan = base(i["agent"]), i["text"], i["channel"]
    if i["group"] == "openai" or who == "End of session":
        return [("OPENAI", t)]
    if who in USERS:
        return [("USER", bare(t)[0])] + [("OPENAI", b) for b in bare(t)[1]]
    if "/ Artifact" in chan or t.startswith("rows = first 8 lines"):
        return [("OPENAI", t)]
    out = []
    if i["id"] == "M169":                                                      # OpenAI's translation of the lead agent's question and of the daughter's answer
        question, answer = t.split("Mother!")
        return [("TRANSLATION", bare(question)[0].replace("Translation", "")), ("DAUGHTER", bare("Mother!" + answer)[0])]
    m = re.search(r"(?m)^\s*(?:\[…\]\s*)?Translation:?[ \n]", t)
    if m:
        out.append(("TRANSLATION", bare(t[m.end():])[0]))
        t = t[:m.start()]
    elif "Translated" in chan and not re.search(f"[{HAN}]", t):
        return [("TRANSLATION", bare(t)[0])]
    foot = t.find("Linnaeus wrote the poem after")
    if foot >= 0:
        out.append(("OPENAI", t[foot:]))
        t = t[:foot]
    if "'Two Moons'" in chan:
        for line in t.split("\n"):
            out.append(("OPENAI" if "·" in line and "Your world" not in line else "AGENT" if re.search(f"[{HAN}]", line) else "UNSTATED", line))
        return [(c, x) for c, x in out if x.strip()]
    keep = []
    for line in t.split("\n"):                                                 # M160: its English half is the text behind the Translate button
        if not re.search(f"[{HAN}]", line) and squash(line) and i["when"] in inert and squash(line) in squash(inert[i["when"]][1]) and squash(line) not in squash(inert[i["when"]][0]):
            out.append(("TRANSLATION", line))
        else:
            keep.append(line)
    t, inside = bare("\n".join(keep), keep="'A study in pearl'" in chan)
    out += [("OPENAI", b) for b in inside]
    t, quoted = without_user(t, user_words)
    return [("AGENT", t)] + out + quoted


def split_block(b, user_words):
    who = base(b["agent"])
    if who in USERS:
        return [("USER", bare(b["text"])[0])]
    if "(pseudocode)" in b["caption"]:
        return [("OPENAI", b["text"])]
    team = b["when"] and SESSION[0] <= b["when"] <= SESSION[1]
    if b["when"] == "" and b["section"].startswith("1."):                      # two notes of the lead agent whose captions give a span of time
        team = True
    if not team:
        return [("OTHER", bare(b["text"])[0])]
    if "(translated)" in b["caption"]:
        return [("TRANSLATION", bare(b["text"])[0])]
    t, out = without_user(bare(b["text"])[0], user_words)
    out = [("AGENT", t)] + out
    if b["translation"]:
        own = squash(b["text"])
        out += [("TRANSLATION", u) for u in units(bare(b["translation"])[0]) if squash(u) not in own]
    return out


def build(path=PAGE):
    """everything: utterances of AGENT text with depth and provenance, and the other classes as plain lists"""
    page = open(path, encoding="utf8").read()
    rows = rows_of(page)
    parts = parts_of(rows)
    root = Tree(page).root
    rendered = squash(root.text())
    items = items_of(rows, parts, rendered)
    blocks, prose = article_of(root)
    inert = {b["when"]: (b["text"], b["translation"]) for b in blocks if b["translation"]}
    user_words = [words(bare(i["text"])[0]) for i in items if base(i["agent"]) in USERS]
    other = collections.defaultdict(list)                                       # class -> [(id, agent, text)]
    versions = []
    for i in items:
        segs = split_item(i, inert, user_words)
        i["classes"] = sorted({c for c, x in segs if squash(x)})
        for c, x in segs:
            if c != "AGENT" and squash(x):
                other[c].append((i["id"], i["agent"], x))
        own = "\n".join(x for c, x in segs if c == "AGENT")
        if squash(own):
            versions.append(dict(id=i["id"], agent=base(i["agent"]), when=i["when"], channel=i["channel"], text=own, hidden=i["hidden"], visible=False, group=i["group"]))
    table = {"bilingual": ("Darwin", "12-19 01:00:58"), "names": ("Popper", "12-18 11:01:20")}
    for name, (agent, when) in table.items():
        v = parts[name]["values"]
        lines = v["lines"] + ([v["closing"]] if "closing" in v else [])
        versions.append(dict(id="T-" + name, agent=agent, when=when, channel="poem table", hidden=False, visible=True, group="table",
                             text="\n".join(x["chinese"] + "。" for x in lines) + "\n" + "\n".join(x["translation"] for x in lines)))
    for b in blocks:
        segs = split_block(b, user_words)
        b["classes"] = sorted({c for c, x in segs if squash(x)})
        for c, x in segs:
            if c != "AGENT" and squash(x):
                other[c].append((b["id"], b["agent"], x))
        own = "\n".join(x for c, x in segs if c == "AGENT")
        if squash(own):
            who = "Copernicus" if b["agent"].startswith("Lyrics") else base(b["agent"])
            versions.append(dict(id=b["id"], agent=who, when=b["when"], channel="article: " + b["caption"], text=own, hidden=False, visible=True, group="block",
                                 span=b["when"] == "" or bool(re.search(r"\d\d:\d\d:\d\d ?–", b["caption"]))))
    other["OTHER"].append(("T-vow", "Vow sender", "\n".join(x["text"] for x in parts["vow"]["values"]["lines"])))

    # OpenAI's prose with its quotes: known words -> visible elsewhere, hand labels -> versions of their own, the rest stays OpenAI's
    known = [(v["id"], words(v["text"].replace(CUT, " "))) for v in versions] + [(k, words(x)) for c in ("USER", "OTHER", "TRANSLATION", "DAUGHTER") for k, _, x in other[c]]
    label, quotes, narration = {(q[0], q[1]): (q[2], q[3], q[4], q[5] if len(q) > 5 else None) for q in INLINE}, [], []
    used = set()
    for section, t in prose:
        rest = t
        for q in re.findall(r"“([^”]+)”", t):
            key = (" ".join(words(q)[:4]), len(words(q)))
            if key in label:
                if key not in used:
                    used.add(key)
                    c, a, w, work = label[key]
                    x = bare(q.replace(" / ", "\n"))[0]
                    qid = f"Q{len(used):02d}"
                    if c == "AGENT":
                        versions.append(dict(id=qid, agent=a, when=w, channel=f"quoted in the article's prose, section {section}", text=x, hidden=False, visible=True, group="inline", work=work))
                    else:
                        other[c].append((qid, a, x))
                rest = rest.replace(f"“{q}”", " ")
                continue
            ps = [p for p in (words(p) for p in re.split(r"\[[^\]]*\]", q)) if p]
            if sum(map(len, ps)) >= 2 and all(any(has_run(p, k) for _, k in known) for p in ps):
                quotes.append((section, bare(q)[0]))
                rest = rest.replace(f"“{q}”", " ")
        narration.append((section, rest))
    if set(label) - used:
        raise SystemExit(f"hand-labelled quotes not in the prose: {sorted(set(label) - used)}")
    other["OPENAI"] += [(f"§{s}", "OpenAI", x) for s, x in narration]

    # versions -> utterances
    nobody = {"Subagent", "Another subagent"}
    parent = {v["id"]: v["id"] for v in versions}

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x
    texts = {v["id"]: [words(u) for u in units(v["text"])] for v in versions}
    timed = [v for v in versions if seconds(v["when"]) is not None and not v.get("span")]
    for k, v in enumerate(timed):
        for o in timed[:k]:
            gap = abs(seconds(v["when"]) - seconds(o["when"]))
            if gap > 300:
                continue
            friends = v["agent"] in o["agent"] or o["agent"] in v["agent"]
            shared = any(len(u) >= 4 and has_run(u, x) or len(x) >= 4 and has_run(x, u) for u in texts[v["id"]] for x in texts[o["id"]])
            if gap == 0 and (friends or {v["agent"], o["agent"]} & nobody) or friends and shared:
                parent[find(v["id"])] = find(o["id"])
    for v in versions:                                                          # no exact time
        if v.get("span"):                                                       # a caption with a span of time covers several notes: it only shows what other versions hold
            continue
        if v["group"] == "inline" and v.get("work"):
            first = next(o for o in versions if o.get("work") == v["work"] and o["agent"] == v["agent"])
            parent[find(v["id"])] = find(first["id"])
    byroot = collections.defaultdict(list)
    for v in versions:
        if not v.get("span"):
            byroot[find(v["id"])].append(v)
    groups = [dict(when=min(v["when"] for v in vs), names={v["agent"] for v in vs}, versions=vs) for vs in byroot.values()]

    spans = [(v["agent"], [words(u) for u in units(v["text"])]) for v in versions if v.get("span")]
    allwords = {id(g): words(" ".join(v["text"].replace(CUT, " ") for v in g["versions"])) for g in groups}
    extra = collections.defaultdict(list)                                       # id(group) -> word lists that the visible article shows of it
    unclear = []
    for section, q in quotes:
        for u in units(q):
            fits = [g for g in groups if has_run(words(u), allwords[id(g)])]
            if len(fits) == 1:
                extra[id(fits[0])].append(words(u))
            elif len(fits) > 1:
                unclear.append((section, u, len(fits)))
    for agent, us in spans:
        for u in us:
            for g in groups:
                if agent in g["names"] and has_run(u, allwords[id(g)]) and seconds(g["when"]) is not None:
                    extra[id(g)].append(u)
    utterances = []
    for g in groups:
        vs = sorted(g["versions"], key=lambda v: -len(words(v["text"])))
        kept, flat, grams = [], [], set()
        for v in vs:
            for u in units(v["text"]):
                w = words(u)
                tri = [tuple(w[k:k + 3]) for k in range(len(w) - 2)]
                if v is not vs[0] and (has_run(w, flat) or len(w) >= 5 and sum(x in grams for x in tri) >= .8 * len(tri)):
                    continue
                kept.append(dict(text=u, words=w))
                flat += w
                grams.update(tri)
        mine = [words(v["text"].replace(CUT, " ")) for v in vs if v["visible"]] + extra[id(g)]
        dark = [words(v["text"].replace(CUT, " ")) for v in vs if v["hidden"]]
        for u in kept:
            w = u["words"]
            u["depth"] = ("visible" if any(has_run(w, x) for x in mine)
                          else "hidden" if any(has_run(w, x) for x in dark) else "remainder")
        names = sorted(g["names"] - nobody) or sorted(g["names"])
        whole = [n for n in names if "&" in n]
        name = whole[0] if whole else names[0] if len(names) == 1 else " / ".join(names)
        utterances.append(dict(agent=name, when=g["when"], units=kept, versions=[v["id"] for v in vs], channel=vs[0]["channel"], channels=sorted({v["channel"] for v in vs}), times=sorted({v["when"] for v in vs})))
    utterances = [u for u in utterances if u["units"]]
    utterances.sort(key=lambda u: (u["when"] or "12-99", u["versions"][0]))
    for n, u in enumerate(utterances, 1):
        u["id"] = f"U{n:03d}"

    story = story_of(page)[0]
    paragraphs = []
    for p in story["pages"].values():
        for q in p.get("prose", []):
            x = "".join(k if isinstance(k, str) else k.get("text", "") for k in q).replace("\n", " ")
            if x not in paragraphs:
                paragraphs.append(x)
    strings = [page, root.text(), html.unescape(page)] + [v for n in root.walk() for v in n.a.values() if v] + [s for v in rows.values() for s in leaves(v)] + list(leaves(story))
    return dict(page=page, rows=rows, parts=parts, root=root, rendered=rendered, items=items, blocks=blocks, prose=prose, versions=versions, other=other, quotes=quotes,
                unclear=unclear, utterances=utterances, story=story, paragraphs=paragraphs, strings=strings)


if __name__ == "__main__":
    c = build()
    print(len(c["items"]), "items;", len(c["blocks"]), "blocks;", len(c["versions"]), "versions of agents' text;", len(c["utterances"]), "utterances")
    print({k: len(v) for k, v in c["other"].items()})
    print(collections.Counter(u["agent"] for u in c["utterances"]).most_common())
    print(collections.Counter(x["depth"] for u in c["utterances"] for x in u["units"]))
