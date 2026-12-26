"""D62 step 1 and 2: which recordings the report carries, and what it says about each.

Reads the live page saved in this folder (live-page.html.gz, fetched 2026-12-25 16:40:23 UTC) and the archived copy in Sources/openai/.
Standard library only. Writes listing.json, prints a readable list. No network.
"""
import base64
import collections
import gzip
import hashlib
import html
import json
import os
import re
import zlib
from html.parser import HTMLParser

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = "Sources/openai/openai-retrospective.html"
EXT = r"mp3|wav|m4a|ogg|oga|opus|flac|aac|aif|aiff|mp4|m4v|webm|mov|m3u8|mpd|mid|midi|vtt|srt"
URL = re.compile(r'(?:https?:)?//[^\s"\'<>\\)]+?\.(?:' + EXT + r')(?![A-Za-z0-9])', re.I)

live_b = gzip.open(os.path.join(HERE, "live-page.html.gz")).read()
saved_b = open(SRC, "rb").read()
live, saved = live_b.decode("utf-8"), saved_b.decode("utf-8")


def addresses(s):
    d = collections.OrderedDict()
    for m in URL.finditer(s):
        u = m.group(0)
        d.setdefault("https:" + u if u.startswith("//") else u, []).append(m.start())
    return d


def flight(s):
    """The page's data: every self.__next_f.push string, decoded and joined."""
    return "".join(json.loads(m.group(1)) for m in re.finditer(r'self\.__next_f\.push\(\[1,("(?:[^"\\]|\\.)*")\]\)', s))


def rows(f):
    """The data is a list of records `id:json\\n` or `id:T<hex length>,<text>`."""
    b, i, out = f.encode("utf-8"), 0, collections.OrderedDict()
    while i < len(b):
        j = b.find(b":", i)
        assert 0 <= j - i < 12, (i, b[i:i + 60])  # hint records have an empty id
        rid, k = b[i:j].decode(), j + 1
        if b[k:k + 1] == b"T":
            c = b.find(b",", k)
            n = int(b[k + 1:c], 16)
            out[rid], i = b[c + 1:c + 1 + n].decode("utf-8", "replace"), c + 1 + n
        else:
            e = b.find(b"\n", k)
            e = len(b) if e < 0 else e
            out[rid], i = b[k:e].decode("utf-8", "replace"), e + 1
    return out


def walk(o):
    if isinstance(o, dict):
        yield o
        for x in o.values():
            yield from walk(x)
    elif isinstance(o, list):
        for x in o:
            yield from walk(x)


class Blocks(HTMLParser):
    """The rendered article as a list of text blocks, with the recordings in their places."""
    BLOCK = {"p", "li", "h1", "h2", "h3", "h4", "h5", "h6", "figcaption", "blockquote", "td", "th", "div", "section", "figure"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out, self.buf, self.skip = [], [], 0

    def flush(self):
        t = re.sub(r"\s+", " ", "".join(self.buf)).strip()
        if t:
            self.out.append(("text", t))
        self.buf = []

    def handle_starttag(self, tag, a):
        if tag in ("script", "style", "svg"):
            self.skip += 1
        if tag in self.BLOCK or tag == "br":
            self.flush()
        if tag == "source":
            self.flush()
            self.out.append(("audio", dict(a).get("src", "")))

    def handle_endtag(self, tag):
        if tag in ("script", "style", "svg") and self.skip:
            self.skip -= 1
        if tag in self.BLOCK:
            self.flush()

    def handle_data(self, d):
        if not self.skip:
            self.buf.append(d)


ul, us = addresses(live), addresses(saved)
fl, fs = flight(live), flight(saved)
rl = rows(fl)
objs = []
for rid, v in rl.items():
    if v[:1] in "[{":
        try:
            objs.append((rid, json.loads(v)))
        except ValueError:
            pass

print("1. THE REPORT'S LIST")
print(f"live page   fetched 2026-12-25 16:40:23 UTC, {len(live_b)} bytes, sha256 {hashlib.sha256(live_b).hexdigest()}")
print(f"saved page  Sources/openai/openai-retrospective.html, {len(saved_b)} bytes, sha256 {hashlib.sha256(saved_b).hexdigest()}")
print(f"addresses ending in a sound, video, playlist, score or subtitle extension: live {len(ul)}, saved {len(us)}, "
      f"the same set: {set(ul) == set(us)}")

# text identical apart from build flags?
bl, bs = Blocks(), Blocks()
bl.feed(live), bs.feed(saved)
bl.flush(), bs.flush()
print(f"rendered article, live against saved: {len(bl.out)} and {len(bs.out)} blocks, identical: {bl.out == bs.out}")

print("things an extension search would miss, live page:")
print("  data:audio or data:video:", len(re.findall(r"data:(?:audio|video)", live)),
      "| <audio>:", len(re.findall(r"<audio\b", live)), "| <video>:", len(re.findall(r"<video\b", live)),
      "| <iframe>:", len(re.findall(r"<iframe\b", live)),
      "| audio/* or video/* contentType records:", len(re.findall(r'"contentType":"(?:audio|video)/', fl)),
      "| YouTube or SoundCloud addresses:", len(re.findall(r"(?:youtube\.com/embed|youtu\.be/|soundcloud\.com)", live)))
films = [d for _, o in objs for d in walk(o) if d.get("videoEmbedUrl")]
print(f"  embedded films: {len(films)}", [(d.get("videoEmbedTitle"), d.get("videoEmbedDuration"), d["videoEmbedUrl"].split("&")[0], d.get("altText")) for d in films])
for m in re.finditer(r"[A-Za-z0-9+/]{2000,}={0,2}", live):
    z = zlib.decompress(base64.b64decode(m.group(0) + "=" * (-len(m.group(0)) % 4)), 47).decode("utf-8", "replace")
    print(f"  packed block in the page (the interactive fable, {len(z)} characters unpacked): sound, player or audio data in it:",
          len(re.findall(r"audio|oscillator|\.mp3|\.wav|\.mid\b", z, re.I)))
assets = collections.OrderedDict((u.split("/")[4], u) for u in ul)
host = collections.Counter(u.split("/")[2] for u in ul)
print("  hosts:", dict(host), "| distinct asset ids:", len(assets))
imgs = set(re.findall(r"(images\.ctfassets\.net/[^\s\"'<>\\)?&]+)", fl + live))
print("  (for the Sources Index) distinct picture addresses in the same page:", len(imgs))

rec = collections.OrderedDict()
for u in ul:
    rec[u] = dict(url=u, asset=u.split("/")[4], version=u.split("/")[5], name=u.split("/")[-1], body=None, timeline=[])

# --- the players in the article body ------------------------------------------------------------------
for rid, o in objs:
    for d in walk(o):
        if d.get("__typename") == "componentAudio":
            f = d["asset"]["file"]
            u = "https:" + f["url"]
            rec[u]["body"] = dict(record=rid, entry=d["id"], player_title=d.get("title"), asset_title=d["asset"].get("title"),
                                  asset_description=d["asset"].get("description"), stated_bytes=f["details"]["size"],
                                  content_type=f["contentType"])
order = [i for i, (k, _) in enumerate(bl.out) if k == "audio"]
for i in order:
    u = bl.out[i][1]
    txt = [(j, b) for j, b in enumerate(bl.out) if b[0] == "text" and b[1] != "Listen"]
    before = [b[1] for j, b in txt if j < i][-4:]
    after = [b[1] for j, b in txt if j > i][:3]
    head = [b[1] for j, b in txt if j < i and re.match(r"^\d+(\.\d+)*\s", b[1]) and len(b[1]) < 120]
    rec[u]["body"].update(before=before, after=after, section=head[-1] if head else None, order=order.index(i) + 1)

# --- the session explorer (WeddingTimeline) -----------------------------------------------------------
tl = [d for _, o in objs for d in walk(o) if d.get("reactComponent") == "WeddingTimeline"][0]
by_id = {m["id"]: m for m in tl["media"]}
events = tl["data"]["events"]
for n, e in enumerate(events):
    for it in e.get("items", []) or []:
        a = it.get("audioMediaItemId")
        if not a:
            continue
        m = by_id[a]
        pic = by_id.get(it.get("mediaItemId"), {})
        def stamp(rng):
            for k in rng:
                if events[k].get("timestamp"):
                    return events[k]["timestamp"]
        rec[m["assetUrl"]]["timeline"].append(dict(
            event=n, source_id=e.get("sourceId"), work=e.get("title"), author=e.get("author"), kind=e.get("kind"),
            item=it.get("title"), item_source=it.get("source"), credit=it.get("audioCredit"), alt=m.get("altText"),
            picture=(pic.get("asset") or {}).get("title"), picture_alt=pic.get("altText"), content=it.get("content"),
            after_event=stamp(range(n - 1, -1, -1)), before_event=stamp(range(n + 1, len(events)))))
print(f"session explorer: {len(events)} events, {len(tl['media'])} media items, "
      f"{sum(bool(r['timeline']) for r in rec.values())} recordings; article body: {len(order)} players; "
      f"in both: {[r['name'] for r in rec.values() if r['body'] and r['timeline']]}")

print("\n2. WHAT THE REPORT SAYS EACH ONE IS (verbatim fields)")
for n, r in enumerate(rec.values(), 1):
    print(f"\n[{n:02d}] {r['name']}   asset {r['asset']}")
    print("     address:", r["url"])
    b = r["body"]
    if b:
        print(f"     ARTICLE player {b['order']} of {len(order)}, near heading: {b['section']}")
        print(f"       player title: {b['player_title']} | asset title: {b['asset_title']} | asset description: {b['asset_description']}")
        print(f"       size the page states: {b['stated_bytes']} | type: {b['content_type']}")
        for t in b["before"]:
            print("       before:", t[:700])
        for t in b["after"]:
            print("       after: ", t[:700])
    for t in r["timeline"]:
        print(f"     EXPLORER event {t['event']} (source id {t['source_id']}): work \"{t['work']}\" by {t['author']} | kind: {t['kind']}")
        print(f"       item: {t['item']} | item source: {t['item_source']} | audio credit: {t['credit']} | media label: {t['alt']}")
        if t["picture"]:
            print(f"       plays with the picture: {t['picture']} ({t['picture_alt']})")
        print(f"       placed between {t['after_event']} and {t['before_event']}")
        if t["content"]:
            print("       text shown with it:")
            for ln in t["content"].split("\n"):
                print("         |", ln)

json.dump(list(rec.values()), open(os.path.join(HERE, "listing.json"), "w"), ensure_ascii=False, indent=1)
print(f"\nlisting.json written, {len(rec)} recordings")
