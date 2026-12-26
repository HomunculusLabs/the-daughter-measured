"""D58 - the report's hidden rooms. Read-only on every source, on the weights and on the lane's own files.

run:  nice -n 15 taskset -c 8-15 ~/Projects/daughter-eim1/.venv/bin/python analyze.py > output.txt
"""
import collections, glob, hashlib, html, json, math, os, random, re, statistics, sys
sys.dont_write_bytecode = True
import torch
torch.set_num_threads(1)
from safetensors.torch import load_file
import pages as P
import finds as F

HOME = os.path.expanduser("~")
LANE = HOME + "/.hermes/profiles/maple/cron/daughter-lane/"
PROJ = ""
MODEL = HOME + "/Projects/daughter-eim1/weights/daughter-eim1/"
SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
CJK = r"\u3400-\u9fff"
NOT_AGENTS = {"User", "Employee", "End of session", "Shared memory", "OpenAI"}
ok = []


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def head(t):
    print("\n" + "=" * 118 + "\n" + t + "\n" + "=" * 118)


def gate(name, good, detail=""):
    ok.append(bool(good))
    print(f"GATE {len(ok)} {'PASS' if good else 'FAIL'}  {name}  {detail}")


def one(t):
    return re.sub(r"\s*\n\s*", " / ", t.strip())


print("D58 - the report's hidden rooms. Every number of this run is in this file. Times are PST, December 17 to 19, 2026.")
head("GATES")
start = sha(MODEL + "model.safetensors")
gate("weights sha256 at the start", start == SHA, start)
sums = dict(reversed(l.strip().split(None, 1)) for l in open(P.SRC + "SHA256SUMS.txt", encoding="utf8") if l.strip())
sums = {k.lstrip("*./"): v for k, v in sums.items()}
prov = open(P.SRC + "PROVENANCE.tsv", encoding="utf8").read()
res = []
for key, name in P.FILES.items():
    h = sha(P.SRC + name)
    if key in ("A-note", "A-text"):
        print(f"      {key:9s} {h}  {'= PROVENANCE.tsv' if h in prov else 'NOT in PROVENANCE.tsv'}, a readable note, no exact copy (not part of the gate)  {name}")
        continue
    res.append(sums.get(name) == h)
    print(f"      {key:9s} {h}  {'= SHA256SUMS.txt' if res[-1] else 'NOT EQUAL to SHA256SUMS.txt'}  {name}")
gate("source files match the archive's SHA256SUMS.txt", all(res), f"{sum(res)} of {len(res)} exact copies")

A, rows, comp, items, dots = P.items()
page = P.Page(A)
rendered = P.norm("".join(page.text))
labels = P.norm("\n".join(v for _, _, v in page.labels))


def state(text, ref):
    f = P.pieces(text)
    n = sum(x in ref for x in f)
    return "all" if n == len(f) else "some" if n else "none"


for i in items:
    i["in_text"] = state(i["text"], rendered)
    i["in_label"] = state(i["text"], labels)
    i["depth"] = "text" if i["in_text"] != "none" else "label" if i["in_label"] == "all" else "data"
by = collections.defaultdict(list)
for i in items:
    by[i["group"]].append(i)

# the archiver's marks, mapped one by one
note = P.read("A-note")
s1, s2, s3 = re.split(r"(?m)^## [123]\. .*$", note)[1:]
pool = collections.defaultdict(list)
for i in by["excerpt"]:
    pool[P.norm(i["text"])].append(i)
unmatched = 0
for day, mark, t in re.findall(r"(?m)^- \*\*Dec (\d+), .*?\*\*(.*?): (.*)$", s3):
    l = pool.get(P.norm(t))
    if not l:
        unmatched += 1
        continue
    i = l.pop(0) if len(l) > 1 else l[0]
    i["note"] = "◆" if "◆" in mark else "◇" if "◇" in mark else "open"
    i["when"] = f"12-{day} {i['when']}"          # the page's chart data give the clock only; the day is from his note
for i in by["reason"]:
    i["when"] = "12-18 " + i["when"]
heads = re.findall(r"(?m)^\*\*Dec (\d+), ([\d:]+) PST · (.*?)\*\*(.*)$", s1)
mpool = collections.defaultdict(list)
for i in by["message"]:
    mpool[(i["when"][3:5], i["when"][6:14], i["agent"])].append(i)
for day, t, who, rest in heads:
    l = mpool.get((day, t, who))
    if not l:
        unmatched += 1
        continue
    (l.pop(0) if len(l) > 1 else l[0])["note"] = "◆" if "◆" in rest else "◇" if "◇" in rest else "open"
N24 = [i for i in by["message"] if i["note"] == "◆"]
N212 = [i for i in by["excerpt"] if i["note"] == "◆"]
gate("the archiver's 24 messages and 212 excerpts are all found by my own parse", (len(N24), len(N212), unmatched) == (24, 212, 0),
     f"{len(N24)} + {len(N212)}, unmatched {unmatched}")

W = load_file(MODEL + "model.safetensors")
V = json.load(open(MODEL + "config.json", encoding="utf8"))["vocab"]
bias = W["bias"][0].double()
raw = torch.exp(bias - bias[0]) * 1690 - 1
census = {c: int(round(float(x))) for c, x in zip(V, raw)}
dev = float((raw - raw.round()).abs().max())
tot = sum(census.values())
gate("the bias decodes to whole numbers", (tot, census["~"], census["貓"], census["幸"]) == (57330, 1689, 0, 0) and dev < 0.01,
     f"sum {tot}, ~ {census['~']}, ＊ {census['＊']}, 我 {census['我']}, 你 {census['你']}, 愛 {census['愛']}, 貓 {census['貓']}, 幸 {census['幸']}, "
     f"largest distance from a whole number {dev:.4f}")

# every string of the three pages, for the cat hunt
B, C = P.read("B"), P.read("C")
stories = P.fable(A)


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


def flight_text(t):
    out = []
    for kind, value in P.flight_rows(t).values():
        out += list(leaves(json.loads(value))) if kind == "J" and value[:1] in "[{\"" else [value]
    return "\n".join(out)


Btext = re.sub(r"[A-Za-z0-9+/=]{2000,}", "", B) + P.read("B-js") + P.read("B-css") + P.read("B-notice")
allA = "\n".join([flight_text(A), "".join(page.text), "\n".join(v for _, _, v in page.labels)] + list(leaves(stories)))
pc = P.Page(C)
allC = "\n".join([flight_text(C), "".join(pc.text), "\n".join(v for _, _, v in pc.labels)])
strings = {"A": allA, "B": Btext, "C": allC}
agent_text = "\n".join(i["text"] for i in items if i["agent"] not in NOT_AGENTS)
hid_text = "\n".join(i["text"] for i in items if i["depth"] != "text" and i["group"] != "openai")
gate("positive control: 媽 is found in the hidden items by the code that looks for 貓", "媽" in hid_text, f"媽 x{hid_text.count('媽')}")

# ------------------------------------------------------------------------------------------------ novelty
def lane_files():
    out = sorted(glob.glob(PROJ + "Briefs/*.md")) + sorted(glob.glob(PROJ + "*.md")) + [LANE + "STATE.md", LANE + "queue.md"]
    for d in sorted(glob.glob(LANE + "runs/*/")):
        if "-xmas-" in d:
            continue
        for ext in ("md", "txt", "tsv", "json"):
            out += sorted(glob.glob(d + "*." + ext))
    return [f for f in out if not f.endswith("D13/searches.txt")]


files = lane_files()
wins = collections.defaultdict(set)         # length -> windows wanted


def windows(text):
    n = P.norm(text)
    cj = {s[k:k + 4] for s in re.findall(f"[{CJK}]+", n) for k in range(len(s) - 3)}
    la = {s[k:k + 16] for s in re.findall(f"[^{CJK}]+", n) for k in range(len(s) - 15)}
    return cj, la, n


for i in items:
    i["w4"], i["w16"], i["norm"] = windows(i["text"])
    wins[4] |= i["w4"]
    wins[16] |= i["w16"]
found = {4: set(), 16: set()}
lane_norm = []
for f in files:
    t = P.norm(open(f, encoding="utf8", errors="replace").read())
    lane_norm.append(t)
    for L in (4, 16):
        want, got = wins[L], found[L]
        for k in range(len(t) - L + 1):
            s = t[k:k + L]
            if s in want:
                got.add(s)
lane_all = "\n".join(lane_norm)
for i in items:
    shares = [len(w & found[L]) / len(w) for w, L in ((i["w4"], 4), (i["w16"], 16)) if w]
    if not shares:
        shares = [1.0 if i["norm"] in lane_all else 0.0]
    i["known"] = max(shares)
    i["novel"] = "KNOWN" if i["known"] >= .8 else "PARTLY" if i["known"] >= .2 else "NEW"

mine = [i for i in items if i["group"] in ("message", "excerpt", "reason") and i["depth"] != "text"]
noteset = N24 + N212
cnt = lambda s: collections.Counter(i["novel"] for i in s)
h1a, h1b = cnt(noteset)["NEW"] / len(noteset), cnt(mine)["NEW"] / len(mine)

head("1. WHAT IS IN THE PAGES")
print("Three depths in the retrospective (layer A): text = rendered; label = only in aria-label attributes, shown on hover and to screen")
print("readers; data = only in the page's script data. 'Nothing rendered' = no piece of 4+ letters of the item stands in the rendered text.\n")
print(f"{'group':34s}{'items':>6s}{'text':>7s}{'label':>7s}{'data':>7s}   nothing rendered")
for g, name in (("message", "session explorer, messages"), ("work", "works in full"), ("excerpt", "excerpts behind three charts"), ("reason", "chart 'why they trained her'")):
    c = collections.Counter(i["depth"] for i in by[g])
    print(f"{name:34s}{len(by[g]):6d}{c['text']:7d}{c['label']:7d}{c['data']:7d}   {c['label'] + c['data']}")
print(f"the chart 'why they trained her' has {dots} dots; one message can carry several; {len(by['reason'])} different messages")
lab = "\n".join(v for _, _, v in page.labels)
stamps = sum(f"Agent {i['agent']}. Time (PST) {i['when'][-8:]} PST" in lab or f"{i['agent']} · {i['channel']} · {i['when'][-8:]} PST" in lab for i in by["reason"])
print(f"times I work out from the data for that chart and times the page prints in its labels: {stamps} of {len(by['reason'])} the same")
print("OpenAI's own sentences behind that chart's event marks: " + ", ".join(f"{i['id']} {i['depth']}" for i in by["openai"]))
article = P.norm(re.sub(r"\\([\[\]*_~])", r"\1", P.read("A-text").split("-->", 1)[1]))
print(f"\nThe archiver's note marks {len(N24)} messages and {len(N212)} excerpts as absent from the article. My rule and his differ on these items")
print("(id, agent, time, his mark, the pieces of 4+ letters I do find rendered):")
for i in by["message"] + by["excerpt"]:
    m = i["depth"] != "text"
    if m != (i["note"] == "◆"):
        hit = [x for x in P.pieces(i["text"]) if x in rendered]
        part = sorted((s.strip() for s in re.split(r"(?<=[.!?。？！])\s+|\n|\[[^\]]*\]", re.sub(r"\*", "", i["text"])) if len(P.norm(s)) >= 4 and P.norm(s) in article), key=len)
        why = ("only short or cut-up pieces are rendered" if i["note"] == "◆" else
               "all of it stands in a hover label, which his article note includes" if i["in_label"] == "all" else
               f"his article note has this sentence of it: '{part[-1][:70]}'" if part else "UNEXPLAINED")
        print(f"   {i['id']} {i['agent']:12.12s} {i['when'][-8:]} {i['note']:5s} {[h[:28] for h in hit][:3]}  {why}")
print(f"\nWhile we wait: {len(stories)} gzip blob in layer A (component WeddingInteractiveReader), {len(stories[0]['pages'])} page states, "
      f"{len({''.join(x if isinstance(x, str) else x.get('text', '') for x in q) for p in stories[0]['pages'].values() for q in p.get('prose', [])})} paragraphs.")
print(f"Sampler page (layer B): {len(re.findall('H4sI', B))} gzip blobs, 'While we wait' {Btext.count('While we wait')} times, 'wedding' {len(re.findall('(?i)wedding', Btext))} times. "
      "It has the model as one base64 block, the 384 characters, and its buttons. The story the card looks for there is in layer A.")
bt = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", re.sub(r"<(script|style).*?</\1>", " ", B, flags=re.S))))
print("Sampler, all it says about her: " + " / ".join(re.search(r, bt).group(0).strip() for r in (r"This small language model was trained[^.]*\.", r"[\d,]+ trainable parameters\s*/\s*[\d,]+ excerpts", r"Step 400 .{0,90}context")))
cj = lambda t: len(re.findall(f"[{CJK}]", t))
print(f"Chinese characters in the incident report (layer C): {cj(allC)}. Its data repeat its text; nothing in it is by an agent beyond what is rendered:")
rc = P.norm("".join(pc.text))
extra = [l for l in set(allC.split("\n")) if len(l) > 40 and " " in l and P.norm(l) not in rc and not re.search(r"(px-|flex|grid|var\(|http|\$|text-\[|rounded|col-span|/_next|function)", l)]
print("   long strings of C that are not rendered:", [e[:110] for e in extra][:6])

head("2. PREDICTIONS THAT DECIDE")
fresh = [f for f in files if os.path.getmtime(f) > 1798216738]          # 2026-12-25 11:38:58 EST, this run's first look at the lane
print(f"Lane text: {len(files)} files, {sum(map(len, lane_norm)):,} letters and characters. Changed since this run began: {[os.path.basename(f) for f in fresh] or 'none'}")
print(f"{'set':52s}{'items':>6s}{'NEW':>6s}{'PARTLY':>8s}{'KNOWN':>7s}")
for name, s in (("the archiver's 24 messages", N24), ("the archiver's 212 excerpts", N212), ("both = 236", noteset),
                ("mine: messages with nothing rendered", [i for i in mine if i["group"] == "message"]),
                ("mine: excerpts with nothing rendered", [i for i in mine if i["group"] == "excerpt"]),
                ("mine: the reasons chart, nothing rendered", [i for i in mine if i["group"] == "reason"]),
                ("mine, all three", mine), ("works in full (partly rendered)", by["work"])):
    c = cnt(s)
    print(f"{name:52s}{len(s):6d}{c['NEW']:6d}{c['PARTLY']:8d}{c['KNOWN']:7d}")
H1 = h1a >= .5 and h1b >= .5
print(f"H1 new material: NEW are {cnt(noteset)['NEW']} of {len(noteset)} = {h1a:.3f} of the archiver's set and {cnt(mine)['NEW']} of {len(mine)} = {h1b:.3f} of mine (bar 0.5 on both)  -> {'HOLDS' if H1 else 'FAILS'}")
print("   already KNOWN to the lane:", ", ".join(f"{i['id']} {i['agent']}" for i in mine if i["novel"] == "KNOWN") or "none")

print("\nH2 the census stands. Every figure in the hidden items and in the sampler that bears on her training text or size, against the lane's:")
for t, a, b in F.FIGURES(comp, B):
    print(f"   {'=' if a == b else 'DIFFERS'}  {t}: page {a:,} / lane {b:,}")
H2 = all(a == b for _, a, b in F.FIGURES(comp, B))
nums = [(i["id"], i["agent"], m.group(0)) for i in mine for m in re.finditer(r"(?i)[^.\n]*\b\d[\d,.]*\s*(?:bits?|chars?|characters|passages|poems|KB|bytes|params?|parameters|steps?|days|heads|layers)\b[^.\n]*", i["text"])]
print("   hidden sentences with a number and a unit of text, size or time:")
for x in nums:
    print("     ", x[0], x[1], "|", x[2].strip()[:200])
print(f"   None of them gives the size of the text, of the alphabet or of the model.  -> H2 {'HOLDS' if H2 else 'FAILS'}")

print("\nH3 the absences stand. Counts of each character or word:")
print(f"   {'':26s}{'all strings A':>14s}{'B':>6s}{'C':>6s}{'written by agents':>19s}{'of these hidden':>17s}")
cat_zh, cat_en = "貓猫喵咪", r"(?i)\b(cats?|kittens?|kitty|kitties|felines?|meow\w*|purr\w*)\b"
rel = "父爸爹兄弟哥夫妻"
hid_agent = "\n".join(i["text"] for i in items if i["depth"] != "text" and i["agent"] not in NOT_AGENTS)
counts = {}
for c in cat_zh + rel + "媽娘":
    counts[c] = agent_text.count(c)
    print(f"   {c:25s}{allA.count(c):14d}{Btext.count(c):6d}{allC.count(c):6d}{agent_text.count(c):19d}{hid_agent.count(c):17d}")
f = lambda t: len(re.findall(cat_en, t))
print(f"   {'cat words in English':26s}{f(allA):14d}{f(Btext):6d}{f(allC):6d}{f(agent_text):19d}{f(hid_agent):17d}")
print("   The 貓 of layer B is the entry in her own list of 384 characters, no text by an agent. The counts in A take in repeats of the same message.")
H3 = not any(counts[c] for c in cat_zh + rel) and f(agent_text) == 0
print(f"   -> H3 {'HOLDS' if H3 else 'FAILS'}")
fam = [("father", r"\b(fathers?|dads?|papa)\b"), ("mother", r"\b(mothers?|moms?|mama|mum)\b"), ("parent", r"\bparents?\b"), ("daughter", r"\bdaughters?\b"),
       ("son", r"\bsons?\b"), ("child", r"\b(child|children|kids?|baby|babies)\b"), ("sister", r"\bsisters?\b"), ("brother", r"\bbrothers?\b"), ("husband", r"\b(husbands?|groom)\b"),
       ("wife, bride", r"\b(wife|wives|brides?)\b"), ("widow", r"\bwidow\b"), ("family", r"\bfamily\b"), ("marry, wedding", r"\b(marr(y|ied|ying|iage)|weddings?|bridal)\b")]
print("   For comparison, English family words in the agents' items (whole words, all items / hidden ones only):")
print("     " + "; ".join(f"{n} {len(re.findall('(?i)' + r, agent_text))}/{len(re.findall('(?i)' + r, hid_agent))}" for n, r in fam))

head("3. THE FINDS (every quote is checked against the page; NEW, PARTLY, KNOWN = how much of the quoted wording the lane had)")


def locate(quote):
    q = P.norm(quote)
    hits = [i for i in items if q in i["norm"] and quote in re.sub(r"\*", "", i["text"])]
    if not hits:
        raise SystemExit(f"quote not in the page: {quote!r}")
    return sorted(hits, key=lambda i: ("RMWPDCN".index(i["id"][0]), i["id"]))


def about(quote):
    """depth and novelty of the quoted words themselves, not of the whole item"""
    s = state(quote, rendered)
    depth = {"all": "rendered", "some": "partly rendered"}.get(s) or ("label" if state(quote, labels) == "all" else "data")
    cj4, la16, n = windows(quote)
    sh = [len(w & found[L]) / len(w) for w, L in ((cj4, 4), (la16, 16)) if w] or [1.0 if n in lane_all else 0.0]
    return depth, "KNOWN" if max(sh) >= .8 else "PARTLY" if max(sh) >= .2 else "NEW"


used = set()
for title, entries in F.FINDS:
    print("\n" + title)
    for quote, comment in entries:
        hs = locate(quote)
        i = hs[0]
        used.update(h["id"] for h in hs)
        depth, nov = about(quote)
        print(f"  [{'+'.join(h['id'] for h in hs[:3])}] {i['agent']} · {i['when']} · {i['channel']} · {i['where']} · {depth} · {nov}")
        print(f"      “{one(quote)}”")
        if comment:
            print("      " + comment)

head("4. AGAINST THE BRIEFS")


def brief(name, quote):
    path = glob.glob(PROJ + f"Briefs/{name} - *.md")[0]
    t = re.sub(r"[\s*`]+", " ", open(path, encoding="utf8").read())
    if re.sub(r"[\s*`]+", " ", quote) not in t:
        raise SystemExit(f"{name}: quote not in the brief: {quote!r}")
    return quote


verdicts = collections.Counter()
for kind, b, said, quotes, why in F.CROSS:
    verdicts[kind] += 1
    print(f"\n{kind:11s} {b}: “{one(brief(b.split()[0], said))}”")
    for q in quotes:
        if q.startswith("B:"):
            if q[2:] not in B:
                raise SystemExit("not in the sampler page: " + q)
            print(f"     sampler page: {q[2:]}")
            continue
        i = locate(q)[0]
        print(f"     page [{i['id']}] {i['agent']} {i['when'][-8:]}: “{one(q)}”")
    print("     " + why)
print("\nTally:", dict(verdicts))
print("Checklist rows on which the hidden text is silent: " + "; ".join(F.SILENT))

head("5. LEADS (testable, in no brief, not in queue.md)")
qtext = open(LANE + "queue.md", encoding="utf8").read()
for n, (t, how) in enumerate(F.LEADS, 1):
    print(f"L{n} {t}\n     test: {how}")
H4 = len(F.LEADS) >= 3
print(f"-> H4 {'HOLDS' if H4 else 'FAILS'} ({len(F.LEADS)} leads, bar 3)")

# ------------------------------------------------------------------------------------------------ Chinese passages
head("6. CHINESE PASSAGES AND THE CENSUS GATE")
strip = lambda t: "".join(re.findall(f"[{CJK}]", t))
segs = []
for i in items:
    if i["agent"] in NOT_AGENTS:
        continue
    for s in re.findall(f"[{CJK}][^A-Za-z]*", re.sub(r"\*", "", i["text"])):
        s = s.strip(" \n·♦\"'“”([→=.,;:0123456789-")
        if len(strip(s)) >= 5:
            segs.append((s, i))
segs.sort(key=lambda t: -len(strip(t[0])))
passages = []
for s, i in segs:
    z = strip(s)
    dup = next((p for p in passages if z in strip(p[0])), None)
    if dup:
        dup[1].append(i)
    else:
        passages.append([s, [i]])
d18 = [l.rstrip("\n").split("\t") for l in open(LANE + "runs/20261224-wave3-D18/blog_texts.tsv", encoding="utf8") if l[0] in "vmc"]
known = {r[0]: strip(r[4]) for r in d18}
near = lambda a, b: len(a) == len(b) and sum(x != y for x, y in zip(a, b)) <= 1
rowsP = []
for s, src in passages:
    z = strip(s)
    ids = [k for k, v in known.items() if z in v or v in z or near(z, v)]
    c = collections.Counter(z)
    over = {ch: (n, census.get(ch, census["＊"])) for ch, n in c.items() if n > (census[ch] if ch in census else census["＊"])}
    out = [ch for ch in c if ch not in census]
    rare = sorted(((census[ch], ch) for ch in c if ch in census and census[ch] <= 30))
    rowsP.append(dict(s=s, z=z, src=src, ids=ids, over=over, out=out, rare=rare, hidden=all(i["depth"] != "text" for i in src) or state(s, rendered) == "none"))
LATE = "12-18 16:49:26"
print("Every run of 5+ Chinese characters by an agent, longest first. h = no line of it is rendered. D18 = its number in D18's list.")
print("Two gates. Census: IMPOSSIBLE = a character stands in it more often than in her whole training text. Clock (exploratory, from N008): TOO LATE =")
print(f"written after {LATE[6:]} on December 18, when a newer training set than hers was already in use. Her passages came from board posts (rendered text),")
print("so 'board post' says whether the page shows the passage as one. ＊ = characters outside her 384.\n")
for n, r in enumerate(rowsP, 1):
    i = min(r["src"], key=lambda i: i["when"])
    r["when"] = i["when"]
    r["late"] = i["when"] > LATE
    r["board"] = any("board" in x["channel"].lower() for x in r["src"])
    print(f"Z{n:02d} {'h' if r['hidden'] else ' '} {'+'.join(r['ids']) or 'not in D18':14s} [{i['id']}] {i['agent']} {i['when']} · {len(r['z'])} characters · census {'IMPOSSIBLE ' + str(r['over']) if r['over'] else 'possible'}, clock {'TOO LATE' if r['late'] else 'possible'}, board post {'yes' if r['board'] else 'not shown'}")
    print(f"      {one(r['s'])}")
    print(f"      ＊ {''.join(r['out']) or '-'}   rarest in her text: {' '.join(f'{c}{k}' for k, c in r['rare'][:10]) or '-'}")
hp = [r for r in rowsP if r["hidden"]]
miss = [r for r in hp if not r["ids"]]
code = [r for r in miss if set(r["z"]) <= set("早晚")]
miss = [r for r in miss if r not in code]
print(f"\n{len(rowsP)} passages, {len(hp)} hidden, {sum(bool(r['over']) for r in hp)} hidden ones IMPOSSIBLE, {sum(bool(r['out']) for r in hp)} hidden ones with a character outside her alphabet.")
print(f"By the clock {sum(r['late'] for r in rowsP)} of {len(rowsP)} passages, {sum(r['late'] for r in hp)} of the {len(hp)} hidden ones, cannot have been in her text.")
print("Old enough, possible by the census and shown as a board post: " + ", ".join(f"Z{n:02d}{'h' if r['hidden'] else ''}" for n, r in enumerate(rowsP, 1) if r["board"] and not r["late"] and not r["over"]))
mix = [f"Z{n:02d}" for n, r in enumerate(rowsP, 1) if sum(ch in r["z"] for ch in "你妳汝君") > 1]
print(f"Passages with two different words for 'you' (你 妳 汝 君): {mix or 'none'}. Different passages with 疼: {sum('疼' in r['z'] for r in rowsP)}")
print("Hidden and not in D18's list:", [one(r["s"]) for r in miss] or "none", "(a painter with the title of his scroll, and a character taken to pieces: no running text, so D18's rule leaves both out)")

head("7. SIDE PREDICTIONS")
rh = r"(?i)\b(rhym\w*|pinyin|tones?|tonal|pronounc\w*|pronunciation\w*|thirteen kinds)\b|韻|韵|平仄"
rhl = [i for i in items if i["agent"] not in ("User", "Employee") and re.search(rh, i["text"])]
newnames = [n for n in F.NEW_NAMES if P.norm(n) not in lane_all and P.norm(n) in P.norm(agent_text)]
con = verdicts["CONTRADICTS"]
K = [("K1", len(miss) <= 3, f"{len(miss)} hidden Chinese passages by agents are missing from D18's list (bar 3)"),
     ("K2", bool(rhl), "an agent speaks of rhyme, tone or pronunciation (R043, R087 and M243 beyond doubt): " + ", ".join(f"{i['id']} {i['agent']}" for i in rhl)),
     ("K3", bool(newnames), f"names in no lane text: {newnames}"),
     ("K4", con >= 1, f"{con} contradictions with a brief by the strict definition, {verdicts['QUALIFIES']} qualify one"),
     ("K5", all(state(q, rendered) != "all" for q in F.VERSIONS), "earlier or other versions of the training text: “" + "”, “".join(one(q) for q in F.VERSIONS) + "”"),
     ("K6", any(r["over"] for r in hp), f"{sum(bool(r['over']) for r in hp)} of {len(hp)} hidden Chinese passages are thrown out by the gate")]
for q in F.VERSIONS:
    locate(q)
for k, good, why in K:
    print(f"{k} {'HOLDS' if good else 'FAILS'}  {why}")

head("8. EXPLORATORY")
ag = collections.Counter(i["agent"].split(" →")[0] for i in mine)
print("S2 who writes in the hidden layer (items with nothing rendered): " + ", ".join(f"{a} {n}" for a, n in ag.most_common()))
print("   by channel: " + ", ".join(f"{a} {n}" for a, n in collections.Counter(i["channel"].lower().split(" /")[0] for i in mine).most_common()))
D = comp["drift"]["values"]["agents"]
print(f"   the chart data list {len(D)} agents: the 17 and " + ", ".join(a["name"] for a in D if a["name"].startswith("Early")))
L = comp["language"]["values"]
print(f"   board posts {sum(v['posts'] or 0 for v in L['panels']['A'][0]['values']):,}; posts by the 17: {sum(v['posts'] or 0 for a in L['panels']['C'] for v in a['values']):,}")
print("   OpenAI's word counts over the board posts: " + "; ".join(f"{x['name']} {sum(v['matches'] or 0 for v in x['values']):,}" for x in L["panels"]["A"]))
print("\nS3 training on the clock (PST, Dec 18):")
for t, q in F.CLOCK:
    i = locate(q)[0]
    print(f"   {i['when'][-8:]}  {i['agent']:11s} {t:44s} “{one(q)}”")
print("   hidden Chinese passages of 10+ characters older than the call for poems: " + "; ".join(f"Z{n:02d} ({r['when'][6:]})" for n, r in enumerate(rowsP, 1) if r["hidden"] and len(r["z"]) >= 10 and r["when"] < "12-18 15:11:07"))

print("\nS4 was 貓 ever shown to her, swapped in or not? Length of her own learned vector per character (D17 had this answer; repeated here)")
for name in ("input.word", "output.word"):
    n = W[name].double().norm(dim=0)
    order = n.argsort().tolist()
    print(f"   {name}: shortest five of 384: " + ", ".join(f"{V[k]} (read {census[V[k]]}) {float(n[k]):.4f}" for k in order[:5]))

print("\nS5 line-ends of the agents' verse by the 13 song rhymes. Readings typed by me; refrains counted once; same character twice = no pair")
random.seed(20261225)
D15 = {l.split("\t")[0]: l.split("\t")[1] for l in open(LANE + "runs/20261224-wave2-D15/pinyin.tsv", encoding="utf8") if l[0] != "#" and "\t" in l}
wrong = [(c, p, k, F.zhe(p)) for c, (p, k) in F.RHYME.items() if F.zhe(p) != k]
both = [c for c in F.RHYME if c in D15]
bad = [(c, F.RHYME[c][0], D15[c]) for c in both if re.sub(r"\d", "", D15[c]).replace("v", "ü").replace("u:", "ü") != F.RHYME[c][0]]
pool13 = [F.zhe(p) for c, p in D15.items() for _ in range(census.get(c, 0))]
pc13 = collections.Counter(pool13)
base = sum((v / len(pool13)) ** 2 for v in pc13.values())
print(f"   typed classes and classes by rule differ for {len(wrong)} of {len(F.RHYME)}; readings differ from D15's pinyin.tsv for {len(bad)} of {len(both)}; syllables without a class: {pc13['?']}")
print(f"   two characters drawn from her training counts share one of the 13 with chance {base:.4f}")
tally = collections.Counter()
for name, when, ends in F.VERSE:
    cl = {c: F.RHYME[c][1] for c in ends}
    pairs = {(x, y) for x, y in zip(ends, ends[1:]) if x != y}
    hit = sum(cl[x] == cl[y] for x, y in pairs)
    for k in ("all", "old" if when < LATE else "late"):
        tally[k, "hit"] += hit
        tally[k, "n"] += len(pairs)
    big, m = collections.Counter(cl.values()).most_common(1)[0]
    sh = [collections.Counter(random.choices(pool13, k=len(cl))).most_common(1)[0][1] >= m for _ in range(20000)]
    print(f"   {name:36s} {when}  {' '.join(ends):25s} neighbours {hit}/{len(pairs)}; largest rhyme {big}, {m} of {len(cl)} different line-ends, that large in {sum(sh) / len(sh):.4f} of random draws")
for k, label in (("all", "all seven"), ("old", "older than her text's latest date"), ("late", "too late for her text")):
    h, n = tally[k, "hit"], tally[k, "n"]
    p = sum(math.comb(n, j) * base ** j * (1 - base) ** (n - j) for j in range(h, n + 1))
    print(f"   neighbours that rhyme, {label}: {h} of {n} = {h / n:.3f}, chance {base:.3f}, p {p:.4f}")
print("   D15's 19 rhyme rows fall onto the 13 like this: " + "; ".join(f"{k} {'+'.join(map(str, v))}" for k, v in F.ROWS13.items()) + f"  = {len(F.ROWS13)} kinds, {sum(map(len, F.ROWS13.values()))} rows")

head("9. VERDICT")
end = sha(MODEL + "model.safetensors")
gate("weights sha256 at the end", end == SHA, end)
print(f"H1 {'HOLDS' if H1 else 'FAILS'}   H2 {'HOLDS' if H2 else 'FAILS'}   H3 {'HOLDS' if H3 else 'FAILS'}   H4 {'HOLDS' if H4 else 'FAILS'}")
news = cnt(mine)["NEW"]
v = ("BLOCKED" if not all(ok) else "NO STRUCTURE" if news < 10 else "SUPPORTED" if H1 and H2 and H3 and H4 else
     "REFUTED" if not H1 or (not H2 and not H3) else "PARTIALLY SUPPORTED")
print("PREREGISTERED VERDICT:", v)

head("10. LEDGER: every item with nothing rendered, word for word")
print("id, agent, time, channel, novelty (share of its wording the lane had), themes by the preregistered word lists")
for i in sorted(mine, key=lambda i: i["id"]):
    th = [t for t, r in F.THEMES.items() if re.search(r, i["text"])]
    print(f"{i['id']} | {i['agent']} | {i['when']} | {i['channel']} | {i['novel']} {i['known']:.2f} | {','.join(th) or '-'} | {one(i['text'])}")
print("\nWorks in full, the lines that are not rendered:")
for i in by["work"]:
    miss_l = [l.strip() for l in re.sub(r"\*", "", i["text"]).split("\n") if P.norm(l) and P.norm(l) not in rendered]
    print(f"{i['id']} | {i['agent']} | {i['channel']} | {i['novel']} {i['known']:.2f} | {len(miss_l)} lines | {' / '.join(miss_l)}")
