"""verify.py - D58 once more with separate code: no import from analyze.py, pages.py or finds.py, no torch.
The page is read with regular expressions on the raw file instead of an HTML parser and the data rows.

run:  nice -n 15 taskset -c 8-15 ~/Projects/daughter-eim1/.venv/bin/python verify.py > verify.txt
"""
import base64, collections, glob, gzip, hashlib, html, json, math, os, re, struct, sys

HOME = os.path.expanduser("~")
RUN = os.path.dirname(os.path.abspath(__file__)) + "/"
LANE = HOME + "/.hermes/profiles/maple/cron/daughter-lane/"
PROJ = "~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/"
SRC = PROJ + "Sources/"
bad = 0


def check(name, good, detail=""):
    global bad
    bad += not good
    print(f"{'PASS' if good else 'FAIL'}  {name}  {detail}")


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def flat(t):
    return "".join(ch for ch in t.lower() if ch.isalnum())


out = open(RUN + "output.txt", encoding="utf8").read()
part = {int(m.group(1)): m.start() for m in re.finditer(r"(?m)^(\d+)\. [A-Z]", out)}
sec = lambda n: out[part[n]:part.get(n + 1, len(out))]

# --- files
W = HOME + "/Projects/daughter-eim1/weights/daughter-eim1/"
SHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
check("weights sha256", digest(W + "model.safetensors") == SHA, SHA)
listed = open(SRC + "SHA256SUMS.txt", encoding="utf8").read()
exact = ["openai/openai-retrospective.html", "openai/openai-incident-report.html", "sampler/sampler-page.html", "sampler/translation.js", "sampler/bilingual.css", "sampler/mt/NOTICE.txt"]
check("six exact copies are the archive's", all(any(l.startswith(digest(SRC + f)) and l.rstrip().endswith(f) for l in listed.splitlines()) for f in exact))
reg, now = open(RUN + "PREREG-as-registered.md", encoding="utf8").read(), open(RUN + "PREREG.md", encoding="utf8").read()
check("the registered text is unchanged and later notes stand under Deviations", now.startswith(reg.rstrip("\n")) and digest(RUN + "PREREG-as-registered.md").startswith("80db1da82df1d7fa"))

# --- the page, by regular expressions
A = open(SRC + exact[0], encoding="utf8").read()
C = open(SRC + exact[1], encoding="utf8").read()
B = open(SRC + exact[2], encoding="utf8").read()
unesc = lambda t: html.unescape(re.sub(r"\\+u([0-9a-f]{4})", lambda m: chr(int(m.group(1), 16)), re.sub(r"\\+[nrt]", " ", t))).replace("\\", "")
soup = flat(unesc(A))
seen = flat(html.unescape(re.sub(r"<[^>]+>", " ", re.sub(r"<(script|style|template)\b.*?</\1>", " ", A, flags=re.S))))
labels_raw = [html.unescape(x) for x in re.findall(r'aria-label="([^"]*)"', re.sub(r"<script\b.*?</script>", " ", A, flags=re.S))]
labels = flat(" ".join(labels_raw))
Q = r'\\"'
S = r'((?:\\\\\\"|(?!\\\\\\")(?!\\").)*)'          # a string inside the escaped data, with its own escaped quotes
dec = lambda s: json.loads('"' + json.loads('"' + s + '"') + '"')
msgs = [dec(m.group(2)) for m in re.finditer(Q + "type" + Q + ":" + Q + r"(add(?:BoardMessage|UserMessage|AgentReply|Note)|endSession)" + Q + r"(?:(?!" + Q + "type" + Q + ").)*?" + Q + "text" + Q + ":" + Q + S + Q, A)]
exc = [dec(m.group(1)) for m in re.finditer(Q + "text" + Q + ":" + Q + S + Q + "," + Q + "main" + Q, A)]
dots = [(m.group(1), dec(m.group(2))) for m in re.finditer(Q + "minute" + Q + r":([\d.]+)," + Q + "source" + Q + ":" + Q + S.replace("(", "(?:", 1) + Q + "," + Q + "count" + Q + r":\d+," + Q + "quote" + Q + ":" + Q + S + Q, A)]
evq = [(m.group(1), dec(m.group(2))) for m in re.finditer(Q + "minute" + Q + r":([\d.]+)," + Q + "quote" + Q + ":" + Q + S + Q, A)]
why = collections.defaultdict(set)
for minute, q in dots + evq:
    why[round(float(minute), 4)].add(q)
check("252 messages, 270 excerpts, 166 dots, 144 messages in the reasons chart", (len(msgs), len(exc), len(dots), len(why)) == (252, 270, 166, 144), f"{len(msgs)}, {len(exc)}, {len(dots)}, {len(why)}")


def bits(t):
    p = [flat(x) for l in t.replace("*", "").split("\n") for x in re.split(r"\[[^\]]*\]", l)]
    p = [x for x in p if len(x) > 3]
    return p or [flat(re.sub(r"\[…\]|\[\.\.\.\]", "", l)) for l in t.replace("*", "").split("\n") if flat(re.sub(r"\[…\]|\[\.\.\.\]", "", l))]


dark = lambda t: not any(x in seen for x in bits(t))
n = (sum(map(dark, msgs)), sum(map(dark, exc)), sum(all(map(dark, v)) for v in why.values()))
check("nothing rendered: 23 messages, 226 excerpts, 115 of the reasons chart, together 364", n == (23, 226, 115) and "mine, all three                                        364" in out, str(n))

# --- the ledger
led = [m.groups() for m in re.finditer(r"(?m)^([MRPDC]\d{3}) \| (.*?) \| (.*?) \| (.*?) \| (NEW|PARTLY|KNOWN) ([\d.]+) \| (\S+) \| (.*)$", sec(10))]
check("ledger has 364 items", len(led) == 364, str(collections.Counter(l[0][0] for l in led)))
miss = [l[0] for l in led if not all(flat(x) in soup for x in l[7].split(" / "))]
check("every ledger text stands word for word in the page's file", not miss, str(miss[:5]))
lit = [l[0] for l in led if any(x in seen for x in bits(l[7].replace(" / ", "\n")))]
check("no ledger text has a piece in the rendered text", not lit, str(lit[:5]))
lab = [l[0] for l in led if l[0][0] == "R" and not all(flat(x) in labels for x in l[7].split(" / "))]
check("every ledger text of the reasons chart stands in the hover labels", not lab, str(lab[:5]))

# --- novelty again: plain substring search in one long byte string
names = []
for pat in ("Briefs/*.md", "*.md"):
    names += glob.glob(PROJ + pat)
names += [LANE + "STATE.md", LANE + "queue.md"]
for d in os.listdir(LANE + "runs"):
    if "-xmas-" not in d and os.path.isdir(LANE + "runs/" + d):
        names += [f"{LANE}runs/{d}/{f}" for f in os.listdir(LANE + "runs/" + d) if f.rsplit(".", 1)[-1] in ("md", "txt", "tsv", "json")]
names = [f for f in names if os.path.isfile(f) and not f.endswith("D13/searches.txt")]
lane = "|".join(flat(open(f, encoding="utf8", errors="replace").read()) for f in names).encode()
hits = {}


def there(w):
    if w not in hits:
        hits[w] = w.encode() in lane
    return hits[w]


wrong, new, new_note = [], 0, 0
for iid, who, when, chan, cls, share, th, text in led:
    f = flat(text.replace(" / ", ""))
    chunks = re.findall(r"[\u3400-\u9fff]+|[^\u3400-\u9fff]+", f)
    sets = [{c[k:k + 4] for c in chunks if "\u3400" <= c[0] <= "\u9fff" for k in range(len(c) - 3)}, {c[k:k + 16] for c in chunks if not "\u3400" <= c[0] <= "\u9fff" for k in range(len(c) - 15)}]
    v = max([sum(map(there, s)) / len(s) for s in sets if s] or [float(there(f))])
    c = "KNOWN" if v >= .8 else "PARTLY" if v >= .2 else "NEW"
    new += c == "NEW"
    if c != cls or abs(v - float(share)) > .0051:
        wrong.append((iid, cls, share, round(v, 3)))
check("novelty of all 364 items recounted", not wrong, f"{new} NEW; differ: {wrong[:4]}")
check("H1: 354 of 364 = 0.973 and 228 of 236 = 0.966, both over 0.5", new == 354 and round(354 / 364, 3) == .973 and round(228 / 236, 3) == .966 and "228 of 236 = 0.966" in out and "354 of 364 = 0.973" in out)
note = open(SRC + "openai/OpenAI retrospective - messages embedded in the page.md", encoding="utf8").read()
one, three = note.split("\n## 2. ")[0], note.split("\n## 3. ")[1]
marked = [flat(m.group(1)) for m in re.finditer(r"(?m)^- \*\*.*?◆: (.*)$", three)]
ex_flat = collections.Counter(map(flat, exc))
check("the archiver's 212 excerpts are in my list, his 24 messages are counted", len(marked) == 212 and all(ex_flat[m] for m in marked) and len(re.findall(r"(?m)^\*\*Dec .*◆\s*$", one)) == 24)
kn = lambda f: (lambda s: "NEW" if max([sum(map(there, x)) / len(x) for x in s if x] or [float(there(f))]) < .2 else "")(
    [{c[k:k + 4] for c in re.findall(r"[\u3400-\u9fff]+", f) for k in range(len(c) - 3)}, {c[k:k + 16] for c in re.findall(r"[^\u3400-\u9fff]+", f) for k in range(len(c) - 15)}])
heads = [flat(m.group(1) or m.group(2)) for m in re.finditer(r"(?m)^\*\*Dec .*◆[ ]*\n\n(?:((?:>.*\n)+)|```text\n([\s\S]*?)```)", one)]
check("of the archiver's 236, 228 are NEW (24 + 204)", (sum(kn(m) == "NEW" for m in heads), sum(kn(m) == "NEW" for m in marked)) == (24, 204), f"{sum(kn(m) == 'NEW' for m in heads)} + {sum(kn(m) == 'NEW' for m in marked)}")

# --- census, from the raw bytes
raw = open(W + "model.safetensors", "rb").read()
hl = struct.unpack("<Q", raw[:8])[0]
o = json.loads(raw[8:8 + hl])["bias"]["data_offsets"]
b = struct.unpack("<384f", raw[8 + hl + o[0]:8 + hl + o[0] + 1536])
V = json.load(open(W + "config.json", encoding="utf8"))["vocab"]
cnt = {c: round(1690 * math.exp(x - b[0])) - 1 for c, x in zip(V, b)}
check("census: 57,330 characters, ~ 1,689, ＊ 1,864, 我 3,567, 你 2,695, 愛 1,558, 貓 0, 幸 0", [sum(cnt.values())] + [cnt[c] for c in "~＊我你愛貓幸"] == [57330, 1689, 1864, 3567, 2695, 1558, 0, 0])
check("the sampler page: 491,520 parameters, 1,689 excerpts, 163 KB, step 400, 384 characters", all(re.search(x, re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", B)))) for x in
      ("491,520 trainable", "1,689 excerpts", "163 KB", "Step 400", "384 characters in the vocabulary")))
check("the training figure: 13 themes, 1,689 passages, 14 of them names and family", (lambda t: len(t) >= 13 and sum(t[:13]) == 1689 and t[12] == 14)([int(x) for x in re.findall(Q + "count" + Q + r":(\d+)\}", A[A.index("Themes in the daughter’s training data"):] if "Themes in the daughter’s training data" in A else A[A.index("figure\\\":\\\"training"):])][:13]))

# --- the absences
blob = [json.dumps(json.loads(gzip.decompress(base64.b64decode(x))), ensure_ascii=False) for x in re.findall(r"H4sI[A-Za-z0-9+/=]{1000,}", A)]
every = lambda ch, t: t.count(ch) + t.lower().count("\\u%04x" % ord(ch)) + t.count("&#%d;" % ord(ch)) + t.lower().count("&#x%x;" % ord(ch)) + t.upper().count("".join("%%%02X" % x for x in ch.encode()))
zero = {ch: [every(ch, t) for t in (A + blob[0], B, C)] for ch in "貓猫喵咪父爸爹兄弟哥夫妻"}
check("0 貓 猫 喵 咪 父 爸 爹 兄 弟 哥 夫 妻 in both reports and the story, in any spelling; 貓 once in the sampler", len(blob) == 1 and all(v == [0, 0, 0] for k, v in zero.items() if k != "貓") and zero["貓"] == [0, 1, 0], str(zero["貓"]))
check("positive control: 媽 is there, in an excerpt that is not rendered", every("媽", A) >= 1 and any("媽" in x and dark(x) for x in exc))
allen = " ".join(msgs + exc + [q for _, q in dots + evq] + labels_raw + blob) + html.unescape(re.sub(r"<[^>]+>", " ", re.sub(r"<script\b.*?</script>", " ", A + C, flags=re.S)))
check("no cat in English either", not re.search(r"(?i)\b(cats?|kittens?|kitty|felines?|meow\w*|purr\w*)\b", allen))
check("'While we wait' is in the report (one packed story, 926 states) and not in the sampler", "While we wait" in blob[0] and len(json.loads(blob[0])["pages"]) == 926 and "While we wait" not in B and "H4sI" not in B)

# --- quotes in sections 3 and 4
quotes = re.findall(r"(?m)^      “(.*)”$", sec(3)) + re.findall(r"(?m)^     page \[.*?\] .*?: “(.*)”$", sec(4))
lost = [q for q in quotes if not all(flat(x) in soup for x in q.split(" / "))]
check(f"{len(quotes)} quotes of sections 3 and 4 stand in the page", len(quotes) > 60 and not lost, str(lost[:2]))
sound = "I'll give her thirteen kinds roughly and the other sounds too. Tone, consonants. Every character in one word she remembers the sound of."
check("Beauvoir's sentence: in a label, 15:29:31, not rendered", any(x.startswith("Agent Beauvoir. Time (PST) 15:29:31 PST") and sound in x for x in labels_raw) and "thirteenkinds" not in seen)
older = "It included the daughter’s own writing and the agents’ replies. The model in the wedding game used an earlier training set."
check("OpenAI's sentence on the training sets: in a label, 16:49:26, not rendered", any("Reported 16:49:26 PST" in x and older in x for x in labels_raw) and "usedanearliertrainingset" not in seen)
squeeze = lambda t: re.sub(r"[\s*`]+", " ", t)
crosses = re.findall(r"(?m)^(SUPPORTS|QUALIFIES|CONTRADICTS\*?) +(D\d\d): “(.*)”$", sec(4))
off = [(d, q) for k, d, q in crosses if squeeze(q) not in squeeze(open(glob.glob(PROJ + f"Briefs/{d} - *.md")[0], encoding="utf8").read())]
tal = collections.Counter(k for k, _, _ in crosses)
check("brief quotes stand in the briefs; 6 support, 8 qualify, 1 contradicts a rendered line", not off and dict(tal) == {"SUPPORTS": 6, "QUALIFIES": 8, "CONTRADICTS*": 1}, str(off[:2]))
check("the sampler's seal", '<span lang="zh-Hant" class="seal">花兒</span><h1>Daughter</h1>' in B)

# --- the Chinese passages and both gates
zs = re.findall(r"(?m)^Z(\d\d) (h| ) (.{14}) \[(\w+)\] (.*?) (12-\d\d \d\d:\d\d:\d\d) · (\d+) characters · census (.*?), clock (.*?), board post (.*)\n      (.*)\n      ＊ (\S+)", sec(6))
han = lambda t: re.findall(r"[\u3400-\u9fff]", t)
err = []
for num, h, d18, iid, who, when, size, cen, clk, brd, text, star in zs:
    c = collections.Counter(han(text))
    over = [ch for ch, k in c.items() if k > cnt.get(ch, cnt["＊"])]
    outside = {ch for ch in c if ch not in cnt}
    if (sum(c.values()) != int(size) or bool(over) != cen.startswith("IMP") or (when > "12-18 16:49:26") != (clk == "TOO LATE") or outside != set(han(star))
            or not all(flat(x) in soup for x in text.split(" / ") if flat(x)) or (h == "h") != dark(text.replace(" / ", "\n"))):
        err.append(num)
tot = (len(zs), sum(z[1] == "h" for z in zs), sum(z[8] == "TOO LATE" for z in zs), sum(z[8] == "TOO LATE" and z[1] == "h" for z in zs))
check("33 passages, 16 hidden, 14 too late, 5 of these hidden, none against the census", tot == (33, 16, 14, 5) and not err, f"{tot} {err}")
listed18 = "".join(han(open(LANE + "runs/20261224-wave3-D18/blog_texts.tsv", encoding="utf8").read()))
runs = {"".join(han(x)) for t in exc + msgs + [q for _, q in dots + evq] if dark(t) for x in re.split(r"[A-Za-z]+", t) if len(han(x)) >= 5}
fresh = sorted(r for r in runs if r not in listed18 and not any(r[k:k + 5] in listed18 for k in range(len(r) - 4)))
check("K1: hidden Chinese that D18 does not have is the painter's title and the character in pieces", len(fresh) == 2 and any("千里江山圖" in r for r in fresh) and any("監" in r for r in fresh), str(fresh))

# --- rhyme by thirteen kinds, own table of finals
KIND = {}
for k, fs in {"fahua": "a ia ua", "suobo": "e o uo", "miexie": "ie ve", "yiqi": "i v er", "gusu": "u", "huailai": "ai uai", "huidui": "ei ui", "yaotiao": "ao iao", "youqiu": "ou iu",
              "yanqian": "an ian uan van", "renchen": "en in un vn", "jiangyang": "ang iang uang", "zhongdong": "eng ing ong iong"}.items():
    for f in fs.split():
        KIND[f] = k


def kind(p):
    p = re.sub(r"[\d]", "", p).replace("ü", "v").replace("u:", "v")
    p = {"yi": "i", "ya": "ia", "ye": "ie", "yao": "iao", "you": "iu", "yan": "ian", "yin": "in", "yang": "iang", "ying": "ing", "yong": "iong", "yu": "v", "yue": "ve", "yuan": "van", "yun": "vn", "yo": "o",
         "wu": "u", "wa": "ua", "wo": "uo", "wai": "uai", "wei": "ui", "wan": "uan", "wen": "un", "wang": "uang", "weng": "eng", "er": "er", "r": "er"}.get(p, p)
    m = re.match(r"([jqx])u(.*)", p)
    p = m.group(1) + "v" + m.group(2) if m else p
    f = p if p in KIND else re.sub(r"^(zh|ch|sh|[bpmfdtnlgkhjqxrzcs])", "", p)
    return KIND[{"ue": "ve"}.get(f, f)]


read = {l.split("\t")[0]: l.split("\t")[1] for l in open(LANE + "runs/20261224-wave2-D15/pinyin.tsv", encoding="utf8") if "\t" in l and l[0] != "#"}
read.update({"扉": "fei1", "碎": "sui4", "泉": "quan2", "首": "shou3", "透": "tou4", "睡": "shui4", "刻": "ke4"})
mass = collections.Counter()
for ch, p in read.items():
    mass[kind(p)] += cnt.get(ch, 0)
base = sum(v * v for v in mass.values()) / sum(mass.values()) ** 2
tot, res = collections.Counter(), []
for name, when, ends, h, n_ in re.findall(r"(?m)^   (.+?) +(12-1\d \d\d:\d\d:\d\d)  (.+?) +neighbours (\d+)/(\d+);", sec(8)):
    e = ends.split()
    p = {(x, y) for x, y in zip(e, e[1:]) if x != y}
    k = sum(kind(read[x]) == kind(read[y]) for x, y in p)
    res.append((k, len(p)) == (int(h), int(n_)))
    for t in ("all", "old" if when < "12-18 16:49:26" else "late"):
        tot[t] += k
        tot[t + "n"] += len(p)
tail = lambda k, n: sum(math.comb(n, j) * base ** j * (1 - base) ** (n - j) for j in range(k, n + 1))
got = [(tot[t], tot[t + "n"], f"{tail(tot[t], tot[t + 'n']):.4f}") for t in ("all", "old", "late")]
check("rhyming neighbours: 12 of 47 (p 0.0101), old enough 7 of 36 (0.1478), too late 5 of 11 (0.0069), chance 0.123", len(res) == 7 and all(res) and round(base, 3) == .123 and got == [(12, 47, "0.0101"), (7, 36, "0.1478"), (5, 11, "0.0069")], f"{base:.4f} {got}")

# --- verdict and the index line
gates = re.findall(r"(?m)^GATE \d (PASS|FAIL)", out)
h = re.search(r"(?m)^H1 (\w+)   H2 (\w+)   H3 (\w+)   H4 (\w+)$", out).groups()
leads = len(re.findall(r"(?m)^L\d ", sec(5)))
rule = "BLOCKED" if "FAIL" in gates or len(gates) != 6 else "NO STRUCTURE" if new < 10 else "SUPPORTED" if h == ("HOLDS",) * 4 and leads >= 3 else "REFUTED" if h[0] == "FAILS" or h[1:3] == ("FAILS", "FAILS") else "PARTIALLY SUPPORTED"
check("verdict by the registered rule", f"PREREGISTERED VERDICT: {rule}" in out, f"{rule}, {len(gates)} gates, {leads} leads")
idx = open(RUN + "index_line.txt", encoding="utf8").read()
nums = [x for x in re.findall(r"\d[\d,:.]*\d|\d", re.sub(r"\[\[.*?\]\]|\(runs/.*?\)|D\d\d|2026-12-25", " ", idx))]
gone = [x for x in nums if x not in out]
check(f"{len(nums)} numbers of index_line.txt stand in output.txt", idx.count("\n") <= 1 and not gone, str(gone))
print("\nALL PASS" if not bad else f"\n{bad} FAILED")
sys.exit(bool(bad))
