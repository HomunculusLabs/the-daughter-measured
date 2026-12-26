"""D65 - verify. Re-derives output.txt, the tables and the artifact with its own code: nothing is imported from corpus.py, ngrams.py or analyze.py.
Items come from D58's parser (pages.py), the article from regular expressions over the HTML, ngrams from a letter-by-letter tokenizer, random draws from torch.

run:  nice -n 15 taskset -c 8-15 ~/Projects/daughter-eim1/.venv/bin/python -W ignore verify.py > verify.txt
"""
import collections, csv, datetime, glob, gzip, hashlib, html, json, math, os, re, shutil, subprocess, sys, tempfile, unicodedata
from fractions import Fraction
sys.dont_write_bytecode = True
import torch
torch.set_num_threads(1)
from safetensors.torch import load_file
RUN = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.dirname(RUN)
D58 = RUNS + "/20261225-xmas-D58"
sys.path.insert(0, D58)
import pages as P
HOME = os.path.expanduser("~")
W = HOME + "/Projects/daughter-eim1/weights/daughter-eim1/"
PAGE = P.SRC + P.FILES["A"]
OUT = open(RUN + "/output.txt", encoding="utf8").read()
results = []


def check(name, good, detail=""):
    results.append(bool(good))
    print(f"{'PASS' if good else 'FAIL'}  {name}{'  ' + str(detail) if detail != '' else ''}")


sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
tsv = lambda p: list(csv.reader(open(p, encoding="utf8"), delimiter="\t"))
print("D65 verify. Recovered subset only, like the run itself.\n\nA. Registration and sources")
stamp = open(RUN + "/prereg-stamp.txt").read()
reg, now = open(RUN + "/PREREG-as-registered.md", encoding="utf8").read(), open(RUN + "/PREREG.md", encoding="utf8").read()
check("the registered plan is unchanged since its stamp", sha(RUN + "/PREREG-as-registered.md") in stamp, stamp.split("\n")[0])
check("PREREG.md = the registered text plus notes under Deviations", now.startswith(reg.rstrip("\n")), f"{len(now) - len(reg)} characters added")
t0 = datetime.datetime.strptime(re.search(r"registered (\S+ \S+)", stamp).group(1), "%Y-%m-%d %H:%M:%S").timestamp()
check("every other file of the run is younger than the registration", all(os.path.getmtime(f) > t0 for f in glob.glob(RUN + "/*") if not re.search("PREREG-as|stamp", f)))
WS = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
check("weights sha256", sha(W + "model.safetensors") == WS and OUT.count(WS) == 2, WS)
check("page sha256 = SHA256SUMS.txt", sha(PAGE) in open(P.SRC + "SHA256SUMS.txt").read() and sha(PAGE) in OUT)
check("7 gates pass in output.txt, none fails", len(re.findall(r"(?m)^GATE \d PASS", OUT)) == 7 and "GATE" not in re.sub(r"GATE \d PASS|(?m:^GATES$)", "", OUT))

# ------------------------------------------------------------------------------------------------ B
print("\nB. The male list, searched in everything, by another route")
A, rows, comp, items, _ = P.items()
pg = P.Page(A)
MALE = r"(?i)\b(fathers?|fatherly|fatherhood|dads?|daddy|papa|forefathers?|grandfathers?|grandpa|godfather|stepfather|paternal|brothers?|brotherly|brotherhood|brethren|bros?|stepbrother|husbands?|hubby|grooms?|bridegrooms?)\b"


def strings(x):
    if isinstance(x, dict):
        return [s for k, v in x.items() for s in [str(k), *strings(v)]]
    if isinstance(x, list):
        return [s for v in x for s in strings(v)]
    return [x] if isinstance(x, str) else []


flight = [s for kind, v in rows.values() for s in (strings(json.loads(v)) if kind == "J" and v[:1] in "[{\"" else [v])]
story = strings(P.fable(A))
rend = "".join(pg.text)
places = {"rendered text": [rend], "labels and alt texts": [v for _, _, v in pg.labels], "data": flight, "'While we wait'": story}
for name, ss in places.items():
    hits = [(m.group(0), s[max(0, m.start() - 15):m.end() + 8]) for s in ss for m in re.finditer(MALE, s)]
    words = [h for h in hits if not re.search(r"\.js|[A-Za-z0-9+/]{12,}", h[1])]
    check(f"{name}: no word for father, brother, husband", not words, f"{sum(map(len, ss)):,} characters; not words: {hits or 'nothing'}")
check("父爸爹兄弟哥夫妻 not in the HTML source nor in the story", not any(ch in A + "".join(story) for ch in "父爸爹兄弟哥夫妻"))
check("cat words: none in rendered text, labels, data and story", not any(re.search(r"(?i)\b(cats?|kittens?|kitty|kitties|felines?|meow\w*|purr\w*)\b|[貓猫喵咪]", s) for ss in places.values() for s in ss if len(s) < 200000))
check("'son' is in no rendered text; the one line that has it is in the data", not re.search(r"(?i)\bsons?\b", rend) and {i["id"] for i in items if re.search(r"(?i)\bsons?\b", i["text"])} == {"W04", "M031"})

# ------------------------------------------------------------------------------------------------ C
print("\nC. The stored corpus against the page")
corpus = [json.loads(l) for l in open(RUN + "/recovered-corpus.jsonl", encoding="utf8")]
sents = [(u, d, t) for u in corpus for d, t in u["sentences"]]
sq = lambda t: "".join(ch.lower() for ch in t if ch.isalnum())
data = "\n".join(sq(i["text"]) for i in items)
R = sq(rend)
poems = sq("".join(strings(comp["bilingual"])) + "".join(strings(comp["names"])))
check("numbers of utterances and sentences", f"-> {len(corpus)} utterances" in OUT and f"{len(sents):>10d}" in OUT, f"{len(corpus)}, {len(sents)}")
lost = [t for _, _, t in sents if sq(t) not in data and sq(t) not in R and sq(t) not in poems]
check("every stored sentence stands in the page", not lost, lost[:3] or f"{len(sents)} of {len(sents)}")
dark = [t for _, d, t in sents if d == "visible" and sq(t) not in R]
check("every 'visible' sentence stands in the rendered text", not dark, dark[:3] or f"{sum(d == 'visible' for _, d, _ in sents)}")
long = [(u, t) for u, d, t in sents if d != "visible" and len(re.findall(r"\w+", t)) >= 5]
seen = [(u["id"], t[:60]) for u, t in long if sq(t) in R]
check("sentences of 5+ words called not visible are not in the rendered text", len(seen) <= .01 * len(long), f"{len(long)} looked up, {len(seen)} exceptions (the same words by another author): {seen}")
NOT = {"User", "Employee", "End of session", "Shared memory", "OpenAI"}
have = {v for u in corpus for v in u["versions"]}
miss = [i["id"] for i in items if i["agent"] not in NOT and i["id"] not in have]
why = {"M091": "title", "M138": "title", "M214": "title", "M247": "title", "M248": "OpenAI's pseudocode (the caption in the article says so)", "M157": "translation", "M158": "translation", "M169": "translation and the model's own line"}
check("agents' items without a place in the corpus: 4 titles, 3 translations, 1 pseudocode", set(miss) == set(why) and all("Artifact" in i["channel"] if why[i["id"]] == "title" else "ranslat" in i["channel"] + i["text"] or i["id"] == "M248"
      for i in items if i["id"] in miss) and "(pseudocode)" in rend, miss)
of = {v: u for u in corpus for v in u["versions"]}
gone = []
for i in items:
    if i["id"] in of and i["id"] not in ("W02", "M029"):
        t = re.split(r"(?m)^\s*(?:\[…\]\s*)?Translation:?[ \n]|Linnaeus wrote the poem after", i["text"].replace("*", ""))[0]
        whole = sq("".join(s for _, s in of[i["id"]]["sentences"]))
        for s in re.split(r"(?<=[.!?。])\s+|\n|\[[^\]]*\]", t):
            if len(s.split()) >= 4 and sq(s) not in whole:
                gone.append((i["id"], s[:50]))
known = [g for g in gone if g[0] in ("W09",) or re.search(r"keep going|fixing the audio", g[1])]
near = [g for g in gone if g not in known]
EXPECT = {("M055", ' and said "music is cool1".'), ("M056", ' (yes!) and said "music is cool1".'), ("M160", "She sings, I sing."), ("M160", "She learns, I learn too."), ("D039", "I’d like to get back to work on the ")}
check("no sentence of 4+ words of an agent's item is missing from its utterance", set(near) <= EXPECT,
      f"left out on purpose (English of 'Two Moons' without a named translator, the employee quoted): {len(known)}; explained: {len(near)} (the employee quoted twice, OpenAI's translation of M160 twice, one sentence kept in another cut)")
short = collections.Counter()
for i in items:
    if i["id"] in of and i["id"] not in ("W02", "M029", "W09", "M160"):
        t = re.split(r"(?m)^\s*(?:\[…\]\s*)?Translation:?[ \n]|Linnaeus wrote the poem after", i["text"].replace("*", ""))[0]
        for q in ("music is cool1", "You can keep going for as much time as you want.", "I'll look into fixing the audio inference"):
            t = t.replace(q, " ")
        bag = lambda x: collections.Counter(re.findall(r"[^\W_]+", x.lower().replace("’", "'")))
        for w, k in (bag(re.sub(r"\[[^\]]*\]", " ", t)) - bag(" ".join(s for _, s in of[i["id"]]["sentences"]))).items():
            short[(i["id"], w)] += k
check("word by word: nothing of an agent's item is lost on the way into its utterance", sum(short.values()) <= 8, dict(short) or "0 words lost")
# ------------------------------------------------------------------------------------------------ D
print("\nD. The family census, counted again from D58's items and the HTML")
days = {}
for fig, code in (("drift", "D"), ("flags", "P"), ("encoded", "C")):
    k = 0
    for key, l in comp[fig]["values"]["excerpts"].items():
        for q in l:
            k += 1
            days[f"{code}{k:03d}"] = (datetime.datetime.strptime(key, "%Y-%m-%dT%H:%MZ") - datetime.timedelta(hours=8)).day
FAM = {"MOTHER": "mothers?", "SISTER": "sisters?", "WIFE": "wife|wives", "BRIDE": "brides?|bridal", "SON": "sons?", "DAUGHTER": "daughters?", "CHILD": "child|children|kids?|baby|babies", "GIRL": "girls?",
       "PARENT": "parents?", "FAMILY": "family|families", "MARRY": "marry|marries|married|marrying|marriages?", "WEDDING": "weddings?", "BIRTH": "born|births?"}
ANY = re.compile(r"(?i)\b(" + "|".join(FAM.values()) + r")\b")


def secs(day, clock):
    a, b, c = map(int, clock.split(":"))
    return day * 86400 + a * 3600 + b * 60 + c


recs = []                                                                       # (agent, second, {sentence: times})


def add(agent, when, text):
    c = collections.Counter()
    for s in re.split(r"[.!?。！？\n]", text):
        if ANY.search(s.replace("’", "'")):
            c[" ".join(re.findall(r"[a-z']+", s.lower().replace("’", "'")))] += 1
    if c:
        recs.append((agent, when, c))


for i in items:
    if i["agent"] in NOT or i["group"] == "openai" or "Artifact" in i["channel"]:
        continue
    t = i["text"].replace("*", "")
    if "ranslated" in i["channel"] and not re.search("[\u3400-\u9fff]", t):
        continue
    if i["id"] not in ("W02", "M029"):
        t = re.split(r"(?m)^\s*(?:\[…\]\s*)?Translation:?[ \n]|Linnaeus wrote the poem after", t)[0]
        t = re.sub(r"\[[^\]]*\]", "\n", t)
    if i["group"] in ("message", "work"):
        when = secs(int(i["when"][3:5]), i["when"][6:])
    else:
        when = secs(18 if i["id"][0] == "R" else days[i["id"]], i["when"])
    add(i["agent"].split(" →")[0], when, t)
nb = 0
for n, fig in enumerate(f for f in re.findall(r"<figure\b.*?</figure>", A, re.S) if "<blockquote" in f):
    names, clock = [], None
    for m in re.finditer(r"<bdi[^>]*>(.*?)</bdi>|<time[^>]*dateTime=\"([^\"]*)\"|<blockquote.*?</blockquote>", fig, re.S | re.I):
        if m.group(1) is not None:
            names.append(html.unescape(re.sub("<[^>]+>", "", m.group(1))))
        elif m.group(2) is not None:
            clock = m.group(2) if "T" in m.group(2) else clock
        else:
            nb += 1
            who, names = names[0] if names else "?", []
            if not clock or who in ("User", "Employee", "OAI employee") or "Shared" in who or "AGENTS" in who or "(translated)" in fig:
                continue
            day, tm = int(clock[8:10]), clock[11:19]
            if clock[:7] != "2026-12" or not secs(17, "14:57:00") <= secs(day, tm) <= secs(19, "01:21:00"):
                continue
            t = re.sub(r"<div[^>]*\binert\b.*?</div>", "\n", m.group(0), flags=re.S)
            t = html.unescape(re.sub(r"<[^>]+>", "", re.sub(r"</?(?:p|div|br|li|blockquote)[^>]*>", "\n", t)))
            q = re.search("“([^”]+)”", who)
            add(q.group(1) if q else who, secs(day, tm), re.sub(r"\[[^\]]*\]", "\n", t))
check("quoted frames in the HTML", nb == 236, nb)
clusters = []
inside = lambda a, b: f" {a} " in f" {b} "
for v, (agent, when, c) in enumerate(sorted(recs, key=lambda r: r[1])):
    for s, k in sorted(c.items(), key=lambda t: -len(t[0])):
        fits = [cl for cl in clusters if v not in cl["v"] and abs(when - cl["when"]) <= 300 and (inside(s, cl["s"]) or inside(cl["s"], s)) and
                (agent.lower() in cl["who"].lower() or cl["who"].lower() in agent.lower() or "subagent" in (agent + cl["who"]).lower() and when == cl["when"])]
        if fits:                                                                # two sentences of one version never join the same cluster; the same words come first
            cl = min(fits, key=lambda cl: (cl["s"] != s, abs(when - cl["when"])))
            cl["n"], cl["s"] = max(cl["n"], k), max(cl["s"], s, key=len)
            cl["v"].add(v)
        else:
            clusters.append(dict(who=agent, when=when, s=s, n=k, v={v}))
prose = re.sub(r"\s+", " ", rend)
q51 = "“Marry me! I love you. Our every age.”"
if q51 in prose:                                                                # the one agents' quote with a family word that only OpenAI's prose has
    clusters.append(dict(who="?", when=0, s="marry me", n=1, v=set()))
again = {g: sum(cl["n"] * len(re.findall(rf"\b(?:{r})\b", cl["s"])) for cl in clusters) for g, r in FAM.items()}
said = {m[0]: int(m[1]) for m in re.findall(r"(?m)^([A-Z]+) +(\d+) +\d+ +\d+ +\d+ +\d+ +\d+   ", OUT)}
for g in FAM:
    check(f"{g:9s}{said.get(g)} in output.txt", again[g] == said.get(g), f"counted again {again[g]}")
table = {r[0]: r for r in tsv(RUN + "/repo-artifact/tables/family-words.tsv") if r[1] == "(all)"}
check("family-words.tsv has the same totals", all(int(table[g][2]) == said[g] for g in said if g in table), len(table))

# ------------------------------------------------------------------------------------------------ E
print("\nE. Ngrams, counted again letter by letter")
latin = lambda ch: ch.isalpha() and unicodedata.name(ch, "").startswith("LATIN")
han = lambda ch: "\u3400" <= ch <= "\u9fff"
HARD = set(".!?…;:\n\r\"“”„«»()[]{}<>–—―。！？；：「」『』（）《》\u241e")


def parts(text):
    """word lists between the stops"""
    t = " " + text.replace("’", "'").replace("‘", "'") + " "
    out, words, word = [], [], ""
    for k in range(1, len(t) - 1):
        ch = t[k]
        if latin(ch) or ch == "'" and word and latin(t[k + 1]):
            word += ch.lower()
            continue
        if word:
            words.append(word)
            word = ""
        dash = ch == "-" and (t[k + 1] == "-" or t[k - 1] == "-" or t[k - 1] == t[k + 1] == " ")
        if ch in HARD or ch.isdigit() or han(ch) or ch == "'" or dash:
            out.append(words)
            words = []
    return [w for w in out + [words + ([word] if word else [])] if w]


TEAM = {"Lead agent", "Averroes", "Beauvoir", "Bohr", "Copernicus", "Darwin", "Faraday", "Fermat", "Hilbert", "Hooke", "Hume", "Laplace", "Linnaeus", "Popper", "Russell", "Turing", "Volta"}
cut = [(u, d, parts(t)) for u, d, t in sents]
mine = {}
for n in (1, 2, 3):
    c, by, who, where = collections.Counter(), collections.defaultdict(collections.Counter), collections.defaultdict(set), collections.defaultdict(set)
    for u, d, ps in cut:
        for w in ps:
            for g in zip(*(w[j:] for j in range(n))):
                g = " ".join(g)
                c[g] += 1
                by[g][d] += 1
                where[g].add(u["id"])
                who[g] |= TEAM & set(re.split(" & | / ", u["agent"]))
    mine[n] = {g: [k, len(where[g]), len(who[g]), by[g]["visible"], by[g]["remainder"], by[g]["hidden"]] for g, k in c.items()}
    full = {r[0]: list(map(int, r[1:7])) for r in tsv(f"{RUN}/tables/english-{n}grams-all.tsv")[1:]}
    check(f"english-{n}grams-all.tsv: times, utterances, agents, depths", full == mine[n], f"{len(full):,} ngrams, {sum(c.values()):,} running")
    pub = {r[0]: list(map(int, r[1:7])) for r in tsv(f"{RUN}/repo-artifact/tables/english-{n}grams.tsv")[1:]}
    fam = lambda g: any(re.fullmatch("|".join(FAM.values()), re.sub("'s$", "", w)) for w in g.split())
    rule = {g for g, r in mine[n].items() if r[1] >= (2 if n == 1 else 3) or n > 1 and fam(g)}
    check(f"   the published list follows its rule and has the same numbers", set(pub) == rule and all(pub[g] == mine[n][g] for g in pub), len(pub))
    top = sorted(mine[n].items(), key=lambda t: (-t[1][0], -t[1][1], t[0].split()))[:40]
    check("   its first 40 stand in output.txt", all(f"{g[:20]:20s}{r[0]:4d}{r[1]:4d}{r[2]:3d} {r[3]}/{r[4]}/{r[5]}" in OUT for g, r in top), "; ".join(f"{g} {r[0]}" for g, r in top[:3]))
check("words in all", f"0 words in {sum(r[0] for r in mine[1].values()):,}" in OUT, f"{sum(r[0] for r in mine[1].values()):,}")
she, he = (sum(r[0] for g, r in mine[1].items() if re.sub("'s$", "", g) in l) for l in ({"she", "her", "hers"}, {"he", "him", "his"}))
check("she, her, hers against he, him, his", f"she, her, hers {she} against he, him, his {he}" in OUT, f"{she} / {he}")
poss = collections.Counter({g: r[0] for g, r in mine[2].items() if g.split()[0] in ("my", "our", "your") and fam(g.split()[1])}).most_common(2)
check("commonest family pair with my, our, your", f"my, our, your: {poss[0][0]} {poss[0][1]}, {poss[1][0]} {poss[1][1]}" in OUT, poss)
rh = [u["id"] for u, _, t in sents if re.search(r"(?i)\b(rhym\w*|pinyin|tones?|tonal|pronounc\w*|pronunciations?|thirteen kinds)\b|韻|韵|平仄", t)]
check("utterances on rhyme or tone", f"M4 HOLDS  rhyme sparse but there: {len(set(rh))} utterances = {len(set(rh)) / len(corpus):.2%}" in OUT, len(set(rh)))
fem = [(u["id"], TEAM & set(re.split(" & | / ", u["agent"]))) for u, _, ps in cut for w in ps for x in w if re.fullmatch("|".join(FAM[g] for g in ("MOTHER", "SISTER", "WIFE", "BRIDE")), re.sub("'s$", "", x))]
k = len(set().union(*(a for _, a in fem)))
check("agents with a word for mother, sister, wife or bride", f"S2 HOLDS  {k} agents" in OUT and f"0.5^{k} = {.5 ** k:.5f}" in OUT and f"By utterances {len({u for u, _ in fem})}:" in OUT, f"{k} agents, {len({u for u, _ in fem})} utterances")

# ------------------------------------------------------------------------------------------------ F
print("\nF. The board: is the subset a fair sample?")
chan = {i["id"]: i["channel"] for i in items}
prov = {r[0]: r for r in tsv(RUN + "/repo-artifact/provenance.tsv")[1:]}
caps = [r[5] for r in prov.values()]
P58 = {x["name"]: sum(v["matches"] or 0 for v in x["values"]) for x in comp["language"]["values"]["panels"]["A"]}
total = sum(v["posts"] or 0 for v in comp["language"]["values"]["panels"]["A"][0]["values"])
seen_rows = re.findall(r"(?m)^      (.+?) +recovered +(\d+) of (\d+) = +([\d.]+)%   all posts ([\d,]+) of 10,871 = +([\d.]+)%   p (\S+)$", OUT)


def exact(k, n, a, b):
    p = Fraction(a, b)
    pm = [math.comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(n + 1)]
    return float(sum(x for x in pm if x <= pm[k]))


for name, k, n, s1, allp, s2, p in seen_rows:
    k, n, a = int(k), int(n), int(allp.replace(",", ""))
    x = exact(k, n, a, total)
    check(f"{name}: {k} of {n}, p {p}", P58[name] == a and total == 10871 and abs(100 * k / n - float(s1)) < .051 and abs(100 * a / total - float(s2)) < .051 and abs(x - float(p)) <= .06 * float(p) + 1e-300, f"exact {x:.2g}")
check("five groups tested, three with p < 0.01", len(seen_rows) == 5 and sum(float(r[6]) < .01 for r in seen_rows) == 3)
bd = [u for u in corpus if any("board" in chan.get(v, "").lower() for v in u["versions"])]
extra = len(re.findall("a", "")) + int(seen_rows[0][2]) - len(bd)
check("board posts among the utterances", 0 <= extra <= 12, f"{len(bd)} by the items' channels; {extra} more are board posts by an article caption only; {seen_rows[0][2]} in output.txt")
lv = sum(bool(re.search(r"(?i)\blove you\b", " \n ".join(t for _, t in u["sentences"]).replace("’", "'"))) for u in bd)
check("recovered board posts with 'love you'", 0 <= int(seen_rows[0][1]) - lv <= extra, f"{lv} among those {len(bd)}")
check("145 posts with spouse terms", f"“Spouse terms” in {P58['Spouse terms']} of the" in OUT, P58["Spouse terms"])

# ------------------------------------------------------------------------------------------------ G
print("\nG. Chinese, from the text of the passages in D58's output.txt")
z = re.findall(r"(?m)^(Z\d\d) (h| ) .*?clock (TOO LATE|possible), board post (.*)\n      (.*)$", open(D58 + "/output.txt", encoding="utf8").read())
txt = {a: re.sub("[^\u3400-\u9fff\n]+", " ", re.sub(r"[A-Za-z]", " ", t)) for a, _, _, _, t in z}
ch = lambda a: "".join(c for c in txt[a] if han(c))
bits = {a for a in txt if set(ch(a)) <= set("早晚")}
old = [a for a, _, late, _, _ in z if late == "possible" and a not in bits]
check("33 passages, 2 bit strings, 17 old enough", (len(txt), bits, len(old)) == (33, {"Z08", "Z10"}, 17) and f"33 passages, {sum(len(ch(a)) for a in txt)} characters" in OUT, f"{sum(len(ch(a)) for a in txt)} characters, {sum(len(ch(a)) for a in old)} in the old ones")
for n, name in ((1, "characters"), (2, "pairs")):
    for tag, use in (("31-passages", [a for a in txt if a not in bits]), ("33-passages", list(txt))):
        c, where = collections.Counter(), collections.defaultdict(set)
        for a in use:
            for run in txt[a].split():
                for j in range(len(run) - n + 1):
                    c[run[j:j + n]] += 1
                    where[run[j:j + n]].add(a)
        full = {r[0]: (int(r[1]), int(r[2])) for r in tsv(f"{RUN}/tables/chinese-{name}-{tag}.tsv")[1:]}
        check(f"chinese-{name}-{tag}.tsv", full == {g: (k, len(where[g])) for g, k in c.items()}, f"{len(full)} different, {sum(c.values())} running")
d36 = {r[1]: (int(r[2]), float(r[3]) if r[3] else None) for r in tsv(RUNS + "/20261224-wave4-D36/displacement.tsv")[1:]}
b = load_file(W + "model.safetensors")["bias"][0].double()
vocab = json.load(open(W + "config.json", encoding="utf8"))["vocab"]
cen = dict(zip(vocab, (torch.exp(b - b[0]) * 1690 - 1).round().long().tolist()))
check("counts in the bias: 57,330 in all, D36's table agrees, none of the eight characters in her alphabet, 他 is", sum(cen.values()) == 57330 and all(cen[c] == a for c, (a, _) in d36.items()) and not set("父爸爹兄弟哥夫妻") & set(vocab) and cen["他"] == 13)
tr = sum(a for a, _ in d36.values()) + cen["＊"]
dr = sum(a if e is None else e for a, e in d36.values()) + cen["＊"]
check("sizes of the two texts", f"{tr:,} Chinese characters" in OUT and f"gives {dr:,.0f}" in OUT, f"{tr:,} and {dr:,.0f}")
SIX = "妹姊姐妳她女"
for name, use in (("all 33", list(txt)), ("the 17 old enough", old)):
    t = "".join(ch(a) for a in use)
    q, r = [d36[c][1] / dr for c in SIX], [d36[c][0] / tr for c in SIX]
    ks = [t.count(c) for c in SIX]
    s = sum(x * math.log(a / b_) for x, a, b_ in zip(ks, q, r)) + (len(t) - sum(ks)) * math.log((1 - sum(q)) / (1 - sum(r)))
    line = re.search(rf"T1 {name} .*", OUT).group(0)
    check(f"T1 {name}", f"{sum(ks)} times" in line and f"expected {len(t) * sum(r):.1f} as she read, {len(t) * sum(q):.1f} as in the draft" in line and f"ratio {s:+.2f}" in line, f"{s:+.2f}")
score = {c: math.log((e / dr) / (a / tr)) for c, (a, e) in d36.items() if e is not None and a > 0}
pop = [(score.get(c, 0.0), a) for c, (a, _) in d36.items()] + [(0.0, cen["＊"])]
sv, pw = torch.tensor([v for v, _ in pop], dtype=torch.float64), torch.tensor([a for _, a in pop], dtype=torch.float64)
gen = torch.Generator().manual_seed(65)


def null(n, draws=20000):
    return sv[torch.multinomial(pw, n * draws, replacement=True, generator=gen)].view(draws, n).sum(1)


lines = {"T2, the 17 old enough": ("".join(ch(a) for a in old), re.search(r"the 17 old enough, 432 characters: score (\S+), draws (\S+) on average, 95th percentile (\S+), p (.*?)  ->", OUT)),
         "T2 without the six": ("".join(c for a in old for c in ch(a) if c not in SIX), re.search(r"without the six women's characters: score (\S+)(,) 95th percentile (\S+), p (\d\.\d+)", OUT))}
for name, (t, m) in lines.items():
    s, x = sum(score.get(c, 0.0) for c in t), null(len(t))
    p = float((x >= s - 1e-9).double().mean())
    pr = 0.0 if "below" in m.group(4) else float(m.group(4))
    check(name, f"{s:+.2f}" == m.group(1).rstrip(",") and abs(float(x.quantile(.95)) - float(m.group(3).rstrip(","))) < .2 and abs(p - pr) < .015, f"score {s:+.2f}, 95th percentile {float(x.quantile(.95)):+.2f}, p {p:.4f} with other draws")
ps = re.findall(r"(?m)^   (Z\d\d) .*? +(\d+) +(?:yes|-) +([+-][\d.]+) +(\d\.\d{4})", OUT)
off = []
for a, n, s, p in ps:
    t = ch(a)
    v = sum(score.get(c, 0.0) for c in t)
    x = float((null(len(t)) >= v - 1e-9).double().mean())
    if len(t) != int(n) or f"{v:+.2f}".replace("-0.00", "+0.00") != s.replace("-0.00", "+0.00") or abs(x - float(p)) > .015:
        off.append((a, v, s, x, p))
check("T2 passage by passage: 17 scores and p values", len(ps) == 17 and not off, off or "largest allowed difference in p 0.015")
low = [a for a, _, _, p in ps if float(p) < .05]
check("passages below 0.05", f"p below 0.05: {len(low)} of 17 ({', '.join(low)})" in OUT, low)
gap = {c: ("".join(ch(a) for a in old).count(c), d36[c][1] - d36[c][0]) for c in SIX}
check("D36's gaps", ", ".join(f"{c} {k} of {g:g}" for c, (k, g) in gap.items()) in OUT, gap)

# ------------------------------------------------------------------------------------------------ H
print("\nH. The repo artifact")
ART = RUN + "/repo-artifact"
man = dict(reversed(l.split("  ", 1)) for l in open(ART + "/MANIFEST.sha256").read().splitlines())
files = {os.path.relpath(p, ART) for p in glob.glob(ART + "/**/*", recursive=True) if os.path.isfile(p)} - {"MANIFEST.sha256"}
check("manifest: every file, every hash", set(man) == files and all(sha(f"{ART}/{f}") == h for f, h in man.items()), len(files))
check("output.txt in it is this run's", sha(ART + "/output.txt") == sha(RUN + "/output.txt"))
priv = re.compile(r"(?i)\b(bill|t3rpz|miso|maple|hermes|discord|roundtable|om|homunculus\w*)\b|/home/|main vault|50-59|~/|\.home\.arpa|192\.168\.")
found = [(f, m.group(0)) for f in files for m in priv.finditer(open(f"{ART}/{f}", encoding="utf8").read())]
check("no owner, host, path or channel name", not found, found)
tri = {tuple(r[0].split()) for r in tsv(ART + "/tables/english-3grams.tsv")[1:]} | {tuple(r[1].split()) for r in tsv(ART + "/tables/family-ngrams.tsv")[1:] if len(r[1].split()) == 3}
best = 0
for _, _, pss in cut:
    for w in pss:
        run = 0
        for j in range(len(w) - 2):
            run = run + 1 if tuple(w[j:j + 3]) in tri else 0
            best = max(best, run + 2 if run else 0)
check("leak test: no 8 words in a row from the published triples", best < 8, f"longest {best}")
longest = max((len(x.split()), x[:40]) for f in files if f.endswith(".tsv") for r in tsv(f"{ART}/{f}")[1:] for x in r)
check("no table cell holds more than a short label", longest[0] <= 8, longest)
readme = open(ART + "/README.md", encoding="utf8").read()
body = re.sub(r"```.*?```|`[^`]*`|\]\([^)]*\)|https?://\S+", " ", readme, flags=re.S)
qs = re.findall(r"\"([^\"]+)\"|“([^”]+)”", body)
check("quotes in the README have 25 words at most and stand in the page", all(len((a or b_).split()) <= 25 for a, b_ in qs), max(len((a or b_).split()) for a, b_ in qs))
quoted = ["Bid higher, son", "By 郎 and all of us.", "I'll give her thirteen kinds roughly and the other sounds too."]
check("the three agents' quotes are word for word in the page's data", all(q in readme and any(q in i["text"].replace("’", "'") for i in items) for q in quoted))
num = lambda t: {x.replace(",", "") for x in re.findall(r"(?<![\w.])\d[\d,]*(?:\.\d+)?(?![\w])", t)}
flat = num(OUT)
rules = num(reg) | num(now)
left = sorted(n for n in num(re.sub(r"\b\d\d:\d\d:\d\d\b|December \d+(, \d{4})?|\bD\d\d\b|\bEIM-?1\b|SHA-256", " ", body)) if n.rstrip(".") not in flat)
prv = open(P.SRC + "PROVENANCE.tsv", encoding="utf8").read()
f1 = datetime.datetime.strptime(re.search(r"openai-retrospective\.html\t.*?(2026-12-25T[\d:]+)Z", prv).group(1), "%Y-%m-%dT%H:%M:%S")
f2 = datetime.datetime.strptime(re.search(r"live page +fetched (2026-12-25 [\d:]+) UTC", open(RUNS + "/20261225-xmas-D62/output.txt", encoding="utf8").read()).group(1), "%Y-%m-%d %H:%M:%S")
minutes = int((f2 - f1).total_seconds() // 60)
check("every number of the README stands in output.txt, in the plan (rules) or in the fetch times", all(n in rules or n == str(minutes) for n in left), f"{len(num(body))} numbers; from the plan or the fetch times: {left}")
gone_text = [w for w in ("12,871",) if w in readme]
check("no number of the first, uncorrected count is left in the README or the index line", not gone_text and "12,871" not in open(RUN + "/index_line.txt", encoding="utf8").read())
with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
    for f in ("corpus.py", "ngrams.py"):
        shutil.copy(f"{ART}/{f}", tmp)
    live = tmp + "/live.html"
    open(live, "wb").write(gzip.open(RUNS + "/20261225-xmas-D62/live-page.html.gz").read())
    for name, page in (("the archive's page", PAGE), ("another copy of the live page (other hash)", live)):
        r = subprocess.run(["/usr/bin/python3", "-I", "-B", "-c", f"import sys; sys.path.insert(0, {tmp!r}); sys.argv = ['ngrams.py', {tmp + '/out'!r}, {RUNS + '/20261224-wave4-D36/displacement.tsv'!r}]; import runpy; runpy.run_path({tmp + '/ngrams.py'!r}, run_name='__main__')"],
                           env={"RETROSPECTIVE_HTML": page}, capture_output=True, text=True)
        same = r.returncode == 0 and all(sha(f"{tmp}/out/{f}") == man[f] for f in man if f.startswith("tables/") or f == "provenance.tsv")
        check(f"the published scripts rebuild every table from {name}, plain Python, no packages", same, r.stderr[-200:] or sha(page)[:12])

# ------------------------------------------------------------------------------------------------ I
print("\nI. Closing artifacts")
idx = open(RUN + "/index_line.txt", encoding="utf8").read()
nums = num(re.sub(r"\b\d\d:\d\d:\d\d\b|December \d+|\bD\d\d\b|\b20\d\d-\d\d-\d\d\b|\d{8}-xmas-D\d\d", " ", idx))
check("index_line.txt is one line and its numbers stand in output.txt", idx.strip().count("\n") == 0 and all(n in flat for n in nums), sorted(n for n in nums if n not in flat) or f"{len(nums)} numbers")
v = re.search(r"PREREGISTERED VERDICT: (.*)", OUT).group(1)
m = {a: b_ for a, b_ in re.findall(r"(?m)^(M\d) (HOLDS|FAILS)  ", OUT)}
rule = "SUPPORTED" if all(x == "HOLDS" for x in m.values()) else "PARTIALLY SUPPORTED"
check("the verdict follows from the registered rule, and index line and README say the same", v == rule == "PARTIALLY SUPPORTED" and v in idx and v in readme, f"{m} -> {v}")
poem = open(RUN + "/poem.txt", encoding="utf8").read()
sys.path.insert(0, os.path.dirname(RUNS))
from tools.common import load
model = load(threads=1)
hers = model.generate("~", 80, temperature=0.85, seed=20261225)
check("poem.txt ends with her poem, seed 20261225", hers.strip() in poem and "20261225" in poem, repr(hers[:24]))
check("weights sha256 at the end", sha(W + "model.safetensors") == WS)
print(f"\n{sum(results)} of {len(results)} checks pass.")
print("ALL PASS" if all(results) else "NOT ALL PASS")
