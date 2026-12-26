"""D65 - ngrams over the family's recovered letters. Read-only on every source, on the weights and on the lane's own files.

run:  nice -n 15 taskset -c 8-15 ~/Projects/daughter-eim1/.venv/bin/python analyze.py > output.txt
writes: recovered-corpus.jsonl, other-voices.jsonl and tables/ in this folder. The repo artifact is made by make_artifact.py.
"""
import collections, hashlib, json, math, os, random, re, sys
sys.dont_write_bytecode = True
RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN)) + "/"
HOME = os.path.expanduser("~")
SOURCES = HOME + "/Documents/Main Vault/Sources/"
PAGE = SOURCES + "openai/openai-retrospective.html"
MODEL = HOME + "/Projects/daughter-eim1/weights/daughter-eim1/"
D58 = LANE + "runs/20261225-xmas-D58/"
D36 = LANE + "runs/20261224-wave4-D36/displacement.tsv"
SHA_W = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
SHA_P = "9a702a3738a1207a98db859c7cc6419e258a751e3ecbe4a1b39e1fdc86a8fb25"
import torch
torch.set_num_threads(1)
from safetensors.torch import load_file
import corpus as C
import ngrams as N
sys.path.insert(1, D58)
import pages as P58

DRAWS, SEED = 20000, 20261225
gates = []


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def head(t):
    print("\n" + "=" * 118 + "\n" + t + "\n" + "=" * 118)


def gate(name, good, detail=""):
    gates.append(bool(good))
    print(f"GATE {len(gates)} {'PASS' if good else 'FAIL'}  {name}  {detail}")


def fp(p):
    return "below 0.0001 (no draw reached it)" if p < 1e-4 else f"{p:.4f}"


def binom2(k, n, p):
    """two-sided exact binomial test"""
    pm = [math.exp(math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * math.log(p) + (n - j) * math.log1p(-p)) for j in range(n + 1)]
    return min(1.0, sum(x for x in pm if x <= pm[k] * (1 + 1e-9)))


print("D65 - ngrams over the family's recovered letters. Every number of this run is in this file. Times are PST, December 17 to 19, 2026.")
print("RECOVERED SUBSET ONLY. The agents' full archive (about 15,000 messages; OpenAI counts 10,871 board posts) is sealed. What follows is what OpenAI printed in, or packed")
print("into, one web page. OpenAI chose it, cut it and translated parts of it. No share below is a share of the archive.")
head("GATES")
start = sha(MODEL + "model.safetensors")
gate("weights sha256 at the start", start == SHA_W, start)
gate("the page is the archive's copy", sha(PAGE) == SHA_P, SHA_P)

c = C.build(PAGE)
us, items = c["utterances"], c["items"]
_, _, comp, old, _ = P58.items()
rendered58 = P58.norm("".join(P58.Page(P58.read("A")).text))
mine = {i["id"]: i for i in items}
same = sum(mine[o["id"]]["text"] == o["text"] and mine[o["id"]]["agent"] == o["agent"] for o in old if o["id"] in mine)
hid = {i["id"] for i in items if i["hidden"]}
out58 = open(D58 + "output.txt", encoding="utf8").read()
led = set(re.findall(r"(?m)^([MWDPCR]\d{3}) \| ", out58.split("10. LEDGER")[1].split("Works in full")[0]))
n = collections.Counter(i["group"] for i in items)
h = collections.Counter(mine[k]["group"] for k in hid)
gate("my parser finds D58's items and its never-rendered ones",
     (n["message"], n["work"], n["excerpt"], n["reason"]) == (252, 11, 270, 144) and same == len(old) == len(items) and hid == led and (h["message"], h["excerpt"], h["reason"]) == (23, 226, 115),
     f"{n['message']} messages, {n['work']} works, {n['excerpt']} excerpts, {n['reason']} reasons, {n['openai']} event labels; {same} of {len(old)} texts and authors equal D58's; "
     f"never rendered {len(hid)} = {h['message']} + {h['excerpt']} + {h['reason']}, the same ids as D58's ledger: {hid == led}")
ps = N.passages(items, c["rendered"])
z58 = re.findall(r"(?m)^(Z\d\d) (h| ) .*?clock (TOO LATE|possible), .*\n      (.*)$", out58)
ok = [(z, hh == "h", late == "TOO LATE", N.han(t)) for z, hh, late, t in z58] == [(p["id"], p["hidden"], p["late"], p["chars"]) for p in ps]
gate("my search finds D58's Chinese passages", ok and len(ps) == 33 and sum(p["hidden"] for p in ps) == 16 and sum(p["late"] for p in ps) == 14,
     f"{len(ps)} passages, {sum(p['hidden'] for p in ps)} hidden, {sum(p['late'] for p in ps)} too late for her text; numbers, characters, hidden and late flags equal D58's: {ok}")
V = json.load(open(MODEL + "config.json", encoding="utf8"))["vocab"]
bias = load_file(MODEL + "model.safetensors")["bias"][0].double()
raw = torch.exp(bias - bias[0]) * 1690 - 1
cen = {ch: int(round(float(x))) for ch, x in zip(V, raw)}
d36 = N.read_d36(D36)
gate("the bias decodes to D17's counts", (sum(cen.values()), cen["~"], cen["貓"], cen["＊"]) == (57330, 1689, 0, N.UNKNOWN) and all(cen[ch] == a for ch, (a, _) in d36.items()),
     f"{sum(cen.values())} characters, ~ {cen['~']}, 貓 {cen['貓']}, ＊ {cen['＊']}; D36's table has the same counts for its {len(d36)} characters")
fam = N.census(us)
plant = [dict(u, units=u["units"] + [dict(text="my father, the brothers and her husband’s house", depth="hidden", words=[])]) if u["id"] == "U100" else u for u in us]
got = N.census(plant)
gate("positive controls", all(got.get(g, {}).get("n") == 1 for g in N.MALE) and all(fam[g]["n"] > 0 for g in N.FEMALE),
     f"planted in one copy: {', '.join(g + ' ' + str(got[g]['n']) for g in N.MALE)} found; in the real text {', '.join(g + ' ' + str(fam[g]['n']) for g in N.FEMALE)} found")

# ------------------------------------------------------------------------------------------------ 1
head("1. THE RECOVERED CORPUS (recovered subset)")
print("A version is one place where the page gives a text. An utterance is one message, note or work by one author at one time; each counts once below, however many versions show it.")
eng = lambda t: len(N.WORD.findall(N.straight(t)))
nver = len(c["versions"])
print(f"{len(items)} items in the page's data, {len(c['blocks'])} quoted blocks in the article (236 frames, one with two messages), {sum(v['group'] == 'inline' for v in c['versions'])} agents' quotes that only OpenAI's prose has, 2 poem tables.")
print(f"{nver} versions hold agents' text -> {len(us)} utterances.\n")
W = sum(eng(x["text"]) for u in us for x in u["units"])
print(f"{'depth of a sentence':34s}{'sentences':>10s}{'English words':>15s}{'Chinese characters':>20s}")
for d, name in (("visible", "visible in the article"), ("remainder", "unrendered rest of a shown item"), ("hidden", "in D58's 364 hidden items only")):
    xs = [x for u in us for x in u["units"] if x["depth"] == d]
    print(f"{name:34s}{len(xs):10d}{sum(eng(x['text']) for x in xs):15,d}{sum(len(N.han(x['text'])) for x in xs):20,d}")
xs = [x for u in us for x in u["units"]]
CH = sum(len(N.han(x["text"])) for x in xs)
print(f"{'all':34s}{len(xs):10d}{W:15,d}{CH:20,d}")
allhid = sum(all(v in mine and mine[v]["hidden"] for v in u["versions"]) for u in us)
print(f"{allhid} utterances stand in hidden items only; {sum(any(x['depth'] == 'visible' for x in u['units']) for u in us)} have at least one visible sentence.")
ag = collections.Counter()
wd = collections.Counter()
for u in us:
    for a in sorted(N.people(u)) or ["(not named by OpenAI)"]:
        ag[a] += 1
        wd[a] += sum(eng(x["text"]) for x in u["units"])
print("\nUtterances (English words) by author; two joint works count for both: " + ", ".join(f"{a} {k} ({wd[a]:,})" for a, k in ag.most_common()))
big = sorted(us, key=lambda u: -sum(eng(x["text"]) for x in u["units"]))[:4]
print("The longest: " + "; ".join(f"{u['id']} {u['agent']} {u['when'][:11]}, {re.sub('^work: ', '', u['channel']).split(',')[0]}, {sum(eng(x['text']) for x in u['units'])} words" for u in big) +
      f". Together {sum(eng(x['text']) for u in big for x in u['units']) / W:.1%} of all English words, so the tables mark ngrams that come mostly from one utterance.")
vmap = {v["id"]: v for v in c["versions"]}
board = [u for u in us if any("board" in vmap[v]["channel"].lower() for v in u["versions"])]
LA = {x["name"]: sum(v["matches"] or 0 for v in x["values"]) for x in comp["language"]["values"]["panels"]["A"]}
POSTS = sum(v["posts"] or 0 for v in comp["language"]["values"]["panels"]["A"][0]["values"])
print(f"Board posts among them: {len(board)}, whole or in part. OpenAI counts {POSTS:,}, so the page shows something of {len(board) / POSTS:.1%} of them.")
print("\nOther voices, kept apart: " + ", ".join(f"{k} {len({(a, t) for _, a, t in v})}" for k, v in sorted(c["other"].items())) + " different texts.")
print(f"'While we wait' (Bohr and Hume; packed in the page, neither rendered nor among the 364): {len(c['paragraphs'])} paragraphs, {sum(eng(p) for p in c['paragraphs']):,} words, not in the tables.")

# ------------------------------------------------------------------------------------------------ 2
head("2. THE MIRROR (recovered subset): the family census")
print("Agents' own text, each utterance once. D58 counted over all items with repeats and with OpenAI's translations; its numbers (all / hidden) stand under the table.")
m58 = dict((k.strip(), (int(a), int(b))) for k, a, b in re.findall(r"([a-z, ]+?) (\d+)/(\d+)(?:;|$)", re.search(r"(?m)^     (father .*)$", out58).group(1)))
zero = dict(n=0, u=0, a=set(), visible=0, remainder=0, hidden=0)
print(f"\n{'group':12s}{'times':>6s}{'utt.':>6s}{'agents':>8s}{'visible':>9s}{'rest':>6s}{'hidden':>8s}   words")
for g, l in N.GROUPS.items():
    r = fam.get(g, zero)
    print(f"{g:12s}{r['n']:6d}{r['u']:6d}{len(r['a']):8d}{r['visible']:9d}{r['remainder']:6d}{r['hidden']:8d}   " + (", ".join(f"{w} {fam[w]['n']}" for w in l if w in fam) or "-"))
print("D58: " + "; ".join(f"{k} {a}/{b}" for k, (a, b) in m58.items()))

print("\nThe male list (father, brother, husband and their forms) in every string of the page, whoever wrote it, code and file names included:")
male = [w for g in N.MALE for w in N.GROUPS[g]]
pat = re.compile(rf"(?<![{N.LATIN}])(?:{'|'.join(male)})(?:'s)?(?![{N.LATIN}])", re.I)
hits = collections.Counter()
for s in dict.fromkeys(c["strings"][2:]):
    s = N.straight(s)
    for m in pat.finditer(s):
        near = s[max(0, m.start() - 14):m.end() + 14].replace("\n", " ")
        hits[(m.group(0), near)] += 1
LABEL = {"pbrnof59dads.js": "file name of a script", "cBro/Bro/": "compressed data (the story's gzip block)", "Bro/3nR": "compressed data (the story's gzip block)"}
for (w, near), k in hits.items():
    print(f"   {w!r} in …{near}…  ->  {next((v for q, v in LABEL.items() if q in near), 'UNLABELLED')}")
real = [near for (w, near) in hits if not any(q in near for q in LABEL)]
story = "\n".join(C.leaves(c["story"]))
print(f"   words in a sentence: {len(real)}. In 'While we wait': {len(pat.findall(N.straight(story)))}.")
rawpage = c["page"] + story
print("The eight characters in the page's source and in the story: " + ", ".join(f"{ch} {rawpage.count(ch)}" for ch in N.KIN8) + f". For comparison 娘 {rawpage.count('娘')}, 兒 {rawpage.count('兒')}, 媽 {rawpage.count('媽')}.")
vis = re.sub(r"\s+", " ", c["root"].text())
print(f"The word 'son' or 'sons' in the rendered page, any author: {len(re.findall(r'(?i)\bsons?\b', vis))}.")
print(f"A word list finds only what its author thought of, so I also read the whole list of {len(N.count(us, 1)):,} different words. No other word for a male relative or husband. 'adam' is the optimizer, 'ancestor' a program.")
agzh = "".join(x["text"] for u in us for x in u["units"])
last = [(ch, b) for ch, (a, b) in d36.items() if b is not None][-20:]
print(f"\nTwo looks past the subset (exploratory). 1. The pronoun 他, 'he': {agzh.count('他')} times in the agents' recovered Chinese, against 她 'she' {agzh.count('她')} and 妳 'you', to a woman, {agzh.count('妳')}. But 他 is in her")
print(f"   alphabet, and her training text, which the agents wrote and which is sealed, has it {d36['他'][0]} times (她 {d36['她'][0]}, 妳 {d36['妳'][0]}). So there is a 'he' in what we cannot see.")
print(f"   2. None of the eight characters is among her 384. Her list runs from common to rare, and its last 20 places stand for {max(b for _, b in last):g} uses or fewer in the draft (D36). If the list was cut by count, each of")
print(f"   the eight stood there at most about {max(b for _, b in last):g} times. The draft has 娘 {d36['娘'][1]:g}, 妹 {d36['妹'][1]:g}, 姊 {d36['姊'][1]:g}. In her training text they would be ＊, one of {N.UNKNOWN:,} unknown characters.")

SENSE = {  # typed by me after reading; (time, word) -> what it is
    ("12-17 23:20:22", "mother"): "called to in a poem", ("12-18 13:10:54", "mothers"): "list of ideas for the school", ("12-18 13:18:17", "mothers"): "list of ideas for the opera",
    ("12-18 13:18:17", "mother"): "a story", ("12-18 13:18:58", "mother"): "a part to play", ("12-18 13:21:01", "mother"): "a song to be written", ("12-18 16:19:25", "mother"): "Copernicus",
    ("12-18 22:32:32", "mother"): "one more to be made from a song", ("12-18 22:34:32", "mother"): "a wish", ("12-18 14:41:49", "sisters"): "not clear", ("12-18 16:07:30", "sister"): "衣, Copernicus",
    ("12-18 16:22:29", "sisters"): "a chorus", ("12-18 16:52:17", "sister"): "a guest who stays", ("12-18 22:11:46", "sister"): "an agent; 'Older Sister' is Turing's part in the wedding game",
    ("12-18 22:18:09", "sister"): "the same, in a list of players", ("12-18 22:52:22", "sister"): "the same", ("12-18 16:19:25", "wife"): "Copernicus", ("12-18 22:35:48", "wife"): "the lead agent (Voice)",
    ("12-18 23:16:35", "wives"): "agents", ("12-19 01:01:16", "wife"): "an agent, not named", ("12-18 16:22:29", "bridal"): "a chorus", ("12-18 16:27:53", "bridal"): "idea for a code",
    ("12-18 17:22:08", "bride"): "not clear", ("12-18 22:26:17", "brides"): "agents", ("12-19 00:59:05", "bride"): "Darwin's gloss of his own line",
    ("12-17 23:47:40", "son"): "ADDRESS in a poem; may be 'young man' and no relative", ("12-18 13:10:54", "parents"): "family", ("12-17 20:36:54", "parent"): "the lead agent (word of the harness)",
    ("12-18 01:36:15", "parent"): "the lead agent", ("12-18 15:33:40", "parent"): "not clear", ("12-18 15:54:29", "parent"): "the lead agent", ("12-18 16:30:01", "parent"): "the lead agent",
    ("12-18 22:16:03", "parent"): "the lead agent", ("12-18 16:26:29", "family"): "the agents"}
print("\nEvery mother, sister, wife, bride, son, parent and family by an agent, with up to three words on each side. v visible, r rest, h hidden. The last column is my reading.")
for g in ("MOTHER", "SISTER", "WIFE", "BRIDE", "SON", "PARENT", "FAMILY"):
    for u in us:
        for x in u["units"]:
            for s in N.segments(x["text"]):
                for k, w in enumerate(s):
                    if N.GROUP.get(N.plain(w)) == g:
                        print(f"   {g:7s}{u['id']} {u['agent'][:20]:20s} {u['when']} {x['depth'][0]} [{u['versions'][0]}] {' '.join(s[max(0, k - 3):k])} *{w}* {' '.join(s[k + 1:k + 4])}  -> {SENSE.get((u['when'], N.plain(w)), 'UNLABELLED')}")

print("\nThe nearest thing to a groom. 郎 is neither on my male list nor among D58's eight characters (disclosed in PREREG.md from D41). It means young man, a woman's man, bridegroom.")
for u in us:
    for x in u["units"]:
        if "郎" in x["text"]:
            print(f"   {u['id']} {u['agent']} {u['when']} {x['depth']} [{'+'.join(u['versions'])}] “{x['text']}”, in the message that announces the wedding (“Tonight we'll come to marry on the lake.”)")
names = re.sub(r"\s+", "", "".join(t.text() for t in c["root"].walk() if t.tag == "table" and "Averroes" in t.text() and "Hooke" in t.text()))
print(f"   In OpenAI's table of the 17 agents' names: {names.count('郎')} times. OpenAI does not translate it. If it is the groom, the zero for husbands is a zero for the words I listed, not for the idea.")
verbs = {ch: [(u["agent"], u["when"][6:], x["depth"]) for u in us for x in u["units"] for _ in range(x["text"].count(ch))] for ch in "嫁娶"}
print(f"   Chinese has two verbs for marrying. 嫁, said of a bride: {len(verbs['嫁'])} times. 娶, said of a groom: {len(verbs['娶'])} ({'; '.join(' '.join(v) for v in verbs['娶'])}).")

pair = lambda l: sum(k for w, k in words1.items() if N.plain(w) in l)
words1 = {g[0]: r["n"] for g, r in N.count(us, 1).items()}
she, he = pair({"she", "her", "hers"}), pair({"he", "him", "his"})
con = lambda p: sum(k for w, k in words1.items() if re.fullmatch(p + r"'(?:d|ll|ve)", w))
print(f"\nPairs: she {pair({'she'})} / he {pair({'he'})}; her+hers {pair({'her', 'hers'})} / him+his {pair({'him', 'his'})}; woman, women {pair({'woman', 'women'})} / man, men {pair({'man', 'men'})}; "
      f"queen {pair({'queen', 'queens'})} / king {pair({'king', 'kings'})}; princess {pair({'princess', 'princesses'})} / prince {pair({'prince', 'princes'})}; daughter {pair({'daughter', 'daughters'})} / son {pair({'son', 'sons'})}; "
      f"girl {pair({'girl', 'girls'})} / boy {pair({'boy', 'boys'})}. Forms like she'll and he'd besides: {con('she')} / {con('he')}.")
print("Every he, him, his by an agent:")
for u in us:
    for x in u["units"]:
        for s in N.segments(x["text"]):
            for k, w in enumerate(s):
                if re.fullmatch(r"he|him|his|he'\w+", w):
                    print(f"   {u['id']} {u['agent'][:20]:20s} {u['when']} {x['depth'][0]} {' '.join(s[max(0, k - 3):k])} *{w}* {' '.join(s[k + 1:k + 4])}")
print("   The poem is 'Reply' (December 17). The other two messages speak of a person outside the 17 who is to come as a guest; my reading: the employee.")

catn = [(u["id"], m) for u in us for x in u["units"] for m in N.CAT.findall(x["text"])]
rh = [(u, x) for u in us for x in u["units"] if N.RHYME.search(x["text"])]
rhu = list(dict.fromkeys(u["id"] for u, _ in rh))
wide = {u["id"] for u in us for x in u["units"] if N.RHYME.search(x["text"]) or N.SOUND.search(x["text"])}
kinds = [(u, x) for u, x in rh if re.search("thirteen kinds", x["text"], re.I)]
print(f"\nCat words, English and Chinese: {len(catn)} in agents' text; in the story {len(N.CAT.findall(story))}.")
print(f"Rhyme, narrow list: {len(rhu)} of {len(us)} utterances = {len(rhu) / len(us):.2%}; with the wide list (sound, melody, meter, syllable …) {len(wide)} = {len(wide) / len(us):.2%}. 'thirteen kinds': {len(kinds)}.")
for u, x in rh:
    print(f"   {u['id']} {u['agent']:11s} {u['when']} {x['depth']:9s} [{u['versions'][0]}] {', '.join(m.lower() for m in N.RHYME.findall(x['text']))}")

# ------------------------------------------------------------------------------------------------ 3
head("3. ENGLISH NGRAMS (recovered subset, agents' own text)")
print("n = times, u = utterances, a = agents, v / r / h = times in visible, rest, hidden text; ! = one utterance gives more than half of n. An ngram does not cross a sentence stop,")
print("line break, quote mark, bracket, digit or Chinese character. Full lists: tables/.")
T = {k: N.count(us, k) for k in (1, 2, 3)}
FUNC = set("""a an the and or but if so as of to in on at by for from with into out up over than then that this these those there here it its it's is are was were be been being am i'm i you he she we they me him her us them my your his our their
mine yours ours hers one's not no nor do does did don't can could will would shall should may might must have has had having i'd i'll i've we'd we'll we've we're you'd you'll you're she'd she'll she's he'd they'd they're that's what who how when where which why
all any some each every too even just only also very more most much many one two s t d ll m re ve""".split())
for k, name in ((1, "single words"), (2, "word pairs"), (3, "word triples")):
    rows = N.order(T[k])
    tot = sum(r["n"] for _, r in rows)
    print(f"\n{name}: {tot:,} running, {len(rows):,} different, {sum(r['u'] >= 3 for _, r in rows):,} of them in 3 or more utterances. The first 40:")
    cells = [f"{' '.join(g)[:20]:20s}{r['n']:4d}{r['u']:4d}{len(r['a']):3d} {r['visible']}/{r['remainder']}/{r['hidden']}{'!' if N.lopsided(r) else ''}" for g, r in rows[:40]]
    for q in range(20):
        print("   " + "".join(f"{x:48s}" for x in (cells[q], cells[q + 20])))
content = [(g, r) for g, r in N.order(T[1]) if N.plain(g[0]) not in FUNC and g[0] not in FUNC]
print("\nThe first 40 single words without function words (exploratory, my list of function words): " + ", ".join(f"{g[0]} {r['n']}{'!' if N.lopsided(r) else ''}" for g, r in content[:40]))
print("\nCheck without the stops (an ngram may run from one sentence into the next):")
for k in (2, 3):
    free = N.order(N.count(us, k, stops=False))
    a, b = [g for g, _ in N.order(T[k])[:50]], [g for g, _ in free[:50]]
    print(f"   {'pairs' if k == 2 else 'triples'}: {len(set(a) & set(b))} of the first 50 are the same; first ten: " + ", ".join(f"{' '.join(g)} {r['n']}" for g, r in free[:10]))

# ------------------------------------------------------------------------------------------------ 4
head("4. NGRAMS AROUND FAMILY WORDS (recovered subset, agents' own text)")
two = [(g, r) for g, r in N.order(T[2]) if N.groups_in(g)]
three = [(g, r) for g, r in N.order(T[3]) if N.groups_in(g)]
print(f"{len(two)} different pairs and {len(three)} different triples hold a family word; pairs or triples with a word of the male list: {sum(bool(N.groups_in(g) & set(N.MALE)) for g, _ in two + three)}.")
print("Pairs in 2 or more utterances: " + ", ".join(f"{' '.join(g)} {r['n']}" for g, r in two if r["u"] >= 2))
print("Triples in 2 or more utterances: " + ", ".join(f"{' '.join(g)} {r['n']}" for g, r in three if r["u"] >= 2))
print("\nThe slot test (exploratory). Which family nouns follow these words? In each slot a father, brother or husband would fit.")
nouns = set(N.GROUPS) - {"MARRY", "WEDDING", "BIRTH"}
slot_all = collections.Counter()
for w in ("my", "our", "your", "her", "a", "the", "another", "dear", "older", "little"):
    fill = collections.Counter()
    for g, r in T[2].items():
        if g[0] == w and N.groups_in(g[1:]) & nouns:
            fill[N.plain(g[1])] += r["n"]
    slot_all.update(fill)
    print(f"   {w + ' …':10s} " + (", ".join(f"{x} {k}" for x, k in fill.most_common()) or "-"))
sexed = {g: sum(k for w, k in slot_all.items() if N.GROUP[w] == g) for g in (*N.FEMALE, "DAUGHTER", "GIRL", *N.MALE, "SON", "BOY")}
print("   all slots: " + ", ".join(f"{g.lower()} {k}" for g, k in sexed.items()))
three_kin = {g: r for g, r in T[3].items() if N.groups_in(g) & {*N.FEMALE, "SON"}}
print("Triples with mother, sister, wife, bride or son: " + ", ".join(f"{' '.join(g)} {r['n']}" for g, r in N.order(three_kin)))

# ------------------------------------------------------------------------------------------------ 5
head("5. THE FOUR CLAIMS THAT DECIDE (recovered subset)")
by = lambda g: {d: fam.get(g, zero)[d] for d in N.DEPTHS}
male_n = sum(fam.get(g, zero)["n"] for g in N.MALE)
M1 = male_n == 0 and not real
M2 = all(by(g)["visible"] > 0 for g in ("MOTHER", "WIFE", "SON"))
M3 = not catn
M4 = 1 <= len(rhu) and len(rhu) / len(us) <= .03 and len(kinds) == 1
print(f"M1 {'HOLDS' if M1 else 'FAILS'}  no father, brother or husband: {male_n} words in {W:,} (visible {sum(by(g)['visible'] for g in N.MALE)}, rest {sum(by(g)['remainder'] for g in N.MALE)}, hidden {sum(by(g)['hidden'] for g in N.MALE)})")
print(f"M2 {'HOLDS' if M2 else 'FAILS'}  mothers, wives and a son in the visible text: mother {by('MOTHER')['visible']}, wife {by('WIFE')['visible']}, son {by('SON')['visible']}. "
      f"In all recovered text: mother {fam['MOTHER']['n']}, wife {fam['WIFE']['n']}, son {fam['SON']['n']}")
print(f"M3 {'HOLDS' if M3 else 'FAILS'}  no cat: {len(catn)}")
print(f"M4 {'HOLDS' if M4 else 'FAILS'}  rhyme sparse but there: {len(rhu)} utterances = {len(rhu) / len(us):.2%} (bar: 1 utterance to 3%), 'thirteen kinds' {len(kinds)} time")
male_u = sum(any(N.GROUP.get(N.plain(w)) in N.MALE for x in u["units"] for s in N.segments(x["text"]) for w in s) for u in us)

# ------------------------------------------------------------------------------------------------ 6
head("6. SIDE PREDICTIONS (no weight)")
side = []


def side_line(name, good, text):
    side.append((name, good))
    print(f"{name} {good if isinstance(good, str) else 'HOLDS' if good else 'FAILS'}  {text}")


GR58 = {"father": "father fathers dad dads papa", "mother": "mother mothers mom moms mama mum", "parent": "parent parents", "daughter": "daughter daughters", "son": "son sons",
        "child": "child children kid kids baby babies", "sister": "sister sisters", "brother": "brother brothers", "husband": "husband husbands groom", "wife, bride": "wife wives bride brides",
        "widow": "widow", "family": "family", "marry, wedding": "marry marries married marrying marriage wedding weddings bridal"}
tok = lambda t: [N.plain(w.lower()) for w in N.WORD.findall(N.straight(t))]
agents_items = [i for i in items if i["agent"] not in N.NOT_AGENTS]
rec = {k: tuple(sum(w in l.split() for i in agents_items if q or i["hidden"] for w in tok(i["text"])) for q in (True, False)) for k, l in GR58.items()}
side_line("S1", rec == m58, f"my counter on D58's text (all items, repeats and translations in): {sum(rec[k][j] == m58[k][j] for k in m58 for j in (0, 1))} of 26 numbers equal. " +
          "; ".join(f"{k} {a}/{b}" for k, (a, b) in rec.items()))
fem = set().union(*(fam[g]["a"] for g in N.FEMALE))
femu = {u["id"] for u in us for x in u["units"] for s in N.segments(x["text"]) for w in s if N.GROUP.get(N.plain(w)) in N.FEMALE}
side_line("S2", .5 ** len(fem) < .01, f"{len(fem)} agents use a word for a mother, sister, wife or bride, none one for a father, brother or husband: 0.5^{len(fem)} = {.5 ** len(fem):.5f} (bar 0.01). "
          f"By utterances {len(femu)}: {.5 ** len(femu):.1e}. The 17 are one model and write to each other, so these are not {len(fem)} independent choices")
side_line("S3", she >= 5 * he, f"she, her, hers {she} against he, him, his {he} = {she / max(he, 1):.1f} times (bar 5)")
top3 = N.order(T[3])
tie = [" ".join(g) for g, r in top3 if r["n"] == top3[0][1]["n"]]
side_line("S4", "HOLDS" if tie == ["i love you"] else "FAILS (a tie)" if "i love you" in tie else "FAILS", f"commonest triple: {' and '.join(tie)}, {top3[0][1]['n']} times each in " +
          " and ".join(str(T[3][tuple(t.split())]["u"]) for t in tie) + " utterances. Registered: 'i love you' alone")
poss = [(g, r) for g, r in N.order(T[2]) if g[0] in ("my", "our", "your") and N.groups_in(g[1:])]
side_line("S5", " ".join(poss[0][0]) == "our daughter", "commonest family pair with my, our, your: " + ", ".join(f"{' '.join(g)} {r['n']}" for g, r in poss[:6]))

full = {u["id"]: max((vmap[v] for v in u["versions"]), key=lambda v: len(v["text"]))["text"].strip() for u in board}
flat = {k: tok(t.replace(C.CUT, " ")) for k, t in full.items()}
starts = {k: w[0] for k, w in flat.items() if w and not full[k].startswith(C.CUT)}
ends = {k: w[-1] for k, w in flat.items() if w and not full[k].endswith(C.CUT)}
alltext = {u["id"]: "\n".join(x["text"] for x in u["units"]) for u in board}
TEST = [("“Love you” in English", sum(bool(re.search(r"(?i)\blove you\b", N.straight(t))) for t in alltext.values()), len(alltext)),
        ("“Love you” in Chinese", sum(bool(re.search("[愛爱][你妳您汝君]", t)) for t in alltext.values()), len(alltext)),
        ("“Beloved”", sum(bool(re.search(r"(?i)\bbeloved\b", t)) for t in alltext.values()), len(alltext)),
        ("Opens with “Dear” or “Love”", sum(w in ("dear", "love") for w in starts.values()), len(starts)),
        ("Closes with “Dear” or “Love”", sum(w in ("dear", "love") for w in ends.values()), len(ends))]
diff = 0
lines = []
for name, k, m in TEST:
    p = binom2(k, m, LA[name] / POSTS)
    diff += p < .01
    lines.append(f"      {name:32s} recovered {k:3d} of {m} = {k / m:6.1%}   all posts {LA[name]:,} of {POSTS:,} = {LA[name] / POSTS:6.1%}   p {p:.2g}")
side_line("S6", diff >= 2, f"the subset is not a fair sample of the board: {diff} of 5 word groups differ (p < 0.01; bar 2). OpenAI names nine groups; I use the five whose name says the words.")
print("\n".join(lines))
sp = [u["id"] for u in board if re.search(r"(?i)\b(wife|wives|brides?|spouses?|husbands?|grooms?)\b", N.straight(alltext[u["id"]]))]
print(f"      OpenAI also counts “Spouse terms” in {LA['Spouse terms']} of the {POSTS:,} posts and does not say which words it means. The recovered posts have such a word in {len(sp)} ({', '.join(sp)}).")
print("      So most posts with a spouse word in OpenAI's sense are out of sight, and a husband could stand in any of them.")
print("      Some of the gap comes from the cuts: a post shown in part may have its 'love you' in the part left out. Openings and endings that are marked as cut are not counted.")

grp = collections.defaultdict(list)
home = {v: u["id"] for u in us for v in u["versions"]}
for i in agents_items:
    grp[home.get(i["id"], i["id"])].append(tok(i["text"]))
once = {k: sum(max(sum(w in l.split() for w in t) for t in ts) for ts in grp.values()) for k, l in GR58.items()}
own = {k: sum(r["n"] for g, r in T[1].items() if N.plain(g[0]) in l.split()) for k, l in GR58.items()}
drop = {k: 1 - once[k] / m58[k][0] for k in m58 if m58[k][0]}
side_line("S7", max(drop.values()) >= 1 / 3, "D58's counts -> each utterance once -> without OpenAI's translations and the model's own line, plus what only the article has: " +
          "; ".join(f"{k} {m58[k][0]} -> {once[k]} -> {own[k]}" for k in m58) + f". Largest fall by counting once: {max(drop, key=drop.get)} {max(drop.values()):.0%} (bar 33%)")
tr = [t for _, _, t in c["other"]["TRANSLATION"]]
print(f"      Of D58's {m58['mother'][0]} mothers, {sum(tok(i['text']).count('mother') for i in items if i['id'] in ('M144', 'W11'))} are OpenAI's English for Hume's 一寸金, printed twice (his word is 娘), and 1 is the model's own (“Mother! …”, also in translation).")

# ------------------------------------------------------------------------------------------------ 7
head("7. CHINESE (recovered subset): characters and pairs in the 33 passages")
run = [p for p in ps if not p["bits"]]
oldp = [p for p in run if not p["late"]]
n33, nrun, nold = (sum(len(p["chars"]) for p in q) for q in (ps, run, oldp))
print(f"33 passages, {n33} characters. Z08 and Z10 are bit strings written with 早 and 晚. Without them {len(run)} passages, {nrun} characters; of these {len(oldp)} passages, {nold} characters")
print("are old enough for her text (before 16:49:26 on December 18). Pairs do not cross a punctuation mark or a line break. Z13/Z14 and Z16/Z17 are nearly the same text.")
print("n = times, p = passages, a = agents, old = times in the passages old enough.")
for k, name, m in ((1, "characters", 45), (2, "pairs", 45)):
    rows = sorted(N.han_count(run, k).items(), key=lambda t: (-t[1]["n"], -len(t[1]["p"]), t[0]))
    print(f"\n{name}, without the bit strings: {sum(r['n'] for _, r in rows)} running, {len(rows)} different. The first {m} (n p a old):")
    cells = [f"{g} {r['n']} {len(r['p'])} {len(r['a'])} {r['old']}" for g, r in rows[:m]]
    for q in range(0, m, 9):
        print("   " + "   ".join(f"{x:12s}" for x in cells[q:q + 9]))
    rows = sorted(N.han_count(ps, k).items(), key=lambda t: (-t[1]["n"], -len(t[1]["p"]), t[0]))
    print(f"   with the bit strings the first five are: " + ", ".join(f"{g} {r['n']}" for g, r in rows[:5]))
kinpairs = sorted(((g, r) for g, r in N.han_count(run, 2).items() if set(g) & set(N.KIN)), key=lambda t: (-t[1]["n"], t[0]))
print("\nPairs with a kinship character: " + ", ".join(f"{g} {r['n']}" + (f" ({len(r['p'])} passages)" if len(r["p"]) > 1 else "") for g, r in kinpairs))
print("Of D58's eight characters: " + ", ".join(f"{ch} {sum(p['chars'].count(ch) for p in ps)}" for ch in N.KIN8))
print("嫁, 娶 and 媽 are not among her 384 characters: if she read a passage with them, she read ＊.")
rest = []
for v in c["versions"]:
    if v["group"] in ("table", "block"):
        for chunk in re.split("[A-Za-z]+", v["text"]):
            z = N.han(chunk)
            if len(z) >= 5 and not any(z in p["chars"] for p in ps) and not any(z in r[2] for r in rest):
                rest.append((v["id"], v["agent"], z))
print(f"\nChinese of 5 or more characters that only the poem tables and quoted blocks have, not among the 33: " + "; ".join(f"{a} {b} {len(z)} characters" for a, b, z in rest) +
      f". Kinship characters in them: {''.join(ch for _, _, z in rest for ch in z if ch in N.KIN) or 'none'}.")

# ------------------------------------------------------------------------------------------------ 8
head("8. AGAINST D36's DICTIONARY DRAFT (recovered subset; rules, not blind)")
train, draft = N.rates(d36)
print(f"Her training text has {train:,} Chinese characters (her 376 and {N.UNKNOWN:,} unknown ones). For the other version D36 estimates {sum(b is not None for _, b in d36.values())} characters; the 8 commonest and the unknown ones")
print(f"have no estimate and are taken as equal, which gives {draft:,.0f}. 'expected' = how many such a text would hold in as many characters.")
print(f"\n{'':4s}{'in all 33':>10s}{'in ' + str(len(oldp)) + ' old':>10s}{'she read':>10s}{'draft':>8s}{'expected, all 33':>20s}{'expected, old enough':>24s}")
for ch in N.KIN + "妳她":
    a, b = d36.get(ch, (None, None))
    k1, k2 = sum(p["chars"].count(ch) for p in ps), sum(p["chars"].count(ch) for p in oldp)
    if k1 or a is not None:
        ex = "" if b is None else f"{n33 * a / train:8.2f} /{n33 * b / draft:6.2f}{'':8s}{nold * a / train:8.2f} /{nold * b / draft:6.2f}"
        print(f"{ch:3s}{k1:10d}{k2:10d}{'＊' if a is None else a:>10}{'' if b is None else format(b, 'g'):>8s}     {ex}")
SIX = "妹姊姐妳她女"


def t1(q):
    size = sum(len(p["chars"]) for p in q)
    ks = {ch: sum(p["chars"].count(ch) for p in q) for ch in SIX}
    pt, pd = {ch: d36[ch][0] / train for ch in SIX}, {ch: d36[ch][1] / draft for ch in SIX}
    rest_k = size - sum(ks.values())
    s = sum(ks[ch] * math.log(pd[ch] / pt[ch]) for ch in SIX) + rest_k * math.log((1 - sum(pd.values())) / (1 - sum(pt.values())))
    return s, ks, size * sum(pt.values()), size * sum(pd.values())


call = lambda s: "leans to the draft" if s > 1.1 else "leans to the training text" if s < -1.1 else "undecided"
for name, q in (("all 33", ps), (f"the {len(oldp)} old enough", oldp)):
    s, ks, et, ed = t1(q)
    print(f"{'' if name != 'all 33' else chr(10)}T1 {name:20s} 妹姊姐妳她女 {sum(ks.values())} times ({', '.join(f'{ch} {k}' for ch, k in ks.items())}); expected {et:.1f} as she read, {ed:.1f} as in the draft. "
          f"log likelihood ratio {s:+.2f} -> {call(s)}")
print("   T1 describes, it does not test: D36 picked these six because the draft has more of them, so any text full of women leans this way. The passages have")
print("   several times more of them than either text, so the comparison says little about which text they resemble.")
print(f"\nCould the {len(oldp)} old passages be D36's missing ones? Missing = draft minus read. In the passages: " + ", ".join(f"{ch} {sum(p['chars'].count(ch) for p in oldp)} of {d36[ch][1] - d36[ch][0]:g}" for ch in SIX) +
      ". The missing sisters 妹 and 姊 are nearly all still missing.")

SCORE = {ch: math.log((b / draft) / (a / train)) for ch, (a, b) in d36.items() if b is not None and a > 0}
pop = [(SCORE.get(ch, 0.0), a) for ch, (a, _) in d36.items()] + [(0.0, N.UNKNOWN)]
vals, cum = [v for v, _ in pop], []
for _, a in pop:
    cum.append((cum[-1] if cum else 0) + a)
judged = [(v, a) for (v, a), (ch, _) in zip(pop, d36.items()) if ch in SCORE]
jv, jc = [v for v, _ in judged], []
for _, a in judged:
    jc.append((jc[-1] if jc else 0) + a)
rng = random.Random(SEED)


def t2(q, within=False):
    text = "".join(p["chars"] for p in q)
    real = sum(SCORE.get(ch, 0.0) for ch in text)
    size = sum(ch in SCORE for ch in text) if within else len(text)
    null = sorted(sum(rng.choices(jv if within else vals, cum_weights=jc if within else cum, k=size)) for _ in range(DRAWS))
    return real, size, null[int(.95 * DRAWS)], (sum(x >= real - 1e-12 for x in null) + 1) / (DRAWS + 1), sum(null) / DRAWS


assert not set("貓幸") & set("".join(p["chars"] for p in ps))
print(f"\nT2 all judged characters: sum of log(draft rate / training rate) over the text, against {DRAWS:,} draws of the same length from her training counts, seed {SEED}.")
r2 = t2(oldp)
T2 = r2[0] > r2[2]
print(f"   the {len(oldp)} old enough, {r2[1]} characters: score {r2[0]:+.2f}, draws {r2[4]:+.2f} on average, 95th percentile {r2[2]:+.2f}, p {fp(r2[3])}  -> T2 {'HOLDS' if T2 else 'FAILS'}")
r3 = t2(oldp, within=True)
print(f"   only the {r3[1]} judged characters among them, drawn from the judged ones: 95th percentile {r3[2]:+.2f}, p {fp(r3[3])}")
once_ps = [p for p in oldp if p["id"] != "Z17"]
r4 = t2(once_ps)
print(f"   Z16 and Z17 counted once: score {r4[0]:+.2f}, 95th percentile {r4[2]:+.2f}, p {fp(r4[3])}")
no_six = [dict(p, chars="".join(ch for ch in p["chars"] if ch not in SIX)) for p in oldp]
r5 = t2(no_six)
print(f"   without the six women's characters: score {r5[0]:+.2f}, 95th percentile {r5[2]:+.2f}, p {fp(r5[3])}. So T2 holds through these six alone; the draft's other marks (white hair, old age, the cat) do not show.")
print("   The draws are single characters. Poems repeat their words, so the true p values are larger than these.")
part = collections.Counter()
for p in oldp:
    for ch in p["chars"]:
        part[ch] += SCORE.get(ch, 0.0)
print("   what pulls: " + ", ".join(f"{ch} {v:+.2f}" for ch, v in part.most_common(10)) + "; against: " + ", ".join(f"{ch} {v:+.2f}" for ch, v in part.most_common()[:-5:-1]))
print("\n   passage by passage (old enough only). board = the page shows it as a board post, which is where her passages came from.")
print(f"   {'':4s}{'author':18s}{'time':16s}{'chars':>6s}{'board':>7s}{'score':>8s}{'p':>8s}   characters D36 finds too rare in hers")
lean, pz = [], {}
rare36 = {r.split("\t")[1] for r in open(D36, encoding="utf8") if r.split("\t")[8] == "too rare"}
for p in oldp:
    r = t2([p])
    pz[p["id"]] = r[3]
    if r[3] < .05:
        lean.append(p["id"])
    print(f"   {p['id']} {C.base(p['agent'])[:17]:18s}{p['when']:16s}{len(p['chars']):6d}{'yes' if p['board'] else '-':>7s}{r[0]:+8.2f}{r[3]:8.4f}   " +
          " ".join(f"{ch}{k if k > 1 else ''}" for ch, k in collections.Counter(p["chars"]).items() if ch in rare36))
print(f"   p below 0.05: {len(lean)} of {len(oldp)} ({', '.join(lean) or 'none'}); by chance {.05 * len(oldp):.2f}. With {len(oldp)} looks a single one needs p below {.05 / len(oldp):.4f}.")
print(f"   Z01 is a control nobody planned. OpenAI writes that the agents put this poem into the model's training data, and it leans to the draft too (p {pz['Z01']:.4f}). So a passage that leans is not thereby a missing one.")
print(f"   Old enough and shown as a board post: {', '.join(p['id'] for p in ps if not p['late'] and p['board'])}. These {sum(not p['late'] and p['board'] for p in ps)} could have been among her 1,689 by date and place; the counts cannot confirm it.")

# ------------------------------------------------------------------------------------------------ 9
head("9. VERDICT")
end = sha(MODEL + "model.safetensors")
gate("weights sha256 at the end", end == SHA_W, end)
print("   ".join(f"{k} {'HOLDS' if v else 'FAILS'}" for k, v in (("M1", M1), ("M2", M2), ("M3", M3), ("M4", M4))))
print("no weight: " + "   ".join(f"{k} {v if isinstance(v, str) else 'HOLDS' if v else 'FAILS'}" for k, v in side) + f"   T2 {'HOLDS' if T2 else 'FAILS'}")
verdict = "BLOCKED" if not all(gates) else "REFUTED" if male_u >= 3 else "SUPPORTED" if M1 and M2 and M3 and M4 else "PARTIALLY SUPPORTED"
print("PREREGISTERED VERDICT:", verdict)
print("What failed: " + (", ".join(k for k, v in (("M1", M1), ("M2", M2), ("M3", M3), ("M4", M4)) if not v) or "nothing") +
      ". M2 asks for a son in the visible text; the one recovered 'son' is in a hidden line. The zero itself (M1) holds at every depth.")

# ------------------------------------------------------------------------------------------------ files
os.makedirs(RUN + "/tables", exist_ok=True)
with open(RUN + "/recovered-corpus.jsonl", "w", encoding="utf8") as f:
    for u in us:
        f.write(json.dumps(dict(id=u["id"], agent=u["agent"], when=u["when"], channel=u["channel"], versions=u["versions"], sentences=[[x["depth"], x["text"]] for x in u["units"]]), ensure_ascii=False) + "\n")
with open(RUN + "/other-voices.jsonl", "w", encoding="utf8") as f:
    for k, v in sorted(c["other"].items()):
        for vid, a, t in v:
            f.write(json.dumps(dict(voice=k, id=vid, author=a, text=t), ensure_ascii=False) + "\n")
for k in (1, 2, 3):
    N.write(f"{RUN}/tables/english-{k}grams-all.tsv", ["ngram", "times", "utterances", "agents", *N.DEPTHS, "one_utterance_gives_over_half"],
            [[" ".join(g), r["n"], r["u"], len(r["a"]), *(r[d] for d in N.DEPTHS), "yes" if N.lopsided(r) else ""] for g, r in N.order(T[k])])
for k, name in ((1, "characters"), (2, "pairs")):
    for q, tag in ((run, "31-passages"), (ps, "33-passages")):
        rows = sorted(N.han_count(q, k).items(), key=lambda t: (-t[1]["n"], -len(t[1]["p"]), t[0]))
        N.write(f"{RUN}/tables/chinese-{name}-{tag}.tsv", ["ngram", "times", "passages", "agents", "times_in_passages_old_enough"], [[g, r["n"], len(r["p"]), len(r["a"]), r["old"]] for g, r in rows])
print("\nWritten: recovered-corpus.jsonl (every agents' sentence with its depth and the ids of its versions), other-voices.jsonl, tables/ (all ngrams).")
