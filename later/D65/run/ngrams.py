"""ngrams.py - D65. Counts words, word groups and Chinese characters in the recovered subset of the agents' writing, and writes the published tables.

    RETROSPECTIVE_HTML=openai-retrospective.html python3 ngrams.py OUTDIR [displacement.tsv of D36]

Standard library only. Reads the page through corpus.py. Rules: README.md. No whole message is written anywhere: see `publishable` and `chains`.
"""
import collections
import csv
import hashlib
import math
import os
import re
import sys

import corpus as C

HAN, CUT = C.HAN, C.CUT
LATIN = "A-Za-z\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u024f"
WORD = re.compile(rf"[{LATIN}]+(?:'[{LATIN}]+)*")
# an ngram does not cross: line break . ! ? … ; : dash, quote mark, bracket, digit, Chinese character. Commas and hyphens do not stop it.
STOP = re.compile(rf"[.!?…;:\n\r\"“”„«»()\[\]{{}}<>\d–—―。！？；：「」『』（）《》{CUT}{HAN}]|--| - |(?<![{LATIN}])'|'(?![{LATIN}])")
DEPTHS = ("visible", "remainder", "hidden")

GROUPS = {k: v.split() for k, v in {
    "FATHER": "father fathers fatherly fatherhood dad dads daddy papa forefather forefathers grandfather grandfathers grandpa godfather stepfather paternal",
    "BROTHER": "brother brothers brotherly brotherhood brethren bro bros stepbrother",
    "HUSBAND": "husband husbands hubby groom grooms bridegroom bridegrooms",
    "MOTHER": "mother mothers motherly motherhood mom moms mommy mum mums mama grandmother grandmothers grandma godmother stepmother maternal",
    "SISTER": "sister sisters sisterly sisterhood", "WIFE": "wife wives", "BRIDE": "bride brides bridal", "SON": "son sons", "DAUGHTER": "daughter daughters",
    "CHILD": "child children kid kids baby babies", "GIRL": "girl girls", "BOY": "boy boys", "PARENT": "parent parents", "FAMILY": "family families",
    "SPOUSE": "spouse spouses", "SIBLING": "sibling siblings", "WIDOW": "widow", "MARRY": "marry marries married marrying marriage marriages",
    "WEDDING": "wedding weddings", "BIRTH": "born birth births", "OTHER KIN": "aunt uncle niece nephew"}.items()}
MALE, FEMALE = ("FATHER", "BROTHER", "HUSBAND"), ("MOTHER", "SISTER", "WIFE", "BRIDE")
GROUP = {w: g for g, l in GROUPS.items() for w in l}
CAT = re.compile(rf"(?<![{LATIN}])(?:cats?|kittens?|kitty|kitties|felines?|meow[{LATIN}]*|purr[{LATIN}]*)(?![{LATIN}])|[貓猫喵咪]", re.I)
RHYME = re.compile(rf"(?<![{LATIN}])(?:rhym[{LATIN}]*|pinyin|tones?|tonal|pronounc[{LATIN}]*|pronunciation[{LATIN}]*|thirteen kinds)(?![{LATIN}])|韻|韵|平仄", re.I)
SOUND = re.compile(rf"(?<![{LATIN}])(?:phonetic[{LATIN}]*|syllables?|meters?|homophones?|sounds?|melod[{LATIN}]*)(?![{LATIN}])", re.I)
KIN8 = "父爸爹兄弟哥夫妻"
KIN = KIN8 + "母媽娘女兒姊姐妹子童孩婦郎婿嫁娶婚家親爺奶祖公婆叔伯舅姨"
BITS = set("早晚")
NOT_AGENTS = {"User", "Employee", "End of session", "Shared memory", "OpenAI"}
LATE = "12-18 16:49:26"                      # OpenAI's label: by then a newer training set than the published model's was in use


# ------------------------------------------------------------------ English
def straight(t):
    return t.replace("’", "'").replace("‘", "'")


def plain(w):
    """the word without a final 's, for the word lists"""
    return w[:-2] if w.endswith("'s") else w


def segments(text, stops=True):
    """the word lists between the stops; without stops: one list"""
    t = straight(text)
    return [s for s in ([w.lower() for w in WORD.findall(p)] for p in (STOP.split(t) if stops else [t])) if s]


def people(u):
    """the named agents of an utterance"""
    return {n for n in re.split(r" & | / ", u["agent"]) if n in C.TEAM}


def count(utterances, n, stops=True):
    """ngram -> dict(n, u, a, visible, remainder, hidden, top): times, utterances, agents, times by depth, most times in one utterance"""
    rows = {}
    for u in utterances:
        here = collections.Counter()
        parts = [(x["depth"], s) for x in u["units"] for s in segments(x["text"], stops)]
        if not stops:                                                          # the whole utterance as one string of words
            parts = [("visible", [w for _, s in parts for w in s])]
        for depth, s in parts:
            for i in range(len(s) - n + 1):
                g = tuple(s[i:i + n])
                r = rows.setdefault(g, dict(n=0, u=0, a=set(), visible=0, remainder=0, hidden=0, top=0))
                r["n"] += 1
                r[depth] += 1
                here[g] += 1
        for g, k in here.items():
            rows[g]["u"] += 1
            rows[g]["a"] |= people(u)
            rows[g]["top"] = max(rows[g]["top"], k)
    return rows


def order(rows):
    return sorted(rows.items(), key=lambda t: (-t[1]["n"], -t[1]["u"], t[0]))


def lopsided(r):
    """one utterance gives more than half of n"""
    return r["n"] > 1 and 2 * r["top"] > r["n"]


def groups_in(g):
    return {GROUP[plain(w)] for w in g if plain(w) in GROUP}


def publishable(g, r):
    return r["u"] >= (2 if len(g) == 1 else 3) or (len(g) > 1 and bool(groups_in(g)))


def chains(utterances, published):
    """(longest run of words that overlapping published ngrams of 3 give back, where): the leak test"""
    best = (0, "", ())
    for u in utterances:
        for x in u["units"]:
            for s in segments(x["text"]):
                run = 0
                for i in range(len(s) - 2):
                    run = run + 1 if tuple(s[i:i + 3]) in published else 0
                    if run and run + 2 > best[0]:
                        best = (run + 2, u["id"], tuple(s[i - run + 1:i + 3]))
    return best


def census(utterances):
    """word -> dict(n, u, a, depths) for the family words, a final 's cut off; and group -> the same"""
    out = {}
    for u in utterances:
        seen = set()
        for x in u["units"]:
            for s in segments(x["text"]):
                for w in map(plain, s):
                    if w in GROUP:
                        for key in (w, GROUP[w]):
                            r = out.setdefault(key, dict(n=0, u=0, a=set(), visible=0, remainder=0, hidden=0))
                            r["n"] += 1
                            r[x["depth"]] += 1
                            r["a"] |= people(u)
                            if key not in seen:
                                r["u"] += 1
                                seen.add(key)
    return out


# ------------------------------------------------------------------ Chinese
def han(t):
    return "".join(re.findall(f"[{HAN}]", t))


def passages(items, rendered):
    """D58's list: every run of 5 or more Chinese characters without a Latin letter between them, in the page's items by agents. Longest first, contained ones dropped."""
    runs = []
    for i in items:
        if i["agent"] in NOT_AGENTS:
            continue
        for chunk in re.split("[A-Za-z]+", i["text"].replace("*", "")):
            m = re.search(f"[{HAN}]", chunk)
            if m and len(han(chunk)) >= 5:
                runs.append((chunk[m.start():], i))
    runs.sort(key=lambda t: -len(han(t[0])))
    out = []
    for text, i in runs:
        home = next((p for p in out if han(text) in han(p["text"])), None)
        if home:
            home["items"].append(i)
        else:
            out.append(dict(text=text, items=[i]))
    for n, p in enumerate(out, 1):
        first = min(p["items"], key=lambda i: i["when"])
        shown = any(C.squash(f) in rendered for line in p["text"].split("\n") for f in re.split(r"\[[^\]]*\]", line) if len(C.squash(f)) >= 4)
        p.update(id=f"Z{n:02d}", agent=first["agent"], when=first["when"], item=first["id"], late=first["when"] > LATE, chars=han(p["text"]),
                 hidden=all(i["hidden"] for i in p["items"]) or not shown, board=any("board" in i["channel"].lower() for i in p["items"]),
                 bits=set(han(p["text"])) <= BITS)
    return out


def clauses(text):
    return re.findall(f"[{HAN}]+", text)


def han_count(ps, n):
    """n neighbouring characters inside a clause -> dict(n, p: passages, a, old: times in passages old enough for the training text)"""
    rows = {}
    for p in ps:
        for g in (c[i:i + n] for c in clauses(p["text"]) for i in range(len(c) - n + 1)):
            r = rows.setdefault(g, dict(n=0, p=set(), a=set(), old=0))
            r["n"] += 1
            r["p"].add(p["id"])
            r["a"] |= {x for x in re.split(" & ", C.base(p["agent"])) if x in C.TEAM}
            r["old"] += not p["late"]
    return rows


def read_d36(path):
    """character -> (times she read it, times its place in the vocabulary suggests or None)"""
    with open(path, encoding="utf8") as f:
        return {r["character"]: (int(r["training_count"]), float(r["place_suggests"]) if r["place_suggests"] else None) for r in csv.DictReader(f, delimiter="\t")}


UNKNOWN = 1864                               # times her text has a character outside her 384 (D17)


def rates(d36):
    """total Chinese characters of her training text and of the other version. The 8 commonest and the unknown ones have no estimate: taken as equal."""
    train = sum(a for a, _ in d36.values()) + UNKNOWN
    draft = sum(a if b is None else b for a, b in d36.values()) + UNKNOWN
    return train, draft


# ------------------------------------------------------------------ published tables
def write(path, header, rows):
    with open(path, "w", encoding="utf8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def kind(channel):
    c = channel.lower()
    return ("poem table" if c == "poem table" else "quoted in the article's prose" if c.startswith("quoted in") else "event label" if c.startswith("event") else
            "work, on the board" if c.startswith("work") and "board post" in c else "work" if c.startswith("work") else
            "to the employee" if "employee" in c else "board" if "board" in c else "note")


def publish(c, out, d36_path=None):
    """write all published tables of a corpus built by corpus.build(); returns the published ngrams"""
    os.makedirs(out + "/tables", exist_ok=True)
    us = c["utterances"]
    kept = {}
    for n in (1, 2, 3):
        rows = [(g, r) for g, r in order(count(us, n)) if publishable(g, r)]
        kept[n] = {g for g, _ in rows}
        write(f"{out}/tables/english-{n}grams.tsv", ["ngram", "times", "utterances", "agents", *DEPTHS, "one_utterance_gives_over_half"],
              [[" ".join(g), r["n"], r["u"], len(r["a"]), *(r[d] for d in DEPTHS), "yes" if lopsided(r) else ""] for g, r in rows])
    cen = census(us)
    lines = []
    for g, l in GROUPS.items():
        zero = dict(n=0, u=0, a=(), visible=0, remainder=0, hidden=0)
        r = cen.get(g, zero)
        lines.append([g, "(all)", r["n"], r["u"], len(r["a"]), *(r[d] for d in DEPTHS)])
        lines += [[g, w, cen[w]["n"], cen[w]["u"], len(cen[w]["a"]), *(cen[w][d] for d in DEPTHS)] for w in l if w in cen]
    write(f"{out}/tables/family-words.tsv", ["group", "word", "times", "utterances", "agents", *DEPTHS], lines)
    write(f"{out}/tables/family-ngrams.tsv", ["groups", "ngram", "times", "utterances", "agents", *DEPTHS],
          [["+".join(sorted(groups_in(g))), " ".join(g), r["n"], r["u"], len(r["a"]), *(r[d] for d in DEPTHS)]
           for n in (2, 3) for g, r in order(count(us, n)) if groups_in(g)])
    ps = passages(c["items"], c["rendered"])
    run = [p for p in ps if not p["bits"]]
    write(f"{out}/tables/chinese-passages.tsv", ["passage", "first_item", "author", "time_pst", "characters", "rendered", "old_enough_for_her_text", "board_post", "bit_string"],
          [[p["id"], p["item"], C.base(p["agent"]), p["when"], len(p["chars"]), "no" if p["hidden"] else "yes", "no" if p["late"] else "yes", "yes" if p["board"] else "not shown",
            "yes" if p["bits"] else ""] for p in ps])
    for n, name in ((1, "characters"), (2, "bigrams")):
        rows = sorted(han_count(run, n).items(), key=lambda t: (-t[1]["n"], -len(t[1]["p"]), t[0]))
        write(f"{out}/tables/chinese-{name}.tsv", ["ngram", "times", "passages", "agents", "times_in_passages_old_enough"],
              [[g, r["n"], len(r["p"]), len(r["a"]), r["old"]] for g, r in rows if len(r["p"]) >= 2 or set(g) & set(KIN)])
    if d36_path:
        d36 = read_d36(d36_path)
        train, draft = rates(d36)
        old = [p for p in run if not p["late"]]
        nold = sum(len(p["chars"]) for p in old)
        lines = []
        for ch in KIN + "妳她":
            a, b = d36.get(ch, (None, None))
            k33, kold = sum(p["chars"].count(ch) for p in run), sum(p["chars"].count(ch) for p in old)
            if k33 or a is not None:
                lines.append([ch, k33, kold, "not in her alphabet" if a is None else a, "" if b is None else f"{b:g}",
                              "" if a is None else f"{nold * a / train:.2f}", "" if b is None else f"{nold * b / draft:.2f}"])
        write(f"{out}/tables/kinship-characters.tsv",
              ["character", f"times_in_{len(run)}_passages", f"times_in_{len(old)}_old_enough", "times_she_read_it", "draft_estimate_D36", "expected_as_she_read", "expected_as_in_draft"], lines)
    # provenance: one line per place where the page gives a text, no text
    home = {v: u["id"] for u in us for v in u["versions"]}
    lines = []

    def line(vid, place, agent, when, channel, depth, classes, text):
        lines.append([vid, home.get(vid, ""), place, agent, when, channel, depth, "+".join(classes), len(WORD.findall(straight(text))), len(han(text)),
                      hashlib.sha256(text.encode("utf8")).hexdigest()])
    places = {"M": "session explorer", "W": "session explorer, works", "D": "chart 'drift'", "P": "chart 'flags'", "C": "chart 'encoded'", "R": "chart 'reasons'", "N": "chart 'reasons', event marks"}
    for i in c["items"]:
        f = C.pieces(i["text"])
        k = sum(x in c["rendered"] for x in f)
        line(i["id"], places[i["id"][0]], i["agent"], i["when"], kind(i["channel"]), "hidden" if not k else "visible" if k == len(f) else "partly visible", i["classes"], i["text"])
    for b in c["blocks"]:
        line(b["id"], "article, section " + b["section"], b["agent"], b["when"], "article", "visible", b["classes"], b["text"])
    for v in c["versions"]:
        if v["group"] in ("table", "inline"):
            line(v["id"], "article, " + v["channel"].replace("quoted in the article's prose, ", ""), v["agent"], v["when"], kind(v["channel"]), "visible", ["AGENT"], v["text"])
    write(f"{out}/provenance.tsv", ["id", "utterance", "place", "author_as_labelled", "time_pst", "channel", "depth", "class", "english_words", "chinese_characters", "sha256_of_text"], lines)
    return kept


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    corpus = C.build()
    kept = publish(corpus, sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
    print(f"{len(corpus['utterances'])} utterances; published: " + ", ".join(f"{len(k)} ngrams of {n}" for n, k in kept.items()))
    print("longest run of words the published trigrams give back:", chains(corpus["utterances"], kept[3])[:2])
