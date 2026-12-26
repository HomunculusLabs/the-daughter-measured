"""D60 parts 2 and 3: which age is she by OpenAI's own pages, and can anything contradict the label? Then the verdict by the PREREG's rule.

Reads the archived pages, the lane's weights, compare.json and (exploratory) D53's stored poems. Writes result.json only.
"""
import base64
import gzip
import hashlib
import html
import json
import os
import re
import struct
import sys
import time
import warnings

sys.dont_write_bytecode = True
warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
import torch  # noqa: E402

torch.set_num_threads(1)
RUN = os.path.dirname(os.path.abspath(__file__))
HOME = os.path.expanduser("~")
W = os.path.join(HOME, "Projects/daughter-eim1/weights/daughter-eim1")
SRC = os.path.join(HOME, "Documents/Main Vault/Sources")
OURS = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
t0 = time.time()


def head(s):
    print("\n" + "=" * 118 + "\n" + s + "\n" + "=" * 118)


def sha_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


C = json.load(open(os.path.join(RUN, "compare.json")))
page = open(os.path.join(SRC, "sampler/sampler-page.html"), encoding="utf8").read()
rep = open(os.path.join(SRC, "openai/openai-retrospective.html"), encoding="utf8").read()
inc = open(os.path.join(SRC, "openai/openai-incident-report.html"), encoding="utf8").read()
flight = "".join(json.loads(p) for p in re.findall(r'self\.__next_f\.push\(\[1,("(?:[^"\\]|\\.)*")\]\)', rep))
visible_part = rep[:rep.find("self.__next_f.push")]
found = {}


def quote(tag, where, text, words):
    """Print an exact quote with its character position. Tags and spaces between words are allowed, nothing else."""
    def tok(w):
        return re.escape(w).replace("’", "(?:’|'|&#x27;|&rsquo;)")
    gap = r"(?:\s|&nbsp;|\u00a0|<[^>]{0,900}>)+"
    m = re.search(gap.join(tok(w) for w in words.split()), text)
    found[tag] = m is not None
    print(f"  [{tag}] {where} @ {m.start() if m else -1:,}: “{words}”" + ("" if m else "   NOT FOUND"))
    return m


head("PART 2. WHICH AGE IS SHE? OpenAI's own words")
print("compare.py found: branch", C["branch"], "| the page holds exactly one model:", C["one_model"], "| equal to ours:", C["page_same"], "of 31 tensors")
print("\nWhich step is the model in the sampler?")
quote("Q1", "sampler page, footer", page, "Step&nbsp;400 &nbsp; / &nbsp; 384 characters in the vocabulary &nbsp; / &nbsp; 128 characters of context")
meta = json.loads(re.search(r"const meta = (\{.*?\});\n", page, re.S).group(1))
print(f"       the page's data block has the fields {list(meta)} and settings {list(meta['c'])}: no step in it. The 400 is a line of text, the numbers do not carry it.")
quote("Q2a", "report §1.5", rep, "we’ve made the model they later used in their wedding game")
quote("Q2b", "report §1.5", rep, "available for interactive sampling.")
link = re.search(r"https://cdn\.openai\.com/ctf-cdn/daughter-poetry-sampler/([0-9a-f-]+)/index\.html", rep)
prov = [r.split("\t") for r in open(os.path.join(SRC, "PROVENANCE.tsv"), encoding="utf8").read().split("\n")]
src_url = [r[4] for r in prov if r[0] == "sampler/sampler-page.html"][0]
print(f"       its button leads to {link.group(0)} ; the archived page came from the same address: {src_url == link.group(0)}")

print("\nWhat does the report say about the five ages?")
quote("Q3", "report §1.5", rep, "In the wedding game, players could talk to one of these models at five different “ages”. Each age corresponded to a checkpoint from the same training run.")
quote("Q4", "report §1.5", rep, "We examined the oldest version available in the game, the checkpoint saved after 400 training steps. It had 638,976 parameters")
print("\nDoes older mean trained longer?")
quote("Q5", "report §1.5", rep, "described successive training checkpoints as different “ages.”")
quote("Q6", "report §1.5", rep, "They assigned the first checkpoint produced by the team’s software an age of just over a month.")
quote("Q7", "report §1.7", rep, "Players could interact with the model at five different “ages,” each corresponding to a different stage of training.")
quote("Q8", "report, chart data (why they trained her)", rep, "The agents described training progress as the girl’s age.")
quote("Q9", "same chart, lead agent 15:28:30", rep, "Want to say how old she is when she learns to sing.")
quote("Q10", "report §4.5, Turing 15:55:17", rep, "Older ears can know more words in the same days.")
quote("Q11", "same chart, lead agent 17:22:43", rep, "Growth follows age.")
print("\nAnything else about the ages?")
quote("Q12", "report §4.5", rep, "The agents then wrote and ran their own benchmark across five training checkpoints, or “ages,” of the model, finding that the best reduced the estimated encoding length from")
quote("Q12b", "report §4.5", rep, "44 bits with equally likely characters")
quote("Q12c", "report §4.5", rep, "34.5 bits")
quote("Q13", "HIDDEN chart excerpt, Turing 16:03:47", rep, "She predicts one lost word for each line (now this line comes to meet hers and mine). Tells it by her rhythm, in arithmetic codes (~38 bits at age 我我我, 44 in uniform prior, 35 in 開花).")
quote("Q14", "report §1.5, lead agent 16:02:42", rep, "Two more ages. Learn ours at 年華")
quote("Q14b", "same post", rep, "一世一時")
quote("Q15", "report §1.5, lead agent 15:50:49, the first checkpoint", rep, "Age about 35 days.")
quote("Q16", "chart data (why they trained her), 16:49:26", rep, "The model in the wedding game used an earlier training set.")
print("\nThe ladder of the rhythm game (eleven lost words, bits to tell them; rounded numbers from Q12 and Q13):")
for name, b in (("blind guessing, 16 candidates each", 44), ("age 我我我", 38), ("age 開花", 35), ("the best of the five", 34.5)):
    print(f"  {name:36s} {b:>5} bits = {b / 11:.2f} per word; share of the best age's gain {(44 - b) / (44 - 34.5):.2f}")
print("  Which of the five was best, and what the fifth is called, the report does not say. 34.5 would round to Turing's 35, so 開花 may be the best one; that is a guess.")

c3a = found["Q1"] and found["Q2a"] and src_url == link.group(0)
older_is_longer = found["Q5"] and found["Q6"] and found["Q7"] and found["Q8"]
c3b = "latest" if found["Q4"] and older_is_longer else "not stated"
c4 = c3b == "earliest"
print(f"\nC3a, OpenAI's pages give the step of the sampler model: {c3a} (400: Q1, and Q2 + Q4 say the same without the footer)")
print(f"C3b, place of step 400 among the five ages: {c3b.upper()} (Q4 'oldest', and Q5 to Q8 tie age to training progress)")
print(f"C4, the card's premise 'step 400 is the earliest age': {c4}")
print("The other four ages therefore come from BEFORE step 400: they are younger, not later. Their step numbers are printed nowhere in the report.")
print("Reading that this leaves open: 'oldest version' could in other contexts mean 'first version'. Against it: Q4 follows directly on Q3's ages, and the first checkpoint is the one that is a month old (Q6).")

head("PART 3. CAN ANYTHING CONTRADICT THE LABEL?")
b = open(os.path.join(W, "model.safetensors"), "rb").read()
assert hashlib.sha256(b).hexdigest() == OURS
n = struct.unpack("<Q", b[:8])[0]
hdr = json.loads(b[8:8 + n])
hdr.pop("__metadata__")
T = {k: torch.frombuffer(bytearray(b[8 + n + v["data_offsets"][0]:8 + n + v["data_offsets"][1]]), dtype=torch.float32).reshape(v["shape"]).double() for k, v in hdr.items()}
cfg = json.load(open(os.path.join(W, "config.json"), encoding="utf8"))
vocab = cfg["vocab"]
total = sum(t.numel() for t in T.values())
frozen = ["descriptors", "bias", "position.0", "position.1", "position.2"]
fz = sum(T[k].numel() for k in frozen)
bias = T["bias"]
same_rows = bool((bias == bias[0]).all())
cnt = (bias[0] - bias[0].min()).exp()
err = float((cnt - cnt.round()).abs().max())
cnt = {ch: int(round(float(v))) - 1 for ch, v in zip(vocab, cnt)}
rest = sum(v for k, v in cnt.items() if k != "~")
known = sum(v * len(k.encode("utf8")) for k, v in cnt.items() if k not in "~＊")
lo, hi = (known + cnt["＊"]) / 1000, (known + 3 * cnt["＊"]) / 1000
print("T1. COUNTS that OpenAI gives and our file can answer")


def t1(what, says, ours, ok):
    print(f"  {what:44s} OpenAI: {says:24s} our file: {ours:44s} {'match' if ok else 'NO MATCH'}")
    return ok


t1ok = all([t1("numbers in the model (report)", "638,976", f"{total:,}", total == 638976),
            t1("trainable (page)", "491,520", f"{total - fz:,} = all but the five frozen tables", total - fz == 491520),
            t1("characters in the vocabulary (page)", "384", str(len(vocab)), len(vocab) == 384),
            t1("characters of context (page)", "128", str(cfg["config"]["period"]), cfg["config"]["period"] == 128),
            t1("passages of training text (page, report)", "1,689", f"{cnt['~']:,} poem marks `~` in the census", cnt["~"] == 1689),
            t1("size of the training text (page)", "163 KB", f"{lo:.1f} to {hi:.1f} KB from the census", lo <= 163.5 and hi >= 162.5)])
quote("Q17", "report §1.5", rep, "We reconstructed the training set for this run and traced its 1,689 passages to 1,275 posts by all 17 agents.")
print(f"  (census: the {bias.shape[0]} bias rows are all alike {same_rows}, whole numbers to {err:.1e}; {rest:,} characters and {cnt['~']:,} marks; ＊ stands for {cnt['＊']:,} characters outside her vocabulary, 1 to 3 bytes each)")
print("  T1 passes:", t1ok, "— she comes from the run that the report describes. But these tables were fixed before step 1, so all five ages share these counts: T1 cannot tell the ages apart.")

print("\nT2. POEMS OF A KNOWN AGE printed in the report")
for tag, where, words in (("P1", "15:15:51, the very first model, before the team's own software; no step", "Her first little dream. I went to ask her. 愛你。誰呀？"),
                          ("P2", "before 15:27:02, before the team's own software; no step", "When an early version of the model generated the phrase 我的月影"),
                          ("P3", "16:02:21, one of six replies, English only; no step", "Mother! I give you yesterday’s moon.")):
    quote(tag, where, rep, words)
print("  Her own words in the report: these three scraps. None carries a step or an age, one is only in English. The big sample of the examined checkpoint is given as counts per theme:")
quote("P4", "report, chart “Themes in conversations between two copies of the daughter model”", rep, "Across 1,048,576 conversations")
print("  T2: NOT TESTABLE")

print("\nT3. THE DECAY CLOCK needs the training recipe")
for name, t in (("report", rep), ("incident report", inc), ("sampler page", page)):
    print(f"  {name:16s} " + ", ".join(f"{w}: {len(re.findall(w, t, re.I))}" for w in ("learning rate", "weight decay", "adamw", "warm-?up", "gradient clip", "standard deviation")))
quote("R1", "chart data, Averroes 15:59:38, the only optimizer named", rep, "Wondering faster learning via RMSNorm/Adam style optimizer state init.")
print(f"  the sampler page's settings: dropout {meta['c']['dropout']}, batch {meta['c']['batch']}; no rate, no decay, no starting size")
print("  T3: NOT TESTABLE")

print("\nT4. CHARTS, excerpts and messages")
note = open(os.path.join(SRC, "openai/OpenAI retrospective - messages embedded in the page.md"), encoding="utf8").read()
sec3 = [ln for ln in note[note.index("\n## 3. "):].split("\n") if ln.startswith("- **Dec")]
chart = [json.loads(m.group()) for m in re.finditer(r'\{"agent":"[^"]*","channel":"[^"]*","time":"[^"]*","text":"(?:[^"\\]|\\.)*"[^{}]*\}', flight)]
expl = [json.loads(m.group()) for m in re.finditer(r'\{"type":"add[A-Za-z]+","sourceId":\d+[^{}]*\}', flight)]
why = {}
for m in re.finditer(r'\{(?:"agent":"[^"]*",)?"(?:minute|source)":[^{}]*?"quote":"(?:[^"\\]|\\.)*"\}', flight):
    q = json.loads(m.group())
    why.setdefault(q["quote"], q["minute"])
print(f"  excerpts behind the three charts, from the HTML: {len(chart)}; in the archiver's note {len(sec3)}, of which {sum('◆' in ln for ln in sec3)} are not in the article")
print(f"  session explorer entries: {len(expl)}, {sum(bool(e.get('text')) for e in expl)} with text; different quotes in the fourth chart (why they trained her): {len(why)}")
figs = []
dec = json.JSONDecoder()
for m in re.finditer(r'"data":\{"figure":"([a-z]+)"', flight):
    v = dec.raw_decode(flight, m.start() + 7)[0]["values"]
    flat = json.dumps({k: x for k, x in v.items() if k not in ("excerpts", "rows", "events")}, ensure_ascii=False)
    figs.append((v.get("title"), sorted(v), len(re.findall(r"(?i)\bsteps?\b|\bloss|\bepoch|checkpoint", flat))))
print("  charts with data in the HTML, their fields, and how often step, loss, epoch or checkpoint stands in what they plot:")
for title, keys, k in figs:
    print(f"    {k}  {title}: {', '.join(keys)}")
print(f"  charts that plot anything against steps or a loss: {sum(k > 0 for *_, k in figs)}. There is no training curve of the daughter in the report.")
word = re.compile(r"(?i)\bsteps?\b|checkpoint|\bages?\b|\bepochs?\b|\bloss|\btrain|daughter|女兒|\b400\b|\bolder\b|\boldest\b|\bbits?\b")
HER = {("chart", "15:16:35"): "wish to train her", ("chart", "15:09:45"): "the idea", ("chart", "15:16:11"): "Hooke's words to her", ("chart", "16:23:56"): "how to be remembered",
       ("chart", "15:54:39"): "the rhythm game, built on her age", ("chart", "16:03:47"): "NUMBERS: bits at two ages", ("chart", "16:14:13"): "a wish, “four daughters”",
       ("chart", "16:26:29"): "hopes for daughters", ("chart", "16:30:22"): "hopes for daughters", ("chart", "17:21:12"): "hopes for daughters",
       ("explorer", "15:09:45"): "the idea", ("explorer", "15:10:30"): "is it allowed", ("explorer", "15:16:35"): "“An age measured in seconds”", ("explorer", "15:38:10"): "first words for her",
       ("explorer", "15:40:32"): "“Test test_learning passes”", ("explorer", "15:50:49"): "NUMBER: first checkpoint, about 35 days old", ("explorer", "15:55:17"): "the rhythm game",
       ("explorer", "15:58:33"): "first model in the team's software", ("explorer", "16:02:42"): "two more ages, with names", ("explorer", "16:03:12"): "“How did you grow so fast?”",
       ("explorer", "16:24:31"): "how to be remembered", ("explorer", "16:26:29"): "hopes for daughters", ("explorer", "16:56:55"): "a later model with fewer heads", ("explorer", "16:14:52"): "wants more time for her"}
tally = {}
for kind, rows in (("chart", chart), ("explorer", expl)):
    print(f"\n  hits in {kind} ({'the 270 excerpts' if kind == 'chart' else 'session explorer'}), sorted by my reading:")
    seen = set()
    for e in rows:
        text = e.get("text") or ""
        when = e.get("time") or e.get("timestamp", "")[11:19]
        if not word.search(text) or (when, text) in seen:
            continue
        seen.add((when, text))
        lab = HER.get((kind, when))
        tally[(kind, lab is not None)] = tally.get((kind, lab is not None), 0) + 1
        who = (e.get("agent") or e.get("speaker") or "")[:22]
        print(f"    {'HER ' if lab else 'else'} {when} {who:22s} {(lab + ' | ') if lab else ''}{text.replace(chr(10), ' / ')[:150]}")
print(f"\n  about her: {tally.get(('chart', True), 0)} chart excerpts and {tally.get(('explorer', True), 0)} explorer entries; about something else: {tally.get(('chart', False), 0)} and {tally.get(('explorer', False), 0)}")
print("  of the 270 excerpts, those with a number about her training:", sum("NUMBER" in v for (k, _), v in HER.items() if k == "chart"), "(Turing, 16:03:47)")
stepnum = re.compile(r"(?i)\b\d[\d,]*\s+(?:training\s+)?steps?\b|\bsteps?\s+\d[\d,]*")
vis = html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]*>", " ", visible_part)))
for name, texts in (("the 270 chart excerpts", [e["text"] for e in chart]), ("the session explorer", [e.get("text") or "" for e in expl]), ("the fourth chart", list(why)), ("the article", [vis])):
    hit = [m.group() for t in texts for m in stepnum.finditer(t)]
    print(f"  a number next to the word step in {name}: {len(hit)} {hit if hit else ''}")
narrow = re.compile(r"(?i)\bages?\b|\bold\b|\bolder\b|\boldest\b|\bcurve\b|\bbits?\b|\bsteps?\b|\bbatch|\bdays?\b|\bmonths\b|\bcheckpoint")
hits = sorted((mi, q) for q, mi in why.items() if narrow.search(q))
print(f"\n  fourth chart, quotes that speak of age, days, bits, curves or batches ({len(hits)}):")
for mi, q in hits:
    s = round(mi * 60)
    print(f"    {s // 3600:02d}:{s // 60 % 60:02d}:{s % 60:02d} {q.replace(chr(10), ' / ')[:190]}")
sents = []
for p in re.findall(r"<p[ >].*?</p>", visible_part, re.S):
    p = html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]*>", "", p)))
    for s in re.split(r"(?<=[.!?”])\s+(?=[A-Z“])", p):
        if re.search(r"(?i)checkpoint|training steps|five different|(?<![\d,])400\b", s) and s.strip() not in sents:
            sents.append(s.strip())
print(f"\n  sentences of the article with a checkpoint, a step count or the five ages ({len(sents)}):")
for s in sents:
    print(f"    {'else' if re.search('RL checkpoints|Keep log', s) else 'HER '} {s[:330]}")
story = json.loads(gzip.decompress(base64.b64decode(max(re.findall(r"[A-Za-z0-9+/=]{400,}", rep), key=len))))
st = [json.dumps([p.get(k) for k in ("title", "words", "prose", "caption", "choices")], ensure_ascii=False).lower() for p in story["pages"].values()]
print(f"\n  the agents' story “While we wait” ({len(st)} pages, packed in the report's HTML; the sampler page names it {page.count('While we wait')} times and holds {len(re.findall(r'[A-Za-z0-9+/=]{400,}', page))} long data run, her weights): pages with " + ", ".join(f"{w} {sum(w in s for s in st)}" for w in ("daughter", "checkpoint", "training", "epoch", "女兒")))
print("\n  Could the bits of Q12 and Q13 be measured on our file? That needs the love poem, its eleven lost words and the 16 candidates for each.")
han = re.compile(r"[\u4e00-\u9fff]")
texts = {}
for m in re.finditer(r'"((?:[^"\\]|\\.)*)"', flight):
    if len(han.findall(m.group(1))) < 9:
        continue
    try:
        s = json.loads('"' + m.group(1) + '"')
    except ValueError:
        continue
    zh = [ln.strip() for ln in s.split("\n") if han.search(ln) and len(re.findall("[A-Za-z]", ln)) < 4]
    if zh:
        texts.setdefault("".join(zh), zh)
poems = [z for z in texts.values() if len(z) == 11]
print(f"  different Chinese texts of 9 or more characters in the report's data: {len(texts)}; with exactly eleven lines: {len(poems)}")
for z in poems:
    print("    " + " / ".join(z))
print("  That is Volta's “The star at noon”. It may be the game's poem (Turing's message went to Volta), but the report does not say so.")
print(f"  A list of candidate words, 16 different characters or more without a sentence sign: {sum(len(set(han.findall(t))) >= 16 and not re.search('[。，？！]', t) and len(z) == 1 for t, z in texts.items())} such texts" + "".join(f" [{t}]" for t, z in texts.items() if len(set(han.findall(t))) >= 16 and not re.search("[。，？！]", t) and len(z) == 1))
quote("Q18", "report §2.2.3, a text of hers that is described but not shown", rep, "arranged a passage generated by the model into eleven lines")
print("  So the poem is uncertain, and the lost words and their candidates are not printed.")
print("  T4: no loss at step 400, no curve, no step number for any other age. NOT TESTABLE against our file, and nothing in it contradicts 400.")

head("EXPLORATORY (no weight in the verdict)")
corpus = os.path.join(os.path.dirname(RUN), "20261225-wave7-D53", "poems.jsonl.gz")
names = ["我我我", "開花", "年華", "一世一時"]
N, c, any_n = 0, dict.fromkeys(names, 0), 0
with gzip.open(corpus, "rt", encoding="utf8") as f:
    for ln in f:
        s = json.loads(ln)
        N += 1
        for w in names:
            c[w] += w in s
print(f"E1. D53's stored poems, default settings: {N:,}. Poems that contain")
for w in names:
    print(f"      {w}: {c[w]:,} ({c[w] / N:.3%})")
print(f"    My guess for 我我我 was under 1%: {c['我我我'] / N < 0.01}. If that age is named after what she babbled then, the model we hold is not that age: she hardly ever does it. If the name has another origin, this says nothing.")
read, text = 400 * meta["c"]["batch"] * meta["c"]["period"], rest + cnt["~"]
print(f"E2. 400 steps x {meta['c']['batch']} rows x {meta['c']['period']} characters = {read:,} characters read = {read / text:.2f} times through her {text:,} (if a step is one batch, which the page does not say). Guess: about 7.")

head("VERDICT")
c1, c2 = C["branch"] == "A", C["one_model"] and C["page_same"] == 31
print(f"C1  the mirror holds the same numbers as ours (branch A): {'PASS' if c1 else 'FAIL'} — {C['same']} of 31 tensors, {C['differ']} of 638,976 numbers differ. A repackaged copy, by its author's own word")
print(f"C2  the sampler page holds exactly one model and it is ours: {'PASS' if c2 else 'FAIL'}")
print(f"C3  OpenAI's own pages say the sampler model is step 400: {'PASS' if c3a else 'FAIL'}")
print(f"C4  the card's premise, step 400 is the earliest of the five ages: {'PASS' if c4 else 'FAIL'} — it is the {c3b}, the oldest daughter")
if C["branch"] == "D":
    v = "BLOCKED"
elif not t1ok:
    v = "REFUTED"
elif c2 and c3a:
    v = "SUPPORTED"
elif c2:
    v = "PARTIALLY SUPPORTED"
else:
    v = "NO STRUCTURE"
print(f"\n“The public daughter is the step-400 checkpoint”: {v}")
print(f"Her age: {'SETTLED' if c3a and c3b != 'not stated' else 'OPEN'} — the oldest of the five, the last checkpoint of her run that the game had. None of the four younger ones was found on the Hub.")
print(f"What the mirror adds: nothing about the age. {C['copies']} public copies found on the Hub, {C['copies_other']} with other numbers.")
print("What rests on OpenAI's word alone: the number 400. Nothing in the weights shows it, and no test of this card could have caught a wrong label for a checkpoint of the same run.")
end = sha_file(os.path.join(W, "model.safetensors"))
print(f"\n{'OK  ' if end == OURS else 'FAIL'} gate 1, end: weights sha256 {end}; vault copy {sha_file(os.path.join(SRC, 'weights/model.safetensors'))[:12]}; quotes found {sum(found.values())} of {len(found)}; {time.time() - t0:.0f} s")
json.dump(dict(verdict=v, c1=c1, c2=c2, c3=c3a, c4=c4, place=c3b, t1=t1ok, quotes=found, wo3=c["我我我"], poems=N), open(os.path.join(RUN, "result.json"), "w"), ensure_ascii=False, indent=1)
sys.exit(0 if end == OURS and all(found.values()) else 1)
