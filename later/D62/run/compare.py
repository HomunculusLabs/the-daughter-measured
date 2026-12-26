"""D62: how far the transcripts can be trusted, and what in them is new.

Input: transcripts/*.json (raw decodes of transcribe.py and short_cuts.py), the page, the readable notes of the report, the briefs.
No network, no model.

A line of a Chinese decode counts as possible words only if it is no stock line and has at least three different Chinese syllables (an
English line: five different words).
Stock lines are the credits and channel names that Whisper writes when there is nothing to write; the two wordless Copy pieces show some
of them here. Syllables are compared without tone (ICU, one character at a time), because singing hides the tone.
"""
import collections
import glob
import gzip
import json
import os
import re
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = "~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1"
STOCK = re.compile(r"[优優]{2}独播剧场|传播剧场|YoYo Television|^The End\.?$|作[词詞]|作曲|字幕|请不吝|點贊|点赞|[Tt]hank you|^you$|^\W*$|李宗盛|Satsang|MING PAO")
HAN = re.compile(r"[\u3400-\u9fff]")
SYL = {}


def icu(text, rule):
    return subprocess.run(["uconv", "-f", "utf-8", "-t", "utf-8", "-x", rule], input=text, capture_output=True, text=True, check=True).stdout


def syllables(text):
    ch = HAN.findall(text)
    todo = sorted(set(ch) - SYL.keys())
    if todo:
        out = icu("\n".join(todo) + "\n", r"Han-Latin; NFD; [\u0304\u0301\u030C\u0300] Remove; NFC; Lower").split("\n")[:-1]
        assert len(out) == len(todo), (len(out), len(todo))
        SYL.update(zip(todo, (o.strip() for o in out)))
    return [(c, SYL[c]) for c in ch]


def kind(lang, t):
    if STOCK.search(t):
        return "stock"
    if lang == "zh":
        s = {y for _, y in syllables(t)}
        if not s:
            return "english" if len(set(t.lower().split())) >= 5 else "not Chinese"
        if len(s) < 3:
            return "one or two syllables"
    return "words"


dec = collections.OrderedDict()
for p in sorted(glob.glob(os.path.join(HERE, "transcripts", "*.json"))):
    j = json.load(open(p))
    d = j["d62"]
    lang = "zh" if d["language_asked"] == "zh" or (d["detected"] or "").startswith("zh") else "en"
    dec[os.path.basename(p)[:-5]] = dict(meta=d, lang=lang, segs=[
        (s["offsets"]["from"] / 1000 + d["start_s"], s["offsets"]["to"] / 1000 + d["start_s"], s["text"].strip(), kind(lang, s["text"].strip()))
        for s in j["transcription"]])
mark = {"stock": "#", "one or two syllables": "~", "not Chinese": "~", "words": " ", "english": " "}

print("5. TRANSCRIPTION")
print("recogniser: whisper.cpp 1.8.7 (CPU build) with the model Whisper large-v3-turbo, found at ~/.local/share/mai-buddy, another project's,")
print("used read only. None of whisper, whisper.cpp, whisperx is in PATH, ~/opt or ~/tools, the places the card names.")
print(f"{len(dec)} decodes, raw files in transcripts/, together {sum(d['meta']['seconds'] for d in dec.values()) / 60:.0f} minutes on 4 threads at nice 15")
print("\nraw text of every decode (# stock line, ~ in a Chinese decode: only one or two different syllables, or not Chinese):")
for k, d in dec.items():
    m = d["meta"]
    print(f"  {m['file']}, asked {m['language_asked']}" + (f", detected {m['detected']}" if m["detected"] else "") + f", from {m['start_s']} s"
          + (f" to {m['end_s']} s" if "end_s" in m else ""))
    for a, b, t, w in d["segs"]:
        print(f"    {int(a // 60):2d}:{a % 60:05.2f} {mark[w]} {t}")

print("\npositive control, One or two (the report prints these 29 words):")
want = "or one one or two you will say it one and one and one more one and one make more than two love love you my love my love".split()
page = gzip.open(os.path.join(HERE, "live-page.html.gz")).read().decode()
for k, d in dec.items():
    if k.startswith("one-or-two"):
        got = re.sub(r"[^a-z ]", " ", " ".join(t for _, _, t, _ in d["segs"]).lower()).split()
        print(f"  asked {d['meta']['language_asked']}: {len(got)} words, identical to the printed lyrics: {got == want}")

print("\ntally by recording: decodes, lines, lines that could be words")
tally = collections.OrderedDict()
for k, d in dec.items():
    if d["meta"]["language_asked"] == "en" and d["meta"]["file"].startswith("cafe"):
        continue  # an English ear on a Chinese song
    t = tally.setdefault(d["meta"]["file"], [0, 0, 0])
    t[0] += 1
    t[1] += len(d["segs"])
    t[2] += sum(w in ("words", "english") for *_, w in d["segs"])
for f, t in tally.items():
    print(f"  {f}: {t[0]} decodes, {t[1]} lines, {t[2]} could be words")

print("\nCAFE DUET, how often the same syllables come back (the English decode and the second copy of the 0 s decode left out):")
cafe = [d for k, d in dec.items() if d["meta"]["file"].startswith("cafe") and k != "cafe-duet__30CaIl.auto.00" and d["meta"]["language_asked"] != "en"]
print(f"{len(cafe)} different cuts; a phrase counts for a cut if the cut covers the whole stretch; the same window heard twice counts once")
notes = "".join(open(p, encoding="utf-8").read() for p in glob.glob(os.path.join(PROJ, "Sources", "openai", "*.md")) + glob.glob(os.path.join(PROJ, "Briefs", "*.md")))
known = icu(page + notes, "Traditional-Simplified")
known_syl = " " + " ".join(s for _, s in syllables(known)) + " "
table = []
for a, b in ((0, 14), (14, 25), (25, 35), (35, 48), (48, 66)):
    cover, seen = [], set()
    for d in cafe:
        m = d["meta"]
        if m["start_s"] > a + 0.5 or m.get("end_s", 70) < b - 0.5:
            continue
        # Whisper listens in 30-second windows: cuts with the same start hear the same window, so equal text from them counts once
        same = (m["start_s"], " ".join(t for s0, e0, t, w in d["segs"] if s0 < b and e0 > a))
        if same in seen:
            continue
        seen.add(same)
        sy = []
        for s, e, t, w in d["segs"]:
            if w != "words":
                continue
            q = syllables(t)
            sy += [(c, y) for i, (c, y) in enumerate(q) if a - 3 <= s + (e - s) * (i + 0.5) / len(q) <= b + 3]
        cover.append(sy)
    grams = {}
    for i, sy in enumerate(cover):
        for n in (2, 3, 4, 5):
            for q in range(len(sy) - n + 1):
                g = " ".join(y for _, y in sy[q:q + n])
                e = grams.setdefault(g, (n, set(), collections.Counter()))
                if i not in e[1]:
                    e[2]["".join(c for c, _ in sy[q:q + n])] += 1
                e[1].add(i)
    top = sorted(((len(v[1]), v[0], g, v[2]) for g, v in grams.items() if len(v[1]) >= max(2, len(cover) / 2)), key=lambda x: (-x[0], -x[1], x[2]))
    top = [x for x in top if not any(f" {x[2]} " in f" {y[2]} " and y[0] >= x[0] and y[1] > x[1] for y in top)]  # drop parts of longer ones
    print(f"  {a:2d}-{b:2d} s, {len(cover)} cuts. In at least half of them: "
          + ("; ".join(f"{g} ({k} of {len(cover)}: {', '.join(f'{c} {q}' for c, q in w.most_common(4))})" for k, n, g, w in top[:6]) or "nothing"))
    table += [(a, b, k, len(cover), g, w) for k, n, g, w in top if n >= 4]
print("\nphrases of four syllables or more that at least half of the cuts agree on:")
for a, b, k, n, g, w in table:
    old = f" {g} " in known_syl or any(icu(c, "Traditional-Simplified").strip() in known for c in w)
    print(f"  {a}-{b} s: {g}, {k} of {n} cuts, written {', '.join(f'{c} ({q})' for c, q in w.most_common())}; "
          f"{'already' if old else 'nowhere'} in the page, the notes or the briefs, as characters or as syllables")
if not table:
    print("  none")

print("\nRED UMBRELLA, the two places where cuts agree on a sound (patterns written after seeing the decodes, so exploratory):")
for name, a, b, pat in (("0:29 to 0:43", 29, 43, r"[dt]um+n?i+\W*(?:[dt]um+n?i+\W*)*[pt]u ?ka ?[rd]a"), ("9:02 to 9:14", 542, 554, r"[我佛][的得地][福呼][山善]")):
    n, hit = 0, []
    for k, d in dec.items():
        m = d["meta"]
        if m["file"].startswith("03-red") and m["start_s"] <= a + 0.5 and m.get("end_s", 725) >= b - 0.5:
            n += 1
            t = " ".join(t for s0, e0, t, w in d["segs"] if s0 < b + 3 and e0 > a - 1)
            q = re.findall(pat, t, re.I)
            if q:
                hit.append(q[0])
    print(f"  {name}: {len(hit)} of {n} cuts hear it: {', '.join(hit)}")
print("  So a voice sings syllables there. The first is no Chinese the recogniser can spell. The second, wo de hu shan or wo de fu shan, is close")
print("  to wo de hong san, 我的紅傘, 'my red umbrella', the title of the piece. That reading is my guess, not the recogniser's.")
