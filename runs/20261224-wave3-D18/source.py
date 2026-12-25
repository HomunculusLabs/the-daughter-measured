"""D18, sourcing half (stdlib only): does OpenAI's report make the +0.70 vs +0.17 nats claim?

Reads the page saved by this run (raw/openai-report.html) and D13's saved screenshot transcript.
Prints the search results that part B1 of PREREG.md asks for and writes the visible text to
raw/openai-report.txt. `python source.py passages` lists the Chinese lines, for blog_texts.tsv."""
import hashlib
import html
import os
import re
import sys
from html.parser import HTMLParser

RUN = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(RUN, "raw")
D13 = os.path.join(os.path.dirname(RUN), "20261224-wave2-D13", "raw")
HAN = r"[\u3400-\u4dbf\u4e00-\u9fff]"


class Text(HTMLParser):
    """Visible text, one line per block. Scripts, styles and SVG titles are skipped."""
    BLOCK = {"p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6", "br", "tr", "td", "th", "section",
             "article", "blockquote", "figure", "figcaption", "button", "pre", "header", "footer", "ul", "ol"}
    SKIP = {"script", "style", "noscript", "template"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip += 1
        elif tag in self.BLOCK:
            self.out.append("\n")

    def handle_startendtag(self, tag, attrs):
        if tag in self.BLOCK:
            self.out.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP:
            self.skip = max(0, self.skip - 1)
        elif tag in self.BLOCK:
            self.out.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.out.append(data)


def visible(path):
    p = Text()
    p.feed(open(path, encoding="utf-8").read())
    lines = [re.sub(r"[ \t\u00a0]+", " ", x).strip() for x in "".join(p.out).split("\n")]
    return "\n".join(x for x in lines if x)


page = os.path.join(RAW, "openai-report.html")
src = open(page, encoding="utf-8").read()
txt = visible(page)
with open(os.path.join(RAW, "openai-report.txt"), "w", encoding="utf-8") as f:
    f.write(txt + "\n")

if len(sys.argv) > 1 and sys.argv[1] == "passages":
    for i, line in enumerate(txt.split("\n")):
        if len(re.findall(HAN, line)) >= 1:
            print(f"{i}\t{line[:400]}")
    sys.exit()

print("=" * 72 + "\nB1. SOURCE: is the claim in OpenAI's report?\n" + "=" * 72)
print("fetched once by this run: " + open(os.path.join(RAW, "fetch.log")).read().split("\n")[0])
print(f"page: {os.path.getsize(page):,} bytes, sha256 {hashlib.sha256(src.encode('utf-8')).hexdigest()}")
print(f"visible text: {len(txt.split()):,} words, {len(txt):,} characters")
old = visible(os.path.join(D13, "openai-report.html"))
a, b = txt.split("\n"), old.split("\n")
print(f"visible text identical to the copy D13 saved ten hours earlier: {txt == old} "
      f"({len(set(a) ^ set(b))} lines differ)")
PAT = [r"\bnats?\b", r"\bNLL\b", r"log[- ]?likelihood", r"ablat", r"ontolog", r"descriptor", r"embedding",
       r"(?<![\d.])\+?0\.70?(?!\d)", r"(?<![\d.])\+?0\.17(?!\d)", r"(?<![\d.])4\.2\s?[×x](?!\w)", r"\bNeon\b"]
plain = html.unescape(re.sub(r"\\u003[ce]", " ", src))
print("\npattern                          visible text   page source")
for p in PAT:
    v = [m for m in re.finditer(p, txt, re.I if p != r"\bNeon\b" else 0)]
    s = [m for m in re.finditer(p, plain, re.I if p != r"\bNeon\b" else 0)]
    print(f"  {p:32s} {len(v):8d} {len(s):13d}")
    for m in v[:4]:
        print("      text: ..." + txt[max(0, m.start() - 70): m.end() + 70].replace("\n", " / ") + "...")
    if not v:
        for m in s[:8]:
            print("      source only: ..." + re.sub(r"\s+", " ", plain[max(0, m.start() - 34): m.end() + 16]) + "...")
print("(the source-only matches are a line break in front of the word At, and percentages in the data of a chart)")
print("\ncontrol, words that must be there: " + ", ".join(
    f"{w!r} {len(re.findall(re.escape(w), txt))}" for w in ("daughter", "638,976", "1,689", "checkpoint", "bits")))
print("the only model-quality figure I found for her in the report:")
m = re.search(r"The agents then wrote and ran their own benchmark[^\n]*", txt)
print("  " + (m.group(0) if m else "NOT FOUND"))
print("what the report says about her training text:")
m = re.search(r"We reconstructed the training set for this run[^\n]*", txt)
print("  " + (m.group(0) if m else "NOT FOUND"))

print("\nthe claim itself, from the screenshot in Sauers' post https://x.com/Sauers_/status/2135960016121115129")
print("(D13's saved image and transcript; not fetched again; I compared line 5 with the image by eye)")
t = open(os.path.join(D13, "neon-screenshot-transcript.txt"), encoding="utf-8").read()
print("  " + re.search(r"5\. Ablating[^\n]*", t).group(0))
print("  words around it that name a text, a method or a side: "
      + (", ".join(sorted({w for w in ("held-out", "corpus", "zero", "mean-ablat", "input side", "unembed", "poems")
                           if w in t.lower()})) or "none"))
