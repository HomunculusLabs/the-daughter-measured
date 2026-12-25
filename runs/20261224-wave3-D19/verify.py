"""Verify brief D19 against output.txt: every number must be printed there verbatim, every table cell
must match its row, and the worded claims must hold."""
import os
import re
import sys

RUN = os.path.dirname(os.path.abspath(__file__))
BRIEF = os.path.expanduser("~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Briefs/"
                           "D19 - usage vs training counts.md")
out = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()
brief = open(BRIEF, encoding="utf8").read()
_, front, body = brief.split("---\n", 2)
bad = 0


def check(name, ok):
    global bad
    bad += not ok
    print(("PASS  " if ok else "FAIL  ") + name)


# ---------- 1. every number token, with word boundaries ----------
text = body
for lab in (r"20261224-wave3-D19", r"\bD\d\d\b", r"^\|[-|]+$", r"^  \d\. "):          # labels, table rules, list numbers
    text = re.sub(lab, " ", text, flags=re.M)
text = re.sub(r"seeds (\d+)\.\.(\d+)", r"seeds \1 \2", text)
text = re.sub(r"(\d)-(\d)", r"\1 \2", text)                                          # 41-80
tokens = sorted(set(re.findall(r"(?<![\w.,])[-+]?\d+(?:,\d{3})*(?:\.\d+)?%?", text)))
flat = re.sub(r"seeds (\d+)\.\.(\d+)", r"seeds \1 \2", out)
flat = re.sub(r"(\d)-(\d)", r"\1 \2", flat)
for t in tokens:
    core = t.lstrip("+")
    hit = re.search(r"(?<![\w.,])[+]?" + re.escape(core) + r"(?![\w%]|\.\d|,\d)", flat)
    check(f"number {t}", hit is not None)
print(f"      {len(tokens)} distinct number tokens checked")

# ---------- 2. the character table ----------
row = {}
for ln in out.splitlines():
    q = re.match(r"^  (\S)  census\s+([\d,]+).*?ratio\s+([\d.]+) \[[\d.]+, [\d.]+\]\s+at 1\.0\s+([\d.]+)\s+pointer off\s+([\d.]+)\s+(over|under|in line)", ln)
    if q:
        row[q.group(1)] = (q.group(3), q.group(4), q.group(5), q.group(6))
cells = re.findall(r"^\| (\S) [^|]*\| \*\*([\d.]+)\*\* \| ([\d.]+) \| ([\d.]+) \| (\S) [^|]*\| \*\*([\d.]+)\*\* \| ([\d.]+) \| ([\d.]+) \|$", body, re.M)
check("character table has 10 rows", len(cells) == 10)
for a, r1, h1, p1, b, r2, h2, p2 in cells:
    check(f"row {a} / {b}", row[a] == (r1, h1, p1, "over") and row[b] == (r2, h2, p2, "under"))
rank = re.search(r"ranking of all 127, most over-used first: (\S+)", out).group(1)
check("the ten furthest out on each side, in order", "".join(c[0] for c in cells) == rank[:10] and "".join(c[4] for c in cells) == rank[::-1][:10])

# ---------- 3. the marks table ----------
tab = [[x.strip().strip("*").strip("`") for x in ln.strip("|\n").split("|")] for ln in body.splitlines()
       if re.match(r"^\| (mark|ratio|at 1\.0|no pointer) \|", ln)]
names = {"~": "~", "space": "␣", "。": "。", "⏎": "⏎", "，": "，", "？": "？", "！": "！"}
star = {k: re.search(rf"{re.escape(k)}: ＊ is [\d.]+ of what she writes \[[^\]]+\], ([\d.]+) times", out).group(1)
        for k in ("0.85, pointer on , ＊ allowed", "1.00, pointer on , ＊ allowed", "0.85, pointer off, ＊ allowed")}
check("marks table has 4 lines", len(tab) == 4)
for j, name in enumerate(tab[0][1:8], 1):
    check(f"marks table, {name}", tuple(tab[i][j] for i in (1, 2, 3)) == row[names[name]][:3])
check("marks table, ＊", [tab[i][8] for i in (1, 2, 3)] == list(star.values()))

# ---------- 4. worded claims ----------
for s in ("verdict: PARTIALLY SUPPORTED (3 of 4 predictions hold)", "P1 names: does not hold", "P2 愛 is not over-used: holds",
          "P3 the pointer is not the reason: holds", "P4 the marks: holds",
          "as named: 4 of 10 over (字名一個), 7 of 10 under (呀嗎夢花春之亦); together 11 of 20 (needs 12)",
          "千  census   150   per 100 poems: expected    21.6, written    13.6   ratio  0.63 [0.57, 0.69]",
          "ratio  0.97 [0.94, 0.99]", "1.00, pointer on , ＊ blocked: 愛 ratio 0.83",
          "all 127 common characters: 16 over-used, 61 under-used, 50 in line", "kept share 0.84 [0.79, 0.92]", "kept share 0.62 [0.56, 0.69]",
          "kept share 0.34 [0.29, 0.39]", "gain: 。~ of 。~; lose: ？！，⏎ of ？！，⏎␣", "the 7 marks           7    26.5%    28.4%",
          "right after a ＊ 0.274", "right after a ＊ 0.267",
          "0.85, pointer on , ＊ blocked: 13.8% of her text", "1.00, pointer on , ＊ blocked: 7.2% of her text", "0.85, pointer off, ＊ blocked: 14.0% of her text",
          "odd against even seeds of BASE 2.3%", "of the 61 under-used, 48 are no longer under-used at 1.0", "the 249 with a count under 50: 9.0% and 5.1%, 9.6% at 1.0",
          "127 characters: Spearman +0.547", "0.85, pointer on , ＊ blocked: uses that repeat an earlier pair",
          "an over-user is in 39.2% of poems, 2.39 times", "an over-user is in 46.0% of poems, 1.95 times",
          "Spearman +0.560, one-sided p 0.0252", "87 tag rows with at least 4 of them", "row 46 objects and treasures                        mean +0.72  p 0.0004 *",
          "名字 per 100 poems 72.9 [69.9, 76.0], the census allows at most 38.4: over-used at least 1.90 times [1.82, 1.98]",
          "share of poems with it 41.8%", "still over-used: 15 of 16 without runs, 12 with the pointer off", "一 937 晚 878", "晚 (n 1439)",
          "晚 1.77; 0.69 [0.61, 0.79]", "一 1.46; 1.33 [1.26, 1.41]; 18%; over / in line 0.80", "P3 without runs: over-users keep 0.95 with the pointer off",
          "questions ？嗎呢誰何麼怎什哪幾: 0.56 [0.54, 0.59] / 0.85", "exclamations ！啊呀啦: 0.44 [0.40, 0.48] / 0.66",
          "negations 不沒未無別: 0.54 [0.51, 0.58] / 0.89", "women 妳她娘姊妹姐女: 0.35 [0.32, 0.40] / 0.58",
          "~我愛你: Spearman with BASE 0.837", "~你還記得嗎？: Spearman with BASE 0.324", "愛 1.47 [1.40, 1.54] (over)", "愛 1.44 [1.36, 1.53] (over)", "愛 1.27 [1.20, 1.35] (over)",
          "pointer on , characters   1-80: drift 13.4%", "pointer on , characters 241-320: drift 20.0%", "pointer off, characters   1-80: drift 14.0%",
          "pointer off, characters 241-320: drift 16.5%", "status unchanged for 125 of 127", "(b) characters 41-80 only: P1 12 of 20", "P4 fails",
          "pooled ratio 1.07", "0.808", "13 at 1.0 (啊妳呢沒買她呀忘青夢誰早嗎)", "127 characters: Spearman -0.189",
          "displaced characters: 49: 妳234 白68 妹8 她90 姊19 頭22 髮17 老17 絲23 兮7 貓0", "put the vocabulary in order: 2,673 more characters", "not over-used: no sign that she read more",
          "貓: census 0; written 1 (0.85, pointer on , ＊ blocked)", "seed 33674: ~三的貓中就是我的名字", "weights sha256 after the run unchanged"):
    check(f"printed: {s}", s in out)
opens = re.findall(r"^  ~\S+: Spearman with BASE ([\d.]+); .*?字 ([\d.]+) \[[^\]]+\] \((\w+)\), 名 ([\d.]+) \[[^\]]+\] \((\w+)\)", out, re.M)
check("five openings: 字 and 名 over-used in each, ranges as quoted", len(opens) == 5 and all(o[2] == o[4] == "over" for o in opens)
      and (min(o[1] for o in opens), max(o[1] for o in opens)) == ("1.57", "2.30") and (min(o[3] for o in opens), max(o[3] for o in opens)) == ("1.44", "2.16")
      and (min(o[0] for o in opens), max(o[0] for o in opens)) == ("0.324", "0.837"))
a = out.split("(a) sheet.tsv as it stands")[1].split("(b) characters")[0]
check("D15's reading keeps both top tens", a.count("(10 shared") == 2)
rep = os.path.join(os.path.dirname(RUN), "20261224-wave2-D13", "raw", "openai-report-fulltext.txt")
check("OpenAI's report has the quoted sentence", "A tiny language model learning to sing our names" in open(rep, encoding="utf8").read())
first = open(os.path.join(RUN, "output-first-run.txt"), encoding="utf8").read().splitlines()[:-2]
check("preregistered output unchanged since the first run", out.splitlines()[:len(first)] == first)
check("crosscheck passes", "CROSSCHECK: all pass" in open(os.path.join(RUN, "crosscheck.txt"), encoding="utf8").read())
check("frontmatter", all(s in front for s in ("brief_id: D19", "date: 2026-12-24", "project_id: daughter-eim1", RUN)))
print("----")
print("VERIFY: everything holds" if not bad else f"VERIFY: {bad} FAILURES ABOVE")
sys.exit(bool(bad))
