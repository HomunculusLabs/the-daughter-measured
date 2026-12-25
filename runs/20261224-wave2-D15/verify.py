"""Verify brief D15 against output.txt: every number must be printed there verbatim, every table
cell must match, and the worded claims must hold."""
import os
import re
import sys

RUN = os.path.dirname(os.path.abspath(__file__))
BRIEF = os.path.expanduser(
    "~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Briefs/"
    "D15 - the descriptor table.md")
out = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()
brief = open(BRIEF, encoding="utf8").read()
_, front, body = brief.split("---\n", 2)
main, appendix = body.split("## The 96 tags, row by row")
bad = 0


def check(name, ok):
    global bad
    bad += not ok
    print(("PASS  " if ok else "FAIL  ") + name)


# ---------- 1. every number token of the main text, with word boundaries ----------
text = main
for label in (r"20261224-wave2-D15", r"\bD\d\d\b", r"position\.\d", r"seeds 1\.\.400"):  # labels, not results
    text = re.sub(label, " ", text)
text = re.sub(r"(\d)-(\d)", r"\1 \2", text)            # row ranges such as 96-127
tokens = sorted(set(re.findall(r"(?<![\w.,])[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?:e-\d+)?%?", text)))
for t in tokens:
    core = t.lstrip("+")
    check(f"number {t}", re.search(r"(?<![\w.,])[+]?" + re.escape(core) + r"(?![\w%]|\.\d|,\d)", out) is not None)
print(f"      {len(tokens)} distinct number tokens checked")

# ---------- 2. the 96-row table, cell by cell ----------
block = out.split("row  on  lowest on")[1].split("\nC1.")[0]
printed = {r: (t, mem) for r, mem, t in re.findall(
    r"^\s*(\d+)\s+\d+\s+-?[\d.]+\s+-?[\d.]+\s{5}(\S+)  \| (.+)$", block, re.M)}
cells = re.findall(r"^\| (\d+) \| (.+?) \| (\S+) \|$", appendix, re.M)
check(f"tag table: {len(cells)} rows, all themes and members as printed",
      len(cells) == 96 and [int(c[0]) for c in cells] == list(range(96))
      and all(printed[r] == (t, mem) for r, t, mem in cells))

# ---------- 3. the frozen-tensor table ----------
rep = {n: s for n, s in re.findall(r"^(\S+)\s+\(128, \d+\)\s+[\d,]+\s+[\d,]+\s+([\d.]+)$", out, re.M)}
check("31 tensors listed", len(rep) == 31)
check("repeat shares: descriptors, bias, position tables",
      rep["descriptors"] == "0.8317" and rep["bias"] == "1.0000" and {rep[f"position.{k}"] for k in range(3)} == {"0.9999"})
check("other 26 at most 0.0006", max(float(s) for n, s in rep.items()
      if n not in ("descriptors", "bias") and not n.startswith("position")) == 0.0006 and len(rep) - 5 == 26)
check("errors", all(s in out for s in ("largest error 9.4e-07 in the cells in use", "largest error of the rebuilt bias 1.6e-07",
                                       "largest error: tags 8.2e-08, sound 5.6e-08")))

# ---------- 4. worded claims ----------
for s in ("verdict: PARTIALLY SUPPORTED", "clean on/off rows (gap >= 0.30) 96 of 96", "characters without a tag: ＊",
          "characters on per row: min 3, median 10, max 48", "marks 1,245", "characters with a tag 383", "C1 holds",
          "shared: 25 speaking, 26 music and song, 27 the voice", "79 verbs done", "80 events",
          "AUC same rhyme class (18)    0.998", "AUC same initial (22)        0.672", "AUC same tone (5)            0.647",
          "mean 0.500, largest 0.515", "H2: T above the 95th percentile of the shuffles -> FAIL",
          "19 rows are the full-weight row of a rhyme; characters whose rhyme agrees with my reading 376 of 376",
          "row 110: 1.00  row 111: 0.62", "row 105: 1.00  row 106: 0.42", "row 97: 0.60  row 100: 0.48",
          "123 is on for tones 1 and 2, 124 for 1 and 4, 125 for 1 and 3", "tones agree with my reading for 368 of 376",
          "forced rhyme in 0.02 of the pairs (same-rhyme share 0.0803): noticed in 1.000 of 200 repeats",
          "400 poems: 6.2% of the pairs rhyme, 5.8% of shuffled pairs; similarity 0.019, shuffled 0.018, bar 0.025",
          "1,600 fresh poems: 6.6% against 5.9%; without particles 5.7% against 5.4%",
          "17.6% against 4.1%", "expected, +87.", "two particles 177 against 128 (+49)",
          "+0.8% likelier (label shuffles -1.6% to +1.5%) and itself 3.9 times as likely",
          "sound rows 96-127 zeroed 2.423  (+0.039)", "+0.038 on average",
          "together 147,456 (exactly the left-over number)", "-> SETTLED", "5,888,419", "total 57,714",
          "~ 1,690", "我 3,568", "你 2,696", "愛 1,559", "376 Chinese characters: 0.917",
          "length of the tag part 2.0, of the sound part 0.5", "input.word (learned)     0.470", "output.word (learned)    0.475"):
    check(f"printed: {s}", s in out)
check("gradients split 1.0000 of the ties in all five", len(re.findall(r"gradients would split 1\.0000", out)) == 5)
v = {ln[2:42].strip(): ln[42:].split() for ln in out.split("E4. the rhyme tests")[1].split("main test, pairs")[0].splitlines()[2:] if ln.strip()}
pct = {k: float(x[4]) for k, x in v.items()}
check("fresh poems: main test above its bar, without particles not, far-apart lines above",
      pct["primary"] > 95 and pct["V5 particles left out"] < 95 and pct["V6 same poem, three or more lines apart"] > 95)
gain = {k: float(x[5]) for k, x in v.items()}
check("far-apart lines show less than neighbours", 0 < gain["V6 same poem, three or more lines apart"] < gain["primary"])
for s in ("of the 17 agents' Chinese names 11 are among them (聲梨枝衣歌答返月暖盈點)", "next best row holds 5 of the 17",
          "名 (name) itself True", "the report counts 1,689 training passages; ~ occurs 1,690 times",
          "all 128 descriptor rows zeroed +1.012, with her own learned vectors zeroed +0.485",
          "end on 時 絲 詩 時; their value in row 100: 1.00 1.00 1.00 1.00", "rows where I see a clear difference: 83 "):
    check(f"printed: {s}", s in out)
check("row 48 holds the eleven names and 名", all(c in printed["48"][1] for c in "聲梨枝衣歌答返月暖盈點名"))
rep_txt = os.path.join(os.path.dirname(RUN), "20261224-wave2-D13", "raw", "openai-report-fulltext.txt")
if os.path.exists(rep_txt):
    r_ = open(rep_txt, encoding="utf8").read()
    tab = r_[r_.index("4.3 The agents’ many names\nWe use"):r_.index("4.4.1 Building a shared dictionary")]
    check("report: all 17 names stand in its table", all(f"“{c}”" in tab for c in "聲影梨枝衣紙歌答返月暖樂等盈聽玉點"))
    check("report: 1,689 passages", "its 1,689 passages" in r_)
    page = open(os.path.join(os.path.dirname(rep_txt), "sampler-page-noblob.txt"), encoding="utf8").read()
    check("sampler page: 491,520 trainable parameters", "491,520 trainable parameters" in page)
    check("report: the quoted poem ends lines 2, 4, 6, 8 on 時 絲 詩 時",
          [re.search(rf"^Line{k}([\u4e00-\u9fff]{{8}})$", r_, re.M).group(1)[-1] for k in (2, 4, 6, 8)] == list("時絲詩時"))
check("喚 is on the music row, 26", "喚" in printed["26"][1] and "唱" in printed["26"][1])
cut = lambda s: [ln.split("  | ")[0] for ln in s.splitlines()]  # noqa: E731
first = [ln for ln in cut(open(os.path.join(RUN, "output-first-run.txt"), encoding="utf8").read()) if not ln.startswith("runtime")]
check("preregistered output unchanged since the first run", cut(out)[:len(first)] == first)
check("frontmatter", all(s in front for s in ("brief_id: D15", "date: 2026-12-24", "project_id: daughter-eim1", RUN)))

print("----")
print("VERIFY: everything holds" if not bad else f"VERIFY: {bad} FAILURES ABOVE")
sys.exit(bool(bad))
