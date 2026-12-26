"""Verify brief D53 against output.txt: every number in the brief must be printed there, and the quoted numbers must stand on the line they
are quoted from. Times and sizes of the recovery note are looked up in PREREG.md and the run folder. Exits non-zero on any failure.
    python3 verify.py | tee verify.txt"""
import os
import re
import sys

RUN = os.path.dirname(os.path.abspath(__file__))
BRIEF = os.path.expanduser("~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Briefs/D53 - what brings the cat.md")
OUT = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()
PRE = open(os.path.join(RUN, "PREREG.md"), encoding="utf8").read()
_, front, body = open(BRIEF, encoding="utf8").read().split("---\n", 2)
flat = " ".join(body.split())
bad = 0


def check(name, ok):
    global bad
    bad += not ok
    print(("PASS  " if ok else "FAIL  ") + name)


main, recovery = body.split("## Recovery note")
t = main
for label in (r"20261225-wave7-D53", r"\bD\d\d\b", r"seeds \d+\.\.\d+", r"\(1\.6,\s+PREREG\.md\)"):
    t = re.sub(label, " ", t)
NUM = r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?:e[-+]\d+)?%?"
tokens = sorted(set(re.findall(rf"(?<![\w.,]){NUM}", t)))
for x in tokens:
    where = PRE if x == "95%" else OUT                       # output.txt prints this bar as 95.00%, PREREG.md as 95%; the brief names PREREG.md for the bars
    check(f"number {x}", re.search(r"(?<![\d.,])" + re.escape(x) + r"(?![\d%]|\.\d|,\d)", where) is not None)
print(f"      {len(tokens)} distinct number tokens checked")
check("seeds 53000001..53290000", "seeds 53000001..53290000" in body and "seeds 53000001..53290000" in OUT)
check("kinship guess 1.6 is in PREREG.md", "kinship 1.6" in PRE)
check("the bars are named as PREREG.md's", "(bars from PREREG.md)" in body)

F, CI = r"([\d.]+%?)", r"([\d.]+) \[([\d.]+), ([\d.]+)\]"
QUOTES = [  # words of the brief with # for the numbers | line of output.txt with a group per number
    ("She wrote # cat poems, one in #.", rf"^G4 first cats written {F},[\s\S]*?^one cat poem in {F} poems"),
    ("(the odds expect one in #)", rf"poems written, one in {F} by her odds"),
    ("- *After.* # pages were each written on three times", rf"^{F} pages from 8000 poems"),
]
for name, g in (("**old age** 白 髮 老 霜 絲 頭", "aging"), ("family 姊 妹 姐 娘 女 親 家", "kinship"), ("years 年 歲 昔 今", "time"),
                ("winter 冬 雪 寒", "winter"), ("wine 酒 滴 醉", "wine")):
    QUOTES.append((f"| {name} | # [#, #] | # [#, #] | # [#, #] |",
                   rf"^before {g} +ratio {CI}[\s\S]*?^same last character, {g} +ratio {CI}[\s\S]*?^after {g} +ratio {CI}"))
QUOTES += [
    ("# of first cats come on a page with an old-age word, # of matched pages have one.", rf"^            pages that end on 的[\s\S]*?^  aging .*\({F} against {F}\)"),
    ("It beats # of random sets with the first set of controls and # with the second.",
     rf"^before aging .*larger than {F} of random[\s\S]*?^same last character, aging .*larger than {F} of random"),
    ("Astra's own 白 髮 老 霜 have #, pairs like 白髮 *white hair* # [#, #].", rf"^variants, same last character: aging, card only {F} .*white-hair pairs {CI}"),
    ("絲 (silk, thread) makes a cat # times as likely as other words of its frequency do, but 老 (old) # and 髮 (hair) # times.",
     rf"^weakest, 2 to 10 places before.*\n  group members: 白 \S+  髮 {F}  老 {F}  霜 \S+  絲 {F} ", (2, 1, 0)),
    ("The whole group comes to # [#, #].", rf"^  2 to 10 places before  aging +{CI}"),
    ("no lean at all (# of first cats, # of matched pages)", rf"^  aging +excess .*right before {F} of first cats, {F} of matched"),
    ("# [#, #], but so do many random sets (it beats #, 95% were needed)", rf"^  right before +aging +{CI}  larger than {F} of random"),
    ("have # old-age characters before them, # expected, all in one poem.", rf"^  aging .*\| {F} / {F}, in 1 of 56"),
    ("After them #, expected #.", rf"^  aging +{F} / {F}, ratio"),
    ("the # cats I could count from earlier runs have # old-age characters after them where # were expected. That is # [#, #]",
     rf"^known cats: {F} in .*\n.*\n  after  aging {F} found, {F} expected, {CI}"),
    ("of samples of 15 pages without any cat # reach 1.5.", rf"samples of 15 cat-free pages, {F} reach an aging ratio of 1.5"),
    ("姊 #, 妹 #, 娘 # with the character before matched.", rf"^single members, same last character: .*姊 {F}  妹 {F}  姐 \S+  娘 {F} "),
    ("explains # of the ups and downs of her odds (variance of the log odds), with the place in the poem #. All five groups together add #.",
     rf"^variance of the log odds of 貓 .*by the last character {F}, by both together {F};.*all five groups {F}$"),
    ("# of first cats stand right after 的, # of matched pages do.", rf"^right after 的 stand {F} of first cats .*; {F} of cat-free"),
    ("A cat is # times as likely there as after anything else", rf"after anything else \S+: {F} times"),
    ("(D52's # was taken before the pointer", rf"after D52's {F} for 的"),
    ("(old age # [#, #]).", rf"^            stricter controls .*\n  aging +{CI}"),
    ("by 的 (#), 無 *no* (#), 有 *there is* (#), 個 *a, one* (#), 滿 *full of* (#) and 在 *in, at* (#), least by 怎 *how* (#).",
     rf"^strongest callers, right before: 的 {F}  無 {F}  有 {F}  個 {F}  滿 {F}  在 {F} .*\nweakest, right before: .*怎 {F}$"),
    ("Another # of first cats open a clause, # of matched pages do.", rf"at the very beginning\) {F} \({F}\)"),
    ("the first ten characters hold # of them, more than any later ten (# of the 56 written ones).",
     rf"^first cats by place in the poem.*71-80\): {F} .*\n  the same for the written ones: {F} "),
    ("The strongest is 十 *ten*, # times, then 煙 *smoke*, #.", rf"^strongest callers, 2 to 10 places before: 十 {F}  煙 {F} "),
    ("Of the # themes on the designers' sheet that hold a word none reaches 1.5. Trees and plants lead with #, sighs (呀 啊) come last with #.",
     rf"^all {F} rows of the sheet with a word in them, before the cat .*highest 33 trees and plants {F};.*lowest 0 punctuation and sighs \(呀 啊\) {F};.*rows at 1.5 or more: 0$"),
    ("# of her chances for the next character go to the sheet's where-words", rf"^  right after 貓 +{F} "),
    ("After her own word it is #, after a rare word #. After another *house and street* word it is #, after another *living being* #.",
     rf"^  right after another house word +{F} .*\n  right after another living being +{F} .*\n  right after her own word +{F} .*\n  right after a rare word +{F} ", (2, 3, 0, 1)),
    ("Over the whole rest of the poem no theme gains more than this one (#).", rf"^all 95 rows of the sheet with a word in them, after the cat .*highest 76 where: in, on, beside, before {F};"),
    ("Read without its tag *house and street*, 貓 gets #. Without *living beings* it gets #.",
     rf"^  right after 貓 without living beings \(row 88\) +{F} .*\n  right after 貓 without house and street \(row 89\) +{F} ", (1, 0)),
    ("The cats she really wrote do it too: # of the #, and # of the # older ones",
     rf"the new cats: a where-word right after {F} of {F}: .*\n.*: a where-word right after {F} of {F}: "),
    ("It comes back in # of the # poems.", rf"^another cat after a written first cat: {F} of {F} poems"),
    ("雪 comes # times after the cat, # times after her own word and # times after a rare word", rf"^  雪 +within 10 +cat +{F}, own +{F}, rare +{F} "),
    ("That lifts winter to # [#, #] in this short window.", rf"^other rulers \(the cat's part\)[\s\S]*?^  winter +{CI}"),
    ("it beats # of random sets, 98.75% were needed.", rf"^  10 characters after  winter .*larger than {F} of random"),
    ("It is # [#, #] times as common after the cat as after a rare word.", rf"^  雪 +within 10 .*cat / rare {CI} "),
    ("old-age words stand at # [#, #]. That short window", rf"^other rulers \(the cat's part\)[\s\S]*?^  aging +{CI}"),
    ("agrees on # of # numbers", rf"^crosscheck\.py .*: {F} of {F} numbers agree"),
    ("I wrote them again and # of # pages are the same.", rf"^twins of the first run, saved before the blackout: 8000 pages, {F} of {F} the same"),
    ("the corpus (# poems)", rf"^corpus: {F} poems"),
]
for item in QUOTES:
    words, pat = item[0], item[1]
    m = re.search(pat, OUT, re.M)
    if not m:
        check(f"line for: {words}", False)
        continue
    g = [m.groups()[i] for i in item[2]] if len(item) > 2 else list(m.groups())
    it = iter(g)
    text = re.sub("#", lambda _: next(it), words)
    check(f"quote: {text}", text in flat and next(it, None) is None)
line_ = re.sub(r"2026-12-25|20261225-wave7-D53|50-59 Action/50 - |\bD53\b", " ", open(os.path.join(RUN, "index_line.txt"), encoding="utf8").read())
nums = sorted(set(re.findall(rf"(?<![\w.,]){NUM}", line_)))
check(f"index line: {nums}", len(nums) > 10 and all(re.search(r"(?<![\d.,])" + re.escape(x) + r"(?![\d%]|\.\d|,\d)", OUT) for x in nums))
check("before the written cats no family word", re.search(r"^  kinship .*\| 0 / \S+, in 0 of 56", OUT, re.M) is not None and "there is not a single one" in flat)
check("every interval of the table ends below 1.5", all(float(x) < 1.5 for x in re.findall(r", ([\d.]+)\] \|", body)))
check("the example poem is hers", "~在貓上。有貓。我來。我想你。" in body and re.search(r"^  53005063  ~在貓上。有貓。我來。我想你。", OUT, re.M) is not None)
check("verdict as printed", "**Preregistered verdict: NO STRUCTURE.**" in body and "PREREGISTERED VERDICT: NO STRUCTURE\n" in OUT
      and "VERDICT WITH THE CHARACTER BEFORE MATCHED: NO STRUCTURE\n" in OUT)
check("all gates OK, both sha256 gates", "FAILED" not in OUT and OUT.count("G1 weights sha256") == 2)
check("recovery: 0 bytes", os.path.getsize(os.path.join(RUN, "output-first-run.txt")) == 0 and "(0 bytes)" in recovery)
check("recovery: 00:58 as in PREREG.md", "about 00:58" in recovery and "about 00:58" in PRE)
extra_numbers = set(re.findall(rf"(?<![\w.,:-]){NUM}(?![:\d-])", re.sub(r"\bD\d\d\b|2026-12-25|00:58", " ", recovery))) - {"0"}
check(f"recovery: other numbers {sorted(extra_numbers)}", all(re.search(r"(?<!\d)" + re.escape(x) + r"(?!\d)", OUT) or x == "20261225" for x in extra_numbers))
for f_ in ("PREREG.md", "PREREG-as-registered.md", "analyze.py", "analyze-as-found.py", "extra.py", "output.txt", "poem.txt", "crosscheck.txt"):
    check(f"file {f_}", os.path.getsize(os.path.join(RUN, f_)) > 0)
for k in ("note_type: project-brief", "project_id: daughter-eim1", "brief_id: D53", "date: 2026-12-25",
          "run: om:~/.hermes/profiles/maple/cron/daughter-lane/runs/20261225-wave7-D53", "tags: [project-brief, miso, daughter-eim1, runner-opus, recovery]"):
    check(f"frontmatter {k}", k in front)
for h in ("# D53 — What brings the cat, what the cat brings", "**Question (preregistered):**", "## Verified", "## What it means", "## Open questions", "## Recovery note (2026-12-25)"):
    check(f"section {h}", h in body)
print("ALL PASS" if not bad else f"{bad} FAILED")
sys.exit(bool(bad))
