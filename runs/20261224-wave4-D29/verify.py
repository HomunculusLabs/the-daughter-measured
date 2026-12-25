"""D29: is every number of the brief in output.txt, in the right place? Writes verify.txt.

1. PHRASES: each claim of the brief next to the piece of output.txt it was taken from. Both must be found.
2. every other number in the prose of the brief must occur in output.txt as a number of its own.
3. the label table at the end must be table.md, byte for byte.
"""
import os
import re

RUN = os.path.dirname(os.path.abspath(__file__))
BRIEF = os.path.expanduser("~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Briefs/"
                           "D29 - vgel table crosscheck.md")
brief = open(BRIEF, encoding="utf8").read()
out = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()
table = open(os.path.join(RUN, "table.md"), encoding="utf8").read()
flat = lambda s: re.sub(r"\s+", " ", s)  # noqa: E731
B, O = flat(brief), flat(out)

PHRASES = [
    ("**PARTIALLY SUPPORTED**", "verdict: PARTIALLY SUPPORTED"),
    ("| 96 of 96 rows | 95 |", "the same set of characters in 96 of 96 rows"),
    ("| 86 of 89 (96.6%) | 80% |", "right row on the first choice for 86 of 89 unseen labels (96.6%)"),
    ("| 90 of 96 rows | 80 |", "ours and Lares Lab: AGREE 90, PARTLY 5, DISAGREE 1 of 96"),
    ("| 28 of 32 rows | 30 |", "Lares Lab: AGREE 28, PARTLY 3, DISAGREE 1 of 32"),
    ("| 368 of 376 (97.9%) | 90% |", "ICU's reading for 368 of 376 (97.9%)"),
    ("118 labels agree, 8 agree in part and 2 disagree (83 and 116)", "ours and Lares Lab: AGREE 118 (92.2%), PARTLY 8, DISAGREE 2"),
    ("our 31 tensors", "the same numbers: True"),
    ("The three misses are rows 24, 64 and 83", "miss: row 24"),
    ("10 tag rows were close calls. If every close call went against agreement, 81 of 96",
     "borderline rows 10 (15 18 24 37 41 53 56 61 86 87); AGREE if every one of them went the other way: 81"),
    ("(115, 121, 122). Counted as agreement they would make it 31 of 32, and the verdict SUPPORTED",
     "too narrow (115 121 122) counted as the same reading, C would be 31/32 and the verdict SUPPORTED"),
    ("4 of its 10 characters are about knowing (知 想 道 信)", "also on knowing (22): 4 of 10 (知想道信)"),
    ("1 of its 11 is also on the classical row (85), 3 are on the modern one (84)",
     "of 11 members, on the classical row 85: 1 (之); on the modern row 84: 3 (的在有)"),
    ("8 of 23 are neither (只 甚 都 真 更 不 別 也)", "row 67: only ours 8 (只甚都真更不別也), only theirs 0 (-), of 23"),
    ("43 characters in g k h", "43 with negative weight (g h k)"),
    ("theirs leaves out 54 of 143", "121 143 54 (37.8%) PARTLY"),
    ("theirs leaves out 54 of 105", "122 105 54 (51.4%) PARTLY"),
    ("All 187 characters that start", "closure consonants 187 of 187"),
    ("none of the other 189", "all others 0 of 189"),
    ("The 52 with a puff of air", "with a puff of air 52 of 52"),
    ("with the same weight", "with a puff of air [0.3], closure without [0.3], others [0]"),
    ("40 of the 83 characters on row 115, 82 of 187 on 116, 89 of 143 on 121 and 51 of 105 on 122",
     "row 115 label fits 12 of the 12 shown, 40 of the 83 on the row; row 116 label fits 12 of the 12 shown, 82 of the 187 on the "
     "row; row 121 label fits 12 of the 12 shown, 89 of the 143 on the row; row 122 label fits 12 of the 12 shown, 51 of the 105"),
    ("pick out its 25 characters", "25 of the 25 members"),
    ("\"Frequent\" 0.836", "'frequent': AUC 0.836"),
    ("\"time word\" 0.750", "'time word': AUC 0.750"),
    ("\"opens a line\" 0.710", "'opens a line': AUC 0.710"),
    ("open a line 19.0 points more often", "members open a line +19.0 points more often"),
    ("opens 11 of 62 lines", "members that open lines: 一 11"),
    ("opens 11 of 62 lines", "62 different lines"),
    ("17.6% of lines against 12.9% of other places (p 0.2420)", "(17.6%) against 35 of 271 other characters (12.9%); p 0.2420"),
    ("A small model with all three reaches 0.910 (leave-one-out)", "leave-one-out AUC of a logistic model: count 0.820; opening 0.676; time 0.550; count + opening 0.874; count + time 0.890; opening + time 0.792; count + opening + time 0.910"),
    ("12 of its 20 characters are pronouns or place words", "pronouns (row 5) or place words (row 76): 12 of 20"),
    ("tone 1 is + + +, tone 2 + - -, tone 3 - - +, tone 4 - + -, toneless - - -", "+++ = 1; +-- = 2; --+ = 3; -+- = 4; --- = toneless"),
    ("any two of the four tones differ in exactly two signs", "signs that differ between any two of the four tones: [2]"),
    ("In the 8 characters where ICU has another tone", "another listed reading for 8 of these 8 (100.0%)"),
    ("They report 355 of 362 numbered ICU readings", "Their card says 355 of 362"),
    ("I get 357 of 363", "numbered tone on both sides 357 of 363"),
    ("for 364 of 364", "listed by fcitx5 for 364 of 364 characters"),
    ("Theirs scores 98.3%, the next best 56.5%", "theirs scores 98.3%, best 98.3% (theirs), second best 56.5%"),
    ("髮 識 夕 昔", "4: 髮 (table 4, ICU 4, Taiwan 3) 識 (table 2, ICU 2, Taiwan 4) 夕 (table 1, ICU 1, Taiwan 2/4) 昔 (table 1, ICU 1, Taiwan 2/4)"),
    ("The same 22 characters and the same 11 main names", "on: 22; main names on: ours 11 of 17"),
    ("Ten of the other 11 occur in OpenAI's report", "found 10 of 11; not found: 橋"),
    ("D17 had traced 2 of them, 藍 and 候", "D17 had traced 2 of them, 藍 and 候"),
    ("of the 9 characters it left unexplained, 8 now have a source", "D17 left 9 unexplained (名音星橋花白雨忘來); 8 of these now have a source"),
    ("all 128 have three readings", "rows with a third label: 128 of 128"),
    ("All three agree on 113", "all three agree with each other on 113 of 128 rows"),
    ("93 times out of 93", "93 of 93 unseen labels"),
    ("117 of its labels agree, 7 agree in part and 4 do not (48, 83, 84, 116)", "ours and stdlogits, all 128 rows: AGREE 117, PARTLY 7, DISAGREE 4"),
    ("not unanimous on 48, 84, 93, 95 and 124", "not on 24 48 63 64 67 83 84 89 93 95 115 116 121 122 124"),
    ("我 你 妳 她 們 他 on 84 and 誰 君 汝 吾 on the classical row 85", "on row 84 我你妳她們他; on row 85 誰君汝吾; on both 0"),
    ("87 of its 208 characters", "124 208 0 ( 0.0%) AGREE 87 (41.8%) PARTLY"),
    ("The mean overlap per label is 0.372", "Lares Lab and stdlogits: 0.372"),
    ("Between Lares Lab and us it is 0.390", "ours and Lares Lab: 0.390"),
    ("22 of the 96 tag labels", "same words in 22 rows"),
    ("we differ on 3 of the 98 rows they mark \"high\" and on 7 of the 30 others", "3 of 98 'high' rows (3.1%), 7 of 30 others"),
    ("a tie on row 100 too (只 and 紙), not only on 101, 111, 117 and 118", "[100, 101, 111, 117, 118]"),
    ("two hours after stdlogits", "stdlogits 2026-12-24T04:10:20Z; Lares Lab weights 2026-12-24T05:02:11, table 2026-12-24T06:09:38"),
]
lines, bad = [], 0
for a, b in PHRASES:
    okb, oko = flat(a) in B, flat(b) in O
    bad += not (okb and oko)
    lines.append(f"{'ok ' if okb and oko else 'BAD'}  brief: {a[:88]}  <-  output: {b[:88]}" + ("" if okb else "  [not in brief]") + ("" if oko else "  [not in output]"))

head, _, tail = brief.partition("## The 128 rows, three readings")
prose = head.split("---\n", 2)[2]
prose = re.sub(r"\[\d\]", " ", re.sub(r"https?://\S+", " ", prose))                   # citation marks and links
prose = re.sub(r"20261224-wave4-D29|8b269a07|SHA-256", " ", prose)
nums = sorted(set(re.findall(r"(?<![\w.])\d+(?:[.,]\d+)*%?", prose)), key=lambda x: float(x.strip("%").replace(",", "")))
have = set(re.findall(r"(?<![\w.])\d+(?:[.,]\d+)*%?", out)) | set(re.findall(r"\d+(?:\.\d+)?", out))
lost = [n for n in nums if n not in have and n.rstrip("%") not in have]
lines.append(f"numbers in the prose of the brief: {len(nums)} different; not found in output.txt: {lost if lost else 'none'}")
same = tail.endswith(table)
lines.append(f"the label table is table.md, byte for byte: {same}; rows {table.count(chr(10)) - 2}")
lines.append(f"{len(PHRASES)} phrases checked, {bad} bad -> {'ALL OK' if not bad and not lost and same else 'FIX THE BRIEF'}")
open(os.path.join(RUN, "verify.txt"), "w", encoding="utf8").write("\n".join(lines) + "\n")
print("\n".join(ln for ln in lines if not ln.startswith("ok ")))
