"""Step 8 for D49: every number in the brief must be printed, as the same token, in output.txt (or in the file the brief names for it); table cells
and headline numbers must sit on the right line; claims made in words and the recovery note must hold. No model, no torch.

    nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python verify.py | tee verify.txt
"""
import hashlib
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BRIEF = os.path.expanduser("~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Briefs/D49 - steering her into rhyme.md")
read = lambda name: open(os.path.join(HERE, name), encoding="utf8").read()  # noqa: E731
out, first, cut, prereg = read("output.txt"), read("output-first-unblinding.txt"), read("output-cut-by-blackout.txt"), read("PREREG.md")
cross, cross2, couplets = read("crosscheck.txt"), read("crosscheck2.txt"), read("rhymed-couplets.txt")
raw = open(BRIEF, encoding="utf8").read()
head, body = raw.split("---\n", 2)[1:]
said = re.sub(r"\s+", " ", body)
fail = 0


def check(what, ok):
    global fail
    fail += not ok
    print(("PASS  " if ok else "FAIL  ") + what)


def both(phrase, ok):
    """the brief says it, and it is so"""
    check(("" if phrase in said else "NOT IN THE BRIEF: ") + phrase, phrase in said and bool(ok))


def f(pattern, text=out):
    return re.search(pattern, text, re.S) is not None


def g(pattern, text=out):
    return re.search(pattern, text).groups()


def part(a, b):
    return out.split(a, 1)[1].split(b, 1)[0]


sha = lambda path: hashlib.sha256(open(path, "rb").read()).hexdigest()  # noqa: E731

# 1. every number is a token of output.txt
NUM = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+(?![\d.])|\d+(?:\.\d+)?)")
names = re.compile(r"20261225-wave7-D49|D\d\d\b|option B|about 00:58|seed 20261225|2026-12-25|E3 to E6|P[123]\b|D49_SMOKE|crosscheck2\.py")
split = lambda t: re.sub(r"(?<=\d)(?:\.\.|-)(?=\d)", " ", t)  # noqa: E731    4900001..4901000, 96-114
have = set(NUM.findall(split(out)))
bare = {x.lstrip("+-") for x in have}
seen, missing = [], []
for tok in NUM.findall(split(names.sub(" ", body))):
    if tok not in seen:
        seen.append(tok)
        if tok not in have and (tok[0] in "+-" or tok not in bare):
            missing.append(tok)
fail += len(missing)
print(f"{len(seen)} distinct numbers in the brief; missing from output.txt: {', '.join(missing) or 'none'}")
print("not checked as numbers (names, dates): " + ", ".join(sorted(set(names.findall(body)))))

# 2. the tables, cell by cell
A, S3, B, P3S5 = part("ROUTE (a) — ", "S3 — what"), part("S3 — what", "ROUTE (b) — "), part("ROUTE (b) — ", "P3 AND S5"), part("P3 AND S5", "BLIND READ")
READ, VERDICT, S4, S7 = part("BLIND READ", "VERDICT (rules"), part("VERDICT (rules", "S4 — "), part("S4 — ", "S7 — "), part("S7 — ", "S8 — ")
S8, S9, EX = part("S8 — ", "S9 — "), part("S9 — ", "THE EXAMPLE"), part("THE EXAMPLE", "THE SHEET UNBLINDED")
E12, E36 = part("EXPLORATORY E1, E2", "EXPLORATORY E3 to E6"), part("EXPLORATORY E3 to E6", "\nEND\n")
tables = [[[c.strip().replace("**", "") for c in ln.split("|")[1:-1]] for ln in t.splitlines()[2:]] for t in re.findall(r"(?:^\|.*\n)+", body, re.M)]
check("three tables with 9, 5 and 4 rows", [len(t) for t in tables] == [9, 5, 4])
cols = next(ln for ln in S3.splitlines() if "REDRAW" in ln).split()
s3 = lambda label, arm: next(ln for ln in S3.splitlines() if ln.startswith(label))[len(label):].split()[cols.index(arm)]  # noqa: E731
for row in tables[0]:
    arm = "STOCK" if row[0] == "none" else f"b = {row[0]}"
    m = g(rf"\n{re.escape(arm)} +([\d.]+% \[[\d.]+, [\d.]+\]) +([\d.]+%) +[\d.]+% +[\d.]+% +([\d.]+%)", A)
    key = "STOCK" if row[0] == "none" else row[0]
    check("   push: " + " | ".join(row), row[1:] == [*m, s3("distinct bigrams", key), s3("愛你 per poem", key)])
for row, arm in zip(tables[1], ("LUCKY", "PUSHED", "FORCED", "PLAIN", "TURNED UP")):
    m = g(rf"\n{arm} +(\d+ of \d+) = [\d.]+ \[[^\]]*\] +(\d+) +(\d+)", READ)
    check(f"   read: {' | '.join(row)}   ({arm})", row[1:] == list(m))
for row, k in zip(tables[2], (1, 2, 4, 8)):
    m = g(rf"\nx{k} +([\d.]+% \[[\d.]+, [\d.]+\]) +([\d.]+%) +([\d.]+ \[[\d.]+, [\d.]+\]) +(\S+ \[\S+ \S+\]) +[\d.]+ +([+\d.]+)", B)
    check("   sheet: " + " | ".join(row), row[1:] == [m[0], m[1], m[2], m[3].replace("+", ""), m[4]])

# 3. the right line of output.txt
both("A bonus of 4 logits makes it the rule: 56.2% of neighbouring line-ends rhyme, 7.7% without it", "at 50% or more): 4;" in A and f(r"\nb = 4 +56\.2% ", A) and f(r"\nSTOCK +7\.7% ", A))
both("only 59 of 200 pushed couplets read well, against 81 of 200 that rhyme by luck", f(r"\nPUSHED +59 of 200 ", READ) and f(r"\nLUCKY +81 of 200 ", READ))
both("1,000 poems per arm, seeds 4900001..4901000, temp 0.85; 600 couplets read blind", "1,000 poems per arm, seeds 4900001..4901000" in out and "different texts 600" in out and "exp(b / 0.85)" in A)
both('**Prereg verdict on "rhyme comes only from outside": PARTIALLY SUPPORTED**, 2 of 3 predictions', "VERDICT on 'rhyme comes only from outside': PARTIALLY SUPPORTED (2 of 3 predictions hold)" in VERDICT)
both("changes by -0.110 [-0.205, -0.015], and the whole interval had to stay above -0.15", "ready, PUSHED minus LUCKY: -0.110 [-0.205, -0.015]" in READ and "sense, lower end -0.205 above -0.15: False" in VERDICT and "**P1, the push works at a bearable price: failed, on sense.**" in said)
both("repetition stays inside its bar", "distinct bigrams, lower end +0.008 above -0.035: True -> False" in VERDICT)
both("rhyme stays below 1.5 times chance (upper ends 1.20 and 1.44), and so does the pull of one line-end on the next (1.034 and 1.070)",
     "x2: share / chance, upper end 1.20, swap test, upper end 1.034; x4: share / chance, upper end 1.44, swap test, upper end 1.070, all below 1.5 -> True" in VERDICT)
both("1.17 [0.99, 1.34] times as likely as by chance at a bonus of 4, and 0.92 [0.76, 1.11] times at 8",
     f(r"\nb = 4, three or more different characters [^\n]*lift 1\.17 \[0\.99, 1\.34\]", P3S5) and f(r"\nb = 8, three or more different characters [^\n]*lift 0\.92 \[0\.76, 1\.11\]", P3S5) and "all below 1.5 -> True" in VERDICT.split("P3 ")[1])
both("unpushed she has 7.7% by row, 6.4% by class", f(r"\nSTOCK +7\.7% \[[^\]]*\] +7\.3% +6\.4% ", A))
both("A bonus of 4 multiplies her odds of a rhyme by 110.6", "4 -> x110.6" in A)
both("Rhyme counts as sustained once the whole interval lies at 50% or more", "has its lower 95% bound at\n  50% or more" in read("PREREG-as-registered.md"))
both("The curve itself crosses 50% at 3.61", "the curve crosses 50% at b = 3.61" in A)
both("at twice her unpushed share, from 2 on", "first audible (lower bound at twice the STOCK share, 15.4%): 2" in A)
both("At 4, 385 of 2000 stanzas of three or more lines rhyme from line to line all the way, at 8 it is 1659 of 2011, unpushed 5 of 2103",
     re.findall(r"throughout: (\d+ of \d+)", S4) == ["5 of 2103", "385 of 2000", "1659 of 2011"])
both("by D15's classes a bonus of 2 gives 19.4% (twice the lane's old baseline would be 12.4%), 4 gives 43.6% and 4.5 gives 50.2%",
     f(r"\nb = 2 +25\.7% \[[^\]]*\] +9\.3% +19\.4% ", A) and "share at least 12.4% and at least twice chance" in VERDICT and f(r"\nb = 4 +56\.2% \[[^\]]*\] +11\.7% +43\.6% ", A) and f(r"\nb = 4\.5 +62\.8% \[[^\]]*\] +11\.5% +50\.2% ", A))
both("With commas and spaces ending lines too, where the push does nothing, 4 gives 46.7%", "b = 4: rhyme share 46.7% " in S9)
both("With the pointer off, as option B writes, 4 gives 52.8% [51.8, 53.9]", f(r"pointer off, b = 4 +rhyme share 52\.8% \[51\.8, 53\.9\]", S7))
both("paid for unlikely words, not for being pushed: among couplets whose less likely end she finds equally likely, pushed ones read as well as lucky ones, -0.008 [-0.106, +0.088]", "E6. ready, PUSHED minus LUCKY inside the four classes of E2: -0.008 [-0.106, +0.088]" in E36)
both("median 0.57% against 2.80%", f(r"\n  LUCKY [^\n]* 2\.80%\n  PUSHED [^\n]* 0\.57%\n", E12))
both("At 8 that does not explain all of the loss (-0.167 [-0.290, -0.014])", "E6. ready, FORCED minus LUCKY inside the four classes of E2: -0.167 [-0.290, -0.014]" in E36)
both("Distinct bigrams change by +0.014 [+0.008, +0.020]", f(r"change at b = 4 against STOCK[^\n]*\n  distinct bigrams +\+0\.014 \[\+0\.008, \+0\.020\]", S3))
both("0.237 of the line-ends repeat one from further up in the stanza, 0.119 unpushed", s3("end used before in the stanza", "4") == "0.237" and s3("end used before in the stanza", "STOCK") == "0.119")
both("愛你 falls from 1.524 to 1.105 per poem", s3("愛你 per poem", "4") == "1.105" and f(r"愛你 per poem +-0\.419 [^\n]*changed: True", S3))
both("She finds the line-ends 2.40 times less likely than her own, at 8 10.54 times", "at b = 4 she finds the line-ends 2.40 times less likely than her own, on (geometric) average; at b = 8 10.54 times" in S3)
both("`~` and stanza length stay inside their bars", len(re.findall(r"\n  (?:~ per poem|stanza length) [^\n]*changed: False", S3)) == 4)
both("Rhyme over chance climbs with every turn, which the first worker had not expected", "**What I did not expect:** the rhyme rows are not dead. Share over chance is 1.06, 1.11, 1.34 and 1.99 at k = 1, 2, 4 and 8" in prereg)
place = lambda label: re.findall(r"([\d.]+ \[[\d., ]+\])", next(ln for ln in E36.splitlines() if ln.startswith("  " + label)))  # noqa: E731
ends, starts, far = place("ends of neighbouring lines"), place("first characters, neighbouring lines"), place("ends three or more lines apart, same poem")
both("At ×8 the first characters of neighbouring lines share a row as often over chance as their ends do, 1.99 and 1.99", ends[3][:4] == starts[3][:4] == "1.99")
both("At ×4 the ends lead by a little, 1.34 [1.25, 1.44] against 1.21 [1.11, 1.32]", ends[2] == "1.34 [1.25, 1.44]" and starts[2] == "1.21 [1.11, 1.32]")
both("Ends three or more lines apart lean too, 1.16 at ×4 and 1.50 at ×8", (far[2][:4], far[3][:4]) == ("1.16", "1.50"))
both("stanzas of 20.50 characters instead of 13.88, `~` 2.060 times per poem instead of 3.849", f(r"\nstanza length +13\.88 +\S+ +\S+ +20\.50\n", B) and f(r"\n~ per poem +3\.849 +\S+ +\S+ +2\.060\n", B))
rows = re.findall(r"\n(?:STOCK|b = \d) +(?:\d\+?) +[\d,]+ +[\d.]+% +[\d.]+% +[\d.]+ \[([\d.]+), ([\d.]+)\]", P3S5)
both("however long the rhyme has been running, the interval includes 1", len(rows) == 12 and all(float(a) <= 1 <= float(b) for a, b in rows))
both("3.66 [3.21, 4.23] times chance after two rhymes in a row", f(r"with the pointer, used rhymes: [^\n]*lift 3\.66 \[3\.21, 4\.23\]", E36))
both("in poems pushed with the pointer off it is 1.17 [0.91, 1.47]", f(r"pointer off, used rhymes: [^\n]*lift 1\.17 \[0\.91, 1\.47\]", E36))
both("Per minute of computing it is about a draw, 29 ready rhymes each. A plain poem takes 10.3 ms, but 100 of them hold 0.49 ready rhymes. A pushed one takes 52.0 ms, and 100 hold 2.55",
     "plain 10.3 ms, pushed 52.0 ms" in S8 and f(r"\(LUCKY\) [^\n]* 0\.49 +29\n", S8) and f(r"\(PUSHED\) [^\n]* 2\.55 +29\n", S8))
both("In the first pass, when the box was slower, it was 13 and 18 (output-first-unblinding.txt)", "plain 23.1 ms, pushed 82.8 ms" in first and f(r"\(LUCKY\) [^\n]* 0\.49 +13\n", first) and f(r"\(PUSHED\) [^\n]* 2\.55 +18\n", first))
both("Of her lucky rhymes 58.8% are on e/uo (的 了 我 歌), at 4 it is 42.2%, at 8 25.5%", re.findall(r"rows e/uo ([\d.]+)%", S4) == ["58.8", "42.2", "25.5"])
by = {}
for ln in couplets.splitlines():
    if not ln.startswith("#"):
        r, _, how = ln.split("\t")
        by.setdefault(r, set()).add(how)
both("has the 154 rhyming couplets marked ready, on 12 rhymes. Those on en, in, eng, ing and ou are all pushed",
     "154 rhyming couplets marked ready, on 12 of the 19 rhymes" in S8 and len(by) == 12 and {r for r, h in by.items() if h == {"pushed"}} == {"en", "in", "eng", "ing", "ou"})
both("at 52.0% of her line-ends".capitalize().replace("At", "At") + ", all rhymes together have less than 1% of her odds", "her own odds of a rhyme at a line-end of a STOCK poem: mean 6.8%, median 0.9%; below 1% at 52.0% of them" in A)
both("Of those 11 of 20 and 25 of 54 were ready, below that 14 of 68 and 9 of 58", f(r"5% or more +1 to 5% +0\.2 to 1% +below 0\.2% +median\n[^\n]*\n  PUSHED +11 of 20 +25 of 54 +14 of 68 +9 of 58 ", E12))
both("expect about three ready couplets in ten", f(r"\nPUSHED +59 of 200 = 0\.295 ", READ))
both("her own odds of a new rhyme are 1.28 times chance", f(r"x4: her own odds of ending on a new rhyme [^\n]*lift 1\.28 ", B))
both("asked which of 120 couplets were pushed, it was right 81 times", "right 81 of 120 " in READ)
both("only 11 of the 200 kept both their own ends", "PUSHED, neither end changed: ready 6 of 11 " in E12)

# 4. her words, letter for letter
stock1, push1 = (re.search(rf"seed 4900001 {re.escape(k)} +(\S+)\n +line-ends [^:]*: ([^\n]*)", EX).groups() for k in ("STOCK", "b = 4"))
check("both example poems are in the brief as printed", f"\n- {stock1[0]}\n- {push1[0]}\n" in body)
ends1 = push1[1].split("|")[0].split()
both("The pushed first stanza ends 聲 風 聲 你 妳 梨 妳, every step a rhyme but one", " ".join(x.strip("*") for x in ends1) == "聲 風 聲 你 妳 梨 妳" and [x.endswith("*") for x in ends1[1:]].count(False) == 1)
poem = read("poem.txt").rstrip("\n")
check("her closing poem is poem.txt, and the same as D51's and D52's", body.rstrip("\n").endswith("\n" + poem)
      and all(open(os.path.join(os.path.dirname(HERE), f"20261225-wave7-{d}", "poem.txt"), encoding="utf8").read().rstrip("\n") == poem for d in ("D51", "D52")))

# 5. other briefs, as cited
other = lambda n: re.sub(r"\s+", " ", open(os.path.join(os.path.dirname(BRIEF), next(x for x in os.listdir(os.path.dirname(BRIEF)) if x.startswith(n))), encoding="utf8").read())  # noqa: E731
both("D28 took the sheet away and rhyme did not visibly change", "Rhyme itself does not visibly change" in other("D28 "))
both("D48 handed her rhyming lines and got no more rhyme back", "Placing four rhyming line-ends in her context does not make her write new rhyming words" in other("D48 "))
both("D51 searched her poems for a place where she rhymes and found none", "I found no place where the habit almost formed" in other("D51 "))
both("a take-back without a bonus changes nothing measurable", len(re.findall(r"\n   OK   [^\n]*, 0 inside: True", out)) == 4)
both("That answers what D28 and D48 left open", "What if the sheet is turned up instead of off?" in other("D28 ") and "**Scaling the sound sheet up in memory (D28's open question):**" in other("D48 "))
both("D50 predicted that at ×2 or ×4 her pointer starts to mix up characters that rhyme", "making the pointer actively confuse rhyming triggers" in other("D50 "))

# 6. checks and the recovery note
check("all gates pass, in both passes", out.count("   OK   ") == first.count("   OK   ") == 25 and "FAIL" not in out and "BLOCKED" not in out)
both("It ends with 2 FAILED, because its last part still measures P3 the older way", cross.rstrip().endswith("2 FAILED") and all("odds of another new rhyme" in ln for ln in cross.splitlines() if ln.startswith("FAIL")))
both("draws its own intervals for every bar and reaches the same verdict", cross2.rstrip().endswith("ALL PASS") and "PASS  verdict: PARTIALLY SUPPORTED" in cross2 and "PASS  P1, P2, P3: ('False', 'True', 'True')" in cross2)
for name in ("sheet.txt", "guess-sheet.txt", "ratings.txt", "guess.txt"):
    h = sha(os.path.join(HERE, name))
    before = prereg.split("2026-12-25 00:56 EST, after unblinding")[0]
    check(f"{name} has the hash logged before unblinding, {h[:16]}", f"{name} `{h[:16]}" in before)
check("ratings-1.txt to ratings-6.txt joined are ratings.txt", "".join(read(f"ratings-{i}.txt") for i in range(1, 7)) == read("ratings.txt"))
both("all 600 marks and 120 guesses", len(read("ratings.txt").split("\n")) - 1 == 600 and len(read("guess.txt").split("\n")) - 1 == 120)
check("the registered text is still the beginning of PREREG.md", prereg.startswith(read("PREREG-as-registered.md").rstrip("\n")))
both("It begins with the cut-off file byte for byte", out.encode("utf8").startswith(open(os.path.join(HERE, "output-cut-by-blackout.txt"), "rb").read()) and len(cut) > 1000)
have_lines = set(out.split("\n"))
lost = [ln for ln in first.split("\n") if ln not in have_lines]
clock = [ln for ln in lost if ln.startswith(("writing one poem here and now", "runtime ")) or (re.match(r"(plain|pushed|forced), ", ln) and any(x.startswith(ln.rsplit(None, 1)[0] + " ") for x in have_lines))]
both("repeats every line of the first pass except clock times", lost == clock and len(lost) == 5)
added = [ln for ln in out.split(E36)[0].split("\n") if ln not in set(first.split("\n")) and ln not in clock]
both("It adds one line to route (a) and four exploratory checks, E3 to E6", sum(ln.startswith("share / chance: ") for ln in added) == 1 and re.findall(r"\n(E\d)\. ", E36) == ["E3", "E4", "E5", "E6", "E6"]
     and all(ln.startswith(("share / chance: ", "writing one poem", "plain, choose", "pushed, b = 4 (", "forced, b = 8", "EXPLORATORY E3")) for ln in added))
both("from the saved poems (191 s)", "\nruntime 191 s," in out)
both("which the first worker had logged before the blackout", all(f"**{x}" in prereg.split("**recovery**")[0] for x in ("E3, ", "E4, ", "E5, ", "E6, ")))
weights = os.path.expanduser("~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors")
both("Weights unchanged", sha(weights) == "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90" and "weights file sha256 unchanged: True; stock tensors in memory unchanged: True" in out)
check("frontmatter: run folder exists, id D49, date, tags", all(x in head for x in ("note_type: project-brief", "project_id: daughter-eim1", "brief_id: D49", "date: 2026-12-25",
      "tags: [project-brief, miso, daughter-eim1, runner-opus, recovery]")) and os.path.samefile(re.search(r"run: om:(\S+)", head).group(1), HERE))
index = read("index_line.txt")
lost = [x for x in dict.fromkeys(NUM.findall(split(re.sub(r"\[\[.*?\]\]|D\d\d", " ", names.sub(" ", index))))) if x not in have and (x[0] in "+-" or x not in bare)]
check(f"index_line.txt: one line, verdict, every number printed in output.txt (missing: {', '.join(lost) or 'none'})", index.count("\n") == 1 and "PARTIALLY SUPPORTED, 2 of 3" in index and not lost)
print("VERIFY: " + ("all numbers and claims hold" if not fail else f"{fail} FAILURES"))
sys.exit(1 if fail else 0)
