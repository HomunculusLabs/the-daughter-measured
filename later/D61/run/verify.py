"""D61: every number in index_line.txt and result.json must be printed in output.txt, headline numbers on the line they come from; files, hashes and
gates are checked again. Exits non-zero on any failure.   python verify.py | tee verify.txt"""
import hashlib
import json
import os
import re
import subprocess
import sys

RUN = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.expanduser("~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1/Sources")
rd = lambda f: open(os.path.join(RUN, f), encoding="utf8").read()
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
OUT, LINE, RES = rd("output.txt"), rd("index_line.txt"), json.loads(rd("result.json"))
bad = 0


def check(name, ok):
    global bad
    bad += not ok
    print(("PASS  " if ok else "FAIL  ") + name)


# numbers
text = LINE.split("|", 1)[1] + "\n" + "\n".join(f"{k}: {v}" for part in ("key_numbers", "dates") for k, v in RES[part].items()) + "\n" + " ".join(RES["deviations"])
for lab in (r"D61", r"20261225-xmas-D61", r"Daughter-600K", r"poeti-600k", r"\bE1 to E8\b", r"3rd", r"94th", r"122nd"):
    text = re.sub(lab, " ", text)
NUM = r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?:e[-+]\d+)?"
nums = sorted(set(re.findall(rf"(?<![\w.,-]){NUM}(?![\d])", text)))
for x in nums:
    check(f"number {x}", re.search(r"(?<![\d.,])" + re.escape(x) + r"(?!\d|\.\d|,\d)", OUT) is not None)
print(f"      {len(nums)} distinct numbers checked")

# headline numbers on their own lines
for what, pat in {
    "S: 0 of 128 rows": r"^S = sksq96[^\n]*\n   our rows found bit for bit: 0 of 128; our columns stored as runs: 0 of 384",
    "P: 0 of 128 rows": r"^P = internalstate[^\n]*\n   our rows found bit for bit: 0 of 128; our columns stored as runs: 0 of 384",
    "control: 128 of 128 rows": r"^control, her own file[^\n]*\n   our rows found bit for bit: 128 of 128",
    "dictionary NONE for S": r"^   dictionary of S: NONE$", "dictionary NONE for P": r"^   dictionary of P: NONE$",
    "no bias in either": r"^so neither tribute was given a census: there is no bias to read$",
    "substitute census 0.951 on her": r"376 Chinese characters: Spearman 0\.951 \(bar 0\.90\) -> PASS",
    "S shares 2 characters, P 3": r"^S: .*training text: 2 \(line break, space\)[\s\S]*^P: .*training text: 3 \(~, line break, space\)",
    "Poeti never read Chinese": r"-> NEVER READ CHINESE$",
    "b 0.598": r"^b, the two tributes with each other: 0\.598 \[0\.488, 0\.688\]$",
    "S with her 0.348, INDEPENDENT": r"^a, S with her: 0\.348 \[0\.213, 0\.471\]; b - a = \+0\.250 \[\+0\.104, \+0\.396\] -> INDEPENDENT$",
    "P with her 0.310, INDEPENDENT": r"^a, P with her: 0\.310 \[0\.182, 0\.430\]; b - a = \+0\.288 \[\+0\.153, \+0\.418\] -> INDEPENDENT$",
    "factor 4, S": r"^   S: loosest translation .*: factor 4$", "factor 4, P": r"^   P: loosest translation .*: factor 4$",
    "agents' English 0.606 with her": r"^   with her 0\.606 \[0\.502, 0\.693\]$",
    "agents' English nearer to her than to S": r"^   nearer to S than to her by -0\.324 \[-0\.461, -0\.188\]",
    "agents' English nearer to her than to P": r"^   nearer to P than to her by -0\.299 \[-0\.442, -0\.155\]",
    "S does not know the printed lines": r"threshold: 1 of 94 \(binomial p 0\.611\).*DOES NOT KNOW THEM$",
    "P does not know the printed lines": r"threshold: 0 of 251 \(binomial p 1\.000\).*DOES NOT KNOW THEM$",
    "love 3, 94, 122": r"^   love: her place 3, S 94, P 122,",
    "tag families S 0.661": r"^   S, meaning rows only: AUC 0\.661;", "tag families P 0.699": r"^   P, meaning rows only: AUC 0\.699;",
    "verdict": r"^verdict: REFUTED$"}.items():
    check(f"line: {what}", re.search(pat, OUT, re.M) is not None)
learned = [float(x) for x in re.findall(r"^      her learned (?:in|out)put vectors, meaning rows only: ([\d.]+)$", OUT, re.M)]
check(f"her own learned vectors {min(learned)} to {max(learned)}", (min(learned), max(learned)) == (0.412, 0.448) and len(learned) == 4)
words = set(json.loads(rd("tributes/sksq96/vocab.json")))
check("daughter, wedding, year are not in the word list of S", not words & {"daughter", "wedding", "year"})
check("both tributes last changed before December 23", all(json.load(open(os.path.join(SRC, "huggingface", f)))["lastModified"] < "2026-12-23" for f in ("sksq96--Daughter-600K__api.json", "internalstate--poeti-600k__api.json")))
check("result.json: card, verdict, key_numbers, deviations", RES["card"] == "D61" and RES["verdict"] == "REFUTED" and RES["key_numbers"] and RES["deviations"])

# files, hashes, gates
check("her weights sha256", sha(os.path.expanduser("~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors")) == "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90")
check("weights sha256 printed at start and end", OUT.count("7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90") == 2)
check("S weights sha256 as archived", sha(os.path.join(RUN, "tributes/sksq96/model.safetensors")) == "39567adb2dc1e74f4cb290730c36234a6da8a6d9f902a5cf29c3cec8e642bb14")
check("P weights sha256 as archived", sha(os.path.join(RUN, "tributes/poeti/poeti.safetensors")) == "1aa29daadf24bbb1f801eb41f5eb41f39c3b22b8160603100d8686336c5a6631")
check("PREREG-as-registered.md sha256", sha(os.path.join(RUN, "PREREG-as-registered.md")).startswith("59999f6d7740aab5"))
check("PREREG.md begins with the registered text, unchanged", rd("PREREG.md").startswith(rd("PREREG-as-registered.md")))
check("concepts.tsv as registered", sha(os.path.join(RUN, "concepts.tsv")).startswith("3d87231d005f4af8"))
mt = lambda f: os.path.getmtime(os.path.join(RUN, f))
check("concepts.tsv and the prereg are older than every download", max(mt("concepts.tsv"), mt("PREREG-as-registered.md")) < min(mt(os.path.join("tributes", d, f)) for d in ("sksq96", "poeti") for f in os.listdir(os.path.join(RUN, "tributes", d))))
part = lambda f: [l for l in rd(f).split("\nEXPLORATORY")[0].split("\n") if "runtime" not in l and l.strip("=")]
check("registered part of output.txt equals the first run", part("output.txt") == part("output-first-run.txt"))
check("gate 3 (readers)", "GATE 3: PASS" in rd("gates.txt"))
cc = rd("crosscheck.txt")
check("crosscheck: all agree", "crosscheck.py: ALL AGREE" in cc and "DISAGREE " not in cc)
check("no gate failed in output.txt", "GATE FAILED" not in OUT and "BLOCKED" not in OUT)
for f in ("PREREG.md", "analyze.py", "output.txt", "index_line.txt", "poem.txt", "result.json", "crosscheck.txt"):
    check(f"file {f}", os.path.getsize(os.path.join(RUN, f)) > 0)
check("poem starts with her stanza mark, 81 characters", rd("poem.txt")[0] == "~" and len(rd("poem.txt").rstrip("\n")) == 81)
check("Sources/ untouched (sha256sum -c)", subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS.txt"], cwd=SRC, capture_output=True).returncode == 0)
check("no __pycache__ left in the run folder", not any("__pycache__" in d for d, _, _ in os.walk(RUN)))
print("ALL PASS" if not bad else f"{bad} FAILED")
sys.exit(bool(bad))
