"""D62 verification. Re-reads everything from disk; hashes with the sha256sum program, not with the code that wrote them. No network.

Prints PASS or FAIL lines and a count. Then plants four errors in copies of the inputs and checks that each is caught.
"""
import gzip
import hashlib
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(HERE))
PROJ = "~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1"
SRC = os.path.join(PROJ, "Sources")
DEST = os.path.join(SRC, "report-recordings")
NOTE = "Report recordings - inventory.md"
WEIGHTS = os.path.expanduser("~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors")
WSHA = "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90"
rd = lambda n: open(os.path.join(HERE, n), encoding="utf-8").read()  # noqa: E731
bad = 0


def check(ok, text):
    global bad
    bad += not ok
    print(("PASS  " if ok else "FAIL  ") + text)


def sha(paths):
    o = subprocess.run(["sha256sum", "--"] + paths, capture_output=True, text=True, check=True).stdout
    return [ln.lstrip("\\").split("  ", 1)[0] for ln in o.splitlines()]


def numbers(t):
    t = re.sub(r"\[\[.*?\]\]|https?://\S+|runs/\S+|\bD\d+\b|\b2026-12-2\d\b|`[^`]*`", " ", t)
    return re.findall(r"\d+(?::\d+(?:\.\d+)?|[\d,]*(?:\.\d+)?)", t)


def stands(x):
    """Is this number in output.txt, not as a part of a longer number?"""
    return re.search(r"(?<![\d.:])" + re.escape(x.rstrip(".,").replace(",", "")) + r"(?!\d)", flat) is not None


fetch, probe, listing = (json.loads(rd(n)) for n in ("fetch.json", "probe.json", "listing.json"))
out = rd("output.txt")
flat = out.replace(",", "")

print("1. the files")
on_disk = sorted(x for x in os.listdir(DEST) if x != NOTE)
check(on_disk == sorted(r["saved_as"] for r in fetch) and len(on_disk) == 13, f"{len(on_disk)} recordings in the folder, the names of fetch.json, nothing else but the note")
again = dict(zip(on_disk, sha([os.path.join(DEST, x) for x in on_disk])))
tsv = {ln.split("\t")[1]: ln.split("\t") for ln in rd("hashes.tsv").splitlines()[1:]}
for r in fetch:
    n, h = r["saved_as"], r["tries"][-1]
    size = os.path.getsize(os.path.join(DEST, n))
    check(again[n] == r["sha256"] == tsv[n][3] and size == int(h["headers"]["content-length"]) == int(tsv[n][2]) and h["status"] == "200" and h["effective_url"] == r["url"],
          f"{n}: {size} bytes, sha256 {again[n]}, as at download, as in hashes.tsv, size as the server said")
    check(again[n] in out and str(size) in out, f"{n}: hash and size stand in output.txt")
tags = []
for r in fetch:
    b, e = open(os.path.join(DEST, r["saved_as"]), "rb").read(), r["tries"][-1]["headers"]["etag"].strip('"')
    p = [hashlib.md5(b[i:i + 5242880]).digest() for i in range(0, len(b), 5242880)]
    tags.append((hashlib.md5(b).hexdigest() if "-" not in e else f"{hashlib.md5(b''.join(p)).hexdigest()}-{len(p)}") == e)
check(all(tags), f"the server's own checksums agree for {sum(tags)} of 13")
dur = [float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", os.path.join(DEST, f["name"])], capture_output=True, text=True).stdout) for f in probe["files"]]
check(all(abs(a - f["duration_ffprobe"]) < 1e-6 and abs(a - f["duration_decoded"]) < 0.01 for a, f in zip(dur, probe["files"])), "lengths read again, equal to the decoded lengths")
check(len({f["sha256"] for f in probe["files"]}) == 11 and len({f["sound_sha256"] for f in probe["files"]}) == 10, "11 different files, 10 different sounds")

print("2. the list")
live = gzip.open(os.path.join(HERE, "live-page.html.gz")).read().decode()
saved = open(os.path.join(SRC, "openai", "openai-retrospective.html"), encoding="utf-8").read()
find = lambda s: {("https:" + u if u.startswith("//") else u) for u in re.findall(r"(?:https?:)?//assets\.ctfassets\.net/[^\s\"'<>\\]+", s)}  # noqa: E731
check(find(live) == find(saved) == {r["url"] for r in fetch} == {r["url"] for r in listing}, f"every address on assets.ctfassets.net in either page is on the list and was fetched ({len(find(live))})")
check("vimeo.com/video/1257632199" in live and "vimeo.com/video/1257632199" in saved and "Singing Lear" in out, "the film Singing Lear is in both pages and named in output.txt")

print("3. the text")
quoted = {"index_line.txt": rd("index_line.txt"), NOTE: open(os.path.join(DEST, NOTE), encoding="utf-8").read()}
for name, t in quoted.items():
    nums = numbers(t.split("## Files")[0] if name == NOTE else t)
    miss = sorted({x for x in nums if not stands(x)})
    check(not miss, f"{name}: {len(nums)} numbers, {len(set(nums))} different, not in output.txt: {miss or 'none'}")
check(len(rd("index_line.txt").strip().splitlines()) == 1 and rd("index_line.txt").startswith("- 2026-12-25 [["), "the index line is one line in the lane's form")
plain = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", live).replace("\\n", " ").replace("**", ""))
for q in re.findall(r"“([^”]+)”", quoted[NOTE].split("## Good to know")[0]):
    if q in ("would open for me", "the garden opens for me", "my red umbrella"):  # glosses, not quotes
        continue
    parts = [x.strip() for x in q.split(" / ")]
    check(all(x in plain or x.replace("’", "'") in plain for x in parts), f"quote in the note stands in the page: “{q[:70]}”")
want = "or one one or two you will say it one and one and one more one and one make more than two love love you my love my love"
got = [" ".join(s["text"].strip().lower().strip(".") for s in json.loads(rd(f"transcripts/one-or-two.{x}.00.json"))["transcription"]) for x in ("auto", "en", "zh")]
check(all(g == want for g in got) and all(x in plain for x in ("or one one or two you will say it", "one and one and one more one and one make more than two", "love love you my love my love")),
      "One or two: three decodes equal the printed lyrics")
check("no failed download" in out and "FAILED" not in rd("transcribe.log") and out.rstrip().endswith("END OF OUTPUT"), "no failure in the logs, output.txt is complete")

print("4. the rules")
reg, now = rd("PREREG-as-registered.md"), rd("PREREG.md")
cut = "## Deviations"
check(now.split(cut)[0] == reg.split(cut)[0], "PREREG.md: everything above Deviations is unchanged since registration")
check(os.path.getmtime(os.path.join(HERE, "PREREG-as-registered.md")) < min(os.path.getmtime(os.path.join(HERE, "live-headers.txt")), os.path.getmtime(os.path.join(HERE, "fetch.json"))),
      "registered before the first download")
before = dict(reversed(ln.split("  ", 1)) for ln in rd("sources-before.sha256").splitlines())
names = sorted(before)
gone = [n for n in names if not os.path.exists(os.path.join(SRC, n))]
after = dict(zip([n for n in names if n not in gone], sha([os.path.join(SRC, n) for n in names if n not in gone])))
changed = [n for n in after if after[n] != before[n]]
new = [os.path.relpath(os.path.join(d, f), SRC) for d, _, fs in os.walk(SRC) for f in fs if "./" + os.path.relpath(os.path.join(d, f), SRC) not in before]
outside = [n for n in new if not n.startswith("report-recordings/")]
check(not gone and not changed and not outside, f"Sources: all {len(names)} earlier files unchanged, {len(new)} new ones, all in report-recordings/" + (f"; gone {gone}, changed {changed}, elsewhere {outside}" if gone or changed or outside else ""))
mine = []
for ln in rd("lane-files-before.sha256").splitlines():
    h, n = ln.split("  ")
    mine.append((n, sha([os.path.join(LANE, n)])[0] == h))
print("INFO  STATE.md and queue.md since the start of this run:", {n: "unchanged" if v else "changed by someone else" for n, v in mine})
pb = dict(reversed(ln.split("  ", 1)) for ln in rd("project-notes-before.sha256").splitlines())
pc = [n for n in pb if not os.path.exists(os.path.join(PROJ, n)) or sha([os.path.join(PROJ, n)])[0] != pb[n]]
pn = [os.path.relpath(os.path.join(d, f), PROJ) for d, _, fs in os.walk(PROJ) for f in fs if not d.startswith(SRC) and "./" + os.path.relpath(os.path.join(d, f), PROJ) not in pb]
print(f"INFO  other project notes since the start: changed {pc or 'none'}, new {pn or 'none'} (this run writes none of them)")
check(sha([WEIGHTS])[0] == WSHA, f"weights sha256 {WSHA}")
check(sha([os.path.join(HERE, "poem.txt")]) == sha([os.path.join(LANE, "runs", "20261225-wave7-D52", "poem.txt")]), "poem.txt is seed 20261225, the same text as D52's")
pl = [ln.split("\t") for ln in rd("provenance_lines.tsv").splitlines()]
check(len(pl) == 14 and all(sha([os.path.join(SRC, x[0])])[0] == x[2] and os.path.getsize(os.path.join(SRC, x[0])) == int(x[1]) and len(x) == 7 for x in pl), "14 lines for PROVENANCE.tsv, hashes and sizes as on disk")
t = subprocess.run(["sha256sum", "-c", "--quiet", os.path.join(HERE, "sha256sums_lines.txt")], cwd=SRC, capture_output=True, text=True)
check(t.returncode == 0 and len(rd("sha256sums_lines.txt").splitlines()) == 13, "13 lines for SHA256SUMS.txt pass sha256sum -c in Sources/")

print("5. planted errors")
b = bytearray(open(os.path.join(DEST, "voice-19-seconds.mp3"), "rb").read())
b[1000] ^= 1
print(("PASS  " if hashlib.sha256(b).hexdigest() != again["voice-19-seconds.mp3"] else "FAIL  ") + "one flipped bit in Voice changes the hash")
fake = rd("index_line.txt").replace("22.19", "22.91")
print(("PASS  " if any(not stands(x) for x in numbers(fake)) else "FAIL  ") + "22.91 for 22.19 in the index line is caught")
print(("PASS  " if find(live + ' "//assets.ctfassets.net/x/y/z/new.mp3" ') != {r["url"] for r in fetch} else "FAIL  ") + "a fourteenth recording in the page would be caught")
print(("PASS  " if (reg + " ").replace("85%", "95%").split(cut)[0] != now.split(cut)[0] else "FAIL  ") + "a changed guess in the prereg would be caught")
print("VERIFY:", "all checks hold" if not bad else f"{bad} FAILED")
sys.exit(bool(bad))
