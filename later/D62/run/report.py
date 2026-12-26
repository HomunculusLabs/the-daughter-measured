"""D62: puts output.txt together from the stage outputs and adds the summary sections 7 to 9. No network, no model.

output.txt = this header + listing.txt + probe.txt + compare.txt + extra.txt + the sections below. Every number in index_line.txt and in the
inventory note must stand in it (verify.py checks).
"""
import collections
import glob
import gzip
import hashlib
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = "~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1"
DEST = os.path.join(PROJ, "Sources", "report-recordings")
rd = lambda n: open(os.path.join(HERE, n), encoding="utf-8").read()  # noqa: E731
listing, fetch, probe = (json.loads(rd(n)) for n in ("listing.json", "fetch.json", "probe.json"))
files = {f["n"]: f for f in probe["files"]}
out = []
say = out.append


def etag_ok(f):
    """Amazon's ETag is the MD5 of the file, or for uploads in parts the MD5 of the MD5s of 5 MiB parts, with -<parts>."""
    b, e = open(os.path.join(DEST, f["name"]), "rb").read(), f["etag"].strip('"')
    if "-" not in e:
        return hashlib.md5(b).hexdigest() == e
    parts = [hashlib.md5(b[i:i + 5 * 2**20]).digest() for i in range(0, len(b), 5 * 2**20)]
    return f"{hashlib.md5(b''.join(parts)).hexdigest()}-{len(parts)}" == e


say("D62: THE REPORT'S RECORDINGS")
say("run 20261225-xmas-D62, om, CPU, nice 15. Prereg PREREG-as-registered.md, sha256 " + hashlib.sha256(rd("PREREG-as-registered.md").encode()).hexdigest())
say("network use: the live report page once (2026-12-25 16:40:23 UTC) and the 13 recordings once each "
    f"({fetch[0]['tries'][0]['utc']} to {fetch[-1]['tries'][-1]['utc']}). Nothing else.\n")
say(rd("listing.txt").rstrip() + "\n")
say(rd("probe.txt").rstrip() + "\n")
say("fetch log: " + "; ".join(f"[{r['n']:02d}] status {r['tries'][-1]['status']}, {len(r['tries'])} try" for r in fetch))
et = {n: etag_ok(f) for n, f in files.items()}
say(f"server's own checksum (ETag: MD5, for Red Umbrella the MD5 over 5 MiB parts) agrees with the saved file: {sum(et.values())} of {len(et)}\n")
say(rd("compare.txt").rstrip() + "\n")
say("6. CLOSER LOOKS (exploratory)\n" + rd("extra.txt").rstrip() + "\n")

# --- 7 ------------------------------------------------------------------------------------------------
PIECES = [  # piece, who the report names, files with the same sound, files with a part of it
    ("Copy, early version", "Hume", [1, 7], []), ("Copy, later version", "Hume", [8], []), ("Two Moons", "Hooke & Averroes", [2], []),
    ("Voice", "the lead agent", [3], []), ("Café duet", "Turing & Volta", [4, 9], []),
    ("Red Umbrella", "Fermat and collaborators", [13], [10, 5, 12]), ("One or two, last 30 seconds", "Copernicus", [6, 11], [])]
WORDS = {"Copy, early version": "no words made out", "Copy, later version": "no words made out", "Two Moons": "no words made out",
         "Voice": "no words made out", "Café duet": "Chinese, one phrase made out", "Red Umbrella": "sung, words not made out",
         "One or two, last 30 seconds": "English, 29 words, all printed in the report"}
assert sorted(sum((a + b for _, _, a, b in PIECES), [])) == list(range(1, 14))
same = {n: tuple(g) for g in probe["same_sound"] for n in g}
rel = {(p["short"], p["long"]): p for p in probe["pairs"]}
assert same[4] == same[9] and same[5] == same[12] and same[6] == same[11] and rel[(1, 7)]["ncc"] > 0.999
assert rel[(10, 13)]["ncc"] > 0.99 and rel[(5, 13)]["ncc"] > 0.99 and rel[(5, 10)]["ncc"] > 0.99
mmss = lambda s: f"{int(s // 60)}:{s % 60:05.2f}"  # noqa: E731
say("7. WHAT THE 13 FILES ARE")
say("13 files, 11 different by bytes, 10 different sounds, 7 pieces of music. The report presents all of them as music, none as a spoken clip.")
tot = 0
for name, by, whole, part in PIECES:
    d = files[whole[0]]["duration_ffprobe"]
    tot += d
    say(f"  {name} | {by} | {' = '.join(files[n]['name'] for n in whole)} | {mmss(d)}, rounded {int(round(d) // 60)}:{int(round(d) % 60):02d} | {WORDS[name]}"
        + (f" | parts of it: {files[10]['name']} (from 7:00.00), {files[5]['name']} = {files[12]['name']} (from 7:34.35)" if part else ""))
say(f"without repeats {tot:.1f} s = {mmss(tot)} of music")
ex = [t for r in listing for t in r["timeline"]]
lab = sum("Reproduction" in f"{t['kind']} {t['item_source']} {t['credit']}" for t in ex)
say(f"label: {lab} of {len(ex)} recordings in the session explorer are marked (Reproduction). The page does not explain the word. The players in the "
    "article carry no such mark, but all except Voice play the same sound as a marked one (Copy: a mono copy of it). So these may be OpenAI's "
    "re-recordings and not the agents' own files; the page does not settle it.")

# --- 8 ------------------------------------------------------------------------------------------------
say("\n8. NEW AGENT TEXT")
norm = lambda s: re.sub(r"[^0-9a-z\u3400-\u9fff]+", " ", s.replace("\u2060", "").lower()).strip()  # noqa: E731
notes = norm("".join(re.sub(r"\]\([^)]*\)", "]", open(p, encoding="utf-8").read().replace("\\", "")).replace("⁠", "") for p in glob.glob(os.path.join(PROJ, "Sources", "openai", "OpenAI retro*.md"))))
near = []
for r in listing:
    if r["body"]:
        near += r["body"]["before"] + r["body"]["after"]
    for t in r["timeline"]:
        near += [ln for ln in (t["content"] or "").split("\n") if ln.strip()] + [t["work"], t["item"]]
near = list(collections.OrderedDict.fromkeys(near))
miss = [s for s in near if norm(s) and norm(s) not in notes]
frag = [s for s in miss if not all(norm(x) in notes for x in re.split(r"(?<=[.!?:”])\s+|[|·]|(?<=[a-z])(?=\d\d:)|(?<=ee)(?=Dec)", s) if norm(x))]
say(f"(a) written next to the recordings: {len(near)} different strings (text before and after, titles, poem lines); {len(near) - len(miss)} stand in the lane's "
    f"two notes of the report as they are, {len(miss) - len(frag)} more in pieces; not in the notes: {frag if frag else 'none'}")
tags = collections.Counter(v for f in files.values() for v in f["tags"].values())
say(f"(b) inside the files: the only tags are names of encoders: {dict(tags)}. No title, author, lyrics or comment, no chapters.")
cmpr = rd("compare.txt")
assert "yuan wei wo kai, 7 of 9 cuts" in cmpr and "0:29 to 0:43: 6 of 6" in cmpr and "9:02 to 9:14: 3 of 5" in cmpr
say("(c) sung (section 5; nobody has listened to it for this card):")
say("    One or two: the 29 words the report already prints.")
say("    Café duet: one new phrase holds up, yuan wei wo kai, 7 of 9 cuts, at 0:25 to 0:35: 願為我開 'would open for me' or 園為我開 'the garden "
    "opens for me'. The sound is firmer than the characters. The rest changes from cut to cut; the opening "
    "(chun hua lai chun yue) comes back in 2 of 4 cuts, too thin to offer.")
say("    Red Umbrella: a voice sings, in short lines that repeat, but no words can be made out. My guess for the line at 9:02 is 我的紅傘, 'my red umbrella'.")
say("    Copy (both), Two Moons, Voice: only stock lines, the same kind the recogniser writes for wordless notes.")
page = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", gzip.open(os.path.join(HERE, "live-page.html.gz")).read().decode()))
for q in ("The 64 words form a 4 × 4 × 4 grid", "3 × 3 × 3 = 27 independent symbols", "Does the word have an odd number of L’s? Does it have an odd number of I’s?",
          "the fourth symbol in each row, column and layer can be calculated from the other three"):
    assert q in page, q
say("(d) not reached: the film Singing Lear, 1:39. By the report its song has 64 words, and the article quotes one of them (bill). Each word carries a "
    f"symbol (an odd number of L's? an odd number of I's?), and only 27 of the 64 symbols are independent. So a transcript could be checked "
    f"against itself: the other {64 - 27} symbols must follow from those 27. The recogniser read One or two word for word, so this looks doable.")

# --- 9 ------------------------------------------------------------------------------------------------
ok = [f for f in files.values() if f["name"] and f["bytes"] == f["content_length"] and f["sha256"] == f["sha256_at_fetch"] and f["decode_exit"] == 0
      and not f["decode_errors"]]
films = 1
say("\n9. VERDICT: completeness against the report's list")
say(f"card's list, the recordings: {'COMPLETE' if len(ok) == len(listing) else 'PARTIAL'}, {len(ok)} of {len(listing)} saved, sizes as the server states, second read "
    "with the same sha256, all decode to the end, no failed download")
say(f"wider list as registered (everything with sound in the page): {'COMPLETE' if len(ok) == len(listing) + films else 'PARTIAL'}, {len(ok)} of {len(listing) + films}. "
    "Missing: the film Singing Lear (1:39, Vimeo), not tried, because the card's network permission covers the recordings only")
say("transcription: tried on all seven pieces. Words made out in two; Red Umbrella is sung but not understood; nothing in the other four")
b = sum(f["bytes"] for f in files.values())
guess = [("G1 all 13 answer 200", all(r["tries"][-1]["status"] == "200" for r in fetch)), ("G2 live and saved page list the same 13", "the same set: True" in rd("listing.txt")),
         ("G3 less than 42 MB", b < 42e6), ("G4 fewer than 13 different pieces", len(PIECES) < 13), ("G5 no usable recogniser here", False)]
say("guesses: " + "; ".join(f"{g}: {'right' if v else 'wrong'}" for g, v in guess))
say(f"key numbers: 13 files, {b} bytes ({b / 1e6:.2f} MB), {mmss(sum(f['duration_ffprobe'] for f in files.values()))} of sound; the longest is Red Umbrella, "
    f"{mmss(files[13]['duration_ffprobe'])}")
say("\nweights and ritual\n" + rd("ritual_poem.txt").rstrip())
say("END OF OUTPUT")
open(os.path.join(HERE, "output.txt"), "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out[out.index("7. WHAT THE 13 FILES ARE"):]))
