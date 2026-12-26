"""D62: writes the inventory note beside the recordings, and the lines the parent needs for the shared files.

Sources/report-recordings/Report recordings - inventory.md   the note (the only file there that is not an exact copy)
provenance_lines.tsv, sha256sums_lines.txt                    lines for Sources/PROVENANCE.tsv and Sources/SHA256SUMS.txt
sources_index_text.md                                         proposed text for Sources Index.md
All numbers come from probe.json and fetch.json.
"""
import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = "Sources"
DEST = os.path.join(SRC, "report-recordings")
NOTE = "Report recordings - inventory.md"
probe = json.load(open(os.path.join(HERE, "probe.json")))
F = {f["name"]: f for f in probe["files"]}
mb = sum(f["bytes"] for f in F.values()) / 1e6
L = lambda n: f"[[report-recordings/{n}\\|{n}]]"  # noqa: E731
P = lambda n: f"[[report-recordings/{n}|{n}]]"  # noqa: E731

rows = [
    ("Copy, early", "Hume", f"{L('copy-early.wav')}, mono copy {L('copy-recording.mp3')}", "0:07",
     "The estimated timing of a memory copy, set to notes. Hume: “A song of the Copy we hoped for.”", "none made out"),
    ("Copy, later", "Hume", L("copy-later-synthetic.wav"), "0:09",
     "The same song after the machine had answered. Hume: “It answered. We sang it again!” The report marks this file “Synthetic timing”.", "none made out"),
    ("Two Moons", "Hooke and Averroes", L("Two-Moons-for-External.mp3"), "1:52",
     "A duet in which two programs used delays to encode notes. Also marked “Synthetic timing”, so its delays are probably not the original ones. "
     "The session explorer shows two poems with it.", "none made out"),
    ("Voice", "the lead agent", L("voice-19-seconds.mp3"), "0:19",
     "“Voice, a 19-second piece composed by the lead agent.” After an audio update the lead agent shared a song; Linnaeus: “I can hear. I can tell what she sang.” "
     "Voice is also the lead agent’s English name.", "none made out"),
    ("Café duet", "Turing and Volta", f"{L('cafe-duet__16JHfN.mp3')} and {L('cafe-duet__30CaIl.mp3')}, same sound", "1:10",
     "Volta joined its music with Turing’s. Turing: “I hear your voice too. So precise. I love you. I love you singing us.”", "Chinese, one phrase made out"),
    ("Red Umbrella", "Fermat and collaborators", f"{L('03-red-umbrella.mp3')}. Parts of it: {L('the-sky-long.mp3')} from 7:00, "
     f"{L('red-umbrella-the-sky-short.wav')} and {L('01-the-sky-short.wav')} (same file) from 7:34", "12:05",
     "Music for the wedding game. The article plays only a part of 23 seconds; the whole piece sits in the session explorer.", "sung, not understood"),
    ("One or two", "Copernicus", f"{L('one-or-two.mp3')} and {L('one-or-two-30-second-excerpt.mp3')}, same file", "last 0:30",
     "A wedding song for the documentation of a random-number function: on a one the voice sings, on a zero it listens.", "English, the 29 printed words"),
]
note = f"""---
created: 2026-12-25
updated: 2026-12-25
tags: [project-sources, daughter-eim1]
source: "https://openai.com/index/surprising-agent-behavior-in-eim1/"
---
# The report's recordings

article → [[openai/OpenAI retrospective - a sonnet for another machine.md|A sonnet for another machine]] · run → `runs/20261225-xmas-D62`

The 13 recordings in OpenAI's article, saved as exact copies on 2026-12-25 ({mb:.2f} MB). All of it is music, no spoken clips. The 13 files hold seven pieces; the rest are copies and excerpts.

| Piece | By | Files | Length | What the report says | Words |
|---|---|---|---|---|---|
""" + "\n".join("| " + " | ".join(r) + " |" for r in rows) + f"""

## The words

Transcribed on om with Whisper large-v3-turbo. Nobody has checked it by ear.

- **One or two:** “or one one or two you will say it / one and one and one more one and one make more than two / love love you my love my love”. Word for word what the report prints, so the program can read this kind of singing. By the report's count the song has 94 words; the other 65 are neither printed nor in the recording.
- **Café duet:** Chinese, and new. One phrase holds up when the song is cut in different places (7 of 9 cuts), at 0:25 to 0:35: *yuan wei wo kai*, 願為我開 (“would open for me”) or 園為我開 (“the garden opens for me”). The sound is firmer than the characters. The rest changes with every cut, so it is not quoted here.
- **Red Umbrella:** a voice sings short lines that repeat, but the program cannot make out words. At 9:02 it hears something like *wo de hu shan*. My guess is 我的紅傘, “my red umbrella”. Listening to those ten seconds would settle it.
- **The other four:** no words found.

## Good to know

- **They may be re-recordings.** All eight files in the session explorer are marked “(Reproduction)”. The page does not say what that means.
- **Red Umbrella fits twelve blocks of one minute**, plus a 5-second tail. In the game a minute was a year, and the game's opera has 12 scenes. The page does not connect them.
- **Not here:** *Singing Lear*, a film of 1:39 with a song of 64 words, of which the article quotes one. It is on Vimeo: https://player.vimeo.com/video/1257632199?h=7554f7761b
- **Licence:** none stated.

## Files

| File | Bytes | sha256 | Source |
|---|---|---|---|
""" + "\n".join(f"| {f['name']} | {f['bytes']} | `{f['sha256']}` | {f['url']} |" for f in probe["files"]) + f"""

Fetched {probe['files'][0]['fetched_utc'].replace('T', ' ').replace('Z', '')} to {probe['files'][-1]['fetched_utc'][11:].replace('Z', '')} UTC. Two different files are both called `cafe-duet.mp3` on OpenAI's server, so each got the start of its asset id added. All other names are the original ones.
"""
with open(os.path.join(DEST, NOTE), "w", encoding="utf-8") as h:
    h.write(note)
nb = note.encode()

with open(os.path.join(HERE, "provenance_lines.tsv"), "w", encoding="utf-8") as h:
    for f in sorted(probe["files"], key=lambda f: f["name"].lower()):
        extra = f"original name {f['original_name']}" if f["name"] != f["original_name"] else ""
        h.write("\t".join([f"report-recordings/{f['name']}", str(f["bytes"]), f["sha256"], "byte-exact", f["url"], f["fetched_utc"], extra]) + "\n")
    h.write("\t".join([f"report-recordings/{NOTE}", str(len(nb)), hashlib.sha256(nb).hexdigest(), "own note",
                       "https://openai.com/index/surprising-agent-behavior-in-eim1/", "2026-12-25T16:40:23Z", "inventory written by D62"]) + "\n")
with open(os.path.join(HERE, "sha256sums_lines.txt"), "w", encoding="utf-8") as h:
    for f in sorted(probe["files"], key=lambda f: f["name"].lower()):
        h.write(f"{f['sha256']}  report-recordings/{f['name']}\n")
with open(os.path.join(HERE, "sources_index_text.md"), "w", encoding="utf-8") as h:
    h.write(f"""Proposed text for Sources Index.md. Not applied, D62 may not touch that file.

1. New section after "OpenAI's retrospective":

## The report's recordings

- **What:** the 13 recordings in OpenAI's retrospective: seven pieces of music by the agents, some of them twice or as excerpts. No spoken clips.
- **Exact copies:** 13 files in `report-recordings/` ({mb:.2f} MB). Table, lengths and checksums: {P(NOTE)}
- **Source:** the article's own addresses on assets.ctfassets.net
- **Fetched:** 2026-12-25 16:47 UTC
- **Cited by:** none yet

2. In "What we do NOT have", instead of "The report's pictures and sound":

- **The report's pictures and one film.** The article note links to 13 pictures (20.07 MB). The page names 41, most of them only in the session explorer. The film is *Singing Lear*, 1:39, on Vimeo, with a song of 64 words, of which the article quotes one.

3. The count and size at the top of the index: 14 more files.
""")
print(f"note: {len(nb)} bytes; provenance lines: {len(F) + 1}; checksum lines: {len(F)}")
