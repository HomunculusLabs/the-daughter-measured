# PREREG — D62: the report's recordings

Run 20261225-xmas-D62 (Christmas expansion worker, om, CPU, nice 15). Written 2026-12-25 about 11:45 EST, before any download, before
any D62 script existed. This card has no hypothesis test in it. It is an inventory, so this file fixes the list, the method and the
rule for "complete".

Queue item: D62 as in queue.md. OpenAI's retrospective ("A sonnet for another machine",
https://openai.com/index/surprising-agent-behavior-in-eim1/) carries 13 recordings the lane never saved. Fetch, hash, inventory, say
what the report says each one is, transcribe if this machine already can, and surface agent quotes the lane does not have.

## Looked at so far (disclosed)
- STATE.md, queue.md, the daughter-eim1 skill, Sources Index.md, PROVENANCE.tsv, earlier run folders for the format.
- One search of the saved page `Sources/openai/openai-retrospective.html` (sha256 9a702a37…fb25) for addresses that end in a sound or
  video extension. It found **13 distinct addresses**, all on assets.ctfassets.net, not on cdn.openai.com. I have the file names. I have
  not yet read what the page says around them.
- PATH, ~/opt and ~/tools: no whisper, whisper-cli, whisper-cpp, whisperx, faster-whisper or vosk. ffprobe and ffmpeg are there.

## The report's list, from the saved page
| # | file name | asset id |
|---|---|---|
| 1 | copy-recording.mp3 | 4yMyMjPMv1YVppE3nQGVFJ |
| 2 | Two-Moons-for-External.mp3 | 7dk9vYYnxI9A85Jba3eRBf |
| 3 | voice-19-seconds.mp3 | 1w3uhzeIJCmOSLILA36pBq |
| 4 | cafe-duet.mp3 | 16JHfNZqaRxOuCmu0GOpsu |
| 5 | red-umbrella-the-sky-short.wav | 1LtgXtoGYG9wXvEfIeTy85 |
| 6 | one-or-two-30-second-excerpt.mp3 | 4STM6NSSKmMVQSeMMUSh37 |
| 7 | copy-early.wav | 2xfG9nY23Gty7I2JshFVeN |
| 8 | copy-later-synthetic.wav | 3lyc1lp5EpBcVWKmuK4fZg |
| 9 | cafe-duet.mp3 | 30CaIlyvcCHOR3tOiRpzsQ |
| 10 | the-sky-long.mp3 | 1Wojtxcp3ixcARIoxtGGIg |
| 11 | one-or-two.mp3 | 6M7GBZDpstW6Du4O8q0C9I |
| 12 | 01-the-sky-short.wav | 4Z6FL3EvkEX3YD4EFMLhmn |
| 13 | 03-red-umbrella.mp3 | 46CzQZRhOTvh3TxX6lhB37 |

Two different assets are both called cafe-duet.mp3, so saving by name alone would lose one.

## Method
1. **List** (`listing.py`). Fetch the live page once, keep it in the run folder, and take every sound or video address from it and from the
   saved page. Look also for sound that an extension search misses: `data:audio`, `<audio>`/`<video>`/`<iframe>` tags, streaming
   playlists, `contentType` fields in the page's data. The report's list = everything found in either copy. If the two differ, both lists
   go into output.txt.
2. **What the report says** (same script). For each recording, verbatim: caption, label, title, description or transcript field, and the
   paragraphs just before and after it in the page. Where it is only in the page's data, the record it sits in.
3. **Fetch** (`fetch.py`). Original addresses, one at a time, no conversion. Record status, Content-Type, Content-Length, ETag,
   Last-Modified and time. Up to 3 tries. A failure is written down as address, status and error text, and stays a gap. Nothing is
   substituted.
4. **Save** to `Sources/report-recordings/` under the original file name. If a name occurs twice, each of those files gets the first six
   characters of its asset id added. An inventory file goes beside them, since the card asks for the inventory there. Nothing else in
   Sources is touched, so the lines for PROVENANCE.tsv and SHA256SUMS.txt are left in the run folder for the parent.
5. **Probe** (`probe.py`). Bytes, sha256, container, codec, sample rate, channels, bit rate, duration (ffprobe), every embedded tag, a full
   decode to the end with errors counted, and a hash of the decoded sound, to find the same sound in two files.
6. **Relations between files.** Names suggest excerpts and versions (one-or-two and its 30-second excerpt, the two cafe-duets, the sky
   files). I test that by cross-correlating the decoded sound, not by name.
7. **Transcribe** only if a transcriber and its model are already on this machine. Search: PATH, ~/opt, ~/tools, Python environments,
   model caches. No installs, no model downloads, no online service. If there is none, output.txt says so and the transcription stays
   queued. I cannot hear the files, so without a transcript I make no claim about words or voices that does not come from the report.
8. **New quotes.** Candidates: text in captions, transcripts or data records next to the recordings, embedded tags, and transcripts if
   any. New = the text is in neither of the two readable notes of the retrospective in Sources nor in a brief. Each with its place.

## Verdict = completeness against the report's list
- **COMPLETE**: every recording on the list is saved, its size equals the server's Content-Length, a second read gives the same sha256, and
  it decodes to the end.
- **PARTIAL**: at least one is missing or broken. They are named.
- **FAILED**: none could be saved.
Transcription is a separate line (DONE, PARTLY or QUEUED) and does not change the verdict.

## Guesses (no weight in the verdict)
- G1. All 13 answer with 200: 90%.
- G2. The live page lists the same 13 as the saved one: 85%.
- G3. The 13 recordings alone come to less than 42 MB: 90%. The Sources Index gives 42 MB for 13 pictures **and** 13 recordings; the card
  puts it on the recordings alone.
- G4. Fewer than 13 different pieces of sound, because some are excerpts or versions of others: 95%.
- G5. No usable transcriber on this machine: 70%.

## Limits kept
Writes only in this run folder and in `Sources/report-recordings/`. STATE.md, queue.md, Briefs and the index are not touched, and there is
no brief for this card. Weights are read once for the ritual poem (seed 20261225) and hashed before and after.

## Deviations
(none yet)
