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
Added 2026-12-25, 12:20 to 12:45 EST, while the last decodes ran and after.

1. **Time.** The header says about 11:45. The file was saved at 11:40:12.
2. **Live page.** Fetched by one curl command at 11:40:23, before `listing.py` existed; the script reads the saved copy (gzip). The
   Set-Cookie lines were taken out of the saved headers.
3. **The list has a fourteenth item.** `listing.py` also looks for embedded films, which this file did not name. There is one: *Singing
   Lear*, 1:39, on Vimeo. By the wording above ("everything found in either copy") it belongs on the list. The card's list is the 13
   recordings, and its network permission covers only those, so I did not fetch it. Both verdicts are in output.txt.
4. **Step 6** also looks for 3-second pieces of the shorter file in the longer one, not only for the whole file.
5. **Step 7, a recogniser was here after all.** Not in the places the card names, but in another project's folder:
   `~/.local/share/mai-buddy`, whisper.cpp 1.8.7 with Whisper large-v3-turbo. Used read only, on the CPU, 4 threads at nice 15.
6. **Decodes.** The first plan had more of them; it was cut for time at 12:09 and 12:21. Every decode the scripts made is kept. About ten
   trial decodes from before that are in `trial-decodes.txt` and not in the tally.
7. **Short cuts** (`short_cuts.py`), added after the first decodes had shown Chinese words in the Café duet and made-up syllables in Red
   Umbrella. So everything about words in these two pieces is exploratory. The first 12 cuts of the duet gave its phrase in 7 of 8; three
   more were added because only three covered the opening, and it is now 7 of 9.
8. **Rules for words**, fixed in `compare.py` after the first decodes. Not counted: stock lines, lines with fewer than three different
   syllables, lines without Chinese characters (English: fewer than five different words). A phrase holds up if it has four or more
   syllables and at least half of the cuts share it; the same 30-second window heard twice counts once. By that rule the opening of the
   duet would have one too (2 of 4 cuts, chun hua lai chun yue). Two against two is thin, so I do not offer it.
9. **Added checks** (`extra.py`): how Red Umbrella is built, the word count of One or two, the size of the pictures. I also had a vision
   model describe four spectrograms. Nothing in output.txt rests on that. I did not hear anything.
10. **Scratch.** Probes and temporary files were in the profile's scratch folder; one draft passed through /tmp for a moment.
