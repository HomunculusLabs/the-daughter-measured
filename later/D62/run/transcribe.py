"""D62 step 7: transcription with the speech recogniser already on this machine. No install, no download, no network, CPU only.

whisper.cpp v1.8.7 (CPU build) and the multilingual model Whisper large-v3-turbo, both belonging to another project
(~/.local/share/mai-buddy), are run read only. Every decode is stored raw in transcripts/. No prompt is given, no context is carried
from one window to the next (-mc 0), beam 5, so no text here was suggested to the model.

Runs one copy of each different sound. Some are decoded again with the 30-second windows starting later, so that every stretch is heard
in different cuts: words that are in the sound should come back, words that are only in the model's head should not. Finished decodes
are kept, so the script can be restarted.
"""
import json
import os
import subprocess
import sys
import time

from transcribe_common import DEST, MODEL, OUT, THREADS, TMP, WC

JOBS = []  # file, language, start of the first window in seconds
for f in ("one-or-two.mp3", "copy-early.wav", "copy-later-synthetic.wav", "voice-19-seconds.mp3"):
    JOBS += [(f, lang, 0) for lang in ("auto", "en", "zh")]
JOBS += [("cafe-duet__30CaIl.mp3", lang, st) for lang, st in (("auto", 0), ("en", 0), ("zh", 0), ("zh", 10), ("zh", 20))]
# the first plan had five decodes for each longer piece and four for Red Umbrella; cut for time at 12:09 and again at 12:21
JOBS += [("Two-Moons-for-External.mp3", "auto", 0), ("Two-Moons-for-External.mp3", "zh", 0)]
JOBS += [("03-red-umbrella.mp3", "zh", 0), ("the-sky-long.mp3", "zh", 0), ("03-red-umbrella.mp3", "zh", 15)]

os.makedirs(OUT, exist_ok=True)
only = sys.argv[1:]
for f, lang, start in JOBS:
    if only and not any(f.startswith(o) for o in only):
        continue
    stem = f"{os.path.splitext(f)[0]}.{lang}.{start:02d}"
    if os.path.exists(os.path.join(OUT, stem + ".json")):
        continue
    t = time.time()
    # 16 kHz mono wav cut at the start point: exactly what whisper.cpp would make of the file, plus the offset
    wav = os.path.join(TMP, "d62-" + stem + ".wav")
    subprocess.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-ss", str(start), "-i", os.path.join(DEST, f), "-ac", "1", "-ar", "16000",
                    "-c:a", "pcm_s16le", wav], check=True)
    p = subprocess.run([WC, "-ng", "-t", THREADS, "-m", MODEL, "-l", lang, "-mc", "0", "-bs", "5", "-ojf", "-of", os.path.join(OUT, stem),
                        "-f", wav], capture_output=True, text=True)
    os.unlink(wav)
    if p.returncode:
        print("FAILED", stem, p.returncode, p.stderr[-400:], flush=True)
        continue
    det = [ln.split("auto-detected language: ")[1] for ln in p.stderr.splitlines() if "auto-detected language" in ln]
    j = json.load(open(os.path.join(OUT, stem + ".json"), encoding="utf-8", errors="replace"))
    j["d62"] = dict(file=f, language_asked=lang, start_s=start, detected=det[0] if det else None, seconds=round(time.time() - t, 1),
                    model="ggml-large-v3-turbo.bin", options="-ng -mc 0 -bs 5", version="whisper.cpp 1.8.7")
    json.dump(j, open(os.path.join(OUT, stem + ".json"), "w"), ensure_ascii=False, indent=0)
    print(f"--- {stem}  detected {det[0] if det else '-'}  {time.time() - t:.0f} s", flush=True)
    for s in j["transcription"]:
        a, b = (s["offsets"][k] / 1000 + start for k in ("from", "to"))
        pr = [x["p"] for x in s.get("tokens", []) if not x["text"].startswith("[_")]
        print(f"   {int(a // 60):2d}:{a % 60:05.2f} - {int(b // 60):2d}:{b % 60:05.2f}  p {sum(pr) / max(len(pr), 1):.2f}  {s['text'].strip()}", flush=True)
