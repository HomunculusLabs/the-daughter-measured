"""D62, closer look at the two pieces with singing that the report does not print (exploratory).

Café duet: the first decodes put their breaks at about 0:00, 0:14, 0:25, 0:35, 0:48 and 1:05. Each of these phrases, and stretches
around them, are decoded on their own. Red Umbrella: three places where the decodes in 30-second windows heard syllables, in short cuts.
Chinese, same recogniser and options as transcribe.py; same promise: read only, CPU, no prompt.
"""
import json
import os
import subprocess
import time

from transcribe_common import DEST, MODEL, OUT, THREADS, TMP, WC

CAFE = [(0, 14), (14, 25), (25, 35), (35, 48), (48, 66), (0, 25), (14, 35), (25, 48), (35, 66), (5, 35), (15, 45), (30, 60),
        (0, 18), (0, 30), (0, 40)]  # the last three added because only three cuts covered the first phrase
UMBRELLA = [(29, 43), (28, 45), (26, 44), (44, 58), (43, 60), (29, 58), (314, 326), (313, 334), (324, 335), (542, 556), (541, 563), (540, 570)]
for f, tag, cuts in (("cafe-duet__30CaIl.mp3", "cafe-cut", CAFE), ("03-red-umbrella.mp3", "umbrella-cut", UMBRELLA)):
    for a, b in cuts:
        out = os.path.join(OUT, f"{tag}.{a:03d}-{b:03d}")
        if not os.path.exists(out + ".json"):
            t = time.time()
            wav = os.path.join(TMP, f"d62-{tag}-{a}-{b}.wav")
            subprocess.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-ss", str(a), "-t", str(b - a), "-i", os.path.join(DEST, f), "-ac", "1",
                            "-ar", "16000", "-c:a", "pcm_s16le", wav], check=True)
            subprocess.run([WC, "-ng", "-t", THREADS, "-m", MODEL, "-l", "zh", "-mc", "0", "-bs", "5", "-ojf", "-of", out, "-f", wav],
                           capture_output=True, check=True)
            os.unlink(wav)
            j = json.load(open(out + ".json", encoding="utf-8", errors="replace"))
            j["d62"] = dict(file=f, language_asked="zh", start_s=a, end_s=b, detected=None, seconds=round(time.time() - t, 1),
                            model="ggml-large-v3-turbo.bin", options="-ng -mc 0 -bs 5", version="whisper.cpp 1.8.7")
            json.dump(j, open(out + ".json", "w"), ensure_ascii=False, indent=0)
        j = json.load(open(out + ".json"))
        print(f"{f} {a}-{b} s: " + " / ".join(f"[{s['offsets']['from'] / 1000 + a:.1f}] {s['text'].strip()}" for s in j["transcription"]), flush=True)
