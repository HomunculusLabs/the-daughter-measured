"""D62 extra checks on the saved files (exploratory, no weight in the verdict). Read only, no network.

A. Red Umbrella as blocks of 60 s: where The Sky sits, and what is left when it is taken out.
B. One or two: how long a word lasts, and how much of the song the excerpt holds.
C. The film the extension search misses, and how many pictures the page has.
"""
import collections
import gzip
import html
import json
import os
import re
import subprocess

import torch

torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
DEST = "Sources/report-recordings"


def sound(name, rate):
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", os.path.join(DEST, name), "-ac", "1", "-ar", str(rate), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return torch.frombuffer(bytearray(raw), dtype=torch.float32)


print("A. RED UMBRELLA IN BLOCKS")
R = 32000
full, sky = sound("03-red-umbrella.mp3", R), sound("the-sky-long.mp3", R)
print(f"Red Umbrella is {len(full) / R:.3f} s = 12 x 60 s + {len(full) / R - 720:.3f} s; The Sky (long) is {len(sky) / R:.3f} s = 60 s + {len(sky) / R - 60:.3f} s")
at = 420 * R
best = max(range(at - 2000, at + 2001), key=lambda k: float((full[k:k + R * 60:7] * sky[:R * 60:7]).sum()))
print(f"best place of The Sky in Red Umbrella: sample {best} at 32 kHz = {best / R:.5f} s")
seg = full[best:best + len(sky)]
g = float((seg[:55 * R] * sky[:55 * R]).sum() / (sky[:55 * R] ** 2).sum())
res = seg - g * sky
print(f"volume of The Sky inside Red Umbrella against the separate file: {g:.4f}")
db = lambda x: 10 * torch.log10((x ** 2).mean() + 1e-12).item()  # noqa: E731
print("what is left after taking The Sky out, dB below the mix itself (5-second pieces from 7:00):")
print("  " + " ".join(f"{db(res[i * R:(i + 5) * R]) - db(seg[i * R:(i + 5) * R]):.1f}" for i in range(0, 65, 5)))
# do all eleven inner minute marks show a change of sound? average spectrum before against after, in 64 ms frames, 128 bands
S = torch.stft(sound("03-red-umbrella.mp3", 16000), 2048, hop_length=1600, window=torch.hann_window(2048), return_complex=True).abs()[:512]
B = S.view(128, 4, -1).mean(1).add(1e-5).log()
c = torch.cat([torch.zeros(128, 1), (B - B.mean(0, keepdim=True)).cumsum(1)], 1)
print("change of sound colour at the inner minute marks, mean percentile among all moments (50 = like any moment), and the best other second:")
for h in (10, 20, 40):
    n = B.shape[1]
    nov = torch.tensor([float(1 - torch.cosine_similarity(c[:, t] - c[:, t - h], c[:, t + h] - c[:, t], dim=0)) for t in range(h, n - h)])
    pct = lambda t: float((nov < nov[max(t - 3 - h, 0):t + 4 - h].max()).float().mean()) * 100  # noqa: E731
    ph = {sec: sum(pct(m * 600 + sec * 10) for m in range(1, 12)) / 11 for sec in range(60)}
    other = max((k for k in ph if k), key=ph.get)
    print(f"  {h / 10:.0f} s on each side: minute marks {ph[0]:.1f}, best other place :{other:02d} with {ph[other]:.1f}")
sec = full[:len(full) // R * R].view(-1, R).pow(2).mean(1).add(1e-12).log10() * 10
print("average level of the twelve blocks (dB):", " ".join(f"{float(sec[m * 60:m * 60 + 60].mean()):.1f}" for m in range(12)))

print("\nB. ONE OR TWO")
raw = sound("one-or-two.mp3", 16000)
env = raw[:len(raw) // 160 * 160].view(-1, 160).pow(2).mean(1).sqrt()  # 10 ms
end = float((env > 0.01 * env.max()).nonzero().max()) / 100
page = gzip.open(os.path.join(HERE, "live-page.html.gz")).read().decode()
printed = ["or one one or two you will say it", "one and one and one more one and one make more than two", "love love you my love my love"]
for ln in printed:
    assert ln in page, ln
w = sum(len(ln.split()) for ln in printed)
assert "each of the first 93 words" in re.sub(r"<[^>]+>", "", page)
print(f"lyrics the report prints: {w} words; the report counts 93 words plus a last one, so 94; {94 - w} words are not printed")
print(f"the last sound in the recording ends at {end:.2f} s of 30.00, so {end / w:.3f} s for each of the {w} printed words")
text = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", page.replace("\\n", " "))))
print("what stands before the first printed line, everywhere in the page:", [text[m.start() - 9:m.start()].strip(' "\\[:,') for m in re.finditer("or one one or two you will say it", text)])

print("\nC. THE FILM AND THE PICTURES")
f = "".join(json.loads(m.group(1)) for m in re.finditer(r'self\.__next_f\.push\(\[1,("(?:[^"\\]|\\.)*")\]\)', page))
vids = collections.Counter(re.findall(r'"videoEmbedUrl":"([^"]+)"', f))
print("embedded films:", dict(vids))
print("  title:", re.findall(r'"videoEmbedTitle":"([^"]+)"', f), "| length the page states:", re.findall(r'"videoEmbedDuration":"([^"]+)"', f),
      "| description:", re.findall(r'"altText":"([^"]*)","videoEmbedUrl"', f))
pics = {}
for m in re.finditer(r'"url":"//(images\.ctfassets\.net/[^"]+)","details":\{"size":(\d+)', f):
    pics[m.group(1)] = int(m.group(2))
allp = set(re.findall(r"(images\.ctfassets\.net/[^\s\"'<>\\)?&]+)", f + page))
print(f"pictures: {len(allp)} different addresses in the page; sizes stated for {len(pics)} of them, together {sum(pics.values()) / 1e6:.1f} MB")
note = open("Sources/openai/OpenAI retrospective - a sonnet for another machine.md").read()
inn = set(re.findall(r"images\.ctfassets\.net/[^\s)?]+", note))
rec = sum(r["bytes"] for r in json.load(open(os.path.join(HERE, "probe.json")))["files"] if r["name"])
pic = sum(pics[u] for u in inn)
print(f"the {len(inn)} pictures the article note links to: {pic / 1e6:.2f} MB; with the recordings ({rec / 1e6:.2f} MB) {(pic + rec) / 1e6:.2f} MB, "
      "so the 42 MB of the Sources Index is pictures and recordings together")
