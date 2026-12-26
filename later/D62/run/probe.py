"""D62 steps 5 and 6: what each saved file is, and which of them hold the same sound.

Reads the files in Sources/report-recordings/ (read only), uses ffprobe and ffmpeg, and torch for the correlation (the lane's venv has
no numpy). Prints the inventory, writes probe.json and hashes.tsv here.
"""
import hashlib
import json
import os
import re
import subprocess

import torch

torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
DEST = "Sources/report-recordings"
fetch = json.load(open(os.path.join(HERE, "fetch.json")))
listing = {r["url"]: r for r in json.load(open(os.path.join(HERE, "listing.json")))}
RATE = 8000


def run(*a):
    return subprocess.run(a, capture_output=True)


def mmss(s):
    return f"{int(s // 60)}:{s % 60:05.2f}"


def ncc(short, long):
    """Best normalised correlation of `short` anywhere inside `long`: (value, offset in seconds)."""
    m, n = len(short), len(long)
    if m > n:
        return 0.0, 0.0
    size = 1 << (n + m - 1).bit_length()
    c = torch.fft.irfft(torch.fft.rfft(long, size) * torch.fft.rfft(short, size).conj(), size)[:n - m + 1]
    cs = torch.cat([torch.zeros(1, dtype=torch.float64), (long.double() ** 2).cumsum(0)])
    e = (cs[m:] - cs[:-m]).clamp_min(1e-9).sqrt()
    v = c.double() / (e * short.double().norm().clamp_min(1e-9))
    v[e < 0.02 * short.double().norm()] = 0  # near-silent stretches correlate with anything
    k = int(v.argmax())
    return float(v[k]), k / RATE


print("3. INVENTORY (the files as saved)")
inv, wave = [], {}
for f in fetch:
    if not f["saved_as"]:
        inv.append(dict(n=f["n"], name=None))
        print(f"\n[{f['n']:02d}] {f['original_name']}: NOT SAVED, {f['tries'][-1]}")
        continue
    p = os.path.join(DEST, f["saved_as"])
    raw = open(p, "rb").read()
    j = json.loads(run("ffprobe", "-v", "error", "-show_format", "-show_streams", "-show_chapters", "-of", "json", "--", p).stdout)
    s, fm = j["streams"][0], j["format"]
    dec = run("ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", p, "-map", "0:a:0", "-c:a", "pcm_s24le", "-f", "s24le", "-")
    ch, rate = int(s["channels"]), int(s["sample_rate"])
    secs = len(dec.stdout) / 3 / ch / rate
    mono = run("ffmpeg", "-nostdin", "-v", "error", "-i", p, "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-").stdout
    w = torch.frombuffer(bytearray(mono), dtype=torch.float32)
    wave[f["n"]] = w
    fr = w[:len(w) // 400 * 400].view(-1, 400).pow(2).mean(1).sqrt()  # 50 ms frames
    lufs = re.findall(r"I:\s+(-?[\d.]+) LUFS", run("ffmpeg", "-nostdin", "-hide_banner", "-i", p, "-af", "ebur128", "-f", "null", "-").stderr.decode())
    tags = {**(fm.get("tags") or {}), **{f"stream:{k}": v for k, v in (s.get("tags") or {}).items()}}
    row = dict(n=f["n"], name=f["saved_as"], original_name=f["original_name"], url=f["url"], bytes=len(raw),
               content_length=int(f["tries"][-1]["headers"]["content-length"]), served_type=f["tries"][-1]["headers"].get("content-type"),
               last_modified=f["tries"][-1]["headers"].get("last-modified"), etag=f["tries"][-1]["headers"].get("etag"),
               fetched_utc=f["tries"][-1]["utc"], sha256=hashlib.sha256(raw).hexdigest(), sha256_at_fetch=f["sha256"],
               container=fm["format_name"], codec=s["codec_name"], sample_rate=rate, channels=ch, bits=s.get("bits_per_sample") or None,
               bit_rate=int(fm["bit_rate"]), duration_ffprobe=float(fm["duration"]), duration_decoded=round(secs, 3),
               decode_exit=dec.returncode, decode_errors=dec.stderr.decode().strip(), sound_sha256=hashlib.sha256(dec.stdout).hexdigest(),
               tags=tags, id3=raw[:3] == b"ID3", chapters=len(j.get("chapters", [])), streams=len(j["streams"]),
               loudness_lufs=float(lufs[-1]) if lufs else None, silent_share=round(float((fr < 0.001).float().mean()), 3))
    inv.append(row)
    lr = listing[f["url"]]
    where = " + ".join(([f"article player {lr['body']['order']}"] if lr["body"] else []) + [f"explorer event {t['event']}" for t in lr["timeline"]])
    print(f"\n[{row['n']:02d}] {row['name']}" + (f"   (original name {row['original_name']})" if row["name"] != row["original_name"] else ""))
    print(f"     {row['bytes']} bytes, server said {row['content_length']}, sha256 {row['sha256']}")
    print(f"     {row['served_type']}, {row['container']}/{row['codec']}, {rate} Hz, {ch} channel(s)"
          + (f", {row['bits']} bit" if row["bits"] else "") + f", {row['bit_rate'] // 1000} kbit/s")
    print(f"     length {mmss(row['duration_ffprobe'])} by ffprobe ({row['duration_ffprobe']:.3f} s), {row['duration_decoded']:.3f} s decoded; "
          f"decode exit {row['decode_exit']}, errors: {row['decode_errors'] or 'none'}")
    print(f"     loudness {row['loudness_lufs']} LUFS, near-silent share {row['silent_share']}, tags {tags or 'none'}, ID3 header {row['id3']}")
    print(f"     server Last-Modified {row['last_modified']}, fetched {row['fetched_utc']}, in the report: {where}")

ok = [r for r in inv if r["name"]]
print(f"\ntotal: {len(ok)} files, {sum(r['bytes'] for r in ok)} bytes = {sum(r['bytes'] for r in ok) / 1e6:.2f} MB, "
      f"{sum(r['duration_ffprobe'] for r in ok):.1f} s = {mmss(sum(r['duration_ffprobe'] for r in ok))} of sound")

print("\n4. SAME SOUND IN MORE THAN ONE FILE")
by = {}
for r in ok:
    by.setdefault(r["sha256"], []).append(r["n"])
print(f"different files by bytes: {len(by)} of {len(ok)}; identical bytes:", [g for g in by.values() if len(g) > 1])
bs = {}
for r in ok:
    bs.setdefault(r["sound_sha256"], []).append(r["n"])
print(f"different sounds after decoding: {len(bs)} of {len(ok)}; identical sound:", [g for g in bs.values() if len(g) > 1])
rep = [g[0] for g in bs.values()]
name = {r["n"]: r["name"] for r in ok}
print("one file inside another (normalised correlation at 8 kHz mono, best offset; and 3-second pieces of the shorter one found at >= 0.90):")
pairs = []
for a in rep:
    for b in rep:
        x, y = wave[a], wave[b]
        if a == b or len(x) > len(y) or (len(x) == len(y) and a > b):
            continue
        v, off = ncc(x, y)
        step, hits, offs = 3 * RATE, 0, []
        cuts = [x[i:i + step] for i in range(0, len(x) - step + 1, step)]
        cuts = [(i, c) for i, c in enumerate(cuts) if c.pow(2).mean().sqrt() > 0.003]
        for i, c in cuts:
            q, o = ncc(c, y)
            if q >= 0.90:
                hits += 1
                offs.append(round(o - 3 * i, 2))
        pairs.append(dict(short=a, long=b, ncc=round(v, 4), offset=round(off, 3), pieces=len(cuts), pieces_found=hits, offsets=offs))
pairs.sort(key=lambda d: (-d["pieces_found"] / max(d["pieces"], 1), -d["ncc"]))
for d in pairs:
    if d["pieces_found"] or d["ncc"] >= 0.3:
        print(f"  [{d['short']:02d}] {name[d['short']]} in [{d['long']:02d}] {name[d['long']]}: whole {d['ncc']:.4f} at {d['offset']:.3f} s; "
              f"pieces {d['pieces_found']} of {d['pieces']}, start shift {sorted(set(d['offsets']))[:12]}")
rest = [d for d in pairs if not (d["pieces_found"] or d["ncc"] >= 0.3)]
print(f"  the other {len(rest)} pairs: no piece found, whole-file correlation at most {max(d['ncc'] for d in rest):.4f}")

json.dump(dict(files=inv, same_bytes=list(by.values()), same_sound=list(bs.values()), pairs=pairs), open(os.path.join(HERE, "probe.json"), "w"), indent=1)
with open(os.path.join(HERE, "hashes.tsv"), "w") as h:
    h.write("n\tfile\tbytes\tsha256\tsha256_of_decoded_sound_s24le\turl\n")
    for r in ok:
        h.write(f"{r['n']}\t{r['name']}\t{r['bytes']}\t{r['sha256']}\t{r['sound_sha256']}\t{r['url']}\n")
