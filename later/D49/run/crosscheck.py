"""D49 cross-check. Shares no code with analyze.py, report.py or steer.py; the model is used through stock forward() and generate() only.

  nice -n 15 ~/Projects/daughter-eim1/.venv/bin/python crosscheck.py 2>/dev/null | tee crosscheck.txt

It writes pushed poems again the slow way, recounts the tables from the saved poems in plain Python, rebuilds the five arms of the sheet and
recounts the marks. It compares with what output.txt says."""
import gzip
import json
import math
import os
import re
import sys

sys.dont_write_bytecode = True
RUN = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(os.path.dirname(RUN))
sys.path.insert(0, LANE)
from tools.common import load  # noqa: E402

import torch  # noqa: E402

torch.set_grad_enabled(False)
m = load(threads=1)
out = open(os.path.join(RUN, "output.txt"), encoding="utf8").read()
bad = 0


def check(what, mine, theirs):
    global bad
    ok = mine == theirs
    bad += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {what}: {mine}" + ("" if ok else f"   output.txt: {theirs}"))


# ---------- rhyme rows, read straight from the table: undo the row mean, 1.00 is the largest value on the character's own row ----------
D = m.W["descriptors"][96:115]
MARKS = set("~＊。，？！\n ")
row = {}
for i, c in enumerate(m.vocab):
    if c not in MARKS and c not in "兒而耳二":
        row[c] = int(D[:, i].argmax())
rhymes = lambda a, b: a != b and a in row and b in row and row[a] == row[b]  # noqa: E731
END = set("~。？！\n")


def poems(name):
    with gzip.open(os.path.join(RUN, "cache", f"poems-{name}.tsv.gz"), "rt", encoding="utf8") as f:
        return {int(s): t.replace("⏎", "\n") for s, t in (ln.rstrip("\n").split("\t") for ln in f)}


B = re.search(r"50% or more: ([\d.]+)", out).group(1)
print(f"b* read from output.txt: {B}")


# ---------- 1. the push again, one forward() of the whole text per character ----------
def draw_odds(text_ids):
    lp = m.forward(torch.tensor(text_ids))[:, -1].clone()
    lp[:, 1] = -math.inf
    return torch.softmax(lp / 0.85, -1)


def slow(seed, b):
    g, h = torch.Generator().manual_seed(seed), torch.Generator().manual_seed(1_000_000_000 + seed)
    closers = [m.id[c] for c in "~。？！\n"]
    ids, before = [0], None                                     # before: the odds from which ids[-1] was drawn
    while len(ids) <= 80:
        odds = draw_odds([ids])[0]
        new = int(torch.multinomial(odds, 1, generator=g))
        text = m.decode(ids)
        ends = lines(text[1:] + "\n") if text[-1] not in MARKS else None
        if m.vocab[new] in END and ends and ends[-1][1] is not None:
            old = ends[-1][1]
            w = torch.tensor([float(before[i]) * (math.exp(b / 0.85) if rhymes(old, c) else 1.0) if c not in MARKS else 0.0
                              for i, c in enumerate(m.vocab)], dtype=torch.float64)
            cand = torch.topk(w, 128).indices.tolist()
            after = draw_odds([ids[:-1] + [c] for c in cand])
            full = torch.tensor([float(w[c]) * float(after[k, closers].sum()) for k, c in enumerate(cand)], dtype=torch.float64)
            k = int(torch.multinomial(full, 1, generator=h))
            if cand[k] != ids[-1]:
                ids[-1] = cand[k]
                new = closers[int(torch.multinomial(after[k, closers], 1, generator=h))]
        ids.append(new)
        before = odds
    return m.decode(ids)


def lines(text):
    """(line, end of the line before in the same stanza or None) for the finished lines of a text without its prompt"""
    got, cur, prev = [], "", None
    for c in text:
        if c in END:
            word = "".join(x for x in cur if x not in MARKS)
            if word:
                got.append((cur, prev, word[-1]))
                prev = word[-1]
            cur = ""
            if c == "~":
                prev = None
        else:
            cur += c
    return got


for b, name in ((0.0, "REDRAW"), (float(B), f"push-{B}"), (8.0, "push-8")):
    saved = poems(name)
    seeds = sorted(saved)[100:104]
    check(f"poems pushed with b = {b:g} written again the slow way, of 4", sum(slow(s, b) == saved[s] for s in seeds), 4)

for k in (2, 4):
    e, u = m.embed, m.unembed
    m.embed = e + (k - 1) * (m.W["input.meaning"][:, 96:115] @ D).T
    m.unembed = u + (k - 1) * (m.W["output.meaning"][:, 96:115] @ D).T
    saved = poems(f"turned-up-{k}")
    seeds = sorted(saved)[200:206]
    check(f"poems with the rhyme rows x{k} written again by generate(), of 6",
          sum(m.generate("~", 80, temperature=0.85, seed=s) == saved[s] for s in seeds), 6)
    m.embed, m.unembed = e, u


# ---------- 2. the tables from the saved poems ----------
def table(texts):
    n = hit = same = every = 0
    first, second = {}, {}
    for t in texts:
        seen = set()
        for _, a, b in lines(t[1:]):
            if a is None:
                continue
            every += 1
            if a == b:
                same += 1
                continue
            if (a, b) in seen or (b, a) in seen:
                continue
            seen.add((a, b))
            n += 1
            hit += rhymes(a, b)
            first[a] = first.get(a, 0) + 1
            second[b] = second.get(b, 0) + 1
    num = sum(x * y for a, x in first.items() for b, y in second.items() if rhymes(a, b))
    den = sum(x * y for a, x in first.items() for b, y in second.items() if a != b)
    big = sum(len({t[i:i + 2] for i in range(80)}) / 80 for t in texts) / len(texts)
    return dict(share=100 * hit / n, chance=100 * num / den, same=100 * same / every, pairs=n, db=big,
                ai=sum(t.count("愛你") for t in texts) / len(texts), mk=sum(t[1:].count("~") for t in texts) / len(texts))


def column(label, arm):
    """a cell of the S3 table"""
    head = next(ln for ln in out.splitlines() if ln.split() and ln.split()[0] == "STOCK" and "REDRAW" in ln).split()
    line = next(ln for ln in out.splitlines() if ln.startswith(label))
    return line[len(label):].split()[head.index(arm)]


rowsof = [("STOCK", "STOCK", "STOCK"), ("REDRAW", "REDRAW", "REDRAW")] + [
    (f"push-{b}", f"b = {b}", b) for b in ("0.5", "1", "2", "2.5", "3", "3.5", "4", "4.5", "5", "6", "8")]
for file, label, col in rowsof:
    t = table(list(poems(file).values()))
    r = re.search(rf"\n{re.escape(label)}\s+([\d.]+)% \[[\d., ]+\]\s+([\d.]+)%\s+[\d.]+%\s+[\d.]+%\s+([\d.]+)%\s+[\d.]+%\s+([\d,]+)", out)
    check(f"{label}: rhyme share, chance, same character, pairs", f"{t['share']:.1f} {t['chance']:.1f} {t['same']:.1f} {t['pairs']:,}", " ".join(r.groups()))
    check(f"{label}: distinct bigrams, 愛你, ~", f"{t['db']:.3f} {t['ai']:.3f} {t['mk']:.3f}",
          f"{column('distinct bigrams', col)} {column('愛你 per poem', col)} {column('~ per poem', col)}")
for k in (2, 4, 8):
    t = table(list(poems(f"turned-up-{k}").values()))
    r = re.search(rf"\nx{k}\s+([\d.]+)% \[[\d., ]+\]\s+([\d.]+)%\s+([\d.]+) \[", out)
    check(f"x{k}: rhyme share, chance, share / chance", f"{t['share']:.1f} {t['chance']:.1f} {t['share'] / t['chance']:.2f}", " ".join(r.groups()))


# ---------- 3. the arms of the sheet and the marks ----------
def pair_up(text, want):
    """the first couplet of a poem of the wanted kind (True rhymes, False does not, None whatever)"""
    ls, cur, before = [], "", None
    for c in text[1:]:
        if c in END:
            if any(x not in MARKS for x in cur):
                ls.append((cur.lstrip("， "), c, before))
            before = "~" if c == "~" else "line" if any(x not in MARKS for x in cur) else before
            if c == "~":
                before = "~"
            cur = ""
        else:
            cur += c
    for (a, ma, _), (b, mb, link) in zip(ls, ls[1:]):
        if link != "~" and len(a) == len(b) and 4 <= len(a) <= 7 and not (set(a + b) & MARKS) and len(set(a + b)) == 2 * len(a):
            if want is None or rhymes(a[-1], b[-1]) == want:
                return a + (ma if ma in "。？！" else "。") + b + (mb if mb in "。？！" else "。")
    return None


def fill(texts, want, n):
    got = []
    for t in texts:
        c = pair_up(t, want)
        if c and c not in got:
            got.append(c)
        if len(got) == n:
            break
    return got


stock_sets = []
for path in ("20261224-wave6-D47/poems-fresh-on.jsonl.gz", "20261224-wave5-D42/poems-on.jsonl.gz", "20261224-wave5-D42/poems-fresh-on.jsonl.gz"):
    with gzip.open(os.path.join(LANE, "runs", path), "rt", encoding="utf8") as f:
        stock_sets += [json.loads(ln) for ln in f]


def series(name):
    texts, k = [], 0
    while os.path.exists(os.path.join(RUN, "cache", f"poems-{name}-{k}.tsv.gz")):
        texts += list(poems(f"{name}-{k}").values())
        k += 1
    return texts


arms = {"LUCKY": fill(stock_sets, True, 200), "PUSHED": fill(series(f"sheet-pushed-{B}"), True, 200), "FORCED": fill(series("sheet-forced-8"), True, 100),
        "PLAIN": fill(stock_sets, False, 50), "TURNED UP": fill(list(poems("turned-up-4").values()), None, 50)}
with open(os.path.join(RUN, "sheet.txt"), encoding="utf8") as f:
    sheet = dict(ln.split() for ln in f if ln.strip())
with open(os.path.join(RUN, "ratings.txt"), encoding="utf8") as f:
    marks = {sheet[n]: int(r) for n, r, _ in (ln.split() for ln in f if ln.strip())}
check("the five arms together are the sheet", set(sheet.values()) == {c for v in arms.values() for c in v}, True)
for k, v in arms.items():
    r = [marks[c] for c in v]
    got = re.search(rf"\n{k}\s+(\d+) of (\d+) = ([\d.]+) \[[\d., ]+\]\s+(\d+)\s+(\d+)", out).groups()
    check(f"{k}: ready, of, share, almost, broken", (str(r.count(2)), str(len(r)), f"{r.count(2) / len(r):.3f}", str(r.count(1)), str(r.count(0))), got)
with open(os.path.join(RUN, "guess-sheet.txt"), encoding="utf8") as f:
    gs = dict(ln.split() for ln in f if ln.strip())
with open(os.path.join(RUN, "guess.txt"), encoding="utf8") as f:
    right = sum((g == "p") == (gs[n] in arms["PUSHED"]) for n, g, _ in (ln.split() for ln in f if ln.strip()))
check("guesses right", str(right), re.search(r"pushed or lucky: right (\d+) of", out).group(1))

# ---------- 4. does she join in: the stored odds, averaged the plain way ----------
for name, label in dict.fromkeys(((f"push-{B}", f"b = {B}"), ("push-8", "b = 8"))):
    r = torch.load(os.path.join(RUN, "cache", f"arm-{name}.pt"))
    texts = list(poems(name).values())
    picked = []
    per_poem = {}
    for i, (p, t, a, _, _) in enumerate(r["rec"].tolist()):
        per_poem.setdefault(p, []).append((t, i))
    for p, recs in per_poem.items():
        text = texts[p]
        for t, i in recs:
            past = lines(text[1:t] + "\n")                      # the poem up to the character before the line-end; the open line is closed for the count
            whole = text[1:t]
            open_line = whole[max(whole.rfind(c) for c in END) + 1:] if any(c in whole for c in END) else whole
            done = past[:-1] if any(x not in MARKS for x in open_line) else past
            ended = {e for _, _, e in done}
            stanza = text[:t][text[:t].rfind("~") + 1:]
            ends = [e for _, _, e in lines(stanza[:max((stanza.rfind(c) for c in "。？！\n"), default=-1) + 1])]
            if not ends or ends[-1] not in row:
                continue
            chain = set()
            for e in reversed(ends):
                if e in row and row[e] == row[ends[-1]]:
                    chain.add(e)
                else:
                    break
            if len(chain) >= 3:
                picked.append((p, i, row[ends[-1]], [m.id[c] for c in row if row[c] == row[ends[-1]] and c not in ended]))
    own = torch.zeros(len(picked), 384, dtype=torch.float64)
    for j, (_, i, _, _) in enumerate(picked):
        own[j, r["cand"][i].long()] = r["own"][i].double()
    act = sum(float(own[j, t].sum()) for j, (_, _, _, t) in enumerate(picked)) / len(picked)
    rw, pm = torch.tensor([x[2] for x in picked]), torch.tensor([x[0] for x in picked])
    ch = sum(float(own[(rw != q) & (pm != p)][:, t].sum(1).mean()) for p, _, q, t in picked) / len(picked)
    got = re.search(rf"\n{re.escape(label)}, three or more different characters on one row in a row: chance of another new one ([\d.]+)%, by chance ([\d.]+)%, "
                    r"lift ([\d.]+) \[[\d., ]+\] \(([\d,]+) line-ends\)", out).groups()
    check(f"{label}: odds of another new rhyme, chance, lift, line-ends", (f"{100 * act:.2f}", f"{100 * ch:.2f}", f"{act / ch:.2f}", f"{len(picked):,}"), got)

print("ALL PASS" if not bad else f"{bad} FAILED")
sys.exit(bool(bad))
