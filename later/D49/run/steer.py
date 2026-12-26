"""D49 — the writer. Stock sampling, plus the step that takes a line-end back and pushes it towards a rhyme.

write(mod, seeds) equals mod.generate("~", 80, 0.85, seed) for many seeds at once.
write(mod, seeds, push=b) does the same, but every time she closes a line right after a Chinese character and the
stanza already has an earlier line, that character is taken back and chosen again with weight

    her chance of the character  x  her chance that the line ends right after it  x  exp(b / T) if it rhymes

(PREREG.md, route (a)). The model is only read.
"""
import torch

F64 = torch.float64
HEADS = [f"layers.{l}.heads.{h}" for l in range(2) for h in range(2)]
LEN, TEMP, WIDE = 80, 0.85, 128
HALF, ROOT = 64, 128 ** 0.5
CLOSERS, SIGNS = "~。？！\n", "~＊。，？！\n "


def norm(x):
    return x / (x.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()


def sampled(p, temp=TEMP):
    """What generate() draws from: unknown character off, then the temperature."""
    lp = p.log()
    lp[..., 1] = -torch.inf
    return (lp / temp).softmax(-1)


def rhyme_rows(vocab, sheet):
    """For every character the row of 96-114 on which D15's sheet gives it 1.00, or -1."""
    rows = torch.full((len(vocab),), -1)
    at = {c: i for i, c in enumerate(vocab)}
    with open(sheet, encoding="utf8") as f:
        for ln in f:
            if ln.startswith("# "):
                continue
            c = ln.rstrip("\n").split("\t")
            i = at[{"⏎": "\n", "␣": " "}.get(c[0], c[0])]
            for r, v in (x.split(":") for x in c[3].split()):
                if 96 <= int(r) <= 114 and float(v) == 1.0:
                    rows[i] = int(r)
    return rows


class Page:
    """Poems being written, with the keys and values of every character so far."""

    def __init__(self, mod, B, pointer=True):
        W, names = mod.W, HEADS + ["pointer"]
        self.pointer, self.B = pointer, B
        self.E, self.U, self.bias = mod.embed, mod.unembed.T.contiguous(), W["bias"]
        self.pos = [W[f"position.{i}"] for i in range(3)]
        self.Q = {n: W[n + ".q"].T.contiguous() for n in names}
        self.K = {n: W[n + ".k"].T.contiguous() for n in names}
        self.OV = {n: (W[n + ".o"] @ W[n + ".v"]).T.contiguous() for n in HEADS}
        self.F1 = [W[f"layers.{l}.first"].T.contiguous() for l in range(2)]
        self.F2 = [W[f"layers.{l}.second"].T.contiguous() for l in range(2)]
        self.ids, dt = torch.zeros(B, LEN + 1, dtype=torch.long), self.E.dtype      # 0 is ~, the prompt
        self.KEY = {n: torch.zeros(B, LEN, 128, dtype=dt) for n in names}
        self.VAL = {n: torch.zeros(B, LEN, 128, dtype=dt) for n in HEADS}
        self.BEFORE = {n: torch.zeros(B, LEN + 1, HALF, dtype=dt) for n in names}    # [t]: from the character before t

    def step(self, S, t, cand):
        """Put each candidate character (cand: poems x candidates) at place t of the poems S. Returns the odds of the next
        character, poems x candidates x 384, and what keep() has to store. Changes nothing."""
        new = {}

        def look(h, n, i):
            q, k = h @ self.Q[n], h @ self.K[n]
            own = (q[..., :HALF] * self.BEFORE[n][S, t][:, None]).sum(-1, keepdim=True) \
                + (q[..., HALF:] * k[..., HALF:]).sum(-1, keepdim=True)
            s = torch.cat([q @ self.KEY[n][S, :t].transpose(1, 2), own], -1)
            return k, s / ROOT + self.pos[i][t, :t + 1]

        x = self.E[cand]
        for l in range(2):
            h, add = norm(x), 0
            for i in range(2):
                n = f"layers.{l}.heads.{i}"
                k, s = look(h, n, i)
                a, v = s.softmax(-1), h @ self.OV[n]
                add = add + a[..., :t] @ self.VAL[n][S, :t] + a[..., t:] * v
                new[n] = (k, v)
            x = x + add
            x = x + (norm(x) @ self.F1[l]).relu() @ self.F2[l]
        x = norm(x)
        logits = x @ self.U + self.bias[t]
        k, s = look(x, "pointer", 2)
        new["pointer"] = (k, None)
        if not self.pointer:
            return logits.softmax(-1), new
        both = torch.cat([logits, s], -1).softmax(-1)
        p = both[..., :384].clone()
        p.scatter_add_(-1, self.ids[S, :t][:, None].expand(-1, cand.shape[1], -1), both[..., 384:384 + t])
        p.scatter_add_(-1, cand[..., None], both[..., -1:])
        return p, new

    def keep(self, S, t, new, pick):
        """Store place t of the poems S with their candidate number `pick`."""
        at = torch.arange(len(pick))
        for n, (k, v) in new.items():
            k = k[at, pick]
            self.KEY[n][S, t, :HALF] = self.BEFORE[n][S, t]
            self.KEY[n][S, t, HALF:] = k[:, HALF:]
            self.BEFORE[n][S, t + 1] = k[:, :HALF]
            if v is not None:
                self.VAL[n][S, t] = v[at, pick]


def ahead(page, S, t, chance, partners, push):
    """At place t of the poems S: the WIDE likeliest candidates (chance x bonus), her own weight for ending the line with each,
    the pushed weight, the odds of the next character after each, and what to store."""
    w = chance * torch.where(partners, torch.tensor(push / TEMP, dtype=F64).exp(), torch.tensor(1.0, dtype=F64))
    cand = w.topk(WIDE, dim=1).indices
    p, new = page.step(S, t, cand)
    q = sampled(p)
    close = q[..., page.closers].sum(-1)
    return cand, chance.gather(1, cand) * close, w.gather(1, cand) * close, p, q, new


def write(mod, seeds, partners, push=None, pointer=True, watch=False, batch=100):
    """partners: 384 x 384, True where two characters rhyme. push None: nothing is taken back (watch=True still looks).
    Returns ids, her log-probability of every character she wrote (temperature 1), and one record per line-end that has a
    line before it: poem, place, end of the line before, first choice, final choice; with watch also candidates and her own odds."""
    closers = torch.tensor([mod.id[c] for c in CLOSERS])
    is_close = torch.zeros(384, dtype=torch.bool)
    is_close[closers] = True
    is_word = torch.tensor([c not in SIGNS for c in mod.vocab])
    out = dict(ids=[], lp=[], rec=[], cand=[], own=[])
    for start in range(0, len(seeds), batch):
        part = seeds[start:start + batch]
        B, every = len(part), slice(None)
        page = Page(mod, B, pointer)
        page.closers = closers
        gens = [torch.Generator().manual_seed(s) for s in part]
        again = [torch.Generator().manual_seed(1_000_000_000 + s) for s in part]
        prev, last = [-1] * B, [-1] * B                 # end of the line before; last Chinese character of the open line
        lp, before, p_before = torch.zeros(B, LEN, dtype=F64), None, None
        for t in range(LEN):
            p, new = page.step(every, t, page.ids[:, t:t + 1])
            page.keep(every, t, new, torch.zeros(B, dtype=torch.long))
            p = p[:, 0]
            q = sampled(p)
            for b in range(B):
                page.ids[b, t + 1] = torch.multinomial(q[b], 1, generator=gens[b])
            lp[:, t] = p.gather(1, page.ids[:, t + 1:t + 2])[:, 0].log()
            here, nxt = page.ids[:, t].tolist(), page.ids[:, t + 1].tolist()
            S = [b for b in range(B) if is_close[nxt[b]] and is_word[here[b]] and prev[b] >= 0]
            if S and (push is not None or watch):
                Si = torch.tensor(S)
                mates = partners[torch.tensor([prev[b] for b in S])]
                cand, own, pushed, pc, qc, new = ahead(page, Si, t, before[Si] * is_word, mates, push or 0.0)
                for s, b in enumerate(S):
                    first = here[b]
                    if push is not None:
                        k = int(torch.multinomial(pushed[s], 1, generator=again[b]))
                        c = int(cand[s, k])
                        if c != first:
                            e = int(closers[torch.multinomial(qc[s, k, closers], 1, generator=again[b])])
                            page.ids[b, t], page.ids[b, t + 1] = c, e
                            page.keep(Si[s:s + 1], t, {n: (x[s:s + 1], None if v is None else v[s:s + 1]) for n, (x, v) in new.items()},
                                      torch.tensor([k]))
                            lp[b, t - 1], lp[b, t] = p_before[b, c].log(), pc[s, k, e].log()
                            here[b], nxt[b] = c, e
                    out["rec"].append((start + b, t, prev[b], first, here[b]))
                if watch:
                    out["cand"].append(cand.to(torch.int16))
                    out["own"].append((own / own.sum(1, keepdim=True)).to(torch.float32))
            for b in range(B):
                if is_word[here[b]]:
                    last[b] = here[b]
                if is_close[nxt[b]]:
                    if last[b] >= 0:
                        prev[b], last[b] = last[b], -1
                    if nxt[b] == 0:
                        prev[b] = -1
            before, p_before = q, p
        out["ids"].append(page.ids)
        out["lp"].append(lp)
    res = dict(ids=torch.cat(out["ids"]), lp=torch.cat(out["lp"]), rec=torch.tensor(out["rec"], dtype=torch.long).reshape(-1, 5))
    if watch:
        res["cand"], res["own"] = torch.cat(out["cand"]), torch.cat(out["own"])
    return res


def every_odds(mod, ids, places, batch=100, pointer=True):
    """Her own odds of ending the line with each character, all 376 looked at, at given line-ends of finished poems.
    places: (poem, place) in the order the rows of the result should have."""
    closers = torch.tensor([mod.id[c] for c in CLOSERS])
    words = torch.tensor([i for i, c in enumerate(mod.vocab) if c not in SIGNS])
    out, by = torch.zeros(len(places), 384), {}
    for i, (p, t) in enumerate(places):
        by.setdefault(p, {})[t] = i
    todo = sorted(by)
    for start in range(0, len(todo), batch):
        part = todo[start:start + batch]
        page, every, before = Page(mod, len(part), pointer), slice(None), None
        page.ids = ids[part].clone()
        for t in range(LEN):
            S = [b for b, p in enumerate(part) if t in by[p]]
            if S:
                Si = torch.tensor(S)
                p, _ = page.step(Si, t, words.expand(len(S), -1))
                own = before[Si][:, words] * sampled(p)[..., closers].sum(-1)
                own = own / own.sum(1, keepdim=True)
                for s, b in enumerate(S):
                    out[by[part[b]][t], words] = own[s].float()
            p, new = page.step(every, t, page.ids[:, t:t + 1])
            page.keep(every, t, new, torch.zeros(len(part), dtype=torch.long))
            before = sampled(p[:, 0])
    return out
