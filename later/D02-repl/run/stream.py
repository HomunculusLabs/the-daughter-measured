"""Incremental CPU reader for D02-repl. Only reads the stock tensors.

Each position sees a batch of pages. A history entry holds the keys actually used
(including the lag), the values/ids, and a half key to use at the next position.
Branching evaluates every possible last token without duplicating the history.
"""
from pathlib import Path
from math import sqrt
import json
import torch as t


def unit(x):
    return x * t.rsqrt((x * x).mean(dim=1, keepdim=True) + 1.e-6)


class Stream:
    def __init__(self, m):
        self.m = m
        self.w = m.W
        self.input = (self.w['input.word'].t() + self.w['descriptors'].t() @ self.w['input.meaning'].t()).contiguous()
        self.readout = self.w['output.word'] + self.w['output.meaning'] @ self.w['descriptors']
        self.width = m.c['width']
        assert (m.c['layers'], m.c['heads'], self.width, len(m.vocab)) == (2, 2, 128, 384)
        assert self.input.device.type == 'cpu' and self.input.dtype == t.float64

    @staticmethod
    def blank():
        return {name: None for name in ('00', '01', '10', '11', 'ptr')}

    def look(self, h, item, past, label, pos, vector, branch):
        """Compute attention for the last query only. No later positions exist."""
        if label == 'ptr':
            name, table = 'pointer.', 'position.2'
        else:
            name, table = f'layers.{label[0]}.heads.{label[1]}.', 'position.' + label[1]
        project = lambda suffix: h @ self.w[name + suffix].t()
        q = project('q')
        delayed, now = project('k').chunk(2, dim=1)
        if past is None:
            previous = t.zeros_like(delayed)
        else:
            old_k, old_v, previous = past
        here = t.cat((previous.expand_as(now), now), dim=1)
        val = project('v') if vector else item[:, None]
        if branch:
            # Counterfactual completions sharing ONE prefix, no pointer needed.
            assert vector and old_k.shape[0] == 1
            dots = t.cat((q @ old_k[0].t(), (q * here).sum(dim=1, keepdim=True)), dim=1)
            weights = (dots / sqrt(self.width) + self.w[table][pos, :pos+1]).softmax(1)
            mix = weights[:, :-1] @ old_v[0] + weights[:, -1:] * val
            return mix @ self.w[name + 'o'].t(), None
        keys, values = here.unsqueeze(1), val.unsqueeze(1)
        if pos:
            keys = t.cat((old_k, keys), dim=1)
            values = t.cat((old_v, values), dim=1)
        assert keys.shape[1] == pos + 1
        dots = t.bmm(keys, q.unsqueeze(2)).squeeze(2)
        raw = dots / sqrt(self.width) + self.w[table][pos, :pos+1]
        state = (keys, values, delayed)
        if not vector:
            return raw, state
        mix = t.bmm(raw.softmax(1)[:, None, :], values).squeeze(1)
        return mix @ self.w[name + 'o'].t(), state

    def step(self, item, past, pos, predict=True, branch=False):
        new = {}
        blocks, inputs = [], []
        x = self.input.index_select(0, item)
        for layer in range(2):
            h = unit(x)
            increments = []
            for head in range(2):
                label = f'{layer}{head}'
                delta, new[label] = self.look(h, item, past[label], label, pos, True, branch)
                increments.append(delta)
            x = x + (increments[0] + increments[1])
            inputs.append(unit(x))
            a = (inputs[-1] @ self.w[f'layers.{layer}.first'].t()).clamp_min(0.)
            blocks.append(a)
            if not predict and layer == 1:
                break
            x = x + a @ self.w[f'layers.{layer}.second'].t()
        logp = None
        if predict:
            h = unit(x)
            pointers, new['ptr'] = self.look(h, item, past['ptr'], 'ptr', pos, False, False)
            lex = h @ self.readout + self.w['bias'][pos]
            joint = t.cat((lex, pointers), 1).softmax(1)
            limit = lex.shape[1]
            probs = joint[:, :limit].clone()
            probs.scatter_add_(1, new['ptr'][1].squeeze(-1), joint[:, limit:])
            logp = probs.log()
        return new, t.cat(blocks, 1), t.cat(inputs, 1), logp


def stock(m, page):
    cache = {}
    lp = m.forward(page, cache)
    return t.cat([cache[f'layers.{l}.mlp'] for l in range(2)], dim=2), lp


def maxdiff(a, b):
    assert a.shape == b.shape
    return float((a - b).abs().max())


def natural(reader, tag, first, count, anchor, report, draws=80, final_input=False, keep_h=False):
    """Generate from weights, verifying every batch before using activations."""
    model = reader.m
    raw, measured, features = [], [], []
    da, dl = 0., 0.
    report(f'Generate {tag} seeds={first}..{first+count-1} poems={count} draws={draws} prompt=~ temperature=0.85 include_final={final_input}')
    for start in range(first, first + count, 32):
        batch = range(start, min(start+32, first + count))
        rng = [t.Generator().manual_seed(i) for i in batch]
        tokens = [t.full((len(batch),), model.id['~'], dtype=t.long)]
        history = reader.blank()
        signals, pre, logits = [], [], []
        for pos in range(draws + int(final_input)):
            history, a, h, lp = reader.step(tokens[-1], history, pos)
            signals.append(a)
            if keep_h:
                pre.append(h)
            logits.append(lp)
            if pos < draws:
                temp = lp / 0.85
                temp[:, 1] = -t.inf
                p = t.softmax(temp, 1)
                tokens.append(t.cat([t.multinomial(row, 1, generator=g) for row, g in zip(p, rng, strict=True)]))
        full = t.stack(tokens, 1)
        raw.append(full)
        assert not bool((full == 1).any())
        page = full[:, :len(signals)]
        original, original_log = stock(model, page)
        incremental = t.stack(signals, 1)
        da_batch, dl_batch = maxdiff(original, incremental), maxdiff(original_log, t.stack(logits, 1))
        assert da_batch < 1e-9 and dl_batch < 1e-9, (tag, start, da_batch, dl_batch)
        da, dl = max(da, da_batch), max(dl, dl_batch)
        measured.append(original if anchor else incremental)
        if keep_h:
            features.append(t.stack(pre, 1))
    raw = t.cat(raw)
    if anchor:
        selected = {'primary': [1, 2, 3], 'replication': [101], 'evening': [99]}[tag]
    else:
        selected = [first, first+count-1]
    for seed in selected:
        reference = model.generate('~', draws, temperature=0.85, seed=seed)
        assert model.decode(raw[seed-first].tolist()).encode('utf8') == reference.encode('utf8'), (seed, 'stock.generate')
    report(f'{tag} gate PASS stock.generate byte-identical seeds={selected}; all positions vs stock max_abs ReLU={da:.4e} logp={dl:.4e} readout={"stock cache" if anchor else "incremental"}')
    with Path(f'poems-{tag}.jsonl').open('w', encoding='utf8') as out:
        for i, ids in enumerate(raw.tolist(), first):
            print(json.dumps({'seed': i, 'text': model.decode(ids)}, ensure_ascii=False), file=out)
    return raw[:, :draws+int(final_input)].contiguous(), t.cat(measured), (t.cat(features) if keep_h else None)


def crossed(reader, tag, ids, natural_a, report):
    """Use histories of lengths 1..79 twice; only the last (substituted) row counts."""
    histories = reader.blank()
    x = ids[:158]
    assert x.shape == (158, 80)
    alphabet = t.arange(384, dtype=t.long)
    result = t.empty((158, 384, 256), dtype=t.float64)
    diag = spot = 0.
    checks = 0
    for length in range(1, 80):
        histories, _, _, _ = reader.step(x[:, length-1], histories, length-1, predict=False)
        for i in (length-1, length-1+79):
            path = {k: tuple(v[i:i+1] for v in state) for k, state in histories.items()}
            _, acts, _, _ = reader.step(alphabet, path, length, predict=False, branch=True)
            result[i] = acts
            err = maxdiff(acts[x[i, length]], natural_a[i, length])
            assert err < 1e-9, (i, 'diagonal', err)
            diag = max(diag, err)
            if length in (1, 10, 24, 40, 71, 79):
                probe = t.tensor([0, 1, 2, 6, 36, 259, 383])
                cards = t.cat((x[i, :length].expand(probe.numel(), -1), probe[:, None]), 1)
                answer = stock(reader.m, cards)[0][:, -1]
                err = maxdiff(acts[probe], answer)
                assert err < 1e-9, (i, 'forced stock', err)
                spot = max(spot, err)
                checks += len(probe)
    report(f'{tag} forced gate PASS prefixes=158 x ids=384 length=1..79 twice; diagonal max_abs={diag:.4e} stock substitutions={checks} max_abs={spot:.4e}')
    return alphabet.repeat(158), result.flatten(0, 1)
