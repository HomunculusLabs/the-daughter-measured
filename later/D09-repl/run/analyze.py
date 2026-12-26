"""D09-repl. Run with the campaign's dpy analyze.py, from this directory.

The reference is only used to anchor, load weights, and check the independent reader.
No earlier experiment code or output is opened. Plain CPU PyTorch and stdlib.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import csv
import hashlib
import math
import os
import random
import statistics
import time
import traceback
from collections import Counter, defaultdict
from datetime import datetime

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'tools'))
from common import load, WDIR

MODEL = Path(WDIR) / 'model.safetensors'
REG = HERE / 'PREREG.md'
WEIGHT_SHA = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
REG_SHA = '28023e1d892de988c22ec9a52f3d4493912bdc4a2ecaadbe99b9270833341411'
N, FIRST, BATCH = 2048, 1709257101, 32
T, START, TEMP = 80, 20, 0.85
R = 4096
F64 = torch.float64
BUCKETS = [(0, 0), (1, 1), (2, 2), (3, 5), (6, 10), (11, T-1)]
LABELS = ['0', '1', '2', '3-5', '6-10', '11+']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def log(*args):
    print(*args, file=out, flush=True)
    print(*args, flush=True)


def require(flag, explanation):
    if not flag:
        raise RuntimeError(explanation)


def verdict(near, unif, rho):
    if 1/1.25 <= near / unif <= 1.25 and abs(rho) < 0.30:
        return 'NO STRUCTURE'
    return ('REFUTED', 'PARTIALLY SUPPORTED', 'SUPPORTED')[int(near >= 0.50) + int(rho >= 0.70)]


def ordinal(xs):
    return [(sum(y < x for y in xs) + (1 + xs.count(x))/2) for x in xs]


def rowstr(seq, spec='.3f'):
    return ' '.join(format(x, spec) for x in seq)


def anchor(model):
    """First path: generated strings, stock cache, scalar lists of successor slots."""
    log('\nPHASE 1  original runs/20261224-wave1-D09  stock 24 poems, seeds 1..24, ~ + 80, temperature 0.85')
    log('t=20..79; j=0..t; k=t-j; any j>=1 such that x[j-1]=x[t] is a match.')
    P = model.W['position.2']
    b = []
    for k in range(21):
        diag = P.diagonal(-k).tolist()
        require(min(diag) == max(diag), 'position.2 not constant along a diagonal')
        b.append(diag[0])
    table = '/'.join(f'{v:+.2f}' for v in b[:4])
    log('position.2 k=0..3', table)
    log('tied k=0,2', b[0] == b[2])
    P = P.tolist()
    n = near = bare_near = stable = correct = bare_correct = 0
    many = most = bare_many = bare_most = 0
    mass_k = [0.] * T
    freq = [0] * T
    all_budgets, chances, near_chances = [], [], []
    yes_budget, no_budget, gaps, counts = [], [], [], []
    maxerr = 0.
    for seed in range(1, 25):
        s = model.generate('~', T, temperature=TEMP, seed=seed)
        ids = model.encode(s)
        require(len(ids) == T+1 and 1 not in ids and ids[0] == 0, 'stock sample')
        x = torch.tensor([ids[:-1]])
        cache = {}
        model.forward(x, cache=cache)
        full = cache['copy'][0]
        if seed <= 3:
            for t in range(T):
                prefix_cache = {}
                model.forward(x[:, :t+1], cache=prefix_cache)
                err = (prefix_cache['copy'][0, -1] - full[t, :t+1]).abs().max().item()
                maxerr = max(maxerr, err)
        lookup = defaultdict(list)
        for t, row in enumerate(full.tolist()):
            active = row[:t+1]
            budget = sum(active)
            all_budgets.append(budget)
            token = ids[t]
            if t >= START:
                n += 1
                naked = [math.log(p)-bias for p, bias in zip(active, P[t])]
                winner = active.index(max(active))
                other = naked.index(max(naked))
                near += (t-winner <= 2)
                bare_near += (t-other <= 2)
                stable += (winner == other)
                near_chances.append(3/(t+1))
                freq[t-winner] += 1
                for k, p in enumerate(reversed(active)):
                    mass_k[k] += p
                matches = lookup[token]
                if matches:
                    c = len(matches)
                    counts.append(c)
                    yes_budget.append(budget)
                    chances.append(c/(t+1))
                    correct += (winner in matches)
                    bare_correct += (other in matches)
                    if c > 1:
                        many += (winner in matches)
                        most += (winner == matches[-1])
                        bare_many += (other in matches)
                        bare_most += (other == matches[-1])
                    a = sum(naked[j] for j in matches)
                    gaps.append(a/c - (sum(naked)-a)/(t+1-c))
                else:
                    no_budget.append(budget)
            lookup[token].append(t+1)
    eligible = len(chances)
    hist = [sum(freq[i:j+1]) for i, j in BUCKETS]
    frac = [sum(mass_k[i:j+1])/sum(mass_k) for i, j in BUCKETS]
    rho = statistics.correlation(ordinal(b), ordinal(mass_k[:21]))
    unif = statistics.fmean(near_chances)
    old = verdict(near/n, unif, rho)
    log(f'prefix check seeds 1..3 (max abs copy difference) {maxerr:.3g}, limit 1e-9')
    log(f'rows {len(all_budgets)} all, mean budget {statistics.fmean(all_budgets):.3f}; primary {n}')
    log(f'eligible {eligible}/{n} = {eligible/n:.3f}; top match {correct}/{eligible} = {correct/eligible:.3f}; uniform {statistics.fmean(chances):.3f}; no-table {bare_correct}/{eligible} = {bare_correct/eligible:.3f}')
    log(f'near k<=2 {near}/{n} = {near/n:.3f}, uniform {unif:.3f}, no-table {bare_near/n:.3f}, top unchanged {stable/n:.3f}')
    log(f'Spearman k=0..20 {rho:.3f}; bars near 0.50 and rho 0.70; original rule {old}')
    log('bins', *LABELS)
    log('argmax counts', *hist)
    log('argmax shares', rowstr([x/n for x in hist]))
    log('pooled copy mass shares', rowstr(frac))
    log(f'budget given match {statistics.fmean(yes_budget):.3f}; none {statistics.fmean(no_budget):.3f}')
    log(f'newest | multiple and hit: stock {most}/{many} = {most/many:.3f}; no-table {bare_most}/{bare_many} = {bare_most/bare_many:.3f}')
    log(f'content advantage over within-row nonmatches (nats): weighted by match {statistics.fmean(gaps, weights=counts):+.2f}; weighted by query {statistics.fmean(gaps):+.2f}')
    checks = {
        'prefix': maxerr <= 1e-9,
        'all rows': len(all_budgets) == 1920,
        'budget': f'{statistics.fmean(all_budgets):.3f}' == '0.261',
        'bias': table == '+0.39/+0.70/+0.39/+0.21',
        'rows': n == 1440,
        'eligible': eligible == 1032,
        'hits': correct == 834,
        'match': f'{correct/eligible:.3f}' == '0.808',
        'chance': f'{statistics.fmean(chances):.3f}' == '0.095',
        'content-only hit': f'{bare_correct/eligible:.3f}' == '0.855',
        'near': f'{near/n:.3f}' == '0.208',
        'near uniform': f'{unif:.3f}' == '0.068',
        'near content': f'{bare_near/n:.3f}' == '0.077',
        'unchanged': f'{stable/n:.3f}' == '0.603',
        'rho': f'{rho:.3f}' == '0.698',
        'old rule': old == 'REFUTED',
        'argmax histogram': hist == [29,62,209,432,222,486],
        'mass histogram': rowstr(frac) == '0.009 0.032 0.092 0.182 0.158 0.528',
    }
    failed = [k for k, ok in checks.items() if not ok]
    log(f'ANCHOR gates {sum(checks.values())}/{len(checks)}', 'PASS' if not failed else f'FAILED: {failed}')
    return not failed


class StreamingReader:
    """Second path: incremental, batch-leading row vectors. No calls to stock methods.

    Each key projection fills two slots of the history: its right part belongs to
    today's slot and its left part to tomorrow's. The left part at slot 0 is zero.
    Project values all the way back to residual space *before* averaging them.
    """
    def __init__(self, W):
        features = W['descriptors'].T
        self.lookup = W['input.word'].T + features @ W['input.meaning'].T
        self.readout = W['output.word'] + W['output.meaning'] @ W['descriptors']
        self.bias = W['bias']
        self.width = self.lookup.shape[1]
        self.half = self.width // 2
        self.scale = math.sqrt(self.width)
        self.layers = []
        for level in range(2):
            layer = f'layers.{level}.'
            heads = []
            for which in range(2):
                prefix = layer + f'heads.{which}.'
                qk = torch.cat([W[prefix+'q'], W[prefix+'k']]).T.contiguous()
                vo = W[prefix+'v'].T @ W[prefix+'o'].T
                heads.append((qk, vo, W[f'position.{which}']))
            self.layers.append((heads, W[layer+'first'].T, W[layer+'second'].T))
        self.pointer = torch.cat((W['pointer.q'], W['pointer.k'])).T.contiguous()
        self.pos = W['position.2']

    @staticmethod
    def unit(y):
        return y * torch.rsqrt(1e-6 + (y*y).mean(dim=1, keepdim=True))

    def project(self, z, matrix, bank, t):
        q, k = (z @ matrix).chunk(2, dim=1)
        h = self.half
        bank[:, t, h:] = k[:, h:]
        if t+1 < T:
            bank[:, t+1, :h] = k[:, :h]
        return q.unsqueeze(1), bank[:, :t+1, :].transpose(1, 2)

    def run(self, seeds=None, fixed=None):
        if fixed is None:
            n = len(seeds)
            generators = [torch.Generator(device='cpu').manual_seed(s) for s in seeds]
            tokens = torch.zeros((n, T+1), dtype=torch.long)
        else:
            n = len(fixed)
            tokens = fixed
        keys = torch.zeros((5, n, T, self.width), dtype=F64)
        values = torch.empty((4, n, T, self.width), dtype=F64)
        copy = torch.zeros((n, T, T), dtype=F64)
        left, right = torch.zeros_like(copy), torch.zeros_like(copy)
        next_p = torch.empty((n, T, self.lookup.shape[0]), dtype=F64)
        for t in range(T):
            z = self.lookup.index_select(0, tokens[:, t])
            for layer, (heads, w1, w2) in enumerate(self.layers):
                r = self.unit(z)
                for wh, (qk, vo, pos) in enumerate(heads):
                    a = 2*layer + wh
                    query, history = self.project(r, qk, keys[a], t)
                    values[a, :, t] = r @ vo
                    weights = (torch.bmm(query, history)/self.scale + pos[t, :t+1]).softmax(2)
                    z = z + torch.bmm(weights, values[a, :, :t+1]).squeeze(1)
                z = z + torch.relu(self.unit(z) @ w1) @ w2
            y = self.unit(z)
            q, mem = self.project(y, self.pointer, keys[4], t)
            h = self.half
            # Split explicitly to keep separately testable shifted and current terms.
            l = torch.bmm(q[:, :, :h], mem[:, :h]).squeeze(1) / self.scale
            r = torch.bmm(q[:, :, h:], mem[:, h:]).squeeze(1) / self.scale
            left[:, t, :t+1], right[:, t, :t+1] = l, r
            ptr = l + r + self.pos[t, :t+1]
            vocab = y @ self.readout + self.bias[t]
            joint = torch.cat((vocab, ptr), dim=1).softmax(1)
            words, slots = joint.split([vocab.shape[1], t+1], dim=1)
            copy[:, t, :t+1] = slots
            dist = words.scatter_add(1, tokens[:, :t+1], slots)
            next_p[:, t] = dist
            if fixed is None:
                lp = dist.log() / TEMP
                lp[:, 1] = -torch.inf
                probs = lp.softmax(1)
                tokens[:, t+1] = torch.cat([torch.multinomial(p, 1, generator=g)
                                            for p, g in zip(probs, generators)])
        return tokens, copy, next_p, left, right


class OracleChecks:
    def __init__(self, model):
        self.stock = model
        self.worst = [0., 0.]
        self.bad = self.nrows = self.samples = 0

    def check(self, bundle, seeds=None):
        tokens, copy, probs, _, _ = bundle
        cache = {}
        p = self.stock.forward(tokens[:, :T], cache=cache).exp()
        a = cache['copy']
        for i, err in enumerate(((copy-a).abs().max().item(), (p-probs).abs().max().item())):
            require(math.isfinite(err) and err <= 1e-9, f'oracle mismatch {i}: {err}')
            self.worst[i] = max(self.worst[i], err)
        self.bad += (copy.argmax(-1) != a.argmax(-1)).sum().item()
        self.nrows += a.shape[0]*T
        require(self.bad == 0, 'stock vs reader top slot')
        if seeds is not None:
            for k, seed in enumerate(seeds):
                if self.samples == 8:
                    break
                stock = self.stock.generate('~', T, temperature=TEMP, seed=seed)
                require(self.stock.encode(stock) == tokens[k].tolist(), f'sample mismatch {seed}')
                self.samples += 1

    def show(self, name):
        log(f'{name} oracle PASS: {self.samples} full samples vs stock generate; {self.nrows} rows vs stock forward: max |copy| error {self.worst[0]:.3g}, max |P(next)| error {self.worst[1]:.3g}, top slot disagreements {self.bad}')


class Replay:
    """Cross-poem conditional expectation and list-based alignment checks."""
    def __init__(self):
        self.bank = defaultdict(Counter)
        self.test = []
        self.checked = 0

    def collect(self, seeds, x, win, m, hit):
        for seed, page, winners, num, success in zip(seeds, x.tolist(), win.tolist(), m.tolist(), hit.tolist()):
            donor = seed < FIRST + N//2
            totals = dict(eligible=0, covered=0, own=0, replay=0.)
            for t, j in enumerate(winners, START):
                possible = [i+1 for i in range(t) if page[i] == page[t]]
                require(len(possible) == num[t-START] and (j in possible) == success[t-START], 'list vs mask disagreement')
                self.checked += 1
                if not possible:
                    continue
                key = (t, page[t], len(possible))
                if donor:
                    self.bank[key][j] += 1
                    continue
                totals['eligible'] += 1
                if key in self.bank:
                    distribution = self.bank[key]
                    totals['covered'] += 1
                    totals['own'] += int(j in possible)
                    totals['replay'] += sum(distribution[p] for p in possible) / distribution.total()
            if not donor:
                self.test.append(totals)


def chinese(ch):
    return '\u4e00' <= ch <= '\u9fff'


def natural(bundle, P, seeds, han, replay):
    """One vector of sums per poem. No row-wise bootstrap or poem-mean substitution."""
    tokens, c, _, L, Rterm = bundle
    x = tokens[:, :T]
    time_index = torch.arange(START, T)
    slot = torch.arange(T)
    k = time_index[:, None] - slot[None, :]
    valid = k >= 0
    mass = c[:, START:]
    bias = P[START:T, :T]
    left, right = L[:, START:], Rterm[:, START:]
    def masked(s):
        return s.masked_fill(~valid, -torch.inf)
    naked = left + right
    winners = masked(naked + bias).argmax(-1)
    require(torch.equal(winners, mass.argmax(-1)), 'raw-score winner vs probability winner')
    only_content = masked(naked).argmax(-1)
    matches = torch.zeros_like(mass, dtype=torch.bool)
    matches[:, :, 1:] = x[:, START:, None] == x[:, None, :-1]
    matches &= valid
    m = matches.sum(-1)
    eligible = m > 0
    def hit(indices):
        return matches.gather(-1, indices.unsqueeze(-1)).squeeze(-1)
    good = hit(winners)
    replay.collect(seeds, x, winners, m, good)
    newest = (slot * matches).amax(-1)
    sole_far = (m == 1) & han[x[:, START:]] & (time_index-newest >= 11)
    cjk = eligible & han[x[:, START:]]
    chance = m.double()/(time_index+1)
    delta = time_index-winners
    rows = torch.ones_like(chance)
    budget = mass.sum(-1)
    bg = ((naked*(valid & ~matches)).sum(-1) / (time_index+1-m))
    advantage = (naked*matches).sum(-1)/m.clamp_min(1) - bg
    bare_good = hit(only_content)
    sums = dict(rows=rows, eligible=eligible, hit=good, uniform=chance,
                near=delta<=2, nearU=rows*3/(time_index+1),
                same=winners==only_content, nearBare=time_index-only_content<=2,
                hitBare=bare_good, hitNoShift=hit(masked(right+bias).argmax(-1)),
                hitNoCurrent=hit(masked(left+bias).argmax(-1)),
                hitPos=hit(masked(bias).argmax(-1).expand_as(winners)),
                multi=good & (m>=2), newest=good & (m>=2) & (newest==winners),
                bareMulti=bare_good & (m>=2), bareNewest=bare_good & (m>=2) & (newest==only_content),
                cjk=cjk, cjkHit=cjk & good, cjkUniform=chance*cjk,
                far=sole_far, farHit=good & sole_far, farUniform=sole_far*chance,
                bEligible=budget*eligible, bOther=budget*~eligible, bTotal=budget,
                nMatches=m, gapQuery=advantage*eligible, gapMatch=advantage*m)
    for i, (lo, hi) in enumerate(BUCKETS):
        sums[f'win_{i}'] = (delta>=lo) & (delta<=hi)
        sums[f'mass_{i}'] = (mass*((k>=lo) & (k<=hi))).sum(-1)
    for off in range(21):
        sums[f'k_{off}'] = mass[:, time_index-START, time_index-off]
    return {name: a.double().sum(1) for name, a in sums.items()}


def choose_pairs(prefix, seed, vocab):
    counts = Counter(prefix)
    starts = [i for i in range(T-2) if (T-1)-(i+1) >= 11
              and all(counts[w] == 1 and chinese(vocab[w]) for w in prefix[i:i+2])]
    random.Random(9093001+seed).shuffle(starts)
    chosen = []
    for i in starts:
        if all(abs(i-other)>1 for other in chosen):
            chosen.append(i)
            if len(chosen) == 4:
                return chosen
    return []


def trials(reader, oracle, pages, seeds, vocab):
    """Use identical old slots on four queries; C,D are unrelated repeats, not novel words."""
    tests, result = [], []
    for seed, page in zip(seeds, pages.tolist()):
        prefix = page[:T-1]
        ix = choose_pairs(prefix, seed, vocab)
        if ix:
            tests.append((seed, prefix, ix))
    for s in range(0, len(tests), BATCH//4):
        group = tests[s:s+BATCH//4]
        batch = torch.tensor([prefix+[prefix[i]] for _, prefix, ix in group for i in ix])
        bundle = reader.run(fixed=batch)
        oracle.check(bundle)
        _, copy, _, left, right = bundle
        scores = left[:, -1] + right[:, -1] + reader.pos[T-1, :T]
        require(torch.equal(scores.argmax(1), copy[:, -1].argmax(1)), 'trial top check')
        for (seed, prefix, ix), logits in zip(group, scores.view(-1, 4, T)):
            j, k = ix[0]+1, ix[1]+1
            require(len({prefix[i+d] for i in ix for d in (0,1)}) == 8, 'nonunique trial tokens')
            require(all(T-1-(i+1)>=11 for i in ix), 'near trial')
            a, b, c, d = (logits[:, j] - logits[:, k]).tolist()
            wins = logits.argmax(-1).tolist()
            result.append(dict(seed=seed, jA=j, jB=k, jC=ix[2]+1, jD=ix[3]+1,
                               winnerA=wins[0], winnerB=wins[1], winnerC=wins[2], winnerD=wins[3],
                               diffA=a, diffB=b, diffC=c, diffD=d,
                               switch=int(a>0 and b<0), sham=int(c>0 and d<0),
                               margin=(a-b)/2, shamMargin=(c-d)/2,
                               both=int(wins[:2]==[j,k]), shamBoth=int(wins[2:]==[j,k]),
                               ties=sum(w==0 for w in (a,b,c,d)), n=1))
    return result


def tsv(name, records):
    with (HERE / name).open('w', encoding='utf8', newline='') as f:
        if records:
            writer = csv.DictWriter(f, fieldnames=list(records[0]), delimiter='\t', lineterminator='\n')
            writer.writeheader()
            writer.writerows(records)
    log(f'{name} rows={len(records)}, sha256={sha(HERE/name)}')


def bootstrap(sums, seed):
    """Exact counts in a resample; the first row is the original estimate."""
    vals = torch.stack(list(sums.values()), dim=1).double()
    n = len(vals)
    rng = torch.Generator().manual_seed(seed)
    resampled = [vals.sum(0, keepdim=True)]
    for _ in range(R//128):
        pick = torch.randint(n, (128,n), generator=rng)
        weights = torch.zeros((128,n), dtype=F64)
        weights.scatter_add_(1, pick, torch.ones_like(weights))
        resampled.append(weights @ vals)
    return dict(zip(sums, torch.cat(resampled).T))


def from_records(records, seed, names):
    return bootstrap({name: torch.tensor([r[name] for r in records], dtype=F64) for name in names}, seed)


def ci(label, data):
    if not torch.isfinite(data).all():
        log(f'{label}: undefined denominator in original or bootstrap')
        return (float(data[0]), math.nan, math.nan)
    lo, hi = torch.quantile(data[1:], torch.tensor([0.025, 0.975], dtype=F64)).tolist()
    point = float(data[0])
    log(f'{label}: {point:.5f} [{lo:.5f}, {hi:.5f}]')
    return point, lo, hi


def rankcorr(mass, bias):
    def centered(values):
        pairdiff = values[..., :, None] - values[..., None, :]
        # Centered average rank: (number smaller - number larger) / 2.
        return pairdiff.sign().sum(-1)*0.5
    x, y = centered(mass), centered(bias)
    return (x*y).sum(1) / ((x*x).sum(1)*(y*y).sum()).sqrt()


def report_natural(sums, pos):
    s = bootstrap(sums, 9094001)
    rows, e, hits = s['rows'], s['eligible'], s['hit']
    require(rows[0] == N*(T-START), 'bad natural row count')
    require(torch.equal(sum(s[f'win_{j}'] for j in range(6)), rows), 'histogram coverage')
    require(torch.allclose(sum(s[f'mass_{j}'] for j in range(6)), s['bTotal'], atol=1e-9, rtol=1e-10), 'mass accounting')
    log(f'\nNatural queries: {int(rows[0])}; eligible {int(e[0])}; hits {int(hits[0])}')
    log(f'Poem bootstrap 95% percentile intervals; draws={R}; RNG 9094001 natural, 9094002 replay, 9094003 swaps.')
    ci('eligible fraction', e/rows)
    stock, low, high = ci('top match | eligible', hits/e)
    chance, _, _ = ci('uniform | eligible', s['uniform']/e)
    _, lift, _ = ci('stock minus uniform', (hits-s['uniform'])/e)
    log(f'fresh minus D09 0.808 = {stock-0.808:+.5f}; tolerance 0.030 (entire interval)')
    log(f'fresh uniform minus 0.095 = {chance-0.095:+.5f}; tolerance 0.020 (point)')
    log('Alternatives | eligible, same pages; shifted = earlier character part of key; current = target slot part.')
    for key, label in [('hitPos','position only'), ('hitBare','without position.2'),
                       ('hitNoShift','without shifted half'), ('hitNoCurrent','without current half')]:
        ci(label, s[key]/e)
    ci('stock minus no-shift', (hits-s['hitNoShift'])/e)
    ci('stock minus no-current', (hits-s['hitNoCurrent'])/e)
    for prefix, label in [('cjk', 'Chinese cue'), ('far', 'Chinese cue, sole prior match, k>=11')]:
        log(f"{label}: {int(s[prefix+'Hit'][0])}/{int(s[prefix][0])}")
        ci('  stock', s[prefix+'Hit']/s[prefix])
        ci('  uniform', s[prefix+'Uniform']/s[prefix])
    ci('mean joint copy budget with match', s['bEligible']/e)
    ci('mean joint copy budget without match', s['bOther']/(rows-e))
    ci('match advantage (nats, match weighted)', s['gapMatch']/s['nMatches'])
    ci('match advantage (nats, query weighted)', s['gapQuery']/e)
    ci('newest | multi and hit', s['newest']/s['multi'])
    ci('newest | multi and no-table hit', s['bareNewest']/s['bareMulti'])
    log('\nFresh D09 offset tests on ALL primary rows')
    near, _, near_hi = ci('near k<=2', s['near']/rows)
    unif, _, _ = ci('uniform near', s['nearU']/rows)
    ci('near without position.2', s['nearBare']/rows)
    ci('winner unchanged without position.2', s['same']/rows)
    bias = pos[:21, 0]
    mass = torch.stack([s[f'k_{k}']/rows for k in range(21)], dim=1)
    rhos = rankcorr(mass, bias)
    rho, _, _ = ci('Spearman k=0..20', rhos)
    ci('Spearman k=2..20', rankcorr(mass[:, 2:], bias[2:]))
    log(f'bootstrap fraction rho >=0.70: {(rhos[1:]>=0.70).double().mean().item():.5f}')
    log(f'old offset rule on fresh sample: {verdict(near, unif, rho)} (near >=0.50: {near>=0.50}, rho >=0.70: {rho>=0.70})')
    log('offset | top count | top fraction | pooled copy fraction')
    for j, label in enumerate(LABELS):
        count = s[f'win_{j}'][0]
        log(f"{label:5} {int(count):8} {count/rows[0]:.5f} {s[f'mass_{j}'][0]/s['bTotal'][0]:.5f}")
    log('k=0..20 bias:', rowstr(bias.tolist(), '+.5f'))
    log('k=0..20 mean joint copy:', rowstr(mass[0].tolist(), '.6f'))
    log(f'table peak k={int(bias.argmax())}; mass peak among these k={int(mass[0].argmax())}')
    return {'fresh_hit_band': low >= 0.808-0.030 and high <= 0.808+0.030,
            'fresh_chance_band': abs(chance-0.095) <= 0.020,
            'no_near_majority': near_hi < 0.50}, lift


def report_replay(replay):
    log('\nControl 1: previous winners from 1024 other poems matched exactly on (t, cue, m).')
    require(len(replay.test) == N//2, 'donor/test split')
    log(f'{len(replay.bank)} donor cells. Intervals conditional on fixed donors.')
    s = from_records(replay.test, 9094002, ['eligible','covered','own','replay'])
    total = s['covered']
    log(f"test eligible {int(s['eligible'][0])}, covered {int(total[0])}, stock hits in covered {int(s['own'][0])}")
    coverage, _, _ = ci('coverage', total/s['eligible'])
    ci('own on covered', s['own']/total)
    ci('replayed on covered', s['replay']/total)
    _, low, _ = ci('own minus replay', (s['own']-s['replay'])/total)
    return {'replay_coverage>=0.60': coverage>=0.60, 'replay_gap_low>0.35': low>0.35}


def report_trials(data):
    log('\nControl 2: counterfactual t=79, one trial per accepted prefix; 4 disjoint Chinese singleton pairs, k>=11.')
    log('Shuffle RNG Python Random(9093001 + poem seed); compare the same a and b slots for all four cues.')
    log(f'trials {len(data)} of {N}; excluded {N-len(data)}')
    if not data:
        return {'trial_n>=300': False, 'switch_gap_low>0.30': False}
    s = from_records(data, 9094003, ['n','switch','sham','margin','shamMargin','both','shamBoth','ties'])
    n = s['n']
    log(f"direct switches {int(s['switch'][0])}; sham {int(s['sham'][0])}; ties {int(s['ties'][0])}")
    log(f"both globally win {int(s['both'][0])}; sham both globally win {int(s['shamBoth'][0])}")
    ci('A→a and B→b (pair switch)', s['switch']/n)
    ci('C→a and D→b (unrelated sham)', s['sham']/n)
    _, low, _ = ci('paired switch minus sham', (s['switch']-s['sham'])/n)
    ci('symmetric direct margin, nats', s['margin']/n)
    ci('symmetric sham margin, nats', s['shamMargin']/n)
    ci('both hits against all 80 slots', s['both']/n)
    ci('sham both hits against all 80 slots', s['shamBoth']/n)
    return {'trial_n>=300': len(data)>=300, 'switch_gap_low>0.30': low>0.30}


def fresh(model):
    log(f'\nPHASE 2  fresh {N} poems, seeds {FIRST}..{FIRST+N-1}, batch {BATCH}, ~ + {T}, temperature {TEMP}')
    log('Independent incremental reader; separate per-poem generators. D09 original code/data not imported.')
    reader = StreamingReader(model.W)
    han = torch.tensor([chinese(ch) for ch in model.vocab])
    check, control_check = OracleChecks(model), OracleChecks(model)
    replay = Replay()
    pieces = defaultdict(list)
    controlled = []
    sample_sha = hashlib.sha256()
    for start in range(FIRST, FIRST+N, BATCH):
        seeds = range(start, min(FIRST+N,start+BATCH))
        bundle = reader.run(seeds=seeds)
        check.check(bundle, seeds)
        pages = bundle[0]
        require(not (pages==1).any(), 'unknown sampled')
        for row in pages.tolist():
            sample_sha.update(''.join(model.vocab[i] for i in row).encode('utf8'))
        sums = natural(bundle, reader.pos, seeds, han, replay)
        for name, values in sums.items():
            pieces[name].append(values)
        controlled.extend(trials(reader, control_check, pages, seeds, model.vocab))
        if (start+BATCH-FIRST)%512 == 0:
            log(f'fresh processed: {start+BATCH-FIRST}/{N}')
    require(check.samples == 8 and check.nrows == N*T, 'insufficient oracle checks')
    require(control_check.nrows == len(controlled)*4*T, 'insufficient trial checks')
    require(replay.checked == N*(T-START), 'insufficient list checks')
    check.show('natural')
    control_check.show('teacher-forced')
    log(f'raw winner vs mass and tensor mask vs list checks PASS, {replay.checked} primary rows')
    log(f'concatenated fresh texts UTF-8 sha256={sample_sha.hexdigest()}')
    u = {k: torch.cat(v) for k,v in pieces.items()}
    tsv('poem-sums.tsv', [dict(seed=FIRST+i, **{k:v[i].item() for k,v in u.items()}) for i in range(N)])
    tsv('replay.tsv', [dict(seed=FIRST+N//2+i, **row) for i,row in enumerate(replay.test)])
    tsv('cue-trials.tsv', controlled)
    gates, lift = report_natural(u, reader.pos)
    gates.update(report_replay(replay))
    gates.update(report_trials(controlled))
    log('\nRegistered induction gates, separate from original offset verdict:')
    for key, ok in gates.items():
        log(key, 'PASS' if ok else 'MISS')
    log(f'PASS {sum(gates.values())}/{len(gates)}; fresh hit-minus-uniform lower bound positive: {lift>0}')
    if not lift > 0:
        return 'FAILED'
    return 'REPLICATED' if all(gates.values()) else 'PARTIALLY'


@torch.inference_mode()
def run():
    t0 = time.monotonic()
    log('D09-repl | Daughter EIM-1 | runner-astra |', datetime.now().astimezone().isoformat(timespec='seconds'))
    log('run', HERE.name, '| source run 20261224-wave1-D09')
    log('analyze.py sha256', sha(Path(__file__)))
    log('PREREG.md start sha256', sha(REG))
    log('model.safetensors start sha256', sha(MODEL))
    log('config.json sha256', sha(MODEL.with_name('config.json')))
    require(sha(REG)==REG_SHA and sha(MODEL)==WEIGHT_SHA, 'pre hash')
    model = load(threads=1)
    log('torch', torch.__version__, 'threads', torch.get_num_threads(), 'nice', os.nice(0), 'dtype', model.embed.dtype, 'device', model.embed.device)
    require(torch.get_num_threads()==1 and model.embed.dtype==F64 and model.embed.device.type=='cpu', 'execution mode')
    require(all(x.device.type=='cpu' for x in model.W.values()), 'non-cpu tensor')
    result = 'FAILED'
    try:
        if anchor(model):
            result = fresh(model)
        poem = model.generate('~', T, temperature=TEMP, seed=20261225)
        (HERE/'poem.txt').write_text(poem, encoding='utf8')
        log('ritual poem seed 20261225 (outside samples) sha256', sha(HERE/'poem.txt'))
    finally:
        end_model, end_reg = sha(MODEL), sha(REG)
        log('model.safetensors end sha256', end_model)
        log('PREREG.md end sha256', end_reg)
        require(end_reg==REG_SHA and end_model==WEIGHT_SHA, 'post hash')
        log('Integrity PASS: weights and preregistration unchanged')
    log(f'elapsed {time.monotonic()-t0:.1f} s; deviations: none')
    log('D09-repl VERDICT:', result)


if __name__ == '__main__':
    require(Path.cwd().resolve()==HERE, 'run inside this run directory')
    with (HERE/'output.txt').open('w', encoding='utf8', buffering=1) as out:
        try:
            run()
        except Exception:
            log(traceback.format_exc())
            log('D09-repl interrupted; no valid fresh verdict')
            raise
