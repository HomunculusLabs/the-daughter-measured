"""Unit-level read specificity, without model dependencies beyond torch."""
import csv
from pathlib import Path
import torch as t

CLASSES = ('silent', 'detector', 'undersampled', 'context', 'multi', 'broad')
CASES = ((126, '見'), (95, '還'), (70, '是'), (85, '我'), (128+64, '聽'))


def label(vocab, i):
    return {' ': '␣', '\n': '⏎'}.get(vocab[i], vocab[i])


def uid(j):
    return f'L{j//128} n{j%128}'


def rate(k, n):
    return k / n if n else 0.


def prf(h, f, n, total):
    return rate(h, f), rate(h, n), rate(f-h, total-n)


class Census:
    def __init__(self, x, z, frac=0.10):
        nobs, units = z.shape
        assert x.shape == (nobs,) and z.dtype == t.float64
        assert t.isfinite(z).all() and z.min() >= 0
        n = t.bincount(x, minlength=384)
        self.n = n
        self.size = nobs
        self.observed = int(n.count_nonzero())
        self.eligible = int((n >= 5).sum())
        assert self.eligible > 0 and nobs > self.observed
        self.peak = z.amax(0)
        fire = z > self.peak * frac
        self.fired = fire.long().sum(0)
        freq = t.zeros((384, units), dtype=t.long)
        sums = t.zeros_like(freq, dtype=t.float64)
        # Bounded temporary allocations even for the planted bank of 384 sensors.
        for ii, ff, zz in zip(x.split(2048), fire.split(2048), z.split(2048), strict=True):
            freq.index_add_(0, ii, ff.long())
            sums.index_add_(0, ii, zz)
        self.hits = freq
        assert t.equal(freq.sum(0), self.fired) and (freq <= n[:, None]).all()
        means = sums / n.clamp_min(1)[:, None]
        # Total residual SS via the orthogonal decomposition onto indicator columns.
        ss = (z * z).sum(0)
        total = ss - sums.sum(0).square()/nobs
        residual = ss - (means*sums).sum(0)
        self.eps = t.where(total > 0, 1 - (residual / (nobs-self.observed))/(total / (nobs-1)), 0.)
        self.means = means
        self.favourite = means.masked_fill(n[:, None] < 5, -t.inf).argmax(0)
        max_hits, self.lead = freq.max(0)
        top_n = n[self.lead]
        ok_p = (10*max_hits >= 9*self.fired) & (self.fired > 0)
        ok_r = (10*max_hits >= 9*top_n) & (top_n > 0)
        ordered = freq.sort(dim=0, descending=True).values
        self.k90 = (10*ordered.cumsum(0) < 9*self.fired).sum(0) + (self.fired > 0).long()
        self.strict = ok_p & ok_r & (top_n >= 5) & (self.favourite == self.lead)
        is_high = (10*freq >= 9*n[:, None]) & (n[:, None] >= 5)
        low_fp = 20*(self.fired - freq) <= (nobs - n[:, None])
        self.loose = (is_high.sum(0) == 1) & (is_high & low_fp).any(0)
        self.loose_id = is_high.long().argmax(0)
        self.groups = t.full((units,), 5, dtype=t.long)
        self.groups[self.k90 <= 10] = 4
        self.groups[(self.eps < 0.5) | (ok_p & ~ok_r)] = 3
        self.groups[ok_p & ok_r & (top_n < 5)] = 2
        self.groups[self.strict] = 1
        self.groups[self.peak == 0] = 0
        self.count = int(self.strict.sum())
        self.nloose = int(self.loose.sum())
        self.joint = freq.double() / t.maximum(n[:, None], self.fired).clamp_min(1)
        self.joint[n < 5] = -1
        self.best, self.best_id = self.joint.max(0)
        self.mix = [t.bincount(g, minlength=len(CLASSES)).tolist() for g in self.groups.split(128)]

    def pair(self, u, c):
        return prf(int(self.hits[c, u]), int(self.fired[u]), int(self.n[c]), self.size)

    def check_strict(self, x, z):
        # Independent unit-by-unit calculation: start with firing indices instead of
        # a position x unit table and group sums. Any qualifying target is unique.
        counts = t.bincount(x, minlength=384)
        detected = []
        for k, col in enumerate(z.t().contiguous()):
            where = t.nonzero(col > 0.1*float(col.max())).flatten()
            if not len(where):
                continue
            test = t.bincount(x[where], minlength=384)
            hits, c = map(int, test.max(dim=0))
            support = int(counts[c])
            if support < 5 or hits / max(support, len(where)) < .9:
                continue
            fav = max((i for i in range(384) if counts[i] >= 5), key=lambda i: float(col[x == i].mean()))
            if fav == c:
                detected.append(k)
        assert detected == self.strict.nonzero().flatten().tolist()

    def describe(self, tag, m, report):
        name = lambda c: label(m.vocab, c)
        total = t.bincount(self.groups, minlength=6).tolist()
        report(f'{tag} positions={self.size} observed={self.observed} eligible={self.eligible}/384 ineligible={384-self.eligible} unseen={384-self.observed} strict={self.count}/256 loose={self.nloose}/256')
        report(f'{tag} classes silent detector undersampled context multi broad | L0={self.mix[0]} L1={self.mix[1]} all={total}')
        j = int(self.best.argmax())
        c = int(self.best_id[j])
        p, r, fpr = self.pair(j, c)
        report(f'{tag} max min(P,R)={float(self.best[j]):.6f} {uid(j)}:{name(c)} precision={p:.6f} recall={r:.6f} FPR={fpr:.6f} hits={int(self.hits[c,j])} support={int(self.n[c])} fires={int(self.fired[j])}')
        for j, char in CASES:
            c = m.id[char]
            p, r, fpr = self.pair(j, c)
            fav = int(self.favourite[j])
            top = int(self.lead[j])
            report(f'{tag} {uid(j)}:{char} n={int(self.n[c])} hits={int(self.hits[c,j])} fires={int(self.fired[j])} P={p:.6f} R={r:.6f} ({p:.2f}/{r:.2f}) share={100*p:.2f}% FPR={fpr:.6f} mean_favourite={name(fav)} modal_fire={name(top)} K90={int(self.k90[j])} {CLASSES[self.groups[j]]}')
        for which, flags, what in (('strict', self.strict, self.lead), ('loose', self.loose, self.loose_id)):
            winners = [uid(j)+':'+name(int(what[j])) for j in flags.nonzero().flatten().tolist()]
            report(f'{tag} {which} winners: '+(', '.join(winners) or 'none'))
        with Path(f'census-{tag}.tsv').open('w', newline='', encoding='utf8') as f:
            rows = csv.writer(f, delimiter='\t', lineterminator='\n')
            rows.writerow('layer neuron class peak fires modal_id top_char n_top hits precision recall fp_rate K90 eps2 pref_char best_joint_char best_min_PR loose_char'.split())
            for j in range(self.groups.numel()):
                c = int(self.lead[j])
                rows.writerow([j//128,j%128,CLASSES[self.groups[j]],float(self.peak[j]),int(self.fired[j]),c,name(c),int(self.n[c]),int(self.hits[c,j]),*self.pair(j,c),int(self.k90[j]),float(self.eps[j]),name(int(self.favourite[j])),name(int(self.best_id[j])),float(self.best[j]),name(int(self.loose_id[j])) if self.loose[j] else '-'])


def shortcut(x, z, h, seed, tag, report):
    """Shortcut: three hottest positions per poem have the same id, all positive."""
    def score(response):
        v, pos = response.topk(3, dim=1)
        y = t.gather(x[:, :, None].expand(-1, -1, response.size(2)), 1, pos)
        return int(((y.amax(1) == y.amin(1)) & (v[:, 2] > 0)).sum())
    gen = t.Generator().manual_seed(seed)
    real, null = [], []
    for zi, hi in zip(z.chunk(2, 2), h.chunk(2, 2), strict=True):
        real.append(score(zi))
        gaussian = t.randn((1024, 128), generator=gen, dtype=t.float64)
        null.append(score((hi @ gaussian.t()).relu()))
    rden, nden = x.shape[0]*256, x.shape[0]*2048
    report(f'{tag} top-3 poems={x.shape[0]} inputs={x.shape[1]} real L0/L1={real} {sum(real)}/{rden} ({100*sum(real)/rden:.1f}%); Gaussian L0/L1={null} {sum(null)}/{nden} ({100*sum(null)/nden:.1f}%) rng={seed}')
    return real, null


def upper_set(x, a, n):
    """All useful thresholds at once. For an id, only cuts ending at one of its
    own hits need testing: adding just false alarms cannot improve the score.
    Rank denominators always include the whole last tie, not an arbitrary prefix.
    """
    present = a > 0
    if not present.any():
        return None
    heights, rank = a[present].sort(descending=True)
    types = x[present][rank]
    totals = t.searchsorted(-heights, -heights, right=True)
    by_type = types.argsort(stable=True)
    block_n = t.bincount(types, minlength=len(n))
    offset = block_n.cumsum(0) - block_n
    hits = t.empty_like(types)
    hits[by_type] = t.arange(1, len(types)+1) - offset[types[by_type]]
    support = n[types]
    values = hits.double() / t.maximum(support, totals)
    values[support < 5] = -1
    best = float(values.max())
    if best < 0:
        return None
    tied = values == best
    f = int(totals[tied].min())
    c = int(types[tied & (totals == f)].min())
    low = float(heights[f]) if f < len(types) else 0.
    high = float(heights[f-1])
    # Compare with >= to retain a high endpoint even for adjacent floats.
    cut = (low + high)*0.5
    if cut <= low:
        cut = high
    hit = int((types[:f] == c).sum())
    assert hit / max(f, int(n[c])) == best
    return c, cut, hit, f, int(n[c])


def passes(row):
    return bool(row and 10 * row[2] >= 9 * max(row[3], row[4]))


def sweep(x, z, tag, vocab, report):
    n = t.bincount(x, minlength=384)
    selections = [upper_set(x, col, n) for col in z.t().contiguous()]
    winners = {i: s for i, s in enumerate(selections) if passes(s)}
    detail = [f'{uid(j)}:{label(vocab, r[0])}' for j, r in winners.items()]
    report(f'{tag} any-cut in-sample={len(winners)}/256 '+(', '.join(detail) or 'none'))
    with Path(f'cuts-{tag}.tsv').open('w', newline='', encoding='utf8') as f:
        rows = csv.writer(f, delimiter='\t', lineterminator='\n')
        rows.writerow('layer neuron target id threshold_ge hits fires support P R FPR passes'.split())
        for j, s in enumerate(selections):
            if s:
                c, cut, h, ff, nn = s
                rows.writerow([j//128, j%128, label(vocab,c), *s, *prf(h,ff,nn,len(x)), int(passes(s))])
    if winners:
        for j, (c, cut, h, f, nn) in winners.items():
            fired = z[:, j] >= cut
            assert int(fired.sum()) == f and int((x[fired] == c).sum()) == h
    return winners


def transfer(winners, x, z, tag, vocab, report):
    raw, adjusted = [], []
    for j, (c, cut, hh, ff, nn) in winners.items():
        fired = z[:, j] >= cut
        h, f, n = int((x[fired] == c).sum()), int(fired.sum()), int((x == c).sum())
        p, r, fpr = prf(h, f, n, len(x))
        balanced_p = rate(r, r+383*fpr)
        ok = n >= 5 and passes((c, cut, h, f, n))
        # Exact version: recall/(recall + 383 FPR) >= .9.
        ok_adj = n >= 5 and 10*h >= 9*n and h*(len(x)-n) >= 9*383*(f-h)*n
        name = f'{uid(j)}:{label(vocab,c)}'
        if ok:
            raw.append(name)
        if ok_adj:
            adjusted.append(name)
        report(f'{tag} {name} cut>={cut:.9f} fit={hh}/{ff}/{nn} test hits={h} fires={f} n={n} P={p:.6f} R={r:.6f} FPR={fpr:.8f} P_at_1/384={balanced_p:.6f} pass={ok} prior_pass={ok_adj}')
    report(f'{tag} frozen transfer={len(raw)}/{len(winners)} candidates ({len(raw)}/256 units): '+(', '.join(raw) or 'none')+f'; prior-only={len(adjusted)}/{len(winners)}')
    return raw, adjusted
