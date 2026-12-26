"""Phase 2. No D66 imports, code or output files. CPU, all inputs read-only.

1) Read F32 bytes with struct; log semiring prefix/suffix path sums;
2) new Monte Carlo draws and analytic stratified tail bounds;
3) model-free local comparison and pseudo-tag controls.
"""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import accumulate, combinations, combinations_with_replacement, product
import csv
import json
import math
import random
import struct

ALPHA = 0.05 / 96
FOCAL = '妳她姊妹女姐'


def read_raw(folder):
    lex = json.loads((folder / 'config.json').read_text())['vocab']
    assert len(lex) == len(set(lex)) == 384
    with (folder / 'model.safetensors').open('rb') as fd:
        size, = struct.unpack('<Q', fd.read(8))
        header = json.loads(fd.read(size))

        def matrix(key):
            info = header[key]
            i, j = info['data_offsets']
            assert info['dtype'] == 'F32' and info['shape'] == [128, 384]
            assert j-i == math.prod(info['shape']) * 4
            fd.seek(8+size+i)
            return list(struct.iter_unpack('<384f', fd.read(j-i)))

        b = matrix('bias')
        assert len(set(b)) == 1
        odds = [math.exp(x - min(b[0])) for x in b[0]]
        err = max(abs(z-round(z)) for z in odds)
        assert err < .02
        t = [round(z)-1 for z in odds]
        assert sum(t) == 57330 and t[0] == 1689 and lex[0] == '~'
        assert {c for c,v in zip(lex,t) if not v} == set('貓幸')
        tags = []
        for row in matrix('descriptors')[:96]:
            off = min(row)
            assert all(x == off or x-off > .1 for x in row)
            tags.append(frozenset(i for i, x in enumerate(row) if x > off+.1))
    han = [i for i, c in enumerate(lex) if '\u4e00' <= c <= '\u9fff']
    assert len(han) == 376
    print(f'raw F32: bias identical rows={len(b)}, max rounding error={err:.9g}, T={sum(t)} ~={t[0]} 貓=幸=0; {len(han)} Han')
    return lex, t, tags, han


@dataclass(frozen=True)
class Marginal:
    # Each triple is (5th percentile, median, 95th percentile).
    post: tuple
    omitted: tuple
    pr_low: float
    pr_high: float


def grid():
    states = list(map(float, range(1,101)))
    while states[-1] < 20000:
        states.append(1.01 * states[-1])
    return states


def add_logs(x,y):
    if y > x:
        x,y = y,x
    return x if y == -math.inf else x + math.log1p(math.exp(y-x))


def channel(v,s,f):
    # Integrate the core on the side where the normal cdf is small; avoid
    # subtracting numbers near 1. The extra channels are on opposite sides.
    # D66's stress factor multiplies both variance terms, not the sd.
    sd = math.sqrt(f*(.0575*s + (.0522*s)**2))
    z = abs(v-s)
    inv = 1/(math.sqrt(2)*sd)
    core = .5 * (math.erfc((z-.5)*inv) - math.erfc((z+.5)*inv))
    lower = .123/s if s > v else 0.
    upper = .014/s if s < v <= 2*s else 0.
    return (1-.123-.014)*core + lower + upper, lower, upper


def percentiles(weight, states):
    cut = iter((.05, .5, .95))
    target = next(cut)
    acc = 0
    out = []
    tot = math.fsum(weight)
    assert tot > 0
    for w, s in zip(weight, states):
        acc += w
        while acc >= target*tot:
            out.append(s)
            if len(out)==3:
                return tuple(out)
            target = next(cut)
    raise ArithmeticError('cdf did not close')


def estimate(counts, states, factor=1):
    """Log sums of monotone paths to either side of site i, excluding i.

    L[i,s] sums paths ending at >=s immediately to the left, R[i,s] sums
    paths starting at <=s on the right. Add the local prior to get a cavity;
    tilt by any channel to obtain the posterior of S and of that channel.
    """
    lp = [math.log(max(.01,1/s)) for s in states]
    @lru_cache(None)
    def probs(y):
        return tuple(zip(*(channel(y,s,factor) for s in states)))
    @lru_cache(None)
    def site(y):
        return [a+math.log(z) if z else -math.inf for a,z in zip(lp,probs(y)[0])]
    unit = [0.]*len(states)
    prefix = [unit]
    for y in counts[:-1]:
        x = (a+b for a,b in zip(reversed(prefix[-1]),reversed(site(y))))
        prefix.append(list(accumulate(x,add_logs))[::-1])
    tail = unit
    result = []
    for y, left in zip(reversed(counts),reversed(prefix)):
        logs = [a+b+c for a,b,c in zip(lp,left,tail)]
        peak = max(logs)
        prior = [math.exp(w-peak) for w in logs]
        mass, low, high = probs(y)
        post = [a*b for a,b in zip(prior,mass)]
        den = math.fsum(post)
        def ratio(channel_mass):
            return math.fsum(a*b for a,b in zip(prior,channel_mass))/den
        result.append(Marginal(percentiles(post,states), percentiles(prior,states), ratio(low),ratio(high)))
        tail = list(accumulate((a+b for a,b in zip(tail,site(y))),add_logs))
    return result[::-1]


def brute_check():
    states = list(range(1,7))
    t = [5,2,4,0,2]
    fitted = estimate(t,states)
    paths = list(combinations_with_replacement(range(len(states)),len(t)))
    worst = 0
    for i,d in enumerate(fitted):
        omit = [0.]*len(states)
        actual = [0.]*len(states)
        a=b=0.
        for path in paths:
            seq = [states[h] for h in reversed(path)]
            pos = seq[i]-1
            w = math.prod(channel(y,k,1)[0] for j,(k,y) in enumerate(zip(seq,t)) if i!=j) / math.prod(seq)
            omit[pos] += w
            total,low,high = channel(t[i],seq[i],1)
            actual[pos] += w*total
            a += w*low
            b += w*high
        assert d.post == percentiles(actual,states) and d.omitted == percentiles(omit,states)
        worst = max(worst,abs(a/sum(actual)-d.pr_low),abs(b/sum(actual)-d.pr_high))
    print(f'path enumeration: {len(paths)} paths; all quantiles equal; max channel error {worst:.4g}')
    assert worst < 1e-12


def classify(base, stress):
    if base.omitted[2] > base.omitted[0]*1.5:
        return 'WIDE'
    for text,a,b in (('DEFICIT',base.pr_low,stress.pr_low), ('EXCESS',base.pr_high,stress.pr_high)):
        if a >= .9:
            return text + (' solid' if b>=.9 else ' likely')
        if a >= .5:
            return text.lower()+'?'
    return 'in line'


def partition(ids, reference=None):
    # D66 eighths are of ordered, eligible Han. Freeze BEFORE removing
    # any tag. Supplying range(384) instead gives raw-id sensitivity.
    reference = sorted(ids if reference is None else reference)
    which = set(ids)
    assert which.issubset(reference)
    splits = [round(len(reference)*i/8) for i in range(9)]
    return [[i for i in reference[a:b] if i in which] for a,b in zip(splits,splits[1:])]


def rows(ids, tags):
    universe = set(ids)
    return {r: sorted(a & universe) for r,a in enumerate(tags) if len(a & universe)>=3}


def joint_hard_tail(spec, hits):
    """Integer coefficients of the product of hypergeometric generating functions."""
    coef = [1]
    total = 1
    for N,marked,k in spec:
        if not k:
            continue
        total *= math.comb(N,k)
        new = [0]*(len(coef)+k)
        for j in range(max(0,k+marked-N),min(k,marked)+1):
            w = math.comb(marked,j)*math.comb(N-marked,k-j)
            for h,x in enumerate(coef):
                new[h+j] += x*w
        coef = new
    assert sum(coef)==total
    return sum(coef[hits:])/total


def hard_tail(ids, group, flags, reference=None):
    tag = set(group)
    hit = len(tag & flags)
    spec = [(len(s),len(flags.intersection(s)),len(tag.intersection(s))) for s in partition(ids,reference)]
    assert sum(k for n,m,k in spec)==len(tag)
    return hit, joint_hard_tail(spec, hit)


def soft_bounds(ids, group, scores, scale=8192, reference=None):
    """Bound P(sum sampled >= observed), keeping exact integer multiplicities.

    For each item charge floor(scale*(1-p)); the unrounded charge for a
    sample of size k lies in [sum, sum+k). D is the exact observed total
    cost times scale, computed using binary ratios. Subsets at integer cost
    <=floor(D)-k surely count; >floor(D) surely do not count. The observed
    subset itself counts. Subsets with costs higher than floor(D) never
    need storage. Pack integer polynomial coefficients into bit fields
    large enough for every partially built polynomial (no carries).
    """
    group = set(group)
    costs = {i:scale*(1-Fraction.from_float(scores[i])) for i in ids}
    threshold = math.floor(sum(costs[i] for i in group))
    assert all(0 <= w <= scale for w in costs.values())
    pools = [(s,len(group.intersection(s))) for s in partition(ids,reference) if group.intersection(s)]
    assert sum(k for s,k in pools)==len(group)
    den = math.prod(math.comb(len(s),k) for s,k in pools)
    capacity = math.prod(max(math.comb(len(s),j) for j in range(k+1)) for s,k in pools)
    width = capacity.bit_length()
    mask = (1 << (width*(threshold+1)))-1
    coeff = 1
    for s,k in pools:
        poly = [coeff] + [0]*k
        for m,i in enumerate(s):
            step = math.floor(costs[i]) * width
            for j in range(min(k,m+1),0,-1):
                poly[j] += (poly[j-1]<<step) & mask
        coeff = poly[k]
    # 2**width == 1 modulo 2**width - 1.
    # In the one case where capacity fills all bits, sum fields directly.
    def collapse(x):
        mod = (1<<width)-1
        if mod > den:
            return x % mod
        result = 0
        while x:
            result += x & mod
            x >>= width
        return result
    upper = collapse(coeff)
    ptr = max(0,threshold+1-len(group))*width
    lower = collapse(coeff & ((1<<ptr)-1))
    # Count the observed set if the sufficient condition did not include it.
    if sum(math.floor(costs[i]) for i in group) > threshold-len(group):
        lower += 1
    assert 1<=lower<=upper<=den
    return lower/den,upper/den,lower,upper,den


def validate_tails():
    ids = [0,1,2,3,4,5,48,49,50,51,52]
    group = {0,2,4,48,49}
    scores = {i: ((i*127)%23)/23 for i in ids}
    flags = {i for i,v in scores.items() if v>.45}
    combos = [set(a+b) for a,b in product(combinations(ids[:6],3),combinations(ids[6:],2))]
    target = sum(Fraction(scores[i]) for i in group)
    exact = sum(sum(Fraction(scores[i]) for i in x) >= target for x in combos)
    _,_,lo,hi,den = soft_bounds(ids, group, scores, 512, range(384))
    assert lo<=exact<=hi and den == len(combos)
    exact_h = sum(len(x & flags) >= len(group & flags) for x in combos)
    assert hard_tail(ids,group,flags,range(384))[1] == exact_h/den
    print(f'tail enumeration: soft {lo} <= {exact} <= {hi} of {den}, hard {exact_h}/{den} matches')


def fresh(ids, tags, metrics, seed, count=400000, reference=None):
    """Share whole permutations across tags and channels. Distinct 53-bit
    random keys in each eighth produce a uniform ranking. Matrix membership
    sums are equivalent to means since k is fixed per row."""
    import torch
    rng = torch.Generator().manual_seed(seed)
    pool = [s for s in partition(ids,reference) if s]
    order = sum(pool,[])
    assert len(set(order))==len(ids)
    dtype = torch.float64
    values = torch.tensor([[stat[i] for i in order] for stat in metrics],dtype=dtype)
    tests = rows(ids,tags)
    matrix = torch.tensor([[int(i in tags[r]) for r in tests] for i in order],dtype=dtype)
    obs = values @ matrix
    n_tail = torch.zeros_like(obs,dtype=torch.int64)
    for start in range(0,count,2048):
        batch = min(count-start,2048)
        parts = []
        offset = 0
        for s in pool:
            keys = torch.rand((batch,len(s)),generator=rng,dtype=dtype)
            key,idx = keys.sort(dim=1)
            assert not torch.any(key[:,1:]==key[:,:-1])
            parts.append(idx + offset)
            offset += len(s)
        perm = torch.cat(parts,dim=1)
        scores = values[:,perm] @ matrix
        n_tail += (scores >= obs[:,None,:] - 1e-12).sum(dim=1)
    result = []
    for side,hits in enumerate(n_tail.tolist()):
        result.append({r: ((h+1)/(count+1), h, float(obs[side,j])/len(tests[r])) for j,(r,h) in enumerate(zip(tests,hits))})
    return result


def local_design(han):
    around = {}
    for j,i in enumerate(han):
        start = max(0,min(j-5,len(han)-11))
        around[i] = [q for q in han[start:start+11] if q!=i]
        assert len(around[i]) == 10
    return around


def local_flags(t, around):
    hits = set()
    for i,ring in around.items():
        nb = sorted(t[j] for j in ring)
        # 4*(T_i+1/2) <= 3*((T[4]+T[5])/2+1/2)
        if 8*t[i]+4 <= 3*(nb[4]+nb[5]+1):
            hits.add(i)
    return hits


def pseudo_tags(t, han, group, design, n=4000, seed=6602503, reference=None):
    rng = random.Random(seed)
    spec = [(pool,len(set(pool).intersection(group))) for pool in partition(han, reference)]
    base = local_flags(t,design)
    outcomes = Counter()
    avg_hits = Counter()
    for _ in range(n):
        tag = [i for pool,k in spec for i in rng.sample(pool,k)]
        lesion = rng.sample(tag,6)
        for num in (4,3,2):
            vals = t.copy()
            for i in lesion:
                vals[i] = num*t[i]//4
            flags = local_flags(vals,design) if num<4 else base
            hits,p = hard_tail(han,tag,flags, reference)
            outcomes[num] += int(p<ALPHA)
            avg_hits[num] += hits
    print(f'local calibration: matched pseudo-tags seed={seed}, n={n}, per-eighth sizes={[k for s,k in spec]}, synthetic perturbation applies to 6 members')
    for num in (4,3,2):
        p = outcomes[num]/n
        z = 1.95996398454
        mid = (p+z*z/(2*n))/(1+z*z/n)
        rad = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
        print(f'  synthetic keep={num/4:.2f} mean hits={avg_hits[num]/n:.4f} passed={outcomes[num]}/{n} ({100*p:.3f}%) Wilson95=[{100*(mid-rad):.3f}%, {100*(mid+rad):.3f}%]')
    return outcomes[4] <= n*.01 and outcomes[2] >= n*.8
