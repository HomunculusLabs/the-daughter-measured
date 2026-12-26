"""D76 | run with dpy analyze.py in this directory. No numpy required.
Cache only the current row while writing (as in D30), then cross-check every
row against stock. The sole regression target is stock's pre-sampler copy mass.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import hashlib
import math
import time
from collections import defaultdict

HERE = Path(__file__).resolve().parent
assert Path.cwd() == HERE
sys.path.insert(0, str(HERE.parents[1]))
from tools.common import load, WDIR
import torch

torch.set_num_threads(1)
torch.set_grad_enabled(False)
torch.set_default_dtype(torch.float64)
WEIGHT = Path(WDIR)/'model.safetensors'
EXPECTED = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
T, BATCH, BOOT, DRAWS = 80, 32, 2000, 16
SPLITS = [('fit', 76013001, 1024, .85), ('test', 76023001, 512, .85), ('transport', 76033001, 256, 1.00)]
SIGNS = '~。\n，？！ '
FEATS = ['intercept', 'log_length', 'log1p_age', '~', '。', 'newline', '，', '？', '！', 'space',
         'log1p_n1', 'log1p_n2', 'log1p_n3', 'reciprocal_gap', 'log1p_distinct_followers']
NB = 10
ZERO = time.monotonic()
EPS = 1e-9
ERR = defaultdict(float)
LOG = open('output.txt', 'w', encoding='utf-8')


def say(*args):
    print(*args, flush=True)
    print(*args, file=LOG, flush=True)


def check(condition, what):
    if not condition:
        say('FAILED', what)
        raise RuntimeError(what)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rng(seed):
    return torch.Generator().manual_seed(seed)


def compare(name, x, ref):
    err = (x - ref).abs().max().item()
    check(err <= EPS, f'{name} max absolute error: {err}')
    ERR[name] = max(ERR[name], err)


def char(x):
    return m.vocab[int(x)].replace('\n', '⏎').replace(' ', '␣')


def rms(x):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)


def sampler(lp, temp):
    z = lp / temp
    z[..., 1] = -torch.inf
    return z.softmax(-1)


def read_batch(seeds, temp, forced=None, collect=False):
    """One incremental forward per draw, or feed a known prefix for checks.
    Left and right pointer contributions computed as separate dot-products;
    no call to stock _scores, no joint softmax for the reimplementation.
    """
    b = len(seeds)
    L = T if forced is None else forced.size(1)
    gens = [rng(s) for s in seeds]
    ids = torch.zeros((b, L + 1), dtype=torch.long)
    if forced is not None:
        ids[:, :L] = forced
    K = defaultdict(lambda: torch.zeros(b, L, d))
    prev = defaultdict(lambda: torch.zeros(b, half))
    U = defaultdict(lambda: torch.zeros(b, L, d))
    raw, draw = torch.empty(b, L, vocab), torch.empty(b, L, vocab)
    slot = torch.zeros(b, L, L)
    left = torch.zeros_like(slot)
    right = torch.zeros_like(slot)
    cols = {k: torch.empty(b, L) for k in ('C','V','maxC','maxV','g')}

    def qk(h, name):
        k = h @ W[name+'.k'].T
        K[name][:, t, :half] = prev[name]
        K[name][:, t, half:] = k[:, half:]
        prev[name] = k[:, :half]
        return h @ W[name+'.q'].T, K[name][:, :t+1]

    for t in range(L):
        x = embed[ids[:, t]]
        for layer in range(m.c['layers']):
            h = rms(x)
            add = torch.zeros_like(x)
            for i in range(m.c['heads']):
                n = f'layers.{layer}.heads.{i}'
                q, k = qk(h, n)
                score = (k @ q.unsqueeze(-1)).squeeze(-1)/root + W[f'position.{i}'][t, :t+1]
                U[n][:, t] = h @ W[n+'.v'].T
                add += (score.softmax(-1).unsqueeze(1) @ U[n][:, :t+1]).squeeze(1) @ W[n+'.o'].T
            x += add
            x += (rms(x) @ W[f'layers.{layer}.first'].T).relu() @ W[f'layers.{layer}.second'].T
        x = rms(x)
        v = x @ out + W['bias'][t]
        q, k = qk(x, 'pointer')
        a = (q[:, None, :half] * k[:, :, :half]).sum(-1)/root
        z = (q[:, None, half:] * k[:, :, half:]).sum(-1)/root
        p = a + z + W['position.2'][t, :t+1]
        left[:, t, :t+1] = a
        right[:, t, :t+1] = z
        C = p.logsumexp(-1)
        V = v.logsumexp(-1)
        g = torch.sigmoid(C-V)
        for key, val in zip(cols, (C, V, p.amax(-1), v.amax(-1), g)):
            cols[key][:, t] = val
        mass = g[:, None]*p.softmax(-1)
        slot[:, t, :t+1] = mass
        merged = (1-g[:, None])*v.softmax(-1)
        merged.scatter_add_(1, ids[:, :t+1], mass)
        raw[:, t] = merged
        draw[:, t] = sampler(merged.log(), temp)
        if forced is None:
            ids[:, t+1] = torch.cat([torch.multinomial(prob, 1, generator=gen)
                                     for prob, gen in zip(draw[:, t], gens)])
    cache = {}
    lp = m.forward(ids[:, :L], cache=cache)
    stock_g = cache['copy'].sum(-1)
    compare('slots', slot, cache['copy'])
    compare('sum_slots', cols['g'], stock_g)
    compare('all_chars', raw, lp.exp())
    compare('draw_distribution', draw, sampler(lp, temp))
    compare('sum_chars', raw.sum(-1), torch.ones_like(stock_g))
    cols['g'] = stock_g
    cols['ids'] = ids
    if collect:
        cols.update(interventions(ids[:, :L], left, right, slot, cols))
    if forced is not None:
        for t in (0, 1, 2, 13, 31, 63, 64, 126, 127):
            testcache = {}
            sub = m.forward(ids[:, :t+1], testcache)
            compare('stock_prefix_chars', sub[:, -1].exp(), lp[:, t].exp())
            compare('stock_prefix_slots', testcache['copy'][:, -1], slot[:, t, :t+1])
    return cols


def interventions(ids, left, right, slot, cols):
    """Hold logits fixed; remove specified slots or shift the cue half of scores.
    Randomize over j=1..t, excluding j=0 (no preceding character)."""
    b, L = ids.shape
    j = torch.arange(L)[None, None, :]
    t = torch.arange(L)[None, :, None]
    causal = j <= t
    eligible = (j > 0) & causal
    match = (ids[:, :, None] == ids.roll(1, 1)[:, None, :]) & eligible
    n = match.sum(-1)
    g, V = cols['g'], cols['V']
    pos = W['position.2'][:L, :L]
    masked = (left+right+pos).masked_fill(~causal, -torch.inf)
    maxj = masked.argmax(-1, keepdim=True)
    matched_top = match.gather(-1, maxj).squeeze(-1)

    def drop(mask):
        # If removed joint mass is r, surviving pointer share = (g-r)/(1-r).
        r = (slot*mask).sum(-1)
        return (1-g)*r/(1-r)

    real = drop(match)
    direct = (masked.masked_fill(match, -torch.inf).logsumexp(-1)-V).sigmoid()
    compare('deletion_renorm', direct, g-real)
    uniform = torch.zeros_like(g)
    cycle = torch.zeros_like(g)
    shuf = torch.zeros_like(g)
    for _ in range(DRAWS):
        # Random permutation of 1..t followed by the ineligible indices.
        order = torch.rand(slot.shape, generator=inter_rng).masked_fill(~eligible, 2.).argsort(-1)
        rndmask = torch.zeros_like(match).scatter_(2, order, (j < n[:, :, None]))
        check(torch.equal(rndmask.sum(-1), n) and not (rndmask & ~eligible).any(), 'uniform control size')
        uniform += drop(rndmask)/DRAWS
        # Random nonzero offset for t>=2. For smaller t rotation is the identity.
        shift = (torch.rand(b,L,1,generator=inter_rng)*(t-1).clamp_min(1)).long()+1
        index = torch.where(eligible, 1+(j-1+shift)%t.clamp_min(1), j)
        rot = match.gather(2, index)
        check(torch.equal(rot.sum(-1), n), 'cyclic control size')
        cycle += drop(rot)/DRAWS
        idx = torch.where(eligible, order.roll(1, dims=2), j)
        shifted = (left.gather(2,idx)+right+pos).masked_fill(~causal, -torch.inf)
        shuf += (shifted.logsumexp(-1)-V).sigmoid()/DRAWS
    # Context coefficient for the shifted part as a budget term: remove it alone.
    no_left = ((right+pos).masked_fill(~causal, -torch.inf).logsumexp(-1)-V).sigmoid()
    no_right = ((left+pos).masked_fill(~causal, -torch.inf).logsumexp(-1)-V).sigmoid()
    # Exact C: log-count + three Shapley logmeanexp contributions, averaged over
    # the six orders of introducing cue, target, position into a zero-score row.
    count = (t.squeeze(-1)+1).double().log()
    def lse(x):
        return x.masked_fill(~causal, -torch.inf).logsumexp(-1)
    A, R, P = lse(left), lse(right), lse(pos)
    AR, AP, RP = lse(left+right), lse(left+pos), lse(right+pos)
    C = cols['C']
    cue = (A-count + C-RP)/3 + (AR-R+AP-P)/6
    target = (R-count + C-AP)/3 + (AR-A+RP-P)/6
    position = (P-count + C-AR)/3 + (AP-A+RP-R)/6
    compare('Shapley_sum', cue+target+position+count, C)
    return dict(matches=n, matched_top=matched_top, matched_mass=(slot*match).sum(-1),
                drop=real, uniform=uniform, cycle=cycle, shuf=shuf, no_left=no_left,
                no_right=no_right, cue=cue, target=target, position=position)


def generate(label, first, n, temp):
    data = defaultdict(list)
    for lo in range(first, first+n, BATCH):
        seq = range(lo, min(lo+BATCH, first+n))
        batch = read_batch(seq, temp, collect=(label=='test'))
        for key,val in batch.items():
            data[key].append(val)
        if lo == first:
            for i in range(2):
                check(m.decode(batch['ids'][i].tolist()) == m.generate('~', T, temperature=temp, seed=first+i),
                      f'{label} stock generator mismatch at {first+i}')
            if label=='test':
                # Check every decision of one full natural poem as a separate prefix.
                for t in range(T):
                    ca = {}
                    m.forward(batch['ids'][:1, :t+1], ca)
                    compare('natural_prefix_budget', ca['copy'][0, -1].sum(), batch['g'][0, t])
    data = {k: torch.cat(v) for k,v in data.items()}
    check(not (data['ids']==1).any(), 'unknown sampled')
    say(f'{label}: seeds {first}..{first+n-1} temp={temp:.2f} poems={n} rows={n*T} identical to generate() first 2/2 elapsed={time.monotonic()-ZERO:.1f}s')
    return data


def features(ids):
    """Incremental text bookkeeping; neither next token nor model state is read."""
    rows, strata = [], []
    signs = [m.id[ch] for ch in SIGNS]
    for line in ids[:, :T].tolist():
        latest, followers = {}, defaultdict(set)
        counts = defaultdict(int)
        last_reset = 0
        for t, ch in enumerate(line):
            if ch == m.id['~']:
                last_reset = t
            if t:
                followers[line[t-1]].add(ch)
            suff = [tuple(line[t+1-k:t+1]) if k<=t+1 else () for k in (1,2,3)]
            hist = [counts[s] for s in suff]
            rows.append([1., math.log(t+1), math.log1p(t-last_reset), *[float(ch==s) for s in signs],
                         *map(math.log1p, hist), 1/(t-latest[ch]) if hist[0] else 0., math.log1p(len(followers[ch]))])
            strata.append(sum(a>0 for a in hist))
            for s in suff:
                if s:
                    counts[s] += 1
            latest[ch] = t
    return torch.tensor(rows), torch.tensor(strata).view(-1,T)


def fit_linear(x, y, groups=None):
    """Text fits are OLS with no hyperparameter search. With IDs, residualize
    y and features within each character; unseen IDs fall back to grand means."""
    if groups is None:
        return torch.linalg.lstsq(x,y,driver='gelsd').solution, None
    x = x[:,1:]
    a = torch.cat([x, y[:,None]],1)
    counts = torch.bincount(groups,minlength=vocab)
    ave = torch.zeros(vocab, a.size(1)).index_add_(0,groups,a) / counts.clamp_min(1)[:,None]
    ave[counts==0] = a.mean(0)
    diff = a-ave[groups]
    coef = torch.linalg.lstsq(diff[:,:-1],diff[:,-1],driver='gelsd').solution
    return coef, ave[:,-1]-ave[:,:-1]@coef


def design(data, name):
    x = data['X']
    if name=='mean':
        return x[:,:1]
    if name in ('B', 'B+ID'):
        return x[:,:NB]
    if name in ('H', 'H+ID','null'):
        return x
    if name=='maxima':
        return torch.stack([x[:,0],data['maxC'].flatten(),data['maxV'].flatten()],-1)
    raise ValueError(name)


def train(fit):
    y = fit['g'].flatten()
    perm = y[torch.randperm(len(y), generator=rng(76049001))]
    models = {}
    for name in ('mean','B','H','null','B+ID','H+ID','maxima'):
        groups = fit['ids'][:, :T].flatten() if name.endswith('+ID') else None
        models[name] = fit_linear(design(fit,name), perm if name=='null' else y, groups)
    return models


def predictors(models,data):
    pred = {}
    for name, (coef, intercept) in models.items():
        x = design(data,name)
        raw = x@coef if intercept is None else x[:,1:]@coef + intercept[data['ids'][:,:T].flatten()]
        pred[name] = raw.view(-1,T).clamp(0,1)
    return pred


def boots(n):
    which = torch.randint(n, (BOOT,n), generator=rng(76049002))
    return torch.zeros(BOOT,n).scatter_add_(1,which,torch.ones(BOOT,n))


def ci(values):
    q = torch.quantile(values,torch.tensor([.025,.975]))
    return f'[{q[0]:.4f}, {q[1]:.4f}]'


def ll(values):
    return float(torch.quantile(values,.025))


def r2(y,p):
    return float(1-(y-p).square().sum()/((y-y.mean()).square().sum()))


def prediction_report(label,data,pred,w=None):
    y = data['g']
    say(f'\n{label} prediction: rows={y.numel()} mean_gate={y.mean():.5f} sd={y.std(correction=0):.5f} share_g>0.5={(y>.5).double().mean():.5f}')
    qs = torch.quantile(y,torch.tensor([0.,.05,.25,.50,.75,.95,1.]))
    say('gate min p05 p25 median p75 p95 max:', ' '.join(f'{q:.5f}' for q in qs))
    if w is not None:
        denom = w@y.square().sum(1) - (w@y.sum(1)).square()/y.numel()
    fits, sims = {}, {}
    for name,p in pred.items():
        fits[name] = r2(y,p)
        se = (y-p).square().sum(1)
        if w is not None:
            sims[name] = 1-(w@se)/denom
        band = ci(sims[name]) if w is not None else ''
        say(f'{label} {name:7} R2={fits[name]:.4f} {band} MAE={(p-y).abs().mean():.4f} RMSE={(se.sum()/y.numel()).sqrt():.4f}')
    for a,b in [('H','B'),('H+ID','B+ID')]:
        band = ci(sims[a]-sims[b]) if w is not None else ''
        say(f'{label} {a} minus {b} delta_R2={fits[a]-fits[b]:.4f} {band}')
    p = pred['H']
    say(f'{label} H calibration: by fitted-share tenths: lower / n / mean_pred / mean_observed')
    for k in range(10):
        mask = (p*10).long().clamp(max=9)==k
        if mask.any():
            say(f'  {k/10:.1f} {int(mask.sum()):6} {p[mask].mean():.5f} {y[mask].mean():.5f}')
    if w is not None:
        good = fits['H'] >= .40 and ll(sims['H']-sims['B']) > .10 and fits['null'] < .02
        say(f'A={"PASS" if good else "FAIL"} (H R2 >= 0.40, lower delta > 0.10, null < 0.02)')
        return good


def signed_shares(test, fit, w):
    C,V,g = [test[k] for k in ('C','V','g')]
    z = C-V
    count = torch.arange(1,T+1).double().log().expand_as(C)
    terms = {'C':C, '-V':-V, 'log_count':count, 'logmeanexp':C-count,
             'cue':test['cue'], 'target':test['target'], 'position':test['position']}
    say('\nB: log-odds movements. Units nats. Share = covariance with total / variance of total.')
    say('C = log_count + logmeanexp; exploratory Shapley expansion of logmeanexp = cue + target + position.')
    for label in ('levels', 'within_time', 'adjacent'):
        def trans(x):
            if label=='levels':
                return x
            if label=='within_time':
                return x-x.mean(0)
            return x.diff(dim=1)
        y = trans(z)
        centered = y-y.mean()
        den = centered.square().sum()
        vals = {}
        for k,x in terms.items():
            xx = trans(x)
            vals[k] = float(((xx-xx.mean())*centered).sum()/den)
        check(abs(vals['C']+vals['-V']-1)<EPS, 'shares add to 1')
        say(f'{label} n={y.numel()} sd_logit={y.std(correction=0):.5f} '+' '.join(f'{k}={v:+.4f}' for k,v in vals.items()))
    u = C.diff(dim=1)
    total = w@y.square().sum(1)-(w@y.sum(1)).square()/y.numel()
    cross = w@(u*y).sum(1)-(w@u.sum(1))*(w@y.sum(1))/y.numel()
    ratios = cross/total
    say(f'adjacent C={vals["C"]:.4f} {ci(ratios)} -V={vals["-V"]:.4f} {ci(1-ratios)}')
    good = ll(ratios)>.6
    say(f'B={"PASS" if good else "FAIL"} (lower C > 0.60)')
    # Additional descriptive diagnostics, not preregistered text models.
    for label,p in [('keep_C_freeze_V_by_t', (C-fit['V'].mean(0)).sigmoid()),
                    ('keep_V_freeze_C_by_t', (fit['C'].mean(0)-V).sigmoid()),
                    ('freeze_both_by_t',(fit['C'].mean(0)-fit['V'].mean(0)).sigmoid().expand_as(C))]:
        say(f'diagnostic {label} test R2={r2(g,p):.4f} MAE={(g-p).abs().mean():.4f}')
    cur = test['ids'][:,1:T]
    for label,mask in [('into_~',cur==0),('into_。',cur==2),('out_of_~',test['ids'][:,:T-1]==0)]:
        say(f'{label} n={int(mask.sum())} prev_g={g[:,:-1][mask].mean():.4f} current_g={g[:,1:][mask].mean():.4f} '
            f'delta_logit={y[mask].mean():+.4f} '+' '.join(f'delta_{k}={v.diff(dim=1)[mask].mean():+.4f}' for k,v in terms.items()))
    say('Descriptive relative partition widths (logsumexp - max), means: '
        f'pointer={(C-test["maxC"]).mean():.4f} vocab={(V-test["maxV"]).mean():.4f}')
    return good


def deletion_report(test, pred, w):
    g = test['g']
    n = test['matches']
    has = n>0
    check(torch.equal(has,test['strata']>0), 'matching vs text suffix')
    compare('n1_vs_match', test['X'][:,NB], torch.log1p(n.double()).flatten())
    d, u, c = [test[k] for k in ('drop','uniform','cycle')]
    say(f'\nC: matched slot deletion. {DRAWS} random controls of each type/row; all t>0 except t=1 for cyclic. Matched rows {int(has.sum())}/{g.numel()}')
    cyc_ok = has & (torch.arange(T)>1)
    for name,x,mask in [('g',g,has),('after_deletion',g-d,has),('drop',d,has),('uniform',u,has),
                        ('cyclic',c,cyc_ok),('excess_cyclic',d-c,cyc_ok),('excess_uniform',d-u,has)]:
        sims = (w@(x*mask).sum(1))/(w@mask.double().sum(1))
        say(f'{name} n={int(mask.sum())} mean={x[mask].mean():.4f} {ci(sims)}')
    good = ll(sims)>.10
    say(f'C={"PASS" if good else "FAIL"} (lower excess_uniform > 0.10)')
    allsigns = torch.tensor([m.id[ch] for ch in SIGNS])
    sign = torch.isin(test['ids'][:,:T],allsigns)
    split = [('all',torch.ones_like(has)),('matched',has),('non-sign matched',~sign & has),('sign matched',sign & has),
             ('~ matched', has & (test['ids'][:,:T]==0)),('。 matched',has & (test['ids'][:,:T]==2))]
    split += [(f'longest suffix {k}',test['strata']==k) for k in range(4)]
    split += [(f'slots {lo+1}-{lo+20}', ((torch.arange(T)//20)==(lo//20)).expand_as(has)) for lo in range(0,T,20)]
    say('Strata: longest suffix capped at 3. top = top pointer slot is matched. mass = unconditional matched-slot mass. error = H MAE.')
    for name,mask in split:
        vals = {'g':g,'H':pred['H'],'error':(pred['H']-g).abs(),'top':test['matched_top'].double(),
                'mass':test['matched_mass'],'after':g-d,'drop':d,'uniform':u,'excess':d-u,
                'shuffle_cue_g':test['shuf'],'zero_cue_g':test['no_left'],'zero_target_g':test['no_right']}
        say(f'{name:19} n={int(mask.sum()):5} '+' '.join(f'{k}={v[mask].mean():.4f}' for k,v in vals.items()))
    return good


def write_trace(test,pred):
    say('\nHeld-out trace: seed 76023001, first 12 decisions plus first matched cue, first ~ after prompt and max gate on this poem. ⏎ newline, ␣ space. Full test in trace.tsv.')
    header = 'seed\tt\tcurrent\tnext\tn1\tsuffix\tC\tV\tg\tH\tdeleted_g\tcontrol_g'
    say(header)
    with open('trace.tsv','w',encoding='utf-8') as f:
        print(header,file=f)
        for i,row in enumerate(test['ids'].tolist()):
            fields = [test['matches'][i].tolist(), test['strata'][i].tolist(), test['C'][i].tolist(),test['V'][i].tolist(),
                      test['g'][i].tolist(),pred['H'][i].tolist(),(test['g'][i]-test['drop'][i]).tolist(),(test['g'][i]-test['uniform'][i]).tolist()]
            idxs = set(range(12))
            idxs.update([int(test['g'][i].argmax()),next((t for t,v in enumerate(fields[0]) if v),-1),
                         next((t for t in range(1,T) if not row[t]),-1)])
            for t,vs in enumerate(zip(*fields)):
                line = f'{SPLITS[1][1]+i}\t{t}\t{char(row[t])}\t{char(row[t+1])}\t{vs[0]}\t{vs[1]}\t'+'\t'.join(f'{v:.5f}' for v in vs[2:])
                print(line,file=f)
                if not i and t in idxs:
                    say(line)
    say('trace.tsv sha256',sha('trace.tsv'))


def main():
    global m,W,d,half,root,vocab,embed,out,inter_rng
    say('D76 — the copy gate, Daughter EIM-1, 2026-12-25, stock. Prior context D01 D09 D25 D30. Runner Astra.')
    pre = sha('PREREG.md')
    say('PREREG sha256 start',pre)
    say('analyze.py sha256',sha(__file__))
    say('daughter.py sha256',sha(Path(WDIR).parents[1]/'daughter.py'))
    say('model.safetensors sha256 start',sha(WEIGHT))
    check(sha(WEIGHT)==EXPECTED,'weight digest')
    m = load(threads=1)
    W = m.W
    d = m.c['width']
    half,root,vocab = d//2,math.sqrt(d),m.c['vocab']
    check((d,vocab,m.c['heads'],m.c['layers'],m.c['period'])==(128,384,2,2,128),'config')
    check(m.id['~']==0 and m.id['＊']==1 and m.id['。']==2, 'vocab ids')
    check(m.embed.device.type=='cpu' and m.embed.dtype==torch.float64 and torch.get_num_threads()==1,'CPU float64 single thread')
    inter_rng = rng(76049003)
    say(f'torch={torch.__version__} device={m.embed.device} dtype={m.embed.dtype} threads={torch.get_num_threads()}')
    say('source: daughter.py lines 23-25, 38-44, 46-70, 73-88. prompt ~; 80 decisions t=0..79. sliding: 128 full -> last 64 + new.')
    say('config',m.c, 'tensors',len(W),'scalars',sum(v.numel() for v in W.values()))
    say('all weight keys:',', '.join(sorted(W)))
    for k in ('pointer.q','pointer.k','position.2','input.word','input.meaning','output.word','output.meaning','descriptors','bias'):
        x = W[k]
        say(f'{k} shape={tuple(x.shape)} min={x.min():.6f} max={x.max():.6f} norm={x.norm():.6f}')
    say(f'bias identical across 128 positions: {torch.equal(W["bias"],W["bias"][:1].expand_as(W["bias"]))}')
    say('position.2 last row offsets 0,1,2,3,10,79,127:', ' '.join(f'{W["position.2"][-1,-j-1]:+.5f}' for j in (0,1,2,3,10,79,127)))
    say('final RMS denominator sqrt(mean(x^2)+1e-6). pointer score = (left 64 shifted from j-1, zero at j=0; right 64 from j) dot q / sqrt(128) + position.2[t,j], j<=t.')
    say('V=logsumexp(v), C=logsumexp(p), g=sigmoid(C-V); P(y)=(1-g)*softmax(v)[y]+g*sum_{j:id[j]=y}softmax(p)[j]; then block id 1 and temperature-scale collapsed log P.')
    embed = (W['input.word'] + W['input.meaning']@W['descriptors']).T
    out = W['output.word']+W['output.meaning']@W['descriptors']
    compare('embedding',embed,m.embed)
    compare('unembedding',out,m.unembed.T)
    check(torch.equal(W['bias'], W['bias'][:1].expand_as(W['bias'])), 'bias stationarity')
    probe = torch.tensor([m.encode(('~我愛你。＊愛你。\n'*16)[:128]), [m.id['愛']]*128])
    read_batch([0,1],.85,forced=probe)
    say('full-window repeated IDs + unknown forced probes, 2 x 128: PASS')
    anchor = generate('D01/D09',1,24,.85)
    a = float(anchor['g'].mean())
    say(f'anchor D01/D09 mean={a:.8f} rounded={a:.3f} expected=0.261')
    check(f'{a:.3f}'=='0.261', 'anchor')
    poem = m.generate('~',80,temperature=.85,seed=20261225)
    Path('poem.txt').write_text(poem,encoding='utf-8')
    say('ritual poem.txt stock seed 20261225 sha256',sha('poem.txt'))
    all_data = {}
    for label,first,n,temp in SPLITS:
        current = generate(label, first, n, temp)
        current['X'],current['strata'] = features(current['ids'])
        all_data[label] = current
        if label=='fit':
            models = train(current)
    fit,test,transport = all_data.values()
    say('max abs discrepancies vs stock / consistency checks (threshold 1e-9):')
    for k,v in sorted(ERR.items()):
        say(f'{k} {v:.3e}')
    say('all rows: PASS. Pre-generation mask excluded ＊ in all draws. Analysis rows',sum(a['g'].numel() for a in all_data.values()))
    fit_text = {tuple(row) for row in fit['ids'].tolist()}
    say('test exact poems present in fit',sum(tuple(row) in fit_text for row in test['ids'].tolist()))
    w = boots(len(test['g']))
    say(f'\nA: clip OLS to [0,1]. Whole-poem paired 95% percentile intervals; resamples={BOOT}. RNGs null=76049001 bootstrap=76049002 interventions=76049003.')
    say('B: clock/signs; H: B plus recurrence; null: H with train targets shuffled; +ID: character fixed effects; maxima: internal diagnostic only.')
    say('coefficients for H (natural logs; count earlier overlapping suffixes; gap inverse 0 when absent):')
    for name,b in zip(FEATS,models['H'][0]):
        say(f'{name:28} {b:+.9f}')
    say('maxima intercept, maxC, maxV:',' '.join(f'{b:+.6f}' for b in models['maxima'][0]))
    pred = predictors(models,test)
    A = prediction_report('test',test,pred,w)
    prediction_report('transport',transport,predictors(models,transport))
    B = signed_shares(test,fit,w)
    C = deletion_report(test,pred,w)
    write_trace(test,pred)
    say('PREREG sha256 end',sha('PREREG.md'))
    check(pre==sha('PREREG.md'),'prereg changed during execution')
    say('model.safetensors sha256 end',sha(WEIGHT))
    check(sha(WEIGHT)==EXPECTED,'weight digest end')
    passed = sum([A,B,C])
    verdict = ['REFUTED','PARTIALLY SUPPORTED','PARTIALLY SUPPORTED','SUPPORTED'][passed]
    say(f'GATES PASS | D76 {verdict} {passed}/3 A={A} B={B} C={C} | wall={time.monotonic()-ZERO:.2f}s')


if __name__=='__main__':
    main()
