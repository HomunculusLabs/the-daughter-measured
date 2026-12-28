"""D193: run `dpy analyze.py` in this directory. No previous pages reused.
Scoring is stock Daughter.forward; a batched incremental generator caches past
rows (as in D124), but draws individually only while still eligible to stop.
"""
import sys
sys.dont_write_bytecode = True
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
assert Path.cwd() == HERE
sys.path.insert(0, str(HERE.parents[1]))
from tools.common import WDIR, ROOT, load, poem
import torch as t


t.set_num_threads(1)
t.set_grad_enabled(False)
t.set_default_dtype(t.float64)
EXPECT = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
WEIGHT = Path(WDIR) / 'model.safetensors'
BR = '清霜照舊橋寒燈隨舟遠'
REV = BR[5:] + BR[:5]
GAP = len(BR)+2
TEMP = .85
START, TARGET, LIMIT, BS = 193270001, 6144, 12288, 96
BOOT, PERM, BS_SEED, PM_SEED = 3000, 1999, 1932001, 1932002
MAX_Q, MIN_Q = 40, 12
B_SEED, L1_SEED, L2_SEED = 1930000000, 2930000000, 3930000000
EPS = 1e-9
err = defaultdict(float)
checks = Counter()


def say(*a):
    print(*a, flush=True)
    print(*a, file=out, flush=True)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(key, x, y):
    z = x-y
    delta = float(z.abs().max()) if isinstance(z,t.Tensor) else abs(float(z))
    assert delta <= EPS, (key, delta)
    err[key] = max(err[key],delta)


def han(c):
    return '\u4e00' <= c <= '\u9fff'


def norm(x):
    return x/(x.square().mean(-1,keepdim=True)+1e-6).sqrt()


def draw(lp):
    z = lp/TEMP
    z[...,1] = -t.inf
    return z.softmax(-1)


def first_stop(text):
    # Independent string check, including any disqualifying bridge token.
    for q,c in enumerate(text):
        if c in BR:
            return None
        if MIN_Q <= q <= MAX_Q and han(c) and text[:q].count(c) == 1:
            p = text.index(c)
            if 6 <= q-p <= 20 and han(text[p+1]):
                return (p,q)
    return None


def generate_batch(seeds):
    n = len(seeds)
    gens = [t.Generator().manual_seed(s) for s in seeds]
    ids = t.zeros((n,MAX_Q+1),dtype=t.long)
    probs = t.zeros((n,MAX_Q,len(m.vocab)))
    hids = list(map(han,m.vocab))
    forbidden = set(m.encode(BR))
    live = list(range(n))
    histories = [[0] for _ in range(n)]
    seen = [defaultdict(list) for _ in range(n)]
    outcomes = [None]*n
    # Zero-padded stopped rows ease batching. No generator calls on them.
    keys = defaultdict(lambda:t.empty(n, MAX_Q,128))
    vals = defaultdict(lambda:t.empty(n, MAX_Q,128))
    prior = defaultdict(lambda:t.zeros(n,64))

    def score(name,index):
        k = h @ W[name+'.k'].T
        keys[name][:,i,:64] = prior[name]
        keys[name][:,i,64:] = k[:,64:]
        prior[name] = k[:,:64]
        q = h @ W[name+'.q'].T
        v = t.bmm(keys[name][:,:i+1],q.unsqueeze(-1)).squeeze(-1)
        return v/math.sqrt(128)+W['position.'+str(index)][i,:i+1]

    for i in range(MAX_Q):
        if not live:
            break
        x = m.embed[ids[:,i]]
        for layer in (0,1):
            h = norm(x)
            update = 0
            for head in (0,1):
                name = f'layers.{layer}.heads.{head}'
                a = score(name,head).softmax(1)
                vals[name][:,i] = h @ W[name+'.v'].T
                pool = t.bmm(a[:,None,:], vals[name][:,:i+1]).squeeze(1)
                update = update + pool @ W[name+'.o'].T
            x = x + update
            f = (norm(x) @ W[f'layers.{layer}.first'].T).relu()
            x = x + f @ W[f'layers.{layer}.second'].T
        h = norm(x)
        z = h @ m.unembed.T + W['bias'][i]
        joint = t.cat((z,score('pointer',2)),1).softmax(1)
        raw = joint[:,:384].scatter_add(1,ids[:,:i+1],joint[:,384:])
        probs[:,i] = raw
        pr = draw(raw.log())
        chosen = [int(t.multinomial(pr[j],1,generator=gens[j])) for j in live]
        ids[live,i+1] = t.tensor(chosen)
        q = i+1
        next_live = []
        for j,c in zip(live,chosen):
            assert len(histories[j]) == q and c != 1
            histories[j].append(c)
            if c in forbidden:
                outcomes[j] = 'bridge'
                continue
            hits = seen[j][c]
            if q >= MIN_Q and hids[c] and len(hits)==1:
                p = hits[0]
                if 6 <= q-p <= 20 and hids[histories[j][p+1]]:
                    outcomes[j] = (p,q)
                    continue
            hits.append(q)
            next_live.append(j)
        live = next_live
    # Causal reference on precisely the rows actually used for sampling.
    used = t.tensor([len(y)-1 for y in histories])
    width = int(used.max())
    mask = t.arange(width)[None,:] < used[:,None]
    lp = m.forward(ids[:,:width])[mask]
    got = probs[:,:width][mask]
    check('generator_raw',got,lp.exp())
    check('generator_draw',draw(got.log()),draw(lp))
    checks['cached_draw_rows'] += int(mask.sum())
    result = []
    for seed,y,hit in zip(seeds,histories,outcomes):
        text = m.decode(y)
        if hit is None or hit=='bridge':
            assert first_stop(text) is None
            assert (hit=='bridge' and text[-1] in BR) or (hit is None and len(y)==MAX_Q+1)
            result.append(hit or 'timeout')
        else:
            p,q = hit
            assert first_stop(text)==(p,q) and len(text)==q+1
            assert not set(text).intersection(BR)
            if checks['literal_stops'] < 4:
                assert text == m.generate('~',q,TEMP,seed)
                checks['literal_stops'] += 1
            result.append(dict(seed=seed,p=p,q=q,gap=q-p,X=text[q],A=text[p+1],text=text))
    return result


def collect():
    rows = []
    counts = Counter()
    for b in range(0,LIMIT,BS):
        seeds = range(START+b,START+min(b+BS,LIMIT))
        for result in generate_batch(seeds):
            if isinstance(result,dict):
                rows.append(result)
                counts['eligible'] += 1
            else:
                counts[result] += 1
            if len(rows)==TARGET:
                break
        checks['generation_seeds_including_batch_extras'] += len(seeds)
        if (b//BS+1)%20==0:
            say('progress: screened', sum(counts.values()), 'eligible', len(rows))
        if len(rows)==TARGET:
            break
    assert len(set(r['seed'] for r in rows))==len(rows)
    say('screened',sum(counts.values()),'last_seed',START+sum(counts.values())-1,
        'stops',len(rows),'bridge_blocked',counts['bridge'],'no_stop_by_qmax',counts['timeout'])
    say('unique prefixes',len(set(r['text'] for r in rows)), 'unique cues',len(set(r['X'] for r in rows)))
    return rows


def readout(ids):
    """Replay residuals from the stock layer caches, split last scores by hand.
    Return raw vocabulary logits, slot logits, *joint* vocabulary and slot masses.
    """
    cache = {}
    lp = m.forward(ids,cache)[:,-1]
    cp = cache['copy'][:,-1]
    x = m.embed[ids]
    for l in (0,1):
        h = norm(x)
        add = 0
        for i in (0,1):
            nm = f'layers.{l}.heads.{i}'
            add = add + cache[nm] @ (h @ W[nm+'.v'].T) @ W[nm+'.o'].T
        x = x + add
        x = x + cache[f'layers.{l}.mlp'] @ W[f'layers.{l}.second'].T
    h = norm(x)
    v = h[:,-1] @ m.unembed.T + W['bias'][ids.size(1)-1]
    q = h[:,-1] @ W['pointer.q'].T
    k = h @ W['pointer.k'].T
    prod = k * q[:,None,:]
    raw = prod[:,:,64:].sum(-1)
    raw[:,1:] += prod[:,:-1,:64].sum(-1)
    s = raw/math.sqrt(128) + W['position.2'][ids.size(1)-1,:ids.size(1)]
    g = (s.logsumexp(1)-v.logsumexp(1)).sigmoid()
    check('gate_vs_stock',g,cp.sum(1))
    check('slot_vs_stock',s.softmax(1)*g[:,None],cp)
    vpart = v.softmax(1)*(1-g[:,None])
    merged = vpart.scatter_add(1,ids,cp)
    check('merge_vs_stock',merged,lp.exp())
    check('draw_vs_stock',draw(merged.log()),draw(lp))
    check('normalization',merged.sum(1),1.)
    checks['stock_readout_pages'] += len(ids)
    return v,s,vpart,cp,lp


def setup(rows):
    # Propose alternatives, bridge and sham before using stopped readouts.
    chars = sorted(set(r['X'] for r in rows))
    ids = t.tensor([m.encode('~'+x) for x in chars])
    v = readout(ids)[0]
    vocab = dict(zip(chars,v))
    mask = t.tensor([han(c) and c not in BR for c in m.vocab])
    for r in rows:
        a,x = r['A'],r['X']
        z = vocab[x].clone()
        z[~mask] = -t.inf
        z[m.encode(x+a)] = -t.inf
        rng = t.Generator().manual_seed(B_SEED+r['seed'])
        k = int(t.multinomial((z/TEMP).softmax(0),1,generator=rng))
        b = r['B'] = m.vocab[k]
        assert han(a) and han(b) and len({x,a,b})==3 and b not in BR
        r['sham'] = next(c for c in m.vocab if han(c) and c not in r['text']+BR+b)
        r['third'] = r['q']+GAP
    cells = Counter((r['X'],r['gap']) for r in rows)
    for r in rows:
        r['cell_n'] = cells[(r['X'],r['gap'])]
        r['primary'] = int(r['cell_n']>=12)
    say('cells before support cut',len(cells),'primary cells',sum(n>=12 for n in cells.values()),
        'primary stops',sum(r['primary'] for r in rows),'primary excluded',sum(1-r['primary'] for r in rows))


def writecols(batch,cols):
    for k,values in cols.items():
        assert len(values)==len(batch)
        for r,z in zip(batch,values.tolist()):
            r[k] = z


def earlier(batch):
    ids = t.tensor([m.encode(r['text']) for r in batch])
    v,s,vpart,cp,lp = readout(ids)
    n,w = ids.shape
    ar = t.arange(n)
    j = t.arange(w)
    ix = t.tensor([r['p']+1 for r in batch])
    a = ids[ar,ix]
    g = cp.sum(1)
    full = draw(lp)
    on = full[ar,a]
    voc = draw(v)[ar,a]
    check('vocab_only',voc,draw(vpart.log())[ar,a])
    assert all(m.vocab[int(c)] == r['A'] for r,c in zip(batch,a))
    hist = t.zeros_like(vpart).scatter_add(1,ids,t.ones_like(cp))/w
    mean_copy = hist * g[:,None]
    uniform = draw((vpart+mean_copy).log())[ar,a]
    def relabel(labels,kind):
        # [batch, variant, slot]. cp and vocabulary masses never change.
        assert labels.shape == (n,w,w)
        assert t.equal(labels.sort(-1).values,ids.sort(1).values[:,None,:].expand_as(labels))
        paid = t.zeros((n,w,384)).scatter_add_(2,labels,cp[:,None,:].expand_as(labels))
        check('unchanged_budget_'+kind,paid.sum(2),g[:,None])
        if kind.startswith('shuf'):
            check('exact_uniform_raw_'+kind,paid.mean(1),mean_copy)
        after = draw((vpart[:,None,:]+paid).log())
        check('normalized_draw_'+kind,after.sum(2),1.)
        checks['variants_'+kind] += n*w
        return after[ar,:,a].mean(1), (after-full[:,None,:]).abs().sum(2).mean(1)*.5
    def latin(key):
        # Each row of base is an independent random listing of label indices.
        base = t.stack([t.randperm(w,generator=t.Generator().manual_seed(key+r['seed'])) for r in batch])
        return ids.gather(1,base)[:,(j[:,None]+j[None,:])%w]
    shuf,tv = relabel(latin(L1_SEED),'shuf')
    shuf2,_ = relabel(latin(L2_SEED),'shuf2')
    # For each destination j exchange only p+1 and j, including self and duplicate labels.
    swapped = ids[:,None,:].repeat(1,w,1)
    swapped[ar[:,None],j[None,:],ix[:,None]] = ids
    swapped[:,j,j] = a[:,None]
    assert t.equal(swapped[ar,ix],ids)
    assert t.equal(swapped[ar,:,ix],ids) and t.equal(swapped[:,j,j],a[:,None].expand_as(ids))
    swap,tvs = relabel(swapped,'swap')
    cols = dict(on=on,voc=voc,shuf=shuf,shuf2=shuf2,uniform=uniform,swap=swap,
                g2=g,slot=cp[ar,ix],copyA=(cp*(ids==a[:,None])).sum(1),
                raw_match=lp.exp()[ar,a],shuf_tv=tv,swap_tv=tvs)
    for v0 in cols.values():
        assert t.isfinite(v0).all() and (v0>=0).all() and (v0<1).all()
    writecols(batch,cols)


def later(batch):
    pages = []
    for r in batch:
        x,a,b,y = r['X'],r['A'],r['B'],r['sham']
        p,q = r['p'],r['q']
        text = r['text']
        def build(first,second,bridge,cue):
            z = text[:p+1]+first+text[p+2:]+second+bridge+cue
            assert len(z)-1==r['third'] and z[q+2:-1]==bridge
            assert not set(bridge).intersection(z[:q+2]+cue)
            assert [j for j,c in enumerate(z) if c==x]==[p,q]+([r['third']] if cue==x else [])
            assert cue==x or z.count(cue)==1
            assert (z[p+1],z[q+1])==(first,second)
            return z
        layouts = [build(a,a,BR,x),build(a,b,BR,x),build(b,b,BR,x),build(b,a,BR,x),
                   build(a,a,REV,x),build(a,b,REV,x),build(a,a,BR,y),build(a,b,BR,y)]
        assert layouts[0][:q+1]==layouts[1][:q+1]==text
        for u,z in zip(layouts[::2],layouts[1::2]):
            assert [k for k,(l,h) in enumerate(zip(u,z)) if l!=h]==[q+1]
        for slot in (p+1,q+1):
            assert sorted([layouts[0][slot],layouts[2][slot]])==sorted([layouts[1][slot],layouts[3][slot]])
        assert layouts[0][:-1]==layouts[6][:-1] and layouts[1][:-1]==layouts[7][:-1]
        pages.extend(layouts)
    ids = t.tensor([m.encode(z) for z in pages])
    assert not ids.eq(1).any()
    v,s,_,cp,_ = readout(ids)
    n = len(batch)
    ar = t.arange(len(cp))
    j = t.tensor([r['p']+1 for r in batch]).repeat_interleave(8)
    k = t.tensor([r['q']+1 for r in batch]).repeat_interleave(8)
    g = cp.sum(1)
    def remove(*idx):
        s2 = s.clone()
        loss = 0
        for ii in idx:
            s2[ar,ii] = -t.inf
            loss = loss + cp[ar,ii]
        value = (g-loss)/(1-loss)
        check('late_slot_removal',value,(s2.logsumexp(1)-v.logsumexp(1)).sigmoid())
        return value.view(n,8)[:,:2].mean(1)
    gs = g.view(n,8)
    ga,gb,gbb,gba = gs[:,:4].T
    within = ga-gb
    mirrored = gbb-gba
    balanced = (within+mirrored)*.5
    check('injected_agreement',((ga+.010-gb)+(gbb+.010-gba))*.5-balanced,.010)
    before = cp[ar,j].view(n,8)[:,:2].mean(1)
    recent = cp[ar,k].view(n,8)[:,:2].mean(1)
    cols = dict(AA=ga,AB=gb,BB=gbb,BA=gba,H=(ga+gb)/2,H4=gs[:,:4].mean(1),D=within,
                mirror=mirrored,Dstar=balanced,absD=within.abs(),absDstar=balanced.abs(),
                flip=(within*mirrored<0).double(),Hrev=gs[:,4:6].mean(1),Hsham=gs[:,6:8].mean(1),
                old=before,recent=recent,noP=remove(j),noQ=remove(k),noPQ=remove(j,k))
    writecols(batch,cols)
    checks['probe_pages'] += len(pages)


def measure(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r['q']].append(r)
    for q,grp in sorted(groups.items()):
        for i in range(0,len(grp),32):
            batch = grp[i:i+32]
            earlier(batch)
            later(batch)
        if q%7==0:
            say('progress: scored q through',q,'probe pages',checks['probe_pages'])
    assert checks['probe_pages']==8*len(rows)
    with open('trace.tsv','w',encoding='utf-8',newline='') as f:
        fields = ['prefix_json']+[k for k in rows[0] if k!='text']
        writer = csv.DictWriter(f,fieldnames=fields,delimiter='\t',lineterminator='\n')
        writer.writeheader()
        for r in rows:
            y = {k:z for k,z in r.items() if k!='text'}
            y['prefix_json'] = json.dumps(r['text'],ensure_ascii=False)
            writer.writerow(y)
    say('trace.tsv (CSV tab dialect, prefix_json is JSON) rows',len(rows),'sha256',sha('trace.tsv'))


POLICIES = ('on','voc','shuf','swap','shuf2','uniform')
SIMPLE = ('H','g2','slot','copyA','D','mirror','Dstar','absD','absDstar','flip','shuf_tv','swap_tv')
RESPONSES = ('H','D','AA','AB','H4','Hrev','Hsham','noP','noQ','noPQ','old','recent','g2','slot','copyA')


def moments(cell):
    """One sufficient-statistics vector per seed; paired bootstrap by row."""
    v = {k:t.tensor([r[k] for r in cell],dtype=t.float64) for k in dict.fromkeys(POLICIES+SIMPLE+RESPONSES)}
    for pol in POLICIES:
        for y in (RESPONSES if pol=='on' else ('H',)):
            v[pol+'_'+y] = v[pol]*v[y]
    return list(v),t.column_stack(list(v.values()))


def summarize(mom):
    """All ratios formed WITHIN an exact cell, before averaging across cells."""
    stat = {k:mom[k] for k in POLICIES+SIMPLE}
    u = mom['on']
    den = u*(1-u)
    for pol in POLICIES:
        p = mom[pol]
        assert (p>0).all() and (p<1).all()
        for y in (RESPONSES if pol=='on' else ('H',)):
            joint = mom[pol+'_'+y]
            a = joint/p
            b = (mom[y]-joint)/(1-p)
            if y=='H':
                stat['M_'+pol] = a
                stat['N_'+pol] = b
                stat['S_'+pol] = a-b
                stat['K_'+pol] = (joint-p*mom[y])/den
            if pol=='on':
                stat['L_'+y] = a-b
                if y in ('D','AA','AB'):
                    stat['M_'+y] = a
                    stat['N_'+y] = b
    stat['W'] = (stat['M_D']+stat['N_D'])*.5
    stat['T'] = stat['M_AA']-stat['N_AB']
    stat['on_minus_shuf'] = stat['S_on']-stat['S_shuf']
    stat['on_minus_voc'] = stat['S_on']-stat['S_voc']
    stat['on_minus_swap'] = stat['S_on']-stat['S_swap']
    stat['K_route'] = stat['K_on']-stat['K_swap']
    stat['K_rest'] = stat['K_swap']-stat['K_shuf']
    stat['main_minus_sham'] = stat['L_H']-stat['L_Hsham']
    stat['drop_p_cost'] = stat['L_H']-stat['L_noP']
    stat['drop_q_cost'] = stat['L_H']-stat['L_noQ']
    stat['S_minus_D'] = stat['L_H']-stat['D']
    stat['S_minus_Dstar'] = stat['L_H']-stat['Dstar']
    stat['S_minus_W'] = stat['L_H']-stat['W']
    stat['match_gain_shuf'] = stat['on']-stat['shuf']
    stat['match_gain_voc'] = stat['on']-stat['voc']
    check('T_equals_S_plus_W',stat['T'],stat['S_on']+stat['W'])
    check('common_denominator',stat['S_on'],stat['K_shuf']+stat['K_rest']+stat['K_route'])
    check('potential_balance',stat['S_on'],(stat['L_AA']+stat['L_AB'])*.5)
    return stat


def cells(rows,fields,floor):
    split = defaultdict(list)
    for r in rows:
        split[tuple(r[k] for k in fields)].append(r)
    return [c for key,c in sorted(split.items()) if len(c)>=floor]


def audit_estimator(grouped):
    """Independent explicit weights, size of each standardized group, permutation null."""
    N = sum(map(len,grouped))
    null = t.zeros(PERM)
    rng = t.Generator().manual_seed(PM_SEED)
    obs = defaultdict(float)
    sumsq = defaultdict(float)
    totals = defaultdict(float)
    for cell in grouped:
        n = len(cell)
        h = t.tensor([r['H'] for r in cell])
        for pol in POLICIES:
            p = t.tensor([r[pol] for r in cell])
            mwt = p/p.sum()*(n/N)
            nwt = (1-p)/(1-p).sum()*(n/N)
            for tag,w in [('match',mwt),('other',nwt)]:
                sumsq[pol,tag] += w@w
                totals[pol,tag] += w.sum()
            z = mwt-nwt
            obs[pol] += z@h
            if pol=='on':
                blank = t.full((n,),float(p.mean()))
                check('constant_propensity', (blank/blank.sum()-(1-blank)/(1-blank).sum())@h,0.)
                shuffled = h[t.rand(PERM,n,generator=rng).argsort(1)]
                null += shuffled@z
    check('unit_weight',t.stack(list(totals.values())),1.)
    ess = {k:1/x for k,x in sumsq.items()}
    for pol in POLICIES:
        say(f'ESS {pol:8s} match {ess[pol,"match"]:.2f} other {ess[pol,"other"]:.2f}')
    pval = (1+int((null>=obs['on']).sum()))/(1+PERM)
    lo,hi = t.quantile(null,t.tensor([.025,.975]))
    say(f'permutation within cells R={PERM} S_on null mean {100*null.mean():+.4f} pp central95 [{100*lo:+.4f}, {100*hi:+.4f}] pp one-sided p={pval:.5f}')
    return obs,pval,min(ess['on','match'],ess['on','other'])


def estimate(grouped,boot=0):
    N = sum(map(len,grouped))
    rng = t.Generator().manual_seed(BS_SEED)
    sums = defaultdict(lambda:t.zeros(boot+1))
    for cell in grouped:
        fields,x = moments(cell)
        n = len(x)
        means = x.mean(0,keepdim=True)
        if boot:
            # Conditional multinomial bootstrap, same resampling counts for all conditions.
            ix = t.randint(n,(boot,n),generator=rng)
            resamples = t.zeros(boot,n).scatter_add_(1,ix,t.ones(boot,n))
            means = t.vstack((means,resamples@x/n))
        for k,y in summarize(dict(zip(fields,means.T))).items():
            sums[k] += (n/N)*y
    return sums


def details(rows):
    kept = [r for r in rows if r['primary']]
    groups = cells(kept,('X','gap'),12)
    n = len(kept)
    assert sum(map(len,groups))==n and n>0
    support = Counter(r['X'] for r in kept)
    say('primary N',n,'n_strata',len(groups),'cues',len(support),'distinct prefixes',len(set(r['text'] for r in kept)),
        'cell size range',min(map(len,groups)),max(map(len,groups)))
    say('cue counts',dict(support.most_common()))
    say('gap counts',dict(sorted(Counter(r['gap'] for r in kept).items())))
    say('q range',min(r['q'] for r in kept),max(r['q'] for r in kept),
        'third range',min(r['third'] for r in kept),max(r['third'] for r in kept))
    ex = kept[0]
    say('First retained prefix (not selected by scores)',json.dumps(ex,ensure_ascii=False))
    say('ON/VOC/SHUF/SWAP early, late AA/AB/BB/BA, first retained in %',
        ' '.join(f'{key}={ex[key]*100:.4f}' for key in ('on','voc','shuf','swap','AA','AB','BB','BA')))
    obs,pval,ess = audit_estimator(groups)
    st = estimate(groups,BOOT)
    for k,z in obs.items():
        check('explicit_weight_'+k,z,st['S_'+k][0])
    say('PRIMARY Exact X and first gap; fixed second gap. n_s/N standardization; whole seeds paired within cells.')
    say('Point, [95% percentile], bootstrap SD, rough 80% MDE. All ×100: % levels, pp differences.')
    say(f'bootstrap R={BOOT} seed={BS_SEED}; null seed={PM_SEED}; MDE=2.802 SD.')
    say('M,N: match,other weighted levels of H (unless labelled by outcome); S: M-N; L: ON gap for given outcome.')
    say('K: stock denominator covariance. K_route=ON-SWAP; K_rest=SWAP-SHUF. D=AA-AB; Dstar=balanced; W=(M_D+N_D)/2; T=M_AA-N_AB.')
    ci = {}
    for k,val in st.items():
        assert t.isfinite(val).all()
        lo,hi = ci[k] = t.quantile(val[1:],t.tensor([.025,.975])).tolist()
        sd = val[1:].std(correction=1)
        say(f'{k:20s} {val[0]*100:+.4f} [{lo*100:+.4f}, {hi*100:+.4f}] SD {sd*100:.4f} MDE {2.802*sd*100:.4f}')
    say('ADDITIONAL standardizations; descriptive points in pp, always starting from primary rows.')
    for keys,floor in [((),1),(('X','gap','A'),4),(('X','gap','q'),4),(('X','gap','q','A'),4)]:
        gg = cells(kept,keys,floor)
        if not gg:
            say(keys,'no supported cells')
            continue
        z = estimate(gg)
        say('cells', '+'.join(keys) or 'pooled', 'min_n',floor, 'count',len(gg),'N',sum(map(len,gg)),
            ' '.join(f'{key}={z[key][0]*100:+.4f}' for key in ('S_on','S_voc','S_shuf','K_route','D','Dstar','T','W')))
    say('Design: at SD=0.15 n=4096 detection size %.7f, SD=0.05 %.7f' % (2.802*.15/math.sqrt(4096),2.802*.05/math.sqrt(4096)))
    coef = -0.167696044
    say('Scale only: D76 output.txt log1p_distinct_followers',coef, 'one vs two unclipped term %+.4f pp' % (100*coef*(math.log(2)-math.log(3))))
    say('D124 motivated the Dstar mirror; no D124 outputs re-estimated. Agreement injection test: +1.0000 pp.')
    bars = {'S_on':.010,'on_minus_shuf':0.,'on_minus_voc':0.,'K_route':0.}
    ok = all(ci[k][0]>bound for k,bound in bars.items()) and pval<.05
    no = any(ci[k][1]<bound for k,bound in bars.items())
    decision = 'SUPPORTED' if ok else 'REFUTED' if no else 'UNRESOLVED'
    ok2 = all(ci[k][0]>0 for k in ('T','S_on')) and all(-.010<ci[k][0] and ci[k][1]<.010 for k in ('W','Dstar'))
    no2 = any(ci[k][1]<0 for k in ('T','S_on')) or any(ci[k][0]>.010 or ci[k][1]<-.010 for k in ('W','Dstar'))
    decision2 = 'SUPPORTED' if ok2 else 'REFUTED' if no2 else 'UNRESOLVED'
    if n<2048 or ess<500:
        decision=decision2='DESCRIPTIVE ONLY'
    say('Bars material lower S_on > +1.0000 pp, ON minus VOC and SHUF and K_route > 0, permutation p < 0.05.')
    say('Bars sufficiency lower S_on and T > 0, W and Dstar intervals inside [-1.0000,+1.0000] pp (strict).')
    say('VERDICTS material targeting:',decision,'; selection suffices at 1 pp:',decision2)
    say('individual gates', {k:('pass' if ci[k][0]>v else 'fail' if ci[k][1]<v else 'uncertain') for k,v in bars.items()})


def run():
    global m,W
    say('D193 | Daughter EIM-1 | Does copying select histories that later look unanimous?')
    digest = sha(WEIGHT)
    reg = sha('PREREG.md')
    say('weight before',digest)
    say('PREREG before',reg)
    say('analyze.py',sha(__file__),'daughter.py',sha(Path(ROOT)/'daughter.py'))
    assert digest==EXPECT
    m = load(threads=1)
    W = m.W
    assert t.get_num_threads()==1 and m.embed.dtype==t.float64 and m.embed.device.type=='cpu'
    assert m.vocab[0]=='~' and len(m.vocab)==384 and len(BR)==10 and len(set(BR))==10
    assert all(c in m.id and han(c) for c in BR)
    say('torch',t.__version__,'threads',t.get_num_threads(),'device',m.embed.device,'dtype',m.embed.dtype)
    say('fresh bare ~ temperature',TEMP,'seeds from',START,'target',TARGET,'limit',LIMIT,'batch',BS)
    say('stop q=12..40 first eligible Han second hit, A Han gap=6..20. bridge',BR,'reverse halves',REV,'bridge length',len(BR),'second gap',GAP)
    say('A natural; B from ~X vocabulary with exclusions. B and two SHUF seed offsets',B_SEED,L1_SEED,L2_SEED)
    rows = collect()
    setup(rows)
    measure(rows)
    details(rows)
    ritual = poem(m,20261227)
    Path('poem.txt').write_text(ritual+'\n',encoding='utf-8')
    say('stock ritual seed 20261227 poem.txt sha256',sha('poem.txt'))
    say('checks',dict(checks))
    say('maximum absolute errors; tolerance',EPS)
    for key,val in sorted(err.items()):
        say(f'{key:30s} {val:.3e}')
    say('weight after',sha(WEIGHT))
    say('PREREG after',sha('PREREG.md'))
    assert sha(WEIGHT)==digest and sha('PREREG.md')==reg
    say('PASS: stock checks, layouts, conservation, conditional weights and decomposition. Weights and registration unchanged during run.')


if __name__=='__main__':
    with open('output.txt','w',encoding='utf-8') as out:
        run()
