"""D124. From this directory run with the campaign dpy wrapper, no arguments.
Only previous numerical input: D76's frozen text regression for comparison.
Fresh generation and all interventions are on unmodified stock weights.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
from collections import Counter, defaultdict
from dataclasses import dataclass
import csv
import hashlib
import json
import math
import os
import random

HERE = Path(__file__).resolve().parent
assert Path.cwd() == HERE
sys.path.insert(0, str(HERE.parents[1]))
from tools.common import load, WDIR, ROOT
import torch as th

th.set_num_threads(1)
th.set_default_dtype(th.float64)
th.set_grad_enabled(False)
WEIGHTS = Path(WDIR) / 'model.safetensors'
EXPECTED = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
START, WANTED, LIMIT, BS = 124270001, 512, 2048, 32
TEMP, SIZE = .85, 80
NBOOT, BOOTSEED = 4000, 1242767
PANEL = ('main', 'sham', 'observed')
EPS = 1e-9
errors = defaultdict(float)
counts = Counter()


def log(*s):
    print(*s, flush=True)
    print(*s, file=out, flush=True)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(name, a, b):
    diff = (a - b).abs().max().item()
    assert diff <= EPS, (name, diff)
    errors[name] = max(errors[name], diff)


def norm(a):
    return a / (a.square().mean(-1, keepdim=True) + 1e-6).sqrt()


def hans(c):
    return '\u4e00' <= c <= '\u9fff'


def drawprob(lp):
    z = lp / TEMP
    z[..., 1] = -th.inf
    return z.softmax(-1)


def generate(seeds):
    """Cache old keys and values, doing one new row at a time. Verify the full
    raw and draw distributions in one subsequent unmodified stock call."""
    b = len(seeds)
    gens = [th.Generator().manual_seed(s) for s in seeds]
    ids = th.zeros(b, SIZE, dtype=th.long)
    pred = th.empty(b, SIZE - 1, len(m.vocab))
    keys = defaultdict(lambda: th.empty(b, SIZE, 128))
    vals = defaultdict(lambda: th.empty(b, SIZE, 128))
    prior = defaultdict(lambda: th.zeros(b, 64))

    def score(n, head):
        k = h @ W[n+'.k'].T
        keys[n][:, t, :64] = prior[n]
        keys[n][:, t, 64:] = k[:, 64:]
        prior[n] = k[:, :64]
        q = h @ W[n+'.q'].T
        raw = th.bmm(keys[n][:, :t+1], q.unsqueeze(-1)).squeeze(-1)
        return raw / math.sqrt(128) + W['position.'+str(head)][t, :t+1]

    for t in range(SIZE - 1):
        x = m.embed[ids[:, t]]
        for layer in (0, 1):
            h = norm(x)
            add = 0
            for head in (0, 1):
                n = f'layers.{layer}.heads.{head}'
                a = score(n, head).softmax(-1)
                vals[n][:, t] = h @ W[n+'.v'].T
                pooled = th.bmm(a.unsqueeze(1), vals[n][:, :t+1]).squeeze(1)
                add = add + pooled @ W[n+'.o'].T
            x = x + add
            ff = (norm(x) @ W[f'layers.{layer}.first'].T).relu()
            x = x + ff @ W[f'layers.{layer}.second'].T
        h = norm(x)
        z = h @ m.unembed.T + W['bias'][t]
        joint = th.cat((z, score('pointer', 2)), 1).softmax(1)
        raw = joint[:, :384].scatter_add(1, ids[:, :t+1], joint[:, 384:])
        pred[:, t] = raw
        draws = drawprob(raw.log())
        ids[:, t+1] = th.stack([th.multinomial(pr, 1, generator=g)
                                for pr, g in zip(draws, gens)]).flatten()
    lp = m.forward(ids[:, :-1])
    check('generator_raw', pred, lp.exp())
    check('generator_draw', drawprob(pred.log()), drawprob(lp))
    assert not ids.eq(1).any()
    counts['generation_pages'] += b
    pages = [m.decode(row) for row in ids.tolist()]
    if seeds[0] == START:
        for j in (0, 1):
            assert pages[j] == m.generate('~', SIZE-1, TEMP, seeds[j])
            counts['literal_stock'] += 1
    return pages


@dataclass
class Template:
    seed: int
    text: str
    p: int
    q: int
    i: int
    j: int
    letters: str
    sham: str
    observed: str

    def make(self, panel):
        p,q,i,j = self.p,self.q,self.i,self.j
        a,b = self.observed if panel=='observed' else self.letters
        x = self.sham if panel=='sham' else self.text[-1]
        text = self.text[:-1]+x
        rows = []
        for layout in [(a,a,b,b), (b,a,a,b), (b,b,a,a), (a,b,b,a)]:
            y = list(text)
            for k,c in zip((p+1,q+1,i,j), layout):
                y[k] = c
            rows.append(''.join(y))
        t = len(text)-1
        positions = [k for k,c in enumerate(text) if c == x]
        if panel!='sham':
            assert positions == [p,q,t]
        else:
            positions = [k for k in positions if k not in {p+1,q+1,i,j}]
            assert not set(k+1 for k in positions[:-1]) & {p+1,q+1,i,j}
        for r,y in enumerate(rows):
            assert len(y)==len(text) and Counter(y)==Counter(rows[0])
            assert y[q-3:]==text[q-3:q+1]+y[q+1]+text[q+2:]
            assert y[max(p-3,0):p+1]==text[max(p-3,0):p+1]
            assert y[t-9:]==text[t-9:] and y.rfind('~')==text.rfind('~')
            assert positions==[k for k,c in enumerate(y) if c==x]
            if panel!='observed':
                assert all(y.rfind(c)==rows[0].rfind(c) for c in set(y))
            if panel!='sham':
                assert suffix_counts(y)==suffix_counts(text)
                assert len({y[k+1] for k in positions[:-1]}) == 1 + r%2
            else:
                # Y followers are protected, but unlike X its earlier left contexts
                # need not be. Count any changes to repeated suffixes in the sham.
                assert all(y[k+1]==text[k+1] for k in positions[:-1])
                if r%2:
                    counts['sham_pairs_suffix_counts_differ'] += int(suffix_counts(y)!=suffix_counts(rows[r-1]))
        for cons,var in zip(rows[::2],rows[1::2]):
            assert {r for r in range(t+1) if cons[r]!=var[r]}=={p+1,i}
            assert (cons[p+1],cons[i])==(var[i],var[p+1])
            assert cons[q-3:]==var[q-3:] and cons[q+1]==cons[p+1]
        for k in range(t+1):
            assert sorted((rows[0][k],rows[2][k]))==sorted((rows[1][k],rows[3][k]))
        counts['layout_'+panel] += 4
        return rows


def suffix_counts(y):
    return tuple(sum(y.startswith(y[-r:],k) for k in range(len(y)-r)) for r in (1,2,3))


def select(page,seed):
    rng = random.Random(1240000000+seed)
    candidates = []
    for t in range(36, SIZE):
        x = page[t]
        if not hans(x) or page[:t].count(x)!=2:
            continue
        p,q = page.index(x),page.rfind(x,0,t)
        if q-p<6 or t-q<11 or not hans(page[p+1]) or not hans(page[q+1]):
            continue
        pool = sorted(set(c for c in page[t-9:t] if hans(c)))
        if len(pool)<2:
            continue
        spare = [k for k in range(1,q) if hans(page[k]) and abs(k-p)>=4
                 and q-k>=4 and page[k-1]!=x]
        pairs = [(i,j) for i in spare for j in spare if abs(i-j)>=4 and page[i-1]!=page[j-1]]
        if pairs:
            candidates.append((t,p,q,pool,pairs))
    if not candidates:
        return None
    t,p,q,pool,pairs = rng.choice(candidates)
    labels = ''.join(rng.sample(pool,2))
    i,j = rng.choice(pairs)
    banned = set(labels) | {page[t],page[i-1],page[j-1]}
    def choose_y(exclude):
        prev = Counter(c for k,c in enumerate(page[:t]) if k not in exclude and hans(c) and c not in banned)
        if prev:
            gap = min(abs(v-2) for v in prev.values())
            return rng.choice(sorted(k for k,v in prev.items() if abs(v-2)==gap))
        return rng.choice([c for c in m.vocab if hans(c) and c not in banned])
    state = rng.getstate()
    slots = {p+1,q+1,i,j}
    sham = choose_y(slots)
    rng.setstate(state)
    old = choose_y(set())  # preserve the original RNG stream for the second panel
    counts['old_sham_lost_hits_templates'] += int(any(page[k]==old for k in slots))
    a,b = page[p+1],page[q+1]
    if a==b:
        b = rng.choice([c for c in pool if c!=a])
    assert a!=b and page[t] not in (a,b)
    return Template(seed,page[:t+1],p,q,i,j,labels,sham,a+b)


def text_fit(y):
    # Frozen D76 feature formula specialized to Han with exactly two old cues.
    assert hans(y[-1]) and y.count(y[-1])==3
    loc = [i for i,c in enumerate(y[:-1]) if c==y[-1]]
    nfollow = len(set(y[k+1] for k in loc))
    value = H['intercept']+H['log_length']*math.log(len(y))
    value += H['log1p_age']*math.log(len(y)-y.rfind('~'))
    value += H['reciprocal_gap']/(len(y)-1-loc[-1])
    for k,c in enumerate(suffix_counts(y),1):
        value += H['log1p_n'+str(k)]*math.log1p(c)
    value += H['log1p_distinct_followers']*math.log1p(nfollow)
    return min(1.,max(0.,value))


def final_states(ids, cache):
    # Replay residual additions using stock attentions and FF activations.
    x = m.embed[ids]
    for layer in (0,1):
        h = norm(x)
        add = 0
        for head in (0,1):
            n = f'layers.{layer}.heads.{head}'
            add = add + (cache[n] @ (h @ W[n+'.v'].T)) @ W[n+'.o'].T
        x = x+add
        x = x+cache[f'layers.{layer}.mlp'] @ W[f'layers.{layer}.second'].T
    return norm(x)


def halves(query,keys):
    # j=0 has no predecessor. Offset is added separately, never transported.
    u = (query[:,None,:64]*keys[:,:,:64]).sum(-1) / math.sqrt(128)
    s = th.cat((th.zeros_like(u[:,:1]),u[:,:-1]),1)
    t = (query[:,None,64:]*keys[:,:,64:]).sum(-1) / math.sqrt(128)
    return s,t


def split(a):
    return a[0::2], a[1::2]  # consensus, varied; rows alternate these throughout


def hhi(a):
    return a.square().sum(-1)


def lse(a):
    return a.logsumexp(-1)


def score(batch,panel):
    rows = [y for d in batch for y in d.make(panel)]
    ids = th.tensor([m.encode(y) for y in rows])
    assert not ids.eq(1).any()
    cch = {}
    P = m.forward(ids,cch)[:,-1].exp()
    stock_slots = cch['copy'][:,-1]
    g = stock_slots.sum(-1)
    t = ids.shape[1]-1
    x = final_states(ids,cch)
    Q = x[:,-1] @ W['pointer.q'].T
    K = x @ W['pointer.k'].T
    S,T = halves(Q,K)
    pos = W['position.2'][t,:t+1]
    slots = S+T+pos
    check('slot_scores',slots,m._scores(x,'pointer',2)[:,-1])
    vocab = x[:,-1] @ m.unembed.T + W['bias'][t]
    C,V = lse(slots),lse(vocab)
    L = C-V
    check('gate_stock',L.sigmoid(),g)
    check('logit',th.logit(g),L)
    check('all_slot_probs',slots.softmax(-1)*g[:,None],stock_slots)
    F = vocab.softmax(-1)*(1-g[:,None])
    check('all_char_probs',F.scatter_add(1,ids,stock_slots),P)
    check('normalization',P.sum(-1),1.)
    elevated = th.cat((vocab,slots+.10),1).softmax(-1)[:,384:].sum(-1)
    check('plus_control',th.logit(elevated)-th.logit(g),.10)
    assert (elevated>g).all()

    # Deliver copies to ids or their paired alternative. No query recomputation.
    def deliver(labels):
        both = th.cat((vocab,slots),1).softmax(-1)
        tok, cp = both[:,:384],both[:,384:]
        paid = th.zeros_like(tok).scatter_add_(1,labels,cp)
        share = cp.sum(-1)
        check('post_accumulation',paid.sum(-1),share)
        return share, tok+paid, paid/share[:,None]
    unchanged,real,copyP = deliver(ids)
    swap = th.arange(len(rows)) ^ 1
    frozen,cross,copyX = deliver(ids[swap])
    assert th.equal(unchanged,frozen)
    check('exact_label_null',unchanged,frozen)
    check('joint_char_reconstruction',real,P)
    check('joint_slot_sum',unchanged,g)
    check('label_swap_normalization',cross.sum(-1),1.)
    counts['exact_null_'+panel] += len(rows)

    # Independently, the only net change is mass(early slot)-mass(spare)
    # paid to the swapped character instead of the original one.
    r = th.arange(len(rows))
    early = th.tensor([d.p+1 for d in batch]).repeat_interleave(4)
    spare = th.tensor([d.i for d in batch]).repeat_interleave(4)
    dm = stock_slots[r,early]-stock_slots[r,spare]
    reconstructed = P.clone()
    reconstructed[r,ids[r,early]] -= dm
    reconstructed[r,ids[r,spare]] += dm
    check('post_score_exchange',reconstructed,cross)
    check('label_tv',(cross-P).abs().sum(-1)/2,dm.abs())

    out = {}
    def levels(name,a):
        ac,av = split(a)
        out[name+'_a'],out[name+'_v'],out['d'+name] = ac,av,ac-av
    levels('g',g)
    levels('C',C)
    levels('V',V)
    levels('L',th.logit(g))
    out['minus_dV'] = -out['dV']
    check('delta_logit',out['dL'],out['dC']+out['minus_dV'])
    out['abs_dg'] = out['dg'].abs()
    out['frac_up'] = (out['dg']>0).double()
    out['frac_abs_gt01'] = (out['dg'].abs()>.010).double()
    out['ctrl_g'] = sum(split(elevated-g))*.5
    levels('H',hhi(P))
    levels('peak',P.amax(-1))
    levels('copyH',hhi(copyP))
    levels('slotH',hhi(stock_slots/g[:,None]))
    levels('entropy',-(P*P.log()).sum(-1))
    c_x,v_x = split(hhi(cross))  # agreeing scores with varied labels; vice versa
    out['HL_at_v'] = v_x-out['H_v']
    out['HL_at_a'] = out['H_a']-c_x
    out['HL'] = (out['HL_at_v']+out['HL_at_a'])/2
    out['HS'] = ((c_x-out['H_v'])+(out['H_a']-v_x))/2
    check('H_patch_sum',out['HL']+out['HS'],out['dH'])
    out['TV_labels'] = sum(split(dm.abs()))/2
    out['TV_full'] = (P[::2]-P[1::2]).abs().sum(-1)/2
    out['TV_scores'] = (P[swap]-cross).abs().sum(-1).reshape(-1,2).mean(-1)/2
    levels('recentP',P[r,ids[r,th.tensor([d.q+1 for d in batch]).repeat_interleave(4)]])
    if panel=='main':
        levels('fit',th.tensor([text_fit(y) for y in rows]))

    # All four combinations of final pointer scores; V stays at recipient value.
    sa,sv = split(S)
    ta,tv = split(T)
    qa,qv = split(Q)
    ka,kv = split(K)
    ca,cv = split(C)
    va,vv = split(V)
    ga,gv = split(g)
    mask = th.zeros_like(sv,dtype=th.bool)
    for z,d in enumerate(batch):
        mask[z*2:z*2+2,d.p+1] = True
        mask[z*2:z*2+2,d.q+1] = True
    assert (mask.sum(1)==2).all()
    levels('match_share',((stock_slots/g[:,None])*mask.repeat_interleave(2,0)).sum(1))
    for key,src,other in [('S',sa+tv,sv+ta),('T',sv+ta,sa+tv)]:
        ch,cr = lse(src+pos),lse(other+pos)
        out['C_'+key] = ch-cv
        out['C_rev_'+key] = cr-ca  # actually subtract agreement: reverse sign
        out['g_'+key] = (ch-vv).sigmoid()-gv
        out['g_rev_'+key] = (cr-va).sigmoid()-ga
        out['C_abs_'+key] = (ch-cv).abs()
        out['C_sym_'+key] = ((ch-cv)+(ca-cr))/2
        narrow = lse(th.where(mask,src,sv+tv)+pos)
        out['Cm_'+key] = narrow-cv
        out['Cm_abs_'+key] = (narrow-cv).abs()
        out['gm_'+key] = (narrow-vv).sigmoid()-gv
    check('C_patch_sum',out['C_sym_S']+out['C_sym_T'],out['dC'])
    out['C_interaction'] = ca-cv-out['C_S']-out['C_T']
    out['T_abs_minus_S_abs'] = out['C_abs_T']-out['C_abs_S']
    out['g_both'] = (ca-vv).sigmoid()-gv
    out['g_V_after'] = ga-(ca-vv).sigmoid()
    check('g_patch_sum',out['g_both']+out['g_V_after'],out['dg'])
    check('combined_patch',lse(sa+ta+pos)-vv,th.logit(gv+out['g_both']))
    cq = lse(sum(halves(qa,kv))+pos)
    ck = lse(sum(halves(qv,ka))+pos)
    out['C_sym_Q'] = ((cq-cv)+(ca-ck))/2
    out['C_sym_K'] = ((ck-cv)+(ca-cq))/2
    check('QK_patch_sum',out['C_sym_Q']+out['C_sym_K'],out['dC'])
    # Purely descriptive curvature: pool bids between *winners* within arm.
    def logmean(c):
        return lse(c.reshape(-1,2))-math.log(2)
    pooled_a,pooled_v = logmean(ca),logmean(cv)
    out['C_pool'] = (pooled_a-pooled_v).repeat_interleave(2)
    out['g_pool'] = ((pooled_a-logmean(va)).sigmoid()-(pooled_v-logmean(vv)).sigmoid()).repeat_interleave(2)
    out['g_curve'] = out['dg']-out['g_pool']
    out['C_curve'] = out['dC']-out['C_pool']
    for c,z,g0 in ((ca,va,ga),(cv,vv,gv)):
        total = (c.exp()+z.exp()).reshape(-1,2)
        check('winner_pooling',(g0.reshape(-1,2)*total).sum(-1)/total.sum(-1),
              (logmean(c)-logmean(z)).sigmoid())
    assert all(th.isfinite(k).all() for k in out.values())
    return {k:v.reshape(-1,2) for k,v in out.items()}


def run_panels(templates):
    # Use exactly the visible prefix length each time, not a padded score row.
    groups = defaultdict(list)
    for j,d in enumerate(templates):
        groups[len(d.text)].append(j)
    scores = {p:{} for p in PANEL}
    natural = th.empty(len(templates))
    for length,jj in sorted(groups.items()):
        for a in range(0,len(jj),8):
            idx = jj[a:a+8]
            batch = [templates[j] for j in idx]
            cache = {}
            m.forward(th.tensor([m.encode(d.text) for d in batch]),cache)
            natural[idx] = cache['copy'][:,-1].sum(-1)
            for p in PANEL:
                vals = score(batch,p)
                for key,value in vals.items():
                    if key not in scores[p]:
                        scores[p][key] = th.full((len(templates),2),th.nan)
                    scores[p][key][idx] = value
    for p in PANEL:
        assert counts['layout_'+p] == counts['exact_null_'+p] == len(templates)*4
        assert all(th.isfinite(arr).all() for arr in scores[p].values())
    return scores,natural


def save_trace(templates,scores,nat):
    cols = list(scores['main'])
    with open('trace.tsv','w',encoding='utf8',newline='') as f:
        writer = csv.writer(f,delimiter='\t',lineterminator='\n')
        writer.writerow(['seed','panel','prefix_json','t','p','q','i','j','terminal','winner','other','g_original']+cols)
        for k,d in enumerate(templates):
            for panel in PANEL:
                pair = d.observed if panel=='observed' else d.letters
                last = d.sham if panel=='sham' else d.text[-1]
                for a in (0,1):
                    writer.writerow([d.seed,panel,json.dumps(d.text,ensure_ascii=False),len(d.text)-1,
                                     d.p,d.q,d.i,d.j,last,pair[a],pair[1-a],float(nat[k])]
                                    +[format(float(scores[panel][s][k,a]),'.15g') if s in scores[panel] else '' for s in cols])
    log('trace.tsv sha256',sha('trace.tsv'),'rows',len(templates)*len(PANEL)*2)


def bootstrap(x):
    # x[n,k]; same resample counts for every quantity, including sham differences
    n = x.shape[0]
    gen = th.Generator().manual_seed(BOOTSEED)
    picks = th.randint(n,(NBOOT,n),generator=gen)
    w = th.zeros((NBOOT,n)).scatter_add_(1,picks,th.ones_like(picks,dtype=x.dtype))
    boot = w @ x / n
    lo,hi = th.quantile(boot,th.tensor([.025,.975]),dim=0)
    return th.stack([x.mean(0),lo,hi],dim=1)


def summary(templates,scores,nat):
    n = len(templates)
    old_agree = th.tensor([d.text[d.p+1]==d.text[d.q+1] for d in templates])
    coupled = {p:{k:v.mean(-1) for k,v in scores[p].items()} for p in PANEL}
    main,sham,sens = [coupled[p] for p in PANEL]
    summaries = {f'{p}.{k}':v for p in PANEL for k,v in coupled[p].items()}
    for key in ('dg','dH','HL','dL','dC','minus_dV','abs_dg'):
        summaries['net.'+key] = main[key]-sham[key]
    summaries['main.dg_minus_fit'] = main['dg']-main['dfit']
    summaries['main.abs_balanced_dg'] = main['dg'].abs()
    summaries['main.opp_signs'] = (scores['main']['dg'].prod(-1)<0).double()
    stats = dict(zip(summaries,bootstrap(th.stack(list(summaries.values()),1)).tolist()))
    log(f'Paired 95% percentile intervals, {NBOOT} whole-template resamples, seed {BOOTSEED}. Mean [lo, hi] in raw units.')
    log('a=agreement, v=varied; d = a - v. C,V,L=log slot sum, log vocabulary sum, logit(g), in nats.')
    log('H=sum P²; HL=labels alone (average of paths at varied and agreeing scores), HS=score remainder.')
    log('S=shifted, T=target; _rev_=reverse (varied into agreement); _sym_=order-averaged contribution, agreeing minus varied.')
    log('Cm and gm patch only the two original follower slots. Q,K=query vs keys. net=main minus sham.')
    for name,(mean,lo,hi) in stats.items():
        log(f'{name:29s} {mean:+.7f} [{lo:+.7f}, {hi:+.7f}]')
    log('Percent or percentage-point scale (same endpoints):')
    for key in ['main.g_v','main.g_a','main.dg','main.dfit','main.dg_minus_fit','main.abs_dg','main.frac_up',
                'main.opp_signs','main.frac_abs_gt01','main.g_S','main.g_T','main.g_both','main.g_V_after',
                'main.g_rev_S','main.g_rev_T','main.gm_S','main.gm_T','main.g_pool','main.g_curve',
                'main.ctrl_g','main.H_v','main.H_a','main.dH','main.HL','main.HL_at_v','main.HL_at_a','main.HS',
                'main.peak_v','main.peak_a','main.dpeak','main.dcopyH','main.dslotH','main.TV_labels','main.TV_full',
                'main.drecentP','main.match_share_v','main.match_share_a','sham.dg','sham.dH','sham.HL',
                'net.dg','net.dH','observed.dg','observed.dH','observed.HL','observed.abs_dg']:
        est,lo,hi = stats[key]
        log(f'{key:29s} {est*100:+.4f} [{lo*100:+.4f}, {hi*100:+.4f}] pp')
    sd = main['dg'].std().item()
    log(f'Planning: n=512 assumed SD 0.05 normal two-sided 5%, 80% power MDE {2.80*.05/math.sqrt(512):.5f}. Actual balanced SD {sd:.7f}; normal MDE {2.80*sd/math.sqrt(n):.7f}.')
    log('Single swaps:',scores['main']['dg'].numel(),'up',int((scores['main']['dg']>0).sum()),'exact ties',int((scores['main']['dg']==0).sum()),
        'over 0.010 absolute',int((scores['main']['dg'].abs()>.01).sum()))
    log('Descriptive no-rewrite g by original followers (not matched between groups):')
    for b in (True,False):
        flag = (old_agree==b)
        if flag.any():
            log('original agree' if b else 'original varied',f'n={int(flag.sum())} g={nat[flag].mean():.7f}',
                f'main dg={main["dg"][flag].mean():+.7f} observed dg={sens["dg"][flag].mean():+.7f} observed dH={sens["dH"][flag].mean():+.7f}')
    if old_agree.any() and (~old_agree).any():
        log(f'original between-group g gap {(nat[old_agree].mean()-nat[~old_agree].mean()):+.7f}')
    q = th.tensor([.05,.5,.95])
    for key,val in [('single dg',scores['main']['dg']),('balanced dg',main['dg']),('balanced dH',main['dH'])]:
        log('descriptive quantiles 05/50/95',key,' '.join(f'{z:+.7f}' for z in th.quantile(val,q)))
    _,gl,gu = stats['main.dg']
    if n<256:
        gd=hd='DESCRIPTIVE ONLY'
    else:
        gd = 'SUPPORTED' if gl>.010 and stats['net.dg'][1]>0 else ('REFUTED' if gu<.010 else 'UNRESOLVED')
        hd = 'SUPPORTED' if min(stats[k][1] for k in ('main.dH','main.HL'))>.005 else ('REFUTED' if min(stats[k][2] for k in ('main.dH','main.HL'))<.005 else 'UNRESOLVED')
    log('Registered gate opening > +0.010 (1.0000 pp) and positive specificity:',gd,
        '; mean equivalent within [-0.010,+0.010] (±1 point):',gl>-.010 and gu<.010)
    log('Registered concentration full and label-only > +0.005 (0.5000 pp):',hd)
    log('First template, no selection by response; original',json.dumps(templates[0].text,ensure_ascii=False))
    d=templates[0]
    log(f'seed={d.seed} t={len(d.text)-1} p={d.p} q={d.q} i={d.i} j={d.j} cue={d.text[-1]} letters={d.letters} sham={d.sham} observed={d.observed}')
    for a in range(2):
        for z,kind in enumerate(('a','v')):
            text = list(d.text)
            u,v = d.letters[a],d.letters[1-a]
            text[d.p+1],text[d.q+1],text[d.i],text[d.j] = (u,u,v,v) if not z else (v,u,u,v)
            log('main',kind,json.dumps(''.join(text),ensure_ascii=False),
                ' '.join(f'{k}={scores["main"][k+"_"+kind][0,a]:.7f}' for k in ['g','H','C','V']))


def main():
    global m,W,H
    pre = sha('PREREG.md')
    log('D124 | Daughter EIM-1 | two old occurrences: does agreement among followers open the gate?')
    log('PREREG.md start',pre)
    log('model.safetensors SHA256 start',sha(WEIGHTS))
    assert sha(WEIGHTS)==EXPECTED
    log('daughter.py',sha(Path(ROOT)/'daughter.py'),'analyze.py',sha('analyze.py'))
    m=load(threads=1)
    W=m.W
    assert th.get_num_threads()==1 and m.embed.device.type=='cpu' and m.embed.dtype==th.float64
    assert len(m.vocab)==384 and m.id['~']==0 and m.id['＊']==1
    log('CPU',th.__version__,m.embed.dtype,'threads',th.get_num_threads(),'nice',os.nice(0),'config',m.c)
    prior = HERE.with_name('20261225-burn-D76')/'output.txt'
    lines = prior.read_text(encoding='utf8').splitlines()
    mark = next(k for k,x in enumerate(lines) if x.startswith('coefficients for H ('))
    H = {k:float(v) for k,v in (line.split() for line in lines[mark+1:mark+16])}
    coef = H['log1p_distinct_followers']
    assert coef == -.167696044 and len(H)==15
    log('D76 output sha256',sha(prior),'coefficient',coef,f'unclipped projection {coef*math.log(2/3):+.7f}')
    log(f'Stock ~ + 79 draws at 0.85. Seeds from {START}; first {WANTED} eligible, cap {LIMIT}. Han cue t=36..79, q-p>=6, t-q>=11. Last 10 chars and later occurrences of both main labels fixed.')
    templates = []
    screened = 0
    for k in range(0,LIMIT,BS):
        seeds = range(START+k,START+k+BS)
        for page,seed in zip(generate(seeds),seeds):
            screened += 1
            d = select(page,seed)
            if d:
                templates.append(d)
            if len(templates)==WANTED:
                break
        if len(templates)==WANTED:
            break
    n = len(templates)
    assert len({d.seed for d in templates})==n and n>1
    cues = Counter(d.text[-1] for d in templates)
    log('Generation full batch pages',counts['generation_pages'],'screened',screened,'last screened seed',START+screened-1,
        'eligible used',n,'unique original prefixes',len(set(d.text for d in templates)),'distinct Han cues',len(cues))
    log('cue histogram',' '.join(c+':'+str(n0) for c,n0 in cues.most_common()))
    log('2026-12-27 repair: initial run stopped before summaries checking old sham positions; PREREG initial bffa90b546dbeb1026296d91556e80255d8e57738ee344128025e93769751154')
    log('old sham selection would lose hits on this many templates:',counts['old_sham_lost_hits_templates'])
    log('sham occurrence counts',sorted(Counter(sum(c==d.sham for k,c in enumerate(d.text[:-1]) if k not in {d.p+1,d.q+1,d.i,d.j}) for d in templates).items()))
    log('D76 counts of repeated final suffix: 2-char',sum(suffix_counts(d.text)[1]>0 for d in templates),'3-char',sum(suffix_counts(d.text)[2]>0 for d in templates))
    log('Range t',min(len(d.text)-1 for d in templates),max(len(d.text)-1 for d in templates),'min unchanged suffix within each pair',min(len(d.text)-max(d.i,d.p+1)-1 for d in templates))
    log('generation and text selection passed. Literal stock checks',counts['literal_stock'])
    scores,nat = run_panels(templates)
    log('PASS all layout, fixed feature, marginal balance, recency, noncue spare and histogram checks; main and sham last occurrences identical across all four.')
    log('per-arm/frozen counts',dict(counts))
    log('Pre-merge g bitwise equal after relabeling',sum(counts['exact_null_'+p] for p in PANEL),'directed tests (main',counts['exact_null_main'],')')
    log('Numerical checks, max absolute error, tolerance 1e-9 except exact label null:')
    for name,value in sorted(errors.items()):
        log(f'  {name:28s} {value:.3e}')
    save_trace(templates,scores,nat)
    summary(templates,scores,nat)
    poem = m.generate('~',80,.85,20261227)
    Path('poem.txt').write_text(poem,encoding='utf8')
    log('Separate ritual 20261227 sha256',sha('poem.txt'))
    log('PREREG.md end',sha('PREREG.md'))
    log('model.safetensors SHA256 end',sha(WEIGHTS))
    assert sha('PREREG.md')==pre and sha(WEIGHTS)==EXPECTED
    log('PASS stock, arithmetic, design and digest gates. No weights written.')


if __name__=='__main__':
    with open('output.txt','w',encoding='utf8') as out:
        main()
