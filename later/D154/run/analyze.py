"""D154. Run from its own directory using the campaign dpy wrapper.
Anchor = cut1 archived donor control only. No analysis code imported from it.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import contextlib, csv, datetime, gzip, hashlib, json, os, time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
assert HERE == Path.cwd()
os.environ['TMPDIR'] = str(HERE)
sys.path.insert(0, str(HERE.parents[1]))
import torch
from tools.common import load, WDIR
from daughter import rms_norm

CUT = HERE.parent / '20261225-burn-D26-repl.cut1'
WEIGHT = Path(WDIR)/'model.safetensors'
PINS = {WEIGHT:'7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90',
        Path('PREREG.md'):'9428d7bbdbe39ab7e69b28bfdb3581e903ca32886035cc87baa51c98731c121f',
        CUT/'donors.tsv':'19297cd0bd693bdcfe4ab22a594ab25046981bb9a7bd165a804f32dbbbe1049f',
        CUT/'fresh.jsonl.gz':'264c750041f4932abaeb0031cf40c02da61f1ccf26e8b13f70395baa29e4a123'}
F64 = torch.float64
PER = '你妳我他她吾汝君自人誰兒女童姊姐娘妹'
SIGNS = '~。，？！\n '
CLOSE = SIGNS + '了嗎呢啊呀嘛吧啦麼'
ORD = '給喚叫教讓'
TARGETS = '愛'+ORD
CARDS = '疼'+TARGETS
METS = ['full','N','mass','inClose','inContent','K']
FULL,N,M,C,W,K = range(6)
CONDS = [FULL,N,K]
SENS = ['K_noStar','N_noSigns']
B, R, BOOTSEED, START, OLD = 512, 2000, 1541227, 154270001, 626260001
TOL = 1e-10


def say(*a):
    print(*a, flush=True)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(stage):
    for path, expected in PINS.items():
        val = sha(path)
        say(stage, 'sha256', path.name, val)
        assert val == expected, path


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')


def label(s):
    return s.replace('\n','⏎').replace(' ','␣')


def fm(x, signed=False):
    return ' '.join(format(float(f), '+.6f' if signed else '.6f') for f in x)


def rank(x, j):
    # Candidate axis first; do not break ties by table order.
    return 1+(x < x[j]).sum(0)


def ranks(x):
    return torch.stack([rank(x,j) for j in range(len(x))])


def build(m, cards):
    w = m.W
    row = w['descriptors'][79] > .30
    pool = [i for i in torch.where(row)[0].tolist() if m.vocab[i]!='愛']
    chars = m.decode(pool)
    k = len(pool)
    j = chars.index('疼')
    assert k == 47 and row.sum()==48 and all(row[m.id[c]] for c in CARDS)
    assert not (w['descriptors'][[10,11]][:,m.encode(ORD)]>.3).any()
    units = w['input.word'].T[pool]
    lengths = units.norm(dim=1)
    scale = lengths[j] / lengths
    donors = units * scale[:,None]
    err = (donors.norm(dim=1)-lengths[j]).abs().max().item()
    assert err < TOL
    # Row layout: k intact, intact 愛, then (k transplants + zero) per card.
    raw = m.embed[pool+[m.id['愛']]]
    trans = torch.cat([donors,torch.zeros_like(donors[:1])])
    base = (w['input.meaning'] @ w['descriptors'][:,m.encode(cards)]).T
    x = torch.cat((raw, (base[:,None,:]+trans[None,:,:]).flatten(0,1)))
    refs = [k]+[chars.index(ch) for ch in ORD]
    assert (x[k+1+j]-x[j]).abs().max() < TOL
    assert m.vocab[1]=='＊' and set(PER).isdisjoint(CLOSE)
    assert all(c in m.id for c in PER+CLOSE)
    groups = [torch.tensor([c in group for c in m.vocab]) for group in (PER,CLOSE)]
    groups.append(~(groups[0]|groups[1]))
    sens = [groups[2] & (torch.arange(len(m.vocab))!=1),
            torch.tensor([c not in PER+SIGNS for c in m.vocab])]
    say('row 79 on',int(row.sum()),'donors',k,chars,'native index',j,'cards',cards,'targets',TARGETS)
    say('same learned-vector norm',float(lengths[j]),'max error',err,'scale range',float(scale.min()),float(scale.max()))
    say('original learned lengths', ' '.join(f'{c}:{float(w["input.word"][:,m.id[c]].norm()):.6f}' for c in CARDS))
    say('PERSON',PER,'CLOSE',label(CLOSE),'group sizes PERSON CLOSE K:',*[int(a.sum()) for a in groups])
    return SimpleNamespace(chars=chars, k=k, j=j, scale=scale, x=x, refs=refs, groups=groups,
                           sens=sens, cards=cards, vocab=m.vocab)


def prefixes(m, old):
    # Stock forward, no cache. Seeding each row separately preserves generate's RNG stream.
    start = OLD if old else START
    nxt, histories, seeds = start, [], []
    hits = 0
    while len(seeds) < B:
        size = min(64, B-len(seeds))
        rr = [torch.Generator().manual_seed(i) for i in range(nxt,nxt+size)]
        h = torch.zeros((size,16),dtype=torch.long)
        for pos in range(1,16):
            lp = m.forward(h[:,:pos])[:,-1]
            lp[:,1] = -torch.inf
            probs = (lp / .85).softmax(-1)
            h[:,pos] = torch.cat([torch.multinomial(p, 1, generator=g) for p,g in zip(probs,rr)])
        if nxt == start:
            for i in range(8):
                hits += (m.generate('~',15,temperature=.85,seed=nxt+i)==m.decode(h[i].tolist()))
            assert hits==8
        ok = ~torch.isin(h,torch.tensor(m.encode('愛疼'))).any(1)
        for i in torch.where(ok)[0].tolist():
            seeds.append(nxt+i)
            histories.append(h[i])
        nxt += size
    h = torch.stack(histories)
    assert not (h==1).any() and seeds[-1]==nxt-1 and len(seeds)==len(set(seeds))==B
    strict = ~torch.isin(h,torch.tensor(m.encode(ORD))).any(1)
    name = 'anchor' if old else 'fresh'
    say(name, 'seeds', f'{start}..{seeds[-1]}', 'drawn',nxt-start,'accepted',len(seeds),
        'strict',int(strict.sum()),'stock generate',f'{hits}/8','~ + 15 chars T=0.85 masked; append at 16')
    if old:
        with gzip.open(CUT/'fresh.jsonl.gz','rt',encoding='utf8') as src:
            expected=[]
            for i,line in enumerate(src):
                prefix=json.loads(line)[:16]
                if not set(prefix).intersection('愛疼'):
                    expected.append((OLD+i,prefix))
                    if len(expected)==B:
                        break
        matches = sum(a==b for a,b in zip(expected,zip(seeds,map(m.decode,h.tolist())),strict=True))
        say('cut1 seed+prefix exact',f'{matches}/{B}')
        assert matches==B
    with open(name+'-prefixes.jsonl','w',encoding='utf8') as f:
        for s,row,ok in zip(seeds,h.tolist(),strict.tolist()):
            print(json.dumps(dict(seed=s,prefix=m.decode(row),strict=ok),ensure_ascii=False),file=f)
    return h, strict


def append_vocab(m,h,choices):
    """Evaluate parallel last-position alternatives. No alternative sees another.
    At each layer compute the common history and all possible self keys separately.
    The left half of the final key belongs to the previous character, not the edit.
    """
    x = m.embed[h]
    b,t,d = x.shape
    z = choices.unsqueeze(0).expand(b,-1,-1)
    mid = d//2
    w = m.W
    for l in range(m.c['layers']):
        root = 'layers.'+str(l)
        u,v = rms_norm(x),rms_norm(z)
        context,step = 0,0
        for a in range(m.c['heads']):
            name = root+'.heads.'+str(a)
            Q,H,V,O = (w[name+'.'+suffix].T for suffix in 'qkvo')
            q = v @ Q
            k = u @ H
            history_keys = torch.cat((torch.nn.functional.pad(k[:,:-1,:mid],(0,0,1,0)), k[:,:,mid:]),2)
            selfk = torch.cat((k[:,-1:,:mid].expand(-1,v.shape[1],-1),v @ H[:,mid:]),2)
            scores = torch.cat((q @ history_keys.transpose(1,2), (q*selfk).sum(2,keepdim=True)),2)
            alpha = (scores / d**.5 + w[f'position.{a}'][t,:t+1]).softmax(2)
            values = u @ V
            step = step + (alpha[:,:,:t] @ values + alpha[:,:,t:]*(v @ V)) @ O
            if l==0:
                context = context + m._scores(u,name,a).softmax(-1) @ values @ O
        def mlp(y):
            r = (rms_norm(y) @ w[root+'.first'].T).relu()
            return y + r @ w[root+'.second'].T
        if l==0:
            x = mlp(x+context)
        z = mlp(z+step)
    return (rms_norm(z) @ m.unembed.T + w['bias'][t]).softmax(-1)


def gate_vocab(m,h,plan,p):
    # The unknown id cannot be in a sampled history. Borrow its *input* slot
    # to exercise the exact final-position stock path for transplants only.
    k,j = plan.k,plan.j
    ids = m.encode(plan.chars+'愛')
    ix = list(range(k+1))
    for a in range(len(plan.cards)):
        ix.extend((a+1)*(k+1)+d for d in [j, k, plan.chars.index('等')])
    err = 0.
    original = m.embed
    try:
        m.embed = original.clone()
        for col in ix:
            if col>k:
                m.embed[1] = plan.x[col]
            seq = torch.cat((h,h.new_full((len(h),1),1 if col>k else ids[col])),1)
            cache={}
            full = m.forward(seq,cache)[:,-1].exp()
            vocab = full.scatter_add(1,seq,-cache['copy'][:,-1])
            baseline = vocab/vocab.sum(1,keepdim=True)
            err = max(err,float((p[:,col]-baseline).abs().max()))
    finally:
        m.embed = original
    say('vocabulary reader vs stock forward subtract copy, intact + donor and zero controls:',
        len(ix),'arms x',len(h),'prefixes, max abs',err)
    assert err<TOL


def term(p,q):
    # Individual JS contributions for nonnegative vectors with positive entries.
    mix = (p+q)*.5
    return .5*(p*(p/mix).log2() + q*(q/mix).log2())


def normalize(x):
    return x/x.sum(-1,keepdim=True)


def partition(p,q,split):
    """Inputs normalized after excluding PERSON, closure block first.
    Weight each within-class KL by original mass/2, not half irrespective of mass.
    Compare with unconditional JS computed directly, independently of the partition.
    """
    n = term(p,q).sum(-1)
    within=[]
    mass=0.
    for sub in (slice(0,split),slice(split,None)):
        x,y=p[...,sub],q[...,sub]
        a,b=x.sum(-1,True),y.sum(-1,True)
        mass = mass + term(a,b).squeeze(-1)
        mu=(x+y)/(a+b)
        weighted=.5*(x*((x/a)/mu).log2()+y*((y/b)/mu).log2()).sum(-1)
        within.append(weighted)
    result=torch.stack((n,mass,*within),-1)
    error = float((n-mass-sum(within)).abs().max())
    assert error<TOL and result.min()>-TOL
    return result,error


def known_answers():
    # Positive artificial probability vectors for exact identity tests, not observations.
    p=torch.tensor([.1,.1,.4,.4],dtype=F64)
    others=torch.tensor([[.4,.4,.1,.1],[.15,.05,.4,.4],[.1,.1,.7,.1]],dtype=F64)
    z,err=partition(p,others,2)
    assert (z[:,0]>0).all() and torch.allclose(z[:,1:],z[:,0].diag(),atol=TOL,rtol=0.)
    say('known-answer mass only / closure only / content only PASS; identity error',err)


def evaluate(m,h,pl,old):
    # Scores [prefix, candidate, target, metric]. Save per-character conditional
    # content costs (averaged over pages) for intact and first-card comparisons.
    k,j = pl.k,pl.j
    npick = 2*(k+1)
    per,close,content = pl.groups
    ix = torch.cat([torch.where(g)[0] for g in (close,content)])
    cut=int(close.sum())
    summaries=[]
    masses=[]
    sens=[]
    symbols=torch.zeros((npick,len(TARGETS),int(content.sum())),dtype=F64)
    avprob=torch.zeros((npick,int(content.sum())),dtype=F64)
    checks = dict(restore=0.,mass_sum=0.,partition=0.,self_js=0.,cond_sum=0.)
    def seen(name,err):
        checks[name]=max(checks[name],float(err))
        assert err < TOL
    for bi,batch in enumerate(h.split(12)):
        p=append_vocab(m,batch,pl.x)
        assert p.min()>0
        if bi==0:
            gate_vocab(m,batch[:8],pl,p[:8])
        seen('restore',(p[:,j]-p[:,k+1+j]).abs().max())
        seen('mass_sum',(p.sum(-1)-1).abs().max())
        rem = p.index_select(-1,ix)
        non = normalize(rem)
        kk = normalize(non[...,cut:])
        for z in (non,kk):
            seen('cond_sum',(z.sum(-1)-1).abs().max())
        mass=torch.stack((rem.sum(-1),non[...,:cut].sum(-1),rem[...,cut:].sum(-1),kk[...,0]),-1)
        assert int(ix[cut])==1
        masses.append(mass)
        avprob += kk[:,:npick].sum(0)
        ss=[normalize(p[:,:npick,g]) for g in pl.sens] if not old else []
        a,aux=[],[]
        for ti,ref in enumerate(pl.refs):
            rr=slice(ref,ref+1)
            f=term(p,p[:,rr]).sum(-1,True)
            parts,err=partition(non,non[:,rr],cut)
            seen('partition',err)
            token=term(kk,kk[:,rr])
            symbols[:,ti] += token[:,:npick].sum(0)
            result=torch.cat((f,parts,token.sum(-1,True)),-1)
            seen('self_js',result[:,ref].abs().max())
            a.append(result)
            if ss:
                aux.append(torch.stack([term(s,s[:,rr]).sum(-1) for s in ss],-1))
        summaries.append(torch.stack(a,2))
        if aux:
            sens.append(torch.stack(aux,2))
    results=torch.cat(summaries)
    symbols /= len(h)
    avprob /= len(h)
    assert (symbols.sum(-1)-results[:,:npick,:,K].mean(0)).abs().max()<TOL
    assert torch.isfinite(results).all() and results.min()>-TOL and results.max()<=1+TOL
    say('integrity max errors:',checks,'JS comparisons',results[...,N].numel(),'known targets self',checks['self_js'])
    return SimpleNamespace(x=results, mass=torch.cat(masses), symbols=symbols, avprob=avprob,
                           sens=torch.cat(sens) if sens else None)


def archive_rows(pl):
    with open(CUT/'donors.tsv',encoding='utf8') as f:
        rows=list(csv.DictReader(f,delimiter='\t'))
    table={(r['outcomes'],r['target'],r['donor']):r for r in rows}
    assert len(table)==len(rows)==len(TARGETS)*2*pl.k
    best=None
    for tag in ('full','nonPERSON'):
        for t in TARGETS:
            block=[table[tag,t,ch] for ch in pl.chars]
            for kind in ('intact','donor'):
                values=[float(r[kind+'_bits']) for r in block]
                assert all(int(r[kind+'_rank'])==1+sum(y<x for y in values) for r,x in zip(block,values))
            entry=block[pl.j]
            win=min(block,key=lambda r:float(r['donor_bits']))['donor']
            say('cut1 numeric recount',tag,t,'intact 疼',entry['intact_rank']+'/47',
                'donor 疼',entry['donor_rank']+'/47','winner',win)
            if tag=='nonPERSON':
                if t=='愛':
                    best=win
                    assert int(entry['intact_rank'])==1
                assert int(entry['donor_rank'])==(13 if t=='愛' else 1)
    return table,best


def anchor(arch,pl,obs):
    avg=obs.x.mean(0)
    errors=[]
    matched=0
    for (tag,t,c),r in arch.items():
        v=FULL if tag=='full' else N
        ti=TARGETS.index(t)
        i=pl.chars.index(c)
        col=avg[:,ti,v]
        intact,don=col[:pl.k],col[pl.k+1:-1]
        vals=[float(pl.scale[i]),float(intact[i]),float(don[i]),float(col[-1])]
        keys=['scale','intact_bits','donor_bits','zero_bits']
        errors.extend(abs(val-float(r[key])) for val,key in zip(vals,keys))
        matched+=int(rank(intact,i)==int(r['intact_rank']) and rank(don,i)==int(r['donor_rank']))
    say('cut1 complete table replay numeric cells',len(errors),'max abs',max(errors),
        'both ranks exact',f'{matched}/{len(arch)}')
    assert matched==len(arch) and max(errors)<TOL
    say('ANCHOR PASS: N intact 疼 vs 愛 1/47; donor 疼 on 疼 vs 愛 13/47, vs 給喚叫教讓 1/47 each (5/5).')


def boot_weights():
    draws=torch.randint(B,(R,B),generator=torch.Generator().manual_seed(BOOTSEED))
    weights=torch.zeros((R,B),dtype=F64)
    weights.scatter_add_(1,draws,torch.ones_like(draws,dtype=F64))
    assert (weights.sum(1)==B).all()
    return weights/B


def interval(w,x):
    samples=w @ x.reshape(B,-1)
    q=torch.tensor([.025,.975],dtype=F64)
    bounds=torch.quantile(samples,q,dim=0)
    return bounds.reshape((2,)+x.shape[1:])


def ci(w,x):
    lo,hi=interval(w,x)
    return f'{float(x.mean()):+.6f} [{float(lo):+.6f}, {float(hi):+.6f}]'


def matrix_table(pl,obs):
    """All comparisons, including the diagonal and zero controls. Zero is not ranked."""
    k=pl.k
    mu=obs.x.mean(0)
    part=obs.mass.mean(0)
    with open('cross.tsv','w',encoding='utf8',newline='') as f:
        out=csv.writer(f,delimiter='\t',lineterminator='\n')
        out.writerow(['card','donor','target','scale','P_N','P_close_given_N','P_K','P_star_given_K']+
                     METS+['rank_full','rank_N','rank_K'])
        for i,card in enumerate(['intact']+list(CARDS)):
            start=i*(k+1)
            cost=mu[start:start+k+1]
            rr=ranks(cost[:k,: ,CONDS])
            for j,c in enumerate(pl.chars+('愛' if i==0 else '0')):
                scale=1. if i==0 else (float(pl.scale[j]) if j<k else 0.)
                for ti,t in enumerate(TARGETS):
                    out.writerow([card,c,t,scale]+part[start+j].tolist()+cost[j,ti].tolist()+
                                 (rr[j,ti].tolist() if j<k else ['-']*3))
    say('cross.tsv columns: card donor target scale P_N P_close_given_N P_K P_star_given_K',
        *METS,'rank_full rank_N rank_K')
    say('intact targets and 疼-card controls: P_N, P_close_given_N, P_K, P_star_given_K')
    for name,ix in [('intact '+c,pl.chars.index(c) if c!='愛' else k) for c in CARDS]+[('疼 zero',2*k+1),('疼 meanOthers',-1),('疼 等',k+1+pl.chars.index('等'))]:
        val=part[ix] if ix>=0 else part[[k+1+i for i in range(k) if i!=pl.j]].mean(0)
        say(name,fm(val),' '.join(f'{float(x):.2%}' for x in val))


def donor_blocks(x,k):
    return x[:,k+1:].unflatten(1,(len(CARDS),k+1))


def describe_ranks(pl,obs,strict,w,rival):
    k,j=pl.k,pl.j
    d=donor_blocks(obs.x,k)
    a=d[:,0]
    intact=obs.x[:,:k]
    mu=a.mean(0)
    rr=rank(mu[:k],j)
    ir=rank(intact.mean(0),j)
    ii=pl.chars.index(rival)
    say('\nP1 | rows in order',TARGETS,'n',B,'; closest = lowest JS. Top decile here ranks 1..4.')
    for f in CONDS:
        say(METS[f],'intact ranks',' '.join(map(str,ir[:,f].tolist())),
            'donor ranks',' '.join(map(str,rr[:,f].tolist())))
        for ti,t in enumerate(TARGETS):
            best=int(mu[:k,ti,f].argmin())
            nearest=next(int(i) for i in mu[:k,ti,f].argsort() if i!=j)
            say(METS[f],t,'intact',f'{ir[ti,f]}/{k}','donor',f'{rr[ti,f]}/{k}',
                'bits',f'{mu[j,ti,f]:.6f}','zero',f'{mu[k,ti,f]:.6f}',
                'best',pl.chars[best],f'{mu[best,ti,f]:.6f}',
                'bestOther',pl.chars[nearest],f'{mu[nearest,ti,f]:.6f}',
                'worst',f'{mu[:k,ti,f].max():.6f}',
                'other-minus-疼',ci(w,a[:,nearest,ti,f]-a[:,j,ti,f]),
                'zero-minus-疼',ci(w,a[:,k,ti,f]-a[:,j,ti,f]))
    say('N distances and terms [full, N, mass, within-CLOSE, within-content, K]')
    for ti,t in enumerate(TARGETS):
        ri=next(int(i) for i in mu[:k,ti,N].argsort() if i!=j)
        others=mu[[x for x in range(k) if x!=j],ti].mean(0)
        say('distance',t,'疼',fm(mu[j,ti]))
        for name,x in [(rival,mu[ii,ti]),('zero',mu[k,ti]),('field',others),('bestOther:'+pl.chars[ri],mu[ri,ti])]:
            say('distance',t,name,fm(x),'minus 疼',fm(x-mu[j,ti],True))
        say(t,rival,'minus 疼, N',ci(w,a[:,ii,ti,N]-a[:,j,ti,N]),'K',ci(w,a[:,ii,ti,K]-a[:,j,ti,K]))
    # Rerank in each bootstrap draw, including the choice among all competitors.
    sam=w @ intact[:,:k,0,N]
    rb=1+(sam<sam[:,j:j+1]).sum(1)
    joint=(rb==1)
    say('intact N vs 愛 boot rank1',f'{int(joint.sum())}/{R}')
    for f in [N,K]:
        vals=(w @ a[:,:k,:,f].reshape(B,-1)).reshape(R,k,-1)
        r=1+(vals<vals[:,j:j+1]).sum(1)
        if f==N:
            joint &= (r[:,0]>=5) & (r[:,1:]==1).all(1)
        for ti,t in enumerate(TARGETS):
            lo,hi=torch.quantile(r[:,ti].double(),torch.tensor([.025,.975],dtype=F64),interpolation='nearest')
            say('bootstrap',METS[f],t,'rank95',f'[{int(lo)}, {int(hi)}]','rank1',f'{int((r[:,ti]==1).sum())}/{R}',
                'topDecile',f'{int((r[:,ti]<=4).sum())}/{R}')
    say('P1 paired bootstrap pattern',f'{int(joint.sum())}/{R}')
    tests=[int(ir[0,N])==1,int(rr[0,N])>=5]+[int(x)==1 for x in rr[1:,N]]
    v='REPLICATED' if all(tests) else 'PARTIAL' if any(tests) else 'REFUTED'
    say('P1',v,'fresh N donor 疼 vs 愛',f'{rr[0,N]}/{k}','intact',f'{ir[0,N]}/{k}',
        'ordinary N first',f'{int((rr[1:,N]==1).sum())}/5',
        'ordinary K first',f'{int((rr[1:,K]==1).sum())}/5','K donor vs 愛',f'{rr[0,K]}/{k}',
        'K intact vs 愛',f'{ir[0,K]}/{k}')
    for f in [N,K]:
        say('strict',int(strict.sum()),METS[f],'donor ranks',rank(a[strict,:k,:,f].mean(0),j).tolist(),
            'intact',rank(intact[strict,:,:,f].mean(0),j).tolist())
    sens=obs.sens.mean(0)
    for f,key in enumerate(SENS):
        z=sens[k+1:,:,f]
        say('sensitivity',key,'donor ranks',rank(z[:k],j).tolist(),'intact',rank(sens[:k,:,f],j).tolist())
        say(key,'native',fm(z[j]),'zero',fm(z[k]),'best',''.join(pl.chars[i] for i in z[:k].argmin(0)))
    with open('sensitivity.tsv','w',encoding='utf8',newline='') as out:
        pr=csv.writer(out,delimiter='\t',lineterminator='\n')
        pr.writerow(['treatment','candidate','target']+SENS)
        for i,ch in enumerate(pl.chars+'愛'+pl.chars+'0'):
            for ti,t in enumerate(TARGETS):
                pr.writerow(['intact' if i<=k else '疼',ch,t]+sens[i,ti].tolist())
    return v,rr


def symbols(pl,obs,rival):
    # The K decomposition is additive by output character. No interpretation of a
    # particular token as a literal content word or a stand-alone significance test.
    k,j=pl.k,pl.j
    names=[v for v,keep in zip(pl.vocab,pl.groups[2].tolist()) if keep]
    assert names[0]=='＊'
    ss=obs.symbols[k+1:]
    pp=obs.avprob[k+1:]
    others=[i for i in range(k) if i!=j]
    r=pl.chars.index(rival)
    def show(arr,how='abs'):
        order=arr.abs() if how=='abs' else arr
        return ' '.join(f'{names[i]}:{float(arr[i]):+.6f}' for i in order.argsort(descending=True)[:6].tolist())
    say('\nK output contributions (descriptive, leading absolute terms in JS bits; ＊ unmasked)')
    with open('content.tsv','w',encoding='utf8',newline='') as out:
        table=csv.writer(out,delimiter='\t',lineterminator='\n')
        table.writerow(['target','symbol','P_target','P_native','P_zero','P_others','P_'+rival,'JS_native','JS_zero','JS_others','JS_'+rival])
        for ti,t in enumerate(TARGETS):
            s=ss[:,ti]
            say(t,'native JS',show(s[j]))
            say(t,'mean rival minus native',show(s[others].mean(0)-s[j]))
            say(t,rival,'minus native',show(s[r]-s[j]))
            cols=torch.stack([obs.avprob[pl.refs[ti]],pp[j],pp[k],pp[others].mean(0),pp[r],s[j],s[k],s[others].mean(0),s[r]],1)
            for ch,row in zip(names,cols.tolist()):
                table.writerow([t,ch]+row)
    for name,vec in [(rival,ss[r]),('zero',ss[k]),('field',ss[others].mean(0))]:
        diff=vec-ss[j]
        delta=diff[1:].mean(0)-diff[0]
        say('K ordinary-minus-愛 gain vs',name,show(delta),'sum',f'{delta.sum():+.6f}')
        if name=='field':
            selected=delta.abs().argsort(descending=True)[:8].tolist()
            say('K top field gap symbols mean P(K-normalized): 疼 zero field',rival,*TARGETS,'ordinaryMean')
            for i in selected:
                probs=torch.cat((torch.stack((pp[j,i],pp[k,i],pp[others,i].mean(),pp[r,i])),obs.avprob[pl.refs,i],obs.avprob[pl.refs[1:],i].mean().reshape(1)))
                say('P_K',names[i],fm(probs),' '.join(f'{float(x):.2%}' for x in probs))


def contrast(gain):
    # gain[page, card, target, metric] with cards 疼 愛 給 喚 叫 教 讓.
    on=gain[:,0,1:].mean(1)
    a0=gain[:,0,0]
    off=[]
    gaps=[]
    for t in range(1,len(TARGETS)):
        use=[i for i,c in enumerate(CARDS) if c not in ('疼',TARGETS[t])]
        paired=[i for i in use if CARDS[i]!='愛']
        assert len(use)==5 and len(paired)==4
        off.append(gain[:,use,t].mean(1))
        gaps.append((gain[:,paired,t]-gain[:,paired,0]).mean(1))
    other=torch.stack(off,1).mean(1)
    doff=torch.stack(gaps,1).mean(1)
    return {'A_love':a0,'A_on':on,'A_off':other,'A_interaction':on-other,'2off-on':2*other-on,
            'D_on':on-a0,'D_other':doff,'D_interaction':on-a0-doff}


def test_effects(pl,obs,strict,w,rr,rival):
    d=donor_blocks(obs.x,pl.k)
    j,k=pl.j,pl.k
    others=[i for i in range(k) if i!=j]
    reduced=[i for i in others if pl.chars[i] not in ORD]
    native=d[:,:,j]
    gain=d[:,:,others].mean(2)-native
    main=contrast(gain)
    say('\nP2 and P3 | positive gain favours 疼 donor; bits per prefix, mean and paired 95% CI')
    say('columns',*METS)
    for key,val in main.items():
        say(key,fm(val.mean(0),True))
        for f in (N,M,C,W,K):
            say(key,METS[f],ci(w,val[:,f]))
    gap=main['D_on']
    closure=gap[:,M]+gap[:,C]
    bar=2*closure-gap[:,N]
    dn=interval(w,gap[:,N])
    limits=interval(w,bar)
    assert (gap[:,N]-closure-gap[:,W]).abs().max()<TOL
    drops=int(((rr[1:,N]<=4)&(rr[1:,K]>4)).sum())
    v2='SUPPORTED' if (dn[0]>0 and limits[0]>0 and drops>=3) else (
       'REFUTED' if dn[1]<=0 or (limits[1]<=0 and drops<3) else 'PARTIAL')
    say('P2',v2,'D_on N',ci(w,gap[:,N]),'mass+inClose',ci(w,closure),'2*closure-D',ci(w,bar),
        'ordinary lose top decile',f'{drops}/5','required 3/5')
    if gap[:,N].mean()>0:
        say('signed mass+inClose / D',f'{closure.mean()/gap[:,N].mean():.2%}',
            'signed inContent / D',f'{gap[:,W].mean()/gap[:,N].mean():.2%}')
    for name,ix in [('zero',k),(rival,pl.chars.index(rival))]:
        r=contrast(d[:,:,ix]-native)
        for key in ['A_love','A_on','A_off','D_on','D_other']:
            say(name,'minus native',key,fm(r[key].mean(0),True),'N CI',ci(w,r[key][:,N]),'K CI',ci(w,r[key][:,K]))
    say('checks, columns A_love A_on A_off A_interaction 2off-on D_on D_other D_interaction')
    for label1,arr in [('exclude ordinary donors',d[:,:,reduced].mean(2)-native),('strict',gain[strict])]:
        m=contrast(arr)
        for f in (N,K):
            say(label1,'n',len(arr),'rivals',len(reduced) if label1!='strict' else len(others),METS[f],fm([x[:,f].mean() for x in m.values()],True))
    for f in (N,K):
        lo=interval(w,main['A_off'][:,f])[0]
        ownlo=interval(w,main['A_on'][:,f])[0]
        retain=interval(w,main['2off-on'][:,f])
        call='TRANSFERABLE' if lo>0 and retain[0]>0 else 'CARD-CONCENTRATED' if ownlo>0 and retain[1]<0 else 'UNRESOLVED'
        if f==N:
            v3=call
        say('P3',METS[f],call,'off/on',f"{main['A_off'][:,f].mean()/main['A_on'][:,f].mean():.2%}",
            'D_interaction',ci(w,main['D_interaction'][:,f]))
        say(METS[f],'crossed cards | ranks on targets',TARGETS,'; gain A ; zero minus native (diagonal included in table only)')
        mu=d.mean(0)
        off_rank=[]
        off_gain=[]
        off_zero=[]
        for idx,c in enumerate(CARDS):
            row=rank(mu[idx,:k,:,f],j)
            delta=gain[:,idx,:,f].mean(0)
            zero=mu[idx,k,:,f]-mu[idx,j,:,f]
            say('card',c,METS[f],'ranks',*row.tolist(),'; A',fm(delta,True),'; zero',fm(zero,True))
            for ti,t in enumerate(TARGETS):
                if ti>0 and c!='疼' and t!=c:
                    off_rank.append(int(row[ti]))
                    off_gain.append(float(delta[ti]))
                    off_zero.append(float(zero[ti]))
        n=len(off_rank)
        assert n==25 and abs(sum(off_gain)/n-main['A_off'][:,f].mean())<TOL
        say(METS[f],'off ordinary ranks first',f'{off_rank.count(1)}/{n}',
            'topDecile',f'{sum(x<=4 for x in off_rank)}/{n}', 'median',sorted(off_rank)[n//2],
            'better than field',f'{sum(x>0 for x in off_gain)}/{n}', 'better than zero',f'{sum(x>0 for x in off_zero)}/{n}')
        say(METS[f],'ordinary per target | on A vs off A, specificity on vs paired specificity off')
        for t in range(1,len(TARGETS)):
            use=[i for i,c in enumerate(CARDS) if c not in ('疼',TARGETS[t])]
            both=[i for i in use if CARDS[i]!='愛']
            a=gain[:,0,t,f]; b=gain[:,use,t,f].mean(1)
            e=a-gain[:,0,0,f]; g=(gain[:,both,t,f]-gain[:,both,0,f]).mean(1)
            say(METS[f],TARGETS[t],fm([z.mean() for z in [a,b,e,g]],True),'interaction A',ci(w,a-b),'D',ci(w,e-g))
    with open('paired-effects.tsv','w',encoding='utf8',newline='') as f:
        out=csv.writer(f,delimiter='\t',lineterminator='\n')
        out.writerow(['fresh_index','strict']+[key+'_'+s for key in main for s in METS])
        for i,row in enumerate(torch.cat(list(main.values()),1).tolist()):
            out.writerow([i,int(strict[i])]+row)
    return v2,v3


@torch.inference_mode()
def run():
    check('pre')
    say('D154 | conditional JS | source 20261225-burn-D26-repl.cut1, not replacement D26-repl')
    say('analyze.py sha256',sha(__file__),'start',now())
    say('T=1 next vocabulary, copy removed, ＊ retained. JS bits within prefixes, rank by mean.')
    say('2000 paired bootstrap resamples, seed',BOOTSEED,'pointwise 95% percentile')
    try:
        m=load(threads=1)
    except Exception as e:
        say('blocked:',repr(e))
        raise
    say('CPU',m.embed.device,'threads',torch.get_num_threads(),'nice',os.nice(0),'torch',torch.__version__,m.embed.dtype)
    assert m.embed.dtype==F64 and m.embed.device.type=='cpu' and torch.get_num_threads()==1
    assert os.nice(0)>=15
    say('Phase 1: premise audit')
    p=build(m,'疼')
    arch,rival=archive_rows(p)
    known_answers()
    h,_=prefixes(m,True)
    anchor(arch,p,evaluate(m,h,p,True))
    say('cut1 fixed N rival vs 愛:',rival)
    say('Phase 2: untouched seeds',now())
    pl=build(m,CARDS)
    h,strict=prefixes(m,False)
    obs=evaluate(m,h,pl,False)
    matrix_table(pl,obs)
    w=boot_weights()
    v1,rr=describe_ranks(pl,obs,strict,w,rival)
    v2,v3=test_effects(pl,obs,strict,w,rr,rival)
    symbols(pl,obs,rival)
    # The lane's ritual sample is not in any of the comparisons.
    Path('poem.txt').write_text(m.generate('~',80,temperature=.85,seed=20261227),encoding='utf8')
    for artifact in ['poem.txt','anchor-prefixes.jsonl','fresh-prefixes.jsonl','cross.tsv','content.tsv','sensitivity.tsv','paired-effects.tsv']:
        say(artifact,'sha256',sha(artifact))
    check('post')
    say('D154 PASS integrity | P1',v1,'| P2',v2,'| P3',v3,'| deviations: none')
    say('end',now())


if __name__=='__main__':
    with open('output.txt','w',encoding='utf8') as log,contextlib.redirect_stdout(log):
        run()
    print('D154 complete. See output.txt')
