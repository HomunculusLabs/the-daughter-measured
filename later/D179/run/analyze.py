"""D179. Run dpy pages.py and then dpy analyze.py in this directory.

Selection uses only decoded strings, before the measurement process loads weights.
Positions, including the prompt, are zero-based. Units are conditional fractions
for q and g, percentage points (pp) for probability differences. No fitting.
"""
import sys
sys.dont_write_bytecode = True
import copy
import csv
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
import torch
from pages import (BATCH, FIRST, HERE, N, PAGES, T, TEMP, digest, draw, load,
                   now, pins, sampler, streams)

PLAN = Path('plan.jsonl')
META = Path('generation.json')
ZERO, DOT = '~','。'
ERROR = defaultdict(float)
COUNTS = Counter()

def line(*args):
    print(*args,file=out,flush=True)

def check(name,x,y):
    err=float((x-y).abs().max())
    assert err < 1e-9,(name,err)
    ERROR[name]=max(ERROR[name],err)

def han(c):
    return '\u4e00' <= c <= '\u9fff'

# ---------------------------- string-only design -----------------------------

def proxies(s,old,donors,symmetric):
    """First valid assignment in registered order, backtrack on collision.
    A symmetric pair is scored as two different complete maps, not pooled ids.
    """
    def ok(i,d):
        return (0<=i<len(s) and i not in donors and han(s[i]) and s[i]!=s[d])
    def solve(u,left,right):
        if u==len(old):
            return (left,right) if symmetric else left
        j,d=old[u],donors[u+1]
        opts=([(j-r,j+r) for r in (1,2,3)] if symmetric else
              [(j+step,j+step) for step in (-1,1,-2,2)])
        for a,b in opts:
            if ok(a,d) and ok(b,d) and a not in left and b not in right:
                val=solve(u+1,left+[a],right+[b])
                if val is not None:
                    return val
        return None
    return solve(0,[],[])

def design(s,seed):
    t=len(s)-1
    assert s[0]==ZERO and s[t]==DOT and 1<=t<T
    a=s.rindex(ZERO)
    if not (a>0 and s[a-1]==DOT and 1<=t-a<=5):
        return None
    marks=[i for i in range(a,0,-1) if s[i]==ZERO and s[i-1]==DOT]
    x=[i for i in range(a-1,0,-1) if s[i]==ZERO and s[i-1]!=DOT]
    assert 1+len(marks)+len(x)==s.count(ZERO)
    old=marks[1:]; k=len(old)
    donors=[]
    pool=[i for i in range(1,t) if han(s[i-1]) and han(s[i])]
    for j in marks:
        if not pool:
            break
        b=min(pool,key=lambda i:(abs(i-j),i))
        donors.append(b)
        pool=[i for i in pool if s[i]!=s[b]]
    assert len(donors)==len(set(s[b] for b in donors))
    full=len(donors)==len(marks)
    ref=bool(donors) and any(han(c) and c!=s[donors[0]] for c in s)
    p=dict(seed=seed,t=t,a=a,k=k,marks=marks,other=x,donors=donors,ref=ref,full=full)
    if full and k:
        h=proxies(s,old,donors,False)
        sym=proxies(s,old,donors,True)
        if h is not None: p['H']=h
        if sym is not None: p['Hminus'],p['Hplus']=sym
        p['J']=[old[0]]
        p['P']=[0]
        if x: p['X']=[x[0]]
        if len(x)+1>=k: p['M']=([0]+x)[:k]
    return p

def freeze_plan():
    # No measurement process reads model tensors until this file is closed.
    poems=[]; ledger=[]
    with PAGES.open(encoding='utf8') as f, PLAN.open('w',encoding='utf8') as manifest:
        for i,row in enumerate(f):
            seed,s=json.loads(row)
            assert seed==FIRST+i and len(s)==T+1 and s[0]==ZERO and '＊' not in s
            poems.append(s)
            for t,c in enumerate(s[:T]):
                if c!=DOT: continue
                COUNTS['all_periods']+=1
                p=design(s[:t+1],seed)
                if p is None: continue
                ledger.append(p)
                manifest.write(json.dumps(p,separators=(',',':'))+'\n')
    assert len(poems)==N and len(ledger)>0
    seal={f.name:digest(f) for f in (PAGES,PLAN,META,Path('analyze.py'))}
    line(now(),'character-only selection sealed BEFORE measurement load',json.dumps(seal))
    return poems,ledger,seal

# -------------------------- stock paths and readings -------------------------

class Reader:
    def __init__(self,stock):
        self.stock=stock
        self.model=copy.copy(stock)
        self.off=copy.copy(stock)
        def tap(h,name,i):
            ret=stock._scores(h,name,i)
            if name=='pointer': self.h=h; self.z=ret
            return ret
        def masked(h,name,i):
            ret=stock._scores(h,name,i)
            return torch.full_like(ret,-torch.inf) if name=='pointer' else ret
        self.model._scores=tap
        self.off._scores=masked

    def read(self,first,text,rows):
        m=self.model
        seq=torch.tensor([m.encode(s) for s in text],dtype=torch.long)
        assert (seq!=1).all() and seq.shape==(BATCH,T+1)
        assert all(m.decode(ids)==s for ids,s in zip(seq.tolist(),text,strict=True))
        # Stock countercheck: true generate on fixed seeds in addition to batch replay.
        for seed in (FIRST,FIRST+N//2,FIRST+N-1):
            if first<=seed<first+len(text):
                assert self.stock.generate('~',T,temperature=TEMP,seed=seed)==text[seed-first]
                COUNTS['literal_generate']+=1
        x=seq[:,:T]; cache={}
        lp=m.forward(x,cache)
        cool=sampler(lp)
        rng=streams(first,len(x))
        for t in range(T):
            assert torch.equal(draw(cool[:,t],rng),seq[:,t+1]),('stock replay',first,t)
        COUNTS['replayed']+=T*len(x)
        assert rows
        i=torch.tensor([p['seed']-first for p in rows]); t=torch.tensor([p['t'] for p in rows])
        assert x[i,t].eq(m.id[DOT]).all()
        alive=torch.arange(T)[None,:]<=t[:,None]
        ids=x[i].masked_fill(~alive,m.id[DOT])
        c=cache['copy'][i,t]; g=c.sum(1); q=c/g[:,None]
        assert c[~alive].eq(0).all() and ((g>0)&(g<1)).all() and (c>=0).all()
        z=self.z[i,t]
        check('conditional_q',q,z.softmax(-1))
        logits=self.h[i,t]@m.unembed.T + m.W['bias'][t]
        v=logits.softmax(-1)
        check('gate_logit',g,(z.logsumexp(-1)-logits.logsumexp(-1)).sigmoid())
        check('OFF_full',v,self.off.forward(x)[i,t].exp())
        # One complete prefix per batch, cropped before its continuation.
        r=(first-FIRST)//BATCH%len(i); end=int(t[r])+1
        clipped=x[i[r:r+1],:end]; cap={}
        check('clip_raw',self.stock.forward(clipped,cap)[0,-1].exp(),lp[i[r],t[r]].exp())
        check('clip_copy',cap['copy'][0,-1],c[r,:end])
        check('clip_OFF',self.off.forward(clipped)[0,-1].exp(),v[r])
        COUNTS['clip']+=1
        return ids,c,q,g,v,lp[i,t].exp(),cool[i,t]

ARMS=('S','N','O','B','J','P','X','M','H','Hminus','Hplus')
CONTROLS=('P','X','M','H','Hsym')
OUTCOMES=('raw','mask','sample')

def switches(p,arm):
    """Nonexistent arms use an identity filler, *never* enter that estimate."""
    d=p['donors']; m=p['marks']
    if arm=='S': return []
    new=[(m[0],d[0])]
    if arm=='N': return new
    if not p['full']: return []
    if arm in ('O','B'):
        old=list(zip(m[1:],d[1:],strict=True))
        return old if arm=='O' else new+old
    if arm not in p: return []
    h=p[arm]
    return new+list(zip(h,d[1:1+len(h)],strict=True))

def permutation(rows,arm):
    perms=[]
    for p in rows:
        pairs=switches(p,arm)
        used={j for pair in pairs for j in pair}
        assert len(used)==2*len(pairs) and all(0<=j<p['t'] for j in used)
        perm=list(range(T))
        for j,b in pairs: perm[j],perm[b]=perm[b],perm[j]
        perms.append(perm)
        COUNTS['literal_transpositions']+=len(pairs)
    return torch.tensor(perms)

def positions(rows,which):
    return torch.tensor([[j in which(p) for j in range(T)] for p in rows],dtype=torch.bool)

def readings(mix):
    # raw, after only excluding id 1, and after excluding id 1 + actual cooling
    return dict(raw=mix[:,0],mask=mix[:,0]/(1.-mix[:,1]),sample=sampler(mix.log())[:,0])

def evaluate(rows,reader_output):
    ids,c,q,g,v,truth,sample=reader_output
    n=len(rows)
    t=torch.tensor([r['t'] for r in rows]); a=torch.tensor([r['a'] for r in rows])
    k=torch.tensor([r['k'] for r in rows]); full=torch.tensor([r['full'] for r in rows])
    ref=torch.tensor([r['ref'] for r in rows]); multi=full & (k>=1)
    cols=dict(t=t,a=a,k=k,depth=t-a,g=g,full=full,ref=ref,
              seed=torch.tensor([r['seed'] for r in rows]),K=ids.eq(0).sum(1))
    for arm in CONTROLS:
        field='Hplus' if arm=='Hsym' else arm
        cols['has'+arm]=torch.tensor([field in p for p in rows])
    assert (cols['K']==k+2+torch.tensor([len(p['other']) for p in rows])).all()
    for name,f in [('new',lambda p:p['marks'][:1]),('old',lambda p:p['marks'][1:]),
                   ('prompt',lambda p:[0]),('other',lambda p:p['other']),
                   ('dn',lambda p:p['donors'][:1]),('do',lambda p:p['donors'][1:])]:
        sel=positions(rows,f)
        if name in ('dn','do'): assert ids[sel].ne(0).all()
        else: assert ids[sel].eq(0).all()
        cols['q_'+name]=(sel*q).sum(1)
        cols['pp_'+name]=100*(sel*c).sum(1)
    cols['q_tilde']=(q*ids.eq(0)).sum(1)
    cols['Dnew']=cols['q_new']-cols['q_dn']
    cols['Dold']=cols['q_old']-cols['q_do']
    cols['pp_displaced']=100*g*v[:,0]
    base=(1-g[:,None])*v
    off=readings(v)
    for mode in OUTCOMES: cols[mode+'_OFF']=100*off[mode]
    hist=ids.sort(1).values
    factorial={}
    for arm in ARMS:
        perm=permutation(rows,arm)
        labels=ids.gather(1,perm)
        assert labels.sort(1).values.equal(hist)
        # All scheduled transfers exchange distinct ids, not just distinct positions.
        assert (labels.ne(ids)==perm.ne(torch.arange(T))).all()
        COUNTS['maps_hist_checked']+=n
        copied=torch.zeros_like(base).scatter_add_(1,labels,c)
        mix=base+copied
        assert (mix>0).all()
        check('g_per_map',copied.sum(1),g)
        check('mass_per_map',mix.sum(1),1.)
        check('same_vocab',mix-copied,base)
        if arm=='S':
            check('recomposition',mix,truth)
            check('sampler_stock',sampler(mix.log()),sample)
        if arm in ('S','N','O','B'): factorial[arm]=mix
        marks=(q*labels.eq(0)).sum(1)
        cols['qtilde_'+arm]=marks
        cols['D_'+arm]=cols['q_tilde']-marks
        check('raw_vs_q_'+arm,mix[:,0]-v[:,0],g*(marks-v[:,0]))
        pred=readings(mix)
        for mode in OUTCOMES: cols[mode+'_'+arm]=100*(pred[mode]-off[mode])
    for prefix in ('D','qtilde',*OUTCOMES):
        cols[prefix+'_Hsym']=(cols[prefix+'_Hplus']+cols[prefix+'_Hminus'])/2
    for arm in ('H','Hsym'):
        good=cols['has'+arm]
        if good.any(): check('nonmark_raw_'+arm,factorial['N'][good,0]-v[good,0],cols['raw_'+arm][good]/100)
    s,nn,o,b=[factorial[key] for key in ('S','N','O','B')]
    full_interaction=b-o-nn+s
    check('additive_all_ids',full_interaction[full],0.)
    check('N_loss',s[:,0]-nn[:,0],g*cols['Dnew'])
    check('B_loss',(nn[:,0]-b[:,0])[full],(g*cols['Dold'])[full])
    check('O_loss',(s[:,0]-o[:,0])[full],(g*cols['Dold'])[full])
    check('N_displacement',cols['D_N'],cols['Dnew'])
    check('O_displacement',cols['D_O'][full],cols['Dold'][full])
    check('B_displacement',cols['D_B'][full],(cols['Dold']+cols['Dnew'])[full])
    for arm,w1,w2 in [('S','new','old'),('N','dn','old'),('O','new','do'),('B','dn','do')]:
        account=sum(cols['pp_'+name] for name in (w1,w2,'prompt','other'))-cols['pp_displaced']
        ok=full if arm in ('O','B') else torch.ones_like(full)
        check('budget_account_'+arm,cols['raw_'+arm][ok]/100,account[ok]/100)
    for mode in OUTCOMES:
        u=lambda arm: cols[mode+'_'+arm]
        cols[mode+'_oldLoss']=u('N')-u('B')
        cols[mode+'_oldBefore']=u('S')-u('O')
        cols[mode+'_newLoss']=u('S')-u('N')
        cols[mode+'_I']=u('B')-u('O')-u('N')+u('S')
    # Filler arms marked unavailable in the exported data; all contrasts filter explicitly.
    return cols

# -------------------------- paired cluster inference ------------------------

class Estimate:
    def __init__(self,x,cluster):
        x=x.double()
        self.mu=float(x.mean())
        influence=torch.zeros(N).index_add_(0,cluster,(x-self.mu)/len(x))
        check('cluster_centering',influence.sum(),0.)
        self.se=math.sqrt(float(influence.square().sum())*N/(N-1))
        half=1.959963984540054*self.se
        self.lo=self.mu-half; self.hi=self.mu+half
    def positive(self,threshold=0.): return self.lo>threshold
    def negative(self): return self.hi<0.
    def __str__(self): return f'{self.mu:+.5f} [{self.lo:+.5f}, {self.hi:+.5f}]'

class Group:
    def __init__(self,tag,d,mask):
        self.tag=tag; self.mask=mask; self.d=d
        self.cluster=d['seed'][mask]-FIRST
        self.n=len(self.cluster); self.poems=len(self.cluster.unique())
        self.enough=self.n>=150 and self.poems>=75
        self.large=self.n>=1000 and self.poems>=400
        line('\n',tag,'prefixes',self.n,'poems',self.poems,'slice-size',self.enough,'primary-size',self.large)
    def at(self,key): return self.d[key][self.mask]
    def est(self,*keys):
        y=self.at(keys[0])
        for key in keys[1:]: y=y-self.at(key)
        return Estimate(y,self.cluster)
    def table(self,keys):
        for key in keys: line(self.tag,key,self.est(key))
    def positive_count(self,arm):
        npos=self.at('sample_N')>0; target=self.at('sample_'+arm)>0
        den=int(npos.sum()); lost=int((npos&~target).sum())
        pct='undefined' if not den else '%.3f%%'%(100*lost/den)
        line(self.tag,arm,'positive total',int(target.sum()),'of',self.n,
             'N-positive lost',f'{lost}/{den}',pct,'retained',int((npos&target).sum()),'gained',int((~npos&target).sum()))

def factorial(tag,d,mask):
    gr=Group(tag,d,mask)
    if not gr.n: return gr
    e=gr.est
    gr.table(['t','depth','k','K','g','q_tilde','q_new','q_dn','q_old','q_do','q_prompt','q_other','Dnew','Dold'])
    gr.table(['pp_new','pp_dn','pp_old','pp_do','pp_prompt','pp_other','pp_displaced'])
    line(tag,'q_lower>0.05 newest',e('Dnew').positive(.05),'old',e('Dold').positive(.05))
    for mode in OUTCOMES:
        line(tag,mode,'OFF percent then benefits in pp')
        gr.table([mode+'_'+s for s in ('OFF','S','N','O','B','newLoss','oldBefore','oldLoss','I')])
    line(tag,'sample N SE %.6f approximate 80%% MDE %.5f pp'%(e('sample_N').se,2.801585218*e('sample_N').se),
         'sample B SE %.6f approximate 80%% MDE %.5f pp'%(e('sample_B').se,2.801585218*e('sample_B').se))
    line(tag,'sample N positive',int((gr.at('sample_N')>0).sum()),'of',gr.n)
    gr.positive_count('B')
    return gr

def control(arm,d,mask):
    tag='sham-'+arm
    gr=Group(tag,d,mask)
    if not gr.n: return False
    e=gr.est; comp='J' if arm in ('P','X') else 'B'
    line(tag,'compare with',comp,'on top of N; positive contrast = extra loss for real older transfers')
    gr.table(['k','Dnew','Dold'])
    line(tag,'q_lower>0.05 newest',e('Dnew').positive(.05),'old',e('Dold').positive(.05))
    for name in dict.fromkeys([arm,comp,'B']):
        line(tag,name,'incremental net q loss vs N',e('D_'+name,'D_N'))
        gr.positive_count(name)
    for mode in OUTCOMES:
        for name in dict.fromkeys(['N',arm,comp,'B']):
            line(tag,mode,name,'benefit',e(mode+'_'+name),'loss from N',e(mode+'_N',mode+'_'+name))
        line(tag,mode,arm+' minus '+comp,e(mode+'_'+arm,mode+'_'+comp))
        if comp!='B': line(tag,mode,arm+' minus B',e(mode+'_'+arm,mode+'_B'))
    extra=e('D_'+comp,'D_'+arm); real=e('D_'+comp,'D_N')
    line(tag,'EXTRA conditional share displaced by',comp,'vs',arm,extra)
    ok=gr.enough and extra.positive() and real.positive() and e('sample_'+arm,'sample_'+comp).positive()
    line(tag,'specificity',ok,'diagnostic only' if arm=='Hsym' else 'registered')
    return ok

def matching(ledger):
    for name in ('H','Hsym'):
        lags=[]; span=[]; nc=Counter(); avg=[]
        for p in ledger:
            tag='H' if name=='H' else 'Hplus'
            if tag not in p: continue
            vals=[]
            for i,(j,b) in enumerate(zip(p['marks'][1:],p['donors'][1:],strict=True)):
                hs=[p['H'][i]] if name=='H' else [p['Hminus'][i],p['Hplus'][i]]
                delta=[(p['t']-h)-(p['t']-j) for h in hs]
                lags.extend(delta); span.extend([abs(h-b)-abs(j-b) for h in hs]); nc.update(delta)
                vals.append(sum(delta)/len(delta))
            assert len(vals)==p['k']
            avg.extend(vals)
        if not avg: continue
        line(name,'matched old assignments',len(avg),'mean signed lag error %.5f'%(sum(avg)/len(avg)),
             'mean absolute single-map lag error %.5f'%(sum(map(abs,lags))/len(lags)),
             'max abs single-map lag',max(map(abs,lags)),'max abs span error',max(map(abs,span)),
             'max abs averaged lag error',max(map(abs,avg)),'donor lag error 0',dict(sorted(nc.items())))
        assert max(map(abs,lags))<=(2 if name=='H' else 3)
        if name=='Hsym': assert all(x==0 for x in avg)

def inventory(ledger):
    line('Periods at t=1..79',COUNTS['all_periods'],'Y',len(ledger),'young depth 1..5 after latest 。~')
    line('k : all Y, no new donor, new donor but incomplete, complete, D110 compatible, X, M, H, Hsym')
    for k in sorted({p['k'] for p in ledger}):
        pp=[p for p in ledger if p['k']==k]
        line('k',k,len(pp),sum(not p['donors'] for p in pp),sum(bool(p['donors']) and not p['full'] for p in pp),
             sum(p['full'] for p in pp),sum(p['ref'] for p in pp),*(sum(a in p for p in pp) for a in ('X','M','H','Hplus')))
    line('Full donor sets',sum(p['full'] for p in ledger),'of',len(ledger),'no newest donor',sum(not p['donors'] for p in ledger),
         'newest but incomplete',sum(bool(p['donors']) and not p['full'] for p in ledger))
    matching(ledger)

def report(ledger,d):
    line('\nD179 following D110: q conditional on copy, g raw gate. pp = 100 times absolute probability difference.')
    line('Each eligible prefix equal weight. Marginal 95% normal intervals, paired and clustered by poem; MDE local normal approximation.')
    line('S stock, N newest, O all older, B both. I=B-O-N+S. Benefits relative to OFF vocabulary, not observed samples.')
    line('J N+most recent older; P N+prompt; X N+other internal; M N+k non-pair marks; H N+k Han; Hsym exact mean lag.')
    line('Displacement gates 0.05; primary >=1000 prefixes and >=400 poems; slices >=150 and >=75. Counts k=0,1,2,3,4+.')
    inventory(ledger)
    full=d['full']; k=d['k']; multi=full&(k>0)
    for name,mask in [('ref-k0',d['ref']&(k==0)),('ref-multi',d['ref']&(k>0)),
                      ('incomplete-multi',(k>0)&~full)]:
        gr=Group(name,d,mask)
        if gr.n: gr.table(['k','Dnew','sample_S','sample_N','raw_N'])
    main=factorial('multiple',d,multi)
    solo=factorial('none',d,full&(k==0))
    for n in (1,2,3): factorial('k'+str(n),d,full&(k==n))
    factorial('k4+',d,full&(k>=4))
    tests={a:control(a,d,multi&d['has'+a]) for a in CONTROLS}
    line('\nRegistered decision D179')
    line('specificity tests',tests,'Hsym not required')
    verdict='INCONCLUSIVE'
    if main.n:
        e=main.est
        stock=e('sample_S').positive()
        new=e('Dnew').positive(.05); old=e('Dold').positive(.05)
        base=main.large and new and old and stock
        replicated=e('sample_N').positive(); reversed_=e('sample_B').negative()
        joint_loss=e('raw_oldLoss').positive() and e('sample_oldLoss').positive()
        specific=all(tests[k] for k in ('P','X','M','H'))
        solo_pass=solo.enough and solo.est('Dnew').positive(.05) and solo.est('sample_N').negative()
        line('size',main.large,'stock',stock,'new sensitivity',new,'old sensitivity',old,'N positive',replicated,
             'B negative',reversed_,'paired losses',joint_loss,'k=0 negative+sensitivity+size',solo_pass,'specificity',specific)
        if main.large and new and e('sample_N').negative(): verdict='RESIDUAL NOT REPLICATED'
        elif base and replicated:
            if e('sample_B').positive(): verdict='SURVIVES'
            elif joint_loss:
                verdict='SUPPORTED' if reversed_ and solo_pass and specific else 'PARTIALLY SUPPORTED'
    line('D179 verdict:',verdict)
    return verdict

def export(d):
    # The inspection file contains all and only full factorial rows. Leave absent contrasts empty.
    keys=['seed','t','a','k','K','g','Dnew','Dold']+[s for s in d if s.startswith(('pp_','q_'))]
    arms=['S','N','O','B','J','P','X','M','H','Hsym']
    fields=keys+[mode+'_OFF' for mode in OUTCOMES]+[mode+'_'+a for mode in ('D',*OUTCOMES) for a in arms]
    u={key:v.tolist() for key,v in d.items()}
    with open('prefixes.tsv','w',newline='') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n'); w.writerow(fields)
        for i,valid in enumerate(u['full']):
            if not valid: continue
            missing={a for a in CONTROLS if not u['has'+a][i]}
            if not u['k'][i]: missing.add('J')
            w.writerow(['' if key.split('_')[-1] in missing else u[key][i] for key in fields])
    line('prefixes.tsv full factorial rows',sum(u['full']),'sha256',digest('prefixes.tsv'))

@torch.inference_mode()
def run():
    assert Path.cwd()==HERE
    poems,ledger,seal=freeze_plan()
    line('D179 plan fields: marks newest first, other internal descending, donors same order as marks; missing control = ineligible.')
    start=pins(); meta=json.loads(META.read_text())
    assert start==meta['before']==meta['after'] and meta['text_sha256']==seal[PAGES.name]
    assert (FIRST,N,T,TEMP)==(meta['first'],meta['n'],meta['draws'],meta['temperature'])
    line('Phase A stock text',json.dumps(meta,sort_keys=True))
    line(now(),'MEASUREMENT START',start)
    m=load(); reader=Reader(m)
    line('D179 | EIM-1',m.embed.device,m.embed.dtype,'threads',torch.get_num_threads(),'nice',os.nice(0),'torch',torch.__version__)
    line('Fresh seeds',FIRST,'to',FIRST+N-1,'poems',N,'bare ~ draws',T,'sampler ＊ masked T=0.85; raw unmasked T=1; mask-only T=1')
    groups=defaultdict(list); parts=defaultdict(list)
    for p in ledger:
        if p['donors']: groups[(p['seed']-FIRST)//BATCH].append(p)
    for i in range(0,N,BATCH):
        rows=groups[i//BATCH]
        readings_=reader.read(FIRST+i,poems[i:i+BATCH],rows)
        for key,val in evaluate(rows,readings_).items(): parts[key].append(val)
        if (i+BATCH)%512==0: print(now(),'checked paths',i+BATCH,flush=True)
    d={key:torch.cat(v) for key,v in parts.items()}
    assert len(d['t'])==sum(bool(p['donors']) for p in ledger)
    assert COUNTS['replayed']==N*T and COUNTS['literal_generate']==3
    line('Stock draws replayed',COUNTS['replayed'],'mismatches 0','literal generate matches',COUNTS['literal_generate'],
         'clipped prefixes',COUNTS['clip'],'maps with histogram checks incl. identities',COUNTS['maps_hist_checked'],
         'disjoint transpositions tested',COUNTS['literal_transpositions'])
    export(d)
    verdict=report(ledger,d)
    ritual=m.generate('~',T,temperature=TEMP,seed=20261227)
    Path('poem.txt').write_text(ritual+'\n',encoding='utf8')
    line('Separate poem seed 20261227 sha256',digest('poem.txt'))
    for name,err in sorted(ERROR.items()): line('max error',name,'%.6e'%err)
    assert max(ERROR.values())<1e-9 and all(digest(k)==v for k,v in seal.items())
    end=pins(); assert end==start
    line(now(),'END',end)
    line('PASS numerical checks <1e-9; plans, code, text, weights and registration unchanged.')
    print('D179 finished',verdict,flush=True)

if __name__=='__main__':
    with open('output.txt','w',encoding='utf8') as out:
        run()
