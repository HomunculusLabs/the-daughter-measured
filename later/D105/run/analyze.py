"""D105. From the run dir: dispatcher/dpy analyze.py
Stock teacher-forcing; bootstrap over whole prefixes, never over readout cells.
No custom forward or cached checkpoints. All data outputs written locally.
"""
import sys
sys.dont_write_bytecode = True
import csv, gzip, hashlib, itertools as it, json, os, time
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path
HERE = Path(__file__).resolve().parent
assert HERE == Path.cwd()
sys.path.insert(0,str(HERE.parents[1]/'tools'))
from common import WDIR, load, poem, torch

WT = Path(WDIR)/'model.safetensors'
OLD = HERE.parent/'20261225-burn-D100'
D53 = HERE.parent/'20261225-wave7-D53/poems.jsonl.gz'
PINS = {WT:'7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90',
        D53:'fba3be7c1d77f2e0d7f32e5ca6f3966054b08d95fbebdb59dddadf861ab5f5cf',
        OLD/'corpus.jsonl':'5ba3be6f237ba78a67a89ca45f943660f198b949f3f902ca08ddc843552abe20',
        OLD/'panel.jsonl':'0b44bca68878a9c1fca33d5848926da4d9d6fe44e91b87b16f4906033ba1dc4a'}
START, N, R, DT = 53000001, 512, 5000, torch.float64
S, O, NEG, C, B = '我你','你我','不沒別','也還又只真再','都就很曾總更'
P, A, Z = '我你妳她他君汝吾','唱聽說寫走去來看見回喚問','~。\n， ？！'
M = ['',*NEG,*C,*B]
GROUP = {'empty':[0],'N':[1,2,3],'C':list(range(4,10)),'B':list(range(10,16))}
PAIR = list(it.combinations(range(15),2))   # indices after removing the bare column
LABELS = NEG+C+B
FRAME = ['想','想要','想起','要','起']
T0 = time.monotonic()

def sha(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def pin(when):
    d = {p:sha(p) for p in [*PINS,WT.with_name('config.json'),WT.parents[2]/'daughter.py',Path('PREREG.md'),Path(__file__)]}
    for p,h in d.items(): print(when,p.name,'sha256',h)
    assert all(d[p]==h for p,h in PINS.items())
    return d

def log(*args): print('elapsed %.2fs'%(time.monotonic()-T0),*args,flush=True)
def show(s): return s.replace('\n','⏎').replace(' ','␣') or '∅'
def norm(p): return p/p.sum(-1,keepdim=True)
def fmt(a): return ' '.join(f'{v:.5f}' for v in a)
def signed(a): return ' '.join(f'{v:+.5f}' for v in a)
def labels(v): return ''.join(LABELS[i] for i in v)
def interval(draws): return torch.quantile(draws,torch.tensor([.005,.995],dtype=DT),dim=0)
def ci(x):
    lo,hi=interval(WB@x).tolist()
    return f'{float(x.mean()):+.5f} [{lo:+.5f}, {hi:+.5f}]'

def source(m):
    with gzip.open(D53,'rt',encoding='utf8') as f: poems = [json.loads(z) for z in f]
    assert len(poems)==290000 and all(len(x)==81 and x[0]=='~' for x in poems)
    assert set(''.join(poems))<=set(m.vocab)-{'＊'}
    check = [0,1,9999,10000,10105,80000,150000,220000,289999]
    assert all(poem(m,START+i)==poems[i] for i in check)
    print('GATE D53 stock archive 290000 poems ~ plus 80 draws T=0.85 seeds',START,START+len(poems)-1,
          'live replays',len(check),'matches, offsets',check)
    old = [json.loads(line) for line in (OLD/'corpus.jsonl').open()]
    opanel = {json.loads(line)['X'] for line in (OLD/'panel.jsonl').open()}
    assert len(old)==8192
    by = defaultdict(list)
    for p in old: by[p[:12]].append(p)
    strata={s:[] for s in S}; seen=set(); drop=Counter()
    for i,p in enumerate(poems[:10000]):
        t = next((k for k in range(12,61) if p[k] in S and p[k-1] in '~\n。，'),None)
        if t is None: continue
        x = p[:t]
        if any(y.startswith(x) for y in by[p[:12]]): drop['old_prefix']+=1; continue
        if x in seen: drop['duplicate']+=1; continue
        seen.add(x); strata[p[t]].append((START+i,x,p[t]))
    assert min(map(len,strata.values()))>=N//2
    L = [row for s in S for row in strata[s][:N//2]]
    xs = [x for _,x,_ in L]
    assert len(set(xs))==len({i for i,_,_ in L})==N
    assert not set(xs)&opanel and not any(y.startswith(x) for x in xs for y in old)
    print('background pool 10000 eligible after exclusions', {s:len(v) for s,v in strata.items()},'excluded',dict(drop))
    print('GATE independent of D100: panel overlap 0, prefixes of old 8192 poems 0, unique X',N,
          'per stratum',N//2,'last',Counter(show(x[-1]) for x in xs),'mean length %.3f'%(sum(map(len,xs))/N))
    with open('panel.jsonl','w',encoding='utf8') as f:
        for seed,x,s in L: print(json.dumps(dict(seed=seed,X=x,realized=s),ensure_ascii=False),file=f)
    audit(poems[10000:],START+10000)
    return xs

def audit(poems,seed0):
    # All appearances including overlaps. m=other is NOT the experimental blank.
    rows=defaultdict(Counter); seen=defaultdict(set); cases=defaultdict(list)
    right=defaultdict(Counter); starts=defaultdict(Counter); foll=defaultdict(Counter)
    nsites=npoems=0
    def cat(c):
        if not c: return 'end'
        for k,v in [('P',P),('A',A),('Z',Z),('要','要'),('起','起')]:
            if c in v: return k
        return 'else'
    for i,x in enumerate(poems,seed0):
        if '想' not in x: continue
        npoems+=1
        for j,ch in enumerate(x):
            if ch!='想': continue
            nsites+=1
            pre=x[j-1] if x[j-1] in LABELS else ''
            sub=x[j-1-len(pre)] if j>len(pre) else ''
            sgn='other' if not pre else pre
            direct=cat(x[j+1:j+2]); groups=['ALL',sgn]
            if pre in list(NEG): groups.append('N')
            elif pre in list(C): groups.append('C')
            elif pre in list(B): groups.append('B')
            if sub in list(S):
                groups.extend(['S'+show(pre),sub+show(pre)])
                if j>=len(pre)+2 and x[j-len(pre)-2] in '~\n。，': groups.append('boundaryS'+show(pre))
            for name,l in [('想',1)]+([('想'+direct,2)] if direct in ('要','起') else []):
                y=x[j+l:]; typ=cat(y[:1])
                for g in groups:
                    rows[name,g][typ]+=1
                    if typ=='P':
                        c=y[1:2]; k='end' if not c else 'Z' if c in Z else '的' if c=='的' else 'A' if c in A else 'else'
                        right[name,g][k]+=1
                if y:
                    starts[name,typ][y[0]]+=1
                    if len(y)>=2: foll[name,typ][show(y[:2])]+=1
            keys=[]
            if direct in ('P','A','要','起'): keys.append(direct)
            if pre and pre in NEG: keys.append(pre)
            for k in keys:
                if i not in seen[k] and len(cases[k])<(6 if k in NEG else 12):
                    seen[k].add(i)
                    cases[k].append((i,j,show(x[max(0,j-12):j])+'【想】'+show(x[j+1:j+16])))
    assert nsites==sum(x.count('想') for x in poems)==rows['想','ALL'].total()
    assert nsites==sum(rows['想',g].total() for g in ['other','C','N','B'])
    print('\nSPONTANEOUS support only. seeds',seed0,seed0+len(poems)-1,'poems',len(poems),'draws',len(poems)*80,
          'poems containing 想',npoems,'想 sites',nsites)
    print('Groups: other = not preceded by a tested marker; S = immediately preceded by 我 or 你 then named slot; boundaryS additionally requires ~ ⏎ 。 ， before subject. Counts overlap across group definitions.')
    print('columns frame group sites | P A Z 要 起 else censored | after P: Z 的 A else censored')
    with open('support.tsv','w',encoding='utf8') as f:
        print('frame\tgroup\tsites\tP\tA\tZ\t要\t起\telse\tend\tPZ\tP的\tPA\tPelse\tPend',file=f)
        for frame in FRAME[:3]:
            for g in ['ALL','other','N','C','B',*LABELS]+[s+show(m) for s in ['S','我','你','boundaryS'] for m in M]:
                tab=rows[frame,g]; r=right[frame,g]
                v=[tab[k] for k in ['P','A','Z','要','起','else','end']]; v2=[r[k] for k in ['Z','的','A','else','end']]
                assert sum(v)==sum(tab.values()) and sum(v2)==tab['P']
                print(frame,g,sum(v),*v,*v2,sep='\t',file=f)
                if g in ['ALL','other','N','C','B',*LABELS] or g[-1] in '∅'+NEG:
                    print(frame,g,sum(v),'|',*v,'|',*v2)
            for typ in ('P','A','else'):
                print('starts',frame,typ,starts[frame,typ].most_common(12),'pairs',foll[frame,typ].most_common(12))
            r=right[frame,'ALL']; n=r.total()-r['end']
            if n: print(frame,'uncensored P+next',n,*[f'{k}={r[k]}/{n}={r[k]/n:.2%}' for k in ('Z','的','A','else')])
        for tag in ['要','起']:
            assert rows['想','ALL'][tag]==rows['想'+tag,'ALL'].total()
    print('AUDIT fixed extracts. seed, position incl initial ~ at 0, clipped context. ⏎=newline ␣=space, brackets added only.')
    for k in ['P','A','要','起',*NEG]:
        print('stratum',k,'distinct poems shown',len(cases[k]))
        for row in cases[k]: print(k,*row)
    log('spontaneous audit done')

def predict(model,ids,rr,times):
    cache={}; lp=model.forward(ids,cache)[rr,times]
    copy=cache['copy'][rr,times]
    cp=torch.zeros_like(lp).scatter_add_(2,ids[:,None,:].expand(-1,lp.shape[1],-1),copy)
    raw=lp.exp(); lex=raw-cp
    assert lex.min()>0 and not cp[:,:,1].any()
    assert (raw.sum(-1)-1).abs().max()<1e-11
    raw[:,:,1]=0; lex[:,:,1]=0
    mix,off=norm(raw),norm(lex)
    cop=cp/raw.sum(-1,keepdim=True)
    residual=(mix-((1-cop.sum(-1,keepdim=True))*off+cop)).abs().max().item()
    assert residual<1e-10
    return torch.stack([mix,off]),residual

def verify_off(model,ids,rr,times,reference):
    original=model._scores
    def no_copy(x,name,index):
        a=original(x,name,index)
        return torch.full_like(a,-torch.inf) if name=='pointer' else a
    model._scores=no_copy
    try:
        lp=model.forward(ids)[rr,times]; lp[:,:,1]=-torch.inf
        err=float((lp.softmax(-1)-reference).abs().max())
    finally: del model._scores
    assert err<1e-9
    return err

def gather(model,xs):
    # Six stock causal trajectories, read entry, 想 and 想要 together on the first.
    # Validate repeated prefix readouts across all other paths.
    n=len(xs); shape=(2,n,2,len(M)); v=len(model.vocab)
    data={f:torch.empty((*shape,v),dtype=DT) for f in FRAME}
    ext={k:torch.empty(shape,dtype=DT) for k in ['entry','O。','O了','OA','唱。','唱歌']}
    enc=[model.encode(x) for x in xs]
    plan=list(it.product(range(n),range(2),range(len(M))))
    plan.sort(key=lambda z:len(xs[z[0]])+len(M[z[2]]))
    worst=branch=offerr=0.; nverify=nread=0
    for k,f in enumerate(['想要','想起','想O','想唱','要','起']):
        for i in range(0,len(plan),64):
            subplan=plan[i:i+64]
            rows=[torch.tensor(enc[x]+model.encode(S[s]+M[j]+f.replace('O',O[s]))) for x,s,j in subplan]
            ids=torch.nn.utils.rnn.pad_sequence(rows,batch_first=True,padding_value=0)
            rr=torch.arange(len(rows))[:,None]
            t=torch.tensor([len(y) for y in rows])[:,None]-torch.arange(len(f)+1,0,-1)
            loc=(slice(None),*(torch.tensor(u) for u in zip(*subplan)))
            z,err=predict(model,ids,rr,t); worst=max(worst,err)
            nread+=t.numel()
            if i in (0,len(plan)//2,len(plan)-64):
                offerr=max(offerr,verify_off(model,ids,rr,t,z[1])); nverify+=t.numel()
            if k==0:
                ext['entry'][loc]=z[:,:,0,I['想']]
                data['想'][loc]=z[:,:,1]
            else:
                branch=max(branch,float((ext['entry'][loc]-z[:,:,0,I['想']]).abs().max()))
                if f.startswith('想'): branch=max(branch,float((data['想'][loc]-z[:,:,1]).abs().max()))
            last=z[:,:,-1]
            if f in data: data[f][loc]=last
            else:
                chars=['。','了',A] if f=='想O' else ['。','歌']
                for string in chars:
                    ext[f[-1]+('A' if string==A else string)][loc]=last[...,model.encode(string)].sum(-1)
        log('stock causal path',f,len(plan),'prompts')
    assert branch<1e-10 and all((a.sum(-1)-1).abs().max()<1e-10 and not a[...,1].any() for a in data.values())
    assert all(0<a.min() and a.max()<1 for a in ext.values())
    print('GATE stock forward readouts',nread,'incl paired prefix checks; worst branch diff %.3g; mix reconstruction %.3g; live copy-logit-off readouts %d max abs %.3g'%(branch,worst,nverify,offerr))
    return data,ext

def make_boot():
    g=torch.Generator().manual_seed(10527)
    idx=torch.randint(N//2,(R,N),generator=g); idx[:,N//2:]+=N//2
    w=torch.zeros((R,N),dtype=DT); w.scatter_add_(1,idx,torch.ones_like(w))
    assert (w[:,:N//2].sum(1)==N//2).all() and (w[:,N//2:].sum(1)==N//2).all()
    return w/N

def catidx(model):
    keys={'P':P,'A':A,'Z':Z,'要':'要','起':'起'}
    keys['rest']=''.join(c for c in model.vocab if c not in ''.join(keys.values())+'＊')
    assert sorted(model.encode(''.join(keys.values())))==[i for i in range(len(model.vocab)) if i!=1]
    return {k:model.encode(s) for k,s in keys.items()}

def amounts(p):
    d={k:p[...,ids].sum(-1) for k,ids in CAT.items()}
    assert (sum(d.values())-1).abs().max()<1e-10
    d['PA']=d['P']+d['A']; d['Q']=d['A']/d['PA']
    d['O']=torch.stack([p[:,s,:,I[O[s]]] for s in range(2)],dim=1)
    d['唱']=p[...,I['唱']]
    d['Qpair']=d['唱']/(d['唱']+d['O'])
    d['Qno見']=(d['A']-p[...,I['見']])/(d['PA']-p[...,I['見']])
    return d

def grouped(v,g): return v[...,GROUP[g]].mean(-1) if g in GROUP else v[...,M.index(g)]
def descr(d,frame,mode,allrows=True):
    names=list(d); keys=['empty','N','C','B',*NEG]+(list(C+B) if allrows else [])
    h=torch.stack(list(d.values()),0)
    print('mean',frame,mode,'marker',*names)
    for key in keys: print('row',frame,mode,key,fmt(grouped(h,key).mean((1,2))))
    if allrows:
        for s in range(2):
            for key in ['empty','N','C','B',*NEG]:
                print('subject',frame,mode,S[s],key,fmt(grouped(h,key)[:,:,s].mean(1)))

def contrast(frame,mode,d,stat='Q',full=True):
    v=d[stat].mean(1); passed=True
    for ref in ['empty','C','B']:
        h=grouped(v,ref)
        u=torch.stack([grouped(v,g)-h for g in ['N',*NEG]],dim=1)
        lo,hi=interval(WB@u); z=u.mean(0)
        ok=float(lo[0])>.05 and bool((z[1:]>0).all()); passed &= ok
        text=' '.join(f'{g}={z[k]:+.5f} [{lo[k]:+.5f}, {hi[k]:+.5f}]' for k,g in enumerate(['N',*NEG]))
        print('contrast',frame,mode,stat,'vs',ref,text,'bar',ok)
        if full:
            for col in ['P','A']:
                q=d[col].mean(1)
                print('mass shift',frame,mode,col,'vs',ref,*(g+':'+ci(grouped(q,g)-grouped(q,ref)) for g in ['N',*NEG]))
            print('Q by subject vs',ref,frame,mode,*(S[s]+':'+ci(grouped(d['Q'][:,s],'N')-grouped(d['Q'][:,s],ref)) for s in range(2)))
    return passed

def comparator_power(choices):
    # Same bar on trios from C+B, compared only with the remaining controls in each panel.
    alt=list(it.combinations(range(4,16),3)); held=torch.ones(len(alt),dtype=torch.bool)
    for mode,q in choices.items():
        each=WB@q
        for name in ['C','B','empty']:
            w=torch.zeros((16,len(alt)),dtype=DT); individual=[]
            for z,a in enumerate(alt):
                c=[i for i in GROUP[name] if i not in a]
                w[list(a),z]=1/3; w[c,z]=-1/len(c)
                individual.append(float((q[:,list(a)].mean(0)-q[:,c].mean()).min())>0)
            held &= (interval(each@w)[0]>.05)&torch.tensor(individual)
    passed=[''.join(M[k] for k in alt[i]) for i in held.nonzero().view(-1).tolist()]
    print('Q power: unrelated control-only trios clearing joint common bar vs residual C/B and empty',len(passed),'of',len(alt),passed)

def plan_scores():
    # Map nine-marker local pairs to 105 global unordered pairs for every six-control panel.
    ps=list(it.combinations(range(3,15),6)); local=list(it.combinations(range(9),2))
    tri=list(it.combinations(range(9),3)); lookup={p:j for j,p in enumerate(PAIR)}
    sel=[]
    for c in ps:
        ids=(0,1,2)+c
        sel.append([lookup[ids[i],ids[j]] for i,j in local])
    w=torch.zeros((36,len(tri)),dtype=DT); margins=torch.zeros((36,len(tri),3),dtype=DT)
    for j,a in enumerate(tri):
        for i,p in enumerate(local):
            cnt=sum(b in a for b in p)
            w[i,j]={0:-.5/15,1:1/18,2:-.5/3}[cnt]
            for k,b in enumerate(a):
                if b in p: margins[i,j,k]=1/6 if cnt==1 else -1/2
    assert len(ps)==924 and len(tri)==84 and w.sum(0).abs().max()<1e-12
    return ps,tri,torch.tensor(sel),w,margins

def score_form(x):
    # x [draw,36] or [panels,36], output only the named trio's criteria
    vals=x@COEFF; own=vals[:,0]; rank=1+(vals[:,1:]>=own[:,None]).sum(-1)
    margins=x@MARG[:,0,:]
    ok=(rank<=4)&(own>.005)&(margins.min(-1).values>0)
    return vals,own,rank,margins,ok

def evaluate_dist(ds,tag,boot=False,grid=False,power=False):
    mu=ds.mean(0); dist=mu[SEL]
    vals,own,rank,margins,ok=score_form(dist)
    if grid:
        print('panel-grid',tag,'pass',f'{int(ok.sum())}/{len(ok)}','top4',int((rank<=4).sum()),'rank1',int((rank==1).sum()),
              'rank range',int(rank.min()),int(rank.max()),'score range %.6f %.6f'%(own.min(),own.max()))
    for j,lab in [(0,'C'),(-1,'B')]:
        ix=(0,1,2)+PANELS[j]; best=TRIOS[int(vals[j].argmax())]
        extra=''
        if boot:
            _,z,r,_,passes=score_form(WB@ds[:,SEL[j]])
            l,h=interval(z); extra=' 99%%score=[%+.6f, %+.6f] boot_pass=%d/%d boot_rank1=%d/%d'%(l,h,int(passes.sum()),R,int((r==1).sum()),R)
        print('rank',tag,lab,'score=%+.6f'%own[j],f'{int(rank[j])}/84','margins',signed(margins[j]),'pass',bool(ok[j]),'best',labels([ix[k] for k in best]),extra)
        if power:
            every=dist[j]@MARG.flatten(1); allm=every.reshape(-1,3).min(1).values
            rk=(vals[j,None,:]>=vals[j,:,None]).sum(1)
            winners=((rk<=4)&(vals[j]>.005)&(allm>0)).nonzero().view(-1).tolist()
            print('qualifying trios',tag,lab,len(winners),[labels([ix[k] for k in TRIOS[t]]) for t in winners])
    return ok

def differences(p,parts=False,plant=False):
    # Columns [X,S,marker,id]. Bootstrapping uses per-X means over both S.
    ds=[]; comp=[]; planted=[]
    for i,j in PAIR:
        a,b=p[:,:,1+i],p[:,:,1+j]; diff=(a-b).abs()*.5
        u=diff.sum(-1).mean(1); ds.append(u)
        if parts: comp.append(torch.stack([diff[...,ids].sum(-1).mean() for ids in CAT.values()]))
        if plant:
            if j<3: pt=.95*u
            elif i<3: pt=.5*((.95*a-b).abs().sum(-1)+.05).mean(1)
            else: pt=u
            planted.append(pt)
    matrix=torch.stack(ds,1)
    if parts:
        d=torch.stack(comp); err=(d.sum(-1)-matrix.mean(0)).abs().max().item()
        assert err<1e-10
        for j,name in [(0,'C'),(-1,'B')]:
            v=COEFF[:,0]@d[SEL[j]]
            print('TV separation components stock 想',name,*[f'{k}={float(h):+.6f}' for k,h in zip(CAT,v)],'total=%+.6f'%v.sum(),'additivity error %.2g'%err)
    if plant: evaluate_dist(torch.stack(planted,1),'positive stock 想 +5% new shared outcome')
    return matrix

def q_diffs(q): return torch.stack([(q[:,:,i+1]-q[:,:,j+1]).abs().mean(1) for i,j in PAIR],1)

def save_rows(writer,frame,mode,d):
    x=torch.stack(list(d.values()),-1).flatten(0,2)
    writer.writerows([frame,mode,i,S[s],show(M[j]),*a] for (i,s,j),a in zip(it.product(range(N),range(2),range(len(M))),x.tolist()))

def primaries(data,ext):
    global CAT
    correct=[]; outcomes={}; choices={}; saved={}; paths={}
    toy=torch.zeros((1,len(PAIR)),dtype=DT)
    assert not evaluate_dist(toy,'homogeneous unplanted').any()
    for n,(i,j) in enumerate(PAIR): toy[0,n]=.05 if i<3<=j else 0.
    assert evaluate_dist(toy,'homogeneous +5% new shared outcome').all()
    with gzip.open('scores.tsv.gz','wt',encoding='utf8',newline='') as sf, gzip.open('distances.tsv.gz','wt',encoding='utf8',newline='') as df:
        sw=csv.writer(sf,delimiter='\t',lineterminator='\n'); dw=csv.writer(df,delimiter='\t',lineterminator='\n')
        dw.writerow(['frame','mode','row',*[labels(pair) for pair in PAIR]])
        for frame in FRAME:
            print('\nFRAME',frame,'| rows mean same-prefix probabilities, T=1 unless specified')
            for mi,mode in enumerate(['stock','off']):
                p=data[frame][mi]; d=amounts(p)
                if frame=='想' and mi==0: sw.writerow(['frame','mode','row','subject','slot',*d.keys()])
                save_rows(sw,frame,mode,d)
                saved[frame,mode]=d['Q'].mean(1)
                descr(d,frame,mode,allrows=frame in FRAME[:3])
                passed=contrast(frame,mode,d,full=frame in FRAME[:3])
                if frame=='想':
                    choices[mode]=saved[frame,mode]; correct.append(passed)
                    for k in ('Qpair','Qno見'): contrast(frame,mode,d,k,False)
                    entry=ext['entry'][mi]; paths[mode]={'Pr想':entry,'Pr想P':entry*d['P'],'Pr想A':entry*d['A']}
                    for f in ('要','起'):
                        v=entry*d[f]; after=amounts(data['想'+f][mi])
                        paths[mode]['Pr想'+f]=v
                        for name in ('P','A'): paths[mode]['Pr想'+f+name]=v*after[name]
                    for k in ['O。','唱。','O了','唱歌','OA']:
                        paths[mode][k+'|想']=d[k[0]]*ext[k][mi]
                    descr(paths[mode],'joint',mode)
                    for key in ['O。|想','唱。|想','O了|想','唱歌|想','OA|想']:
                        v=paths[mode][key].mean(1)
                        print('short',mode,key,'N minus',*(g+':'+ci(grouped(v,'N')-grouped(v,g)) for g in ['empty','C','B']))
                if frame in FRAME[:3]:
                    mats={'Q':q_diffs(d['Q']),'full':differences(p,parts=frame=='想' and mi==0,plant=frame=='想' and mi==0)}
                    word=p.clone(); word[...,CAT['Z']]=0; word=norm(word)
                    nd=amounts(word); assert (nd['Q']-d['Q']).abs().max()<1e-10
                    descr(nd,frame,mode+'-Han',allrows=False)
                    mats['Han']=differences(word)
                    del nd,word
                    for key,ds in mats.items():
                        name=f'{frame} {mode} {key}'
                        ok=evaluate_dist(ds,name,boot=frame=='想',grid=frame=='想',power=frame=='想')
                        dw.writerows([frame,mode+'-'+key,row,*a] for row,a in enumerate(ds.tolist()))
                        if frame=='想': outcomes[mode,key]=ok
                    if mi==0:
                        warm=norm(p.pow(1/.85)); w=amounts(warm)
                        descr(w,frame,'T=.85',allrows=False); contrast(frame,'T=.85',w,full=False)
                        evaluate_dist(differences(warm),frame+' T=.85 full')
                        del warm,w
            del data[frame]
            log('frame done',frame)
    with gzip.open('paths.tsv.gz','wt',encoding='utf8',newline='') as f:
        writer=csv.writer(f,delimiter='\t',lineterminator='\n')
        writer.writerow(['frame','mode','row','subject','slot',*paths['stock'].keys()])
        for mode,z in paths.items(): save_rows(writer,'joint',mode,z)
    comparator_power(choices)
    for mode in ['stock','off']:
        u=saved['想要',mode]-saved['想起',mode]; w=saved['要',mode]-saved['起',mode]
        for key in ['empty','N','C','B',*NEG]:
            print('frame Q difference',mode,key,'想要−想起',ci(grouped(u,key)),'要−起',ci(grouped(w,key)),'interaction',ci(grouped(u-w,key)))
    survived=torch.stack([outcomes[mode,key] for mode in ('stock','off') for key in ('full','Han')]).all(0)
    qok=outcomes['stock','Q']&outcomes['off','Q']
    print('robust over four TV cells',int(survived.sum()),'of',len(survived),'Q both readouts',int(qok.sum()),'of',len(qok))
    gates=[bool(outcomes['stock','full'][0]),bool(survived[0] and survived[-1]),all(correct)]
    verdict=['REFUTED','PARTIALLY SUPPORTED','PARTIALLY SUPPORTED','SUPPORTED'][sum(gates)]
    print('D105 REGISTERED G1 replication, G2 survival, G3 common action shift:',gates,f'{sum(gates)}/3',verdict)
    print('G3 stock, off',correct,'bar >0.05 for each lower bound and every member positive. No sense labels.')

@torch.inference_mode()
def main():
    global I,WB,CAT,PANELS,TRIOS,SEL,COEFF,MARG
    print('D105 | EIM-1 | 想你 or 想唱 |',datetime.now().astimezone().isoformat())
    before=pin('START')
    print('D100 prior exploratory benchmarks (not new data): 想 1/84, six verbs 6/84; D100-v PASS')
    model=load(threads=1); I=model.id
    print('torch',torch.__version__,'device',model.embed.device,'threads',torch.get_num_threads(),'nice',os.nice(0),'dtype',model.embed.dtype)
    assert torch.get_num_threads()==1 and model.embed.device.type=='cpu' and model.embed.dtype==DT
    assert len(model.vocab)==384 and I['＊']==1 and I['~']==0 and model.c['layers']==2
    chars=LABELS+P+A+Z+'想要起了歌的'+S+O
    assert 1 not in model.encode(chars) and model.decode(model.encode(chars))==chars
    CAT=catidx(model); assert all('\u3400'<=model.vocab[i]<='\u9fff' for k,v in CAT.items() if k!='Z' for i in v)
    print('GATE round trip PASS. slots',' '.join(show(s) for s in M),'negative',NEG,'C',C,'B',B,'P',P,'A',A,'Z',show(Z),'frames',*FRAME)
    xs=source(model); data,ext=gather(model,xs)
    WB=make_boot(); PANELS,TRIOS,SEL,COEFF,MARG=plan_scores()
    print('5000 paired bootstrap draws, seed 10527; 99% percentile marginal intervals, resample X within realized subject')
    print('84 trios: rank<=4, TV separation >0.005, all margins positive; also apply to Q distances. Controls grid',len(PANELS))
    primaries(data,ext)
    print('ritual poem stock ~ seed 20261227, 80 steps T=0.85 (separate)')
    Path('poem.txt').write_text(poem(model,20261227),encoding='utf8')
    for name in ['panel.jsonl','scores.tsv.gz','distances.tsv.gz','paths.tsv.gz','support.tsv','poem.txt']: print('file',name,sha(name))
    assert pin('END')==before
    log('GATE pinned hashes and numerical checks PASS; complete')

if __name__=='__main__':
    with open('output.txt','w',encoding='utf8',buffering=1) as f, redirect_stdout(f): main()
