"""D186. From this directory run dispatcher/dpy analyze.py
No weight edits. Intervention site = last row of the residual after L0 attention.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import contextlib, hashlib, json, random, traceback
from collections import Counter, defaultdict
from types import SimpleNamespace as NS

HERE = Path(__file__).resolve().parent
assert HERE == Path.cwd()
sys.path.insert(0, str(HERE.parents[1] / 'tools'))
from common import load, WDIR, poem
import torch as t

t.set_default_dtype(t.float64)
t.set_grad_enabled(False)
WFILE = Path(WDIR) / 'model.safetensors'
SHA = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
OLD = HERE.parent / '20261227-burn-D118/stems.jsonl'
OSHA = '1a50fd52bf5b89cdef9a45f33b8c13db8291d340f7dfa254adc9db2c00e731ec'
PAIRS = '聲音 時候 歲月 花兒 月亮 眼淚 心情 身影 童年 星光 歌曲'.split()
X, Y = zip(*PAIRS)
ANCH = PAIRS[:2]
D, N, B, Q, FIRST = 64, 192, 4000, 255, 18627000
K = 8
L, F, T, S, C, CF, DR, RAW, RAWF, RMS, P, PF = range(12)
FIELDS = 'live fixed Tfixed Tscale Clive Cfixed RMSodds rawLive rawFixed dRMS P_live_pp P_fixed_pp'
ALL = list(range(256))
MAXERR = defaultdict(float)

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rms(x): return (x.square().mean(-1, keepdim=True) + 1e-6).sqrt()
def norm(x): return x / rms(x)
def head(i,h): return f'layers.{i}.heads.{h}'
def act(x,l): return (norm(x) @ W[f'layers.{l}.first'].T).relu()
def write(a,l): return a @ W[f'layers.{l}.second'].T
def unit(i): return f'L{i//128}n{i%128}'
def names(ids): return ','.join(unit(i) for i in ids) or '-'
def fmt(x): return f'{float(x):+.4f}'
def row(vals): return ' '.join(map(fmt,vals))
def text(ids): return t.tensor([M.encode(p) for p in ids])
def check(name,diff):
    v = float(diff.abs().max())
    assert v < 1e-9, (name,v)
    MAXERR[name] = max(v, MAXERR[name])
def masks(sets):
    m = t.zeros((len(sets),256),dtype=t.bool)
    for i,ids in enumerate(sets):
        if ids: m[i,ids] = True
        assert int(m[i].sum()) == len(ids)
    return m
def order(v): return sorted(ALL,key=lambda i:(-float(v[i]),i))
def ci(x): return t.quantile(BOOT @ x,t.tensor([.025,.975]),dim=0)
def mc(x):
    a,b = ci(x)
    return f'{fmt(x.mean())} [{fmt(a)}, {fmt(b)}]'
def pos(x): return bool(ci(x)[0] > 0)
def ov(x,n): return x @ W[n+'.v'].T @ W[n+'.o'].T

def setup():
    global M,W,U,WORDS,REF,DU,R,WV,REFLOC,TY,OTH,WRLEN,BOOT
    print('D186 EIM-1, D118 remainder. 2026-12-27 stock sha256 start',sha(WFILE))
    assert sha(WFILE)==SHA
    print('PREREG.md',sha('PREREG.md'),'analyze.py',sha('analyze.py'))
    M = load(threads=1); W=M.W; U=M.unembed
    print('torch',t.__version__,'threads',t.get_num_threads(),U.device,U.dtype)
    assert U.dtype==t.float64 and U.device.type=='cpu' and t.get_num_threads()==1
    assert all(c in M.id for c in '的'+''.join(PAIRS))
    WORDS=[i for i,c in enumerate(M.vocab) if '\u4e00'<=c<='\u9fff']
    REF=[i for i in WORDS if M.vocab[i] not in ''.join(PAIRS)]
    assert (len(U),len(WORDS),len(REF))==(384,376,355)
    WV=U[WORDS]; REFLOC=[WORDS.index(i) for i in REF]
    TY=[WORDS.index(M.id[c]) for c in Y[:2]]
    OTH=[[i for i in range(len(WORDS)) if i!=j] for j in TY]
    DU=U[[M.id[c] for c in Y]]-U[REF].mean(0)
    assert int(t.linalg.matrix_rank(DU))==11
    d=ov(norm(M.embed),head(0,0))[M.id['的']]
    q=t.linalg.qr(DU.T,mode='reduced').Q
    R=d-q@(q.T@d)
    check('solve',R-(d-t.linalg.solve(DU@DU.T,DU@d)@DU))
    check('direct_orthogonality',DU@R)
    print('Pairs',*PAIRS)
    print('L0H0 after O, 384 outputs, 376 Han, 355 reference words, rank 11; d, projection, R norms',row([d.norm(),(d-R).norm(),R.norm()]))
    print('max centered direct dot',f'{float((DU@R).abs().max()):.3e}','raw dots 音 候',row(WV[TY]@R))
    WRLEN=t.cat([W[f'layers.{l}.second'].norm(dim=0) for l in range(2)])
    idx=t.randint(N,(B,N),generator=t.Generator().manual_seed(18627))
    BOOT=t.zeros(B,N).scatter_add_(1,idx,t.ones(B,N))/N

class Tape:
    """Stock routing from Daughter.forward. Only later self-values can vary in L1."""
    def __init__(self,stems,j):
        self.j=j
        self.ids=ids=t.cat([stems,text(['的'+X[j]]*len(stems))],dim=1)
        cache={}
        self.stockp=M.forward(ids,cache).exp()
        self.cache=cache
        self.a=cache[head(0,0)][:,-1:,-2:-1]
        self.bias=W['bias'][ids.shape[1]-1]
        x=M.embed[ids]; h=norm(x)
        # Move O before pooling here; the slow check pools V before O.
        x=x+sum(cache[head(0,i)]@ov(h,head(0,i)) for i in range(2))
        self.good=x[:,-1:]; self.bad=self.good-self.a*R
        self.m=[cache[f'layers.{l}.mlp'][:,-1:] for l in range(2)]
        h=norm(x+write(act(x,0),0))
        self.past=0; self.selfw=[]
        for i in range(2):
            n=head(1,i); last=cache[n][:,-1:]
            self.past=self.past+last[:,:,:-1]@ov(h[:,:-1],n)
            self.selfw.append(last[:,:,-1:])
        clean=self.replay(clean=True); cut=self.replay()
        self.s=rms(clean.f)
        self.clean=clean; self.cut=cut
        check('stock_relu',clean.m-t.cat(self.m,-1))
        check('direct_residual',(self.good-self.bad)@DU.T)
        self.delta=(clean.m-cut.m).squeeze(1)
        self.size=self.delta.square().mean(0).sqrt()*WRLEN
        self.origin=self.read(cut.f)
        self.E=(self.read(clean.f)-self.origin)[:,0]
        check('stock_divisor',self.E[...,L]+self.origin[:,0,:,L]-self.E[...,F]-self.origin[:,0,:,F])
        self.A=self.evaluate([ALL])[:,0]
        check('empty_mask',self.evaluate([[]]))
        self.checkpaths(clean)

    def replay(self,mask=None,clean=False):
        x=self.good if clean else self.bad
        m0=act(x,0)
        if mask is not None: m0=t.where(mask[None,:,:128],self.m[0],m0)
        x=x+write(m0,0); h=norm(x)
        v=self.past+sum(self.selfw[i]*ov(h,head(1,i)) for i in range(2))
        u=x+v; m1=act(u,1)
        if mask is not None: m1=t.where(mask[None,:,128:],self.m[1],m1)
        return NS(f=u+write(m1,1),m=t.cat([m0,m1],-1),v=v)

    def read(self,f):
        # [page, patch, destination ending, metric]. C is negative rival LSE
        # in the same gauge as the centered target. Take differences after this.
        s=rms(f); raw=f@WV.T; bias=self.bias[WORDS]
        def at(div):
            z=raw/div+bias
            ref=z[...,REFLOC].mean(-1,keepdim=True)
            targets=z[...,TY]
            rivals=t.stack([t.logsumexp(z[...,oth],dim=-1) for oth in OTH],-1)
            return targets-rivals, targets-ref, ref-rivals, targets
        live,tl,c,yl=at(s); fixed,tf,cf,yf=at(self.s)
        a=t.stack([live,fixed,tf,tl-tf,c,cf,live-fixed,yl,yf,s.expand_as(live),100*live.sigmoid(),100*fixed.sigmoid()],-1)
        check('live_identity',a[...,L]-a[...,T]-a[...,S]-a[...,C])
        check('fixed_identity',a[...,L]-a[...,T]-a[...,CF]-a[...,DR])
        return a

    def evaluate(self,sets):
        pieces=[]
        for mask in masks(sets).split(16):
            f=self.replay(mask).f
            pieces.append(self.read(f)-self.origin)
        return t.cat(pieces,1)

    def checkpaths(self,clean):
        # Exact target score at fixed scale from residual changes.
        for o,expected in [(clean,self.E),(self.replay(masks([ALL])),self.A)]:
            dm=o.m-self.cut.m
            vf=write(dm[...,:128],0)+(o.v-self.cut.v)+write(dm[...,128:],1)
            check('Tfixed_paths',expected[:,:,T]-((vf@DU[:2].T)/self.s)[:,0])
        check('all_mask',self.replay(masks([ALL])).m-t.cat(self.m,-1))

def slow_gate(b,groups):
    # Independent full-page replay, explicitly pool all values each time.
    ids=b.ids[:4]; Tm=ids.shape[1]
    for group in [None,[],ALL,[3],[139],[8,21,46,130,209,242]]+groups:
        x=M.embed[ids]; mask=masks([group or []])[0]
        for l in range(2):
            h=norm(x); update=0
            for i in range(2):
                n=head(l,i); a=b.cache[n][:4]
                val=h@W[n+'.v'].T
                update=update+(a@val)@W[n+'.o'].T
            x=x+update
            if l==0 and group is not None: x[:,-1]-=b.cache[head(0,0)][:4,-1,-2,None]*R
            m=act(x,l); restore=mask[128*l:128*(l+1)]
            m[:,-1,restore]=b.cache[f'layers.{l}.mlp'][:4,-1,restore]
            x=x+write(m,l)
        f=b.replay(masks([group or []]),clean=group is None).f[:4,0]
        check('full_vs_local_f',x[:,-1]-f)
        h=norm(x); z=h@U.T+W['bias'][:Tm]
        if group is None:
            p=t.cat([z,M._scores(h,'pointer',2)],-1).softmax(-1)
            mix=p[...,:len(U)].clone().scatter_add_(-1,ids[:,None,:].expand(-1,Tm,-1),p[...,len(U):])
            check('stock_pointer',mix-b.stockp[:4])
            s0=rms(x[:,-1]); check('stock_rms',s0-b.s[:4,0])
        zfix=x[:,-1]/s0@U.T+W['bias'][Tm-1]
        book=b.read(b.replay(masks([group or []]),clean=group is None).f)[:4,0]
        for key,zz in [(L,z[:,-1]),(F,zfix)]:
            prob=zz[:,WORDS].softmax(-1)[:,TY]
            check('logodds',prob.log()-t.log1p(-prob)-book[:,:,key])
        check('raw_target',z[:,-1, [M.id[c] for c in Y[:2]]]-book[:,:,RAW])

def anchor():
    print('D118 anchor archive sha256',sha(OLD)); assert sha(OLD)==OSHA
    old=[json.loads(p) for p in OLD.read_text(encoding='utf8').splitlines()]
    test=text([p['prefix'] for p in old if p['set']=='test']); assert len(test)==128
    print('D118 128 old test only. stock-CUT stock-CLAMP all-neuron rescue')
    for j,expected in enumerate([('+0.9256','+0.0450'),('+0.9998','+0.1805')]):
        b=Tape(test,j); slow_gate(b,[])
        e=b.E[:,j,L].mean(); a=b.A[:,j,L].mean()
        print(ANCH[j],row([e,e-a,a]))
        assert (fmt(e),fmt(e-a))==expected
    print('D118 replay PASS, stock and full frozen reference PASS')
    return set(p['prefix'] for p in old)

def fresh(old):
    seen=old.copy(); seed=FIRST; records=[]; pages=[]
    for name,n in zip(ANCH+['test'],[D,D,N]):
        start=seed; data=[]
        while len(data)<n:
            p=poem(M,seed,n=23,temperature=.85); seed+=1
            assert len(p)==24 and p[0]=='~' and '＊' not in p and all(c in M.id for c in p)
            if p in seen: continue
            seen.add(p); data.append(p); records.append(dict(seed=seed-1,split=name,prefix=p))
        pages.append(text(data))
        print(name,'n',len(data),'seeds',start,'..',seed-1,'duplicates skipped',seed-start-len(data))
    assert len(seen)==len(old)+len(records)
    Path('pages.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records),encoding='utf8')
    print('fresh',len(records),'distinct 24-token stems, bare ~ plus 23 draws, T 0.85; no repeats with D118. pages.jsonl',sha('pages.jsonl'))
    return pages

def strata(size):
    labels=[]; band={}
    for l in range(2):
        layer=ALL[l*128:(l+1)*128]
        nz=sorted([i for i in layer if size[i]>0],key=lambda i:(float(size[i]),i))
        for r,i in enumerate(nz): band[i]=1+4*r//len(nz)
        labels.extend([(l,band.get(i,0)) for i in layer])
    return labels

def discover(pages):
    single=[]; ds=[]; ranks=[]; fixed=[]
    for j in range(2):
        b=Tape(pages[j],j); ds.append(b)
        vals=b.evaluate([[i] for i in ALL])[:,:,j].mean(0)
        single.append(vals)
        ranks.append(order(vals[:,L])); fixed.append(order(vals[:,F]))
        print('\nDISCOVERY',ANCH[j],'n',len(pages[j]),'256 singly restored units')
        print('layer, movement bin (0 silent, 1..4 increasing), counts',sorted(Counter(strata(b.size)).items()))
        print('live top 16',names(ranks[j][:16])); print('fixed top 8',names(fixed[j][:K]))
        print('rank unit discovery live fixed Tfixed RMSodds Cfixed signedActivationDelta RMSwrite')
        for r,i in enumerate(ranks[j][:16],1):
            print(r,unit(i),row([*single[j][i,[L,F,T,DR,CF]],b.delta[:,i].mean(),b.size[i]]))
    both=t.minimum(single[0][:,L],single[1][:,L]); co=[i for i in order(both) if both[i]>0]
    common=co[:K]; print('positive minimum live singles',len(co),'common screen',names(common))
    main=[r[:K] for r in ranks]
    inter=sorted(set(main[0]) & set(main[1]))
    print('live overlap',len(inter),'/ 8',names(inter),'fixed overlap',len(set(fixed[0][:K]) & set(fixed[1][:K])))
    groups={'A':main[0],'B':main[1],'overlap':inter,'both':sorted(set(main[0]+main[1])),'minLive':common}
    for j,k in enumerate('AB'):
        groups[k+'only']=[i for i in main[j] if i not in inter]
        groups[k+'4']=ranks[j][:4]; groups[k+'16']=ranks[j][:16]
        groups[k+'fixed']=fixed[j][:K]
        for l in range(2): groups[k+'L'+str(l)]=[i for i in main[j] if i//128==l]
    print('LOCKED A trained on 聲音, B on 時候; only = exclusive, fixed = re-ranked, minLive = joint selection (not transfer).')
    for key,ids in groups.items(): print(key,len(ids),names(ids))
    Path('sets.json').write_text(json.dumps(groups,indent=2)+'\n')
    print('sets.json',sha('sets.json'),'zero-based flattened L0 then L1')
    return NS(b=ds,single=single,ranks=ranks,fixed=fixed,groups=groups,main=main,common=common)

def randsets(ids,lab,rng):
    pools=defaultdict(list)
    for i,key in enumerate(lab): pools[key].append(i)
    cnt=Counter(lab[i] for i in ids); out=[]
    for _ in range(Q):
        units=sorted(i for key,n in sorted(cnt.items()) for i in rng.sample(pools[key],n))
        assert len(set(units))==K and Counter(lab[i] for i in units)==cnt
        out.append(units)
    return out

def controls(d,tapes,res):
    rng=random.Random(186255); gates={}
    print('\nCONTROLS 255 sets per recipient/list/family. Compare signed means; absolute ranks also reported; q95 interpolated. Matching based only on discovery.')
    print('condition: sum of individual write sizes (RMS delta activation x output norm) for tested set, random mean; discovery then held. Not a joint effect.')
    print('readout: observed mean; control mean, median, q95, max; number strictly beaten signed, absolute; passed signed q95')
    with open('controls.tsv','w',encoding='utf8') as f:
        print('destination\tlist\tfamily\tdraw\tunits\tmeanLive\tmeanFixed\tsumDiscWrite\tsumHeldWrite',file=f)
        for j,b in enumerate(tapes):
            for k in 'AB':
                ids=d.groups[k]; own=res[j][k][:,j].mean(0)
                for name,lab in [('layer',[i//128 for i in ALL]),('response',strata(d.b[j].size))]:
                    draws=randsets(ids,lab,rng)
                    z=b.evaluate(draws)[:,:,j].mean(0)
                    index=t.tensor(draws)
                    ds=d.b[j].size[index].sum(1); ts=b.size[index].sum(1)
                    print(ANCH[j],k,name,'sizeDisc/set vs null, sizeHeld/set vs null',row([d.b[j].size[ids].sum(),ds.mean(),b.size[ids].sum(),ts.mean()]),'distinct',len(set(tuple(g) for g in draws)))
                    for n,us in enumerate(draws):
                        print(ANCH[j],k,name,n,names(us),*[f'{float(v):.10f}' for v in [z[n,L],z[n,F],ds[n],ts[n]]],file=f,sep='\t')
                    for h,which in [(L,'live'),(F,'fixed')]:
                        a=own[h]; null=z[:,h]; q95=t.quantile(null,.95)
                        beat=int((null<a).sum()); abeat=int((null.abs()<a.abs()).sum())
                        ok=bool(a>q95); gates[j,k,h,name]=ok
                        print(ANCH[j],k,name,which,row([a,null.mean(),null.median(),q95,null.max()]),f'{beat}/255',f'{abeat}/255',ok)
    return gates

def neuron_ledger(d,tapes,singles):
    print('\nDISCOVERY AND HELD-OUT SINGLE-UNIT RESCUE (not additive)')
    print('unit | each of 聲音 then 時候: discovery live rank, discovery live; held live fixed Tfixed RMSodds, signed stock-cut activation mean, fraction positive, negative')
    chosen=list(dict.fromkeys(d.main[0]+d.main[1]+d.common))
    for i in chosen:
        fields=[unit(i)]
        for j in range(2):
            a=tapes[j].delta[:,i]; z=singles[j][:,i].mean(0)
            fields.extend([str(d.ranks[j].index(i)+1),row([d.single[j][i,L],*z[[L,F,T,DR]],a.mean(),(a>0).double().mean(),(a<0).double().mean()])])
        print(*fields)
    for label,ids in [('intersection',d.groups['overlap']),('minLive',d.common)]:
        if not ids: continue
        same=(tapes[0].delta[:,ids].mean(0)*tapes[1].delta[:,ids].mean(0))>0
        posboth=(singles[0][:,ids,L].mean(0)>0)&(singles[1][:,ids,L].mean(0)>0)
        print(label,'same mean activation sign',f'{int(same.sum())}/{len(ids)}','positive single live at both',f'{int(posboth.sum())}/{len(ids)}')
        for j in range(2):
            for i in ids: print(label,ANCH[j],unit(i),'live',mc(singles[j][:,i,L]),'fixed',mc(singles[j][:,i,F]))
    with open('neurons.tsv','w',encoding='utf8') as f:
        print('dest','unit','rankLive','rankFixed','discRMSwrite','discAvgChange','heldRMSwrite','heldAvgChange',*[p+k for p in ('disc_','held_') for k in FIELDS.split()],file=f,sep='\t')
        for j in range(2):
            for i in ALL:
                v=[d.b[j].size[i],d.b[j].delta[:,i].mean(),tapes[j].size[i],tapes[j].delta[:,i].mean(),*d.single[j][i],*singles[j][:,i].mean(0)]
                print(ANCH[j],unit(i),d.ranks[j].index(i)+1,d.fixed[j].index(i)+1,*[f'{float(a):.10f}' for a in v],sep='\t',file=f)

def test(data,d):
    print('\nTEST 192 matched pages. 4000 paired page bootstrap draws, 95% intervals. Δ relative to cut R. E = stock minus CUT; A_all = CLAMP minus CUT; E-A_all = stock minus CLAMP.')
    print('live = Tfixed + Tscale + Clive = Tfixed + Cfixed + RMSodds. fixed = Tfixed + Cfixed. T centered against 355; raw uncentered; P in percentage points.')
    res=[]; tapes=[]; singles=[]
    with open('paired.tsv','w',encoding='utf8') as f:
        print('page','starter','target','edit',*FIELDS.split(),file=f,sep='\t')
        for r,x in enumerate(X):
            b=Tape(data,r)
            if r<2:
                slow_gate(b,d.main); tapes.append(b)
                singles.append(b.evaluate([[i] for i in ALL])[:,:,r])
            out=b.evaluate(list(d.groups.values()))
            arms={key:out[:,i] for i,key in enumerate(d.groups)}
            res.append(arms)
            if r<2:
                print('\n',ANCH[r],'mean attention to 的',fmt(b.a.mean()),'final RMS stock / cut',row([b.s.mean(),rms(b.cut.f).mean()]))
                print('mean P among Han, stock/CUT/CLAMP, live %',row([b.origin[:,0,r,P].mean()+v[:,r,P].mean() for v in [b.E,t.zeros_like(b.E),b.A]]))
                print('mean P among Han, stock/CUT/CLAMP, fixed %',row([b.origin[:,0,r,PF].mean()+v[:,r,PF].mean() for v in [b.E,t.zeros_like(b.E),b.A]]))
                print('patch',FIELDS)
                for key,v in {'E':b.E,'A_all':b.A,'E-A_all':b.E-b.A,**arms}.items():
                    print(ANCH[r],key,row(v[:,r].mean(0)))
                print('intervals: live; fixed; centered target fixed; net RMS on odds; fixed competition')
                for key,v in {'E':b.E,'A_all':b.A,'E-A_all':b.E-b.A,**{key:arms[key] for key in ['A','B','overlap','Aonly','Bonly','minLive','Afixed','Bfixed']}}.items():
                    print(ANCH[r],key,*[mc(v[:,r,h]) for h in [L,F,T,DR,CF]])
                for key in 'AB':
                    z=arms[key][:,r]; ids=d.groups[key]
                    print(ANCH[r],key,'joint minus summed single rescue live/fixed',row((z-singles[r][:,ids].sum(1)).mean(0)[:2]))
                    print(ANCH[r],key,'joint minus layer subset sum live/fixed',row((z-arms[key+'L0'][:,r]-arms[key+'L1'][:,r]).mean(0)[:2]))
            for key,v in {'E':b.E,'A_all':b.A,**{k:arms[k] for k in ['A','B','overlap','minLive']}}.items():
                for j in range(2):
                    for page,vals in enumerate(v[:,j].tolist()):
                        print(page,x,Y[j],key,*[f'{a:.10f}' for a in vals],file=f,sep='\t')
    neuron_ledger(d,tapes,singles)
    gates=controls(d,tapes,res)
    print('\nWRONG STARTERS, same ending and units, clean recipient activations. Columns: A-live A-fixed B-live B-fixed for 音, then for 候')
    for x,arms in zip(X,res):
        print('的'+x,row([arms[k][:,j,h].mean() for j in range(2) for k in 'AB' for h in [L,F]]))
    for j in range(2):
        for k in 'AB':
            other=t.stack([r[k][:,j] for r in res[2:]]).mean(0)
            swapped=res[1-j][k][:,j]; correct=res[j][k][:,j]
            print(ANCH[j],k,'9 mismatch mean live/fixed',mc(other[:,L]),mc(other[:,F]),'swapped',X[1-j]+Y[j],mc(swapped[:,L]),mc(swapped[:,F]))
            print(ANCH[j],k,'minus 9 mismatches live/fixed',mc(correct[:,L]-other[:,L]),mc(correct[:,F]-other[:,F]),'minus swap',mc(correct[:,L]-swapped[:,L]),mc(correct[:,F]-swapped[:,F]))
    decision(tapes,res,gates)

def decision(tapes,res,gates):
    print('\nDECISIONS: A=聲音 list B=時候 list. E and A_all >=0.50. own >=0.15 and >=20% A_all. cross >=0.10 and >=25% own. cue gap >=0.05. 95% intervals, both signed null q95 bars.')
    rep=[]; sensitive=[]; passes=[[],[]]; specificity=[[],[]]; target=[]
    for j,b in enumerate(tapes):
        label=ANCH[j]; k='AB'[j]; alt='BA'[j]
        e=b.E[:,j,L]; a=b.A[:,j,L]; own=res[j][k][:,j]; cross=res[j][alt][:,j]
        mis=t.stack([r[alt][:,j] for r in res[2:]]).mean(0)
        def above(src,h): return gates[j,src,h,'layer'] and gates[j,src,h,'response']
        rep.append(bool(e.mean()>=.5 and a.mean()>=.5 and pos(e) and pos(a)))
        sensitive.append(bool(own[:,L].mean()>=.15 and own[:,L].mean()>=.20*a.mean() and pos(own[:,L]) and above(k,L)))
        print(label,'replication',rep[-1],'sensitivity',sensitive[-1],'own/all',fmt(own[:,L].mean()/a.mean()),'cross/all',fmt(cross[:,L].mean()/a.mean()))
        print(label,'A_all minus 0.50',mc(a-.5),'all RMSodds fraction',fmt(b.A[:,j,DR].mean()/a.mean()))
        for h,mode in [(L,'live'),(F,'fixed')]:
            o=own[:,h]; c=cross[:,h]; gap=c-mis[:,h]
            flags=[float(c.mean())>=.10,bool(o.mean()>0 and c.mean()>=.25*o.mean()),pos(c),above(alt,h)]
            passes[h].append(all(flags))
            specificity[h].append(bool(gap.mean()>=.05 and pos(gap)))
            print(alt,'to',label,mode,'own',mc(o),'cross',mc(c),'cross/own',fmt(c.mean()/o.mean()),'cross-own',mc(c-o))
            print(alt,'to',label,mode,'cross-0.10',mc(c-.10),'cross-25%own',mc(c-.25*o),'flags(size fraction positive bothNulls)',*flags,'pass',passes[h][-1],'cue gap',mc(gap),'specific',specificity[h][-1])
        target.append(pos(cross[:,T])); print(alt,'to',label,'fixed centered score',mc(cross[:,T]),'positive',target[-1])
    print('Summary in recipient order 聲音 時候: replication',rep,'own sensitivity',sensitive,'cross live',passes[L],'cross fixed',passes[F],'targets',target,'cue live',specificity[L],'cue fixed',specificity[F])
    ok=all(rep+sensitive)
    robust=ok and all(passes[L]+passes[F]+target+specificity[L]+specificity[F])
    live=['NO TOP-LIST TRANSFER','ASYMMETRIC','SHARED LIVE'][sum(passes[L])]
    print('D186 primary',live if ok else 'LIMITED SENSITIVITY','robust cue-sensitive sharing',robust)

def main():
    setup(); old=anchor(); pages=fresh(old); d=discover(pages[:2]); test(pages[2],d)
    print('\nChecks max abs errors <1e-9')
    for key,v in sorted(MAXERR.items()): print(key,f'{v:.3e}')
    print('Random strata/count and duplicate checks PASS. All numerical and replay gates PASS.')
    print('poem.txt stock bare ~ 80 draws at 0.85, seed 20261227')
    Path('poem.txt').write_text(poem(M,20261227),encoding='utf8')
    for path in ['paired.tsv','controls.tsv','neurons.tsv','poem.txt']:
        print(path,'sha256',sha(path))
    print('stock sha256 end',sha(WFILE)); assert sha(WFILE)==SHA
    print('D186 DONE')

if __name__=='__main__':
    with open('output.txt','w',encoding='utf8',buffering=1) as out, contextlib.redirect_stdout(out):
        try: main()
        except BaseException:
            traceback.print_exc(file=out)
            raise
    print('D186 complete; see output.txt')
