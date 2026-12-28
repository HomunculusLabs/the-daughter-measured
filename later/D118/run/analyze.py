"""D118. Run from this directory: dispatcher/dpy analyze.py
The unweighted edits below live after O, not in Q/K, the source embedding or a model file.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
from types import SimpleNamespace as NS
import contextlib, gzip, hashlib, itertools, json, traceback
HERE = Path(__file__).resolve().parent
assert HERE == Path.cwd()
sys.path.insert(0, str(HERE.parents[1]/'tools'))
from common import load, WDIR, poem
import torch as t

t.set_default_dtype(t.float64)
t.set_grad_enabled(False)
CORE = '聲音 時候 歲月 花兒 月亮'.split()
HELD = '眼淚 心情 身影 童年 星光 歌曲'.split()
PAIRS = CORE + HELD
K = len(PAIRS)
J = list(range(K))
PANELS = [list(range(len(CORE))), list(range(len(CORE), K))]
NEXT = {i:group[(n+1)%len(group)] for group in PANELS for n,i in enumerate(group)}
PREV = {j:i for i,j in NEXT.items()}
LABEL = ''.join(s[1] for s in PAIRS)
HASH = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
WEIGHTS = Path(WDIR)/'model.safetensors'
ARCHIVE = HERE.parent/'20261224-wave5-D42/poems-fresh-on.jsonl.gz'
N, NC, FIRST, NR, NB = 128, 32, 11827000, 63, 2000

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def unit(x): return x / t.linalg.vector_norm(x, dim=-1, keepdim=True)
def rms(x): return (x.square().mean(-1,keepdim=True)+1e-6).sqrt()
def norm(x): return x / rms(x)
def peak(x): return float(x.abs().max())
def pct(x): return f'{100*float(x):.4f}%'
def sf(x): return f'{float(x):+.4f}'
def row(x): return ' '.join(sf(e) for e in x)
def net(l,i): return f'layers.{l}.heads.{i}'
def mlp(x,l): return (norm(x) @ W[f'layers.{l}.first'].T).relu() @ W[f'layers.{l}.second'].T
def ov(h,n): return (h @ W[n+'.v'].T) @ W[n+'.o'].T
def append(stems,src,k):
    suffix=t.tensor([M.encode(src+PAIRS[k][0])]).expand(len(stems),-1)
    return t.cat([stems,suffix],1)

def base(ids):
    # Stock at each position; only last position will vary in replay.
    h = norm(M.embed[ids]); x=M.embed[ids]
    for i in range(2):
        n=net(0,i); a=M._scores(h,n,i).softmax(-1)
        if i==0: att=a[:,-1:,-2:-1].clone()
        x=x + a@Z[i][ids]
    pre=x[:,-1:].clone()
    h=norm(x+mlp(x,0)); past=0; selfmass=[]
    for i in range(2):
        n=net(1,i); a=M._scores(h,n,i)[:,-1:].softmax(-1)
        selfmass.append(a[:,:,-1:].clone())
        past=past+a[:,:,:-1]@ov(h[:,:-1],n)
    return NS(pre=pre,att=att,past=past,selfmass=selfmass,bias=W['bias'][ids.shape[1]-1],h=h)

def fixed(b,pre,clamp=None):
    # shape [stem, variant, residual]. Exact frozen probabilities, including self.
    m0=mlp(pre,0) if clamp is None else clamp.m0
    x=pre+m0; h=norm(x)
    v1=b.past + sum(mass*ov(h,net(1,i)) for i,mass in enumerate(b.selfmass))
    x=x+v1
    m1=mlp(x,1) if clamp is None else clamp.m1
    f=x+m1; s=rms(f)
    return NS(pre=pre,m0=m0,v1=v1,m1=m1,f=f,s=s,z=(f/s)@U.T+b.bias)

def reference(ids, patch=None, swap=None, freeze=False, clamped=False):
    # Separate full-sequence implementation. Use cache from stock for frozen a and activations;
    # use actual V replacement pre-O for the D72 replay (free later routing).
    cache={}; stock=M.forward(ids,cache).exp()
    x=M.embed[ids]
    for l in range(2):
        h=norm(x); add=0
        for i in range(2):
            n=net(l,i)
            a=cache[n] if freeze else M._scores(h,n,i).softmax(-1)
            v=h@W[n+'.v'].T; pooled=a@v
            if (l,i)==(0,0):
                if swap is not None:
                    alt=norm(M.embed[M.id[swap]])@W[n+'.v'].T
                    pooled[:,-1]+=a[:,-1,-2,None]*(alt-v[:,-2])
                att=a[:,-1,-2,None]
            add=add+pooled@W[n+'.o'].T
        x=x+add
        if l==0 and patch is not None: x[:,-1]+=att*patch
        if clamped: x=x+cache[f'layers.{l}.mlp']@W[f'layers.{l}.second'].T
        else: x=x+mlp(x,l)
    h=norm(x); z=h@U.T+W['bias'][:ids.shape[1]]
    p=t.cat([z,M._scores(h,'pointer',2)],-1).softmax(-1)
    mix=p[:,:,:len(U)].clone()
    mix.scatter_add_(-1,ids[:,None,:].expand(-1,ids.shape[1],-1),p[:,:,len(U):])
    return NS(z=z[:,-1],mix=mix,stock=stock,att=att)

def replay_anchor():
    print('D72 exploratory free-L1 V-only anchor, 32 original 24-token stems; archive',sha(ARCHIVE))
    assert sha(ARCHIVE)=='437cbda1681e232f5fa0d821a31b2f8f32033a4dd01fe5c0ff0367357f6294e6'
    with gzip.open(ARCHIVE,'rt',encoding='utf8') as f:
        a=t.tensor([M.encode(json.loads(s))[:24] for s in itertools.islice(f,2048,2080)])
    for k,want in enumerate([43.675,79.477]):
        ids=append(a,'一',k); r=reference(ids,swap='的'); val=float(r.z.softmax(-1)[:,Y[k]].mean()*100)
        print(PAIRS[k],f'V={val:.6f}% expected {want:.3f}%')
        assert abs(val-want)<.002
    print('D72 replay PASS')

def fresh():
    pages=[poem(M,seed=FIRST+i,n=23) for i in range(NC+N)]
    assert all(len(p)==24 and p.startswith('~') and '＊' not in p and all(c in M.id for c in p) for p in pages)
    ids=t.tensor([M.encode(p) for p in pages]); print(f'fresh 24-token stems 0.85 train={NC} ({FIRST}..{FIRST+NC-1}) test={N} ({FIRST+NC}..{FIRST+N-1}) distinct={len(set(pages))}')
    print('train/test shared strings',len(set(pages[:NC]) & set(pages[NC:])))
    Path('stems.jsonl').write_text(''.join(json.dumps({'seed':FIRST+i,'set':'calibration' if i<NC else 'test','prefix':p},ensure_ascii=False)+'\n' for i,p in enumerate(pages)))
    print('stems.jsonl',sha('stems.jsonl'))
    return ids[:NC],ids[NC:]

def checks(stems):
    mixerr=zerr=aerr=frozenerr=clamperr=swaperr=0
    for k in J:
        for src,alt in [('的','一'),('一','的')]:
            ids=append(stems[:4],src,k); b=base(ids); r=reference(ids); stock=fixed(b,b.pre)
            mixerr=max(mixerr,peak(r.mix-r.stock)); zerr=max(zerr,peak(stock.z[:,0]-r.z)); aerr=max(aerr,peak(r.att-b.att[:,0]))
            d=Z[0][M.id[alt]]-Z[0][M.id[src]]
            v=d@AX[k]*AX[k]; pre=b.pre+b.att*v
            frozenerr=max(frozenerr,peak(fixed(b,pre).z[:,0]-reference(ids,patch=v,freeze=True).z))
            clamperr=max(clamperr,peak(fixed(b,pre,stock).z[:,0]-reference(ids,patch=v,freeze=True,clamped=True).z))
            swaperr=max(swaperr,peak(fixed(b,b.pre+b.att*d).z[:,0]-reference(ids,swap=alt,freeze=True).z))
    print('gates 4 stems per pair per arm: max errors vs stock pointer mix, logits, a, frozen own contrast, clamped, frozen swap',*[f'{v:.3e}' for v in [mixerr,zerr,aerr,frozenerr,clamperr,swaperr]])
    assert max(mixerr,zerr,aerr,frozenerr,clamperr,swaperr)<1e-9
    print('full-sequence and local replay PASS')

def learn(cal):
    grads=[]
    for j in PANELS[0]:
        b=base(append(cal,'的',j))
        half=b.pre-.5*b.att*DE
        with t.enable_grad():
            w=half.detach().requires_grad_(True); o=fixed(b,w)
            val=(o.z[...,Y[j]]-o.z[...,REF].mean(-1)).sum()
            grad=t.autograd.grad(val,w)[0]
        grads.append(unit(grad.mean((0,1))))
    g=t.stack(grads); A=[]; B=[]
    for k in J:
        keep=[i for i in PANELS[0] if i!=k]
        A.append(unit(g[keep].sum(0))); B.append(unit(AX[keep].sum(0)))
        print('fit',PAIRS[k],'from',' '.join(PAIRS[i] for i in keep), 'cos(grad-axis,read-axis)',sf(A[-1]@B[-1]))
    assert all(t.equal(A[-1],A[k]) for k in PANELS[1])
    return t.stack(A),t.stack(B)

def proj(d,axes): return (axes@d).unsqueeze(-1)*axes
def toward(ax,d): return ax*t.where((ax@d)<0,-1.,1.).unsqueeze(-1)
def span(d,axes):
    q=t.linalg.qr(axes.T,mode='reduced').Q
    return (d@q)@q.T

def edits(d,arm):
    single=proj(d,AX)
    shared=proj(d,GR); matched=toward(GR,d)*single.norm(dim=-1,keepdim=True)
    read=proj(d,RD); unique=proj(d,UNIQUE); raw=proj(d,unit(U[Y]))
    rand=toward(RAND,d)
    print('\n'+arm,'unweighted edit lengths and signed coefficients; norm d=',sf(d.norm()))
    print('pair |u.d|signed direct(d) direct(own) |unique| |grad| |read|')
    for i in J:
        print(PAIRS[i],row([AX[i]@d,DU[i]@d,DU[i]@single[i],unique[i].norm(),shared[i].norm(),read[i].norm()]))
    def for_cue(k):
        # The full cross, raw and unique rows are the same in every context. Extra controls
        # for the current target k and the previous target (for the rotated benchmark).
        names={'full':d,'spanAll':span(d,AX),'spanCore':span(d,AX[PANELS[0]])}
        for uid,vecs in [('p',single),('u',unique),('raw',raw)]:
            for i,v in enumerate(vecs): names[uid+str(i)]=v
        for j in ([k,PREV[k]] if arm=='CUT' else [k]):
            names['G'+str(j)]=shared[j]; names['Gm'+str(j)]=matched[j]; names['R'+str(j)]=read[j]
            assert abs(float(matched[j].norm()-single[j].norm()))<1e-12
            random=rand*single[j].norm()
            assert peak(random.norm(dim=1)-single[j].norm())<1e-12
            for i,v in enumerate(random): names[f'r{j}:{i}']=v
        return {key:i for i,key in enumerate(names)},t.stack(list(names.values()))
    return for_cue

def stats(z):
    pw=z[...,WORDS].softmax(-1)[...,YWORD]
    odds=t.log(pw)-t.log1p(-pw)
    return NS(y=z[...,Y],p=z.softmax(-1)[...,Y],pw=pw,odds=odds,margin=z[...,Y]-z[...,REF].mean(-1,keepdim=True))

def measure(b,sgn,name,vectors,k):
    # sgn also sets effect orientation: stock - cut, put - stock.
    stock=fixed(b,b.pre); s=stats(stock.z); means={}; samples={}; residerr=0
    for vs in vectors.split(24):
        pre=b.pre+sgn*b.att*vs[None,:,:]
        edit=fixed(b,pre); e=stats(edit.z)
        clamp=stats(fixed(b,pre,stock).z)
        out={}
        for attr in ('odds','pw','p','margin','y'):
            out[attr]=sgn*(getattr(e,attr)-getattr(s,attr))
        out['clamp']=sgn*(clamp.odds-s.odds)
        out['increment']=out['odds']-out['clamp']
        for key in ('pre','m0','v1','m1'):
            out[key]=sgn*((getattr(edit,key)-getattr(stock,key))@DU.T)/stock.s
        out['scale']=sgn*(edit.f@DU.T)*(1/edit.s-1/stock.s)
        out['competition']=out['odds']-out['margin']
        out['mlp_unscaled']=(out['m0']+out['m1'])*stock.s/b.att
        out['direct_unscaled']=out['pre']*stock.s/b.att
        residerr=max(residerr,peak(out['margin']-sum(out[key] for key in ('pre','m0','v1','m1','scale'))),peak(out['direct_unscaled']-vs@DU.T))
        for key,val in out.items():
            means.setdefault(key,[]).append(val.mean(0))
            if key in ('odds','pw','clamp','increment'):
                samples.setdefault(key,[]).append(val[:,:,k].clone())
    res=NS(idx=name,avg={key:t.cat(seq) for key,seq in means.items()},trial={key:t.cat(seq,dim=1) for key,seq in samples.items()},a=b.att.mean(),pw=s.pw.mean((0,1)),p=s.p.mean((0,1)),err=residerr)
    assert all(t.isfinite(v).all().item() for v in res.avg.values())
    return res

def val(r,key,j,kind='odds'): return r.avg[kind][r.idx[key],j]
def sample(r,key,kind='odds'): return r.trial[kind][:,r.idx[key]]
def boot(x): return BOOT@x
def ci(values): return t.quantile(values,t.tensor([.025,.975]),dim=0)
def interval(values):
    a,c=ci(values); return f'[{sf(a)}, {sf(c)}]'

def matrix(data,kind,prefix='p',factor=1.):
    print(f'matrix {kind} ×{factor:g} rows=direction {prefix}, columns tested starter→ending',' '.join(PAIRS))
    for i in J:
        print(LABEL[i],row([factor*val(data[j],prefix+str(i),j,kind) for j in J]))

def criterion(data,j,rot=False):
    k=NEXT[j] if rot else j; r=data[k]
    def get(key): return float(val(r,key,j))
    own=get('p'+str(j)); full=get('full'); shared=get('G'+str(j)); equal=get('Gm'+str(j))
    cross,source=max((abs(get('p'+str(i))),i) for i in J if i!=j)
    null=t.tensor([abs(get(f'r{j}:{i}')) for i in range(NR)])
    beat=int((null<abs(own)).sum()); gb=int((null<abs(equal)).sum()); q=float(t.quantile(null,.95))
    enough=full>=.5
    hit=enough and own>=max(.25,.2*full) and own>cross and beat>=60
    common=enough and shared>=.5*full and equal>0 and gb>=60
    return NS(full=full,own=own,cross=cross,src=LABEL[source],beat=beat,gb=gb,q=q,shared=shared,equal=equal,hit=hit,sufficient=common,eligible=enough)

def tables(data,arm):
    print('\n======',arm,'======')
    print('max identity / direct per a error',f'{max(r.err for r in data):.3e}','random and shared norm errors <1e-12 PASS')
    assert max(r.err for r in data)<1e-9
    print('Whole and isolated effects. first is stock, second full edit, third own edit; E positive toward 的. pp=word-conditional percentage points.')
    print('pair a | vocabulary P stock/full/own | word P stock/full/own | E_full CI | pp_full CI | E_own CI | pp_own CI')
    for j,r in enumerate(data):
        p='p'+str(j); sg=-1 if arm=='CUT' else 1
        line=[PAIRS[j],f'{r.a:.4f}']
        for key in ('p','pw'):
            init=getattr(r,key)[j]; line.extend([pct(init),pct(init+sg*val(r,'full',j,key)),pct(init+sg*val(r,p,j,key))])
        for edit in ('full',p):
            for key,scl in [('odds',1.),('pw',100.)]:
                a=sample(r,edit,key)*scl; line.extend([sf(a.mean()),interval(boot(a))])
        print(' '.join(line))
    print('Primary grid. All conditional odds units are log odds (nats); pw and p deltas printed in percentage points.')
    for kind in ['odds','pw','p','margin','y','pre','m0','v1','m1','scale','competition','clamp','increment']:
        matrix(data,kind,factor=100. if kind in ['pw','p'] else 1.)
    matrix(data,'odds','u'); matrix(data,'odds','raw')
    print('accounting: target-minus-reference mean margin = direct + MLP0 + L1value + MLP1 + scale; E = margin + competition; E = clamp + increment. Last CI on increment.')
    for edit in ['full','p','G']:
        print('edit',edit,'pair rawY direct MLP0 L1value MLP1 scale margin competition E clamp increment CI')
        for j,r in enumerate(data):
            key=edit if edit=='full' else edit+str(j)
            print(PAIRS[j],row([val(r,key,j,kind) for kind in ['y','pre','m0','v1','m1','scale','margin','competition','odds','clamp','increment']]),interval(boot(sample(r,key,'increment'))))
    print('Summary controls. G=shared grad projection, Gm=shared grad matched, R=shared readout projection. Random: quantile of absolute mean E, beaten by own and Gm (out of 63). Last bits: eligible, own hit, common hit.')
    print('pair full own max|off| from |rand|95 ownN GmN G Gm R unique raw spanCore spanAll own/full G/full flags')
    for j,r in enumerate(data):
        c=criterion(data,j); keys=['R'+str(j),'u'+str(j),'raw'+str(j),'spanCore','spanAll']
        print(PAIRS[j],row([c.full,c.own,c.cross]),c.src,sf(c.q),c.beat,c.gb,row([c.shared,c.equal]+[val(r,key,j) for key in keys]),row([c.own/c.full,c.shared/c.full]),int(c.eligible),int(c.hit),int(c.sufficient))
    if arm=='CUT':
        print('Wrong starter rotation. Measured starter+ending full own max|off| ownN hit')
        for j in J:
            c=criterion(data,j,True)
            print(PAIRS[NEXT[j]][0]+LABEL[j],row([c.full,c.own,c.cross]),c.beat,int(c.hit))
    print('anchor own - |other|, paired percentile CI, ratio to absolute cross; same-unit Gm for comparison')
    for j in (0,1):
        r=data[j]; x=sample(r,'p'+str(j)); y=sample(r,'p'+str(1-j)); g=sample(r,'Gm'+str(j))
        print(PAIRS[j],'own',sf(x.mean()),'cross',sf(y.mean()),'gap',sf(x.mean()-y.mean().abs()),interval(boot(x)-boot(y).abs()),'ratio',f'{float(x.mean()/y.mean().abs()):.3f}','own-Gm',sf((x-g).mean()),interval(boot(x-g)))
    print('Other starter effects of whole and shared projection: rows actual starter; columns all endings, E')
    for key in ['full','G']:
        print(key,LABEL,'(G fitted separately per test starter row)')
        for j,r in enumerate(data): print(PAIRS[j][0],row(r.avg['odds'][r.idx[key if key=='full' else key+str(j)]]))

def specificity(data):
    print('\nCUT starter specificity: unscaled MLP0+MLP1 and direct contributions, per a with RMS removed. Rows starter; columns unembedding test ending.',LABEL)
    verdict=[]
    for edit in ['full','p']:
        grid={}
        for metric in ['mlp_unscaled','direct_unscaled']:
            grid[metric]=t.stack([t.stack([val(r,'full' if edit=='full' else 'p'+str(j),j,metric) for j in J]) for r in data])
        A,D=grid['mlp_unscaled'],grid['direct_unscaled']
        print(edit,'direct row (identical for all starters)',row(D[0]))
        for i,a in enumerate(A): print(PAIRS[i][0],row(a))
        for group in PANELS:
            m=A[group][:,group]; d=D[group][:,group]; n=len(group); idx=t.arange(n)
            def gap(q):
                diag=q.diag().mean(); off=(q.sum()-q.diag().sum())/(n*(n-1)); return diag,off,diag-off
            target,others,diff=gap(m); base_abs=d.abs().mean(); ratio=diff/base_abs
            permutations=t.tensor(list(itertools.permutations(range(n))))
            perm=m[idx,permutations].mean(-1)
            ge=int((perm>=target-1e-12).sum()); p=ge/len(perm)
            control=gap(d)[2]; assert abs(control)<1e-9
            status=bool(ratio>=.10 and p<=.05)
            print(edit,'core' if group==PANELS[0] else 'held','diag',sf(target),'wrong',sf(others),'gap',sf(diff),'mean|direct|',sf(base_abs),'ratio',sf(ratio),'p',f'{ge}/{len(perm)} = {p:.6f}', 'direct gap',f'{float(control):.3e}','pass',status)
            if edit=='full': verdict.append(status)
    return verdict

def decision(cut,put,special):
    print('\nD118 preregistered decisions. 95% intervals: paired over 128 test stems, 2000 draws. 0.25 / 20% own, 0.50 full, 50% shared, 60/63 control, 0.10 MLP ratio, exact p <= 0.05.')
    whole=[]; separate=[]
    for j in (0,1):
        for arm,data in [('CUT',cut),('PUT',put)]:
            r=data[j]; full=sample(r,'full'); pp=100*sample(r,'full','pw')
            ok=bool(full.mean()>=1 and pp.mean()>=10 and ci(boot(full))[0]>0 and ci(boot(pp))[0]>0)
            whole.append(ok)
            own=sample(r,'p'+str(j)); cross=sample(r,'p'+str(1-j)); c=criterion(data,j)
            if arm=='CUT':
                passed=bool(c.own>=.25 and c.full>0 and c.own>=.2*c.full and c.own>=2*abs(float(cross.mean())) and c.beat>=60 and ci(boot(own))[0]>0 and ci(boot(own)-boot(cross).abs())[0]>0)
            else: passed=bool(own.mean()>cross.mean().abs())
            separate.append(passed)
            print(arm,PAIRS[j],'whole',ok,'separation',passed)
    hits=[]; commons=[]
    for panel,group in zip(['core','held'],PANELS):
        c=[criterion(cut,j) for j in group]; rot=[criterion(cut,j,True) for j in group]
        for nm,crit in [('match',c),('rotation',rot)]:
            def count(key):return str(sum(getattr(x,key) for x in crit))+'/'+str(len(crit))
            print(panel,nm,'eligible',count('eligible'),'own',count('hit'),'common',count('sufficient'),'own hits',','.join(PAIRS[j] for j,x in zip(group,crit) if x.hit) or 'none','common hits',','.join(PAIRS[j] for j,x in zip(group,crit) if x.sufficient) or 'none')
        hits.append(sum(x.hit for x in c)); commons.append(sum(x.sufficient for x in c))
    print('Whole anchors',all(whole),'separate levers',all(separate),'transfer prediction',hits[0]>=3 and hits[1]<3,'broad common support',commons[0]>=4 and commons[1]>=3,'MLP match core/held',*special)

def main():
    global M,W,U,Z,Y,WORDS,YWORD,REF,DU,AX,UNIQUE,DE,GR,RD,RAND,BOOT
    print('D118 EIM-1 L0H0 CUT / PUT. stock weights sha256 start',sha(WEIGHTS))
    assert sha(WEIGHTS)==HASH
    print('PREREG.md',sha('PREREG.md'),'analyze.py',sha('analyze.py'))
    M=load(threads=1); W=M.W; U=M.unembed
    print('torch',t.__version__,'threads',t.get_num_threads(),'dtype',U.dtype,'device',U.device)
    assert t.get_num_threads()==1 and U.device.type=='cpu' and U.dtype==t.float64
    assert all(c in M.id for c in '的一'+''.join(PAIRS))
    print('core',*CORE,'independent candidates',*HELD)
    WORDS=[i for i,c in enumerate(M.vocab) if '\u4e00'<=c<='\u9fff']
    assert set(M.vocab)-{M.vocab[i] for i in WORDS}==set('~＊。，？！\n ')
    Y=[M.id[c] for c in LABEL]; YWORD=[WORDS.index(y) for y in Y]
    REF=[i for i in WORDS if M.vocab[i] not in ''.join(PAIRS)]
    DU=U[Y]-U[REF].mean(0); AX=unit(DU)
    print(len(U),'tokens;',len(WORDS),'word outputs;',len(REF),'reference words;',K,'pairs; centered cosine')
    for k in J: print(LABEL[k],row(AX[k]@AX.T))
    assert int(t.linalg.matrix_rank(AX))==K
    UNIQUE=t.stack([unit(AX[i]-span(AX[i],AX[[j for j in J if j!=i]])) for i in J])
    cross=(UNIQUE@AX.T).fill_diagonal_(0); assert peak(cross)<1e-10
    print('max unique axis dot unrelated readout',f'{peak(cross):.3e}')
    Z=[ov(norm(M.embed),net(0,i)) for i in range(2)]; DE=Z[0][M.id['的']]
    RAND=unit(t.randn((NR,U.shape[1]),generator=t.Generator().manual_seed(11863)))
    idx=t.randint(N,(NB,N),generator=t.Generator().manual_seed(11827))
    BOOT=t.zeros(NB,N).scatter_add_(1,idx,t.ones(NB,N))/N
    replay_anchor(); cal,test=fresh(); checks(test)
    GR,RD=learn(cal); results=[]
    for arm,src,sgn,d in [('CUT','的',-1,DE),('PUT','一',1,DE-Z[0][M.id['一']])]:
        bycue=edits(d,arm); data=[]
        for k in J:
            ids=append(test,src,k); b=base(ids); name,vs=bycue(k)
            data.append(measure(b,sgn,name,vs,k))
        tables(data,arm); results.append(data)
    special=specificity(results[0]); decision(*results,special)
    print('poem.txt seed 20261227 stock bare ~ 80 draws at 0.85')
    Path('poem.txt').write_text(poem(M,20261227),encoding='utf8')
    print('stock weights sha256 end',sha(WEIGHTS)); assert sha(WEIGHTS)==HASH
    print('D118 DONE — all checks PASS; fixed attention throughout primary study')

if __name__=='__main__':
    with open('output.txt','w',encoding='utf8',buffering=1) as out, contextlib.redirect_stdout(out):
        try: main()
        except BaseException:
            traceback.print_exc(file=out)
            raise
    print('D118 complete; see output.txt')
