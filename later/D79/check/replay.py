"""D79-v independent forward and activation-transplant test. Run via dpy replay.py.
No D79 imports. Direct bilinear forms for lagged and simultaneous keys. Merge
unnormalized exp scores by character, raise to inverse temperature, normalize.
Recompute from each archived poem with no input after its last scored prefix.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import gzip, hashlib, json, math, os, time, re, csv
from itertools import product
from collections import namedtuple
R = Path.cwd()
assert R == Path(__file__).resolve().parent and R.name=='20261225-burn-D79-v'
S = R.parent/'20261225-burn-D79'
D32 = R.parent/'20261224-wave4-D32'
D26 = R.parent/'20261224-wave4-D26'
log = (S/'output.txt').read_text()
sys.path.insert(0,str(R.parent.parent/'tools'))
from common import load, WDIR
import torch as t
t.set_grad_enabled(False)
t.set_default_dtype(t.float64)
start=time.monotonic()
def emit(*x):
    print(*x,flush=True)
    with (R/'output.txt').open('a', encoding='utf8') as f: print(*x,file=f)
def tick(*x): print('elapsed %.1fs'%(time.monotonic()-start),*x,flush=True)
def sha(x): return hashlib.sha256(Path(x).read_bytes()).hexdigest()
def weight(point):
    val=sha(Path(WDIR)/'model.safetensors')
    emit('weight',point,val)
    assert val=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90' and log.count(val)==2

def init():
    global m,W,A,B,E,L,v,who,what,unk,other,dirs
    emit('D79-v independent model replay. D79 target source digests:')
    for f in sorted(S.iterdir()):
        emit(f.name,sha(f))
        if f.name in ['analyze.py','PREREG.md','main-events.tsv.gz','warm-events.tsv.gz','poem.txt']: assert sha(f) in log
    assert sha(S/'PREREG.md')=='b33380d91ff873eaa113956f5ec87ecdcae88f58dc60f682acac256ee3cd4d75'
    assert sha(S/'output.txt')=='5d0e9b147545cbaca6c653c02b4c8135eeb8b95274f64f67525a02d3666eef87'
    for fn in ['PREREG.md','analyze.py','output.txt','main-events.tsv.gz','warm-events.tsv.gz','brief.md','verify.txt']:
        emit('D79 mtime',fn,time.strftime('%Y-%m-%d %H:%M:%S %z',time.localtime((S/fn).stat().st_mtime)))
    assert (S/'PREREG.md').stat().st_mtime < (S/'analyze.py').stat().st_mtime < (S/'output.txt').stat().st_mtime
    emit('verifier prereg',sha('PREREG.md'),'script',sha(__file__))
    weight('before')
    try: m=load(threads=1)
    except Exception as e:
        emit('blocked: model load',repr(e)); raise
    emit('cpu',m.embed.device,'threads',t.get_num_threads(),'nice',os.nice(0),t.__version__,m.embed.dtype)
    assert m.embed.device.type=='cpu' and t.get_num_threads()==1 and os.nice(0)==15
    W=m.W
    who,what,unk,other=map(m.id.__getitem__,'聽見＊夢')
    E=W['input.word'].T+W['descriptors'].T@W['input.meaning'].T
    L=W['output.word']+W['output.meaning']@W['descriptors']
    v=E.shape[1]; assert v==128 and E.shape[0]==384 and unk==1
    A={}; B={}
    for n in ['pointer']+[f'layers.{i}.heads.{j}' for i in (0,1) for j in (0,1)]:
        Q=W[n+'.q'].chunk(2,dim=0); K=W[n+'.k'].chunk(2,dim=0)
        A[n]=tuple((q.T@k)/math.sqrt(v) for q,k in zip(Q,K))
        if n!='pointer': B[n]=W[n+'.v'].T@W[n+'.o'].T
    col=W['layers.0.second']
    dirs=(col/col.norm(dim=0)*col[:,25].norm()).T.contiguous()

def data(path,n,seed,temp):
    assert sha(path) in log
    with gzip.open(path,'rt') as f:
        if path.parent==D32: page=[s.rstrip('\n').replace('⏎','\n') for s in f]
        else: page=[json.loads(s) for s in f]
    assert len(page)==n and all(len(u)==81 and u[0]=='~' for u in page)
    tok=t.tensor([[m.id[c] for c in u] for u in page]); assert not (tok==unk).any()
    probes=[2,n//3, n*2//3,n-3]
    for i in probes: assert m.generate('~',80,temperature=temp,seed=seed+i)==page[i]
    emit('archive',path.name,sha(path),'length',len(page),'seeds',seed,'..',seed+n-1,'temperature',temp,'stock matches',len(probes),'new probes at offsets',probes)
    return tok

def norm(x): return x*t.rsqrt((x*x).sum(-1,keepdim=True)/v+1e-6)

def lag(scores): return t.nn.functional.pad(scores[...,:-1],(1,0))

def attend(x,i):
    s=norm(x); N=s.size(1); tr=s.transpose(1,2); total=0
    for j in (0,1):
        name=f'layers.{i}.heads.{j}'
        u,w=A[name]
        z=lag((s@u)@tr)+(s@w)@tr+W['position.'+str(j)][:N,:N]
        total=total+z.masked_fill_(t.ones(N,N,dtype=t.bool).triu(1),-t.inf).softmax(-1)@(s@B[name])
    return total

class Query:
    def __init__(self,ids,mask,temp):
        self.i,self.p=t.where(mask); self.ids=ids[self.i]; self.temp=temp
        N=ids.size(1)
        self.bias=W['bias'][self.p]
        self.copypos=W['position.2'][self.p,:N].masked_fill(t.arange(N)[None,:]>self.p[:,None],-t.inf)
    def rows(self,x): return x[self.i,self.p]
    def dist(self,z,now=None):
        # Only changes to the queried token's own state if now is given.
        h=norm(z[self.i]); b=t.arange(len(self.p))
        if now is not None: h[b,self.p]=norm(self.rows(now))
        q=h[b,self.p]; u,w=A['pointer']
        def dots(M): return t.bmm(h,(q@M).unsqueeze(2)).squeeze(2)
        copy=lag(dots(u))+dots(w)+self.copypos
        mass=(q@L+self.bias).exp_()
        mass.scatter_add_(1,self.ids,copy.exp_())
        mass[:,unk]=0
        mass.pow_(1/self.temp)
        return mass/mass.sum(-1,keepdim=True)
    def P(self,z,now=None): return self.dist(z,now)[:,what].clone()

class Branch:
    def __init__(self,inp,a,scale):
        ab=a.clone(); ab[:,:,25]*=scale
        self.incoming=inp+t.nn.functional.linear(ab,W['layers.0.second'])
        self.heads=attend(self.incoming,1)
        self.x=self.incoming+self.heads
        self.a=t.nn.functional.linear(norm(self.x),W['layers.1.first']).clamp(min=0)
        self.write=t.nn.functional.linear(self.a,W['layers.1.second'])
        self.z=self.x+self.write
    def transfer(self,other=None,k=(64,)):
        # Exchange post-ReLU coordinates before multiplying by second, not a
        # final-logit adjustment, and no swapping of skip / outside columns.
        a=self.a.clone()
        if other is None: a[:,:,k]=0
        elif isinstance(other,Branch): a[:,:,k]=other.a[:,:,k]
        else: a[:,:,64]=other
        return self.x+t.nn.functional.linear(a,W['layers.1.second'])

def setup(ids,cond,temp):
    qry=Query(ids,cond,temp)
    x=E[ids]; x=x+attend(x,0)
    a=t.nn.functional.linear(norm(x),W['layers.0.first']).clamp(min=0)
    return qry,x,a,Branch(x,a,1.),Branch(x,a,0.)

class StockTap(dict):
    def __init__(self,drop,patch=False): self.drop=drop; self.patch=patch
    def __setitem__(self,k,x):
        if k=='layers.0.mlp' and self.drop: x[...,25].zero_()
        if k=='layers.1.mlp' and self.patch is not False: x[...,64]=self.patch
        if k=='layers.1.mlp': super().__setitem__(k,x[...,64].clone())

def gate(ids,q,c,d):
    states=(c.z,d.z,c.transfer(),d.transfer(c),c.transfer(d),d.transfer())
    cases=[q.dist(z) for z in states]
    err=t.zeros(len(cases))
    for j,(i,p) in enumerate(zip(q.i.tolist(),q.p.tolist())):
        tail=ids[i:i+1,:p+1]
        C=StockTap(False); D=StockTap(True)
        runs=[m.forward(tail,C),m.forward(tail,D)]
        for drop,patch in ((False,0.),(True,C['layers.1.mlp']),(False,D['layers.1.mlp']),(True,0.)):
            runs.append(m.forward(tail,StockTap(drop,patch)))
        lp=t.cat(runs)[:,-1,:]; lp[:,1]=-t.inf
        err=t.maximum(err, ((lp/q.temp).softmax(-1)-t.stack([f[j] for f in cases])).abs().amax(1))
    emit('stock exact truncated prefixes',len(q.p),'from',len(ids),'D32 poems; full dist max errors C D off64 rescue knockout double',err.tolist(),'tolerance 1e-9')
    assert err.max()<1e-9

def anchor(pages):
    ids=pages[:,:-1]; ids=ids[(ids==who).any(1)][:400]; vals=[]
    for j,sub in enumerate(ids.split(40)):
        q,x,a,c,d=setup(sub,sub==who,.85)
        if j==0: gate(sub,q,c,d)
        vals.append(t.stack([q.P(c.z),q.P(d.z),q.P(c.transfer())],1))
    vals=t.cat(vals); pc,pd,pu=vals.mean(0).tolist(); text=f'{pc:.4f} {pc-pd:+.4f} {pc-pu:+.4f}'
    emit('D32 S4 first',len(ids),'eligible poems',len(vals),'positions; P, n25 and n64 drops',text)
    ref=(D32/'output.txt').read_text().split('S4 — who else?')[1].splitlines()
    emit('original D32 S4:',ref[0],ref[2])
    assert len(vals)==773 and text=='0.4076 +0.0445 +0.0523' and '773 steps' in ref[0] and '0.4076' in ref[0] and 'L1 n64 +0.0523, L0 n25 +0.0445' in ref[2]
    tick('anchor PASS')

def primary(q,a,c,d):
    C=q.P(c.z); D=q.P(d.z); cut=q.P(c.transfer()); r=q.P(d.transfer(c)); k=q.P(c.transfer(d))
    h=((C-k)+(r-D))*.5; a25=q.rows(a)[:,25].clone()
    ac=q.rows(c.a)[:,64].clone(); ad=q.rows(d.a)[:,64].clone()
    return dict(C=C,D=D,off64=cut,D_with_C64=r,C_with_D64=k,T=C-D,U=C-cut,R=r-D,K=C-k,H=h,bypass=C-D-h,
        a25=a25,a64C=ac,a64D=ad,a64diff=ac-ad,on25=a25>0,on64C=ac>0,on64D=ad>0,up64=ac-ad>1e-12,down64=ad-ac>1e-12,
        H_pos=h>1e-12,H_neg=h< -1e-12,H_abs=h.abs())

def extra(b,q,x,a,c,d,dst):
    pc,pd=b['C'],b['D']
    b['D_off64']=q.P(d.transfer()); b['U_dirty']=pd-b['D_off64']
    b['R_now']=q.P(d.z,d.transfer(c))-pd; b['K_now']=pc-q.P(c.z,c.transfer(d))
    b['H_now']=(b['R_now']+b['K_now'])/2; b['H_prev_keys']=b['H']-b['H_now']
    for name,cols in [('51',(51,)),('117',(117,)),('trio',(51,64,117))]:
        b['R_'+name]=q.P(d.transfer(c,cols))-pd
        b['K_'+name]=pc-q.P(c.transfer(d,cols))
        b['H_'+name]=(b['R_'+name]+b['K_'+name])/2
    mid=Branch(x,a,.5); pm=q.P(mid.z)
    b['T_half']=pc-pm; b['R_half']=q.P(mid.transfer(c))-pm; b['K_half']=pc-q.P(c.transfer(mid))
    b['H_half']=(b['R_half']+b['K_half'])/2
    # Independently use subsets, not permutations, for the Shapley values.
    F={frozenset():pd,frozenset(range(3)):pc}
    for h in product([d,c],repeat=3):
        S0=frozenset(i for i,x0 in enumerate(h) if x0 is c)
        if S0 not in F: F[S0]=q.P(h[0].incoming+h[1].heads+h[2].write)
    for i,label in enumerate(['residual','attention','MLP']):
        b['phi_'+label]=sum((F[s|{i}]-F[s])/(3*math.comb(2,len(s))) for s in F if i not in s)
    b['R_all']=F[frozenset([2])]-pd; b['K_all']=pc-F[frozenset([0,1])]; b['H_all']=(b['R_all']+b['K_all'])/2
    read=W['layers.1.first'][64]; pr=lambda y: norm(y)@read
    u=d.incoming+c.heads; w=c.incoming+d.heads
    b['K_direct_only']=pc-q.P(c.transfer(pr(u).relu()))
    b['K_heads_only']=pc-q.P(c.transfer(pr(w).relu()))
    for name,other_name in [('direct','heads'),('heads','direct')]:
        b['K_'+name+'_split']=(b['K']+b['K_'+name+'_only']-b['K_'+other_name+'_only'])/2
    y=q.rows(c.x); cut=q.rows(u)
    b['pre_direct']=pr(y)-pr(cut)
    b['pre_projection']=b['a25']*t.dot(read,W['layers.0.second'][:,25])/t.sqrt(y.square().mean(1)+1e-6)
    b['pre_RMS']=b['pre_direct']-b['pre_projection']; b['act_direct']=pr(y).relu()-pr(cut).relu()
    # Compute actual matched subtraction, not a quadratic-form approximation.
    for j in range(0,v,32):
        yy=y[:,None,:]-b['a25'][:,None,None]*dirs[None,j:j+32,:]
        dst[j:j+32]+=(b['a64C'][:,None]-pr(yy).relu()).sum(0)

def batches(ids,which,bs=24):
    # Length buckets depend only on where the final requested observation is.
    end=t.amax(which*t.arange(1,ids.size(1)+1),dim=1)
    sel=t.where(end>0)[0]; order=sel[end[sel].argsort(stable=True)]
    for j in order.split(bs):
        l=int(end[j[-1]])
        yield j,ids[j,:l],which[j,:l]

def full(pages,tag,seed,temp):
    ids=pages[:,:80]; mask=ids==who
    expected=t.where(mask); n=len(expected[0]); count=int(mask.any(1).sum())
    emit(tag,'poems',len(pages),'eligible poems',count,'聽',n,'聽見',int(((pages[:,1:]==what)&mask).sum()))
    rows=[]; dst=t.zeros(v); done=0; goal=1000
    for idx,small,submask in batches(ids,mask):
        q,x,a,c,d=setup(small,submask,temp); b=primary(q,a,c,d)
        pid=idx[q.i]; b.update(pid=pid,t=q.p,first=q.rows(submask.cumsum(1))==1,wrote=pages[pid,q.p+1]==what,seed=pid+seed)
        if tag=='main': extra(b,q,x,a,c,d,dst)
        rows.append(b); done+=len(idx)
        if done>=goal:
            tick(tag,done,'/',count); goal+=1000
    agg={k:t.cat([s[k] for s in rows]) for k in rows[0]}
    order=t.argsort(agg['pid']*80+agg['t']); agg={k:z[order] for k,z in agg.items()}
    assert t.equal(agg['pid'],expected[0]) and t.equal(agg['t'],expected[1])
    mu={k:float(z.double().mean()) for k,z in agg.items()}
    for k in ['C','D','off64','D_with_C64','C_with_D64','T','U','R','K','H','H_abs','a64C','a64D','on64C','on64D']:
        emit(tag,k,f'{mu[k]:.6f}',f'{mu[k]:.12f}',(f'{100*mu[k]/mu["T"]:+.3f} percent of T' if k in ('R','K','H') else ''))
    if tag=='main':
        emit('double ablation scale control',f'{mu["U_dirty"]:.6f}',f'{10*mu["U_dirty"]/mu["T"]:.3f} times material bar')
        dst/=n; emit('matched sender n25 ranks signed',int((dst>dst[25]).sum())+1,'absolute',int((dst.abs()>abs(dst[25])).sum())+1,'of',v)
        t.save(dst,'directions.pt')
    # Independent numbers are locked before comparison to source events.
    t.save(agg,tag+'-redo.pt')
    with gzip.open(S/(tag+'-events.tsv.gz'),'rt') as f:
        records=csv.reader(f,delimiter='\t'); cols=next(records); assert set(cols)==set(agg)
        def parse(row): return [float(num) if num not in ('True','False') else float(num=='True') for num in row]
        source=t.tensor([parse(r) for r in records])
    allerr=(t.stack([agg[k].double() for k in cols],dim=1)-source).abs().amax(0)
    emit(tag,'source event rows',len(source),'columns',len(cols),'max error',float(allerr.max()),'worst column',cols[int(allerr.argmax())])
    emit(tag,'comparison exceptions >1e-9',[(k,float(e)) for k,e in zip(cols,allerr) if e>1e-9]); assert allerr.max()<1e-9
    tick(tag,'all events PASS')

def sweep(pages):
    ids=pages[:,:80]; ids=ids[(ids==who).any(1)][:400]; sums=t.zeros(v,2); n=0; tot=0
    for idx,small,submask in batches(ids,ids==who,32):
        q,x,a,c,d=setup(small,submask,.85)
        pc,pd=q.P(c.z),q.P(d.z); n+=len(pc);tot+=(pc-pd).sum()
        for k in range(v):
            sums[k,0]+=(q.P(d.transfer(c,(k,)))-pd).sum()
            sums[k,1]+=(pc-q.P(c.transfer(d,(k,)))).sum()
    h=sums.mean(1); emit('receiver sweep',len(ids),'poems',n,'steps; both above 10% of T:',int((sums.min(1).values>tot*.1).sum()))
    found=set(); direct=t.load('directions.pt',weights_only=True)
    for row in log.splitlines():
        if not re.match(r'^n\d+\s+[+-]0\.\d+\s+[+-]0\.',row): continue
        bits=row.split(); i=int(bits[0][1:]); found.add(i)
        target=[f'{u/n:+.8f}' for u in [sums[i,0],sums[i,1],h[i]]]+[f'{1+int((z>z[i]).sum())}/128' for z in [h,h.abs()]]+[f'{100*h[i]/tot:+.3f}','|',f'n{i}',f'{direct[i]:+.8f}']
        assert target==bits[1:],(i,target,bits)
        if i in [51,64,97,101,117]: emit('receiver',bits[0],*target)
    assert len(found)==128; emit('all receiver rows incl matched sender column reproduced',len(found))
    tick('sweep PASS')

def contexts(pages):
    ids=pages[:2000,:80]
    for ch,i in [('聽',who),('夢',other)]:
        vals=[]
        for idx,small,mask in batches(ids,ids==i):
            q,x,a,c,d=setup(small,mask,.85); b=primary(q,a,c,d)
            vals.append(t.stack([b[k] for k in ('C','T','U','R','K','H','a25','a64diff')],1))
        out=t.cat(vals); row=out.mean(0).tolist()
        txt=f'{ch}: n={len(out)} P(見)={row[0]:.9f} '+ ' '.join(f'{k}={u:+.9f}' for k,u in zip('TURKH',row[1:6]))+f' H/P={100*row[5]/row[0]:+.4f}% mean n25={row[6]:.6f} n64 difference={row[7]:+.6f}'
        emit('first 2000 exploratory reproduced',txt); assert txt in log

def main():
    init()
    if 'resume' not in sys.argv:
        anchor(data(D32/'poems-intact.txt.gz',16000,32000001,.85))
    main=data(D26/'corpus.jsonl.gz',20000,26000001,.85)
    if 'resume' not in sys.argv:
        full(main,'main',26000001,.85)
        full(data(D26/'corpus-t1.jsonl.gz',10000,26100001,1.),'warm',26100001,1.)
    contexts(main); sweep(main)
    stock=m.generate('~',80,temperature=.85,seed=20261225)+'\n'; assert stock==(S/'poem.txt').read_text()
    (R/'poem.txt').write_text(stock); emit('ritual 20261225 reproduced',sha('poem.txt'))
    weight('after'); tick('replay complete'); emit('REPLAY COMPLETE')
if __name__=='__main__': main()
