"""D72-v independent implementation. All t branches share stock strictly-lower triangle.
No analysis routine is imported from D72. Source of equations: stock daughter.py.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import math, json, gzip, hashlib, time, itertools
import torch as t
from torch.nn import functional as F
from types import SimpleNamespace as Bag
from collections import defaultdict
RUN=Path.cwd(); REF=RUN.parent/'20261225-burn-D72'; ARCH=RUN.parent/'20261224-wave5-D42'
sys.path.insert(0,str(RUN.parents[1]))
from tools.common import load, WDIR
STOCK=Path(WDIR)/'model.safetensors'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def checkweights():
    a=sha(STOCK); assert a=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'; return a
start=time.monotonic()
def log(*a):
    print(*a,flush=True)
    with open('output.txt','a',encoding='utf8') as f:print(*a,file=f)
log('D72-v',RUN.name,'verifier prereg',sha(RUN/'PREREG.md'),'stock start',checkweights())
t.set_grad_enabled(False); t.set_default_dtype(t.float64)
m=load(threads=1); W=m.W
V,D=m.embed.shape; H=D//2; scale=math.sqrt(D)
assert t.get_num_threads()==1 and m.embed.device.type=='cpu' and D==128 and H==64 and V==384
unk,dot,tilde,lf,i,you,de,yi,yin,ai=m.encode('＊。~\n我你的ㄧ音愛'.replace('ㄧ','一'))
words=t.tensor([c not in '＊。~，？！\n ' for c in m.vocab]); assert words.sum()==376
allowed=words.clone(); allowed[m.encode('我你妳君吾汝她他')]=False
log('cpu threads',t.get_num_threads(),'layers=2 width=128 half=64 vocab=384 words=376', 'D34 D44 D30 D42 L0H0 L0H1 MLP0 MLP1')

def tm():return f'{time.monotonic()-start:.2f}s'
def archive(which,n):
    file=ARCH/('poems-'+('fresh-' if which=='B' else '')+'on.jsonl.gz'); base=4200001 if which=='A' else 4210001
    with gzip.open(file,'rt') as f: pages=[json.loads(l) for l in itertools.islice(f,n)]
    assert len(pages)==n and all(x[0]=='~' and len(x)==81 and set(x)<=set(m.vocab) for x in pages)
    for k in sorted({0,n//2,2047,n-1}): assert m.generate('~',80,temperature=0.85,seed=k+base)==pages[k],k
    log('D42',which,sha(file),base,'to',base+n-1,'checked sampled stock including endpoints and main endpoint; 80 draws ~ 0.85, t=0..79')
    return t.tensor([m.encode(p[:80]) for p in pages])
def meanwrite(x):return t.bincount(x[words[x]],minlength=V).double() @ Z[0]/words[x].sum()
def denom(x):return (x.square().sum(-1,keepdim=True)/D+1e-6).sqrt()
def norm(x):return x/denom(x)
def mul(x,n):return F.linear(x,W[n])
def hd(l,j):return f'layers.{l}.heads.{j}'
def fc(x,l):return mul(mul(norm(x),f'layers.{l}.first').clamp(min=0),f'layers.{l}.second')
def shift(x):return F.pad(x[:,:-1],(0,0,1,0))
def position(j,T):return W['position.'+str(j)][:T,:T].masked_fill(t.ones(T,T,dtype=t.bool).triu(1),-t.inf)
E=norm(m.embed)
A=[];C=[];Z=[]
for j in range(2):
    p=hd(0,j); q,k=(mul(E,p+'.'+s) for s in ('q','k'))
    A.append(q[:,:H] @ k[:,:H].T/scale); C.append(q[:,H:] @ k[:,H:].T/scale)
    Z.append(E @ (W[p+'.o'] @ W[p+'.v']).T)
L=Z[0] @ m.unembed.T

def first(x):
    T=x.size(1); I=t.arange(T); B=t.arange(len(x))[:,None]
    prev=x.roll(1,dims=1); prev[:,0]=tilde
    open_at=((x==tilde)*I).cummax(-1).values
    age=I-open_at-1
    young=(x==dot)&(age>=1)&(age<=5)
    exact=young&(open_at>0)&(x[B,open_at-1]==dot)
    r=Bag(x=x,I=I,B=B,prev=prev,op=open_at,age=age,young=young,exact=exact,s=[],a=[],write=[],ss=[],pp=[],qa=[],qb=[])
    for j in range(2):
        aa=A[j][x[:,:,None],prev[:,None,:]];aa[:,:,0]=0
        bb=C[j][x[:,:,None],x[:,None,:]]
        score=position(j,T)+aa+bb; att=score.softmax(-1)
        r.s.append(score);r.a.append(att);r.qa.append(aa);r.qb.append(bb)
        r.write.append(att @ Z[j][x]);r.ss.append(att.diagonal(dim1=1,dim2=2)[:,:,None]*Z[j][x]);r.pp.append(F.pad(att.diagonal(-1,1,2),(1,0))[:,:,None]*Z[j][prev])
    r.x0=m.embed[x]+r.write[0]+r.write[1];r.open_mass=r.a[0][B,I,open_at]
    return r

def higher(z,p,j,hist=None):
    # All rows can change at once (hist=None) or each can be its own local world.
    T=z.size(1); query=mul(z,p+'.q'); ref=z if hist is None else hist
    key=mul(ref,p+'.k');ks=t.cat([shift(key[:,:,:H]),key[:,:,H:]],dim=-1)
    scores=(query@ks.transpose(-2,-1))/scale+position(j,T)
    if hist is not None:
        # Modified x_t contributes to k_t only via unshifted half. k_{t+1} is invisible.
        diag=(query[:,:,:H]*ks[:,:,:H]).sum(-1)+(query[:,:,H:]*F.linear(z,W[p+'.k'][H:])).sum(-1)
        scores.diagonal(0,1,2).copy_(diag/scale+position(j,T).diagonal())
    if p=='pointer':return scores
    att=scores.softmax(-1)
    # Attend over states, then apply linear V,O; replace diagonal source in local mode.
    mix=att @ ref
    if hist is not None:mix+=att.diagonal(0,1,2)[:,:,None]*(z-ref)
    return mul(mul(mix,p+'.v'),p+'.o')

def read(x,x0,past=None):
    ml0=fc(x0,0); y=x0+ml0; mid=norm(y)
    u,v=[higher(mid,hd(1,j),j,None if past is None else past.mid) for j in range(2)]
    w=y+u+v; ml1=fc(w,1); out=w+ml1; end=norm(out)
    logits=F.linear(end,m.unembed,W['bias'][0]); assert W['bias'][:x.size(1)].eq(W['bias'][0]).all()
    ptr=higher(end,'pointer',2,None if past is None else past.end)
    # Joint normalizer via separate vocabulary and copy partition sums.
    floor=logits.softmax(-1); gate=(ptr.logsumexp(-1,True)-logits.logsumexp(-1,True)).sigmoid()
    final=(floor*(1-gate)).scatter_add_(2,x[:,None,:].expand_as(ptr),gate*ptr.softmax(-1))
    return Bag(mid=mid,end=end,raw=out,parts=(x0,ml0,u,v,ml1),logit=logits,f=floor,p=final,w=floor/floor[:,:,words].sum(2,True))

def direct(x,edit='',row=-1):
    # Full sequence, one row changed, no causal cache. Independent stock projections.
    x0=m.embed[x]; h=norm(x0)
    for j in range(2):
        p=hd(0,j); a=m._scores(h,p,j).softmax(-1)
        if j==0 and edit=='prev': a[:,row,row-1]=0
        if j==0 and edit=='self': a[:,row,row]=0
        x0=x0+mul(a @ mul(h,p+'.v'),p+'.o')
    y=x0+fc(x0,0); h=norm(y)
    for j in range(2):
        p=hd(1,j);y=y+mul(m._scores(h,p,j).softmax(-1)@mul(h,p+'.v'),p+'.o')
    end=norm(y+fc(y,1)); T=x.size(1); logits=end@m.unembed.T+W['bias'][:T]
    both=t.cat([logits,m._scores(end,'pointer',2)],dim=2).softmax(-1)
    return both[:,:,:V].scatter_add(2,x[:,None,:].expand(-1,T,-1),both[:,:,V:])

def gate(x):
    r=first(x); stock=read(x,r.x0); cache={}; p=m.forward(x,cache).exp()
    errs={'stock':(p-stock.p).abs().max().item(),'noop':(p-read(x,r.x0,stock).p).abs().max().item()}
    for a in range(2):errs['attn'+str(a)]=(cache[hd(0,a)]-r.a[a]).abs().max().item()
    for kind,vec in [('prev',r.pp[0]),('self',r.ss[0])]:
        z=read(x,r.x0-vec,stock); worst=0
        for pos in (1,9,24,50,79):
            slow=direct(x,kind,pos); worst=max(worst,(slow[:,pos]-z.p[:,pos]).abs().max().item(),(slow[:,:pos]-p[:,:pos]).abs().max().item())
        errs['local '+kind]=worst
    log('independent forward/local replay errors vs stock or explicit row, positions 1 9 24 50 79:',errs)
    assert max(errs.values())<1e-9

def op_edit(r,mode):
    mask=r.x==dot; b,k=mask.nonzero(as_tuple=True); o=r.op[mask]; s=r.s[0].clone()
    if mode=='cut':s[b,k,o]=-t.inf
    elif mode=='eraseA':s[b,k,o]-=r.qa[0][b,k,o]
    elif mode=='eraseB':s[b,k,o]-=r.qb[0][b,k,o]
    else:raise ValueError(mode)
    att=s.softmax(-1)
    return m.embed[r.x]+r.write[1]+att @ Z[0][r.x],att[r.B,r.I,r.op]

def anchor():
    pp=json.loads((REF/'anchor_pages.json').read_text()); assert len(pp)==200
    for k in (0,41,100,199): assert pp[k]==m.generate('~',80,temperature=0.85,seed=k+1)
    x=t.tensor([m.encode(s[:80]) for s in pp]);gate(x[:8]);allp=[];att=[]
    for a in x.split(16):
        r=first(a); z=read(a,r.x0); off=read(a,m.embed[a]+r.write[1]);cut=read(a,op_edit(r,'cut')[0]);
        allp.append(t.stack([zz.p[:,:,tilde][a==dot] for zz in (z,off,cut)],dim=1));att.append(r.open_mass[r.exact])
    p=t.cat(allp); w=t.cat(att); P=p.mean(0)*100; vals=t.stack((w.mean()*100,P[1]-P[0],P[2]-P[0]))
    log('D44 1..200 n',len(p),'P(~)',f'{P[0]:.2f}%','young later after 。~ n',len(w),f'attention {vals[0]:.2f}% global +{vals[1]:.2f} pp cut +{vals[2]:.2f} pp')
    assert len(p)==2846 and len(w)==558 and (vals-t.tensor([70.35,8.04,4.18])).abs().max()<0.02

def tw(x,y):return ((x.w-y.w).abs()*words).sum(2)*.5
def at(a,targets):return a.gather(-1,targets.unsqueeze(-1)).squeeze(-1)
def fmt(v):return ' '.join(f'{float(a):+.6f}' for a in v)
def outvec(start,stop,sel,word1,word2):
    u=m.unembed[word1]-m.unembed[word2]; s=denom(start.raw)[sel]; total=((stop.end-start.end)[sel]@u)
    partial=t.stack([((b-a)[sel]/s)@u for a,b in zip(start.parts,stop.parts)],dim=1)
    rem=((stop.raw[sel]*(1/denom(stop.raw)[sel]-1/s))@u)
    assert (partial.sum(1)+rem-total).abs().max()<1e-9
    return t.cat([partial,rem[:,None],total[:,None]],dim=1)
if __name__=='__main__':
    anchor();log('D72-v engine gates OK',tm(),'stock end',checkweights())
