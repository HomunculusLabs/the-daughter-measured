"""D121. CPU writer and independent rectangular reader for current-site checks.
All interventions are to activations. No cache state from one sampled page to another.
"""
import sys
sys.dont_write_bytecode=True
import time, os, hashlib, math, json, gzip, datetime
from pathlib import Path
import torch as t
from torch.nn.functional import pad
from contextlib import redirect_stdout
ROOT=Path(__file__).resolve().parent
assert ROOT==Path.cwd()
sys.path.insert(0,str(ROOT.parents[1]/'tools'))
from common import load, WDIR
from daughter import rms_norm as norm
start=time.monotonic()
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
WEIGHT=Path(WDIR)/'model.safetensors'
PIN='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
LOCK='041e93c87f2e58a7568a2cd598c79e393528783eb3f4651ff767345eb11a1fcf'
def check():
    assert sha(WEIGHT)==PIN and sha('PREREG.md')==LOCK
    assert os.nice(0)>=15 and t.get_num_threads()==1

def stamp(*x):
    print(datetime.datetime.now().astimezone().isoformat(timespec='seconds'),f'{time.monotonic()-start:.1f}s',*x,flush=True)

def header(label):
    check(); stamp('D121',label,'20261227-burn-D121','sha256 before',sha(WEIGHT),'prereg',sha('PREREG.md'))
    print('torch',t.__version__,'device',m.embed.device,'dtype',m.embed.dtype,'threads',t.get_num_threads(),'nice',os.nice(0),'temperature',TEMP,'bare ~ then',T,'draws, mask ＊ id 1; L1H0')
    print('engine.py',sha('engine.py'))

def end():
    check(); stamp('PASS weight sha256 after',sha(WEIGHT),'prereg',sha('PREREG.md'))

def gate(lbl,x,eps=1.e-8):
    err=float(x.abs().max()) if t.is_tensor(x) else abs(float(x))
    print(f'GATE {lbl} max_error {err:.4g} tolerance {eps:g}',flush=True); assert err<eps,lbl

assert sha(WEIGHT)==PIN
t.set_num_threads(1); t.set_default_dtype(t.float64); t.set_grad_enabled(False)
m=load(threads=1); w=m.W; check()
H=['layers.%d.heads.%d'%(l,i) for l in range(2) for i in range(2)]
P='pointer'; D=128; V=384; T=80; TEMP=.85; R=math.sqrt(D); N=4096; FIRST=121000001; HOR=32
ARM=['none','C','R','S','E','EC','ER','all','Pre','Post']; NA=len(ARM)
OP,UNK,AI,NI,DOT=m.encode('~＊愛你。'); assert OP==0 and UNK==1 and min(AI,NI,DOT)>1
assert m.embed.shape==(V,D) and m.c['period']>=T+HOR

def mlp(x,l):
    return x+(norm(x)@w[f'layers.{l}.first'].T).relu()@w[f'layers.{l}.second'].T

def val(x,name,what): return x@w[name+'.'+what].T

def temper(lp):
    z=lp/TEMP; z[...,UNK]=-t.inf; return z.softmax(-1)

def law(v,s,ids):
    mass=t.cat((v,s),-1).softmax(-1)
    if ids.ndim==2 and v.ndim==3: ids=ids[:,None,:].expand_as(s)
    return temper((mass[...,:V].scatter_add(-1,ids,mass[...,V:])).log())

def event(x):
    return (x==DOT)&(x.roll(1,1)==NI)&(x.roll(2,1)==AI)&(t.arange(x.shape[1])>=3)

def seen(x):
    return (((x==NI)&(x.roll(1,1)==AI)).long().cumsum(1)>0)

def mask(S,after,a):
    # a=1 switches closing probability, a=2 other + future keys, a=4 all other steps
    cut=t.where(S,(a&2)!=0,(a&4)!=0)
    cut=t.where(a==8,~after,t.where(a==9,after,cut))
    swap=S&(a<8)&(((a&1)!=0)!=((a&2)!=0))
    return cut,swap

def raw_full(x):
    # rectangular implementation with original score function, return two final states
    z=m.embed[x]
    for l in range(2):
        h=norm(z); out=[]
        for i in range(2):
            head=H[2*l+i]
            out.append(val(m._scores(h,head,i).softmax(-1)@val(h,head,'v'),head,'o'))
        if l: no=norm(mlp(z+out[1],1))
        z=mlp(z+(out[0]+out[1]),l)
    return norm(z),no

def full_law(x,z):
    return law(z@m.unembed.T+w['bias'][:x.shape[1]],m._scores(z,P,2),x)

def hybrid_ref(x,a):
    # Recompute a complete rectangular forward under the masks; change only one
    # query at a time for the hybrid detector. Never use the outgoing-step cache.
    u,v=raw_full(x); cut,swap=mask(event(x),seen(x),a[:,None])
    z=t.where(cut[...,None],v,u); pr=full_law(x,z)
    q,j=t.where(swap)
    if len(q):
        zz=z[q].clone(); k=t.arange(len(q)); zz[k,j]=t.where(cut[q,j,None],u[q,j],v[q,j])
        alt=full_law(x[q],zz)[k,j,0]; g=pr[q,j,1:]; pr[q,j,1:]=g*((1-alt)/g.sum(1))[:,None]; pr[q,j,0]=alt
    return pr,len(q)

def noise(seeds,length):
    # Same torch RNG stream used by one categorical draw per stock step (D53).
    e=t.empty(len(seeds),length,V)
    for r,s in zip(e.unbind(),seeds): r.exponential_(generator=t.Generator().manual_seed(int(s)))
    return e

# Precompute value-output products without changing model weights. Optimise
# the first layer since its normalized inputs are a table of only V rows.
POS=t.stack([w['position.0'],w['position.1']]); PP=w['position.2']
QKV=[]
for l in range(2):
    b,c=H[2*l:2*l+2]
    QKV.append(t.cat([t.cat([w[j+'.q'].T,w[j+'.k'].T,w[j+'.v'].T@w[j+'.o'].T],1) for j in (b,c)],1))
Q0=norm(m.embed)@QKV[0]; QP=t.cat((w['pointer.q'].T,w['pointer.k'].T),1)
class Cache:
    def __init__(self,b,n):
        self.b=b; self.n=n
        self.K=[t.empty(2*b,n,D) for l in range(2)]; self.V=[t.empty(2*b,n,D) for l in range(2)]
        self.last=[t.zeros(2*b,64) for l in range(2)]
        self.ptr=t.empty(b,n,D); self.prev=t.zeros(b,64)
    def body(self,word,j):
        b=self.b; x=m.embed[word]
        for l in (0,1):
            proj=Q0[word] if l==0 else norm(x)@QKV[1]
            q,k,v=proj.view(2*b,3*D).split(D,1); K=self.K[l]; Z=self.V[l]
            K[:,j,:64]=self.last[l]; K[:,j,64:]=k[:,64:]; self.last[l]=k[:,:64]; Z[:,j]=v
            s=t.bmm(K[:,:j+1],q[:,:,None]).view(b,2,j+1)/R+POS[:,j,:j+1]
            y=t.bmm(s.softmax(2).view(2*b,1,j+1),Z[:,:j+1]).view(b,2,D)
            if not l: x=mlp(x+(y[:,0]+y[:,1]),0)
        return x,y[:,0],y[:,1]
    def read(self,z,x,j):
        q,k=(z@QP).chunk(2,1); self.ptr[:,j,:64]=self.prev; self.ptr[:,j,64:]=k[:,64:]; self.prev=k[:,:64]
        s=t.bmm(self.ptr[:,:j+1],q[:,:,None]).squeeze(2)/R+PP[j,:j+1]
        return law(z@m.unembed.T+w['bias'][j],s,x[:,:j+1])
    def opposite(self,z,x,j,ix):
        # The head switch can change only the current half of the last key,
        # and the current query. Do not write either change to the cache.
        K=self.ptr[ix,:j+1].clone(); q,k=(z@QP).chunk(2,1); K[:,j,64:]=k[:,64:]
        s=t.bmm(K,q[:,:,None]).squeeze(2)/R+PP[j,:j+1]
        return law(z@m.unembed.T+w['bias'][j],s,x[ix,:j+1])
    def stock(self,x,j):
        l,h,g=self.body(x[:,j],j)
        return self.read(norm(mlp(l+(h+g),1)),x,j)
    def free(self,x,j,cut,swap):
        l,h,g=self.body(x[:,j],j)
        z=norm(mlp(l+(h.masked_fill(cut[:,None],0)+g),1)); pr=self.read(z,x,j)
        ix=t.where(swap)[0]
        if ix.numel():
            z1=norm(mlp(l[ix]+(h[ix]*cut[ix,None]+g[ix]),1))
            pa=self.opposite(z1,x,j,ix)[:,0]
            s=pr[ix,1:]; pr[ix,1:]=s*((1-pa)/s.sum(1))[:,None]; pr[ix,0]=pa
        return pr

def batch(seeds,verify=False):
    b=len(seeds); na=NA; r=Cache(b*na,T); random=noise(seeds,T)
    x=t.zeros(b*na,T+1,dtype=t.long); after=t.zeros(len(x),dtype=t.bool)
    arms=t.arange(na).repeat(b); hist=[]
    for j in range(T):
        if j>1: after |= (x[:,j]==NI)&(x[:,j-1]==AI)
        flag=(x[:,j]==DOT)&(x[:,j-1]==NI)&(x[:,j-2]==AI) if j>=3 else t.zeros_like(after)
        off,swap=mask(flag,after,arms)
        pr=r.free(x,j,off,swap)
        if verify: hist.append(pr)
        x[:,j+1]=(pr.view(b,na,V)/random[:,j,None,:]).argmax(-1).flatten()
    if verify:
        ref,n=hybrid_ref(x[:,:T],arms)
        gate('masked cache vs full reader, all policies',t.stack(hist,1)-ref)
        gate('normalization',ref.sum(-1)-1)
        print('swaps checked',n,'of',x.size(0)*T,'queries'); assert n>0
        gate('none vs daughter.forward',ref[::na]-temper(m.forward(x[::na,:T])))
        cut=load(threads=1); cut.W[H[2]+'.o']=t.zeros_like(cut.W[H[2]+'.o'])
        gate('all vs separate in-memory head-off daughter.forward',ref[7::na]-temper(cut.forward(x[7::na,:T])))
        for a,model in [(0,m),(7,cut)]:
            for k in [0,1,b-1]:
                assert model.generate('~',T,TEMP,seeds[k])==m.decode(x[na*k+a].tolist())
            print('GATE stock generator replay',ARM[a],'3/3')
    return x.view(b,na,T+1)

def writer():
    header('B generation'); print('arm labels in order',ARM,'seeds',FIRST,FIRST+N-1,'per arm',N,flush=True)
    block=16
    with gzip.open('rollouts.jsonl.gz','wt',encoding='utf8') as f:
        for a in range(0,N,block):
            z=batch(range(FIRST+a,FIRST+a+block),verify=(a==0))
            assert not (z==1).any()
            for i,rows in enumerate(z.tolist()): f.write(json.dumps([FIRST+a+i]+[m.decode(r) for r in rows],ensure_ascii=False)+'\n')
            if a==0 or (a+block)%256==0: f.flush(); stamp('rollouts',a+block)
    print('rollouts.jsonl.gz',sha('rollouts.jsonl.gz'))
    ritual=m.generate('~',T,TEMP,20261227); Path('poem.txt').write_text(ritual+'\n')
    print('stock ritual 20261227',json.dumps(ritual,ensure_ascii=False)); end()

if __name__=='__main__':
    with open('writer.log','w',buffering=1) as f,redirect_stdout(f): writer()
