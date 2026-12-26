"""Quantize again from the original file and independently generate and score D86.
Run via campaign dpy from D86-v. No reads from the other worker's Python code.
"""
import sys, os
sys.dont_write_bytecode=True
from pathlib import Path
os.environ['TMPDIR']=os.environ['XDG_CACHE_HOME']=str(Path.cwd())
from receipts import here, source, wt, approved, names, seed0, N, M, L, sha, loadstats, refline, fmt
import time, math, hashlib, json, re, array
from datetime import datetime
import torch as t
from safetensors.torch import load_file
sys.path.insert(0,str(here.parent.parent/'tools'))
import common
from daughter import Daughter
started=time.monotonic()
config=json.loads(wt.with_name('config.json').read_text())
V=len(config['vocab']); TEMP=0.85; batch=128
assert V==384 and L==80

def report(*words): print(*words,file=log,flush=True)
def stage(*words):
    msg=' '.join(map(str,words)); s=f'{datetime.now().astimezone().isoformat()} {time.monotonic()-started:.2f}s {msg}'
    print(s,flush=True); report(s)

def make(raw,arm):
    # Row-preserving last-axis reshape. Count one *actual* stored bias row, broadcast after decoding.
    result={}; data=scales=lost=inf=nonzero=0
    for k,val in raw.items():
        x=val[:1] if k=='bias' else val
        pos=k.startswith('position.')
        if pos:
            j=t.arange(x.shape[0]); future=j[:,None]<j[None,:]
            if arm.endswith('m'): x=x.masked_fill(future,0.)
        if arm.startswith('F') or (arm.startswith('H') and k=='bias'):
            stored=x.to(t.float16 if arm=='F16' else t.float32,copy=True)
            data+=stored.nbytes; decoded=stored.float()
        else:
            limit=7 if arm=='T4' else 127
            tiled=x.unflatten(-1,(-1,32)) if arm[0] in 'HG' else x.flatten()
            absmax=tiled.abs().max(dim=-1,keepdim=True).values
            factor=t.where(absmax>0,absmax/limit,1.)
            code=t.round(tiled/factor).to(t.int8)
            assert int(code.max())<=limit and int(code.min())>=-limit and factor.dtype==t.float32
            scales+=factor.nbytes; data+=code.nbytes//(2 if limit==7 else 1)
            decoded=(factor*code).reshape_as(x)
            assert (((decoded-x).view_as(tiled).abs()/factor)<=0.50001).all()
        if pos:
            live_nonzero=(~future)&(val!=0)
            nonzero+=int(live_nonzero.sum()); lost+=int(((decoded==0)&live_nonzero).sum())
            if arm=='F16':
                assert t.equal(t.isneginf(decoded),future); inf+=int(future.sum())
        if not pos or arm!='F16': assert t.isfinite(decoded).all()
        result[k]=decoded.expand_as(val).contiguous()
    size=data+scales; pack=refline('PACK '+arm); mask=refline('MASK '+arm)
    assert f'dedup_bytes={size} ' in pack and f'future_negative_infinities={inf} ' in mask and f'zero={lost}/{nonzero} ' in mask
    report('PAYLOAD',arm,'dedup_bytes',size,'incl scale bytes',scales,'erased',f'{lost}/{nonzero}','future_negative_infinities',inf)
    return Daughter(result,config,t.float32),size

def build():
    assert sha(wt)==approved
    report('WEIGHT START',sha(wt),'reviewer PREREG',sha(here/'PREREG.md'))
    try: s=common.load(threads=1)
    except Exception as e:
        report('blocked:',repr(e)); raise
    assert t.get_num_threads()==1 and s.embed.device.type=='cpu' and s.embed.dtype==t.float64
    report('torch',t.__version__,'threads',t.get_num_threads(),'nice',os.nice(0),'stock',s.embed.dtype)
    raw=load_file(str(wt),device='cpu')
    assert all(a.dtype==t.float32 and t.equal(a.double(),s.W[k]) for k,a in raw.items())
    assert t.equal(raw['bias'][0].expand_as(raw['bias']),raw['bias'])
    report('on disk float32 tensors',len(raw),'scalars',sum(v.numel() for v in raw.values()),'bias rows identical',tuple(raw['bias'].shape))
    clear={}; largest=0
    for k,v in raw.items():
        if k.startswith('position.'):
            upper=t.triu_indices(*v.shape,1); sent=v[upper[0],upper[1]]
            assert (sent==-100000).all()
            clear[k]=v.clone(); clear[k][upper[0],upper[1]]=0.
            largest=max(largest,float(clear[k].abs().max()))
            step=float(v.abs().max()/127)
            report(k,'sentinel',int(sent[0]),'count',len(sent),'scale',f'{step:.9g}','max usable',f'{clear[k].abs().max():.9g}')
        else: clear[k]=v
    assert f'max_abs_live={largest:.9g} T8_scale={step:.9g}' in refline('GATE PASS position.0 future')
    ids=t.arange(V).reshape(-1,config['config']['period'])
    test=Daughter(clear,config,t.float64)
    diff=float((s.forward(ids)-test.forward(ids)).abs().max()); assert diff==0
    report('MASK only',len(ids),'full',ids.size(1), 'step windows; max |delta lp|',f'{diff:g}')
    models={'stock':s}; sizes={}
    for a in names[1:]: models[a],sizes[a]=make(raw,a)
    for a in ['T8','G8','H8']:
        assert sizes[a]==sizes[a+'m']
        assert all(t.equal(v,models[a+'m'].W[k])== (not k.startswith('position.')) for k,v in models[a].W.items())
    report('exact bias H8m extra bytes',sizes['H8m']-sizes['G8m'])
    assert min((sizes[a],a) for a in ('F32','F16','G8m','H8m'))[1]=='G8m'
    return models

def prob(lp):
    # Use native sampler arithmetic, rescale for a normalized double scoring law afterwards.
    lp=lp.clone(); lp[...,1]=-t.inf
    return t.softmax(lp/TEMP,dim=-1).double()

def normalize(x): return x / t.sqrt(t.mean(t.square(x),-1,keepdim=True)+1e-6)

class Writer:
    """A separate implementation: precompute layer-zero q/k/v for the vocabulary,
    fuse second-layer six projections plus the final logit/pointer projection,
    write shifted half-keys *ahead*, and sample in log odds using Gumbels.
    """
    def __init__(self,model):
        self.m=model; w=model.W
        self.w=w; self.dt=model.embed.dtype
        assert model.c['width']==128
        self.proj=[]
        for layer in [0,1]:
            self.proj.append(t.cat([w[f'layers.{layer}.heads.{h}.{p}'] for h in (0,1) for p in 'qkv']).T)
        self.lookup=normalize(model.embed) @ self.proj[0]
        self.read=t.cat([model.unembed,w['pointer.q'],w['pointer.k']]).T
    def write(self,gumbel,check=False):
        size=len(gumbel); w=self.w
        x=t.zeros((size,L+1),dtype=t.long)
        keys=t.zeros((5,size,L+1,128),dtype=self.dt)
        vals=t.empty((4,size,L,128),dtype=self.dt)
        direct=[]
        def score(idx,table,q,k):
            keys[idx,:,j+1,:64]=k[:,:64]
            keys[idx,:,j,64:]=k[:,64:]
            dot=t.bmm(q[:,None,:],keys[idx,:,:end].transpose(1,2))[:,0,:]
            return dot/math.sqrt(128.) + w['position.'+str(table)][j,:end]
        for j in range(L):
            end=j+1; tok=x[:,j]; state=self.m.embed[tok]
            for layer in (0,1):
                projected=self.lookup[tok] if not layer else normalize(state) @ self.proj[1]
                parts=projected.chunk(6,-1); residue=[]
                for h in (0,1):
                    q,k,v=parts[3*h:3*h+3]; idx=layer*2+h
                    vals[idx,:,j]=v
                    att=score(idx,h,q,k).softmax(-1)
                    value=t.bmm(att[:,None],vals[idx,:,:end]).squeeze(1)
                    residue.append(t.nn.functional.linear(value,w[f'layers.{layer}.heads.{h}.o']))
                state=state+(residue[0]+residue[1])
                ff=t.nn.functional.linear(normalize(state),w[f'layers.{layer}.first']).relu_()
                state=state+t.nn.functional.linear(ff,w[f'layers.{layer}.second'])
            voc,q,k=t.split(normalize(state)@self.read,[V,128,128],dim=-1)
            mass=t.cat([voc+w['bias'][j],score(4,2,q,k)],-1).softmax(-1)
            raw,copy=mass.split([V,end],-1)
            lp=t.scatter_add(raw,1,x[:,:end],copy).log_()
            if check: direct.append(lp)
            x[:,end]=(prob(lp).log_()+gumbel[:,j]).argmax(-1)
        if check:
            true=self.m.forward(x[:,:L]); errors=(t.stack(direct,1)-true).abs()
            disagree=int(((prob(true).log_()+gumbel).argmax(-1)!=x[:,1:]).sum())
            report('direct vs own KV: first',len(x),'poems',errors.size(0)*errors.size(1),'steps; max logP error',float(errors.max()),'choice differences',disagree)
            assert float(errors.max())<(1e-10 if self.dt==fmt else 1e-4) and not disagree
        assert x[:,0].eq(0).all() and not x.eq(1).any()
        return x

def noise(offset,size):
    # One stream per preregistered seed. -log(Exponential) is Gumbel.
    z=t.empty((size,L,V),dtype=fmt)
    for i in range(size): z[i].flatten().exponential_(generator=t.Generator().manual_seed(seed0+offset+i))
    return z.log_().neg_()

def page_check(stock,arm,model,text,offset,B):
    bad=[]
    for i,(ref,x) in enumerate(zip(stock.tolist(),text.tolist())):
        out=model.decode(x[1:]); assert len(out)==L
        same=next((j for j,(p,q) in enumerate(zip(ref[1:],x[1:])) if p!=q),L)
        counts=[len(set(zip(out,out[1:]))),out.count('愛你'),out.count('~'),out.count('。~'),out[:-1].count('。'),same]
        if counts!=B[arm][offset+i]: bad.append((seed0+offset+i,counts,B[arm][offset+i]))
        if arm=='stock' and offset+i in range(0,64,8):
            assert model.generate('~',80,temperature=.85,seed=seed0+offset+i)=='~'+out
    if bad: report('DIFFERENCE in free records',arm,bad[:5])
    return len(bad)

def distribution(model,pages):
    cache={}; q=prob(model.forward(pages,cache))
    q/=q.sum(-1,keepdim=True)
    assert q.isfinite().all() and q[...,1].eq(0).all() and t.count_nonzero(q)==q.size(0)*q.size(1)*(V-1)
    return q,cache['copy'].double().sum(-1)

def klstock(p,q):
    # Independent plain KL on the common support (not generalized KL); double precision.
    # For the F32 check also bound the absolute cancellation error per poem.
    ratio=p/q; ratio[...,1]=1
    return (p*ratio.log_()).sum((-2,-1))

def stress(models):
    x=t.zeros((V,2),dtype=t.long); x[:,1]=t.arange(V)
    p=distribution(models['stock'],x)[0][:,-1]
    for arm in names[1:]:
        q=distribution(models[arm],x)[0][:,-1]
        count=int((q.argmax(1)!=p.argmax(1)).sum()); tv=(q-p).abs().sum(1).mean()/2
        s=f'{count}/{V}'; orig=refline('ALPHABET '+arm)
        assert 'top_flips='+s in orig and f'mean_TV={tv:.10g}' in orig
        report('ALPHABET',arm,'top flips',s,'mean TV',f'{tv:.10g}')

def diagnostics(models,pages):
    # Exactly the restoration experiments cited in the brief.
    def restore(arm,prefix):
        return Daughter({k:(models['F32'].W[k] if k.split('.')[0]==prefix else v) for k,v in models[arm].W.items()},config,t.float32)
    refs=[(b,distribution(models['stock'],b)[0]) for b in pages[:256,:L].split(64)]
    def score(model): return float(t.cat([klstock(p,distribution(model,b)[0]) for b,p in refs]).mean())
    for arm,families in [('T8',['position']),('T8m',['descriptors','bias'])]:
        full=score(models[arm]); report('RESTORE',arm,'none n=256 KL',f'{full:.10g}')
        for f in families:
            alt=score(restore(arm,f)); drop=f'{(1-alt/full):+.4%}'
            report('RESTORE',arm,f,'KL',f'{alt:.10g}','reduction',drop)
            assert 'KL_reduction='+drop in refline('RESTORE '+arm+' '+f)

class Fixed:
    def __init__(self,A,B):
        self.A=A; self.B=B; self.metrics={a:[] for a in names[1:]}; self.bad={a:0 for a in names[1:]}
        self.cp={a:[] for a in names}; self.tv={a:[] for a in names[1:]}
        self.agree={a:[] for a in names[1:]}
    def measure(self,models,x,gumbel,start):
        # D86 batch size for the stock.forward API, and conventional double KL.
        for ofs in range(0,len(x),64):
            ids=x[ofs:ofs+64,:L]; first=start+ofs; last=first+len(ids)
            gum=gumbel[ofs:ofs+64]; written=x[ofs:ofs+64,1:]
            p,pc=distribution(models['stock'],ids)
            assert t.equal((p.log()+gum).argmax(-1),written)
            for k in names:
                q,qc=(p,pc) if k=='stock' else distribution(models[k],ids)
                end=ids==2; love=ids==5
                self.cp[k].append(t.stack([end.sum(),q[...,0][end].sum(),love.sum(),q[...,4][love].sum()]))
                if k=='stock': continue
                # On shared histories, first counterfactual disagreement identifies the exact common prefix even without a separate free continuation.
                match=(q.log()+gum).argmax(-1)==written
                lengths=t.where(match,t.arange(80).fill_(80),t.arange(80)).amin(1)
                expected=t.tensor([r[-1] for r in self.B[k][first:last]])
                self.bad[k]+=int((lengths!=expected).sum()); self.agree[k].append(lengths)
                tv=(q-p).abs().sum(-1)*.5; kl=klstock(p,q)
                flips=(p.argmax(-1)!=q.argmax(-1)).sum(1)
                observed=t.stack([tv.mean(1),kl,flips,(qc-pc).mean(1),(qc-pc).abs().mean(1)],1)
                self.tv[k].append(tv.flatten()); self.metrics[k].append(observed)
    def summary(self,final=False):
        for k,v in self.metrics.items():
            matrix=t.cat(v); n=len(matrix); err=(matrix-t.tensor(self.A[k][:n],dtype=fmt)).abs().amax(0)
            high=t.cat(self.tv[k]); eq=int((t.cat(self.agree[k])==L).sum())
            tv,kl=matrix[:,:2].mean(0)
            report('REPLICATE',k,'n',n,'TV',f'{tv:.7%}','KL',f'{kl:.12g}','exact',f'{eq}/{n}','prefix differences',self.bad[k], 'max errors TV,KL,flip count,copy shift,abs copy shift',*(f'{val:.3g}' for val in err))
            assert err[0]<1e-12 and err[1]<1e-10 and err[2]==0 and err[3:].max()<1e-12,(k,err)
            if final:
                assert n==M
                assert f'mean_TV_percent={tv:.7%}' in refline('LAW '+k)
                assert f'p99_TV={t.quantile(high,.99):.10g} max_TV={high.max():.10g}' in refline('TAIL '+k)
        if final:
            for k,v in self.cp.items():
                n1,p,n2,q=t.stack(v).sum(0)
                line=f'FIXED {k} end_steps={int(n1)} P(~|。)={p/n1:.9f} love_steps={int(n2)} P(你|愛)={q/n2:.9f}'
                assert refline('FIXED '+k)==line; report(line)
            stage('full A checked',M*L,'stock contexts per variant; prefix differences',sum(self.bad.values()))

def hashpage(x): return hashlib.sha256(array.array('H',x.reshape(-1).tolist()).tobytes()).hexdigest()

@t.inference_mode()
def run():
    stage('D86-v independent model run'); models=build(); stock=models['stock']
    assert [stock.id[x] for x in '~＊。我你愛']==list(range(6))
    A,B=loadstats(); stress(models)
    assert stock.generate('~',80,temperature=.85,seed=20261225)==(source/'poem.txt').read_text()
    report('ritual 20261225 matches',sha(source/'poem.txt'))
    writers={k:Writer(m) for k,m in models.items()}
    fixed=Fixed(A,B); pages={k:[] for k in names}; nbad={k:0 for k in names}
    def generate(k,off,g):
        if off==0: report('first batch',k)
        y=writers[k].write(g,check=off==0); pages[k].append(y)
        nbad[k]+=page_check(pages['stock'][off//batch],k,stock,y,off,B)
        return y
    stage('stock and paired free writing; same-page test')
    for off in range(0,M,batch):
        g=noise(off,batch); y=generate('stock',off,g)
        if off<256:
            for k in names[1:]: generate(k,off,g)
        fixed.measure(models,y,g,off)
        stage('through seed',seed0+off+batch-1,'A n',off+batch)
        if off+batch==256:
            report('first 256 free mismatches',nbad,'stock generate 8/8 OK'); fixed.summary()
            diagnostics(models,t.cat(pages['stock'])); stage('primary replication and restorations complete')
        if stop(): return
    fixed.summary(final=True)
    # Optional extension, in order of priority. Reuse stock pages and judge full digest, not just moments.
    for k in ['stock','G8m','T8','F16','F32','T8m','H8m','G8','H8','T4']:
        off0=sum(len(y) for y in pages[k]); stage('extending free writing',k,'from',off0)
        for off in range(off0,N,batch):
            generate(k,off,noise(off,batch))
            if stop(): return
        ys=t.cat(pages[k]); dig=hashpage(ys); ok=dig in refline('GATE PASS '+k+' no generated')
        replay=int((ys==t.cat(pages['stock'])).all(1).sum())
        stage('free',k,'record differences',nbad[k],'replay',f'{replay}/{N}','entire token hash match',ok,dig)
    stage('all runs done',nbad)

def stop():
    now=datetime.now().astimezone()
    if (now.hour,now.minute)>=(20,53):
        stage('wall guard, retaining completed portions'); return True
    return False

if __name__=='__main__':
    with open('replicate.txt','w',buffering=1) as log:
        try: run()
        finally:
            report('WEIGHT END',sha(wt)); assert sha(wt)==approved
            report('reviewer PREREG end',sha(here/'PREREG.md'))
