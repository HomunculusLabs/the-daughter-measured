"""D95-v. Run dpy replay.py. Read-only stock, no imports from the run being checked.
Capture teacher and normalized block inputs via the stock forward method. Rebuild L0
from its cached attention and MLP. Fit only disposable probes. Save only summaries
per token for a separate counting pass; do not serialize weights or probes.
"""
import sys
sys.dont_write_bytecode=True
import gzip, hashlib, json, math, time
from pathlib import Path
root=Path.cwd()
assert root==Path(__file__).resolve().parent and root.name=='20261225-burn-D95-v'
sys.path.insert(0,str(root.parent.parent))
from tools.common import load, WDIR
from daughter import Daughter
import torch as t
import torch.nn.functional as F
beg=time.monotonic()
logfile=open('output.txt','w',encoding='utf8')
def log(*s):
    print(*s,file=logfile,flush=True)
    print(f'[{time.monotonic()-beg:.1f}s]',*s,flush=True)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
orig=root.parent/'20261225-burn-D95'
corpus=root.parent/'20261224-wave6-D47/poems-fresh-on.jsonl.gz'
weights=Path(WDIR)/'model.safetensors'
ref='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
log('D95-v independent reproduction 2026-12-25; frozen source/inputs SHA256')
checks={p:sha(p) for p in [weights,weights.with_name('config.json'),weights.parents[2]/'daughter.py',root.parent.parent/'tools/common.py',corpus,*sorted(orig.iterdir()),root/'PREREG.md',root/'replay.py']}
for p,h in checks.items():log(p.parent.name,p.name,h)
assert checks[weights]==ref and checks[corpus]=='f2a98b47a67e70d4d0c144b542129c03ebcf1a2219a93033d587642eab060295'
assert checks[orig/'PREREG.md']=='1645410e85636a11422d0c41f3b8d5605e4e630df82747ec16781baf3ca72f2b'
m=load(threads=1)
t.set_grad_enabled(False)
W=m.W
versions=[w._version for w in W.values()]
assert not any(w.requires_grad or w.device.type!='cpu' or w.dtype!=t.float64 for w in W.values())
assert t.get_num_threads()==1 and m.id['＊']==1 and m.id['~']==0 and (W['bias']==W['bias'][0]).all()
K,D=len(m.id),m.c['width']
assert (K,D,m.c['heads'],m.c['layers'])==(384,128,2,2)
log('CPU threads=1',t.__version__,'double 384 x 128, 2 layers, 2 heads, bias flat')
with gzip.open(corpus,'rt',encoding='utf8') as f: texts=[json.loads(s) for s in f]
assert len(texts)==10000
splits=[range(1536),range(1536,1792),range(len(texts)-2048,len(texts))]
use=[i for s in splits for i in s]
assert len(set(use))==len(use)==len(set(texts[i] for i in use))
assert all(len(texts[i])==81 and texts[i].startswith('~') and '＊' not in texts[i] and set(texts[i])<=set(m.vocab) for i in use)
log('D47 reused bare ~; 80 draws each temperature 0.85; cross + internal duplicate poems 0, disjoint seed IDs')
for key,seq in zip(['fit','val','test'],splits):
    for i in [seq[0],seq[-1]]:
        assert m.generate('~',80,temperature=0.85,seed=4700001+i)==texts[i]
    log(key,'poems',len(seq),'steps',len(seq)*80,'seeds',4700001+seq[0],4700001+seq[-1],'stock endpoints regenerated')
assert m.generate('~',80,temperature=0.85,seed=20261225)+'\n'==(orig/'poem.txt').read_text()
log('Ritual 20261225 matches')

class Observe(Daughter):
    # Use stock forward on shared, read-only buffers. Capture block and pointer inputs.
    def __init__(self,m):
        self.__dict__.update(vars(m))
        self.caught={}
        self.mute=False
    def _scores(self,x,name,index):
        self.caught[name]=x
        scores=super()._scores(x,name,index)
        if name=='pointer' and self.mute:return t.full_like(scores,-math.inf)
        return scores
watch=Observe(m)
def norm(x): return x/t.sqrt(t.mean(t.square(x),dim=-1,keepdim=True)+1e-6)

def extract(ids):
    cache={}
    stock=watch.forward(ids,cache)
    emb=m.embed.index_select(0,ids.flatten()).view(*ids.shape,D)
    z=watch.caught['layers.0.heads.0']
    assert t.equal(norm(emb),z)
    delta=t.zeros_like(emb)
    for h in ['layers.0.heads.0','layers.0.heads.1']:
        delta+=F.linear(t.bmm(cache[h],F.linear(z,W[h+'.v'])),W[h+'.o'])
    first=(emb+delta)+F.linear(cache['layers.0.mlp'],W['layers.0.second'])
    assert t.allclose(norm(first),watch.caught['layers.1.heads.0'],rtol=0,atol=1e-13)
    end=watch.caught['pointer']
    local=F.linear(end,m.unembed)+W['bias'][0]
    return (emb,first),end,local,stock

# Separate head, including own qk, history shift and mask, no stock _scores call in the probes.
# Same post-scatter masking and float32 operation order for deterministic calibration.
head={dt:[a.to(dt) for a in [m.unembed,W['bias'][0],W['pointer.q'],W['pointer.k'],W['position.2'],t.arange(K)!=1]] for dt in [t.float32,t.float64]}
def infer(ids,h,copy,translator=None,final=False):
    if translator is not None:
        A,b=translator
        h=h+(t.matmul(h,A)+b)
    z=h if final else norm(h)
    out,bias,q,k,position,allowed=head[z.dtype]
    l=F.linear(z,out)+bias
    if copy:
        n=ids.size(1)
        old,now=F.linear(z,k).chunk(2,-1)
        keyed=t.cat((t.cat((t.zeros_like(old[:,:1]),old[:,:-1]),1),now),-1)
        ptr=t.bmm(F.linear(z,q),keyed.mT)/math.sqrt(D)+position[:n,:n]
        forbidden=t.arange(n)[None,:]>t.arange(n)[:,None]
        joined=t.cat([l,ptr.masked_fill(forbidden,-math.inf)],-1).softmax(-1)
        base,memory=joined.split([K,n],-1)
        dist=t.scatter_add(base,-1,ids.unsqueeze(1).expand_as(memory),memory)
    else:dist=l.softmax(-1)
    good=allowed*dist
    return good/good.sum(dim=-1,keepdim=True)

def restricted(logits):
    z=logits.clone()
    z[:,:,1]=-math.inf
    return z.softmax(-1)

def batch_inputs(idx):
    for j in range(0,len(idx),32):
        sub=idx[j:j+32]
        x=t.tensor([m.encode(texts[i]) for i in sub])
        yield sub,x[:,:-1].contiguous(),x[:,1:].contiguous()

def replay(sub,logp,y):
    logits=logp.clone()
    logits[...,1]=-math.inf
    temp=(logits/0.85).softmax(-1)
    for row,i in enumerate(sub):
        g=t.Generator().manual_seed(i+4700001)
        picked=t.cat([t.multinomial(dist,1,generator=g) for dist in temp[row].unbind()])
        assert t.equal(y[row],picked), ('D47 stock replay mismatch',i,(picked!=y[row]).nonzero().tolist())

def preload():
    data={k:[] for k in ('ids','E','L0','V','M')}
    for sub,ids,y in batch_inputs(range(1792)):
        (e,a),last,v,stock=extract(ids)
        replay(sub,stock,y)
        for k,val in zip(data,[ids,e.float(),a.float(),restricted(v).float(),restricted(stock).float()]): data[k].append(val)
        if sub.start in (0,1536):
            watch.mute=True
            assert (restricted(watch.forward(ids))-restricted(v)).abs().max()<1e-12
            watch.mute=False
    log('All 1536 fit and 256 validation poems replayed from stock with original RNG; V matches muted stock')
    return {k:t.cat(v) for k,v in data.items()}

def ln(p):return p.clamp_min(t.finfo(p.dtype).tiny).log()

def calibrate(data,path,layer):
    # A and intercept are distinct gradient leaves. Adam with explicit correction.
    params=(t.zeros(D,D,requires_grad=True),t.zeros(D,requires_grad=True))
    mom=[t.zeros_like(x) for x in params];sq=[t.zeros_like(x) for x in params]
    g=t.Generator().manual_seed(95001)
    x=data[layer]; ids=data['ids']; target=data[path]
    def run(j):return infer(ids[j],x[j],path=='M',params)
    def validation():
        total=0
        for j in range(1536,1792,32):
            sl=slice(j,j+32)
            y=target[sl]
            total+=((ln(y)-ln(run(sl)))*y).sum(-1).double().sum().item()
        return total/(256*80)
    best=math.inf; curve=[]; step=0
    for epoch,lr in enumerate([0,.004,.003,.002,.001,.0007,.0003]):
        if epoch:
            order=t.randperm(1536,generator=g).view(-1,32)
            for j in order:
                step+=1
                with t.enable_grad():
                    cost=-(ln(run(j))*target[j]).sum(-1).mean()
                    cost.backward()
                for p,u,v in zip(params,mom,sq):
                    grad=p.grad
                    u.mul_(.9).add_(grad,alpha=.1)
                    v.mul_(.999).addcmul_(grad,grad,value=.001)
                    den=(v/(1-.999**step)).sqrt().add_(1e-8)
                    p.addcdiv_(u/(1-.9**step),den,value=-lr)
                    p.grad=None
        loss=validation()
        assert math.isfinite(loss)
        curve.append(loss)
        if loss<best:
            best=loss
            chosen=tuple(p.detach().double() for p in params)
    log('Validation',path,layer,*[f'{x:.6f}' for x in curve],'minimum epoch',curve.index(best))
    return chosen

def reads(ids,early,late,probes):
    for track in ['M','V']:
        usecopy=track=='M'
        yield track+'1',infer(ids,late,usecopy,final=True)
        for stage,state in zip(['E','L0'],early):
            for kind,trans in [('r',None),('t',probes[track,stage])]:
                yield track+kind+stage[-1],infer(ids,state,usecopy,trans)

def causal(probes):
    _,ids,_=next(batch_inputs(range(1543,1550)))
    def run(x):
        early,late,_,_=extract(x)
        return dict(reads(x,early,late,probes))
    full=run(ids);worst=0.
    for n in (1,2,5,8,19,51,78,79):
        for label,value in run(ids[:,:n]).items():
            worst=max(worst,float((value-full[label][:,:n]).abs().max()))
    log('Causality: maximum short-vs-long prefix discrepancy across all paths',worst)
    assert worst<1e-10

def measure(probes):
    blocks=[]; errors={'V':0.,'M':0.}; normerr=0.
    for sub,ids,y in batch_inputs(splits[2]):
        early,last,_,logp=extract(ids)
        replay(sub,logp,y)
        watch.mute=True
        ref={'V':restricted(watch.forward(ids)),'M':restricted(logp)}
        watch.mute=False
        rows={'x':ids,'y':y}
        for name,prob in reads(ids,early,last,probes):
            assert prob.isfinite().all() and (prob[...,1]==0).all() and prob.min()>=0
            normerr=max(normerr,float((prob.sum(-1)-1).abs().max()))
            actual=ref[name[0]]
            rows[name]=prob.argmax(-1)
            if name.endswith('1'):
                errors[name[0]]=max(errors[name[0]],float((actual-prob).abs().max()))
                assert t.equal(actual.argmax(-1),rows[name])
                hi,lo=actual.topk(2).values.unbind(-1)
                assert (hi>lo).all()
                rows[name+'strong']=hi>=2*lo
            else:
                rows[name+'kl']=(actual*(ln(actual)-ln(prob))).sum(-1)
            # Independent likelihood via powers, not log-softmax.
            pp=prob**(1/0.85)
            rows[name+'nll']=(pp.sum(-1)/pp.gather(-1,y.unsqueeze(-1)).squeeze(-1)).log()
        blocks.append(rows)
    log('Test all seeds replayed with stock probabilities and RNG;',len(blocks),'batches; all top IDs match stock/muted; 0 endpoint ties')
    log('Reconstructed endpoint max abs vs masked stock: M',format(errors['M'],'.2e'),'V',format(errors['V'],'.2e'),'normalization',normerr)
    assert max(normerr,*errors.values())<1e-10
    return {key:t.cat([row[key] for row in blocks]) for key in blocks[0]}

frozen=preload()
fit={key:frozen[key][:1536].argmax(-1) for key in ('V','M')}
fit['x']=frozen['ids'][:1536].clone()
log('Independent diagnostic Adam; float32 fitting, float64 test, permutation seed 95001, batch 32')
probes={(tr,layer):calibrate(frozen,tr,layer) for tr in ['M','V'] for layer in ['L0','E']}
del frozen
causal(probes)
metrics=measure(probes)
assert versions==[w._version for w in W.values()] and not any(w.requires_grad or w.grad is not None for w in W.values())
assert all(sha(p)==h for p,h in checks.items())
log('Weights post-run SHA256',sha(weights),'unchanged; no gradients or version changes; all original files unchanged')
result={'fit':fit,'test':metrics,'vocab':list(m.vocab),'bias_pick':int(W['bias'][0].masked_fill(t.arange(K)==1,-math.inf).argmax())}
t.save(result,'measurements.pt')
log('Token metrics only SHA256',sha('measurements.pt'))
log('REPLAY COMPLETE')
