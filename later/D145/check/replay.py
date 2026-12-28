"""D145-v independent model audit. Launch via campaign dpy. Does not import D145 code."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import json,gzip,hashlib,itertools,math,os,time
from array import array
from collections import Counter
import torch as t
import torch.nn.functional as f
here=Path.cwd()
assert here==Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from tools.common import load, WDIR
root=here.parent/'20261227-burn-D145'
prev=here.parent/'20261225-burn-D95'
weights=Path(WDIR)/'model.safetensors'
corpus=here.parent/'20261224-wave6-D47'/'poems-fresh-on.jsonl.gz'
out=(root/'output.txt').read_text()
log=open('output.txt','w',encoding='utf8')
clock=time.monotonic()
def receipt(*s):
    print(*s,file=log,flush=True)
    print('%.2fs'%(time.monotonic()-clock),*s,flush=True)
def sha(file): return hashlib.sha256(file.read_bytes()).hexdigest()
def modelpin():
    a=sha(weights)
    assert a=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    receipt('weight SHA256',a)
def before():
    receipt('D145-v same-model independent replay 2026-12-27. PREREG.md SHA256',sha(here/'PREREG.md'))
    assert sha(here/'PREREG.md')=='3bad868d48baf3e719e1828aec2c1cc781df771a9248327e639be38a9479d608'
    modelpin()
    for name in (corpus,here.parents[1]/'tools/common.py',weights.parents[2]/'daughter.py',weights.with_name('config.json'),*(root/a for a in ['PREREG.md','analyze.py','scores.pt','poem.txt','supplement.py','SUPPLEMENT.md'])):
        h=sha(name); assert h in out, name
        receipt('D145 pin ok',name.name,h)
    for name in ['brief.md','index_line.txt','followups.json','output.txt','check.py']:
        receipt('audited',name,sha(root/name))
    doc=(root/'PREREG.md').read_bytes()
    pre=doc.split(b'## 2026-12-27 implementation note')[0].rstrip(b'\n')
    assert any(hashlib.sha256(pre+b'\n'*n).hexdigest().encode() in doc for n in range(3))
    primary=out.split('\nPOST HOC D145 |')[0]
    assert primary.endswith('D145 COMPLETE | integrity gates passed\n')
    key=hashlib.sha256(primary.encode()).hexdigest()
    assert key in (root/'SUPPLEMENT.md').read_text() and key in out
    ordered=['PREREG.md','analyze.py','scores.pt','poem.txt','SUPPLEMENT.md','supplement.py','output.txt','brief.md']
    assert all((root/a).stat().st_mtime_ns < (root/b).stat().st_mtime_ns for a,b in zip(ordered,ordered[1:]))
    receipt('Initial preregistration digest reconstructs before dependency note. Ordered mtimes, supplement primary pin',key)

# Teacher forcing suffices for exact seed verification: at every step, verify that the
# already-observed prefix causes generate's next multinomial draw with the seed stream.
def sample_check(ids,first,need_teacher):
    nsteps=ids.shape[1]-1
    teacher=[]
    for offset,batch in enumerate(ids.split(32)):
        lp=m.forward(batch[:,:-1])
        if need_teacher:
            P=lp.exp(); P[...,1]=0
            teacher.append((P/P.sum(-1,keepdim=True)).float())
        lp[...,1]=-t.inf
        for i,(p,seq) in enumerate(zip((lp/0.85).softmax(-1),batch)):
            seed=first+offset*32+i
            rng=t.Generator().manual_seed(seed)
            draw=t.cat([t.multinomial(v,1,generator=rng) for v in p])
            assert seq[0]==0 and t.equal(draw,seq[1:]),seed
    receipt('Stock teacher-forced seeded draws reproduced:',len(ids),'poems',len(ids)*nsteps,'steps, ~ +',nsteps,'at 0.85 seeds',first,'..',first+len(ids)-1)
    if teacher: return t.cat(teacher)

def norm(x):return x/(x.square().mean(dim=-1,keepdim=True)+1e-6).sqrt()

def fit():
    # Exact D95 schedule/order; only the affine residual has a gradient.
    with gzip.open(corpus,'rt') as g: texts=list(map(json.loads,itertools.islice(g,1792)))
    ids=t.tensor([m.encode(s) for s in texts])
    assert ids.shape==(1792,81) and not ids.eq(1).any()
    assert len(set(texts+[m.decode(x) for x in Z['poems'].tolist()]))==len(texts)+len(Z['poems'])
    target=sample_check(ids,4700001,True)
    X=ids[:,:-1]
    h=m.embed.float()[X]
    qkey,kkey=[W['pointer.'+s].T.float() for s in ('q','k')]
    prior=W['position.2'][:80,:80].float()
    causal=t.ones(80,80,dtype=t.bool).triu(1)
    bias=W['bias'][:80].float(); readout=m.unembed.T.float()
    mask=t.ones(384); mask[1]=0
    def loss(inds,M,validation):
        vals=h[inds]; ref=target[inds]
        R=norm(vals+(vals@M[:128]+M[128]))
        V=R@readout+bias
        K=R@kkey
        K=t.cat([f.pad(K[:,:-1,:64],(0,0,1,0)),K[:,:,64:]],dim=2)
        P=((R@qkey)@K.transpose(2,1)/math.sqrt(128)+prior).masked_fill(causal,-t.inf)
        v,c=t.cat((V,P),dim=-1).softmax(-1).split([384,80],dim=-1)
        mass=v.scatter_add(-1,X[inds,None,:].expand_as(c),c)*mask
        L=(mass/mass.sum(-1,keepdim=True)).clamp_min(t.finfo(t.float32).tiny).log()
        if validation:
            a=ref.clamp_min(t.finfo(t.float32).tiny).log()
            return (ref*(a-L)).sum(-1).double().sum().item()
        return -(ref*L).sum(-1).mean()
    G=t.Generator().manual_seed(95001)
    M=t.zeros(129,128); mom=M.clone(); sq=M.clone()
    history=[]; steps=0; best=None
    for epoch,lr in enumerate([None,.004,.003,.002,.001,.0007,.0003]):
        if lr:
            for indices in t.randperm(1536,generator=G).reshape(-1,32):
                with t.enable_grad():
                    A=M.detach().requires_grad_()
                    grad=t.autograd.grad(loss(indices,A,False),A)[0]
                steps+=1
                mom.mul_(.9).add_(grad,alpha=.1)
                sq.mul_(.999).addcmul_(grad,grad,value=.001)
                M.addcdiv_(mom/(1-.9**steps),(sq/(1-.999**steps)).sqrt()+1e-8,value=-lr)
        val=sum(loss(sl,M,True) for sl in t.arange(1536,1792).split(32))/(80*256)
        if not history or val<min(history): best=(epoch,M.clone())
        history.append(val)
    table=' '.join('%.6f'%x for x in history)+' selected '+str(best[0])
    receipt('D95 M/E KL, 1536 fit + 256 validation, no whole poem overlap with test:',table)
    assert table in out and table in (prev/'output.txt').read_text()
    return best[1].double()

# Independent code using a sum of predecessor and local score matrices in every head.
# Generate raw, unnormalized weights separately and scatter before normalization.
def dots(h,key,at=None):
    q=f.linear(h if at is None else h[t.arange(len(h)),at][:,None],W[key+'.q'])
    k=f.linear(h,W[key+'.k'])
    pre=f.pad(t.bmm(q[...,:64],k[:,:-1,:64].transpose(-2,-1)),(1,0))
    local=t.bmm(q[...,64:],k[...,64:].transpose(-2,-1))
    return pre/math.sqrt(128),local/math.sqrt(128)

def stack(ids):
    T=ids.size(1)
    H=m.embed[ids]
    for ell in ('layers.0','layers.1'):
        x=norm(H)
        for i in (0,1):
            head=ell+'.heads.'+str(i)
            pre,same=dots(x,head)
            scores=pre+same+W['position.'+str(i)][:T,:T]
            att=scores.masked_fill(t.ones(T,T,dtype=t.bool).triu(1),-t.inf).softmax(-1)
            H=H+f.linear(t.bmm(att,f.linear(x,W[head+'.v'])),W[head+'.o'])
        H+=f.linear(f.relu(f.linear(norm(H),W[ell+'.first'])),W[ell+'.second'])
    return norm(H)

def read(ids,h,at,sites):
    T=ids.size(1)
    pred,same=dots(h,'pointer',at)
    ix=t.arange(T)[None,:] if at is None else at[:,None]
    qry=h if at is None else h[t.arange(len(ids)),at][:,None]
    base=f.linear(qry,m.unembed)+W['bias'][ix]
    base[...,1]=-t.inf
    v=base.exp()
    aux=(same+W['position.2'][ix,:T]).masked_fill(t.arange(T)>ix[:,:,None],-t.inf)
    def pluscopy(offset):
        copies=(offset+aux).exp()
        a=v.scatter_add(-1,ids[:,None,:].expand_as(copies),copies)
        return a/a.sum(-1,keepdim=True)
    s=pluscopy(pred)
    patched=None
    if sites is not None:
        mask=t.zeros_like(pred,dtype=t.bool).scatter_(-1,sites[:,None,:],True)
        avg=(pred*mask).sum(-1,keepdim=True)/2
        patched=pluscopy(t.where(mask,avg,pred))
    return s,v/v.sum(-1,keepdim=True),patched

def predict(ids,at=None,sites=None,gate=False):
    h=stack(ids)
    s,v,a=read(ids,h,at,sites)
    e,_,b=read(ids,early[ids],at,sites)
    if gate:
        ref=m.forward(ids).exp(); ref[...,1]=0
        if at is not None: ref=ref[t.arange(len(ids)),at][:,None]
        diff=float((s-ref/ref.sum(-1,keepdim=True)).abs().max())
        assert diff<1e-11
        gate_err.append(diff)
    probs=t.stack([s,v,e]+([] if sites is None else [a,b]),-2)
    assert t.isfinite(probs).all() and (probs.sum(-1)-1).abs().max()<1e-12
    return probs[...,lf],probs.argmax(-1)

def compare(label,p,w):
    pp,ww=Z[label+'p'],Z[label+'w']
    errs=(p-pp).abs().flatten(0,-2).amax(0)
    flipped=(w!=ww).flatten(0,-2).sum(0)
    receipt('All rows',label or 'untouched',list(p.shape),'S V E [S_eq E_eq] maximum |ΔP(LF)|',*[f'{z:.4g}' for z in errs],'winner mismatches',flipped.tolist())
    assert p.shape==pp.shape and w.shape==ww.shape and (errs<1e-9).all() and flipped.sum()==0

def evaluate(x,info,controlled):
    res=[]
    for j in range(0,len(x),24):
        sub=info[j:j+24].repeat_interleave(4,dim=0)
        t0=sub[:,1]
        rows=x[j:j+24].flatten(0,1).long()[:,:int(t0.max())+1]
        res.append(predict(rows,t0,sub[:,3:5] if controlled else None,j%1200==0))
    return tuple(t.cat(parts).reshape(len(x),4,-1) for parts in zip(*res))

def supplement():
    # Directly exchange one punctuation cue with n-7d on every individual grid row.
    mask=Z['cm'][:,5]==0
    meta=Z['cm'][mask][:4*384]; pages=Z['cx'][mask][:4*384]
    assert len(set(meta[:,0].tolist()))==384
    for which in ['X:Y','X:H','Y:H']:
        mod=pages.clone()
        if which!='X:Y':
            for i,row in enumerate(meta.tolist()):
                _,_,query,r,alt,_,_,_,d=row
                slot=54-7*d
                assert '\u4e00'<=m.vocab[int(mod[i,0,slot])]<='\u9fff'
                for j,base in enumerate(pages[i]):
                    first=(r if j in (0,3) else alt)-1
                    second=r+alt-2-first
                    assert int(base[first])==query
                    a,b,h=map(int,base[[first,second,slot]])
                    mod[i,j,[first,second,slot]]=t.tensor([a,h,b] if which=='X:H' else [b,h,a],dtype=mod.dtype)
            assert t.equal(pages.sort(-1).values,mod.sort(-1).values)
            p,w=evaluate(mod,meta,True)
        else:
            p,w=Z['cp'][mask][:len(meta)],Z['cw'][mask][:len(meta)]
        for group,sel in [('both',meta[:,2]>0),('stop',meta[:,2]==dot),('question',meta[:,2]==question)]:
            r,u,i,b=t.logit(p[sel]).unbind(1)
            block=out.split('PANEL '+group+'\n')[1].split('contrast '+which+' quartets ')[1].splitlines()
            for k,mat in enumerate([(r-u+i-b)*.5,(r+u-i-b)*.5,i-u],1):
                row=block[k].replace('=-0.00000','=+0.00000')
                for who,v in zip(('S','V','E','S_eq','E_eq'),mat.mean(0)):
                    token=f'{who}={v:+.5f}'.replace('=-0.00000','=+0.00000')
                    assert token in row,(which,group,token,row)
            if group=='both':
                receipt('post hoc',len(meta),'quartets',which,'alignment stock',f'{(r-u+i-b)[:,0].mean()/2:+.5f}')
    receipt('Post hoc contrasts A P C replayed in each panel, all readers, including both half-score edits')

before()
m=load(threads=1); t.set_grad_enabled(False)
W=m.W
assert t.get_num_threads()==1 and m.embed.device.type=='cpu'
versions={k:v._version for k,v in W.items()}
receipt('CPU threads',t.get_num_threads(),'nice',os.nice(0),'torch',t.__version__)
lf,dot,question=m.encode('\n。？'); assert (lf,dot,question)==(6,2,18)
Z=t.load(root/'scores.pt',weights_only=True,map_location='cpu')
ids=Z['poems'].long();assert ids.shape==(1536,81)
assert hashlib.sha256(array('h',ids.flatten().tolist()).tobytes()).hexdigest() in out
ritual=m.generate('~',n=80,temperature=.85,seed=20261227)+'\n'
assert ritual==(root/'poem.txt').read_text() and ritual in out
receipt('Ritual replay 20261227 byte match')
for k in (0,1,767,768,1534,1535):
    assert m.encode(m.generate('~',n=80,temperature=.85,seed=271450001+k))==ids[k].tolist()
receipt('Direct generate() replay 6/6')
sample_check(ids,271450001,False)
A=fit(); early=norm(m.embed+(m.embed@A[:-1]+A[-1]))
gate_err=[]
charts=[predict(batch[:,:-1],gate=True) for batch in ids.split(32)]
compare('',*(t.cat(seq) for seq in zip(*charts)))
for group in ['c','a']:
    compare(group,*evaluate(Z[group+'x'],Z[group+'m'],group=='c'))
supplement()
receipt('Independent stock vs forward(), full distribution max absolute error',max(gate_err),'batches checked',len(gate_err))
assert all(x._version==versions[k] and not x.requires_grad and x.grad is None for k,x in W.items())
modelpin();receipt('MODEL REPLAY PASS')
log.close()
