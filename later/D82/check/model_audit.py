"""Independent D82 verification: use stock forward() for the native mixture, and
an explicit bilinear (query x prior state) read at each selected query position.
Do not import the study code. Run only with the assigned dpy from this directory.
"""
import sys
sys.dont_write_bytecode=True
import warnings
warnings.filterwarnings('ignore',message='Failed to initialize NumPy')
import gzip, hashlib, math, time, re
from pathlib import Path
sys.path.insert(0,str(Path.cwd().parents[1]))
from tools.common import load, WDIR
import torch as t
from torch.nn.functional import normalize

t.set_grad_enabled(False)
t.set_default_dtype(t.float64)
start=time.monotonic()
base=Path('../20261225-burn-D82')
d19=Path('../20261224-wave3-D19')
raw=(base/'output.txt').read_text()
lines=['']+raw.splitlines()
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
weight=Path(WDIR)/'model.safetensors'
expected='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
log=open('model.txt','w',encoding='utf-8',buffering=1)
def emit(*args): print(*args,file=log)
def track(*args):
    emit(*args); print('elapsed %.1f'%(time.monotonic()-start),*args,flush=True)
assert sha(weight)==expected
track('D82-v model audit: start sha256',sha(weight),'script',sha(__file__))
net=load(threads=1); w=net.W
assert net.embed.dtype==t.float64 and t.get_num_threads()==1 and net.embed.device.type=='cpu'
D,M,Z,I,U=net.encode('的名字我你')
assert t.equal(w['bias'],w['bias'][0:1].expand_as(w['bias'])) and net.id['＊']==1
b=w['bias'][0]; A=net.embed; O=net.unembed.T
X=w['input.word'].T; G=(w['input.meaning']@w['descriptors']).T
assert t.equal(X+G,A)
def data(a,archive=False):
    p=(d19 if archive else base)/('corpus-'+a+'.txt.gz')
    assert sha(p) in raw
    with gzip.open(p,'rt',encoding='utf-8') as f:
        return t.tensor([[net.id[c] for c in s.removesuffix('\n').replace('⏎','\n')] for s in f])
def unit(x):return x*t.rsqrt((x*x).mean(-1,keepdim=True)+1e-6)
def prob(q,temp=.85):
    # Power law on the final merged distribution, not on the pointer logits
    x=q.pow(1/temp); x[...,1]=0
    return x/x.sum(-1,keepdim=True)
def voc(x):
    x=x.clone(); x[...,1]=-t.inf
    return t.softmax(x/.85,-1)
# Record input to each layer (already normalized) and unembedding, without touching weights.
f0=net._scores; h={}
def tap(x,name,i):
    if name=='pointer': h[2]=x
    elif i==0: h[int(name.split('.')[1])]=x
    return f0(x,name,i)
net._scores=tap
# Double-checked shapes: every query acts on the previous state half of k
# and the same-position state half of k. Fuse q and k into two bilinear forms;
# fuse v and o, applying the resulting relation AFTER the weighted sum.
relations={}
for l in (0,1):
    for j in (0,1):
        n=f'layers.{l}.heads.{j}.'; q=w[n+'q']; k=w[n+'k']; d=q.shape[0]
        relations[l,j]=([(q[sl].T@k[sl])/math.sqrt(d) for sl in (slice(None,d//2),slice(d//2,None))], w[n+'v'].T@w[n+'o'].T)

def local(ids,i,pos,cut='stock'):
    x={'inOwn':G,'inTable':X}.get(cut,A)[ids[i,pos]]
    batch=t.arange(len(i)); keep=t.arange(ids.size(1))[None,:]<=pos[:,None]
    for l in (0,1):
        if cut=='bothL': break
        if cut!='allAttn':
            here=unit(x); hist=h[l][i]; hist[batch,pos]=here
            for j in (0,1):
                if cut==f'H{l}{j}':continue
                (prev,cur),vo=relations[l,j]
                def dot(z):return t.bmm(hist,(here@z).unsqueeze(2)).squeeze(2)
                scores=dot(cur)+w['position.'+str(j)][pos,:ids.size(1)]
                scores[:,1:]+=dot(prev)[:,:-1]
                alpha=scores.masked_fill(~keep,-t.inf).softmax(1)
                x=x+t.bmm(alpha[:,None,:],hist).squeeze(1)@vo
        if cut not in ('allMLP','F'+str(l)):
            k=f'layers.{l}.'; x=x+t.relu(unit(x)@w[k+'first'].T)@w[k+'second'].T
    return unit(x)

def read(ids):
    h.clear(); cache={}; y=net.forward(ids,cache).exp()
    assert set(h)=={0,1,2}
    cp=t.zeros_like(y).scatter_add_(2,ids.unsqueeze(1).expand(-1,ids.size(1),-1),cache['copy'])
    g=1-cp.sum(-1,keepdim=True)
    return y,cp,g

def want(k,s):
    if s not in lines[k]: raise ValueError((k,s,lines[k]))
def same(k,v,n=6,tag=''):
    s=tag+format(float(v),'.%df'%n); want(k,s); return s

# Deterministic replay: for a causal model, each teacher-forced draw matching
# the saved next token implies the corresponding free trajectory by induction.
# All intervention rows recalculated for THIS text; later tokens use normal states.
def replay(arm,pages,rows,seed=82026001,archive=False):
    full=pages[rows]; label=('D19 ' if archive else '')+arm; count=0; affected=0
    for k in range(0,len(rows),48):
        mat=full[k:k+48]; ids=mat[:,:-1]; y,cp,g=read(ids)
        if arm in ('off','OFF','T1-OFF'): y=t.softmax(h[2]@O+b,-1)
        if arm in ('entry','finish'):
            c,cut=(D,'inTable') if arm=='entry' else (M,'inOwn')
            i,pos=t.where(ids==c); affected+=len(i)
            if len(i):
                a=local(ids,i,pos,cut)
                y[i,pos]=cp[i,pos]+g[i,pos]*(a@O+b).softmax(1)
        q=prob(y,1. if arm in ('warm','T1','T1-OFF') else .85)
        if arm in ('warmD','warmM'):
            which=ids==(D if arm=='warmD' else M); affected+=int(which.sum())
            q[which]=prob(y[which],1.)
        for r,row in enumerate(q):
            num=seed+rows[k+r]; rng=t.Generator().manual_seed(num)
            drawn=t.cat([t.multinomial(dist,1,generator=rng) for dist in row])
            if not t.equal(drawn,mat[r,1:]): raise ValueError((label,num,t.where(drawn!=mat[r,1:])))
            count+=len(row)
    track('draw replay',label,'samples',len(rows),'steps',count,'local switches',affected,'exact')

def panel(pages,dev=False):
    cuts=('inTable','inOwn','H00','H01','H10','H11','F0','F1')
    more=() if dev else ('bothL','allAttn','allMLP')
    pieces={D:[],M:[]}; err=0.; verr=0.
    for s in range(0,len(pages),48):
        ids=pages[s:s+48,:-1]; p,cp,g=read(ids)
        for c,nxt in ((D,M),(M,Z)):
            i,pos=t.where(ids==c)
            if not len(i): continue
            z=h[2][i,pos]; stock=p[i,pos]; add=cp[i,pos]; gate=g[i,pos]; actual=prob(stock)
            row={'pre':ids[i,pos-1], 'poem':i+s, 'y':actual[:,nxt], 'raw':stock[:,nxt].clone(), 'copy':add[:,nxt].clone(), 'warm':prob(stock,1.)[:,nxt].clone()}
            err=max(err,float((local(ids,i,pos)-z).abs().max()))
            verr=max(verr,float((stock-add-gate*(z@O+b).softmax(-1)).abs().max()))
            for name in cuts+more:
                pert=local(ids,i,pos,name); logits=pert@O+b
                after=prob(add+gate*logits.softmax(1))
                row['m'+name]=after[:,nxt].clone(); row['v'+name]=voc(logits)[:,nxt].clone()
                if not dev and name==winner[c]:
                    row['changed']=pert; row['after']=after
            if not dev:row.update(z=z,add=add,gate=gate,before=actual)
            pieces[c].append(row)
    assert err<1e-11 and verr<1e-11
    track('development' if dev else 'fresh','panel',len(pages),'stock final-state max abs',f'{err:.4g}','recombined native probability max abs',f'{verr:.4g}')
    win={}; outcomes=[]; passedB=None
    for c,nxt in ((D,M),(M,Z)):
        r={k:t.cat([u[k] for u in pieces[c]]) for k in pieces[c][0]}
        name=net.vocab[c]+'→'+net.vocab[nxt]; p=r['y'].mean()
        loss={cut:(1-r['m'+cut].mean()/p).item() for cut in cuts}
        win[c]=max(loss,key=loss.get)
        if dev:
            k=36 if c==D else 37
            want(k,'n '+str(len(r['y']))); same(k,p,tag='stock ')
            for cut,val in loss.items(): same(k,val,tag=cut+'=')
            track(name,'development n',len(r['y']),'P=%.6f'%p,*(f'{k}={x:.6f}' for k,x in loss.items()),'selected',win[c]); continue
        chosen=winner[c]; z=r['z']; val=voc(z@O+b)[:,nxt]; k=59 if c==D else 110
        want(k,'n='+str(len(z)))
        track(name,'fresh n',len(z),same(k,p,tag='p='),same(k,val.mean(),tag='vocab='),same(k,r['m'+chosen].mean(),tag='cut='),same(k,r['warm'].mean(),tag='T1='),same(k,r['copy'].sum()/r['raw'].sum(),5,'fraction='))
        for ix,cut in enumerate(('F0','F1','H00','H01','H10','H11')):
            same(k+10+ix,r['m'+cut].mean(),tag='p='); same(k+10+ix,r['v'+cut].mean(),tag='v=')
        morev={cut:r['v'+cut].mean() for cut in ('allAttn','allMLP','bothL','inOwn','inTable')}
        morev['bias']=voc(z@O)[:,nxt].mean(); morev['justBias']=voc(b)[nxt]; morev['outTable']=voc(z@w['output.word']+b)[:,nxt].mean()
        for tag,v in morev.items():
            x=next(j for j,s in enumerate(lines) if s.startswith(name+' '+tag+' '))
            emit(name,'drop (except justBias)',tag,same(x,v,tag='v='))
        emit(name,'learned input; with bias and full output',same(94 if c==D else 141,voc(unit(X[c])@O+b)[nxt]),'with bias and own output',same(92 if c==D else 139,voc(unit(X[c])@w['output.word']+b)[nxt]))
        if c==D:
            prev=r['pre']; emit('P(名|我的, 你的, other 的)',*[same(j,r['y'][sel].mean()) for j,sel in [(63,prev==I),(64,prev==U),(66,(prev!=I)&(prev!=U))]])
        else:
            passedB=bool(morev['bothL']>=.50 and morev['bothL']/val.mean()>=.70 and morev['inTable']<morev['inOwn'])
            emit('B tests: layerless>=0.50, retention>=0.70, table-cut lower than own-cut:',bool(morev['bothL']>=.5),bool(morev['bothL']/val.mean()>=.70),bool(morev['inTable']<morev['inOwn']))
        zz=z[r['poem']<512]; lineno=279 if c==D else 287
        emit('exploratory first 512',name,'n',len(zz),'intact',same(lineno,voc(zz@O+b)[:,nxt].mean()))
        for row,ln in enumerate((28,46,48,90),1):
            desc=w['descriptors'].clone(); desc[ln]=0
            readout=w['output.word']+w['output.meaning']@desc
            emit(name,'output row removed',ln,same(lineno+row,voc(zz@readout+b)[:,nxt].mean(),tag='p='))
        avg=r['before'].mean(0); chg=r['after'].mean(0); eligible=avg>=.001; eligible[nxt]=False
        others=int(((1-chg[eligible]/avg[eligible])>=loss[chosen]).sum())
        info=102 if c==D else 149; want(info,f': {int(eligible.sum())}, lost as much proportionally: {others},')
        emit(name,'competitors loss>=cut',others,'/',int(eligible.sum()),same(info,.5*(r['before']-r['after']).abs().sum(1).mean(),tag='TV='))
        # Independent polar form of the matched-control null. Keep radius
        # and cosine separately for every opportunity, not their sample means.
        alt=r['changed']; e=normalize(z,dim=1); cosine=(normalize(alt,dim=1)*e).sum(1,keepdim=True)
        scale=alt.norm(dim=1,keepdim=True); sine=t.sqrt((1-cosine.square()).clamp_min(0))
        ctr=[]; delta=0.
        for seed in range(8202,8266):
            axis=t.randn(z.size(1),generator=t.Generator().manual_seed(seed))
            perp=normalize(axis-e*(e@axis)[:,None],dim=1)
            lifted=scale*(e*cosine+perp*sine)
            delta=max(delta,float((lifted.norm(dim=1)-scale[:,0]).abs().max()),float((((lifted-alt)*z).sum(1)).abs().max()))
            total=0.
            for j in range(0,len(lifted),1024):
                sl=slice(j,j+1024); q=prob(r['add'][sl]+r['gate'][sl]*(lifted[sl]@O+b).softmax(1))
                total+=q[:,nxt].sum().item()
            ctr.append(1-total/r['y'].sum().item())
        i=105 if c==D else 153; won=sum(u<loss[chosen] for u in ctr)
        want(i+1,' '.join(f'{v:.5f}' for v in ctr)); want(i,f'beaten={won}/64'); assert delta<1e-10
        track(name,'matched 8202..8265',same(i,loss[chosen],tag='loss='),same(i,min(ctr),tag='min='),same(i,t.tensor(ctr).quantile(.5),tag='median='),same(i,max(ctr),tag='max='),f'beaten={won}/64','control geometry max error %.4g'%delta,'all scores match')
        outcomes.append(loss[chosen]>=.30 and won>=61)
    if dev:return win
    emit('B',passedB,'C fixed',all(outcomes),'individual fixed C entry/finish',outcomes)

archive=data('BASE',True); pages=data('stock')
assert net.generate(seed=30001)==net.decode(archive[0])
assert (base/'poem.txt').read_text()==net.generate(seed=20261225)+'\n'
track('D19 seed 30001 and ritual 20261225 exact using stock generate')
winner=panel(archive[:2000],True)
assert winner=={D:'inTable',M:'inOwn'}
# Sample positions span boundaries of the worker generation batches.
rows=sorted(set(range(32))|set(range(0,len(pages),200))|set(range(199,len(pages),200))|{1999,2000,3999})
for a in ('stock','entry','finish','off','warm','warmD','warmM'):
    replay(a,pages if a=='stock' else data(a),rows)
for a in ('BASE','OFF','T1','T1-OFF'):
    replay(a,archive if a=='BASE' else data(a,True),list(range(8)),30001,True)
panel(pages)
assert sha(weight)==expected
track('PASS independent model checks; weights after',sha(weight))
log.close()
# Within the same single CPU slot, proceed to the non-model and source checks.
import text_audit
