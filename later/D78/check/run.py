"""D78-v independent verification: stock-cache + bilinear intervened forward.
Run from this directory under campaign dpy. No D78/D31 code imported.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import time, hashlib, os, csv, math, collections, datetime
import torch as t
R=Path.cwd().resolve()
assert R==Path(__file__).resolve().parent and R.name=='20261225-burn-D78-v'
sys.path.insert(0, str(R.parents[1]))
from tools.common import load, WDIR
D=R.parent/'20261225-burn-D78'; D31=R.parent/'20261224-wave4-D31'
D02=R.parent/'20261224-wave1-D02'; D21=R.parent/'20261224-wave3-D21'
start=time.monotonic()
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
wf=Path(WDIR)/'model.safetensors'; orig=sha(wf)
assert orig=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
def note(*a): print(f'[{time.monotonic()-start:.2f}s]',*a,flush=True)
extra='--all-remaining' in sys.argv
note('D78-v',datetime.datetime.now().astimezone().isoformat(),'all-remaining',extra,'PREREG',sha(R/'PREREG.md'),'weights before',orig)
t.set_grad_enabled(False)
m=load(threads=1); W=m.W; F=t.float64
assert W['bias'].device.type=='cpu' and W['bias'].dtype==F and t.get_num_threads()==1
note('torch',t.__version__,'threads',t.get_num_threads(),'nice',os.nice(0))
V=len(m.vocab); H=m.c['width']; T=80
assert H==128 and V==384
show=lambda x: m.vocab[int(x)].replace('\n','⏎').replace(' ','␣')
z=lambda *s:t.zeros(*s,dtype=F)
gen=lambda i:t.Generator().manual_seed(i)
def corpus(file):
    rows=[s.split('\t') for s in file.read_text().splitlines()]
    return [(u,int(v),w.replace('⏎','\n').replace('␣',' ')) for u,v,w in rows]
full=corpus(D/'poems.tsv'); small=corpus(D/'scored.tsv'); hist=corpus(D31/'poems.tsv')
assert all(x[0]=='AB'[i//240] and x[1]==78000001+i for i,x in enumerate(full))
assert len(full)==len(hist)==480 and small==full[:120]+full[240:360]
assert len(set(s for _,_,s in full+hist))==960
assert all(len(s)==81 and s.startswith('~') and 1 not in m.encode(s) for _,_,s in full+hist)
if not extra:
    check=[0,58,119,120,239,240,299,359,360,479]
    for i in check:
        _,seed,s=full[i]; assert m.generate('~',n=80,temperature=.85,seed=seed)==s
    assert m.generate('~',n=80,temperature=.85,seed=20261225)+'\n'==(D/'poem.txt').read_text()
    note('Stock regenerated', [full[i][1] for i in check], 'and independent ritual 20261225; match. 480 distinct and disjoint D31. Scored first 120 of each: 78000001..78000120 and 78000241..78000360, 240 poems ~ at 0.85, 19200 steps.')

def tsver(file):
    with file.open() as f:return list(csv.DictReader(f,delimiter='\t',quoting=csv.QUOTE_NONE))
ref=t.load(D/'measures.pt',map_location='cpu',weights_only=True)
old=[r for r in tsver(D02/'census.tsv') if r['corpus']=='replication' and r['layer']=='0']
mx=t.load(D21/'sweep.pt',map_location='cpu',weights_only=True)['main']['reads'][0]['mx'].clone()
assert t.equal(mx,ref['maxima']) and [r['max'] for r in old]==[f'{v:.4f}' for v in mx]
assert [r['class'] for r in old]==ref['labels'] and [int(r['neuron']) for r in old]==list(range(H))
prior=[r for r in tsver(D31/'own_census.tsv') if r['layer']=='0']; assert ref['oldwrite']==prior
broad=t.tensor([r['class']=='broad' for r in old])
idx=lambda rows:t.tensor([m.encode(text[:-1]) for _,_,text in rows])
ids=idx(small); assert t.equal(ids,ref['ids'])
assert ref['vocab']==[show(i) for i in range(V)]
# New scoring kernel. Pre-compose Q^T K separately for the previous and present
# halves, and pre-compose V->O. Position rows and the original normalized states
# suffice as the cache. Recompute softmax over past plus changed self, aggregate
# in state space before the value map. The pointer uses unnormalized weights,
# adding by token ID *before* the temperature power cancels the common scale.
scale=math.sqrt(H)
def proj(name,i):
    Q=W[name+'.q']; K=W[name+'.k']; mid=H//2
    mats=[Q[s].T@K[s]/scale for s in (slice(mid),slice(mid,H))]
    return (mats[0],mats[1],W['position.'+str(i)][:T,:T],(W[name+'.o']@W[name+'.v']).T.contiguous() if i<2 else None)
ops=[proj(f'layers.1.heads.{i}',i) for i in range(2)]+[proj('pointer',2)]
# Preproject the contrasting part of the self score, retaining previous-key contribution in all rows.
def context(b,h):
    a,k,pos,vo=ops[b]; pk=h@a.T; pk=pk.roll(1,0); pk[0]=0
    return ((pk+h@k.T).T.contiguous(), pk, k, pos, vo, h)
axis=t.arange(T)
def attention(q,I,c):
    table,prev,cur,bias,vo,h=c
    e=t.addmm(bias[I],q,table)
    self_score=(q*prev[I]).sum(1)+((q@cur)*q).sum(1)+bias[I,I]
    e.scatter_(1,I[:,None],self_score[:,None]); e.masked_fill_(axis[None,:]>I[:,None],-t.inf)
    if vo is None:return e
    weights=t.softmax(e,dim=1); center=weights.gather(1,I[:,None]); weights.scatter_(1,I[:,None],0.)
    return (weights@h+center*q)@vo
norm=lambda x:x*t.rsqrt((x*x).mean(-1,keepdim=True)+1.e-6)
U=m.unembed.T.contiguous(); f1=W['layers.1.first'].T.contiguous(); s1=W['layers.1.second'].T.contiguous()
def intervene(states,where,ctx,literal):
    h=norm(states)
    y=states+attention(h,where,ctx[0])+attention(h,where,ctx[1])
    w=norm(y+(norm(y)@f1).clamp_min_(0)@s1)
    raw=t.addmm(W['bias'][where],w,U).exp_()
    copies=attention(w,where,ctx[2]).exp_()
    raw.scatter_add_(1,literal.expand(len(w),-1),copies); raw[:,1]=0
    raw.log_().mul_(1/.85)
    return t.softmax(raw,dim=1)
# Stock forward for activations and natural probabilities. Rebuild residuals
# from stock attention+MLP caches, not from any D78 tensor.
def cache_for(input_ids):
    cache={}; lp=m.forward(input_ids,cache); lp[:,:,1]=-t.inf
    x=m.embed[input_ids]; saved=[]
    for layer in range(2):
        st=norm(x); a=cache[f'layers.{layer}.mlp']
        for j in range(2):
            name=f'layers.{layer}.heads.{j}'
            x=x+((cache[name]@st)@(W[name+'.o']@W[name+'.v']).T)
        if not layer:pre=norm(x)
        x=x+a@W[f'layers.{layer}.second'].T
        saved.append(x)
    return cache['layers.0.mlp'],pre,saved[0],norm(saved[1]),(lp/.85).softmax(-1)

def ctx_for(post,final):
    layer=norm(post)
    return context(0,layer),context(1,layer),context(2,final)

def measure(d):
    p=d.relu(); mass=p.sum(-1); top=p.argmax(-1); s=p.amax(-1)/mass
    w=(p.sort(dim=-1,descending=True).values.cumsum(-1)<(.9*mass)[...,None]).sum(-1)+1
    narrow=(mass>=.001)&((w<=10)|(s>=.5))
    return narrow,top,s,w,mass

columns=W['layers.0.second'].T.contiguous()
if not extra:
    selected=t.tensor([23,62,25,40]); hh=idx(hist); sums=z(len(selected),V); many=z(len(selected))
    for a in range(0,len(hist),40):
        cc=cache_for(hh[a:a+40])
        for j,(act,_,post,final,stock) in enumerate(zip(*cc)):
            u,where=(act[:,selected].T>.10*mx[selected,None]).nonzero(as_tuple=True)
            n=selected[u]; x=post[where]-act[where,n,None]*columns[n]; off=intervene(x,where,ctx_for(post,final),hh[a+j]); sums.index_add_(0,u,stock[where]-off); many+=u.bincount(minlength=4)
    for j,i in enumerate(selected.tolist()):
        _,y,s,w,mm=measure(sums[j]/many[j]); got=f'{int(many[j])},{show(y)},{s:.4f},{w},{mm:.5f}'
        assert got==','.join(prior[i][k] for k in ('own_moments','top_char','S1','W90','M'))
        note('D31 independent n'+str(i),got)

g=gen(78031); gauss=t.randn(H,20,H,dtype=F,generator=g); shift=1+t.randperm(H-1,generator=g)[:8]
donor=(shift[None,:]+t.arange(H)[:,None])%H
assert t.equal(donor,ref['donors']); base=t.cat((gauss,columns[donor]),dim=1)
base=base*(columns.norm(dim=1)[:,None,None]/base.norm(dim=-1,keepdim=True))
assert float((base.norm(dim=-1)-columns.norm(dim=1)[:,None]).abs().max())<1e-13
note('Independent controls: 20 Gaussian + 8 borrowed, shifts',shift.tolist())
# Full natural minus off for all, cross-check different Gaussian and borrowed
# directions for every neuron, all positions. Expanded run covers the rest.
named=[8,23,25,30,40,56,62,84,106,121]
controls=[]
for j in range(H):
    couple=[j%20+1,j%8+21]
    subset=list(range(1,29)) if j in named else couple
    controls.append([k for k in range(1,29) if (k not in subset if extra else k in subset)])
checkmask=t.zeros(H,29,dtype=t.bool)
for j,lis in enumerate(controls):checkmask[j,lis]=True
checkmask[:,0]=True
n_checked=int(checkmask.sum()); note('Writer directions checked in this pass including real:',n_checked)
assert float(mx.min())>0
acc=z(2,H,29,V); offsum=z(2,H,V); quarter=z(H,29,V); held=z(2,H,29,V); real=z(2,H,V,V); offgroup=z(2,H,V,V)
histogram=z(2,H,V); chunks=z(24,H,V); bcount=z(24,H); probs=z(H,3); bsums=[]; bj=[]; count=0; runs=0
naterr=0.; readerr=0.; errs={}
# Recompute the upper quartile cut from the independently obtained stock activations.
act,pre,post,final,stock=cache_for(ids); activation=act.reshape(-1,H)
assert t.equal(act,ref['act']) and (pre-ref['pre']).abs().max()<1.e-10
q=t.stack([t.quantile(col[col>.1*hi],.75) for col,hi in zip(activation.T,mx)])
assert t.equal(q,ref['qbar'])
flt=t.zeros(H,29,dtype=t.bool); flt[:,1:]=checkmask[:,1:]
# Fast indexing (j,k) for neuron j in control direction k.
probe=t.tensor([0]); offsets=t.tensor([len(x) for x in controls]); details=t.tensor([ls+[0]*(28-len(ls)) for ls in controls])
nqt=z(H); nsteps=len(ids)
for p in range(nsteps):
    inp=ids[p]; ctx=ctx_for(post[p],final[p]); side=int(p>=nsteps//2)
    neuron,site=(act[p].T>mx[:,None]*.10).nonzero(as_tuple=True); env=inp[site]; level=act[p,site,neuron]
    x=post[p,site]-columns[neuron]*level[:,None]; count+=len(site)
    replicate=intervene(post[p],axis,ctx,inp); naterr=max(naterr,float((replicate-stock[p]).abs().max()))
    dist=intervene(x,site,ctx,inp); d=stock[p,site]-dist
    if not extra:
        tag=neuron*V+env
        histogram[side].view(-1).add_(tag.bincount(minlength=H*V))
        real[side].view(-1,V).index_add_(0,tag,d); offgroup[side].view(-1,V).index_add_(0,tag,dist)
        chunks[p//10].index_add_(0,neuron,d); bcount[p//10]+=neuron.bincount(minlength=H)
        if side:bsums.append(d); bj.append(neuron)
    acc[side,:,0].index_add_(0,neuron,d); offsum[side].index_add_(0,neuron,dist)
    isq=level>=q[neuron]; quarter[:,0].index_add_(0,neuron[isq],d[isq]); nqt+=neuron[isq].bincount(minlength=H)
    row,col=flt[neuron].nonzero(as_tuple=True)
    runs+=len(row)
    for at in range(0,len(row),1500):
        row1=row[at:at+1500]; k=col[at:at+1500]; j=neuron[row1]; pos=site[row1]; cells=j*29+k
        v=x[row1]+base[j,k-1]*level[row1,None]
        delta=intervene(v,pos,ctx,inp)-dist[row1]
        acc[side].view(-1,V).index_add_(0,cells,delta)
        qmask=isq[row1]; quarter.view(-1,V).index_add_(0,cells[qmask],delta[qmask])
        omit=(inp[pos]==ref['cue'][j,1-side,k]); held[1-side].view(-1,V).index_add_(0,cells[omit],delta[omit])
    if p in [0,4,19] or (p+1)%40==0:note('poems',p+1,'firings',count,'control interventions',runs,'natural max error',naterr)
assert naterr<1e-9 and t.equal(nqt,ref['nq']); note('stock and independent sampler max abs error',naterr,'pre-MLP read max error',float((pre-ref['pre']).abs().max()))

def compare(key,v,w):
    err=float((v-w).abs().max()); errs[key]=err
    assert err<1e-9,(key,err)

compare('totals',acc[:,checkmask],ref['tot'].transpose(0,1)[:,checkmask]); compare('off',offsum,ref['off'].transpose(0,1)); compare('quarter',quarter[checkmask],ref['qtot'][checkmask]); compare('control_omit',held[:,flt],ref['omit'].transpose(0,1)[:,flt]); note('Max abs discrepancies in unnormalized sums:',errs)
if not extra:
    assert t.equal(histogram,ref['fire'].transpose(0,1)); compare('blocks',chunks,ref['blocks'].transpose(0,1)); assert t.equal(bcount,ref['bn'].T)
    note('Natural and off rerun all',count,'firings; control sums checked',runs,'interventions over',int(flt.sum()),'stand-ins. Block and firing counts OK.')
    nr=histogram.sum(-1); d=real.sum(2)/nr[:,:,None]; nn,y,_,_,_=measure(d); confirmed=nn.all(0)&(y[0]==y[1]); pooled=real.sum((0,2))/nr.sum(0)[:,None]; narrow,target,_,_,_=measure(pooled); signs=t.tensor([c in '。~，？！\n ' for c in m.vocab]); words=~signs[y[0]]
    for label,mask in [('A',nn[0]),('B',nn[1]),('pooled',narrow)]:note(label,'real narrow',int(mask.sum()),'/128; D02 broad',int(mask[broad].sum()),'/',int(broad.sum()))
    note('Narrow output frequencies',dict(collections.Counter(show(c) for c in target[narrow])))
    for a in [0,1]:
        b=1-a; rows=t.arange(H); effect=real[a,rows,:,y[a]]; cue=effect.argmax(-1); assert t.equal(cue,ref['cue'][:,a,0]); compare('cue_y'+str(a),effect,ref['cue_y'][:,a]); compare('test_y'+str(a),real[b,rows,:,y[a]],ref['test_y'][:,a]);compare('baseline_y'+str(a),offgroup[b,rows,:,y[a]],ref['baseline_y'][:,a]); compare('omit'+str(a),real[b,rows,cue],ref['omit'][:,a,0]); good=t.arange(V)[None,:]!=cue[:,None]; rem=(histogram[b]*good).sum(-1)
        r=(real[b]*good[:,:,None]).sum(1)/rem[:,None]; rest,lead,s1r,w90,mr=measure(r); kept=confirmed&(lead==y[a]); transfer=kept&rest&(rem>=50)
        note(('A→B','B→A')[a],'confirmed',int(confirmed.sum()),'min remainder',int(rem[confirmed].min()),'same top only',int(kept.sum()),'still narrow only',int((confirmed&rest).sum()),'both incl support',int(transfer.sum()),'word',int((transfer&words).sum()),'/',int((confirmed&words).sum()),'structure',int((transfer&~words).sum()),'/',int((confirmed&~words).sum()))
        note('same top but broad:', [f'n{j}' for j in (kept&~rest).nonzero().flatten().tolist()],'narrow with changed top:', [f'n{j}' for j in (confirmed&rest&~kept).nonzero().flatten().tolist()])
        for j in [8,23,56,106,121]:
            u,v=cue[j],y[a,j]; p0=offgroup[b,j,good[j],v].sum()/rem[j]; p1=p0+r[j,v]; pp=real[b,j,:,v]; note(f'n{j} {show(u)}→{show(v)}: {histogram[b,j,u]/nr[b,j]:.1%} moments, {pp[u]/pp.sum():.1%} of net, remaining {int(rem[j])}; off {p0:.3%} on {p1:.3%}, top {show(lead[j])} S1 {s1r[j]:.1%} W90 {w90[j]}, M {mr[j]:.5f}, transfer {bool(transfer[j])}')
        if a==0:remove=(nr[b]-rem).long(); remainder=rem
    del offgroup,real
    # Recreate the same seeded subsets retaining B sites, sorted by poem then position.
    ds=t.cat(bsums); tags=t.cat(bj); del bsums,bj
    g=gen(78071); rates=[]; trials=[]
    for j in range(H):
        b=ds[tags==j]; left=t.ones(100,len(b),dtype=F)
        if remove[j]>0:
            for i in range(100): left[i,t.randperm(len(b),generator=g)[:remove[j]]]=0.
        val=left@b; compare('random'+str(j),val,ref['null'][j]); nar,top,*_=measure(val/remainder[j]); rates.append(float((nar&(top==y[0,j])).double().mean())); trials.append(int((nar&(top==y[0,j])).sum()))
    for lab,ok in [('all',confirmed),('structure',confirmed&~words),('word',confirmed&words)]:
        sub=t.tensor(trials)[ok]; note('random deletion',lab, int(sub.sum()),'/',sub.numel()*100,f'{float(sub.double().mean()):.1f}%')
    note('Random-deletion sum max error',max(errs.values()))
    t.save(dict(blocks=chunks,counts=bcount,rates=t.tensor(rates,dtype=F),real=pooled,matched=checkmask),R/'own.pt')
note('Weights after',sha(wf),'design',sha(R/'PREREG.md')); assert sha(wf)==orig
note('INDEPENDENT KERNEL CHECK PASS')
