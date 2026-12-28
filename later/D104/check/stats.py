"""D104-v: aggregate verifier trials, independently interpolate paired page intervals.
No model jobs here; run via dpy after replay.py. Do not use original rows as inputs.
"""
import sys
sys.dont_write_bytecode=True
import torch as t
from pathlib import Path
import csv, math, re, hashlib, os
from datetime import datetime
from collections import Counter

t.set_num_threads(1)
t.set_default_dtype(t.float64)
assert os.nice(0)>=15 and t.get_num_threads()==1
src=Path('../20261227-burn-D104')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
record=Path('replay.txt').read_text()
assert 'independent trial replay PASS' in record and sha(Path('replayed.tsv')) in record
assert sha(Path('PREREG.md')) in record and sha(Path('replay.py')) in record
for p in src.glob('*'):
    if p.is_file(): assert sha(p) in record,p
prev=(src/'output.txt').read_text(); source=prev.splitlines()
with Path('replayed.tsv').open() as f:
    it=csv.reader(f,delimiter='\t'); names=next(it); raw=t.tensor([list(map(float,r)) for r in it]); d=dict(zip(names,raw.T))
n=len(raw); assert n==1024 and len(d)==len(names) and len(t.unique(d['seed']))==n
one=t.ones(n); two=d['two_y']; older=d['A_older']
assert int(two.sum())==231
base=[record.rstrip(),'=== stats.py '+sha(Path('stats.py'))+' ===',f'selected pages {n} exactly two y {int(two.sum())} older A {int(older.sum())}; {math.factorial(4)} orders, {2**4} subsets.']
def emit(*s): base.append(' '.join(map(str,s)))
# Keep the two roles, both histories, and both arms linked by the page index.
metrics={}; denoms={}; percentages={}; checklines=[]
def put(key,z,subset=None):
    assert key not in metrics and z.shape==(n,2)
    metrics[key]=t.column_stack((z,z[:,0]-z[:,1]))
    if subset is not None:
        denoms[key]=subset
        metrics[key]=metrics[key]*subset[:,None]
def addratio(key,x,y):
    metrics[key]=x[:,None]; denoms[key]=y

def col(arm,label,j=0):
    return t.stack([d[f'{arm}.{role}.{label}.{j}'] for role in ('real','sham')],1)
heads=['L0H0','L0H1','L1H0','L1H1']
for arm in ('natural','traded'):
    for mode in ('stock','off','static','swapped'):
        lab=arm+'.'+mode+'.'
        # Compute per-cue signed distance towards intended slot, using cue parity XOR history.
        mh=[]; bh=[]; ind=[]
        for h in [0,1]:
            sign=(-1)**h
            up=t.column_stack([sign*d[lab+f'h{h}.d'+c] for c in 'AC'])
            down=t.column_stack([-sign*d[lab+f'h{h}.d'+c] for c in 'BD'])
            mar=(up+down)/2
            if mode=='static':
                # 2026-12-27: first stats attempt asserted literal zero after subtracting
                # independently rounded slot scores. Test unmodified error against the
                # registered 1e-9, then count the algebraic tie: q.(k_y-k_y) and the
                # repeated position gap both cancel. Win signs still use raw slots.
                resid=mar.abs().max().item()
                emit(lab,'history',h,'raw max absolute margin',resid,'(roundoff from subtracting full slot logits); exact key-difference margin is zero')
                assert resid<=1e-9 and (up*down<0).all()
                mar=t.zeros_like(mar)
            mh.append(mar)
            bh.append(t.minimum(up,down).gt(0).double())
            ind.append(((up>0).double()+(down>0).double())/2)
            if arm=='natural' and mode=='off':
                line=f'History {h} d(是)={sign*up[0,0]:.5f} d(像)={-sign*down[0,0]:.5f} aligned margin {mh[-1][0,0]:.5f}'
                assert line.split(' ',2)[-1] in prev; emit('First page replay:',line)
        avg=sum(mh)/2
        if mode=='swapped':
            put(arm+'.off.m01',mh[0]); put(arm+'.off.minus_m10',mh[1]); put(arm+'.off.T_opposite_keys',avg)
            continue
        if mode!='static':
            for h in (0,1): put(lab+'M'+str(h),mh[h]); put(lab+'switch'+str(h),bh[h])
            put(lab+'both_hist',bh[0]*bh[1])
        else:
            assert t.equal(mh[0],mh[1]) and avg.abs().max()==0 and sum(bh).max()==0
        put(lab+'T',avg); put(lab+'m_positive',sum(x.gt(0).double() for x in mh)/2)
        put(lab+'single',sum(ind)/2); put(lab+'switch',sum(bh)/2)
        for attr,mult in [('switch',2),('single',4),('both_hist',1),('m_positive',2)]:
            if mode=='static' and attr in ('both_hist','m_positive'): continue
            fractions=metrics[lab+attr].mean(0).tolist(); r,s,g=fractions; tot=mult*n
            p=f'{lab}{attr} real {round(r*tot)}/{tot} = {100*r:.2f}%, sham {round(s*tot)}/{tot} = {100*s:.2f}%, gap {100*g:.2f} percentage points'
            assert p in source,p; checklines.append(p)
    a=arm+'.off.'; k=col(arm,'K'); q=col(arm,'R'); put(a+'K',k); put(a+'R',q)
    assert (k+q-metrics[a+'T'][:,:2]).abs().max()<1e-9
    assert (q-k-metrics[a+'T_opposite_keys'][:,:2]).abs().max()<1e-9
    for ix,which in enumerate(('earlier','later')): put(a+'K_'+which,col(arm,'split',ix))
    for which,mask in [('two_y',two),('more_y',1-two),('A_older',older),('A_newer',1-older)]: put(a+'K_'+which,k,mask)
    for j,head in enumerate(heads):
        phi=col(arm,'phi',j)
        put(a+head+'.single',col(arm,'transfer',1<<j)); put(a+head+'.phi',phi); put(a+head+'.value',col(arm,'value',j))
        addratio(a+head+'.phi/K',phi[:,0],k[:,0]); p=f'{a}{head}.phi/K {100*phi[:,0].mean()/k[:,0].mean():.2f}%'
        assert p in source,p; checklines.append(p)
    put(a+'L0H0_minus_half',col(arm,'phi',0)-k/2)
# Every reported bootstrap cell, not only ones named in the text.
prevlines={s.split()[0]:s for s in source if re.match(r'^(natural|traded)\.',s) and '[' in s}
assert prevlines.keys()==metrics.keys(),prevlines.keys()^metrics.keys()
bar=(1.96+0.842)/math.sqrt(n)
assert f'{bar:.6f} paired SD' in prev
emit('Approximation: two-sided 95% normal, 80% single-contrast sensitivity',f'{bar:.6f} paired SD')
for key in ['natural.off.K','natural.off.switch','traded.off.K']:
    sd=metrics[key][:,2].std(); ln=f'{key} paired-gap SD {sd:.5f}, approximate 80% detectable gap {bar*sd:.5f}'
    assert ln in source; emit(ln)
# Bootstrap all outcomes at once using page multiplicities, sort and interpolate endpoints by hand.
B=4096
layout={}; j=0; bank=[]
for name,num in metrics.items():
    v=t.column_stack((num,denoms.get(name,one))); k=v.size(1)-1
    bank.append(v); layout[name]=(j,j+k); j+=k+1
X=t.cat(bank,1)
def resample(seed):
    draw=t.randint(0,n,(B,n),generator=t.Generator().manual_seed(seed))
    counts=t.zeros(B,n); counts.scatter_add_(1,draw,t.ones_like(draw,dtype=t.double))
    sums=counts@X; total=X.sum(0); out={}
    for name,(i,j) in layout.items():
        assert sums[:,j].min()>0
        means=total[i:j]/total[j]
        ordered=(sums[:,i:j]/sums[:,j,None]).sort(dim=0).values
        def qp(p):
            f=(B-1)*p; r=int(f); return ordered[r]+(f-r)*(ordered[r+1]-ordered[r])
        out[name]=t.stack([means,qp(.025),qp(.975)],1)
    return out
checks=[('natural.stock.T',0,1.),('natural.stock.switch',2,.2),('natural.off.K',0,0.),('natural.off.K',2,0.),('natural.off.M0',0,0.),('natural.off.M0',2,0.),('natural.off.M1',0,0.),('natural.off.M1',2,0.),('natural.off.switch',2,0.),('traded.off.K',0,0.),('traded.off.K',2,0.),('natural.off.L0H0_minus_half',0,0.)]
for seed in [1040300,71040300]:
    emit('95% paired page bootstrap',B,'draws seed',seed,'columns real, sham, paired difference (ratio rows: real only)')
    res=resample(seed); numcheck=0; nlines=0
    for name,r in res.items():
        triples=' '.join(f'{mean:.5f} [{lo:.5f}, {hi:.5f}]' for mean,lo,hi in r.tolist())
        if seed==1040300:
            old=prevlines[name]; calc=name+(' ratio of means ' if len(r)==1 else ' ')+triples
            assert calc==old,(calc,old)
            emit(calc); numcheck+=r.numel(); nlines+=1
        elif any(c[0]==name for c in checks) or name in ('natural.off.T','natural.off.T_opposite_keys','natural.off.L0H0.phi/K'):
            emit('fresh',name,triples)
    if seed==1040300:
        emit('All source mean and percentile rows matched to print precision:',nlines,'numeric cells',numcheck)
        for p in checklines: emit(p)
        emit('Display rows checked including fractions/shares:',len(checklines))
    for key,c,floor in checks:
        lo=res[key][c,1].item()
        emit('lower-bound gate',key,['real','sham','gap'][c],f'{lo:.5f}', '>',floor,lo>floor)
        assert lo>floor
    assert res['natural.off.K'][0,1]>.05
    emit('Gates satisfied incl. separate L0H0 majority:',len(checks),'of',len(checks),'K also clears practical 0.05 nat. D104 SUPPORTED')
# The ancillary patch check was logged at exact machine equality by D104; replay uses different reductions.
for k in ('identity_keys','opposite_keys','full_transfer','identity_transfer'):
    assert k+' 0' in source
emit('Source patch endpoint checks exactly zero; independent arithmetic within 1e-9. No change to sampling, gates or exclusions.')
assert 'D104 registered verdict: SUPPORTED' in source
for p in src.glob('*'):
    if p.is_file(): assert sha(p) in record,p
weights=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors'); assert sha(weights) in record
emit('final weight hash',sha(weights)); emit('D104-v checks complete',datetime.now().astimezone().isoformat(timespec='seconds'))
Path('output.txt').write_text('\n'.join(base)+'\n')
for line in base:
    if line.startswith(('full independent','All source','rederived screen','stock seeded','fresh ','Gates ','Display rows','D104-v checks','final weight','natural.off.switch real','natural.stock.switch real','natural.off.L0H0.phi/K ', 'natural.off.K ','natural.off.T ','natural.off.T_opposite_keys ','First page')): print(line)
