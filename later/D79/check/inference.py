"""D79-v: paired poem bootstrap on replay.py's results; dpy inference.py.
Compares every printed estimate and bootstrap interval, not just headlines.
Also derives the cluster-linearized standard errors with no resampling.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from hashlib import sha256
import time, math, re, os
import torch as t
t.set_num_threads(1)
t.set_default_dtype(t.float64)
run=Path.cwd(); assert run.name=='20261225-burn-D79-v'
source=run.parent/'20261225-burn-D79'
log=(source/'output.txt').read_text()
assert sha256(log.encode()).hexdigest()=='5d0e9b147545cbaca6c653c02b4c8135eeb8b95274f64f67525a02d3666eef87'
weight=Path.home()/'Projects/daughter-eim1/weights/daughter-eim1/model.safetensors'
def sha(f): return sha256(Path(f).read_bytes()).hexdigest()
def say(*args):
    print(*args,flush=True)
    with open('output.txt','a',encoding='utf-8') as f: print(*args,file=f)

def run_set(name,N,seed):
    print(name,'start',flush=True)
    d=t.load(name+'-redo.pt',map_location='cpu',weights_only=True)
    assert all(t.isfinite(a).all() for a in d.values())
    main=name=='main'; spec=log.split('=== '+name+' |',1)[1].split('=== warm |' if main else '=== Direct matched',1)[0]
    assert len(d['pid'].unique())==d['first'].sum()
    # Independent grouping using bincount. Empty poems have zero numerator AND zero denominator.
    g=d['pid']; count=t.ones(len(g)); sums={}
    for n,raw in d.items():
        if n not in ('seed','pid','first','wrote','t'): sums[n]=raw.double()
    sums['mass']=count
    for prefix,eligible in [('first',d['first']),('later',~d['first'])]:
        for k in ['mass','C','T','U','R','K','H']:
            sums[prefix+'_'+k]=eligible*sums[k]
    cluster={k:t.bincount(g,weights=a,minlength=N) for k,a in sums.items()}
    cols=t.stack(list(cluster.values()),dim=1)
    assert cols.shape==(N,len(cluster))
    gen=t.Generator().manual_seed(seed)
    # Histograms of draws, not a single flattened set of events. Counts in every
    # row sum to N. Exactly the registered random integer stream, in blocks of 20.
    runs=[cols.sum(0,keepdim=True)]; block=20
    shifts=N*t.arange(block)[:,None]
    for j in range(0,4000,block):
        drawn=t.randint(0,N,(block*N,),generator=gen).view(block,N)
        mult=t.bincount((drawn+shifts).ravel(),minlength=N*block).view(block,N)
        assert (mult.sum(dim=1)==N).all()
        runs.append(mult.double()@cols)
    raw=dict(zip(cluster,t.cat(runs,dim=0).T))
    z={}
    for k in raw:
        prefix='first_' if k.startswith('first_') else ('later_' if k.startswith('later_') else '')
        denom=raw[prefix+'mass']
        assert denom.min()>0
        z[k]=raw[k]/denom
    for key in ['first','later']: assert f'{key} n {int(raw[key+"_mass"][0])}\n' in spec
    T=z['T'];U=z['U'];R=z['R'];K=z['K'];H=z['H']
    # Reconstruct derived rows as well as the columns of the event table.
    z['H / receiver U']=H; z['K minus R']=K-R
    z['activation shift rel %']=100*(z['a64C']-z['a64D'])/z['a64C']
    if main:
        z['10% of T']=T/10
        z['R - 0.10 T']=R-T/10
        z['K - 0.10 T']=K-T/10
        z['phi_residual - phi_MLP']=z['phi_residual']-z['phi_MLP']
        z['Detectability on D: full n64 removal / bar']=z['U_dirty']*10/T
    def trip(x):
        # empirical linear interpolation, without torch.quantile
        b=t.sort(x[1:]).values
        def at(p):
            ix=(len(b)-1)*p; l=int(ix); return b[l]+(ix-l)*(b[l+1]-b[l])
        return t.stack([x[0],at(.025),at(.975)])
    def match(x,text):
        a=trip(x)
        assert len(text)==3 and all('.' in s for s in text)
        val=[format(float(v),'.'+str(len(s.split('.')[1]))+'f') for v,s in zip(a,text)]
        assert val==[s.removeprefix('+') for s in text],(name,key,val,text)
    def fmt(x,p):
        q=trip(x).tolist(); return f'{q[0]:+.{p}f} [{q[1]:+.{p}f}, {q[2]:+.{p}f}]'
    seen=set(); nm=0; intervals=0
    for line in spec.splitlines():
        if '[' not in line: continue
        start=re.search(r' [+-]?\d+\.\d+ \[',line);assert start,line
        key=line[:start.start()].strip();assert key in z,key
        data=re.findall(r'[+-]?\d+\.\d+',line[start.start():]); n=len(data)
        x=z[key]; pp=line.endswith(' pp')
        match(100*x if pp else x,data[:3]); nm+=1;intervals+=1;seen.add(key)
        if 'share %' in line:
            if key=='H / receiver U': base=U
            elif key.startswith('first_'): base=z['first_T']
            elif key.startswith('later_'): base=z['later_T']
            elif key.endswith('_half'): base=z['T_half']
            else: base=T
            match(100*x/base,data[3:]);intervals+=1
        else: assert n==3,line
    assert set(z)-seen=={'mass','first_mass','later_mass'},set(z)-seen
    say(f'{name} 4000 paired draws seed {seed} across {N} whole poems including zero-hit poems; all {nm} interval lines / {intervals} triplets reproduced (point + both 95% bounds incl shares and pp).')
    for k in ['T','U','R','K','H','bypass']+(['R - 0.10 T','K - 0.10 T','U_dirty','H_trio','H_now','K_direct_split','K_heads_split'] if main else []):
        say(name,k,fmt(z[k],6),f' = {fmt(100*z[k],4)} pp',('share % '+fmt(100*z[k]/T,3)) if k not in ('T','U','U_dirty') else '')
    for k in ['first_H','later_H']+(['H_51','H_117','H_half','H_all','phi_residual','phi_attention','phi_MLP'] if main else []):
        denom=z['T_half'] if k=='H_half' else (z[k[:-1]+'T'] if k in ('first_H','later_H') else T)
        say(name,k,'share %',fmt(100*z[k]/denom,3))
    # Alternative cluster sandwich: ratio-of-totals influence at poem level.
    def sandwich(label,top,bottom):
        beta=top.sum()/bottom.sum()
        resid=top-beta*bottom
        se=t.linalg.vector_norm(resid)*math.sqrt(len(top)/(len(top)-1))/bottom.sum()
        say(name,'poem-cluster linearization',label,f'mean={beta:+.9f} SE={se:.9f} normal 95% [{beta-1.959964*se:+.9f}, {beta+1.959964*se:+.9f}]')
        return beta,se
    theta,se=sandwich('H/T %',100*cluster['H'],cluster['T'])
    assert abs(theta-trip(100*H/T)[0])<1e-10
    if main:
        solitary=min(trip(T)[1],trip(U)[1])>.020
        positive=min(trip(R)[1],trip(K)[1])>0
        fails=max(trip(R-T/10)[2],trip(K-T/10)[2])<0
        w=trip(R)[2]-trip(R)[1]; y=trip(K)[2]-trip(K)[1]
        assert f'Interval widths R, K vs 10% point bar: {w:.6f} {y:.6f} {T[0]/10:.6f}' in spec
        say('D79 independent decision: standalone 95% lower bounds >0.020',bool(solitary),'both positive lower bounds',bool(positive),'both 95% upper bounds below material threshold after subtracting 0.10 T',bool(fails))
        assert solitary and positive and fails
        say('REFUTED as material; positive relay. Bar',fmt(T/10,6),'R and K interval widths',f'{w:.6f} {y:.6f}','full receiver removal / bar',fmt(10*z['U_dirty']/T,3))
        for k in ['R','K']:
            estimate,err=sandwich(k+' minus bar',cluster[k]-cluster['T']/10,cluster['mass'])
            assert estimate+1.96*err<0
            mu,se=sandwich(k,cluster[k],cluster['mass'])
            assert mu-1.96*se>0
            say('power check',k,'bar / SE',f'{T[0]/10/se:.3f}','distance to bar / contrast SE',f'{-estimate/err:.3f}')
        # Material positive-control-like effect: exactly same estimator, three coordinates.
        assert min(trip(z[k]-T/10)[1] for k in ('R_trio','K_trio'))>0
        say('Three-neuron exchange, same pipeline, clears both contrasts:',fmt(z['R_trio']-.10*T,6),fmt(z['K_trio']-.10*T,6),'secondary only')
        say('Opposing cancellation check signed mean and absolute mean',fmt(H,6),fmt(z['H_abs'],6),'H<0 frequency (1e-12 dead band)',fmt(z['H_neg'],6))
        assert 'D79 material two-step circuit: REFUTED | direction: positive relay' in spec
    return len(g)

def main():
    assert sha(weight)=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    say('D79-v independent statistical replay',sha(__file__), 'threads',t.get_num_threads(),'nice',os.nice(0))
    n=run_set('main',20000,79025)+run_set('warm',10000,79026)
    say('Total main + warm events cross-checked',n)
    assert sha(source/'PREREG.md') in log and sha(source/'analyze.py') in log
    assert sha('PREREG.md')=='ac940dab0c7e12b623f7b544c47445b04212680016640a6b2a36e4300c742fbe'
    assert log.count(sha(weight))==2
    say('Weight after stats',sha(weight),'D79-v inference PASS')
if __name__=='__main__': main()
