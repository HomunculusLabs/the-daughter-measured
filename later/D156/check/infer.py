"""Recompute D156 inference from released raw paired scores, not report functions.
Run with dpy. No code imports from producer. Torch/stdlib only.
"""
import sys
sys.dont_write_bytecode=True
from common_v import *
from collections import defaultdict,Counter
from statistics import median,quantiles
from random import Random
import torch

def matrix(x):return torch.tensor(x,dtype=torch.float64)
def iqr(x):
    low,high=torch.quantile(x,matrix([.25,.75]),dim=0);assert (high>low).all();return high-low
buckets=list(range(4,18,2))

def distances(bank,points,m):
    delta=points.unsqueeze(1)-bank[None,:,:2]
    if m=='J': return torch.linalg.vector_norm(delta/iqr(bank[:,:2]),dim=2)
    return delta[:,:,'VQ'.index(m)].abs()

def predict(bank,targets,m):
    d=distances(bank,targets,m); ranked=torch.argsort(d,dim=1,stable=True)[:,:60]
    return torch.quantile(bank[ranked,2],matrix([.025,.5,.975]),dim=1).T

def effect(v):
    # input order: D:V D:Q P:V P:Q. Two diagonal paths define the averaged contrasts.
    a,b,c,d=v.unbind(-1);u=d-a; w=c-b; g=(u+w)/2; s=(u-w)/2
    return torch.stack((g,s,g.abs()-s.abs(),a+d-b-c,u,c-a,d-b,b-a,d-c),-1)

def bandtext(k):return f'[{k},{k+2})'

def test_radius(bank,reference,queries):
    # fifth order statistic; compute empirical upper-tail ranks by insertion point
    radii=torch.kthvalue(distances(bank,torch.cat((reference,queries)), 'J'),5,dim=1).values
    n=len(reference); ordered=torch.sort(radii[:n]).values
    bigger=n-torch.searchsorted(ordered,radii[n:])
    return (bigger.double()+1)/(n+1)

def check():
    torch.set_num_threads(1)
    out=(A/'output.txt').read_text(); lines=out.splitlines()
    def hit(needle):
        if needle not in out:raise AssertionError(needle)
        print(needle)
    observed=json.loads((A/'observed.json').read_text());x=matrix([observed['obs']]);gap=observed['gap']
    rows=tsv(A/'worlds.tsv'); keys={};hashes=set(); raw=defaultdict(list)
    for r in rows:
        f,s,b,n,a=r['family'],r['split'],int(r['bin']),int(r['rep']),r['arm']
        assert f in 'DPU' and s in ('test','fit') and b in buckets and a in ('natural','low','high')
        assert (s!='fit' or (f!='U' and a=='natural')) and (a=='natural' or f!='U')
        size=96 if s=='fit' else 80 if a=='natural' else 40
        key=(f,s,b,n,a); assert key not in keys and 0<=n<size
        assert float(r['G'])==100*(int(r['B'])+int(r['C']))/N and b<=float(r['G'])<b+2
        keys[key]=r
        if a=='natural':
            assert r['order_counts_hash'] not in hashes;hashes.add(r['order_counts_hash'])
        raw[f,s,a].append([float(r[k]) for k in ['V','Q','G','r','bin','rep','T']])
    assert len(keys)==4144 and len(hashes)==3024
    panel={k:matrix(block) for k,block in raw.items()}
    cal={s:panel[s,'fit','natural'] for s in 'DP'}
    for (f,s,a),m in panel.items():
        assert m.isfinite().all(); assert Counter(m[:,4].tolist())=={k:96 if s=='fit' else (40 if a!='natural' else 80) for k in buckets}
        if a=='natural' and s=='test':
            err=(m[:,2]-m[:,2]*N/m[:,6]).abs().max().item()
            hit(f'{f} {int(m[:,6].min())} {int(m[:,6].max())} {err:.5f}')
    # Jointly retain both metrics within each bootstrap unit.
    real=[]; boot=[];rng=Random(1562791)
    for f,ref in cal.items():
        for metric in 'VQJ':
            l,med,h=predict(ref,x,metric)[0].tolist()
            hit(f'{f}:{metric} {med:.2f}% [{l:.2f}, {h:.2f}] (median {med:.6f})')
            if metric!='J':real.append(med)
    # stratified bootstrap via flat uniforms (same PRNG as choices with replacement)
    z=matrix([rng.random() for _ in range(1000*2*7*96)]).reshape(1000,2,7,96)
    ids=(96*z).long()+torch.arange(7)[None,None,:,None]*96
    for j,f in enumerate('DP'):
        bank=cal[f];canonical=bank[bank[:,4].argsort(stable=True)]
        worlds=canonical[ids[:,j].flatten(1)]
        for axis in (0,1):
            best=(worlds[:,:,axis]-x[0,axis]).abs().argsort(dim=1,stable=True)[:,:60]
            boot.append(torch.quantile(worlds[:,:,2].gather(1,best),.5,dim=1))
    actual=effect(matrix(real));sim=effect(torch.stack(boot,dim=1));lower,upper=torch.quantile(sim,matrix([.025,.975]),dim=0)
    tags=['generation (P-D)','statistic (Q-V)','dominance |gen|-|stat|','interaction','P:Q minus D:V','P-D at V','P-D at Q','Q-V on D','Q-V on P']
    for j,tag in enumerate(tags): hit(f'{tag}: {actual[j]:+.2f} pp [{lower[j]:+.2f}, {upper[j]:+.2f}]')
    assert upper[2]<0
    hit(f'Archived raw median difference {gap:+.2f} pp, minus matched diagonal = {gap-actual[4]:+.2f} pp')
    print('1000 bootstrap draws; larger lever statistic.')
    pred=tsv(A/'predictions.tsv');saved={(a['source'],a['arm'],int(a['bin']),int(a['rep']),a['cal'],a['measure']):a for a in pred};assert len(saved)==len(pred)
    failures=Counter();nrows=Counter(); worst=0;est={};real_cov={}
    for (src,split,arm),scored in panel.items():
        if split!='test':continue
        truth=scored[:,2]; core=(scored[:,4]>4)&(scored[:,4]<16)
        for f in 'DP':
            for how in 'VQJ':
                results=predict(cal[f],scored[:,:2],how)
                lo,middle,hi=results.T;est[src,arm,f,how]=middle
                count=(truth>=lo)&(truth<=hi)
                for a,y,z,ok in zip(scored.tolist(),truth.tolist(),results.tolist(),count.tolist()):
                    checkrow=saved.pop((src,arm,int(a[4]),int(a[5]),f,how))
                    assert ok==bool(int(checkrow['covered'])) and float(checkrow['truth'])==y
                    worst=max(worst,*(abs(value-float(checkrow[name])) for value,name in zip(z,('lo','median','hi'))))
                num=int(count.sum());den=len(truth); err=middle-truth
                bias=median(err.tolist());absmed=median(err.abs().tolist());width=median((hi-lo).tolist())
                ok=num/den>=.85 and absmed<=2 and abs(bias)<=1.5 and width<=8
                nrows[arm,how]+=1;failures[arm,how]+=not ok;real_cov[src,arm,f,how]=num/den
                prefix=f'{arm} {f}->{src} {how} {num}/{den} {100*num/den:.1f}%'
                suffix=f'bias {bias:+.2f} MdAE {absmed:.2f} width {width:.2f} interior {100*int(count[core].sum())/int(core.sum()):.1f}% edge {100*int(count[~core].sum())/int((~core).sum()):.1f}% '+('pass' if ok else 'FAIL')
                got=[q for q in lines if q.startswith(prefix) and q.endswith(suffix)]; assert len(got)==1,(prefix,suffix)
                print(prefix,suffix)
    assert not saved and worst<1e-10
    print('All prediction rows',len(pred),'max abs endpoint error',worst,'cells',sum(nrows.values()),'failures',failures)
    passing=[c for c in 'VQJ' if not failures['natural',c]];assert passing==['J']
    assert all(failures[a,c]==nrows[a,c] for a in ('low','high') for c in 'VQJ')
    for f in 'DPU':
        shifts=effect(torch.stack([est[f,'natural',src,h] for src in 'DP' for h in 'VQ'],dim=1))
        hit(f+' '+' '.join(f'{tag} {median(vals.tolist()):+.2f}' for tag,vals in zip(['P-D','Q-V','abs diff','interaction','diagonal'],shifts.T)))
    # Independent power check: does the original inverse still pass after destroying score/size correspondence?
    print('Verifier-only negative control: 99 permutations of G on unmodified test draws per family. Fixed joint ranges; not additional worlds.')
    r=Random(156511)
    for src in 'DPU':
        m=panel[src,'test','natural'];n=len(m)
        truth=m[matrix([r.sample(range(n),n) for _ in range(99)]).long(),2]
        for f in 'DP':
            l,md,h=predict(cal[f],m[:,:2],'J').T
            frac=((l<=truth)&(truth<=h)).double().mean(1);err=torch.quantile((md-truth).abs(),.5,dim=1)
            print(f'{f}->{src}: max shuffled cover {max(frac):.4f}, min shuffled MdAE {min(err):.4f}, paired observed coverage {real_cov[src,"natural",f,"J"]:.4f}')
    # Forward compatibility. Separate tests per stratum. Never calibrate an inverse on U.
    pools={};accepted=defaultdict(set);far_ok=True
    for f in 'DPU':
        test=panel[f,'test','natural']
        if f=='U':ref=test[test[:,5]<40]; test=test[test[:,5]>=40]
        else:ref=cal[f]
        for b in buckets:
            pools[f,b]=torch.cat([z[z[:,4]==b,:2] for z in ([panel[f,'test','natural']] if f=='U' else (ref,test))])
        for strat in (['all'] if f=='U' else ['all','r<0.50','r>=0.50']):
            def subset(z,k):
                mask=z[:,4]==k
                if strat!='all':mask&=(z[:,3]<.5) if strat=='r<0.50' else (z[:,3]>=.5)
                return z[mask,:2]
            for b in buckets:
                train=subset(ref,b);evaluate=subset(test,b)
                tag=f'{f} {strat} {bandtext(b)} {len(train)}/{len(evaluate)}'
                if min(len(train),len(evaluate))<20:hit(tag+' sparse');continue
                p=test_radius(train,evaluate,x)[0].item();suffix=f'p={p:.5f} '+('IN' if p>.05 else 'out')
                print(tag,suffix);assert any(row.startswith(tag+' ') and row.endswith(suffix) for row in lines)
                if p>.05:accepted[f,strat].add(b)
                if strat=='all' and b in (4,16):
                    other=20-b;remote=subset(test,other);passes=int((test_radius(train,evaluate,remote)>.05).sum())
                    hit(f'{f} far-bin confusion: {bandtext(other)} accepted by {bandtext(b)}: {passes}/{len(remote)}')
                    if f!='U':far_ok &= passes/len(remote)<.20
    joint=set.intersection(*(accepted[f,'all'] for f in 'DPU'))
    print('Forward common DPU',sorted(joint),'far controls pass',far_ok)
    for cut in ('all','r<0.50','r>=0.50'):print('D/P common',cut,sorted(accepted['D',cut]&accepted['P',cut]))
    assert not joint and far_ok
    # Paired cancellation gates and all per-bin contrasts.
    for f in 'DP':
        data=[panel[f,'test',a] for a in ('low','natural','high')];data[1]=data[1][data[1][:,5]<40]
        assert all(torch.equal(t[:,4:6],data[0][:,4:6]) and torch.equal(t[:,2],data[0][:,2]) for t in data)
        for b in [None]+buckets:
            z=[p if b is None else p[p[:,4]==b] for p in data];shifts=z[2]-z[0];count=len(shifts)
            hdr=f'{f} '+('all' if b is None else bandtext(b))+f' {count} medians low / natural / high';start=lines.index(hdr)
            if b is None:print(hdr)
            for j,(name,axis) in enumerate(zip('RVQ',(3,0,1))):
                d=shifts[:,axis]; md=median(d.tolist());n=int((d<0).sum()); vals=' '.join(f'{median(t[:,axis].tolist()):.5f}' for t in z)
                line=f'  {name} {vals} paired median high-low {md:+.5f}; decreased {n}/{count}'
                assert lines[start+1+j].startswith(line)
                if b is None:print(line);assert (md>=.2 if name=='R' else md<0)
    # Post hoc diagnostic from existing splits.
    for f in 'DPU':
        a=panel[f,'test','natural']
        for j in (0,1):
            subset=a[(a[:,j]-x[0,j]).abs().argsort(stable=True)[:60],1-j]; k=int((subset>=x[0,1-j]).sum());l,md,h=torch.quantile(subset,matrix([.025,.5,.975]))
            hit(f'{f} nearby {"VQ"[j]} -> {"QV"[j]} median {md:.5f} [{l:.5f}, {h:.5f}] at least observed {k}/60')
    r=Random(1562794);s=Counter()
    for _ in range(200):
        which={f:set() for f in 'DPU'}
        for (f,b),values in pools.items():
            i=40 if f=='U' else 96
            z=values[r.sample(range(len(values)),len(values))]
            if test_radius(z[:i],z[i:],x).item()>.05:which[f].add(b);s[f,b]+=1
        for f in which:s[f]+=bool(which[f])
        s['DP']+=bool(which['D']&which['P']);s['DPU']+=bool(which['D']&which['P']&which['U'])
    for f in 'DPU':hit(f+' '+' '.join(f'{bandtext(b)} {s[f,b]}/200' for b in buckets)+f' any bin {s[f]}/200')
    hit(f'Any common G bin accepted across D,P: {s["DP"]}/200; D,P,U: {s["DPU"]}/200')
    print('Gate results: STATISTIC; cancellation SUPPORTED; inverse only',passing,'natural transfer',bool(passing and joint and far_ok),'stress methods none. REFUTED.')
if __name__=='__main__':save('inference.txt',check)
