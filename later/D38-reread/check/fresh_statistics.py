"""Independent calculations on the raw joins from fresh_data.py, never the reported table as input to the tests.
Use dpy fresh_statistics.py. output.txt of the reread is solely the comparator. Verification diagnostics are not extra preregistered tests.
"""
import sys
sys.dont_write_bytecode=True
from collections import defaultdict,Counter
from pathlib import Path
from fractions import Fraction
from contextlib import redirect_stdout
import re, math,statistics,json,hashlib
import torch as T
T.set_num_threads(1)
T.set_default_dtype(T.float64)
root=Path('../20261225-burn-D38-reread')
report=(root/'output.txt').read_text().splitlines()
raw=list(json.loads(Path('fresh_rows.json').read_text()).values())
B=10_000
checks=Counter()

def probe(ln,s):
    assert s in report[ln-1],(ln,s,report[ln-1]); checks['exact']+=1

def ci(v):
    assert len(v)==B and v.isfinite().all()
    return v.kthvalue(B//40+1).values.item(),v.kthvalue(B-B//40).values.item()

def triple(ln,which,x,v):
    spans=re.findall(r'([+-]?\d+\.\d+) \[([+-]?\d+\.\d+), ([+-]?\d+\.\d+)\]',report[ln-1]); p=(float(x),*ci(v)); rep=spans[which]
    assert all(abs(u-float(w))<=0.000500001 for u,w in zip(p,rep)),(ln,which,p,rep)
    checks['triple']+=1
    return '{} [{}, {}]'.format(*rep)

def rng(seed=0): return T.Generator().manual_seed(seed)

def sample(n): return T.randint(0,n,(B,n),generator=rng())

def threshold_k(s):
    # Total absolute distance decomposes into disagreements at the two cumulative thresholds.
    n,l0,l1,r0,r1,loss=s.unbind(-1)
    den=(n-l0)*r0+l0*(n-r0)+(n-l1)*r1+l1*(n-r1)
    return 1-loss*n/den,1-((l0-r0).abs()+(l1-r1).abs())*n/den,den

def agreement(q,sub,ids,take):
    start=[46,58,120,200][q]; n=len(sub); count=Counter((r['opus'],r['astra']) for r in sub)
    matrix=[[count[i,j] for j in range(3)] for i in range(3)];probe(start,str(matrix))
    features=T.zeros(len(ids),6)
    for r in sub:
        a,b=r['opus'],r['astra']; features[ids.index(r['seed'])]+=T.tensor([1,a>0,a>1,b>0,b>1,abs(a-b)])
    k,ceiling,den=threshold_k(features.sum(0)); sims=threshold_k(features[take].sum(1))[0]
    text=triple(start+1,0,k,sims); exact=sum(count[i,i] for i in range(3)); sev=count[0,2]+count[2,0];binary=n-sum(c for (a,b),c in count.items() if (a==2)!=(b==2))
    for st in (f'exact {exact}/{n}',f'0<->2 {sev}/{n}',f'good/not agreement {binary}/{n}'):probe(start+1,st)
    orig=sum(r['opus']==2 for r in sub); new=sum(r['astra']==2 for r in sub)
    higher=sum(r['astra']>r['opus'] for r in sub);lower=sum(r['astra']<r['opus'] for r in sub)
    for st in (f'Opus good {orig}/{n}',f'Astra good {new}/{n}',f'higher {higher}/{n}',f'lower {lower}/{n}'): probe(start+3,st)
    joint=[r for r in sub if max(r['opus'],r['astra'])<2]; same=sum(r['why0']==r['why1'] for r in joint)
    probe(start+6,f'{same}/{len(joint)}'); probe(start+(10 if q==0 else 7),f'maximum linear kappa {ceiling:.3f}')
    print('A',q,'matrix',matrix,'exact',f'{exact}/{n}','kappa',text,'max',f'{ceiling:.3f}','good Opus / Astra',f'{orig}/{n}',f'{new}/{n}','Astra higher',f'{higher}/{n}','same fault',f'{same}/{len(joint)}','severe',sev)
    if q==0:
        for name,ln in [('opus',54),('astra',55)]:probe(ln,f'{sum(r[name]==r["d24"] for r in sub)}/{n}')
        print('D24 reference mean',f"{statistics.mean(r['d24'] for r in sub):.3f}");probe(53,f"{statistics.mean(r['d24'] for r in sub):.3f}")
    # Negative control keeps grade frequencies fixed; exact reconstruction of random order by sorting iid uniforms in blind-ID order.
    old,now=T.tensor([[r['opus'],r['astra']] for r in sub]).T
    perm=T.rand(B,n,generator=rng(3838)).argsort(1); shuffled=1.-(old[perm]-now).abs().sum(1)*n/den
    # Positive control, identical grades, same decomposition as main test.
    f=features.sum(0); f[3:5]=f[1:3];f[-1]=0
    ident=float(threshold_k(f)[0]); assert ident==1;probe(start+5,f'identity {ident:.3f}')
    false_count=int((shuffled>=.40).sum());probe(start+5,f'>=0.40 {false_count}/{B}');triple(start+5,0,shuffled.mean(),shuffled)
    print('identity',f'{ident:.3f}','shuffles at least 0.40',f'{false_count}/{B}')
    return bool(k>=.40 and ci(sims)[0]>0)

def fliptest(v,mask):
    # Monte Carlo with the published stream, plus the exact distribution of the sum of independent signed integers by convolution.
    x=v.long(); observed=abs(int(x.sum())); rp=(2*(mask*x).sum(1)-x.sum()).abs()
    p=(1+int((rp>=observed).sum()))/(B+1)
    dist={0:1}
    for weight in x.abs().tolist():
        if not weight:continue
        nxt=defaultdict(int)
        for val,num in dist.items():
            nxt[val-weight]+=num; nxt[val+weight]+=num
        dist=nxt
    exact=sum(c for val,c in dist.items() if abs(val)>=observed)/sum(dist.values())
    return p,exact

def adjust(vals):
    ordered=sorted(vals)
    return [min(1.,max((len(vals)-i)*z for i,z in enumerate(ordered) if z<=p)) for p in vals]

def sweet(M,take,j,line):
    dif=M[:,1:-1,None]-M[:,None,[0,-1]]; combo=dif.mean(1)
    avgs=combo.mean(0); replicates=combo[take].mean(1)
    wins=all(ci(v)[0]>0 for v in replicates.T); probe(line,'rule i '+str(wins))
    print('middle vs off / stock',*[triple(line,e,avgs[e],replicates[:,e]) for e in range(2)])
    mask=T.randint(0,2,take.shape,generator=rng()); pv=[[fliptest(v,mask) for v in col.T] for col in dif.transpose(0,1)]
    mc,exact=[adjust([max(group[0][i],group[1][i]) for group in pv]) for i in [0,1]]
    for a in range(3):
        ln=line+1+a; d=dif[:,a]; z=d[take].mean(1)
        one=triple(ln,0,d[:,0].mean(),z[:,0]);two=triple(ln,1,d[:,1].mean(),z[:,1]); better=bool(d.sum(0).min()>0)
        hit=better and mc[a]<.05
        assert hit==(better and exact[a]<.05)
        probe(ln,f'p {pv[a][0][0]:.4f} {pv[a][1][0]:.4f} Holm {mc[a]:.4f} rule ii {hit}')
        print('dial', (a+1)/4,one,two,f'Holm p={mc[a]:.4f} exact signed-sum Holm {exact[a]:.5f}','pass',hit)
        wins|=hit
    probe(line+4,'sweet spot '+str(wins));return wins

def slopes(q,grid,take):
    n=len(grid); k=len(grid[0]); proj=T.tensor([-4,-2,0,2,4])/5 if k==5 else T.tensor([-2.,0.,2.]); allsl=[]; humps=[]
    for j,(name,why) in enumerate([('opus','why0'),('astra','why1')]):
        start={1:[67,83],2:[129,145],3:[209,219]}[q][j]; M=T.tensor([[r[name] for r in row] for row in grid]).double(); G=(M==2).double()
        counts=G.sum(0).int().tolist();probe(start,f'{name} n {n}');probe(start+1,' / '.join(map(str,counts))+f' of {n}')
        print('B',q,name,'good',counts,'of',n)
        for i in range(k):
            a=M[:,i]; f=Counter(row[i][why] for row in grid)
            probe(start+i+2,f'{i/4:g} {counts[i]}/{n} ');probe(start+i+2,f") {int((a==1).sum())} {int((a==0).sum())} ");probe(start+i+2,f"s/r/h {f['s']} {f['r']} {f['h']}")
            triple(start+i+2,0,a.mean(),a[take].mean(1))
        effects=T.stack((M@proj,G@proj),1); boot=effects[take].mean(1); ln=start+2+k
        allsl.append(effects); se=float(boot[:,0].std()); probe(ln,f'rough 80% detectable slope {2.8*se:.3f}')
        print('Slope',triple(ln,0,effects[:,0].mean(),boot[:,0]),'good slope',triple(ln,1,effects[:,1].mean(),boot[:,1]),f'rough 80% detectable {2.8*se:.3f}')
        for i in range(k-1):
            d=M[:,i]-M[:,i+1]; triple(ln+2,i,d.mean(),d[take].mean(1))
        for h,x in enumerate((M,G)):
            d=x[:,-1]-x[:,0];triple(ln+1,h,d.mean(),d[take].mean(1))
        if k==5:
            humps.append(sweet(M,take,j,ln+3)); total=0
            for t,symbol in enumerate('rsh'):
                sel=T.tensor([[r[why]==symbol for r in row] for row in grid]); shortfall=sel*(M-2); a=shortfall@proj; total=total+a
                pos=(109 if q==1 else 189)+5*j+t
                probe(pos,f'{name} {symbol} flags by arm {sel.sum(0).tolist()} points lost {(-shortfall.sum(0)).int().tolist()}')
                print('Accounting',symbol,sel.sum(0).tolist(),triple(pos,0,a.mean(),a[take].mean(1)))
            assert T.allclose(total,effects[:,0])
        else:
            inc=M[:,1]-M[:,2];print('0.25 minus 0.5',triple(ln+3,0,inc.mean(),inc[take].mean(1)))
    diff=allsl[1]-allsl[0];pos={1:98,2:160,3:228}[q]
    for j in (0,1): print('Astra minus Opus',('marks','good')[j],triple(pos+j,0,diff[:,j].mean(),diff[take,j].mean(1)))
    lo,hi=ci(allsl[1][take,0].mean(1));return hi<0,lo<=0<=hi,any(humps)

def confidence(q,grid,take):
    n=len(grid); k=len(grid[0]); ln=163 if q==2 else 231
    # Python ordinal ranking on independently computed scores, descending. Fixed groups, resample numerator and denominator at the seed level.
    sets=[sorted(col,key=lambda r:-r['prob']) for col in zip(*grid)]; pick=[{r['seed'] for r in col[:n//3]} for col in sets]
    tier=T.tensor([[r['seed'] in pick[i] for i,r in enumerate(row)] for row in grid]); love=T.tensor([['愛你' in r['text'] for r in row] for row in grid]); effects=[]
    for j,name in enumerate(['opus','astra','both']):
        good=T.tensor([[(min(r['opus'],r['astra']) if j==2 else r[name])==2 for r in row] for row in grid]); line=ln+2+3*j
        def fraction(flag,test=good):return f'{int((flag&test).sum())}/{int(flag.sum())}'
        cuts=(tier,~tier); counts=[fraction(v) for v in cuts]
        probe(line,name+' good | surest '+counts[0]);probe(line,'vs rest '+counts[1])
        for arm in range(k):
            pair=[fraction(mask[:,arm],good[:,arm]) for mask in cuts];probe(line+1,f'{arm/4:g}: {pair[0]} vs {pair[1]}')
        delta=sum(s*(good&mask).sum().item()/mask.sum().item() for s,mask in zip((1,-1),cuts))
        draws=sum(s*(good&mask).sum(1)[take].sum(1)/mask.sum(1)[take].sum(1) for s,mask in zip((1,-1),cuts))
        effects.append((delta,draws));print('C',q,name,counts[0],'vs',counts[1],triple(line,0,delta,draws))
        for t,u in enumerate([~love,love]):
            a,b=[fraction(mask&u) for mask in cuts];probe(ln+12+3*t,('Opus','Astra','both')[j]+' '+a);probe(ln+13+3*t,('Opus','Astra','both')[j]+' '+b)
            if j==2:print('both',('without','with')[t],'愛你',a,'vs',b)
        if j==1:
            # Diagnostic unrelated scorer: permute whole confidence profiles across seeds to preserve setting margins and within-seed dependence.
            perm=T.rand(B,n,generator=rng(7243)).argsort(1); hits=(tier[perm]&good).sum((1,2)); simulated=hits/tier.sum()-(good.sum()-hits)/(~tier).sum()
            print('Verifier-only seed profile randomization: Astra gain >= observed',int((simulated>=delta-1e-12).sum()),'of',B,'central 95%',*[f'{v:+.3f}' for v in ci(simulated)],'rough 80% gain detectable',f'{2.8*draws.std():.3f}')
            print('Verifier-only top-tier unique texts',len({r['text'] for col in sets for r in col[:n//3]}),'of',int(tier.sum()),'cells')
    (d0,v0),(d1,v1),_=effects;print('Gain Astra minus Opus',triple(ln+10,0,d1-d0,v1-v0));return d1>=.10 and ci(v1)[0]>0

def bigrams(t):
    freq=Counter(zip(t,t[1:])); return Fraction(sum(v-1 for v in freq.values()),len(t)-1)

def diagnostics(q,grid,take):
    n=len(grid);ln={1:102,2:182,3:250}[q]
    for index,f in [(ln,lambda r:r['guess']),(ln+2,lambda r:bigrams(r['text']))]:
        diffs=[f(row[-1])-f(row[0]) for row in grid]; wins=T.tensor([1. if d>0 else 0. if d<0 else 0.5 for d in diffs]); txt=f'{wins.sum():.1f}/{n}'
        probe(index,txt);probe(index,'ties '+str(diffs.count(0)));print('Leakage',q,'guess' if index==ln else 'repetition',txt,triple(index,0,wins.mean(),wins[take].mean(1)))
    corr=sum(r['guess']==i for row in grid for i,r in enumerate(row));probe(ln+1,f'{corr}/{n*len(grid[0])}')

def run():
    print('D38-reread independent receipt. 0=D24 controls, 1=poems, 2=main stanzas, 3=extension. 10,000 seed draws, generator 0; 95% percentile CIs.')
    A={};Bv={};C={}
    for q in range(4):
        sub=[r for r in raw if (r['q'] if r['d24'] is None else 0)==q]; ids=sorted({r['seed'] for r in sub}); take=sample(len(ids))
        A[q]=agreement(q,sub,ids,take)
        if not q:continue
        grid=[[next(r for r in sub if r['seed']==s and a in r['arms']) for a in range(3 if q==3 else 5)] for s in ids]
        assert len(grid)*len(grid[0])==sum(len(r['arms']) for r in sub)
        Bv[q]=slopes(q,grid,take);diagnostics(q,grid,take)
        if q>1:C[q]=confidence(q,grid,take)
    neither=not(Bv[1][2] or Bv[2][2]); decision=[A[1],A[2],Bv[2][0],Bv[1][1],neither,C[3]]
    p3=Bv[1][0] and neither;probe(271,': '+str(p3));probe(272,str(dict(zip(['A_poem','A_stanza','B_stanza_negative','B_poem_unresolved','B_neither_sweet','C_extension'],decision))))
    result=('REPLICATED' if all(decision) else 'PARTIALLY' if any(decision) else 'FAILED')+' '+str(sum(decision))+'/'+str(len(decision))
    probe(273,result);print('A poem, A stanza, B stanza, B poem, B neither, C extension:',decision,'D38 P3 on Astra',p3,'registered',result)
    print('Comparisons vs source output: exact field probes',checks['exact'],'estimate/CI triples to printed precision',checks['triple'],'all checks passed')
if __name__=='__main__':
    with Path('fresh_statistics.txt').open('w',buffering=1) as file,redirect_stdout(file):run()
    print(Path('fresh_statistics.txt').read_text())
