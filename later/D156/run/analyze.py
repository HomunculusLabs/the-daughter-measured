"""D156. From a clean run dir use the campaign dpy analyze.py. Optionally
run dpy simulate.py first (same world-generation stage, independently logged).
Only complete source/hash-matched simulations are reused. All reports are local.
"""
import sys
sys.dont_write_bytecode=True
import contextlib, csv, json, math, random, statistics
from collections import Counter, defaultdict, namedtuple
from pathlib import Path
from statistics import median, mean
import simulate as sim
from simulate import sha, rows, band, quantile, BINS

R=namedtuple('R','src split bin rep arm y r v q nb nc n')
METRICS='VQJ'
TESTS='DPU'
FIT='DP'
K=60

def read_data():
    data=defaultdict(list); trip=defaultdict(set); keyset=set(); digests=set()
    for w in rows('worlds.tsv'):
        src,split,b,j,arm=w['family'],w['split'],int(w['bin']),int(w['rep']),w['arm']
        key=(src,split,b,j,arm);assert key not in keyset
        keyset.add(key)
        p=R(*key,*[float(w[k]) for k in ['G','r','V','Q']],*[int(w[k]) for k in ['B','C','T']])
        assert b<=p.y<b+2 and 0<=p.r<=1 and abs(100*(p.nb+p.nc)/57330-p.y)<1e-10
        assert abs(p.r*(p.nb+p.nc)/2-round(p.r*(p.nb+p.nc)/2))<1e-8
        assert p.nb and p.nc and p.v>0 and p.q>=0
        if arm=='natural':
            assert w['order_counts_hash'] not in digests
            digests.add(w['order_counts_hash'])
        else:assert split=='test' and src in FIT and j<40
        if src in FIT and split=='test' and j<40:
            trip[key[:-1]].add((p.nb,p.nc,w['types'],w['Han'],w['T_hash'],w['union_hash']))
        data[src,split,arm].append(p)
    assert len(trip)==2*7*40 and all(len(s)==1 for s in trip.values())
    for src in TESTS:
        assert Counter(a.bin for a in data[src,'test','natural'])=={i:80 for i in BINS}
        if src in FIT:
            assert Counter(a.bin for a in data[src,'fit','natural'])=={i:96 for i in BINS}
            for arm in ('low','high'):
                assert Counter(a.bin for a in data[src,'test',arm])=={i:40 for i in BINS}
    print('Read-back',len(keyset),'paired V,Q rows;',len(digests),'distinct natural ranked-count vectors;',len(trip),'stress triples with T and full B+C identity checks.')
    print('D = two-sided D36, P = planted cut1, U = withheld unplanted cut1. G = gross private % of fixed 57,330; r = fraction canceling; all values synthetic except the observed pair.')
    print('Actual T range and G denominator discrepancy (max abs pp)')
    for src in TESTS:
        t=data[src,'test','natural'];print(src,min(a.n for a in t),max(a.n for a in t),f'{max(abs(a.y-100*(a.nb+a.nc)/a.n) for a in t):.5f}')
    return data

def iqr(v):return quantile(v,.75)-quantile(v,.25)

def scales(data):
    s=iqr([x.v for x in data]),iqr([x.q for x in data]); assert min(s)>0
    return s

def dist(v,q,how,s):
    if how=='V':return lambda a:abs(a.v-v)
    if how=='Q':return lambda a:abs(a.q-q)
    return lambda a:((a.v-v)/s[0])**2+((a.q-q)/s[1])**2

def invert(cal,v,q,how,s,k=K):
    closest=sorted(cal,key=dist(v,q,how,s))[:k]
    return band([a.y for a in closest])

def effects(x):
    dv,dq,pv,pq=x
    gen=((pv-dv)+(pq-dq))/2
    stat=((dq-dv)+(pq-pv))/2
    return gen,stat,abs(gen)-abs(stat),pq-pv-(dq-dv),pq-dv,pv-dv,pq-dq,dq-dv,pq-pv

def attribution(cal,obs,gap):
    print('\nFACTORIAL real inversion: G in percent of T; nearest 60 / 672, equal weight; calibration bin prior equal on [4,18); central 95% ranges NOT bounds.')
    estimates=[]
    for label,bank in cal.items():
        for m in METRICS:
            lo,y,hi=invert(bank,*obs,m,scales(bank))
            print(f'{label}:{m} {y:.2f}% [{lo:.2f}, {hi:.2f}] (median {y:.6f})')
            if m!='J':estimates.append(y)
    # Precompute distances to avoid repeating; stable sort follows bootstrap draw order.
    rng=random.Random(1562791)
    bins=[[ [x for x in bank if x.bin==b] for b in BINS] for bank in cal.values()]
    draws=[];assert len(bins)==2
    for _ in range(1000):
        xs=[]
        for blocks in bins:
            rs=[x for bl in blocks for x in rng.choices(bl,k=len(bl))]
            for m in 'VQ':xs.append(invert(rs,*obs,m,None)[1])
        draws.append(effects(xs))
    est=effects(estimates)
    print('Same matched bins, 1000 paired within-bin bootstrap resamples. Changes in percentage points (pp); central 95% Monte Carlo only.')
    for i,name in enumerate(['generation (P-D)','statistic (Q-V)','dominance |gen|-|stat|','interaction','P:Q minus D:V','P-D at V','P-D at Q','Q-V on D','Q-V on P']):
        lo,_,hi=band([t[i] for t in draws]);print(f'{name}: {est[i]:+.2f} pp [{lo:+.2f}, {hi:+.2f}]')
        if i==2:winner='GENERATOR' if lo>0 else 'STATISTIC' if hi<0 else 'UNRESOLVED'
    assert abs(est[0]+est[1]-est[4])<1e-8
    print(f'Archived raw median difference {gap:+.2f} pp, minus matched diagonal = {gap-est[4]:+.2f} pp (includes changed prior, selection and simulation noise). Larger lever: {winner}.')
    print('Paired synthetic targets on natural held-out worlds: median difference in inferred pp (NOT difference of medians).')
    return winner

def wilson(k,n):
    z=1.95996398454; p=k/n; d=1+z*z/n; a=(p+z*z/(2*n))/d;h=z*math.sqrt(p*(1-p)/n+z*z/4/n**2)/d
    return a-h,a+h

def stats(pairs):
    n=len(pairs); count=sum(a<=x.y<=b for x,(a,_,b) in pairs)
    errors=[y-x.y for x,(_,y,_) in pairs]
    return count,n,median(errors),median(list(map(abs,errors))),median([b-a for _,(a,_,b) in pairs])

def passes(st):
    k,n,bias,mae,width=st
    return k/n>=.85 and abs(bias)<=1.5 and mae<=2 and width<=8

def recovery(cal,data):
    predictions={}; table=[]
    with open('predictions.tsv','w',buffering=1) as f:
        print('source\tbin\trep\tarm\ttruth\tcal\tmeasure\tlo\tmedian\thi\tcovered',file=f)
        for (src,split,arm),panel in data.items():
            if split!='test':continue
            for label,bank in cal.items():
                s=scales(bank)
                for m in METRICS:
                    pairs=[]
                    for t in panel:
                        ip=invert(bank,t.v,t.q,m,s)
                        pairs.append((t,ip));predictions[t,label,m]=ip[1]
                        print(src,t.bin,t.rep,arm,t.y,label,m,*ip,int(ip[0]<=t.y<=ip[2]),sep='\t',file=f)
                    core=[z for z in pairs if z[0].bin not in (4,16)]
                    edge=[z for z in pairs if z[0].bin in (4,16)]
                    table.append((arm,label,src,m,stats(pairs),stats(core),stats(edge)))
    for src in TESTS:
        panel=data[src,'test','natural']
        shifts=[effects([predictions[x,l,m] for l in FIT for m in 'VQ']) for x in panel]
        print(src,' '.join(f'{k} {median([a[i] for a in shifts]):+.2f}' for i,k in enumerate(['P-D','Q-V','abs diff','interaction','diagonal'])))
    print('\nRECOVERY central 95% inverse ranges. Gate >=85% coverage, MdAE <=2 pp, |median bias| <=1.5 pp, median width <=8 pp.')
    print('arm calibration -> target metric (V=fitted Q=trimmed J=joint) k/n, coverage Wilson95 conditional on calibration, signed median error, median absolute error, width, inside [6,16) and edge coverage')
    native_ok={m:True for m in METRICS};robust={m:True for m in METRICS}
    for arm,label,src,m,st,core,edge in table:
        k,n,bias,mae,width=st; lo,hi=wilson(k,n);ok=passes(st)
        if arm=='natural':native_ok[m]&=ok
        else:robust[m]&=ok
        print(f'{arm} {label}->{src} {m} {k}/{n} {100*k/n:.1f}% [{100*lo:.1f}, {100*hi:.1f}] bias {bias:+.2f} MdAE {mae:.2f} width {width:.2f} interior {100*core[0]/core[1]:.1f}% edge {100*edge[0]/edge[1]:.1f}% {"pass" if ok else "FAIL"}')
    print('pass all natural',native_ok,'pass all cancellation stresses',robust)
    return native_ok,robust


def region(ref,test,obs):
    scale=scales(ref)
    def score(v,q):
        d=dist(v,q,'J',scale);return sorted(map(d,ref))[4]
    radii=[score(t.v,t.q) for t in test]
    def p(v,q):
        d=score(v,q);return (1+sum(x>=d for x in radii))/(1+len(radii))
    return p(*obs),p

def region_text(bins):return ' '.join(f'[{b},{b+2})' for b in sorted(bins)) or 'none'

def typical(cal,data,obs):
    good={};far=True
    print('\nJOINT FORWARD REGIONS: p>0.05, 5th neighbor vs independent test distances with plus-one. Per cell only; no multiple-testing or posterior interpretation.')
    print('bin, n reference/test, natural medians of G r V Q, IQR-scaled joint p, acceptance. U split only for forward check.')
    for src in TESTS:
        panel=data[src,'test','natural']
        pool=cal[src] if src in FIT else [x for x in panel if x.rep<40]
        test=panel if src in FIT else [x for x in panel if x.rep>=40]
        for code,cut in [('all',lambda x:True),('r<0.50',lambda x:x.r<.5),('r>=0.50',lambda x:x.r>=.5)]:
            if src=='U' and code!='all':continue
            selected=set(); missing=[]
            for b in BINS:
                a=[x for x in pool if x.bin==b and cut(x)];t=[x for x in test if x.bin==b and cut(x)]
                pre=f'{src} {code} [{b},{b+2}) {len(a)}/{len(t)}'
                if min(len(a),len(t))<20:
                    print(pre,'sparse');missing.append(b);continue
                pv,p=region(a,t,obs)
                if pv>.05:selected.add(b)
                print(pre,' '.join(f'{attr}={median([getattr(x,attr) for x in a+t]):.5f}' for attr in ['y','r','v','q']),f'p={pv:.5f}', 'IN' if pv>.05 else 'out')
                if code=='all' and b in (4,16):
                    farpanel=[x for x in test if x.bin==20-b]
                    mistaken=sum(p(x.v,x.q)>.05 for x in farpanel)
                    print(f'{src} far-bin confusion: [{20-b},{22-b}) accepted by [{b},{b+2}): {mistaken}/{len(farpanel)} = {100*mistaken/len(farpanel):.1f}%')
                    if src in FIT:far&=mistaken/len(farpanel)<.2
            print(src,code,'jointly typical G:',region_text(selected),'sparse:',region_text(missing))
            if code=='all':good[src]=selected
    common=good['D'] & good['P']; common3=common & good['U']
    print('Common region D,P:',region_text(common),'D,P,U:',region_text(common3),'far <20% for D,P:',far)
    return common,common3,far

def cancellations(data):
    print('\nCANCELLATION: randomized concentrated vs max r on first 40 per test bin, paired (same T, lengths, gross histogram and tie coins).')
    passed=True
    for src in FIT:
        def select(arm):return {(x.bin,x.rep):x for x in data[src,'test',arm] if x.rep<40}
        raw,low,high=map(select,['natural','low','high']);assert raw.keys()==low.keys()==high.keys()
        for b in [None]+list(BINS):
            keys=[k for k in raw if b is None or k[0]==b]
            print(src,'all' if b is None else f'[{b},{b+2})',len(keys),'medians low / natural / high')
            for name in 'rvq':
                d=[getattr(high[k],name)-getattr(low[k],name) for k in keys]
                levels=[median([getattr(z[k],name) for k in keys]) for z in [low,raw,high]]
                print(' ',name.upper(),*(f'{a:.5f}' for a in levels),f'paired median high-low {median(d):+.5f}; decreased {sum(a<0 for a in d)}/{len(d)} ({100*mean([a<0 for a in d]):.1f}%)')
                if b is None:passed&=(median(d)>=.2 if name=='r' else median(d)<0)
    print('Registered cancellation prediction (r increase >=0.20, both median shifts negative in both families):',passed)
    return passed


def sensitivity(data,obs):
    # POSTHOC.md. Reassign reference/test within the existing bin only.
    print('\nPOST HOC, no vote. Registration output saved at registered.txt',sha('registered.txt'))
    print('POSTHOC.md',sha('POSTHOC.md'),'DEVIATIONS.md',sha('DEVIATIONS.md'))
    print('Given 60 closest in one coordinate among each family’s 560 natural tests, describe the OTHER score. Not a formal test.')
    for src in TESTS:
        relevant=data[src,'test','natural']
        for j,(x,y) in enumerate([('v','q'),('q','v')]):
            subset=sorted(relevant,key=lambda a:abs(getattr(a,x)-obs[j]))[:60]
            other=[getattr(a,y) for a in subset]; lo,md,hi=band(other)
            print(f'{src} nearby {x.upper()} -> {y.upper()} median {md:.5f} [{lo:.5f}, {hi:.5f}] at least observed {sum(a>=obs[1-j] for a in other)}/60')
    print('Joint split stability: accepts out of 200 re-splits on fixed natural clouds, not new worlds, seed 1562794.')
    rng=random.Random(1562794); counts=Counter()
    pools={(src,b):[x for (family,split,arm),group in data.items() if family==src and arm=='natural' for x in group if x.bin==b] for src in TESTS for b in BINS}
    for _ in range(200):
        yes={src:set() for src in TESTS}
        for (src,b),pool in pools.items():
            size=96 if src in FIT else 40
            a=rng.sample(pool,len(pool)); pv,_=region(a[:size],a[size:],obs)
            if pv>.05:yes[src].add(b);counts[src,b]+=1
        for src in TESTS:counts[src]+=bool(yes[src])
        counts['DP']+=bool(yes['D'] & yes['P']);counts['DPU']+=bool(set.intersection(*yes.values()))
    for src in TESTS:
        print(src,' '.join(f'[{b},{b+2}) {counts[src,b]}/200' for b in BINS),f'any bin {counts[src]}/200')
    print('Any common G bin accepted across D,P: %d/200; D,P,U: %d/200'%(counts['DP'],counts['DPU']))
    print('End post hoc. Registered decision unchanged.')

def run():
    receipt=Path('simulation.txt').read_text()
    assert 'SIMULATION COMPLETE' in receipt and sha('worlds.tsv') in receipt
    for file in ('scatter.cpp','simulate.py','PREREG.md'):assert sha(file) in receipt
    print(receipt,end=''); print('analyze.py',sha('analyze.py'))
    obsdata=json.loads(Path('observed.json').read_text());obs=obsdata['obs'];gap=obsdata['gap']
    assert f'fair V={obs[0]:.8f}' in receipt and f'raw {obs[1]}' in receipt
    data=read_data();cal={src:data[src,'fit','natural'] for src in FIT}
    winner=attribution(cal,obs,gap)
    native,stress=recovery(cal,data)
    common,all_three,far=typical(cal,data,obs)
    cancel=cancellations(data)
    print('\nDECISION: larger lever',winner,'; cancellation','SUPPORTED' if cancel else 'NOT SUPPORTED')
    print('Transfer to all natural generators requires one method to pass all natural gates, shared region and far controls; stress adds a veto for broader claims.')
    ok=[m for m in METRICS if native[m] and all_three and far]
    print('Eligible natural',ok,'eligible incl stress',[m for m in ok if stress[m]])
    print('D156 transfer','SUPPORTED CONDITIONALLY' if ok else 'REFUTED','; no unconditional historical size identified.')
    print('predictions.tsv',sha('predictions.tsv'),'witness.tsv',sha('witness.tsv'),'observed.json',sha('observed.json'))
    sensitivity(data,obs)
    sim.guard('FINAL');print('END D156')

if __name__=='__main__':
    if not Path('simulation.txt').exists():
        with open('simulation.txt','w',buffering=1) as f,contextlib.redirect_stdout(f): sim.run()
    with open('output.txt','w',buffering=1) as f,contextlib.redirect_stdout(f):run()
    print('D156 completed; output.txt',sha('output.txt'))
