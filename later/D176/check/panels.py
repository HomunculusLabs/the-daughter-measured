"""Independent sampling statistics and matching for D176-v."""
import torch
from collections import Counter,defaultdict
from functools import lru_cache
from math import sqrt

@lru_cache(maxsize=4)
def resample(n):
    # Preserve registered torch index stream, tabulate by flattening paired IDs.
    g=torch.Generator();g.manual_seed(1761227)
    indices=torch.randint(high=n,size=(5000,n),generator=g)
    indices+=n*torch.arange(5000)[:,None]
    return torch.bincount(indices.flatten(),minlength=5000*n).view(5000,n)/n

def bs(data):
    a=torch.column_stack(list(data.values())).double();assert torch.isfinite(a).all()
    result=torch.vstack([a.mean(0),resample(len(a))@a])
    return dict(zip(data,result.T))

def ci(x):
    z=torch.sort(x[1:]).values
    def q(p):
        a=p*(len(z)-1);lo=int(a)
        return float(z[lo]+(a-lo)*(z[lo+1]-z[lo]))
    return q(.025),q(.975)
def fmt(x):return '%+.4f [%+.4f, %+.4f]'%(x[0],*ci(x))

def greedy(candidates):
    used=set();out=[]
    for diff,i,j,c in sorted(candidates):
        if i not in used and j not in used:
            out.append((i,j,c));used|={i,j}
    return out

def analyze(fresh,m,X,F,raw,orig,tab,A,check):
    log=set(orig.replace('-0.0000','+0.0000').splitlines());checked=[]
    def verify(s,show=False):
        z=s.replace('-0.0000','+0.0000')
        assert z in log,s
        checked.append(s)
        if show:print('replayed:',s)
    def showme(label,d,which=()):
        for k,x in d.items():verify(label+' '+k+' '+fmt(x),k in which)
    print('Scales: percentage points (pp), probabilities as percentages, natural log for unnormalized scores. Paired bootstrap nDraw=5000 seed=1761227 pointwise 95%.')
    n=len(fresh); dot=m.id['。']; idx=torch.arange(n);keys=list(fresh)
    length=torch.tensor([len(t)-1 for t in fresh.values()]);count=torch.tensor([t.count('。') for t in fresh.values()]);has=count>0
    # Reconstruction indexes. Within each page count and rfind use only pre-疼 text.
    prior=[s[:-1] for s in fresh.values()]
    inv=[{c:(n,len(s)-s.rfind(c)) for c,n in Counter(s).items()} for s in prior]
    mask0=~has
    assert torch.count_nonzero(X['T'][mask0,dot])==0
    assert torch.count_nonzero(X['r0'][mask0,dot])==torch.count_nonzero(X['r1'][mask0,dot])==0
    for name,sel in [('ALL',idx),('PRIOR',idx[has]),('NONE',idx[mask0])]:
        verify(f'STRATUM {name} n {len(sel)} mean position {length[sel].double().mean():.4f} mean prior 。 count {count[sel].double().mean():.4f}',True)
        gates=bs({k:x[sel] for k,x in F.items() if 'slot' not in k})
        showme(name+' gate',gates,('g0','g1','dg','dgV','dgQ','dgK') if name=='ALL' else ())
        verify(f'{name} copy share fell {(F["dg"][sel]<0).sum()} of {len(sel)}',True)
        for target,j in [('。',dot),('PERSON',-1)]:
            d=bs({k:x[sel,j] for k,x in X.items() if not k.startswith('dLog')})
            d.update(targetOverGate=-d['T']-abs(d['G']),gateOverTarget=-d['G']-abs(d['T']),absQueryMinusAbsKey=abs(d['TQ'])-abs(d['TK']),negativeTminusAbsG_grossVersion=d['grossT']-abs(d['grossG']))
            keep='dp dv extra grossExtra V T G'.split()
            if name=='ALL':keep+='p0 p1 v0 v1 r0 r1 dr lossON lossOFF gainON gainOFF grossD grossG grossT GQ GK GV TQ TK Tself Tearlier TpredHalf TtargetHalf patch010 patch001 restoreQ restoreK absQueryMinusAbsKey'.split()
            showme(name+' '+target,d,keep)
            if name=='ALL' and j==dot:
                assert n>=250 and ci(d['extra'])[1]<0 and ci(d['grossExtra'])[0]>0 and ci(d['gateOverTarget'])[0]>0
                verify('D176 PRIMARY REFUTED (gate) signed extra '+fmt(d['extra'])+' gross excess '+fmt(d['grossExtra'])+' -T-|G| '+fmt(d['targetOverGate'])+' -G-|T| '+fmt(d['gateOverTarget']),True)
                # Independent fresh resample stress test, not a new decision.
                alt=torch.randint(n,(5000,n),generator=torch.Generator().manual_seed(17600)); G=X['G'][:,dot];T=X['T'][:,dot]
                b=-G[alt].mean(1)-abs(T[alt].mean(1));print('Sensitivity only independent RNG seed=17600 gate lead pp 95%',torch.quantile(b,torch.tensor([.025,.975])).tolist())
                loo=-(G.sum()-G)/(n-1)-abs((T.sum()-T)/(n-1));print('Leave-one-out lead range pp',loo.min(),loo.max())
                print(f'Planning approximation 80% power at two-sided .05 (2.8/sqrt(n) SD): n=516 {2.8/sqrt(n):.4f} SD, n=40 {2.8/sqrt(40):.4f} SD. Primary n threshold 250; match threshold 40.')
                print('Gate lead is small: at observed SD, normal approximation MDE for signed T-G, pp',float(2.8*(T-G).std()/sqrt(n)),'(not a test of absence)')
    flip=F['oldslotflip'];T=X['T'][:,dot]
    verify('WIN ALL oldslot switch %d same %d denominator %d stable & T<0 %d'%(flip.sum(),(~flip).sum(),n,(~flip&(T<0)).sum()),True)
    ratio=bs({'numer':abs(T)*(~flip),'denom':abs(T)})
    verify('WIN ALL oldslot stableShareAbsT_pct '+fmt(100*ratio['numer']/ratio['denom']),True)
    print('Including self instead: top slot changed',F['slotflip'].sum(),'times; prior-only label changed',F['oldslotidflip'].sum())
    print('Post hoc diagnostic, directly swapping unnormalized scores')
    for category,data in raw.items():showme('RAW '+category,bs(data),list(data))
    # Presence/absence, all possible pairs within tolerance, then seed priority.
    L=length.tolist()
    pi=greedy((abs(L[i]-L[j]),i,j,None) for i in idx[has].tolist() for j in idx[~has].tolist() if abs(L[i]-L[j])<=2)
    stored=tab(A/'prior_pairs.tsv');assert len(pi)==len(stored)
    for (i,j,_),r in zip(pi,stored):assert list(map(int,r.values()))==[keys[i],keys[j],length[i],length[j],abs(length[i]-length[j])]
    u,v,_=zip(*pi);a=list(u);b=list(v);print('prior_pairs.tsv all fields PASS: position pairs',len(pi),'max gap',abs(length[a]-length[b]).max())
    for label,j in [('。',dot),('PERSON',-1)]:
        row={k:X[k][:,j] for k in ['dp','dv','G','T','dilution','extra','grossExtra']}; row['dg']=F['dg']
        gaps=bs({k:r[a]-r[b] for k,r in row.items()})
        for k,r in row.items():verify('POSITION %s %s prior %+.4f none %+.4f gap %s'%(label,k,r[a].mean(),r[b].mean(),fmt(gaps[k])),k=='extra')
    # Independent matching via a reverse index of (count, last distance) → occurrences.
    choices=defaultdict(list)
    for j,items in enumerate(inv):
        for c,key in items.items():
            if 0x4e00<=ord(c)<=0x9fff:choices[key].append((j,c))
    match=tab(A/'matched.tsv'); pos=0; data_errors=[]; match_counts={}
    for sign in '。，？！':
        across=[];within=[]
        for i,items in enumerate(inv):
            if sign not in items:continue
            freq,lag=items[sign]
            for j,c in choices[freq,lag]:
                if abs(L[i]-L[j])<=12 and i!=j:across.append((abs(L[i]-L[j]),i,j,c))
            opts=[(abs(lag-d),m.id[c],c) for c,(cnt,d) in items.items() if 0x4e00<=ord(c)<=0x9fff and cnt==freq and 0<abs(lag-d)<=3]
            if opts:within.append((i,i,min(opts)[-1]))
        for method,pairs in [('across',greedy(across)),('within',within)]:
            assert len({j for pair in pairs for j in pair[:2]})==len(pairs)*(1+(method=='across'))
            match_counts[sign,method]=len(pairs)
            for i,j,c in pairs:
                r=match[pos];pos+=1; f,l=inv[i][sign];g,d=inv[j][c]
                assert list(r.values())[:11]==list(map(str,[method,sign,c,keys[i],keys[j],f,g,l,d,L[i],L[j]]))
                for col,s in list(r.items())[11:]:
                    metric,role=col.rsplit('_',1);k,token=(i,sign) if role=='sign' else (j,c)
                    data_errors.append(abs(float(s)-X[metric][k,m.id[token]]))
            for cutoff in (1,2):
                group=[p for p in pairs if inv[p[0]][sign][0]>=cutoff]
                if not group:continue
                ix,jx,ch=zip(*group);a=list(ix);b=list(jx);c=[m.id[z] for z in ch]
                prefix=f'{sign} {method} count>={cutoff}'
                assert 'MATCH '+prefix+' n '+str(len(group))+' ' in orig
                names=[s[:-5] for s in match[0] if s.endswith('_sign') and s[:-5] in X]
                case={k:X[k][a,m.id[sign]] for k in names};control={k:X[k][b,c] for k in names}
                diffs=bs({k:case[k]-control[k] for k in names})
                for k,y in diffs.items():
                    text='PAIR %s %s sign %+.4f Han %+.4f gap %s'%(prefix,k,case[k].mean(),control[k].mean(),fmt(y))
                    verify(text,(sign=='。' and k in ['T','dLogSlot']) or (method=='across' and cutoff==1 and k=='T'))
                if cutoff==1:
                    print(prefix,'n',len(group),'count-identical; maximum lag difference',max(abs(inv[i][sign][1]-inv[j][h][1]) for i,j,h in pairs),'max position difference',max(abs(length[i]-length[j]) for i,j,h in pairs))
                if cutoff==1 and sign=='。' and method=='across':
                    assert len(group)>=40 and ci(diffs['T'])[1]<0
                    print('Most common exact distance/count controls',Counter(ch).most_common(6),'mean probabilities pp',case['p0'].mean(),control['p0'].mean())
                    print('Matched control pages with no earlier 。',sum(~has[b]),'of',len(b),'(control page requirement is a first-疼 page)')
                    # diagnose.py uses seed order, not the order edges were selected.
                    for label,indices in [('all',idx),('matchedCases',sorted(a)),('unmatchedAsCase',sorted(set(range(n))-set(a)))]:
                        z=bs({k:X[k][indices,dot] for k in ['G','T','GQ','TQ']})
                        z.update(gateLossLead=-z['G']-abs(z['T']),queryGateLossLead=-z['GQ']-abs(z['TQ']))
                        showme('SENS '+label+' n='+str(len(indices)),z,['gateLossLead','queryGateLossLead'])
    assert pos==len(match)
    check('matched numeric fields',data_errors,torch.zeros(len(data_errors)))
    print('matched.tsv greedy selection, all opportunities, identities, numeric fields PASS',pos,'rows',match_counts)
    print('Exact output lines independently reproduced, incl. interval panels, at reported precision (signed zero equivalent):',len(checked))
