"""Independent statistical replication. Arm bits are ON=0, CUT=1 throughout.
Bootstrap via pair multiplicities and resampled sufficient statistics, not flattened poems.
"""
import sys
sys.dont_write_bytecode=True
from collections import Counter
from fractions import Fraction
from math import sqrt,comb,fsum
from random import Random
import torch
from source_audit import read,old,new,arms,readers

def score(k,n):
    # Solve (k-np)^2 = z^2 n p (1-p) as a quadratic in p.
    z=1.959964
    a=n*(n+z*z); b=n*(2*k+z*z); c=k*k
    span=sqrt(b*b-4*a*c)
    return ((b-span)/(2*a),(b+span)/(2*a))

def frac(k,n):
    low,high=score(k,n); return f'{k}/{n} = {k/n:.3f} [{low:.3f}, {high:.3f}]'
def ci(v):
    x=sorted(v.tolist()); assert len(x)==10000
    return x[250],x[9749]
def signed(central,bounds):
    lo,hi=bounds
    return f'{central:+.3f} [{lo:+.3f}, {hi:+.3f}] = {central*100:+.1f} pp [{lo*100:+.1f}, {hi*100:+.1f}]'

def weights(n):
    # Use D34's specified random stream, then collapse indices into pair frequency weights.
    g=torch.Generator(device='cpu').manual_seed(0)
    draws=torch.randint(0,n,(10000,n),generator=g)
    ids=draws+torch.arange(10000)[:,None]*n
    w=torch.bincount(ids.flatten(),minlength=n*10000).reshape(10000,n)
    assert (w.sum(dim=1)==n).all()
    return w.double()
def boot(w,x): return w @ torch.tensor(x,dtype=torch.float64)
def avg(w,x):
    return sum(x)/len(x),ci(boot(w,x)/len(x))

def hist(pairs,m):
    h=Counter(pairs)
    assert sum(h.values())==len(pairs)
    mat=[[h[i,j] for j in range(m)] for i in range(m)]
    n=len(pairs); agree=sum(h[t,t] for t in range(m))
    # Derive kappa as 1 - observed disagreements / expected disagreements.
    expected=sum(sum(mat[i])*sum(z[j] for z in mat) for i in range(m) for j in range(m) if i!=j)
    exact=Fraction(n*n-expected,n*n)
    alt=1-expected/n**2
    assert abs(alt-float(exact))<1e-15
    if f'{alt:.3f}' != f'{float(exact):.3f}':
        print(f'  Rounding check: chance = {exact} = {float(exact):.6f}; direct .3f {float(exact):.3f}, by floating complement {alt:.3f}. No change to kappa or decision.')
    return mat,agree,float(exact),1-(n-agree)*n/expected

def fixed(mat,threshold):
    # Hold the count of ON votes for each reader fixed. Sum over possible ON/ON intersections.
    n=sum(sum(z) for z in mat); a=sum(mat[0]); b=mat[0][0]+mat[1][0]
    d=comb(n,a)
    dist={n-a-b+2*k:comb(b,k)*comb(n-b,a-k)/d for k in range(max(a+b-n,0),min(a,b)+1)}
    assert abs(fsum(dist.values())-1)<1e-12
    tail=lambda s:fsum(prob for key,prob in dist.items() if key>=s)
    return tail(threshold),fsum(prob for s,prob in dist.items() if s/n>=.65 and tail(s)<.05)

def subs(rows,test):
    keep=[p for p in rows if test(p)]
    return frac(sum(p.reader[0].pref==p.reader[1].pref for p in keep),len(keep))

def reader_report(k,who,rows,w,text):
    name=readers[who]; rs=[p.reader[who] for p in rows]; n=len(rs)
    part=text.partition('\n'+name+'\n')[2].split('\n\n')[0]; assert part
    def recorded(x):
        assert x in part,(name,k,x)
        print(' ',x)
    print(name)
    for a,label in enumerate(arms):
        marks=[r.scores[a] for r in rs]; b,m,g=[marks.count(i) for i in range(3)]
        recorded(f'{label}: marks 0/1/2 = {b}/{m}/{g}, reads well {frac(g,n)}, mean {sum(marks)/n:.3f}')
    good=[(r.scores[1]==2)-(r.scores[0]==2) for r in rs]
    dx,limits=avg(w,good)
    recorded(f'CUT minus ON reads well: {signed(dx,limits)}; gained {good.count(1)}, lost {good.count(-1)}, same {good.count(0)}')
    cw=sum(r.pref for r in rs); cg=sum(r.guess for r in rs)
    recorded(f'Preferred CUT {cw}, ON {n-cw}, ties 0, CUT win {frac(cw,n)}')
    recorded(f'Correct CUT guesses {frac(cg,n)}; same as preferred {sum(r.guess==r.pref for r in rs)}/{n}')
    for j,kind in [(1,'correct'),(0,'wrong')]:
        votes=[r.pref for r in rs if r.guess==j]
        recorded(f'guess {kind}, CUT wins {frac(sum(votes),len(votes))}')
    recorded(f'First shown preferred {frac(sum(r.pref==r.first for r in rs),n)} CUT shown first {sum(r.first for r in rs)}')
    recorded('Reasons s/r/h '+' '.join(str(sum(r.why==vv for r in rs)) for vv in 'srh'))
    order=[x.reader[who] for x in sorted(rows,key=lambda p:p.newid if who else p.oldid)]
    for batch,h in zip((order[:n//2],order[n//2:]),('first','last')):
        dn=len(batch); on,cut=[sum(r.scores[a]==2 for r in batch) for a in [0,1]]
        recorded(f'Reading order {h} half: CUT chosen {sum(r.pref for r in batch)}/{dn}, good ON {on}/{dn}, CUT {cut}/{dn}')
    # The preference rule is absence of a clear defeat, not positive evidence of noninferiority.
    lo,hi=score(cg,n); blind=not (lo<=.5<=hi)
    p3good=limits[0]>-.15; p3vote=n>0 and score(cw,n)[1]>=.5
    recorded(f'Identification flagged: {blind} ; 5 pp loss excluded: {limits[0]>-.05}')
    if k==1:
        recorded(f'P3 good (> -0.15) {p3good}, preference upper (>= 0.5) {p3vote}, P3 pass {p3good and p3vote}')
    if not who:
        orig=read(old/'output.txt').partition(f'sheet {k}, ')[2].partition('main reason when ON won:')[0]
        assert 'CUT minus ON, reads well: '+signed(dx,limits).split(' =')[0] in orig
        for x in [cw,cg]+[sum(r.scores[a]==2 for r in rs) for a in [0,1]]:
            l,u=score(x,n); assert f'{x/n:.3f} ({x} of {n}) [{l:.3f}, {u:.3f}]' in orig
    return dict(cw=cw,cg=cg,blind=blind,good=good,ok=p3good and p3vote,loss=limits[1]<=-.15 or not p3vote)

def compare(rows,k,report):
    text=report.partition(f'\nSHEET {k} ')[2].partition('\nSHEET 2 ')[0].partition('\ncomparison.tsv')[0]
    def recorded(x):
        assert x in text,(k,x)
        print(' ',x)
    n=len(rows); m=2*n; w=weights(n)
    print(f'\nSheet {k}, {n} pairs. Agreement based on poem identity. D24 rubric; D34 P3 only on sheet 1.')
    a,b=[reader_report(k,j,rows,w,text) for j in range(2)]
    rr=[p.reader for p in rows]; prefs=[(u.pref,v.pref) for u,v in rr]
    pm,phit,pc,pk=hist(prefs,2); p,prand=fixed(pm,phit)
    print('Inter-reader')
    recorded(f'Preference table ON/CUT {pm}')
    recorded(f'Preference agreement {frac(phit,n)}; discordant {n-phit}/{n}; chance {pc:.3f}; kappa {pk:.3f}; exact one-sided p={p:.6g}')
    for label,fn in [('old marks differ',lambda z:z.reader[0].scores[0]!=z.reader[0].scores[1]),('old marks equal',lambda z:z.reader[0].scores[0]==z.reader[0].scores[1]),('both saw same side first',lambda z:z.reader[0].first==z.reader[1].first),('reversed sides',lambda z:z.reader[0].first!=z.reader[1].first)]:
        recorded(f'{label}: {subs(rows,fn)}')
    score_pairs=[(u.scores[arm],v.scores[arm]) for u,v in rr for arm in (0,1)]
    mm,mhit,mc,mk=hist(score_pairs,3)
    recorded(f'Marks table 0/1/2 {mm}')
    recorded(f'Exact marks {mhit}/{m} = {mhit/m:.3f}; chance {mc:.3f}; unweighted kappa {mk:.3f}')
    for i in range(3): recorded(f'Old mark {i}: retained {mm[i][i]}/{sum(mm[i])}')
    # Resample totals of yes/yes, yes/no, no/yes rather than individual judgments.
    vals=[(int(x==2),int(y==2)) for x,y in score_pairs]; gm,hit,c,kap=hist(vals,2)
    counts=[]
    for r in range(n):
        xy=vals[2*r:2*r+2]
        counts.append([xy.count((1,0)),xy.count((0,1)),xy.count((1,1))])
    left,right,joint=boot(w,counts).T
    expected=(left+joint)*(m-right-joint)+(right+joint)*(m-left-joint)
    lower,upper=ci(1-(left+right)*m/expected)
    recorded(f'Good table no/yes {gm}')
    recorded(f'Good agreement {hit}/{m} = {hit/m:.3f}; chance {c:.3f}; binary kappa {kap:.3f} [{lower:.3f}, {upper:.3f}]')
    recorded(f'Good Opus {sum(gm[1])}/{m}, Astra {gm[0][1]+gm[1][1]}/{m}; both good {gm[1][1]}/{m}; only Opus {gm[1][0]}, only Astra {gm[0][1]}, neither {gm[0][0]}')
    diff=[v-u for u,v in zip(a['good'],b['good'])]
    recorded('Reader shift [Astra minus Opus] of CUT-ON good contrast: '+signed(*avg(w,diff)))
    recorded('Reader level shift in all good ratings: '+signed((gm[0][1]-gm[1][0])/m,ci((right-left)/m)))
    vec=[v-u for u,v in prefs]
    recorded('Reader shift of CUT win share: '+signed(*avg(w,vec)).split(' =')[0])
    if k==1:
        gate1=phit/n>=.65 and p<.05; gate2=kap>=.30 and lower>0
        recorded(f'Preference gate >= 0.65 and p < 0.05: {gate1}')
        recorded(f'Binary kappa gate >= 0.30 and lower > 0: {gate2}')
        if b['blind']: v='PARTIAL'
        elif b['ok'] and gate1 and gate2: v='REPLICATED'
        elif b['loss']: v='REFUTED'
        elif b['ok']: v='PARTIAL'
        else: v='INCONCLUSIVE'
        verdict=f"PRIMARY P3={b['ok']}; blind flag={b['blind']}; choice gate={gate1}; good gate={gate2}. VERDICT {v}"
        assert verdict in report
        print(verdict)
        print('Chance of clearing joint preference criteria at fixed vote margins, independent random alignments:',f'{prand:.8g}')
        return kap,vals
    else:
        cnt=Counter((q.count('~')>p.count('~'))-(q.count('~')<p.count('~')) for p,q in [r.show for r in rows])
        recorded(f'Visible-layout cue audit (descriptive): more ~ in CUT, ON, ties {cnt[1]} {cnt[-1]} {cnt[0]}')
        print('Secondary is descriptive only, no pooling or verdict effect.')

def validate_examples(rows,report):
    print('\nFirst primary agreement and disagreement by new ID')
    brief=read(new/'brief.md')
    for agree,kind in [(True,'agreement'),(False,'disagreement')]:
        p=min([z for z in rows if (z.reader[0].pref==z.reader[1].pref)==agree],key=lambda z:z.newid)
        caption=f'First {kind}: new #{p.newid:03}, original #{p.oldid}, seed {p.seed}'
        assert caption in report and f'#{p.newid:03}' in brief
        print(caption)
        for i,arm in enumerate(arms):
            line=f'{arm} {p.show[i]} Opus {p.reader[0].scores[i]}, Astra {p.reader[1].scores[i]}'
            assert line in report; print(' ',line)
        pred=', '.join(f'{name} chose {arms[r.pref]} ({r.why})' for name,r in zip(readers,p.reader))+': '+p.note
        assert pred in report; print(' ',pred)
        if agree:
            assert '你教我聽。' in p.show[0] and '我教你教你教你教我教你說這麼早。' in p.show[1]
            assert [r.pref for r in p.reader]==[0,0] and [r.scores[1] for r in p.reader]==[1,0]
        else:
            assert '愛如初。' in p.show[0] and '亦心來生君影' in p.show[1]
            assert [r.pref for r in p.reader]==[1,0] and p.reader[0].scores==(2,2) and p.reader[0].why=='h'

def explore(rows,report):
    print('\nExploratory mask diagnostic (not a gate)')
    def record(label,val):
        assert label in report and label+' '+val in report
        print(' ',label,val)
    outcomes=[(int(len(p.show[0])>len(p.show[1])),p.reader) for p in rows if len(p.show[0])!=len(p.show[1])]
    n=len(outcomes); ties=len(rows)-n; cut=sum(x for x,r in outcomes)
    record('Call the shorter display CUT (including /):',f'{frac(cut,n)} ties skipped {ties} half-credit accuracy {(cut+.5*ties)/len(rows):.3f}')
    for i,name in enumerate(readers):
        record(name+' guess matches shorter text:',frac(sum(r[i].guess==x for x,r in outcomes),n))
        record(name+' choice matches shorter text:',frac(sum(r[i].pref==x for x,r in outcomes),n))
    for t,label in [(0,'both wrong'),(1,'guesses differ'),(2,'both right')]:
        record(label+' same preference',subs(rows,lambda p:sum(a.guess for a in p.reader)==t))

def power(rows,vals,observed):
    print('\nVerifier-only operating characteristics, NOT reread verdict criteria.')
    n=len(rows); hi=min(i for i in range(n+1) if score(i,n)[0]>.5); lo=max(i for i in range(n+1) if score(i,n)[1]<.5)
    print('Independent Bernoulli trials conditional on n=',n,'; Wilson 95%: high flag from',hi,'low flag through',lo)
    print('High flag tests identification, low flag tests inverse identification / CUT defeat.')
    print('Distance in correct guesses to high flag:',hi-sum(p.reader[1].guess for p in rows))
    for prob in [.50,.60,.65,.70,.40,.35]:
        pmf=[comb(n,k)*prob**k*(1-prob)**(n-k) for k in range(n+1)]
        assert abs(fsum(pmf)-1)<1e-12
        pos=fsum(pmf[hi:]); neg=fsum(pmf[:lo+1])
        print(f'  true rate {prob:.2f}: P(high)={pos:.6f}, P(low)={neg:.6f}, P(either)={pos+neg:.6f}')
    print('Power diagnostic: a non-flag does not establish blindness, nor does a passing preference rule prove equivalence.')
    # Null keeps both readers' arm-specific mark rates and within-pair dependencies intact.
    rng=Random(340025); z=list(range(n)); x,y=zip(*vals)
    m=2*n; sx=sum(x); sy=sum(y); expect=sx*(m-sy)+sy*(m-sx)
    null=[]
    for _ in range(10000):
        rng.shuffle(z)
        joint=sum(x[2*j]*y[2*other]+x[2*j+1]*y[2*other+1] for j,other in enumerate(z))
        null.append(1-(sx+sy-2*joint)*m/expect)
    null.sort(); matched=sum(t>=observed-1e-12 for t in null)
    print(f'Binary kappa seed-block permutation (10000, seed 340025, ON to ON and CUT to CUT): null 95% [{null[250]:.3f}, {null[9749]:.3f}], >=0.30: {sum(t>=.30 for t in null)}/10000, >=observed: {matched}/10000; plus-one p={(matched+1)/10001:.7g}')

def top_mark_sensitivity(rows):
    """Exploratory supplement documented in AUDIT-NOTES.md; not a filing criterion."""
    change=[(p.reader[1].scores[1]==2)-(p.reader[1].scores[0]==2) for p in rows]
    n=len(change); observed=sum(x!=0 for x in change); q=observed/n
    # Conditional on r nonzero changes and g gains, an empirical bootstrap draw
    # has g, r-g, n-r possible indices causing a gain, loss or unchanged outcome.
    # Count all sequences at or below the margin using exact integer arithmetic.
    full=n**n; threshold=(15*n+99)//100
    choose=[[comb(i,j) for j in range(i+1)] for i in range(n+1)]
    powers=[[i**j for j in range(n+1)] for i in range(n+1)]
    def bad_sequences(r,g):
        wins,losses,same=powers[g],powers[r-g],powers[n-r]
        ways=0
        for d in range(threshold,n+1):
            if same[n-d]==0: continue
            lim=(d-threshold)//2
            ways+=choose[n][d]*same[n-d]*sum(choose[d][w]*wins[w]*losses[d-w] for w in range(lim+1))
        return ways
    # Monotone in g, since switching a negative change to positive cannot lower any resample mean.
    first=[]
    for r in range(n+1):
        low,high=0,r
        while low<high:
            g=(low+high)//2
            if 40*bad_sequences(r,g)<full: high=g
            else: low=g+1
        first.append(low)
    assert first[0]==0 and bad_sequences(n,0)==full and bad_sequences(n,n)==0
    assert change.count(1)>=first[observed]
    def prob(m,t,j): return choose[m][j]*t**j*(1-t)**(m-j)
    print('Exploratory: top-mark NI branch only; ideal infinite-resample percentile, i.i.d. pair model.')
    print(f'  Assumed discordance = observed {observed}/{n}. At this sample count the ideal test needs >= {first[observed]} gains; observed {change.count(1)}.')
    vals=[]
    for delta in [0,-.05,-.15,-.20]:
        rwin=(q+delta)/(2*q); assert 0<rwin<1
        acceptance=fsum(prob(n,q,r)*fsum(prob(r,rwin,i) for i in range(first[r],r+1)) for r in range(n+1))
        vals.append(acceptance)
        print(f'  If true CUT-ON = {delta:+.2f}, P(lower bound > -0.15) = {acceptance:.6f}')
    assert all(x>y for x,y in zip(vals,vals[1:]))
