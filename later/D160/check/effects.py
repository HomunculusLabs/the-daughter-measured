"""D160-v: direct re-tabulation from assignment-level data and locks."""
from origins import raw, receipt, arm
import itertools as it, math, random, re
from collections import Counter,defaultdict
from statistics import mean,NormalDist,stdev

def planned(pop,flags,target):
    total=sum(map(len,pop)); mix=[len(x)/total for x in pop]
    assert list(map(len,pop))==[3370,2332]
    # Count how many independent rating noises enter each contrast if p is constant.
    affected=sum(2*sum(flags[k]) for k in pop[1])/len(pop[1]);assert sum(flags[k]==(1,1) for k in pop[1])==144
    norm=NormalDist();z=norm.inv_cdf(.975);factor=100*(z+norm.inv_cdf(.8))
    for p,corr in ((.2,0),(.2,.4),(.5,0)):
        var=(1-corr)*p*(1-p)/200
        efficient=math.sqrt(affected*var)*mix[1];full=math.sqrt(4*var);both=math.hypot(full*mix[0],full*mix[1])
        power=lambda s: norm.cdf(target/s-z)+norm.cdf(-target/s-z)
        receipt(f'n=400 h=200 p={p:.2f} paired_r={corr:.2f} MDI_pp known_zeros={factor*efficient:.3f} (power at 7.92={power(efficient):.4f}) affected_unrestricted={factor*full:.3f} weighted_unrestricted={factor*both:.3f} at7.92={power(both):.4f}')
    print('Planning scale only, normal, two-sided alpha 0.05, 80% target. No observed-power argument.')
    return mix

def stats(blocks,mix):
    center=math.fsum(w*mean(x) for x,w in zip(blocks,mix) if w)
    se=math.hypot(*(w*stdev(x)/math.sqrt(len(x)) for w,x in zip(mix,blocks) if w))
    return center,center-1.96*se,center+1.96*se,se

def fmt(result,points=True):
    v,lo,hi,se=result
    if points:return f'{100*v:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] SE={100*se:.3f}'
    return f'{v:+.4f} [{lo:+.4f}, {hi:+.4f}] SE={se:.5f}'

def exact(placebo):
    # Binomial counts by absolute quartet total. Independent whole-quartet display swaps.
    mult=Counter(abs(round(d*4)) for d in placebo if d)
    possibilities=[[(mag*(n-2*i),math.comb(n,i)) for i in range(n+1)] for mag,n in mult.items()]
    threshold=abs(round(sum(placebo)*4)); tail=space=0
    for combination in it.product(*possibilities):
        ways=math.prod(t[1] for t in combination);space+=ways
        if abs(sum(t[0] for t in combination))>=threshold:tail+=ways
    assert space==(1<<sum(mult.values()))
    print('H0 sign symmetry |quartet totals| nonzero',sorted(mult.items()),'tail',tail,'/',space)
    return tail/space

def percentile(blocks,weights):
    # Use raw uniform draws in the same stratum order, not worker bootstrap routines.
    rng=random.Random(16027); b=20000
    draws=[]
    for i in range(b):
        x=0.
        for group,w in zip(blocks,weights):
            if w:
                n=len(group);x+=w*sum(group[int(rng.random()*n)] for _ in range(n))/n
        draws.append(x*100)
    draws.sort()
    def cut(q):
        idx=(b-1)*q;k=int(idx);return draws[k]+(idx-k)*(draws[k+1]-draws[k])
    return f'[{cut(.025):+.2f}, {cut(.975):+.2f}]'

cells=['SU','SP','FU','FP']
# Weights operate on the four cell responses for a fixed manuscript seed. Display identity
# restriction affects the two terms of a within-arm change together, never their denominator.
coeff={'SU':(1,0,0,0),'SP':(0,1,0,0),'FU':(0,0,1,0),'FP':(0,0,0,1),
       'S':(-1,1,0,0),'F':(0,0,-1,1),'Ug':(-1,0,1,0),'Pg':(0,-1,0,1),'D':(1,-1,-1,1),
       'Uacc':(.5,0,.5,0),'Pacc':(0,.5,0,.5),'A':(-.5,.5,-.5,.5)}

def item(metric,seed,c,obs,views):
    v=obs['grade',seed,c][3];g=obs['guess',seed,c][3]
    return {'top':int(v=='2'),'broken':int(v=='0'),'score':int(v),'guess':int(g=='SF'[c//2]),'box':int(('□' in views[seed][c])==(c>=2))}[metric]

def audit_cells(obs,subs,flags):
    for role in ['grade','guess']:
        for h,keys in enumerate(subs):
            print(role,'H',h)
            for c,name in enumerate(cells):
                x=Counter(obs[role,k,c][3] for k in keys);hist=[x[letter] for letter in ('012' if role=='grade' else 'SF')]
                num=x['2' if role=='grade' else name[0]]
                receipt(f'{name}: {hist} {num}/{len(keys)} {100*num/len(keys):.2f}%')
    for a,word in enumerate(arm):
        for on in [0,1]:
            d=defaultdict(lambda:[0,0,0]); selected=0
            for k in subs[1]:
                bucket=d[obs['grade',k,0][0]]
                if flags[k][a]==on:
                    selected+=1;bucket[2]+=1
                    for c in range(2):bucket[c]+=int(obs['grade',k,2*a+c][3]=='2')
            n=len(d);u,p,t=map(sum,zip(*d.values()));assert n==50 and t==selected
            dif=(p-u)/t;err=math.sqrt(n/(n-1)*sum((pp-uu-dif*m)**2 for uu,pp,m in d.values()))/t
            receipt(f'H1 {word} '+('changed' if on else 'identical')+f' union {u}/{t} preserve {p}/{t} diff '+fmt((dif,dif-1.96*err,dif+1.96*err,err)))

def run_metrics(obs,subs,flags,views,mix,target):
    audit_cells(obs,subs,flags)
    limits={};checks=0
    for metric in ['top','broken','score','guess','box']:
        role='guess' if metric in ('guess','box') else 'grade'
        print('Recomputed',metric,'(SU SP FU FP order)')
        codes={'top':cells+['Ug','Pg','S','F','D','S0','F0','D0'],'broken':['D','D0'],'score':['D','D0'],'guess':cells+['Uacc','Pacc','A','A0'],'box':cells+['Uacc','Pacc','A','A0']}[metric]
        bins=[[[] for _ in range(50)] for _ in range(2)];bad=[set(),set()];y={}
        for h,seeds in enumerate(subs):
            for k in seeds:
                q,=set(obs[role,k,c][0] for c in range(4));bins[h][q].append(k)
                if not all(obs[role,k,c][-1] for c in range(4)):bad[h].add(q)
                y[k]=[item(metric,k,c,obs,views) for c in range(4)]
        assert all(len(b)==4 for r in bins for b in r)
        def contrast(z,code):return sum(a*b for a,b in zip(z,coeff[code.rstrip('0')]))
        def measure(k,code):return contrast([val if not code.endswith('0') or flags[k][c//2] else 0 for c,val in enumerate(y[k])],code)
        data={code:[[sum(measure(k,code) for k in b)/4 for b in group] for group in bins] for code in codes}
        for label,w in [('H0',[1,0]),('H1',[0,1]),('frame',mix)]:
            for code in codes:
                if label=='H0' and code.endswith('0'):assert not any(data[code][0]);continue
                result=stats(data[code],w)
                formatted=f'{label:6s} {code:5s} '+fmt(result,metric!='score')
                receipt(formatted); checks+=1
                if metric=='top' and code in ('D','D0') and label=='frame':
                    limits[code]=result
                    assert target<result[1]<=0<=result[2]
                    receipt(f'decision {code} UNRESOLVED excludes old magnitude in predicted direction')
        if metric=='top':
            p=exact(data['D'][0]);receipt(f'unrestricted H0 negative control {fmt(stats(data["D"],[1,0]))} exact sign randomization p={p:.6f}')
        if metric=='box':
            # Extra audit of the mechanical rule. Deterministic predictions have no
            # reader effect, but the menus happen to be different by session.
            print('Supplement: mechanical box rule, no stochastic reader; by assigned guess book only')
            for who in range(1,5):
                bycell=[];eligible=[]
                for c in range(4):
                    bycell.append(sum(w*mean(y[k][c] for k in keys if obs[role,k,c][1]==who) for w,keys in zip(mix,subs)))
                    eligible.append(mix[1]*mean(flags[k][c//2] for k in subs[1])*mean(y[k][c] for k in subs[1] if flags[k][c//2] and obs[role,k,c][1]==who))
                print('guess book',who,' '.join(f'{key}:{100*contrast(bycell,key):+.2f}' for key in ['Uacc','Pacc','A']),f'restricted_acc:{100*contrast(eligible,"A"):+.2f}')
            print('mechanical rule: quartet bootstrap A',percentile(data['A'],mix),'A0',percentile(data['A0'],mix))
        if metric in ('top','guess'):
            for code in (['D0','D'] if metric=='top' else ['A','A0']):
                clean=[[v for q,v in enumerate(block) if q not in bad[h]] for h,block in enumerate(data[code])]
                receipt(f'witness clean only {code} quartets by H {list(map(len,clean))} {fmt(stats(clean,mix))}')
                if code!='A0':
                    name=code if metric=='top' else 'classifier accuracy change bootstrap'
                    receipt(f'{name} frame {percentile(data[code],mix)} H1 {percentile(data[code],[0,1])}')
                # Coarser post-hoc stress test: the same five quartets form a common
                # presentation pack across readers, both strata combined before estimating SE.
                packages=[sum(mix[h]*mean(data[code][h][i:i+5]) for h in range(2)) for i in range(0,50,5)]
                ctr=mean(packages);err=stdev(packages)/math.sqrt(len(packages));z=2.2622
                print('Post-hoc descriptive 10-pack sensitivity, t9 2.2622',code,fmt((ctr,ctr-z*err,ctr+z*err,err)))
            # Recalculate session and leave-one-out differences from their own subsets.
            for who in range(1,5):
                for alone in (True,False):
                    v=[0.]*4;restricted=[0.]*4
                    for h,keys in enumerate(subs):
                        for c in range(4):
                            these=[k for k in keys if (obs[role,k,c][1]==who)==alone]
                            act=[k for k in these if flags[k][c//2]]
                            v[c]+=mix[h]*mean(y[k][c] for k in these)
                            if h:restricted[c]+=mix[h]*sum(flags[k][c//2] for k in keys)/len(keys)*mean(y[k][c] for k in act)
                    cc=['Ug','Pg','D'] if role=='grade' else ['Uacc','Pacc','A']
                    answers=[contrast(v,t) for t in cc]+[contrast(restricted,cc[-1])]
                    line=next(s for s in raw.splitlines() if s.strip().startswith(f'{role} {who} only '));piece=line.split('|')[int(not alone)]
                    found=[float(t) for t in re.findall(r':([+-]\d+\.\d+)',piece)]
                    assert len(found)==4 and all(abs(t*100-val)<.00500001 for t,val in zip(answers,found)),(piece,answers)
                print('checked',line.strip())
    print('Quartet normal 95% interval lines checked:',checks,'; sign and bootstrap 20000, seed=16027; no decision flip.')
    assert set(limits)=={'D0','D'}
    return limits
