"""Audit D34-reread from independently relabeled raw ratings (not comparison.tsv).
All published statistics are keyed to the precise corresponding line in the target.
"""
import sys
sys.dont_write_bytecode=True
import re, math
from collections import Counter
from fractions import Fraction
from pathlib import Path
import torch
from redo_join import build, sha, OLD, NEW, W, HASH
torch.set_num_threads(1)
assert torch.get_num_threads()==1
Z=1.959964

def score(k,n):
    # Invert the score test in count coordinates.
    mid=2*k+Z**2; width=Z*math.sqrt(Z**2+4*k*(n-k)/n)
    return ((mid-width)/(2*(n+Z**2)), (mid+width)/(2*(n+Z**2)))

def prop(k,n):
    lo,hi=score(k,n)
    return f'{k}/{n} = {k/n:.3f} [{lo:.3f}, {hi:.3f}]'

def oldprop(k,n):
    lo,hi=score(k,n)
    return f'{k/n:.3f} ({k} of {n}) [{lo:.3f}, {hi:.3f}]'

def multipliers(n):
    # Produce bootstrap frequency vectors; initial row is the empirical sample.
    ix=torch.randint(n,(10000,n),generator=torch.Generator(device='cpu').manual_seed(0))
    h=torch.zeros(10001,n,dtype=torch.float64); h[0].fill_(1)
    h[1:].scatter_add_(1,ix,torch.ones_like(ix,dtype=h.dtype))
    assert h.sum(1).eq(n).all()
    return h

def bounds(x):
    # kthvalue uses 1-based ranks. Drop row 0 from order statistics.
    assert torch.isfinite(x).all()
    return (x[0].item(),x[1:].kthvalue(251).values.item(),x[1:].kthvalue(9750).values.item())

def means(mult,x): return bounds((mult@torch.tensor(x,dtype=torch.float64))/len(x))
def report(ci):return '%+.3f [%+.3f, %+.3f]'%ci
def pp(ci):return '%+.1f pp [%+.1f, %+.1f]'%tuple(100*v for v in ci)

def mat(data,k):
    cnt=Counter(data); tab=[[cnt[i,j] for j in range(k)] for i in range(k)]
    n=sum(cnt.values()); hits=sum(cnt[i,i] for i in range(k))
    assert sum(map(sum,tab))==n
    chance=Fraction(sum(sum(tab[i])*sum(row[i] for row in tab) for i in range(k)),n*n)
    ka=1-Fraction(n-hits,n)/(1-chance)
    return tab,hits,float(chance),float(ka)

def hyper(table):
    # Draw old ON selections from new marginals, sum attainable diagonals >= observed.
    a,b=table[0];c,d=table[1];n=a+b+c+d
    denom=math.comb(n,a+b); ok=0; numer=0; passing=0
    for i in range(max(0,a-d),min(a+b,a+c)+1):
        ways=math.comb(a+c,i)*math.comb(b+d,a+b-i)
        hits=i+(d-a+i)
        if hits>=a+d:numer+=ways
        if hits/n>=.65: passing+=ways
        ok+=ways
    assert ok==denom
    return numer/denom,passing/denom

def kboot(mult,rows):
    # Pair counts of (both yes, old yes, new yes) give kappa without per-poem resampling.
    x=[]
    for r in rows:
        one={i for i in (0,1) if r['o'][i]==2}; two={i for i in (0,1) if r['a'][i]==2}
        x.append([len(one&two),len(one),len(two)])
    joint,old,new=(mult@torch.tensor(x,dtype=torch.float64)).T
    size=2*len(rows)
    return bounds((2*size*joint-2*old*new)/(size*(old+new)-2*old*new))

def audit():
    data,summary,anchor=build()
    lines=summary.splitlines(); matched=set()
    def evidence(lno,*values):
        # Specific locations prevent accidental matches of unrelated numbers elsewhere.
        msg=' | '.join(map(str,values))
        for value in values: assert str(value) in lines[lno-1], (lno,value,lines[lno-1])
        print(f'L{lno} OK {msg}');matched.add(lno)
    evidence(1,'D34-reread','D24 rubric','L0H0','P3','runner-astra');evidence(2,OLD.name)
    evidence(23,'180 unique seeds','360/360 exact displayed texts');evidence(24,'sheet 1 masked 120 pairs (240 poems) of 221 tried','sheet 2 layout 60 pairs (120 poems) of 97 tried','Divergence by character 40','80 characters, T=0.85, pointer on')
    evidence(25,'CPU threads 1','10000','torch seed 0','95%','z=1.959964')
    for sh,n in [(1,120),(2,60)]:
        rows=sorted((r for r in data if r['sh']==sh),key=lambda r:r['num'])
        assert len(rows)==n and [r['num'] for r in rows]==list(range(1,n+1))
        mult=multipliers(n); results={}; change={}; level={}; wins={}
        evidence(27 if sh==1 else 96,'SHEET '+str(sh),'primary' if sh==1 else 'secondary')
        print('Sheet',sh,'source rows sorted by original pair number. Rating categories 0 broken, 1 almost, 2 reads well; within each seed ON then CUT.')
        for who,start,label in [('o',30 if sh==1 else 99,'Opus'),('a',47 if sh==1 else 115,'Astra')]:
            evidence(start-1,label)
            w=[r[who] for r in rows]; a,b,chosen,why,guessed,first=map(list,zip(*w))
            assert all(i in (0,1) for i in chosen+guessed+first)
            change[who]=[(j==2)-(i==2) for i,j in zip(a,b)]
            level[who]=[((j==2)+(i==2))/2 for i,j in zip(a,b)]
            wins[who]=chosen
            for h,(arm,m) in enumerate([('ON',a),('CUT',b)]):
                counts=[m.count(k) for k in range(3)]; cts='/'.join(map(str,counts))
                evidence(start+h,arm+':',f'marks 0/1/2 = {cts}',prop(counts[2],n),f'mean {sum(m)/n:.3f}')
                if who=='o': assert f'{arm:<3}  reads well (2) {oldprop(counts[2],n)}, almost (1) {counts[1]}, broken (0) {counts[0]}' in anchor
            delta=change[who]; z=means(mult,delta); won=sum(chosen); got=sum(guessed)
            evidence(start+2,report(z),pp(z),f'gained {delta.count(1)}, lost {delta.count(-1)}, same {delta.count(0)}')
            evidence(start+3,'broken: '+report(means(mult,[(j==0)-(i==0) for i,j in zip(a,b)])),'mean mark: '+report(means(mult,[j-i for i,j in zip(a,b)])))
            evidence(start+4,f'Preferred CUT {won}, ON {n-won}, ties 0',prop(won,n))
            evidence(start+5,prop(got,n),f'same as preferred {sum(i==j for i,j in zip(chosen,guessed))}/{n}')
            if who=='o':
                for s in ['CUT minus ON, reads well: '+report(z),'CUT poem picked out: '+oldprop(got,n),'decided pairs '+oldprop(won,n)]: assert s in anchor
            for j,ok in enumerate((1,0)):
                sub=[p for p,g in zip(chosen,guessed) if g==ok];evidence(start+6+j,prop(sum(sub),len(sub)))
            evidence(start+8,prop(sum(i==j for i,j in zip(chosen,first)),n),f'CUT shown first {sum(first)}')
            evidence(start+9,'s/r/h '+' '.join(str(why.count(k)) for k in 'srh'))
            ordered=sorted(rows,key=lambda r:r['num' if who=='o' else 'id'])
            for j in [0,1]:
                x=[r[who] for r in ordered[j*(n//2):(j+1)*(n//2)]]; t=len(x)
                evidence(start+10+j,f'CUT chosen {sum(v[2] for v in x)}/{t}, good ON {sum(v[0]==2 for v in x)}/{t}, CUT {sum(v[1]==2 for v in x)}/{t}')
            bot,top=score(got,n); blind=not(bot<=0.5<=top)
            good=z[1]>-.15; pref=score(won,n)[1]>=.5 and n>0
            evidence(start+12,f'Identification flagged: {blind}',f'5 pp loss excluded: {z[1]>-.05}')
            if sh==1:evidence(start+13,f'P3 good (> -0.15) {good}, preference upper (>= 0.5) {pref}, P3 pass {good and pref}')
            results[who]=(good and pref,blind,z[2]<=-.15 or not pref)
        # Reconstruct all pair and per-poem comparisons from these records.
        offset=63 if sh==1 else 130
        agree=lambda r:r['a'][2]==r['o'][2]
        tt,hits,p0,k=mat(zip(wins['o'],wins['a']),2);p,nullgate=hyper(tt)
        evidence(offset,'Preference table ON/CUT',tt)
        evidence(offset+1,prop(hits,n),f'discordant {n-hits}/{n}',f'chance {p0:.3f}',f'kappa {k:.3f}',f'p={p:.6g} ({p:.12f})')
        choice=hits/n>=.65 and p<.05
        evidence(offset+2,f'>= 0.65 and p < 0.05: {choice}')
        print(f'Null chance of crossing raw agreement threshold with held margins={nullgate:.9g}')
        tests=[lambda r:r['o'][0]!=r['o'][1],lambda r:r['o'][3]=='r',lambda r:r['a'][3]=='r',lambda r:r['o'][5]==r['a'][5]]
        for i,test in enumerate(tests):
            for j in [0,1]:
                sub=[x for x in rows if test(x)!=bool(j)]
                evidence(offset+3+2*i+j,prop(sum(map(agree,sub)),len(sub)))
        cells=[(r['o'][i],r['a'][i]) for r in rows for i in [0,1]]; size=len(cells)
        tt,h,p0,k=mat(cells,3);evidence(offset+11,tt)
        evidence(offset+12,f'Exact marks {h}/{size} = {h/size:.3f}; chance {p0:.3f}; unweighted kappa {k:.3f}')
        for i in range(3):
            tot=sum(tt[i]); evidence(offset+13+i,f'Old mark {i}: retained {tt[i][i]}/{tot}; old count {tot}; new count {sum(z[i] for z in tt)}')
        tt,h,p0,k=mat(((i==2,j==2) for i,j in cells),2);(neither,astr),(opus,both)=tt
        ka,lo,hi=kboot(mult,rows); assert abs(k-ka)<1e-12
        evidence(offset+16,'Good table',tt)
        evidence(offset+17,f'Good agreement {h}/{size} = {h/size:.3f}; chance {p0:.3f}; binary kappa {ka:.3f} [{lo:.3f}, {hi:.3f}]')
        evidence(offset+18,f'Opus {opus+both}/{size}, Astra {astr+both}/{size}; both good {both}/{size}; only Opus {opus}, only Astra {astr}, neither {neither}; both/union {both}/{size-neither}')
        kpass=ka>=.30 and lo>0
        evidence(offset+19,f'>= 0.30 and lower > 0: {kpass}')
        for j,x in enumerate([change,level,wins]):
            value=means(mult,[v-u for v,u in zip(x['a'],x['o'])]); evidence(offset+20+j,report(value),pp(value) if j<2 else 'CUT win share')
        g=Counter((r['o'][4],r['a'][4]) for r in rows)
        evidence(offset+23,'neither '+' '.join(str(g[q]) for q in [(1,1),(1,0),(0,1),(0,0)]))
        if sh==1:
            assert results['o']==(True,False,False)
            p3,leak,defeat=results['a']
            if p3 and not leak and choice and kpass: status='REPLICATED'
            elif not leak and defeat: status='REFUTED'
            elif p3 or leak: status='PARTIAL'
            else: status='INCONCLUSIVE'
            evidence(157,f'PRIMARY P3={p3}; blind flag={leak}; choice gate={choice}; good gate={kpass}. VERDICT {status}')
            primary=rows
            for j,co in enumerate([True,False]):
                r=next(r for r in data if r['sh']==1 and agree(r)==co); idx=87+4*j
                evidence(idx,f"new #{r['id']:03d}, original #{r['num']}, seed {r['seed']}")
                arm=['ON','CUT']
                for t in [0,1]:evidence(idx+t+1,f"{arm[t]} {r['text'][t]} Opus {r['o'][t]}, Astra {r['a'][t]}")
                evidence(idx+3,f"Opus chose {arm[r['o'][2]]} ({r['o'][3]}), Astra chose {arm[r['a'][2]]} ({r['a'][3]}): {r['note']}")
                if co:
                    assert (r['id'],r['o'][:3],r['a'][:3])==(2,[2,1,0],[2,0,0])
                    quoted=['你教我聽。','我教你教你教你教我教你說這麼早。']
                else:
                    assert (r['id'],r['o'][:4],r['a'][:4])==(1,[2,2,1,'h'],[1,0,0,'s'])
                    quoted=['愛如初。','亦心來生君影']
                assert all(q in text for q,text in zip(quoted,r['text']))
            assert (opus+both)==2*(astr+both)
        else:
            t=Counter((b.count('~')>a.count('~'))-(b.count('~')<a.count('~')) for a,b in (r['text'] for r in rows))
            evidence(154,f'ties {t[1]} {t[-1]} {t[0]}')
    unequal=[r for r in primary if len(r['text'][0])!=len(r['text'][1])]
    m=len(unequal); n=len(primary); short=lambda r:len(r['text'][1])<len(r['text'][0]); wins=sum(map(short,unequal))
    evidence(160,prop(wins,m),f'ties skipped {n-m}',f'half-credit accuracy {(wins+(n-m)/2)/n:.3f}')
    for j,(who,attr) in enumerate([('o',4),('o',2),('a',4),('a',2)]):evidence(161+j,prop(sum(x[who][attr]==short(x) for x in unequal),m))
    evidence(165,prop(sum(r['o'][4]==r['a'][4] for r in primary),n))
    for i in range(3):
        sub=[r for r in primary if r['a'][4]+r['o'][4]==2-i];evidence(166+i,prop(sum(map(agree,sub)),len(sub)))
    print('All comparisons matched at reported precision. Secondary results descriptive only.')
    check_docs(lines,matched)
    return primary,status

def check_docs(lines,matched):
    # Source lines supporting numbers for each paragraph (includes design labels, thresholds and examples).
    sources={2:[1],4:[1],8:[1,34,51,64,81,157],10:[2,23],12:[1,25,27,30,31],16:[30,31,32,34,35],17:[47,48,49,51,52],19:[1,49,51,59,60],20:[64,65,67,73],21:[75,76,80,81,82],22:[52],24:[96,99,100,103,104,115,116,119,120,131,147],26:[27,160,162,164,167],30:[83,84],32:[87,91],36:[24]}
    token=re.compile(r'\d+/\d+|[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?%?')
    for doc in ('brief.md','index_line.txt'):
        msg=(NEW/doc).read_text();count=0
        if doc=='brief.md':
            assert msg.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
            assert re.findall('^## (.+)$',msg,re.M)==['Verified','What it means','Open questions']
            qs=re.findall('“([^”]+)”',msg); assert qs==['你教我聽。','我教你教你教你教我教你說這麼早。','愛如初。','亦心來生君影']
        else: assert len(msg.splitlines())==1
        for n,line in enumerate(msg.splitlines(),1):
            vals=token.findall(line)
            if not vals:continue
            evidence=sources[n] if doc=='brief.md' else [1,34,47,48,49,51,52,64,80,81,157,160]
            assert set(evidence)<=matched
            for value in vals:
                assert any(value in lines[k-1] for k in evidence),(doc,n,value,evidence)
            print(doc,'line',n,'tokens',','.join(vals),'source lines',','.join(map(str,evidence)))
            count+=len(vals)
        print('PASS',doc,count,'numeric tokens, contextual output lines and source derivations; all literal. Direction of 22.5-point drop given by -22.5 in source.')
    print('PASS titles, sections, index format, four exact quotes, selected example IDs, arm direction and marks.')

if __name__=='__main__':
    primary,verdict=audit(); print('Registered verdict from fresh code:',verdict)
