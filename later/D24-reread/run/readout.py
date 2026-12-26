"""Statistical readout for the *locked* sheets, called by analyze.py unblind.
One paired decision per seed; no third-party stats dependencies.
"""
import math, re
from collections import Counter
from types import SimpleNamespace as Row
from pathlib import Path


def wilson(x,n):
    z=1.96; h=z*z; mid=(x+h/2)/(n+h)
    radius=z*math.sqrt(x*(n-x)/n+h/4)/(n+h)
    return (mid-radius,mid+radius)


def exact(x,n):
    # Two sided equal-tail binomial against 1/2 (= exact McNemar given discordance).
    return min(1.,2*sum(math.comb(n,i) for i in range(min(x,n-x)+1))/2**n)


def tail(x,n,p):
    return math.fsum(math.comb(n,i)*p**i*(1-p)**(n-i) for i in range(x,n+1))


def overlap(n,x,y,a):
    # One-sided hypergeometric: OFF∩OFF increases iff number agreeing increases.
    ways=lambda k:math.comb(x,k)*math.comb(n-x,y-k)
    total=math.comb(n,y)
    assert sum(ways(k) for k in range(max(0,x+y-n),min(x,y)+1))==total
    return sum(ways(k) for k in range(a,min(x,y)+1))/total


def repeat(t):
    lines=[s for s in re.split(r'[~⏎。，？！\s]',t)[:-1] if len(s)>=2]
    return len(set(lines))<len(lines)


def frac(k,n): return f'{k}/{n}'
def share(k,n):
    l,h=wilson(k,n)
    return f'{k}/{n} = {k/n:.4f} ({100*k/n:.1f}%) 95% Wilson [{l:.4f}, {h:.4f}] [{100*l:.1f}%, {100*h:.1f}%] exact two-sided p={exact(k,n):.6g}'


def panel(rows,alt):
    n=len(rows); x=sum(t.new for t in rows); valid=[t for t in rows if t.old is not None]
    m=len(valid); y=sum(t.old for t in valid)
    print('\n'+('PRIMARY MATCHED' if alt=='ON' else 'FOILS ONLY | DESCRIPTIVE')+f' : OFF v {alt} | n={n}')
    print('Astra OFF',share(x,n),f'{alt} {n-x}/{n}')
    print('Original OFF',share(y,m),f'{alt} {m-y}/{m} old ties {n-m}:',[t.seed for t in rows if t.old is None])
    if alt=='ON':
        l,h=wilson(x,n)
        verdict='REPLICATED' if l>.5 else 'REVERSED' if h<.5 else 'INCONCLUSIVE'
        cutoff=min(i for i in range(n+1) if wilson(i,n)[0]>.5)
        print(f'D24 P1 verdict: {verdict} | Wilson z=1.96 excludes 0.50 on OFF side iff >= {cutoff}/{n}, reversed iff <= {n-cutoff}/{n}.')
        print(f'Power reference: Pr(REPLICATED | 0.625)={tail(cutoff,n,.625):.5f}; Pr(REPLICATED | fair coin)={tail(cutoff,n,.5):.5f}')
    # Table conditional on original reader not abstaining
    t2=Counter((t.old,t.new) for t in valid)
    a,b,c,d=[t2[u,v] for u in [True,False] for v in [True,False]]
    assert a+b+c+d==m and a+b==y
    obs=(a+d)/m; pe=((a+b)*(a+c)+(d+c)*(b+d))/m**2
    print(f'Old rows, Astra columns, OFF then {alt}: [[{a}, {b}], [{c}, {d}]]')
    print(f'Agree {a+d}/{m} = {obs:.4f} ({obs*100:.1f}%) | chance {pe:.4f} ({100*pe:.1f}%, {pe*m:.2f} pairs) | kappa {(obs-pe)/(1-pe):.4f} | exact one-sided overlap p={overlap(m,y,a+c,a):.6g}')
    print(f'Disagree {b+c}/{m} = old OFF only {b}, new OFF only {c}; paired OFF difference {c-b:+d}/{m} = {100*(c-b)/m:+.1f} pp; exact two-sided McNemar p={exact(c,b+c):.6g}')
    print(f'Agree on OFF among old OFF {a}/{a+b}; agree on {alt} among old {alt} {d}/{d+c}')
    guess=sum(t.guess for t in rows); orig=sum(t.oguess for t in rows)
    leaked='DETECTABLE' if exact(guess,n)<.05 and guess>n/2 else ('INVERSE' if exact(guess,n)<.05 else 'UNRESOLVED')
    print('OFF-side guesses fresh',share(guess,n),'|',leaked)
    print('OFF-side guesses original',share(orig,n))
    print(f'Guesses and preferences align (fresh): {sum(t.guess==t.new for t in rows)}/{n} (guesses followed, not preceded, own block decisions).')
    print('By arm/reader: ordinal histograms in order 0, 1, 2; 2=reads well.')
    for label,field in [('Astra singleton','marks'),('Original paired','omarks')]:
        grades=[getattr(t,field) for t in rows]
        for arm in ['OFF',alt]:
            hist=[sum(v[arm]==q for v in grades) for q in range(3)]
            print(label,arm,hist,'grade 2',frac(hist[-1],n),'zero',frac(hist[0],n))
        high=sum(v['OFF']>v[alt] for v in grades); low=sum(v['OFF']<v[alt] for v in grades)
        print(f'{label} OFF higher/equal/lower {high}/{n-high-low}/{low}; among unequal {high}/{high+low}; sign p={exact(high,high+low):.6g}')
        for q in (2,0):
            ct=Counter((v['OFF']==q,v[alt]==q) for v in grades)
            u,v=ct[True,False],ct[False,True]
            print(f'{label} grade {q}: both {ct[True,True]}, only OFF {u}, only {alt} {v}, neither {ct[False,False]}, paired diff {100*(u-v)/n:+.1f} pp, McNemar p={exact(u,u+v):.6g}'+(' (floor descriptive)' if q==0 else ''))
    for arms in [['OFF'],[alt],['OFF',alt]]:
        counts=Counter((t.omarks[r],t.marks[r]) for t in rows for r in arms)
        size=sum(counts.values()); diag=sum(counts[q,q] for q in range(3))
        mat=[[counts[i,j] for j in range(3)] for i in range(3)]
        print('Cross-grades',','.join(arms),'old rows/new columns 0..2',mat,'exact agreement',frac(diag,size),'both grade 2',counts[2,2],f'new-grade-2 total {sum(v[2] for v in mat)}/{size}',f'old-grade-2 total {sum(mat[2])}/{size}')
    for half,low in [('early',True),('late',False)]:
        early=[(t,t.arms[i]) for t in rows for i,s in enumerate(t.ids) if (s<=180)==low]
        print('Singleton',half,'grade counts (0,1,2):',[(arm,[sum(r==arm and t.marks[r]==q for t,r in early) for q in range(3)]) for arm in ['OFF',alt]])
    print('Astra chose A',frac(sum(t.choice==0 for t in rows),n),'OFF shown at A',frac(sum(t.arms[0]=='OFF' for t in rows),n))
    print('Strata: unadjusted diagnostics only. Old ties excluded only from OLD and SAME. RHS = OFF guessed correctly.')
    def cut(label,z):
        z=list(z); n1=len(z)
        comp=[t for t in z if t.old is not None]; n0=len(comp)
        print(f'{label:22s} new-OFF {sum(t.new for t in z)}/{n1} | old-OFF {sum(t.old for t in comp)}/{n0} | SAME {sum(t.new==t.old for t in comp)}/{n0} | RHS {sum(t.guess for t in z)}/{n1}')
    for key,q in [('guessed correctly',lambda t:t.guess),('guessed wrong',lambda t:not t.guess),('old guessed wrong',lambda t:not t.oguess),('A is OFF',lambda t:t.arms[0]=='OFF'),('B is OFF',lambda t:t.arms[1]=='OFF'),('pairs 001-090',lambda t:t.j<=90),('pairs 091-180',lambda t:t.j>90),('clear',lambda t:t.strength=='c'),('slight',lambda t:t.strength=='l'),('sense',lambda t:t.reason=='s'),('holds together',lambda t:t.reason=='h'),('stuck',lambda t:t.reason=='r'),('higher OFF grade',lambda t:t.diff>0),('higher other grade',lambda t:t.diff<0),('equal grade',lambda t:t.diff==0),('both grade 1',lambda t:t.marks['OFF']==t.marks[alt]==1),('unequal grades',lambda t:t.diff!=0)]:
        cut(key,filter(q,rows))
    discordant=[t for t in rows if t.diff and (t.diff>0)!=t.new]; n_u=sum(t.diff!=0 for t in rows)
    print('Direct-choice conflicts with higher singleton grade',frac(len(discordant),n_u),'pairs',[t.j for t in discordant])
    print('Repeat: >=2 chars, same completed line or clause at least twice. Order of bits = OFF, other.')
    for code,key in [('01','only '+alt),('00','neither'),('11','both'),('10','only OFF')]:
        cut(code+' repeats '+key,[t for t in rows if t.reps==code])
    print('Original reasons',dict(sorted(Counter(t.oreason for t in rows).items())))
    print(f'New grade-2 winners {sum(t.marks[t.arms[t.choice]]==2 for t in rows)}/{n}; winners marked 0 {sum(t.marks[t.arms[t.choice]]==0 for t in rows)}/{n}')


def report(key,old,sr,pr,gr,P):
    allrows=[]
    for k in key:
        j=k['pair']; o=old[k['old']]; arms=k['arms']; ids=k['sids']; alt=k['alt']
        choice,reason,strength,cue=pr[j]
        marks={r:sr[s][0] for r,s in zip(arms,ids)}
        reps=''.join(str(int(repeat(P[j][arms.index(a)]))) for a in ['OFF',alt])
        allrows.append(Row(j=j,seed=k['seed'],oldid=k['old'],alt=alt,old=o['pref'],new=arms[choice]=='OFF',choice=choice,arms=arms,ids=ids,reason=reason,strength=strength,cue=cue,oreason=o['reason'],guess=arms[gr[j]]=='OFF',oguess=o['guess'],marks=marks,omarks=o['marks'],diff=marks['OFF']-marks[alt],reps=reps))
    assert len({t.seed for t in allrows})==180
    for alt in ['ON','HOT']:
        panel([t for t in allrows if t.alt==alt],alt)
    print('\nSealed-vote ledger | id=pair; oc/nc=old/new choice; grade & repeat order OFF then counterpart. s=sense h=cohesion r=loop c=clear l=slight. Guesses: 1=right. Cue may name losing text.')
    lines=['id\tseed\torig\tother\tsidA\tsidB\tarmA\tpick\toc\tnc\tograde\tngrade\toreason\treason\tstrength\toguess\tnguess\trepeat\tcue']
    for t in allrows:
        win=lambda w: '=' if w is None else ('OFF' if w else t.alt)
        grades=lambda z: str(z['OFF'])+str(z[t.alt])
        data=[f'{t.j:03d}',t.seed,t.oldid,t.alt,*t.ids,t.arms[0],'AB'[t.choice],win(t.old),win(t.new),grades(t.omarks),grades(t.marks),t.oreason,t.reason,t.strength,int(t.oguess),int(t.guess),t.reps,t.cue]
        lines.append('\t'.join(map(str,data)))
    table='\n'.join(lines)+'\n'
    if Path('ledger.tsv').exists(): assert Path('ledger.tsv').read_text()==table
    else:
        with open('ledger.tsv','x',encoding='utf8') as h: h.write(table)
    print(table,end='')
    print('Codebook and deviations: 0=broken 1=almost 2=reads well. No judgement changed. See notes.txt for a pre-seal cue transcription correction and torch warning.')
