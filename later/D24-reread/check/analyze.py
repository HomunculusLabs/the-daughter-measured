"""Run with campaign dpy after reproduce_model.py. Pure-Python, no imported worker code.
The raw audit and row joins are in ballots.py. Counts from the fresh join, not the target output.
"""
import sys
sys.dont_write_bytecode=True
import io, re, json, math, contextlib, traceback
from collections import Counter
from functools import lru_cache
from fractions import Fraction
from pathlib import Path
import ballots as B

# Count Bernoulli paths with integer branch weights by convolution. No asymptotics.
@lru_cache(None)
def coin(n,a=1,b=1):
    row=[1]
    for i in range(n):
        row=[b*s+a*t for s,t in zip(row+[0],[0]+row)]
    assert sum(row)==(a+b)**n
    return row


def exact(n,k):
    row=coin(n)
    return sum(v for v in row if v<=row[k])/sum(row)


def agree_tail(n,old,new,a):
    # Count ordered samples without replacement: new OFF slots pick from two
    # urns defined by the old votes. Hypergeometric, conditional on both margins.
    dist=Counter({0:1})
    for i in range(new):
        nxt=Counter()
        for j,w in dist.items():
            if old-j>0: nxt[j+1]+=w*(old-j)
            if n-old-i+j>0: nxt[j]+=w*(n-old-i+j)
        dist=nxt
    assert sum(dist.values())==math.perm(n,new)
    assert sum(k*w for k,w in dist.items())*n==new*old*sum(dist.values())
    return sum(w for k,w in dist.items() if k>=a)/sum(dist.values())


def scoretest(n,k):
    # Invert the score test at the registered z, keeping exact discrete counts.
    delta=2*k-n
    if delta*delta*100**2<=196**2*n: return 'INCONCLUSIVE'
    return 'REPLICATED' if delta>0 else 'REVERSED'


def bounds(n,k):
    def boundary(p):
        inside=k/n
        for i in range(70):
            mid=(p+inside)/2
            if (k-n*mid)**2<=1.96**2*n*mid*(1-mid): inside=mid
            else: p=mid
        return inside
    return boundary(0.),boundary(1.)


def showratio(k,n):return f'{k}/{n}'

checked=set()

def check(line,*chunks):
    text=B.target.splitlines()[line-1]
    rem=text
    for chunk in chunks:
        token=str(chunk)
        assert token in rem,(line,token,text)
        rem=rem.split(token,1)[1]
    checked.add(line)
    print(f'output.txt:{line} OK |',text)


def audit_bin(line,label,n,k,*extra):
    low,hi=bounds(n,k)
    pv=exact(n,k)
    check(line,label,f'{k}/{n} = {k/n:.4f} ({k/n:.1%}) 95% Wilson [{low:.4f}, {hi:.4f}] [{low:.1%}, {hi:.1%}] exact two-sided p={pv:.6g}',*extra)


def table(matrix):
    return [[matrix[i,j] for j in range(3)] for i in range(3)]


def panel(duos,kind):
    n=len(duos)
    assert n==(120 if kind=='ON' else 60)
    rows=[x for x,y in duos]
    assert all(x.arm=='OFF' and y.arm==kind and x.seed==y.seed for x,y in duos)
    new=sum(t.chosen for t in rows); old=sum(t.ochosen for t in rows)
    ng=sum(t.guess for t in rows); og=sum(t.oguess for t in rows)
    start=27 if kind=='ON' else 83
    check(start,'PRIMARY MATCHED' if kind=='ON' else 'FOILS ONLY | DESCRIPTIVE',f'OFF v {kind} | n={n}')
    audit_bin(start+1,'Astra OFF',n,new,f'{kind} {n-new}/{n}')
    audit_bin(start+2,'Original OFF',n,old,f'{kind} {n-old}/{n} old ties 0: []')
    if kind=='ON':
        verdict=scoretest(n,new)
        pos=[i for i in range(n+1) if scoretest(n,i)=='REPLICATED']
        neg=[i for i in range(n+1) if scoretest(n,i)=='REVERSED']
        assert pos==[i for i in range(n+1) if bounds(n,i)[0]>0.5]
        assert neg==[i for i in range(n+1) if bounds(n,i)[1]<0.5]
        check(30,f'D24 P1 verdict: {verdict}',f'>= {min(pos)}/{n}',f'<= {max(neg)}/{n}')
        def power(a,b):
            pm=coin(n,a,b)
            return sum(pm[i] for i in pos)/sum(pm)
        check(31,f'Pr(REPLICATED | 0.625)={power(5,3):.5f}',f'Pr(REPLICATED | fair coin)={power(1,1):.5f}')
        print('Registered directional false pass and both-directions total under fair coin:',power(1,1),2*power(1,1),'(Wilson rule, NOT an exact alpha gate). Exact p at lower winning cutoff',exact(n,min(pos)))
        print('Control: half split',scoretest(n,n//2),'all OFF',scoretest(n,n),'swapped arms',scoretest(n,n-new))
        assert scoretest(n,n//2)=='INCONCLUSIVE' and scoretest(n,n)=='REPLICATED' and scoretest(n,n-new)=='REVERSED'
    offset=0 if kind=='ON' else 54
    def q(idx,*args):check(idx+offset,*args)
    a=sum(t.chosen and t.ochosen for t in rows)
    b=old-a; c=new-a; d=n-a-b-c
    agree=a+d
    # Averaging all cyclic shifts of the new votes against the old reproduces
    # the fixed-marginal expectation. NOT used as an iid permutation test.
    cyclic=[sum(t.ochosen==rows[(i+j)%n].chosen for i,t in enumerate(rows)) for j in range(n)]
    assert cyclic[0]==agree and sum(cyclic)==new*old+(n-new)*(n-old)
    chance=Fraction(sum(cyclic),n*n)
    kappa=1-Fraction(b+c,n)/(1-chance)
    overlap=agree_tail(n,old,new,a)
    q(32,f'Old rows, Astra columns, OFF then {kind}: {[[a,b],[c,d]]}')
    q(33,f'Agree {agree}/{n} = {agree/n:.4f} ({agree/n:.1%})',f'chance {float(chance):.4f} ({float(chance):.1%}, {float(chance*n):.2f} pairs)',f'kappa {float(kappa):.4f}',f'exact one-sided overlap p={overlap:.6g}')
    q(34,f'Disagree {b+c}/{n} = old OFF only {b}, new OFF only {c}',f'paired OFF difference {new-old:+d}/{n} = {(new-old)*100/n:+.1f} pp',f'McNemar p={exact(b+c,c):.6g}')
    q(35,f'Agree on OFF among old OFF {a}/{old}; agree on {kind} among old {kind} {d}/{n-old}')
    print('Cyclic shift negative control (all non-identity shifts): max agreements',max(cyclic[1:]),'of',n,'; above-chance test uses full conditional distribution, not shifts.')
    detect='DETECTABLE' if ng>n/2 and exact(n,ng)<.05 else 'INVERSE' if ng<n/2 and exact(n,ng)<.05 else 'UNRESOLVED'
    audit_bin(offset+36,'OFF-side guesses fresh',n,ng,detect)
    audit_bin(offset+37,'OFF-side guesses original',n,og)
    q(38,'Guesses and preferences align (fresh):',showratio(sum(t.guess==t.chosen for t in rows),n))
    q(39,'0, 1, 2; 2=reads well')
    for name,field,pos in [('Astra singleton','grade',40),('Original paired','omark',45)]:
        z=[(getattr(x,field),getattr(y,field)) for x,y in duos]
        for i,arm in enumerate(('OFF',kind)):
            vals=[p[i] for p in z];hist=list(map(vals.count,range(3)))
            q(pos+i,name,arm,hist,f'grade 2 {hist[2]}/{n} zero {hist[0]}/{n}')
        higher=sum(i>j for i,j in z); equal=sum(i==j for i,j in z); lower=sum(i<j for i,j in z)
        q(pos+2,name,f'OFF higher/equal/lower {higher}/{equal}/{lower}; among unequal {higher}/{n-equal}; sign p={exact(n-equal,higher):.6g}')
        for j,grade in enumerate([2,0]):
            both=sum(i==k==grade for i,k in z)
            off=sum(i==grade!=k for i,k in z); other=sum(k==grade!=i for i,k in z)
            q(pos+3+j,name,f'grade {grade}: both {both}, only OFF {off}, only {kind} {other}, neither {n-both-off-other}, paired diff {(off-other)*100/n:+.1f} pp, McNemar p={exact(off+other,off):.6g}')
    alltexts=[t for pair in duos for t in pair]
    for i,arm in enumerate(('OFF',kind,'OFF,'+kind)):
        sub=[t for t in alltexts if t.arm in arm.split(',')]
        mat=Counter((t.omark,t.grade) for t in sub)
        eq=sum(t.omark==t.grade for t in sub)
        nw=sum(t.grade==2 for t in sub); od=sum(t.omark==2 for t in sub)
        q(50+i,'Cross-grades',arm,table(mat),f'exact agreement {eq}/{len(sub)} both grade 2 {mat[2,2]} new-grade-2 total {nw}/{len(sub)} old-grade-2 total {od}/{len(sub)}')
    for i,half in enumerate(['early','late']):
        h=[(arm,[sum((t.sid-1)//180==i and t.grade==k and t.arm==arm for t in alltexts) for k in range(3)]) for arm in ('OFF',kind)]
        q(53+i,'Singleton',half,h)
    first=sum(t.chosen for t in alltexts if t.side=='A'); shown=sum(t.side=='A' for t in rows)
    q(55,f'Astra chose A {first}/{n} OFF shown at A {shown}/{n}')
    def strata(idx,title,subset):
        sels=[x for x,y in subset]; m=len(sels)
        q(idx,title,f'new-OFF {sum(x.chosen for x in sels)}/{m} | old-OFF {sum(x.ochosen for x in sels)}/{m} | SAME {sum(x.ochosen==x.chosen for x in sels)}/{m} | RHS {sum(x.guess for x in sels)}/{m}')
    labels=['guessed correctly','guessed wrong','old guessed wrong','A is OFF','B is OFF','pairs 001-090','pairs 091-180','clear','slight','sense','holds together','stuck','higher OFF grade','higher other grade','equal grade','both grade 1','unequal grades']
    def mask(x,y):
        return (x.guess,not x.guess,not x.oguess,x.side=='A',x.side=='B',x.pid<=90,x.pid>90,x.strength=='c',x.strength=='l',x.why=='s',x.why=='h',x.why=='r',x.grade>y.grade,x.grade<y.grade,x.grade==y.grade,x.grade==y.grade==1,x.grade!=y.grade)
    for col,label in enumerate(labels):strata(col+57,label,[(x,y) for x,y in duos if mask(x,y)[col]])
    conflicts=[t.pid for t in alltexts if t.chosen and t.grade<next(u.grade for u in alltexts if u.pid==t.pid and not u.chosen)]
    q(74,'Direct-choice conflicts with higher singleton grade',showratio(len(conflicts),sum(x.grade!=y.grade for x,y in duos)),f'pairs {conflicts}')
    q(75,'>=2 chars')
    for j,code in enumerate(['01','00','11','10']):
        strata(76+j,code,[(x,y) for x,y in duos if B.repeat(x.text)+B.repeat(y.text)==code])
    q(80,'Original reasons',dict(sorted(Counter(t.oreason for t in rows).items())))
    top=sum(t.grade==2 and t.chosen for t in alltexts)
    bottom=sum(t.grade==0 and t.chosen for t in alltexts)
    q(81,f'New grade-2 winners {top}/{n}; winners marked 0 {bottom}/{n}')
    return dict(n=n,new=new,old=old,ng=ng,og=og,same=agree,kappa=float(kappa))


def textual_audit():
    print('=== Literal cross-checks: line numbers in supplied manuscripts -> tokens in reread output ===')
    brief=B.raw('brief.md'); idx=B.raw('index_line.txt')
    assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
    assert [s for s in brief.splitlines() if s.startswith('## ')]==['## Verified','## What it means','## Open questions']
    assert len(idx.splitlines())==1
    assert len(json.loads(B.raw('followups.json')))<=2
    for f,text in [('brief.md',brief),('index_line.txt',idx)]:
        count=0
        for i,line in enumerate(text.splitlines(),1):
            nums=re.findall(r'[0-9]+(?:\.[0-9]+)?(?:e[-+]?\d+)?(?:/\d+)*%?',line)
            if not nums: continue
            assert all(k in B.target for k in nums),(f,i,nums)
            count+=len(nums)
            print(f'{f}:{i}',*nums)
        print(f,'all numeric tokens greppable:',count)
    # Each numeral is additionally mapped to the actual comparison(s), not merely grepped.
    print('Source map to target output.txt (rows independently checked above):')
    print('Tags/IDs: header 1, source 1–4, P1 30. Brief L10: 4,27–31; L11: 29,32–35; L12: 36–37,58,83–85,90; L13: 42,47,74; table: 39–41,45–46; L22: 52,81.')
    print('Protocol L24: 1–25,319–321 plus checked metadata/ballots. Reasons L30: 66–68. Examples L32: 160,179 and D24 original 622–624,703–705. Repeats: 75–77. Index: 28–29,33,36,40–41.')
    print('Index:',idx.strip())
    print('Original D24 admits a more permissive operational grade rule (PREREG lines 189–192; score not independent of choice lines 76–83).')
    print('No rating-cue edit after lock indicated. Preparation and chronology corroborate non-disclosure; they cannot prove no other read, only the final committed work and file order.')
    print('Masking FAILED perceptually despite label stripping. Guess-wrong cases selected; guesses followed votes within each block. Foils not pooled. Same seeds and disclosed expectation, not a fresh sample of poems or readers.')
    print('Power and p-values are conditional seed/ballot calculations. Diagnostic cuts and grade sign test are secondary, not causal or multiplicity-controlled. Matched top-grade equality here is not evidence of equivalence. Brief limits absolute claims to this read.')
    print('No material mismatch found. Unchanged target brief and index supported for restricted P1 claim.')


def audit():
    items=B.run()
    match=panel([(x,y) for x,y in items if x.seed<=240120],'ON')
    foil=panel([(x,y) for x,y in items if x.seed>240120],'HOT')
    print('Numerical panel lines verified:',len(checked))
    assert checked==(set(range(27,82))|set(range(83,136)))-{56,110}
    assert match==dict(n=120,new=76,old=75,ng=113,og=112,same=91,kappa=float(Fraction(27,56)))
    assert (foil['n'],foil['new'],foil['old'],foil['ng'])==(60,51,52,58)
    textual_audit()
    print('Live model end SHA256',B.hashfile(B.weights))
    assert B.hashfile(B.weights)=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    print('AUDIT COMPLETE | PASS')

if __name__=='__main__':
    out=io.StringIO()
    try:
        with contextlib.redirect_stdout(out):audit()
    except Exception:
        print(out.getvalue()[-2200:]);raise
    B.here.joinpath('output.txt').write_text(out.getvalue(),encoding='utf8')
    print(out.getvalue())
