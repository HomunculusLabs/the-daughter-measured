"""Non-decisional sensitivity: sparse outcome intervals, and exact sign-test power vs normal sizing."""
import math, csv
from pathlib import Path
N=16384
lines=[]
def say(*args):lines.append(' '.join(map(str,args)))
# Read only verified binary counts, never use the worker's endpoints as input.
arms={k:{} for k in 'GTR'}
with Path('../20261227-burn-D184/free.tsv').open() as f:
    for row in csv.DictReader(f,delimiter='\t'):
        if row['xy']=='月兒' and row['arm'] in arms:arms[row['arm']][row['seed']]=row
assert all(len(d)==N for d in arms.values())
def pmf(n,k,p):
    if n<1000:return math.comb(n,k)*p**k*(1-p)**(n-k)
    q=(1-p)**n
    for h in range(k):q*=(n-h)*p/((h+1)*(1-p))
    return q
def upper(count):
    lo,hi=0.,1.
    for _ in range(70):
        mid=(lo+hi)/2
        if sum(pmf(N,k,mid) for k in range(count+1))>.05:lo=mid
        else:hi=mid
    return hi*10000
say('Supplementary verification stress checks only, not D184 decision rules.')
for event in ['other','moonreturn','refrain']:
    k=sum(arms['G'][s][event]=='1' and arms['T'][s][event]=='0' for s in arms['G'])
    exact=upper(k);assert (exact<10)==(event=='refrain')
    say(event,'gross losses',k,'one-sided 95% exact binomial upper per 10000',f'{exact:.5f}','<10?',exact<10)
# Alternative fixes total discordance q and net paired advantage d. Conditional on m discordances,
# count favoring R is binomial(m, (q+d)/(2q)). Include the minimum of 10 discordances.
q=.002;d=2.80*math.sqrt(q/N);π=(1+d/q)/2
power=0.;norm=0.
for m in range(161):
    wt=pmf(N,m,q);norm+=wt
    if m<10:continue
    tails=0.;crit=-1
    for j in range(m//2+1):
        tails+=pmf(m,j,.5)
        if 2*tails>=.05:break
        crit=j
    power+=wt*sum(pmf(m,j,π)+pmf(m,m-j,π) for j in range(crit+1))
assert abs(norm-1)<1e-12
say('At assumed discordance 0.002 and normal MDE',f'{d*10000:.5f}','per 10000: exact two-sided paired sign power (minimum 10 discordant; NOT composite C power)',f'{power:.5f}','target approximate 80%')
text='\n'.join(lines)+'\n';Path('stress.txt').write_text(text);print(text,end='')
