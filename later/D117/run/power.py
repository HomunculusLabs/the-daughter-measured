"""Planning for fixed panels: dpy power.py. No corpus access; deterministic."""
from math import comb, sqrt
from statistics import NormalDist
from random import Random
from itertools import combinations
from bisect import bisect_left
from pathlib import Path
import hashlib

NTRIAL=10000

def reject(a,b):
    # Each allocation swaps two equal-size subsets of the original groups.
    # For the upper tail, include if incoming sum >= outgoing. By symmetry
    # two-sided p is twice this tail (continuous null, unequal means).
    n=len(a); budget=comb(2*n,n)//40
    if budget==0: return False
    if sum(a)<sum(b): a,b=b,a
    if sum(a)==sum(b): return False
    budget-=1  # observed assignment
    for k in range(1,n+1):
        incoming=sorted(map(sum,combinations(b,k))); m=len(incoming)
        for s in map(sum,combinations(a,k)):
            budget-=m-bisect_left(incoming,s)
            if budget<0: return False
    return True

def check():
    r=Random(117270)
    for n in range(2,7):
        for j in range(50):
            a=[r.gauss(0,1) for i in range(n)]
            b=[r.gauss(-j/20,1) for i in range(n)]
            v=abs(sum(a)-sum(b)); tt=sum(a+b)
            exact=sum(abs(2*sum(c)-tt)>=v-1e-10 for c in combinations(a+b,n))
            assert reject(a,b)==(exact*20<=comb(2*n,n))

def calculate():
    check()
    r=Random(117271); z=NormalDist().inv_cdf(.975)
    lines=['D117 fixed-text planning simulation | seed 117271 | 10000 trials per size | 240 poems | two-sided alpha 0.05 | target 0.80',
           'No data from current panel. Fast decision vs brute-force allocations PASS.',
           'planning: independent normal reader gap deviation SD sqrt(slope_SD^2 + 4*0.125/240) | Wilson lower 95% bound for simulation error']
    def one(n,slope=.05,d=-.10):
        sd=sqrt(slope**2+4*.125/240)
        hits=sum(reject([r.gauss(0,sd) for _ in range(n)],[r.gauss(d,sd) for _ in range(n)]) for j in range(NTRIAL))
        p=hits/NTRIAL
        lower=(p+z*z/(2*NTRIAL)-z*sqrt((p*(1-p)+z*z/(4*NTRIAL))/NTRIAL))/(1+z*z/NTRIAL)
        lines.append(f'n={n} per cell | gap SD {sd*100:.2f} pp slope SD {100*slope:.0f} pp effect {100*d:+.0f} pp | minimum p {2/comb(2*n,n):.8f} | power {p:.4f} ({p*100:.2f}%) lower {lower:.4f}')
        return lower>=.80
    for n in range(2,13):
        if one(n):
            lines.append(f'MINIMUM under planning assumptions = {n} per group | {2*n} readers R+L | {3*n} readers R+V+L, excluding guessers')
            lines.append('Sensitivity at this minimum, not a minimum search:')
            one(n,.08); one(n,.05,-.05)
            break
    else: lines.append('MINIMUM >12 per group, >24 readers R+L, >36 readers R+V+L')
    lines.append('Cap 8 sessions | 6 graders (2 per group) + 2 guessers | conditional exact power at this n = 0 for ANY effect')
    return '\n'.join(lines)+'\n'

if __name__=='__main__':
    result=calculate(); print(result,end='')
    file=Path('POWER.txt')
    if file.exists(): assert file.read_text()==result
    else:
        with file.open('x') as f: f.write(result)
    print('POWER.txt sha256',hashlib.sha256(result.encode()).hexdigest())
