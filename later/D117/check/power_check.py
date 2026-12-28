"""D117-v independent power calculation. Enumerate the *pooled*, sorted sample,
not exchanges from the observed allocation. Both tails by complement symmetry.
"""
import sys
sys.dont_write_bytecode=True
from itertools import combinations,accumulate
from math import comb,sqrt
from random import Random
from pathlib import Path
from statistics import NormalDist


def tail_count(a,b):
    n=len(a)
    # Count pooled n-subsets with sum <= the smaller observed arm sum.
    # Tolerance only protects summation order changes (continuous planning data).
    lim=min(sum(a),sum(b))+1e-12
    x=sorted(a+b)
    prefix=[0.0]+list(accumulate(x))
    def walk(m,k,t):
        if prefix[k]>t: return 0
        if prefix[m]-prefix[m-k]<=t: return comb(m,k)
        return walk(m-1,k,t)+walk(m-1,k-1,t-x[m-1])
    return walk(n+n,n,lim)


def main():
    print('D117-v | power replay; no D117 code imported; pooled subset enumeration, two sided alpha 0.05')
    r=Random(123770)
    for n in range(2,10):
        for i in range(4):
            a=[r.random() for _ in range(n)]; b=[r.random() for _ in range(n)]
            d=abs(sum(a)-sum(b));s=sum(a+b)
            assert 2*tail_count(a,b)==sum(abs(s-2*sum(sub))>=d-1e-12 for sub in combinations(a+b,n))
    print('Direct enumeration of both tails vs pruning: PASS (n=2..9).')
    p=Path('../20261227-burn-D117');old=(p/'POWER.txt').read_text()
    assert old in (p/'output.txt').read_text()
    r=Random(117271); N=10000; z=NormalDist().inv_cdf(.975)
    print('seed 117271, 10000 trials each, gap variance = reader SD squared + 2*0.125/120; Wilson lower 95% bound')
    def estimate(n,sd,d):
        sigma=sqrt(sd*sd+2*.125/120)
        hits=0;cnt=comb(2*n,n)
        for i in range(N):
            a=[r.gauss(0,sigma) for _ in range(n)]
            b=[r.gauss(d,sigma) for _ in range(n)]
            if cnt>=40 and 40*tail_count(a,b)<=cnt: hits+=1
        # Lower root for the score-test inequality N*(phat-p)^2 <= z^2*p*(1-p).
        low=(2*hits+z*z-z*sqrt(z*z+4*hits*(1-hits/N)))/(2*(N+z*z))
        rec=f'n={n} per cell | gap SD {100*sigma:.2f} pp slope SD {100*sd:.0f} pp effect {d*100:+.0f} pp | minimum p {2/cnt:.8f} | power {hits/N:.4f} ({100*(hits/N):.2f}%) lower {low:.4f}'
        print(rec,'hits',hits);assert rec in old
        return low>=.80
    for n in range(2,13):
        if estimate(n,.05,-.10): break
    else: raise AssertionError('minimum not reached')
    print('First 0.80 clearance for -10 pp and 5 pp reader SD:',n,'per group;',2*n,'R+L or',3*n,'R+V+L, excluding guessers.')
    assert f'{n} per group | {2*n} readers R+L | {3*n} readers R+V+L' in old
    estimate(n,.08,-.10);estimate(n,.05,-.05)
    print('Count is for the fixed-text primary test under assumed gap noise, not empirical or guaranteed. Reader cap 8: 6 graders + 2 guessers. At 2 per group alpha .05 exact power 0 even at complete separation.')

if __name__=='__main__':main()
