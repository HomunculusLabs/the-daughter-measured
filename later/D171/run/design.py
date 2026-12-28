# Sample-size planning; uses only counts reported in D102. No model imports.
from statistics import NormalDist
from math import sqrt
N = 24576
start = 1971710000
print('poems', N, 'seeds', start, start+N-1, 'draws', 80*N)
print('expected calls, not distinct poems', {c: N*k/6400 for c,k in zip('相不我',[513,41,29])})
for n in (40,64,96):
    z=NormalDist().inv_cdf(1-.025/2)
    print(n,'97.5% two-sided normal halfwidth and 80% MDE in SD:',z/sqrt(n),(z+NormalDist().inv_cdf(.8))/sqrt(n))
