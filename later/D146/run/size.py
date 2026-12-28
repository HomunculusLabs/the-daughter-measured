# Planning arithmetic only; no data or model access. Based on the published D39-repl interval.
from math import sqrt
from statistics import NormalDist
N=1536
half=(48.7177-48.1885)/2*sqrt(4096/N)
z=NormalDist()
print('draws',N*80,'last seed',146827001+N-1,'projected 95% half-width pp',half,'power at 1.5 pp gap under 99% marginal intervals',z.cdf(1.5/(half/1.96)-z.inv_cdf(.995)))
