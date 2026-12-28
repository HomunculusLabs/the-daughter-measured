# Prospective MC precision from the published D74 interval; no data reads.
from math import sqrt
for n in (2048,4096,5120,6144):
    sd=(0.20808-0.09208)*sqrt(2048)/(2*2.576)
    print('n',n,'D74 implied page SD',sd,'SE',sd/sqrt(n),'bar',.25*.14806,'10 arm generation at 8.5ms',n*10*.0085,'98.75% halfwidth SD=.6,.3',*[2.498*s/sqrt(n) for s in (.6,.3)],'SE SD=.2 at .59 hit',.2/sqrt(.59*n),'last seed',121000001+n-1)
