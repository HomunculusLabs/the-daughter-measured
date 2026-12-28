"""Planning only. Inputs: D120 published interior contrasts in pp, no new results."""
from math import sqrt
for n in (1536,3072,4096):
    print('N',n,'end',1892701000+n-1)
    for name,lo,hi,e in [('all',.09830,.13745,.11783),('twins',.08251,.12319,.10292)]:
        print(name, 'approx 95%% half-width %.5f pp, 20%% bar %.5f pp'%((hi-lo)/2*sqrt(1536/n), .20*e))
