"""Approximate sensitivity under stated assumptions; no model, no data."""
from math import sqrt, log

if __name__=='__main__':
    for n in [3072,4096,6144]:
        for influence_sd in [.05,.10,.15,.20]:
            print(n, influence_sd, round(2.802*influence_sd/sqrt(n),7))
    print('D76 frozen one vs two distinct coefficient only:',-.167696044*(log(2)-log(3)))
