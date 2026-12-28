"""Planning arithmetic only; D119 intervals, no fresh data."""
from math import sqrt
for n in (512,768,1024,1536):
    h=(2.4278-2.0516)/2*sqrt(2048/n)
    print(n, 'projected halfwidth and 80% MDE', round(h,4), round(h*2.80/1.96,4))
