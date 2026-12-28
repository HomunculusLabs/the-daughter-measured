"""Planning only. D110-v original C-prior count and half width, rounded up."""
import math
for n in (2048,2560,3072):
    half=.308*math.sqrt(3072/n)
    print('n, projected count before exclusions, 95% half, approx MDE, last seed:',n,5573*n/3072,half,2.802*half/1.96,917942001+n-1)
