import math
n=32000*241/14400
print('expected hits',n, 'half width worst proportion', 1.96*.5/math.sqrt(n), 'PERSON hw extrapolated pp',.38*math.sqrt(241/n),'paired MDE SD at n40 and all',2.8/math.sqrt(40),2.8/math.sqrt(n))
