"""Algebra only: plan from the prior D26-repl's published figures, not new data."""
import math
for size in (9600,12800,14400,16000):
    n=size*346/20000
    print(size, 'expect n', n,'P halfwidth',0.4*math.sqrt(300/n), 'TV halfwidth',0.43*math.sqrt(300/n), 'binomial halfwidth',1.96*math.sqrt(.25/n),'timing, sec at prev rate',size*1168/20000)
print('nonempty cuts:', [math.comb(6,i) for i in range(1,4)],'sum + base',1+sum(math.comb(6,i) for i in range(1,4)))
