from math import sqrt
n=6400
m=n*46/480
print('C-based expected support',m,'approx 95% binomial halfwidth at .90 DE=2',1.96*sqrt(.9*.1*2/m))
print('forced n',79*16,'example 95% halfwidth on paired contrasts at sd .02',1.96*.02/sqrt(79*16))
print('last seed',1271020000+n-1)
