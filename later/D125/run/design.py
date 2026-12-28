# Pre-run precision arithmetic from the filed D77 and its output, no model
from math import sqrt
n=1024
print('D77 normal scaling halfwidth', (.077594-.065020)/2*sqrt(2048/n), 'expected endpoints',n*80*.039539,'generated/arm', n*80, 'final_seed',271250000+n-1)
