"""Calibrate budget on the historical (not D111) display. Binomial planning, no fresh results."""
from pathlib import Path
import math,statistics
sheet=Path('../20261224-wave4-D34/sheet1.txt').read_text().strip().split('\n\n')
texts=[ln.split('  ',1)[1] for item in sheet for ln in item.splitlines()[1:]]
lengths=list(map(len,texts)); assert len(lengths)==240
print('D34 sheet1: n=%d displayed mean=%.4f median=%.1f range=%d..%d; nearest integer mean = %d' %(len(texts),statistics.mean(lengths),statistics.median(lengths),min(lengths),max(lengths),round(statistics.mean(lengths))))
def pmf(n,k,p): return math.comb(n,k)*p**k*(1-p)**(n-k)
def tail(n,t,p): return sum(pmf(n,k,p) for k in range(t,n+1))
n=192
threshold=next(i for i in range(n+1) if (i - n/2)>1.959964*math.sqrt(n/4))
print('n',n,'high Wilson flag >=',threshold,'nominal p under half',tail(n,threshold,.5))
for p in [.55,.60,.65]: print('high ID flag probability if true %.2f: %.4f'%(p,tail(n,threshold,p)))
# exact 2-sided McNemar given discordance, integrated over #discordant
for d in [.25,.50]:
 for shift in [.05,.10,.15]:
  power=0
  for m in range(n+1):
   q=.5+shift/(2*d)
   t=next((i for i in range(m//2+1,m+1) if 2*sum(math.comb(m,k) for k in range(i,m+1))<=.05*2**m),m+1)
   power+=pmf(n,m,d)*(tail(m,t,q)+tail(m,t,1-q))
  print('paired exact two-sided power at discordance %.2f abs change %.2f: %.4f'%(d,shift,power))
print('top mark gap approximate 95%% halfwidth if discordance 38/120 at null: %.4f'%(1.959964*math.sqrt(38/120/n)))
