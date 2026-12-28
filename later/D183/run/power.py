"""Design only. No data. Exact McNemar power averaged over binomial #discordants."""
from math import log, log1p, exp, lgamma, fsum, comb
from functools import lru_cache
N=1152
@lru_cache(None)
def critical(n,alpha):
    # greatest inclusive low count rejecting a 2-tail fair binomial
    partial=0; term=1
    for x in range(n//2+1):
        partial+=term
        if 2*partial/(1<<n)>alpha: return x-1
        term=term*(n-x)//(x+1)
    return n//2

def prob(n,k,p):
    return exp(lgamma(n+1)-lgamma(k+1)-lgamma(n-k+1)+k*log(p)+(n-k)*log1p(-p))

def low(n,t,p):
    if t<0: return 0.
    if t>n*p: return 1-low(n,n-t-1,1-p)
    term=prob(n,t,p); z=term
    for j in range(t,0,-1):
        term*=j*(1-p)/((n-j+1)*p); z+=term
        if term<1e-16: break
    return z

def planning():
    print('Design only; n',N,'McNemar 2-sided at 0.05/3 (Holm worst step); discordance, change, power')
    for d in (.15,.25,.50):
        for g in (.03,.05,.07):
            q=(d+g)/(2*d)
            pw=fsum(w*(low(m,t,q)+low(m,t,1-q)) for m in range(N+1) if (w:=prob(N,m,d))>1e-17 for t in [critical(m,.05/3)])
            print('paired %.2f %.2f %.4f'%(d,g,pw))
    for n,a in [(N,.05/3),(64,.05)]:
        t=critical(n,a)
        print('chance 2-tail n',n,'alpha',a,'high threshold',n-t,'power at 112/192 %.4f'%(low(n,t,1-112/192)+low(n,t,112/192)))
if __name__=='__main__': planning()
