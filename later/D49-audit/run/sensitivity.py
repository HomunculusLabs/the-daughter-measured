"""Exploratory sensitivity of S3 and of E3's location contrast. No original D49 code."""
import sys
sys.dont_write_bytecode=True
from base import *
from fractions import Fraction
setup('sensitivity.txt')
print('Post-reconstruction diagnostics. Only P1 uses the distinct bigram NONINFERIORITY bar; check the ancillary S3 flag separately.')
def big(nm): return T.tensor([len(set(zip(s,s[1:]))) for i,s in poems(nm)])
stock=big('STOCK');push=big('push-4');numer=int((push-stock).sum());den=80*len(stock);f=Fraction(numer,den);delta=(T.ones((1,len(stock)),dtype=F)@(push.double()/80-stock.double()/80)).item()/len(stock)
print(f'S3 integer {numer}/{den} = {f} = {float(f):.3f}; exact >= 0.014 {f>=Fraction(14,1000)}, exact > 0.014 {f>Fraction(14,1000)}; float result {delta!r}, float >= 0.014 {delta>=.014}')
print('S3 implementation original output:',(X/'output.txt').read_text().splitlines()[97])
print('AUDIT: remove line pairs containing a single-character line from both ends and starts; otherwise preserve the marginal null + unordered within-poem dedup. Unfiltered raw changes are on ALL adjacent slots. Matched seed percentile intervals 2000, independent seed stream.')

def calc(nm):
    a=[s for i,s in poems(nm)]; n=len(a); un=[]; starts=[]; ends=[]; cnt=0
    for s in a:
        allp=[(u[0],v[0]) for z in lines(s) for u,v in zip(z,z[1:])]; un.append((sum(rh(u[-1],v[-1]) for u,v in allp),len(allp)))
        elig=[(u,v) for u,v in allp if min(len(u),len(v))>=2];cnt+=len(elig)
        for j,z in ((0,starts),(-1,ends)):
            used=set(); take=[]
            for u,v in elig:
                pair=(I[u[j]],I[v[j]]); key=tuple(sorted(pair))
                if pair[0]!=pair[1] and key not in used:
                    take.append(pair);used.add(key)
            z.append(take)
    raw=T.tensor(un,dtype=F); W=T.cat(list(weights(n,17122,2000))); W=T.cat([T.ones((1,n),dtype=F),W]); raw=W@raw;raw=raw[:,0]/raw[:,1]
    out=[]
    for tt in [starts,ends]:
        l,u,v=T.tensor([(p,u,v) for p,q in enumerate(tt) for u,v in q]).T
        A=T.bincount(l*384+u,minlength=n*384).view(n,384).double(); B=T.bincount(l*384+v,minlength=n*384).view(n,384).double()
        matches=T.bincount(l,weights=mates[u,v].double(),minlength=n);N=T.bincount(l,minlength=n).double()
        den=W@N;x=W@A;y=W@B;chance=((x@mates.double())*y).sum(1)/(den.square()-(x*y).sum(1));out.append((W@matches)/den/chance)
    z=out[1]-out[0];print(nm,'eligible without singletons',cnt,'of',sum(u[1] for u in un),f'starts {out[0][0]:.3f} ends {out[1][0]:.3f} ends-starts {tri(z[0],z[1:],"+.3f")}')
    return z,raw
z0,raw0=calc('STOCK')
for nm in ('turned-up-2','turned-up-4','turned-up-8','push-4'):
    z,raw=calc(nm);d=z-z0; gap=raw-raw0
    print(nm,'vs STOCK change (ends-starts)',tri(d[0],d[1:],'+.3f'),'ALL slots share change pp',tri(gap[0],gap[1:],'+.3f',100))
finish()
