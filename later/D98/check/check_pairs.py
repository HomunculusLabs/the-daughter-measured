"""Score raw trees without importing the author's parser or statistics. Check direct paired reports."""
import sys
sys.dont_write_bytecode=True
from checks import *
from collections import Counter
import math,itertools

def stats(xs):
    n=len(xs);m1=sum(xs)/n;se=math.sqrt(sum((x-m1)**2 for x in xs)/(n-1)/n)
    return m1,se

def recount():
    gate('PAIRS START')
    u=rows('U');s=rows('S');print('coupled records',len(u),len(s),'U final',Counter(d['source'][-1] for d in u))
    print('prefix position min/max',min(d['position'] for d in u),max(d['position'] for d in u))
    k=0
    names=['complete','Q','diffQ','我','uptake','Iuptake','qsign']
    for lab,left,right,r in [('U_？vs。','q','d',u),('U_！vs。','ex','d',u),('U_？vs！','q','ex',u),('U_OFF_？vs。','qoff','doff',u),('S_？vs。','q','d',s)]+[('U_'+x,l,r,[d for d in u if d['source'].endswith('嗎')]) for x,l,r in [('嗎？vs嗎。','q','d'),('bare？vs bare。','minusq','minusd'),('嗎？vs bare？','q','minusq'),('嗎。vs bare。','d','minusd'),('嗎？vs bare。','q','minusd')]]:
        n=len(r);print('PAIRED',lab,n)
        assert f'PAIRED {lab} n {n}' in log
        assert all(len(d[side])==16 for d in r for side in (left,right))
        a,b=([endpoint(d['source'],d[side]) for d in r] for side in (left,right))
        for label,al,bl in zip(names,zip(*a),zip(*b)):
            v=[i-j for i,j in zip(al,bl)];mu,se=stats(v)
            want=f'{lab} {label} left={100*sum(al)/n:.3f}% ({sum(al)}) right={100*sum(bl)/n:.3f}% ({sum(bl)}) delta_pp {ci(mu,se)}'
            assert want in log,want;print(want);k+=1
            if lab=='U_？vs。' and label=='Q':
                print(f'C lower bound >3 pp {mu-1.96*se>.03} SE_pp={100*se:.3f} MDE80_pp={280*se:.3f} discordant={v.count(1)} vs {v.count(-1)}')
                # Exact two-sided binomial sign null for the zero-effect reference, not for the registered 3-point test.
                m=v.count(1)+v.count(-1);p=sum(math.comb(m,i) for i in range(min(v.count(1),v.count(-1))+1))*2/2**m
                print('paired exact sign null p vs zero',p)
    print('reconstructed rates and intervals',k)
    flips=[];losses=0;net=0;anyflip=[]
    for d in u:
        a,b=[next(lines(d[c]),None) for c in ['q','d']]
        change=int(bool(a and a[1]=='？'))-int(bool(b and b[1]=='？'));net+=change
        if a and b and d['q'][:a[2]]==d['d'][:b[2]]:
            if change==1:
                rec=(d['seed'],d['source'],d['q'][:a[2]+1],d['d'][:b[2]+1]);anyflip.append(rec)
                if b[1]=='。':flips.append(rec)
            elif change<0:losses+=1
    print('net extra',net,'identical preceding generated tokens gains/losses/net',len(anyflip),losses,len(anyflip)-losses,'lowest with period flip',min(flips))
    assert f'net extra ？: {net} of which same generated prefix before that boundary {len(anyflip)-losses} (gains {len(anyflip)} losses {losses} )' in log and repr(min(flips)) in log
    gate('PAIRS END');print('PAIRED AUDIT PASS')

if __name__=='__main__':recount()
