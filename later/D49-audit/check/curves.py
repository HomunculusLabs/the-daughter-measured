"""D49-audit-v: independent P1, P2, grid, S3 and E3 arithmetic from archived poems."""
import sys
sys.dont_write_bytecode=True
from vbase import *
sys.path.insert(0,str(phon))
from sounds import load_table
from fractions import Fraction
receipt('curves.txt')
klass={c:q['r18'] for c,q in load_table().items()}
strengths=[0.5,1,2,2.5,3,3.5,4,4.5,5,6,8]
boots=resample(1000,10); local=resample(1000,9200,2000); trimmed=resample(1000,17122,2000)
# For each poem keep its first orientation of each unordered unequal pair; count raw before filtering.
def parse(nm,soft=False):
    records=[];info=[]
    for seed,s in raw(nm):
        pairs=[];stcount=allgood=earlier=0
        for stanza in stanzas(s,soft):
            pieces=[l[0] for l in stanza]; ends=[l[-1] for l in pieces]; solid=True
            for j in range(1,len(pieces)):
                pairs.append((pieces[j-1],pieces[j]));a,b=ends[j-1:j+1]
                if not same(a,b):solid=False
                earlier+=b in ends[:j] and b!=a
            if len(ends)>=3:
                stcount+=1;allgood+=solid
        closed=list(filter(bool,s.split('~')[1:-1])); records.append(pairs)
        info.append([len(pairs),sum(same(a[-1],b[-1]) for a,b in pairs),sum(a[-1]==b[-1] for a,b in pairs),earlier,
                     len({s[k:k+2] for k in range(len(s)-1)}),s.count('愛你'),s.count('~')-1,sum(map(len,closed)),len(closed),allgood,stcount])
    return T.tensor(info,dtype=F),records

def dedup(records,j=-1,minlen=1):
    obs=[]
    for k,pp in enumerate(records):
        seen=set()
        for a,b in pp:
            if min(len(a),len(b))<minlen or a[j]==b[j]:continue
            x,y=ids[a[j]],ids[b[j]]; key=tuple(sorted((x,y)))
            if key in seen:continue
            seen.add(key); obs.append((k,x,y))
    p,l,r=T.tensor(obs).T
    cnt=T.bincount(p,minlength=len(records)).double(); hits=T.bincount(p,match[l,r].double(),minlength=len(records))
    stats=T.stack([hits,cnt],dim=1)
    # chance as exact ordered draws of one left and one right with unequal identity.
    left,right=(T.bincount(384*p+c,minlength=len(records)*384).reshape(-1,384).double() for c in (l,r))
    return stats,left,right

def estimate(f,w):
    stat,a,b=f; h,n=(w@stat).T; share=h/n
    left=w@a; right=w@b; num=((left@match.double())*right).sum(1);div=n*n-(left*right).sum(1)
    null=num/div
    return share,null,share/null

def simple(f,w):
    h,n=(w@f[0]).T;return h/n

def pct(t):return show(t,'.1f',100).replace(' [','% [')
def row(x):return f'{float(x):.1%}'
agg={};arms={};shifts={};receipts=(A/'curve.txt').read_text(); minb=rawmin=first=None
names=['STOCK','REDRAW']+['push-'+str(b) for b in strengths]+['turned-up-2','turned-up-4','turned-up-8','pointer-off','pointer-off-push-4']
print('Grid uses paired poem bootstrap, n=1000, 10000 draws. D15 18-class via pinyin, row read from sheet. Intervals 95% pointwise.')
for nm in names:
    t,x=parse(nm); f=dedup(x); shares=simple(f,boots); slots,rhy,eq,prev,bigs,ai,tilde,length,complete,solid,eligible=t.sum(0).tolist()
    h,n=map(int,f[0].sum(0)); cross=(f[1].sum(0)[:,None]*f[2].sum(0)[None,:]);cross.fill_diagonal_(0)
    chance=float(cross[match].sum()/cross.sum())
    cnt18=sum(1 for pp in x for a,b in {tuple(sorted((u[-1],v[-1]))) for u,v in pp} if a!=b and klass[a]==klass[b])
    sums=boots@t[:,:2];rawshare=sums[:,1]/sums[:,0];agg[nm]=(t,f[0],shares)
    auditrow=next(s for s in receipts.splitlines() if s.startswith(nm+' '))
    cells=[f'{h}/{n}',pct(shares),row(chance),row(eq/slots),f'{bigs/80000:.3f}',f'{ai/1000:.3f}',f'R18 {cnt18/n:.1%}',f'{rhy:.0f}/{slots:.0f}',pct(rawshare),f'{tilde/1000:.3f}',f'{length/complete:.2f}',f'earlier {prev/slots:.3f}']
    assert all(z in auditrow for z in cells),(cells,auditrow)
    print(nm,' | '.join(cells))
    if nm=='STOCK':stock=shares
    if nm.startswith('push-'):
        b=float(nm.split('-')[1]);lower=bounds(shares)[1]
        if lower>=.50 and minb is None:minb=b
        if bounds(rawshare)[1]>=.50 and rawmin is None:rawmin=b
        if lower>=2*stock[0] and first is None:first=b
        if b<=2:print('  paired share - 2*stock pp',show(shares-2*stock,'+.2f',100))
    if nm in ['STOCK','push-4','push-8']:
        d=0
        for pp in x:
            pairs={tuple(sorted((a[-1],b[-1]))) for a,b in pp}
            d+=sum(same(a,b) and R[a]==97 for a,b in pairs)
        print(f'  e/uo {d}/{h} = {d/h:.1%}, through {solid:.0f} of {eligible:.0f}, soft {pct(simple(dedup(parse(nm,True)[1]),resample(1000,11)))}')
        ar=cache(nm);p,i=ar['rec'][:,:2].T;prob=ar['lp'][p,i-1].mean().item()
        if nm=='STOCK':stocklp=prob
        print(f'  {len(p)} eligible raw logp {prob:.3f} geometric ratio {math.exp(stocklp-prob):.2f}')
    if nm in ['STOCK','push-4'] or 'turned-up' in nm:
        end=estimate(f,local)[2];start=estimate(dedup(x,0),local)[2]
        cut=estimate(dedup(x,-1,2),trimmed)[2]-estimate(dedup(x,0,2),trimmed)[2]
        d=end-start; slots0,rh0=(trimmed@t[:,:2]).T; unfiltered=rh0/slots0
        if nm=='STOCK':ref,refcut,refraw=d,cut,unfiltered
        print('  starts',show(start,'.2f'),'end-start',show(d,'+.3f'),'change',show(d-ref,'+.3f'))
        print('  without singletons change',show(cut-refcut,'+.3f'),'all slots change pp',show(unfiltered-refraw,'+.3f',100))
        if nm!='push-4':
            s,c,lift=estimate(f,boots);arms[nm]=(s,c,lift)
            if nm=='STOCK':ss,_,sl=arms[nm]
            print('  ratio',show(lift,'.2f'),'share lower',f'{bounds(s)[1]:.7f}','lift lower',f'{bounds(lift)[1]:.7f}','lift change',show(lift-sl,'+.3f'),'paired pp',show(s-ss,'+.3f',100))
print(f'first registered {minb:g}, raw first {rawmin:g}, twice stock {2*stock[0]:.1%}, audible {first:g}')
logit=lambda p:math.log(float(p/(1-p)))
x,y=[logit(agg[n][2][0]) for n in ('push-3.5','push-4')]
print(f'logit interpolation {3.5+.5*x/(x-y):.2f}, fixed support multiplier {math.exp(4/.85):.1f}')
base,sm,_=agg['STOCK'];red,rm,_=agg['REDRAW'];push,_,_=agg['push-4']
for j,field in enumerate(('share','same','~','distinct'),1):
    w=resample(1000,j)
    if j==1:z=simple((rm,),w)-simple((sm,),w)
    elif j==2:z=(w@red[:,2])/(w@red[:,0])-(w@base[:,2])/(w@base[:,0])
    else:z=w@(red[:,6 if j==3 else 4]-base[:,6 if j==3 else 4])/(1000 if j==3 else 80000)
    print('REDRAW',field,'99.9%',show(z,'+.4f',alpha=.0005));assert bounds(z,.0005)[1]<0<bounds(z,.0005)[2]
exact=Fraction(int((push[:,4]-base[:,4]).sum()),80000); floatpt=float(T.ones((1,1000),dtype=F)@(push[:,4]/80-base[:,4]/80)/1000)
print(f'S3 {int((push[:,4]-base[:,4]).sum())}/80000={exact} = {float(exact):.3f} float {floatpt!r}; changed: {floatpt>=.014}')
for salt,label in [(100,'distinct'),(101,'愛你'),(102,'~'),(103,'length'),(106,'any prior in stanza')]:
    w=resample(1000,salt)
    def v(t):
        if salt==103:return (w@t[:,7])/(w@t[:,8])
        if salt==106:return (w@(t[:,2]+t[:,3]))/(w@t[:,0])
        return w@t[:,salt-96]/(80000 if salt==100 else 1000)
    diff=v(push)-v(base);print(label,show(diff,'+.3f'))
    if salt==100:repok=bounds(diff)[1]>-.035
    if salt in (102,103):assert max(abs(k) for k in bounds(diff))<.1*v(base)[0]
model=(here/'modelcheck.txt').read_text().splitlines()
inside=False;below=True
for k in (2,4):
    s,c,lift=arms[f'turned-up-{k}'];swap=float(next(z for z in model if z.startswith(f'x{k} swap')).split(']')[0].split(', ')[-1]);inside|=(bounds(s)[1]>=.124 and bounds(lift)[1]>=2);below&=max(bounds(lift)[2],swap)<1.5
print('P1 minimum',minb,'repetition above -0.035',repok,'P2 both upper bounds <1.5',below,'inside opening lower >=12.4% AND >=2x',inside)
assert repok and minb==rawmin==4 and first==2 and below and not inside
done()
