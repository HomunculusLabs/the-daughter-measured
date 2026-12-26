"""Independent pair counting and clustered resampling. No D49 code or derived metrics imported."""
import sys
sys.dont_write_bytecode=True
from base import *
setup('curve.txt')

def distinct(ps):
    used=set()
    for a,b in ps:
        if a==b or (b,a) in used or (a,b) in used: continue
        used.add((a,b));yield a,b

def hist(sts,which):
    if which=='far':
        allends=[l[0][-1] for st in sts for l in st]
        return [(c,d) for i,c in enumerate(allends) for d in allends[i+3:]]
    return [(l[0][which],r[0][which]) for st in sts for l,r in (zip(st,st[1:]))]

def frame(ss,which=-1,soft=False,classic=False):
    match=cls if classic else rh
    n=len(ss); A=T.zeros((n,len(CH)),dtype=F);B=T.zeros_like(A); C={c:i for i,c in enumerate(CH)}
    names=[PY[c] if classic else sheet[c] for c in CH]; fam=sorted(set(names)-{-1}); G=T.tensor([[x==y for y in fam] for x in names],dtype=F)
    counts=[]; famhits=Counter();
    for k,s in enumerate(ss):
        st=lines(s,soft); pp=hist(st,which); un=list(distinct(pp)); aa,bb=Counter(a for a,b in un),Counter(b for a,b in un)
        if aa:
            A[k,[C[c] for c in aa]]=T.tensor(list(aa.values()),dtype=F);B[k,[C[c] for c in bb]]=T.tensor(list(bb.values()),dtype=F)
        hit=[(a,b) for a,b in un if match(a,b)]; famhits.update(sheet[a] for a,b in hit)
        big=len(set(zip(s,s[1:])))/(len(s)-1); closed=[x for x in s.split('~')[1:-1] if x]
        repeat=solid=eligible=0
        for block in st:
            ends=[t[0][-1] for t in block]; repeat+=sum(b!=ends[i-1] and b in ends[:i-1] for i,b in enumerate(ends) if i)
            if len(ends)>=3:
                eligible+=1;solid+=all(rh(a,b) for a,b in zip(ends,ends[1:]))
        counts.append((len(hit),len(un),sum(a==b for a,b in pp),len(pp),sum(match(a,b) for a,b in pp),big,s.count('愛你'),s.count('~')-1,repeat,solid,eligible,sum(map(len,closed)),len(closed)))
    h=T.tensor(counts,dtype=F); AG=A@G; BG=B@G
    def calc(w):
        y=w@h;sh=y[:,0]/y[:,1]; same=(w@A)*(w@B);eq=same.sum(1)
        # Only mapped identities occur in the same-row product; all identities occur in the full product.
        diag=same@G.sum(1)
        ch=(((w@AG)*(w@BG)).sum(1)-diag)/(y[:,1].square()-eq)
        if len(w)==1:
            valid=T.tensor([[match(a,b) for b in CH] for a in CH],dtype=F)
            assert T.allclose(ch,((w@A@valid)*(w@B)).sum(1)/(y[:,1].square()-eq),atol=1e-12,rtol=0)
        return T.stack((sh,ch,sh/ch),1)
    v=calc(T.ones(1,n,dtype=F))[0];return h,v,calc,famhits

def boot(calc,n,salt,reps=10000):return T.cat([calc(w) for w in weights(n,salt,reps)])
def pp(est,samples):return tri(est,samples,'.1f',100).replace(' [','% [')
def diff(a,b,i,j=None,salt=100):
    def col(x,w):return (w@x[:,i])/(w.sum(-1) if j is None else w@x[:,j])
    f=lambda w:col(a,w)-col(b,w);d=f(T.ones(1,len(a),dtype=F)).item()
    return d,boot(f,len(a),salt)
for nm,ss in [('D15',d15()),('D28',[s for i,s in d28()])]:
    h,v,_,_=frame(ss,classic=True); s=h.sum(0)
    print(f'{nm} 18 classes n={len(ss)} pairs={s[1]:,.0f} ({int(s[1])}) share {v[0]:.4f}={v[0]:.2%} chance {v[1]:.2%} gap={v[0]-v[1]:+.4f} same {s[2]:.0f} of {s[3]:.0f}')
    print(nm,'19 rows',*(f'{x:.2%}' for x in frame(ss)[1][:2]))

note=NOTE.read_text().splitlines(); outs=(X/'output.txt').read_text().splitlines()
strengths=[.5,1,2,2.5,3,3.5,4,4.5,5,6,8]
names=['STOCK','REDRAW']+[f'push-{k:g}' for k in strengths]+['turned-up-2','turned-up-4','turned-up-8','pointer-off','pointer-off-push-4']
comp={'STOCK':40,'push-1':41,'push-2':42,'push-3':43,'push-3.5':44,'push-4':45,'push-5':46,'push-6':47,'push-8':48}
ks={'STOCK':1,'turned-up-2':2,'turned-up-4':4,'turned-up-8':8}; stats={}; inside={};true_max_err=0
for idx,nm in enumerate(names):
    ss=[s for i,s in poems(nm)]; h,v,calc,by=frame(ss); u=h.sum(0); n=len(h)
    if nm in ks:
        bs=boot(calc,n,10); b=bs[:,0]
    else:
        b=boot(lambda w:(w@h[:,0])/(w@h[:,1]),n,10)
    full=boot(lambda w:(w@h[:,4])/(w@h[:,3]),n,10); share=pp(v[0],b); ci0=ci(b)[0]
    same=u[2]/u[3];big=u[5]/n; ai=u[6]/n; tilde=u[7]/n; stanza=u[11]/u[12]; rep=u[8]/u[3]
    v18=frame(ss,classic=True)[1][0]
    columns=[share,f'{v[1]:.1%}',f'{same:.1%}',f'{big:.3f}',f'{ai:.3f}']
    print(f'{nm} {int(u[0])}/{int(u[1])} share | '+ ' | '.join(columns)+f' | R18 {v18:.1%} unfiltered {int(u[4])}/{int(u[3])} {pp(u[4]/u[3],full)} ~ {tilde:.3f} length {stanza:.2f} earlier {rep:.3f}')
    if nm in comp:
        ln=comp[nm];assert [c.strip() for c in note[ln-1].replace('**','').split('|')[2:-1]]==columns,(ln,columns)
    if idx<=12:
        out=outs[61+idx]; assert share in out and f'{v[1]:.1%}' in out and f'{v18:.1%}' in out and f'{same:.1%}' in out and f'{int(u[1]):,}' in out
    stats[nm]=(h,v,ci0,b,full)
    if nm in ('STOCK','push-4','push-8'):
        print(f'  through {int(u[9])} of {int(u[10])} | e/uo row 97 {by[97]}/{int(u[0])}={by[97]/u[0]:.1%} | combined immediate OR earlier repetition {(u[2]+u[8])/u[3]:.3f}')
        so,sv,_,_=frame(ss,soft=True); suf=boot(lambda w:(w@so[:,0])/(w@so[:,1]),n,11)
        print(f'  soft {pp(sv[0],suf)}')
        if nm!='push-8':
            assert ss[0].replace('\n','⏎')==note[103+(nm!='STOCK')][2:];ends=[l[0][-1] for l in lines(ss[0])[0]]
            print('  seed 4900001 verbatim, stanza 1:',' '.join(ends),'non-rhymes',sum(not rh(a,d) for a,d in zip(ends,ends[1:])))
    if nm in ks:
        k=ks[nm];r=tri(v[2],bs[:,2],'.2f'); actual=note[[80,81,82,83][[1,2,4,8].index(k)]-1].split('|')
        assert [x.strip() for x in actual[2:5]]==[share,f'{v[1]:.1%}',r]
        print(f'  x{k} share/chance {r}; raw lower {ci0:.7f} ratio lower {ci(bs[:,2])[0]:.7f}')
        inside[k]=[v[2],bs[:,2],v[0],bs[:,0]]
        for label,which in [('starts',0),('far','far')]:
            _,z,fn,_=frame(ss,which=which); zz=boot(fn,n,9200,2000)[:,2]
            print(f'  {label}: {tri(z[2],zz,".2f")}',end=' ')
            ed=boot(calc,n,9200,2000)[:,2]; print('paired end minus '+label,tri(v[2]-z[2],ed-zz,'+.3f'))
            if label=='starts': inside[k]+=[v[2]-z[2],ed-zz]
    if nm=='push-4':
        _,z,fn,_=frame(ss,which=0); zz=boot(fn,n,9200,2000)[:,2];ed=boot(calc,n,9200,2000)[:,2]
        print('  positive control starts',tri(z[2],zz,'.2f'),'end minus starts',tri(v[2]-z[2],ed-zz,'+.3f'))
print('Note L40-48: all cells exact; L80-83 share, chance, ratios exact. Independent paired diagnostics below (95% pointwise).')
for k in [2,4,8]:
    a=inside[k];b=inside[1]
    print(f'x{k} - x1 paired delta share (pp) {tri(a[2]-b[2],a[3]-b[3],"+.3f",100)} delta lift {tri(a[0]-b[0],a[1]-b[1],"+.3f")} change of (ends - starts) lift {tri(a[4]-b[4],a[5]-b[5],"+.3f")}')
base=stats['STOCK']; actual=[stats[x] for x in names[2:13]]
print('first on grid lower >=50%:',next(k for k,r in zip(strengths,actual) if r[2]>=.50),'twice stock',f'{2*base[1][0]:.1%}','first audible:',next(k for k,r in zip(strengths,actual) if r[2]>=2*base[1][0]))
print('first if denominator ALL adjacent slots:',next(k for k,r in zip(strengths,actual) if ci(r[4])[0]>=.50))
logit=lambda p:math.log(p/(1-p));lo=stats['push-3.5'][1][0];hi=stats['push-4'][1][0]
print(f'logit interpolation {3.5-.5*logit(lo)/(logit(hi)-logit(lo)):.2f}; exp(4/0.85)={math.exp(4/.85):.1f} (within fixed support only)')
for nm in ('push-3.5','push-4'):
    print(nm,'Bonferroni family 11 approximate percentile CI',*(f'{x:.2%}' for x in ci(stats[nm][3],.025/11)))
for nm in ('push-1','push-2'):
    vec=stats[nm][3]-2*base[3];print(nm,'minus twice stock (paired), pp',tri(stats[nm][1][0]-2*base[1][0],vec,'+.2f',100))
for i,j,s,label in [(0,1,1,'share'),(2,3,2,'same'),(7,None,3,'~'),(5,None,4,'distinct')]:
    delta,samp=diff(stats['REDRAW'][0],base[0],i,j,s)
    print('REDRAW',label,'99.9%',f'{delta:+.4f}',*(f'{x:+.4f}' for x in ci(samp,.0005)),'95%',tri(delta,samp,'+.4f'))
for i,j,s,label in [(5,None,100,'distinct'),(6,None,101,'愛你'),(7,None,102,'~'),(11,12,103,'length'),(8,3,106,'earlier'),(2,3,105,'same')]:
    delta,samp=diff(stats['push-4'][0],base[0],i,j,s)
    print('b4 minus stock',label,tri(delta,samp,'+.3f'),f'point={delta:+.7f}')
a=stats['push-4'][0].clone();c=base[0].clone()
for H0 in (a,c): H0[:,8]+=H0[:,2]
print('b4 minus stock any previous end',tri(*diff(a,c,8,3,106),'+.3f'))
for nm in ['STOCK','push-4','push-8']:
    a=arm(nm);p,t=a['rec'][:,:2].T; ll=a['lp'][p,t-1].mean()
    if nm=='STOCK':ll0=ll
    print(nm,'raw character logp at eligible ends',len(p),f'{ll:.3f} stock/current geometric factor {math.exp(ll0-ll):.2f}')
print('Counterexample to interpreting share alone: conditionally independent draws from a single multi-character row yield 100% among retained unequal pairs and chance 100%, lift 1.00; this is not what push-4 does.')
finish()
