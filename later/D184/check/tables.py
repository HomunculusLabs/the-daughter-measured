"""Free outcomes from raw strings, registered estimands and power. dpy tables.py after fixed.py."""
import sys
sys.dont_write_bytecode=True
from independent import *
from statistics import NormalDist
say=logto('tables.txt');say('TABLES initial',checkpins());O=(D/'output.txt').read_text()
# One count per closed string per stanza, with no treatment for nonfinal stanza breaks other than closing the last line.
sep=re.compile('[。，？！ \n]')
keys='trip other contains moonreturn refrain otherreturn anyreturn other_n contains_n moon_n otherret_n'.split()
def parse(text):
    st=text.split('~')[1:]; totals=Counter(); returns=Counter(); triples=Counter()
    for i,part in enumerate(st):
        h=sep.split(part)
        if i==len(st)-1:h.pop()
        c=Counter(x for x in h if x);totals.update(c);returns.update(c.keys());triples.update(x for x in c if c[x]>=3)
    mult={x for x in returns if returns[x]>=2}; other={x for x in totals if x!=M and x.startswith('月')};cont={x for x in totals if x!=M and '月' in x};long={x for x in mult if len(x)>=3}
    sets=[other,cont,mult&{M},long,mult&other,mult]
    return triples,[int(M in triples),*map(lambda s:int(bool(s)),sets),sum(totals[x] for x in other),sum(totals[x] for x in cont),totals[M],len(mult&other)],sets
assert parse('~月兒。月兒。月兒')[0][M]==0 and parse('~月兒。月兒。月兒~月兒。')[1][3]==1
# Antecedent check, D114 is disjoint and not pooled.
old=[json.loads(x) for x in Path('../20261227-burn-D114/poems.jsonl').read_text().splitlines()]; assert [r['seed'] for r in old]==list(range(114272001,114275073))
prior=[sum(M in parse(r['text'][j])[0] for r in old) for j in (0,2)];assert prior==[45,41]
say('D114 disjoint seeds',len(old),'tripled stock / gate',*prior,'D184 projected G positives',round(prior[1]/len(old)*N,2))
cal=readj('calibration');rank,close=order(cal); panel=[M]+rank[:3]
extra={}; source={}
for xy,s,t,r,checks in jsonlines('extra'):
    assert (s,xy) not in extra;extra[s,xy]=(t,r)
for row in tab('free'):
    k=(int(row['seed']),row['xy'],row['arm']);assert k not in source;source[k]=[int(row['exposed_G'])]+[int(row[v]) if row[v] else None for v in keys]
expected=len(source); numextra=len(extra); risksets=defaultdict(set); splits=Counter(); touched=Counter(); loss=Counter(); n_stanzas=Counter(); allvals=torch.zeros((N,4,len(keys))); ctrl={xy:torch.zeros((N,4)) for xy in panel};nrows=0
for seed,stock,base in jsonlines('eval'):
    i=seed-FIRST; sres=parse(stock); gres=parse(base); ops=risk(base,set(panel))
    for xy in panel:
        active=xy in ops
        if active:risksets[xy].add(i)
        assert ((seed,xy) in extra)==active
        t,r=extra.pop((seed,xy),(base,base))
        if active:
            times={p+1 for p,_ in ops[xy]}
            for z,a in ((t,'T'),(r,'R')):
                if z!=base:
                    pos=next(k for k,p in enumerate(zip(z,base)) if p[0]!=p[1]);assert pos in times and (a!='T' or base[pos]==xy[0])
                    splits[xy,a]+=1
                assert z[:min(times)]==base[:min(times)]
            splits[xy,'TR']+=t!=r
        tr=parse(t) if active else gres;rr=parse(r) if active else gres
        for j,(arm,(trips,counts,sets)) in enumerate(zip(ARMS,[sres,gres,tr,rr])):
            present=xy in trips;ctrl[xy][i,j]=int(present)
            if xy==M:
                allvals[i,j]=torch.tensor(counts);nrows+=1;n_stanzas[arm]+=trips[M]
                if active and j>1:
                    for f,before,after in zip(keys[1:7],gres[2],sets):
                        loss[arm,f,'old']+=len(before);loss[arm,f,'minus']+=len(before-after);loss[arm,f,'plus']+=len(after-before)
                        touched[arm,f]+=int(bool(before-after))
            if xy==M or active or present:
                stored=source.pop((seed,xy,arm))
                assert stored==[int(active)]+(counts if xy==M else [int(present)]+[None]*(len(keys)-1)),(seed,xy,arm,stored,counts)
assert not source and not extra
say('checked free.tsv rows',expected,'including primary arm records',nrows,'extra.jsonl pairs',numextra,'all first differences legal')
for xy in panel:
    u=ctrl[xy];rows=sorted(risksets[xy]);v=u[rows]; support=len(rows)>=40 and u[:,1].sum()>=15
    say(xy,'G risk seeds',len(rows),'full S G T R',u.sum(0).int().tolist(),'exposed S G T R',v.sum(0).int().tolist(),'T,R,TR changed texts',[splits[xy,k] for k in ['T','R','TR']],'support',bool(support))
    assert all(int(u[:,j].sum())==int(v[:,j].sum()) for j in [1,2,3])
    if xy==M:assert len(rows)>=200 and min(u[:,:2].sum(0))>=80
    assert support
say('triple stanzas (not poems)',dict(n_stanzas)); say('free fields',keys)
for j,a in enumerate(ARMS):say(a,'all',allvals[:,j].sum(0).int().tolist(),'exposed',allvals[sorted(risksets[M]),j].sum(0).int().tolist())
for k in keys[1:7]:
    for a in 'TR':
        vals=[loss[a,k,q] for q in ('old','minus','plus')]+[touched[a,k]]
        line='G-exposed specific strings (one per seed,distinct text) '+k+' '+a+' Gstrings=%d lost=%d new=%d anyloss=%d'%tuple(vals)
        assert line in O; say('exact matches',k,a,'G loss gain seeds-losing',*vals)
# Multinomial count of appearances of each seed, NOT a bootstrap over positions. Match the registered torch stream.
per=json.loads(Path('byseed.json').read_text());assert set(map(int,per))=={FIRST+i for i in risksets[M]}
cols=[ctrl[M][:,j] for j in range(4)]
for k in ('other','moonreturn','refrain'):
    ix=keys.index(k);cols.extend([allvals[:,j,ix] for j in (1,2)])
fixed=torch.zeros((N,5))
for seed,ls in per.items():fixed[int(seed)-FIRST]=torch.tensor(ls)
X=torch.column_stack([*cols,fixed]); gen=torch.Generator().manual_seed(RSEED)
boot=[]
for start in range(0,B,80):
    q=torch.randint(0,N,(80,N),generator=gen);q+=N*torch.arange(80)[:,None]
    freq=torch.bincount(q.flatten(),minlength=80*N).reshape(80,N)
    boot.append(freq.double()@X)
z=torch.cat([X.sum(0,keepdim=True),*boot],0).T
s,g,t,r,go,to,gm,tm,gl,tl,h,d,v,c,sham=z
say('paired seed bootstrap 95% percentile',B,'stream',RSEED,'evaluation N',N,'expected G',f'{h[0]:.4f}')
assert h[0]>=40 and g.min()>0 and s.min()>0 and h.min()>0

def interval(name,stat):
    lo,hi=torch.quantile(stat[1:],torch.tensor([.025,.975])).tolist();est=stat[0].item()
    desc=f'{est:.5f} [{lo:.5f}, {hi:.5f}]';say(name,desc);assert desc in O,desc
    return est,lo,hi

def passbar(name,stat,pt,lower):
    x,l,u=interval(name,stat);ok=x>=pt and l>lower;say('bar',pt,'lower >',lower,ok);return ok

def sign(a,b):
    k=a+b;return min(1,math.ldexp(sum(math.comb(k,i) for i in range(min(a,b)+1)),1-k))
def wilson(a):
    z=NormalDist().inv_cdf(.95);return (a+.5*z*z+z*math.sqrt(a*(1-a/N)+.25*z*z))/(N+z*z)*10000

def gross(y,y2):
    l=int((y>y2).sum());n=int((y<y2).sum());q=sign(l,n);w=wilson(l)
    line=f'lost={l} new={n} discordant={l+n} p={q:.8g} gross WilsonU/10000={w:.5f}';say(line);assert line in O
    return l+n,q,w
for xy in panel:
    u=ctrl[xy]
    for a,b in ('SG','GT','GR','RT'):
        x,y=[u[:,ARMS.index(k)] for k in (a,b)];same=int((x*y).sum());before=int(x.sum());after=int(y.sum());say(xy,a+'->'+b,'retained',f'{same}/{before}','incidence ratio',fmt(after/before),'loss',fmt(1-after/before))
        discord,p,w=gross(x,y)
        if xy==M and a=='R':Dmain,p0=discord,p
surv=passbar('survival G/S',g/s,.60,.50);A1=passbar('A open T loss',1-d/h,.50,.35);A2=passbar('A open V loss',1-v/h,.50,.35);ending=passbar('end V loss',1-c/h,.20,.10)
Bfree=passbar('B free T loss',1-t/g,.50,.35);interval('free R loss',1-r/g);C=passbar('C specificity',(r-t)/g,.05,0) and Dmain>=10 and p0<.05
alt=all(float(a[0])>=.8 and float(torch.quantile(a[1:],.025))>.65 for a in (d/h,v/h,t/g))
assert surv and A1 and A2 and Bfree and C and ending and not alt and not close
say('A B C survival and material endings PASS; vocabulary sufficient',alt,'superiority OPEN; close',len(close),'required 2')
out=[]
for k,old,new in [('other',go,to),('moonreturn',gm,tm),('refrain',gl,tl)]:
    x,lo,hi=interval(k+' T-G per 10000',(new-old)*(10000/N));y=allvals[:,:,keys.index(k)]
    _,_,upper=gross(y[:,1],y[:,2]);out.append(bool(old[0]>=40 and lo>-10 and upper<10))
    say(k,'G',int(old[0]),'T',int(new[0]),'preservation',out[-1])
assert out==[False,False,True]
# MDE is a scale under a normal approximation, not a guarantee and not adjusted for endpoint selection.
say('planned approximate 80% MDE per 10000 with .002 discordance',f'{2.80*math.sqrt(.002/N)*10000:.2f}', 'realized paired MDE scale',f'{2.80*((r[1:]-t[1:])*10000/N).std():.5f}','observed R-T',f'{float(r[0]-t[0])*10000/N:.5f}','specificity exact two-sided p',f'{p0:.8g}')
say('ALL TABLES PASS',checkpins())
