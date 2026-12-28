"""D152. Run here via dispatcher/dpy analyze.py.
No model edits. Draw-level PRs are saved in wide TSV form. For each slot the two
permutations list its radius and direction donors, not its destinations.
"""
import sys
sys.dont_write_bytecode = True
import os
from pathlib import Path
from time import monotonic
from datetime import datetime
import csv
import json
import math
import hashlib
import traceback
from contextlib import redirect_stdout

HERE = Path(__file__).resolve().parent
assert HERE == Path.cwd().resolve()
sys.path.insert(0, str(HERE.parents[1] / 'tools'))
OLD = HERE.parent / '20261225-burn-D07-repl.cut1'
MODEL = Path('~/Projects/daughter-eim1')
WEIGHTS = MODEL / 'weights/daughter-eim1/model.safetensors'
PINS = {WEIGHTS:'7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90',
        HERE/'PREREG.md':'13213e706b3bb8372a533f2bec963fd737876d0495dbfa72c54f9e669dcb355c'}
T0 = monotonic()
EPS = 1.e-8
N = 1999
SEED = 91529001
START = 91520001
V = 384
SIGNS = {'S7':'~。？！，\n ', 'S5':'~。\n？！'}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def gate(test,what):
    if not test:
        raise RuntimeError(what)
    print('GATE PASS',what)


def log(msg):
    print(f'[{monotonic()-T0:.1f}s] {msg}',file=sys.__stdout__,flush=True)


def integrity(stage):
    for path,expected in PINS.items():
        got=sha(path)
        print(stage,path.name,'sha256',got)
        gate(got==expected,path.name+' '+stage)


def generator(seed):
    return t.Generator(device='cpu').manual_seed(seed)


def name(i):
    return {'\n':'⏎',' ':'␠'}.get(model.vocab[i],model.vocab[i])


def stock(seed):
    return model.generate('~',80,temperature=0.85,seed=seed)


def encode(s):
    ids=model.encode(s)
    assert len(ids)==81 and ids[0]==model.id['~'] and 1 not in ids and model.decode(ids)==s
    return ids


def counts(ids):
    return ids.reshape(-1).bincount(minlength=V)


def prob(c):
    return c.double()/c.sum().double()


def direct(x,p=None,center=True):
    """Independent explicit feature covariance, not the donor-space formula."""
    if p is None:
        p=t.full((len(x),),1./len(x),dtype=t.float64)
    if center:
        x=x-p@x
    eig=t.linalg.eigvalsh((x.T*p)@x)
    return (eig.sum()**2/eig.square().sum()).item()


def perm_ok(x):
    # Index range and coverage; a bijection has every bucket occupied.
    return bool(t.zeros_like(x,dtype=t.bool).scatter_(1,x,True).all())


def pin(x,slot,donor=None):
    if donor is None:
        donor=slot
    y=x.clone()
    loc=(x==donor).nonzero(as_tuple=True)
    assert len(loc[0])==len(x)
    y[loc]=x[:,slot]
    y[:,slot]=donor
    assert bool((y[:,slot]==donor).all()) and perm_ok(y)
    return y


def keep(x,slots):
    for j in slots:
        x=pin(x,j)
    assert bool((x[:,slots]==t.tensor(slots)).all())
    return x


def rotate(x,slots,delta):
    """Donor at sign slot j is sign j+delta (cyclic). Non-sign slots untouched."""
    y=x.clone()
    k=len(slots)
    assert bool((x[:,slots]==t.tensor(slots)).all())
    y[:,slots]=t.tensor(slots)[(t.arange(k)[None,:]+delta[:,None])%k]
    assert perm_ok(y)
    return y


class Geometry:
    def __init__(self,x):
        self.x=x
        centered=x-x.mean(0)
        self.r=centered.norm(dim=1)
        assert float(self.r.min())>0
        self.u=(centered/self.r[:,None]).contiguous()
        self.G=self.u@self.u.T
        self.Q=self.G.square()
        self.error=0.
        self.checked=0

    def pr(self,p,R,D,radii=None):
        # Covariance = M - mu mu', M=sum_j b_j u_j u_j', mu=sum_j a_j u_j.
        # Direction donors are unique INDICES even for numerically identical rows.
        assert R.shape==D.shape and R.size(1)==V
        r=self.r if radii is None else radii
        L=r[R]
        w=L*p
        a=t.empty_like(w).scatter_(1,D,w)
        b=t.empty_like(w).scatter_(1,D,w*L)
        h=a@self.G
        z=(a*h).sum(1)
        tr=b.sum(1)-z
        frob2=((b@self.Q)*b).sum(1)-2*(b*h.square()).sum(1)+z.square()
        y=tr.square()/frob2
        assert bool(((y>=1-EPS)&(y<=128+EPS)).all())
        # Check the first draw of every cell against explicit weighted recentering.
        exact=direct(r[R[0]][:,None]*self.u[D[0]],p)
        self.error=max(self.error,abs(exact-y[0].item()))
        self.checked+=1
        assert self.error<EPS
        return y


def ref(x,obs):
    lo,med,hi=t.quantile(x,t.tensor([0.025,0.5,0.975],dtype=t.float64)).tolist()
    n=int((x<=obs).sum())
    return n,(n+1)/(len(x)+1),lo<=obs<=hi,lo,med,hi


def stat(label,x,obs):
    n,q,inside,lo,med,hi=ref(x,obs)
    print(f'{label} mean={x.mean():.5f} gap={x.mean()-obs:+.5f} median={med:.5f} ref95=[{lo:.5f}, {hi:.5f}] <=stock {n}/{len(x)} lower+1={q:.4f} inside={inside}')
    return q,inside


def anchor(g):
    print('\nANCHOR: recompute only D07-repl Control A |',OLD.name)
    out=(OLD/'output.txt').read_text()
    gate(sha(OLD/'output.txt')=='9d131be63d3b37fc1249e3a1abb231dfae81d0ae0951dc8983e93ba368dc35ef','cut1 pinned output.txt')
    for fn in ['fresh.jsonl','assignments.tsv','analyze.py','PREREG.md']:
        digest=sha(OLD/fn)
        gate(digest in out,fn+' matches cut1 log '+digest)
    data=[json.loads(line) for line in (OLD/'fresh.jsonl').read_text().splitlines()]
    gate([d['seed'] for d in data]==list(range(73070001,73070201)),'cut1 200 seed range 73070001..73070200')
    ids=t.tensor([encode(d['text']) for d in data])
    gate(all(stock(data[i]['seed'])==data[i]['text'] for i in (0,100,199)),'cut1 3/3 stock spot regenerations')
    p=prob(counts(ids))
    observed=direct(g.x[ids.flatten()]); check=direct(g.x,p)
    print(f'cut1 observed PR={observed:.5f}, 。 {int(counts(ids)[stop])}/{ids.numel()}, token/weighted err={abs(check-observed):.3e}')
    gate(abs(check-observed)<EPS and f'input PR={observed:.5f}' in out,'cut1 observed PR')
    with (OLD/'assignments.tsv').open() as f:
        records=list(csv.DictReader(f,delimiter='\t'))
    seeds=list(range(73074001,73075000))
    gate([int(row['seed']) for row in records]==seeds,'cut1 permutation seeds 73074001..73074999')
    perm=t.stack([t.randperm(V,generator=generator(seed)) for seed in seeds])
    # Archived method permuted counts; moving intact donors requires the inverse.
    inverse=perm.argsort(1)
    fixed=pin(inverse,stop)
    assert t.equal(fixed,pin(perm,stop).argsort(1))
    natural=t.arange(V).expand_as(perm)
    old=[g.pr(p,inverse,inverse),g.pr(p,fixed,fixed),g.pr(p,natural,perm)]
    tails=[]
    for title,y in zip(('permute_counts','fix_stop','keep_lengths'),old):
        golden=t.tensor([float(row[title]) for row in records],dtype=t.float64)
        err=float((y-golden).abs().max())
        gate(err<EPS,f'cut1 {title} max |error|={err:.4e}')
        stat('cut1 '+title,y,observed)
        tails.append(ref(y,observed))
    gate(tails[0][0]==0 and tails[1][0]==191 and tails[1][2] and '0/999' in out and '191/999' in out, 'cut1 premise independently reproduced; enable fresh analysis')
    log('anchor passed')


def new_sample():
    text=[]
    with open('fresh.jsonl','w') as f:
        for n,seed in enumerate(range(START,START+240),1):
            s=stock(seed)
            text.append(encode(s))
            print(json.dumps(dict(seed=seed,text=s),ensure_ascii=False),file=f)
            if n%60==0: log(f'new stock poems {n}/240')
    ids=t.tensor(text)
    c=counts(ids)
    print(f'\nSTOCK: {len(ids)} poems seeds {START}..{START+len(ids)-1}, bare ~ + 80 draws at temperature 0.85, all 81 counted, positions={ids.numel()}, types={int((c>0).sum())}/384')
    print('fresh.jsonl sha256',sha('fresh.jsonl'))
    top=t.argsort(c,descending=True,stable=True).tolist()
    print('Frequent:', ' '.join(f'{name(i)}={c[i]}' for i in top[:8]))
    print(f'。 {int(c[stop])}/{ids.numel()} = {float(prob(c)[stop]):.2%}')
    for key,group in signs.items():
        print(key,''.join(map(name,group)),' '.join(f'{name(i)}={c[i]}' for i in group),f'sum={int(c[group].sum())}/{ids.numel()} share={float(prob(c)[group].sum()):.2%}')
    gate(top[0]==stop,'。 most frequent')
    with open('counts.tsv','w') as f:
        print('id','token','all','first','last',sep='\t',file=f)
        l,r=counts(ids[:120]),counts(ids[120:])
        for i in range(V): print(i,name(i),int(c[i]),int(l[i]),int(r[i]),sep='\t',file=f)
    return ids,top[:8]


def randomize():
    gen=generator(SEED)
    R,D,sh=[],[],[]
    for _ in range(N):
        R.append(t.randperm(V,generator=gen)); D.append(t.randperm(V,generator=gen))
        sh.append(t.cat([t.randint(1,len(v),(2,),generator=gen) for v in signs.values()]))
    R,D,sh=t.stack(R),t.stack(D),t.stack(sh)
    gate(perm_ok(R) and perm_ok(D) and not t.equal(R,D),'independent banks bijective and distinct')
    shifts={label:sh[:,2*i:2*i+2] for i,label in enumerate(signs)}
    print(f'Paired draws={N} generator={SEED} order=R,D,S7 offsets r/d,S5 offsets r/d. Quantiles linear. Lower+1=(weak count+1)/{N+1}.')
    return R,D,shifts


def synthetic_checks(g,p,R,D):
    R,D=R[:128],D[:128]; Rp,Dp=pin(R,stop),pin(D,stop)
    unit=t.ones_like(g.r)
    a,b,c,f=[g.pr(p,r,d,unit) for r,d in ((R,D),(Rp,D),(R,Dp),(Rp,Dp))]
    eq=max(float((a-b).abs().max()),float((b+c-a-f).abs().max()))
    long=unit.clone(); long[stop]=10.
    planted=(g.pr(p,R,D,long)-g.pr(p,Rp,D,long)).mean().item()
    shift=g.x+10*g.r.mean()*g.u[stop]
    trans=abs(direct(g.x,p)-direct(shift,p))
    raw=abs(direct(g.x,p,False)-direct(shift,p,False))
    print(f'Synthetic checks 128 draws: equal-radii max radius/interaction={eq:.4e}, 10x planted stop radius mean fall={planted:.5f}; shift error={trans:.4e}, uncentered shift={raw:.5f}')
    gate(eq<EPS and planted>1 and trans<EPS and raw>1,'length and recentering controls')


def mc(x):
    m=float(x.mean()); half=1.96*float(x.std())/math.sqrt(len(x))
    return m,m-half,m+half


def pm(x):
    m,a,b=mc(x)
    return f'{m:+.5f} [{a:+.5f}, {b:+.5f}]'


def contrast(cells):
    a,b,c,f=cells
    joint=a-f; r=a-b; d=a-c; interaction=joint-r-d
    L=(r+c-f)*.5; U=(d+b-f)*.5
    assert float((L+U-joint).abs().max())<EPS
    return {'A-B':r,'A-C':d,'A-F':joint,'B-F':b-f,'C-F':c-f,'I':interaction,'L':L,'U':U}


def summary(label,cells,obs,detail=True,base=None,draws=True):
    z=contrast(cells)
    means=' '.join(f'{s}={float(v.mean()):.5f}' for s,v in zip('ABCF',cells))
    print(label,means)
    if detail and draws:
        for s,v in zip('ABCF',cells): stat('  '+s,v,obs)
    if draws:
        fields=list(z) if detail else ['A-F','I']
        print('  mean [MC95]', '; '.join(f'{k} {pm(z[k])}' for k in fields))
        if base is not None:
            print('  vs free-stop contrast (this minus free-stop):','; '.join(f'd{k} {pm(z[k]-base[k])}' for k in ('I','A-F','B-F')))
    else:
        print('  exact means, no MC interval:', ' '.join(f'{k}={float(v.mean()):+.5f}' for k,v in z.items()))
    return z


def classify(z,cells,obs,orig_gap):
    joint=float(z['A-F'].mean()); L=float(z['L'].mean()); U=float(z['U'].mean())
    I,lo,hi=mc(z['I'])
    mat=abs(I)>=.10*abs(joint) and (lo>0 or hi<0)
    if joint<=0: which='no-positive-fall'
    elif L>=.75*joint: which='radius'
    elif U>=.75*joint: which='direction'
    else: which='shared'
    B,C,F=[ref(y,obs)[2] for y in cells[1:]]
    print(f'  attribution={which}, radius-only inside={B}, direction-only inside={C}, both inside={F}; material I={mat} (threshold 10% plus MC95 excluding zero)')
    if joint>0:
        print(f'  L/joint={L/joint:.2%} U/joint={U/joint:.2%} bar=75%; I/joint={I/joint:+.2%}')
    if abs(orig_gap)>EPS: print(f'  |I|/|intact gap|={abs(I/orig_gap):.2%}')
    return which,B,C,F,mat


class Experiment:
    def __init__(self,g,ids,key,bank):
        self.g=g; self.key=key; self.ledger={}
        self.p=prob(counts(ids)); self.obs=direct(g.x,self.p)
        self.R,self.D,self.sh=bank
        self.id=t.arange(V).expand_as(self.R)
        self.free=None
        expanded=direct(g.x[ids.flatten()])
        natural=g.pr(self.p,self.id[:1],self.id[:1])[0].item()
        err=max(abs(self.obs-expanded),abs(self.obs-natural))
        print(f'\n=== {key} positions={ids.numel()}, 。={float(self.p[stop]):.2%}, stock PR={self.obs:.5f} max|weighted-expanded-natural|={err:.3e}')
        assert err<EPS

    def evaluate(self,r,d):
        return self.g.pr(self.p,r,d)

    def save(self,label,columns,values):
        for k,y in zip(columns,values):
            col=label+'.'+k
            assert col not in self.ledger and len(y)==N
            self.ledger[col]=y

    def factorial(self,label,r,d,rp,dp,baseline=None):
        a=self.evaluate(r,d) if baseline is None else baseline
        cells=(a,self.evaluate(rp,d),self.evaluate(r,dp),self.evaluate(rp,dp))
        self.save(label,'ABCF',cells)
        return cells

    def main(self):
        self.intact=self.evaluate(self.R,self.R)
        rp,dp=pin(self.R,stop),pin(self.D,stop)
        fixed=self.evaluate(rp,rp)
        lens=self.evaluate(self.id,self.D)
        self.save('intact',['loose','pin','lengths_only'],[self.intact,fixed,lens])
        lower,_=stat('intact free',self.intact,self.obs)
        _,inside=stat('intact keep 。',fixed,self.obs)
        stat('all radii kept; directions loose',lens,self.obs)
        self.gap=float(self.intact.mean())-self.obs
        print('  intact paired fall',pm(self.intact-fixed),f'residual={float(fixed.mean())-self.obs:+.5f}')
        if abs(self.gap)>EPS: print(f'  intact mean gap closed={float((self.intact-fixed).mean())/self.gap:.2%}')
        hits=int(lower<=.025)+int(inside)
        verdict=['FAILED','PARTIAL','REPLICATED'][hits]
        print('  premise pattern (lower+1 <=0.025 and pinned central 95%):',verdict)
        cells=self.factorial('stop',self.R,self.D,rp,dp)
        self.free=cells[0]
        self.z=summary(self.key+' independent stop',cells,self.obs)
        self.cl=classify(self.z,cells,self.obs,self.gap)
        print('  MC95 L - 0.75 joint:',pm(self.z['L']-.75*self.z['A-F']))
        return verdict,self.cl[0]=='radius' and self.cl[1] and not self.cl[2]

    def other_rows(self,top):
        print('Controls: A/B/C/F paired mean PR; comparisons to pinning 。 in the same draw. Equal exposure pins the donor AT the 。 slot.')
        for matched in [False,True]:
            results=[]
            for i in top[1:]:
                slot=stop if matched else i
                label=('at-stop-' if matched else 'own-slot-')+name(i)
                rp,dp=pin(self.R,slot,i),pin(self.D,slot,i)
                if not matched:
                    intact=self.evaluate(rp,rp)
                    self.save('intact',[name(i)],[intact])
                    stat('intact '+label,intact,self.obs)
                    print('  intact fall',pm(self.intact-intact))
                cells=self.factorial(label,self.R,self.D,rp,dp,self.free)
                z=summary(label,cells,self.obs,False,self.z)
                results.append((i,z))
            for field in ('A-F','I'):
                which=max(results,key=lambda row:abs(float(row[1][field].mean())))
                val=float(which[1][field].mean()); val0=float(self.z[field].mean())
                print(f'  matched={matched} {field} stop={val0:+.5f} max absolute control: {name(which[0])}={val:+.5f}; stop larger in magnitude={abs(val0)>abs(val)}')

    def sign_context(self,k):
        slots=signs[k]; others=[i for i in slots if i!=stop]
        r,d=keep(self.R,others),keep(self.D,others)
        rp,dp=pin(r,stop),pin(d,stop)
        cells=self.factorial(k+'-context',r,d,rp,dp)
        z=summary(self.key+' '+k+' other signs pinned',cells,self.obs,True,self.z)
        classify(z,cells,self.obs,self.gap)
        diff=z['B-F']-self.z['B-F']
        print('  direction enhancement',pm(diff),'supported=',mc(diff)[1]>0)
        return mc(diff)[1]>0

    def rotations(self,k):
        slots=signs[k]; size=len(slots)
        rp,dp=keep(self.R,slots),keep(self.D,slots)
        dr,dd=self.sh[k].T
        r,d=rotate(rp,slots,dr),rotate(dp,slots,dd)
        # Same non-sign permutation in the intact identity and rotation cases.
        intact0=self.evaluate(rp,rp); intact1=self.evaluate(r,r)
        self.save(k+'-intact',['natural','rotated'],[intact0,intact1])
        stat(k+' signs fixed intact',intact0,self.obs)
        stat(k+' signs rotated intact',intact1,self.obs)
        print('  intact rotated - fixed PR',pm(intact1-intact0))
        cells=self.factorial(k+'-cycles',r,d,rp,dp)
        z=summary(self.key+' '+k+' rotation (group restored vs rotated)',cells,self.obs,True,self.z)
        identity=t.arange(V).expand(size,V)
        donor=rotate(identity,slots,t.arange(size))
        raw=self.evaluate(donor,donor)
        assert abs(float(raw[0])-self.obs)<EPS
        for i,val in enumerate(raw):
            print(f'  {k} intact stock shift={i} donor_at_stop={name(int(donor[i,stop]))} PR={val:.5f} vs stock={float(val)-self.obs:+.5f}')
        print(f'  {k} mean nonidentity stock shift minus stock={float(raw[1:].mean())-self.obs:+.5f}')
        err=max(float((intact0-intact1).abs().max()),float((raw-raw[0]).abs().max()),max(float((v-cells[3]).abs().max()) for v in cells))
        if self.key=='P' and k=='S5': gate(err<EPS,f'P S5 rotations invariant max error {err:.3e}')
        return float((intact1-intact0).mean()),float(z['I'].mean()),err

    def stock_transpose(self,slots):
        idx=t.tensor([i for i in range(V) if i not in slots])
        x=t.arange(V).repeat(len(idx),1)
        y=x.clone(); y[:,stop]=idx; y[t.arange(len(idx)),idx]=stop
        assert perm_ok(y)
        # A=swap both away from natural, B=only direction swapped away,
        # C=only radius swapped away, F=natural. This is not the loose null.
        cells=tuple(self.evaluate(a,b) for a,b in [(y,y),(x,y),(y,x),(x,x)])
        assert float((cells[-1]-self.obs).abs().max())<EPS
        z=summary(f'{self.key} otherwise-natural transpositions outside S7 n={len(idx)}',cells,self.obs,draws=False)
        for col in ('A-F','B-F','C-F','I'):
            y=z[col]
            print(f'  {col} positive={int((y>EPS).sum())}/{len(y)} min={float(y.min()):+.5f} max={float(y.max()):+.5f}')
        with open('transpositions-'+self.key+'.tsv','w') as f:
            print('donor','token','A','B','C','F',sep='\t',file=f)
            for i,*v in zip(idx.tolist(),*[q.tolist() for q in cells]): print(i,name(i),*v,sep='\t',file=f)

    def write(self):
        path='draws-'+self.key+'.tsv'
        with open(path,'w') as f:
            print('draw0',*self.ledger,sep='\t',file=f)
            for i,row in enumerate(zip(*[x.tolist() for x in self.ledger.values()])):
                print(i,*(f'{v:.12f}' for v in row),sep='\t',file=f)
        print(path,'rows',N,'PR columns',len(self.ledger),'sha256',sha(path))


def features(g,top):
    print('Unweighted vocabulary center, descending rank (ties share rank); cosine with 。')
    for i in dict.fromkeys(top+signs['S7']):
        rank=1+int((g.r>g.r[i]+1.e-12).sum())
        ties=int(((g.r-g.r[i]).abs()<1.e-12).sum())
        print(f'  {name(i)} radius={g.r[i]:.6f} rank={rank}/384 ties={ties} vs median={g.r[i]/t.quantile(g.r,.5):.4f}x cos={g.G[stop,i]:+.5f}')


def study(tables):
    anchor(tables['E'])
    ids,top=new_sample()
    bank=randomize()
    synthetic_checks(tables['E'],prob(counts(ids)),*bank[:2])
    print('A=free B=radius pinned C=direction pinned F=both pinned (rotation: free means nonidentity cycle). Positive effects lower PR.')
    print('I=(A-F)-(A-B)-(A-C); L=(A-B+C-F)/2 U=(A-C+B-F)/2. Intervals on means = conditional paired MC95, not text CIs.')
    cycles={}
    for label,g in tables.items():
        exp=Experiment(g,ids,label,bank)
        features(g,top)
        status=exp.main()
        exp.other_rows(top)
        for key in signs:
            context=exp.sign_context(key)
            if key=='S7' and label=='E':
                main=status; enhanced=context
            cycles[label,key]=exp.rotations(key)
        exp.stock_transpose(signs['S7'])
        exp.write()
        log(f'{label} complete')
    for key,half in [('first120',ids[:120]),('last120',ids[120:])]:
        exp=Experiment(tables['E'],half,key,bank)
        exp.main(); exp.sign_context('S7'); exp.write()
    for label,g in tables.items():
        gate(g.error<EPS,f'{label} explicit covariance eigenvalue checks n={g.checked} max |error|={g.error:.4e}')
    print('\nPREDICTIONS D152: E intact',main[0],'; independent radius dominance AND inclusion',main[1],'; S7 context enhancement',enhanced)
    p,w=cycles['P','S5'],cycles['W','S5']
    print(f'S5 intact rotated minus fixed mean P={p[0]:+.5f} W={w[0]:+.5f}, |P|<|W|={abs(p[0])<abs(w[0])}; factorial I P={p[1]:+.5f} W={w[1]:+.5f}')
    print('Date ritual poem (outside analysis): seed 20261227')
    poem=stock(20261227)
    Path('poem.txt').write_text(poem+'\n')
    print(json.dumps(poem,ensure_ascii=False),'sha256',sha('poem.txt'))


def run():
    global t,model,stop,signs
    print('D152 | Daughter EIM-1 |',HERE.name,datetime.now().astimezone().isoformat())
    print('analyze.py sha256',sha(__file__))
    integrity('PRE')
    try:
        try:
            import torch as t
            import common
            t.set_num_interop_threads(1)
            model=common.load(threads=1)
        except Exception as e:
            print('blocked:',repr(e))
            return 2
        print(f'Torch={t.__version__} CPU threads={t.get_num_threads()} interop={t.get_num_interop_threads()} nice={os.nice(0)}; stock daughter.py sha256 {sha(MODEL/"daughter.py")}')
        with t.inference_mode():
            e=model.embed; w=model.W['input.word'].T
            p=(model.W['input.meaning']@model.W['descriptors']).T
            err=float((e-(p+w)).abs().max())
            gate(e.shape==(384,128) and e.dtype==t.float64 and e.device.type=='cpu' and t.get_num_threads()==1 and err<EPS, f'stock 384 x 128 float64 E=P+W max err={err:.4e}')
            stop=model.id['。']
            signs={label:[model.id[c] for c in chars] for label,chars in SIGNS.items()}
            gate(bool((p[signs['S5']]==p[stop]).all()),'S5 projections equal')
            study({label:Geometry(x) for label,x in [('E',e),('P',p),('W',w)]})
    except Exception:
        print('FAILED OR INCOMPLETE')
        traceback.print_exc(file=sys.stdout)
        raise
    finally:
        integrity('POST')
    print(f'COMPLETE. Hashes unchanged. elapsed={monotonic()-T0:.1f}s')
    return 0


if __name__=='__main__':
    with open('output.txt','w',encoding='utf8',buffering=1) as out,redirect_stdout(out):
        sys.exit(run())
