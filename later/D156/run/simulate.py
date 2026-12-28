"""D156: generators and anchors. All external inputs are read-only."""
import sys
sys.dont_write_bytecode=True
import contextlib, csv, ctypes, gzip, hashlib, io, json, math, os, random, subprocess, time
from collections import Counter
from pathlib import Path
from statistics import median
import torch
ROOT=Path(__file__).resolve().parent
assert Path.cwd()==ROOT
ORIG=ROOT.parent/'20261224-wave4-D36'
CUT=ROOT.parent/'20261225-burn-D36-repl.cut1'
BANK=ROOT.parent/'20261224-wave3-D19/corpus-T1-star.txt.gz'
sys.path.insert(0,str(ROOT.parents[1]))
from tools.common import WDIR, load, poem
PINS={Path('PREREG.md'):'0994ce799df22b9ce4f1186dfa6ea20b651d15979b63c1f5030eb52f59e9735f',
      Path(WDIR)/'model.safetensors':'7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90',
      Path(WDIR)/'config.json':'36905e2a909714a867c95c0b68c1d2563d7e7048c81532bddb2acd359bc80092',
      ORIG/'analyze.py':'dacdf143866dc50fd5161931359a42da96a5a45ea86f654b94e664d6b99f4500',
      ORIG/'fake-pairs.json':'628bfa33aba5ac0db9d68c7374bb32fa2feb659a25f06bc4c337676de9646c60',
      ORIG/'displacement.tsv':'577799c6c05e285283cee411745d1ad869c78df30a5a87689f0dd0b0a917b7bc',
      CUT/'worlds.py':'e3eeb6aaae69e7b65a5a89e76870597760ac86b8d4e08a9861d3116b4abaa835',
      CUT/'fresh.py':'5cb10e5f2279e7c5f8c4ef84301d07109d6ab08832017b4c0fd7dd8e293905f8',
      CUT/'scale.tsv':'80d755a8d693a758265caae50029a344ce4c1169cd9500d9b486ca6e224b3672',
      BANK:'24f01220b18b7a09c5c760d80603218bbb9a278da5c15c4603e141837e221f01'}
N=57330
I=range(384)
BINS=range(4,18,2)
START=time.monotonic()

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def clock(label):
    print(label, 'wall %.2fs cpu %.2fs'%(time.monotonic()-START,time.process_time()),flush=True)

def guard(label):
    for path,ref in PINS.items():
        h=sha(path); print(label,path.parent.name+'/'+path.name,h);assert h==ref

def rows(path):
    with Path(path).open(encoding='utf8') as f:return list(csv.DictReader(f, delimiter='\t'))

def quantile(v,p):
    a=sorted(v);k,f=divmod((len(a)-1)*p,1);j=int(k)
    return a[j] if not f else (1-f)*a[j]+f*a[j+1]

def band(v):return [quantile(v,p) for p in (.025,.50,.975)]

def compile_fit():
    # No compiler temporary files outside this run. Single foreground subprocess.
    cmd=['g++','-std=c++17','-O3','-ffp-contract=off','-fPIC','-shared','scatter.cpp','-o','scatter.so']
    subprocess.run(cmd,env=dict(os.environ,TMPDIR=str(ROOT)),check=True)
    global native
    native=ctypes.CDLL(str(ROOT/'scatter.so')).fit_d36
    native.argtypes=[ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int,ctypes.POINTER(ctypes.c_double)]
    native.restype=None
    print('native',*cmd,'source',sha('scatter.cpp'))

def vfit(x,real=False):
    xx=x[8:]; n=len(xx); out=(ctypes.c_double*7)()
    native(n,(ctypes.c_int*n)(*xx),int(real),out)
    assert all(math.isfinite(t) for t in out) and out[0]>0, (list(out),x)
    return list(out)

def tail(x):
    t=x[-256:]; d=sorted((a-b)**2/max(1,a+b) for k in (1,2,3) for a,b in zip(t,t[k:]))
    return math.fsum(d[:len(d)//2])/(len(d)//2)

def inputs(model):
    global T,V,HAN
    V=list(model.vocab); HAN=[i for i,c in enumerate(V) if '\u4e00'<=c<='\u9fff']
    bias=model.W['bias']; lattice=(bias[0]-bias.min()).exp().round()
    assert torch.equal((lattice/lattice.mean()).float().double().log().float().expand_as(bias),bias.float())
    T=(lattice.long()-1).tolist()
    assert (len(HAN),len(V),sum(T),T[0],T[1])==(376,384,N,1689,1864)
    tags=model.W['descriptors'][:96]; tags=tags-tags.amin(1,keepdim=True)>1e-5
    assert int(tags.sum())==1245 and torch.get_num_threads()==1 and bias.device.type=='cpu'
    print('Census: all 384 signs x',len(bias),'bias rows exact; training length 57,330 = 57330; Han 376; V skips 8, Q takes last 256 (gaps 1, 2, 3). CPU',torch.__version__,'threads',torch.get_num_threads(),'nice',os.nice(0))
    return [[i for i in HAN if t[i] and T[i]<150] for t in tags.tolist()]

class World:
    def __init__(self,t,b,c,tie):
        self.t=t; self.b=b; self.c=c; self.tie=tie
        self.s=[a-y+z for a,y,z in zip(t,b,c)]
        self.nb=sum(b);self.nc=sum(c);self.ng=self.nb+self.nc
        self.g=100*self.ng/N; self.bin=2*(self.ng*50//N)
        self.r=2*sum(map(min,b,c))/self.ng
        assert all(0<=y<=a and z>=0 for a,y,z in zip(t,b,c))
        assert sum(self.s)-sum(t)==self.nc-self.nb
        assert abs(sum(abs(a-bb) for a,bb in zip(t,self.s))-(1-self.r)*self.ng)<1e-8
    def x(self):
        jj=sorted((i for i in HAN if self.s[i]),key=lambda i:(-self.s[i],self.tie[i]))
        return [self.t[i] for i in jj]

class D:
    # Original D19 stanza bank. Pre-indexing rare-tag availability is identical
    # to querying all columns of the permuted matrix on each draw.
    def __init__(self,model,tags):
        with gzip.open(BANK,'rt',encoding='utf8') as src:
            poems=[line.rstrip('\n').replace('⏎','\n') for line in src]
        assert len(poems)==5000 and all(len(p)==81 and p[0]=='~' for p in poems)
        blocks=[[0]+model.encode(q) for p in poems for q in p[1:].split('~') if q]
        self.L=torch.tensor(list(map(len,blocks)),dtype=torch.float32)
        rr=torch.arange(len(blocks)).repeat_interleave(self.L.long())
        cc=torch.tensor([i for b in blocks for i in b])
        self.M=torch.bincount(rr*384+cc,minlength=len(blocks)*384).view(-1,384).float()
        assert torch.equal(self.L,self.M.sum(1))
        self.has=[self.M[:,inds].sum(1)>0 for inds in tags if len(inds)>=3]
        print('D bank D19 poems',len(poems),'stanzas',len(self.M),'eligible rare theme rows',len(self.has))
    def seed(self,seed): self.g=torch.Generator().manual_seed(seed)
    def draw(self,archive=False):
        g=self.g; a,z,b,e,f,n=torch.rand(6,generator=g,dtype=torch.float64).tolist()
        ub=0 if archive and z<.5 else .08*b;uc=.08*a
        extra=0 if e<.25 else 5000*f
        sets=torch.randint(len(self.has),(1+int(3*n),),generator=g).tolist() if extra else []
        perm=torch.randperm(len(self.M),generator=g)
        cum=self.L[perm].cumsum(0)
        def cut(target,idx):
            if target<=0:return idx
            base=float(cum[idx-1]) if idx else 0.
            return int((cum<base+target).sum())+1
        ia=cut(N*(1-ub),0);ib=cut(N*ub,ia);ic=cut(N*uc,ib)
        t=self.M.index_select(0,perm[:ib]).sum(0).long().tolist()
        only_b=self.M.index_select(0,perm[ia:ib]).sum(0).long().tolist()
        only_c=self.M.index_select(0,perm[ib:ic]).sum(0)
        rest=perm[ic:]
        for tag in sets:
            ok=self.has[tag][rest]; candidates=rest[ok]
            take=int((self.L[candidates].cumsum(0)<extra/len(sets)).sum())+1
            only_c+=self.M.index_select(0,candidates[:take]).sum(0)
            rest=torch.cat((rest[~ok],candidates[take:]))
        return World(t,only_b,only_c.long().tolist(),torch.rand(384,generator=g,dtype=torch.float64).tolist())

class Fixed:
    def __init__(self,blocks,planted):
        self.blocks=blocks
        d=rows(ORIG/'displacement.tsv'); assert [r['character'] for r in d]==[V[i] for i in HAN]
        plus=[0]*384; minus=[0]*384
        for r in d:
            i=V.index(r['character']);assert T[i]==int(r['training_count'])
            if r['call']=='too rare':plus[i]=int(r['place_suggests'])-T[i]
            if r['call']=='too common':minus[i]=T[i]-int(r['place_suggests'])
        # Compare without using cut1 code for the simulation itself.
        import worlds
        assert {V[i]:T[i]+v for i,v in enumerate(plus) if v}==worlds.EXPECTED
        assert {V[i]:v for i,v in enumerate(minus) if v}==worlds.REMOVALS
        assert (sum(plus),sum(minus))==(871,37)
        if not planted: plus=[int(i in HAN and T[i]==0) for i in I]; minus=[0]*384
        self.plus=plus;self.minus=minus;self.cost=sum(plus)+sum(minus)
        self.pool=[i for i in I for _ in range(T[i]-minus[i])]
        print('P' if planted else 'U','private fixtures from D36 vs cut1 exact; applied positive signs',sum(v>0 for v in plus),'mass',sum(plus),'negative signs',sum(v>0 for v in minus),'mass',sum(minus))
    def seed(self,seed):self.rng=random.Random(seed)
    def draw(self):
        r=self.rng
        while True:
            budget=round(N*r.uniform(.02,.20))-self.cost
            n=r.randint(0,budget); b=self.minus.copy(); c=self.plus.copy()
            for i in r.sample(self.pool,n):b[i]+=1
            added=0
            while added<budget-n:
                blk=r.choice(self.blocks);added+=len(blk)
                for i in blk:c[i]+=1
            if all(T[i]-b[i]+c[i]>0 for i in HAN): break
        return World(T,b,c,[r.random() for _ in I])


def anchor_d(d,original_v):
    tab=json.loads((ORIG/'fake-pairs.json').read_text());assert len(tab)==400
    d.seed(20261224+42)
    maxdiff=0.;maxll=0.;checked=0
    for j,row in enumerate(tab):
        w=d.draw(archive=True)
        assert w.nb==row['own'] and w.nc==row['missing'] and (w.nb==0)==row['sup'],(j,w.nb,w.nc,row)
        if j<20 or j%40==0:
            v,ll,*_=vfit(w.x()); checked+=1
            maxdiff=max(maxdiff,abs(v-row['v']));maxll=max(maxll,abs(ll-row['ll']))
    print('D36 private lengths match 400/400; fitted V checked',checked,'max |V error|',maxdiff,'max |log likelihood error|',maxll)
    assert maxdiff<1e-8 and maxll<1e-6
    sub=[(r['own']+r['missing'])*100/N for r in tab if not r['sup'] and abs(math.log(r['v']/original_v))<math.log(1.2)]
    lo,m,hi=band(sub)
    print(f'D36 R3 archive two-sided only, factor 1.2: {len(sub)} matches, {m:.1f}% [{lo:.1f}, {hi:.1f}] of fixed N. Raw median {m:.6f}%.')
    assert len(sub)==51 and f'{m:.1f}'=='8.5'
    return m

def anchor_p(p,q):
    p.seed(36012505)
    tab=[r for r in rows(CUT/'scale.tsv') if r['bank']=='planted']; assert len(tab)==4000
    pairs=[]
    for j,row in enumerate(tab):
        w=p.draw(); q0=tail(w.x())
        assert int(row['world'])==j and (q0,w.nb,w.nc)==(float(row['Q']),int(row['T_only']),int(row['S_only'])),j
        assert abs(w.g-float(row['private_pct_of_T']))<1e-10
        pairs.append((q0,w.g))
    def near(t):return band([v for _,v in sorted(pairs[:3000],key=lambda a:abs(a[0]-t))[:150]])
    lo,m,hi=near(q); cover=0;err=[]
    for u,v in pairs[3000:]:
        a,guess,b=near(u);cover+=a<=v<=b;err.append(abs(guess-v))
    print(f'cut1 P regeneration matches 4000/4000 Q and both private lengths; nearest 150/3000: {m:.2f}% [{lo:.2f}, {hi:.2f}], raw median {m:.6f}%; held out {cover}/1000 = {cover/10:.1f}% MdAE {median(err):.3f} pp')
    assert f'{m:.2f}'=='12.29' and cover==958
    return m

def generators(model):
    tags=inputs(model); compile_fit()
    x=[T[i] for i in HAN]; old=vfit(x,True); safe=vfit(x); q=tail(x)
    print('Observed V at count 14: archive 3-start',old,'fit_safe',safe,'V,ll,eps,dl,pl,ph,extended passes')
    print(f'Observed anchor V={old[0]:.4f}, fair V={safe[0]:.8f}, trimmed Q={q:.8f} raw {q}')
    assert f'{old[0]:.4f}'=='0.0956' and f'{q:.8f}'=='0.02742279'
    assert f'{safe[0]:.4f}'=='0.0956' or abs(safe[0]-old[0])<.02
    d=D(model,tags); m1=anchor_d(d,old[0]);clock('D anchor')
    sys.path.insert(0,str(CUT));import fresh
    captured=io.StringIO()
    with contextlib.redirect_stdout(captured):blocks=fresh.generate(model)
    print(captured.getvalue(),end='')
    assert '0b30e5c97efe1c27c15aaffaee8879b3e37f6a04cf6077f973b6b73ad8e4f607' in captured.getvalue()
    p=Fixed(blocks,True);u=Fixed(blocks,False)
    m2=anchor_p(p,q)
    print('PREMISE PASS: 12.29% is from 20261225-burn-D36-repl.cut1 only. Separate checked D36-repl used another grid (16%); not the comparison here.')
    clock('P anchor')
    return {'D':d,'P':p,'U':u},[safe[0],q],m2-m1


def corners(w,seed):
    """Given T and the exact private multiset u, vary b with c=u-b.
    Capacity from b<=T, b<=u and preserving S>=1 on supported Han.
    On each coordinate, min(b,u-b) has successive marginal increments
    +1, then possibly 0, then -1. Fill the best increments first for max.
    """
    u=list(map(int.__add__,w.b,w.c)); rng=random.Random(seed)
    cap=[min(t,a) for t,a in zip(w.t,u)]
    base=[0]*384
    for i in HAN:
        if w.s[i]==0:base[i]=cap[i]=w.b[i]
        else:cap[i]=min(cap[i],(w.t[i]+u[i]-1)//2)
    assert all(base[i]<=w.b[i]<=cap[i] for i in I)
    order=list(I);rng.shuffle(order)
    def make(maximize):
        b=base.copy(); rem=w.nb-sum(b)
        phases=[[a//2 for a in u],[(a+1)//2 for a in u],cap] if maximize else [cap]
        for phase in phases:
            for i in order:
                z=min(rem,max(0,min(cap[i],phase[i])-b[i]))
                b[i]+=z; rem-=z
        assert rem==0
        c=[a-v for a,v in zip(u,b)]
        r=World(w.t,b,c,w.tie)
        assert all(b[i]+c[i]==u[i] for i in I) and r.nb==w.nb and r.nc==w.nc
        assert all(bool(w.s[i])==bool(r.s[i]) for i in HAN)
        return r
    low=make(False);high=make(True);assert high.r>=max(w.r,low.r)-1e-10
    return low,high


def witness():
    # The least containing counterexample on all non-reserved vocabulary signs.
    s=T.copy()
    for i in range(382,1,-1):s[i]=max(s[i],s[i+1])
    lift=[s[i]-T[i] for i in I];assert sum(lift)==2673
    # Keep private type union even without relying on new, untouched types:
    # only convert shared copies of signs which already have a positive lift.
    pool=[i for i in I if lift[i] for _ in range(T[i])];random.Random(1562795).shuffle(pool)
    with open('witness.tsv','w') as f:
        print('target\tid\tsign\tT\tS\tshared\tB\tC',file=f)
        for target in (8.5,12.29):
            pairs=round((N*target/100-sum(lift))/2);assert len(pool)>=pairs
            b=Counter(pool[:pairs]); c=[b[i]+lift[i] for i in I]
            assert all(b[i]<=T[i] and T[i]-b[i]+c[i]==s[i] and bool(b[i]+c[i])==bool(lift[i]) for i in I)
            for i in I:print(target,i,repr(V[i]),T[i],s[i],T[i]-b[i],b[i],c[i],sep='\t',file=f)
            gross=pairs+sum(c)
            print(f'Identical-order witness at {target}%: gross {gross} ({100*gross/N:.5f}%), B={pairs} C={sum(c)} shared={N-pairs}, cancel {200*pairs/gross:.2f}%, touched types={sum(a>0 for a in lift)}, L1={sum(lift)}, T={N} S={sum(s)}; free ties using vocabulary order, reserved pair fixed.')


def repaired_case():
    x=json.loads(Path('failure_x.json').read_text());v,ll,e,d,l,h,ext=vfit(x)
    # Compare with an independent log-domain computation with D36's own grid and emission at the final parameters.
    env={'torch':torch,'math':math,'F64':torch.float64}
    pub=(ORIG/'analyze.py').read_text().splitlines();exec('\n'.join(pub[693:720]),env)
    val=lambda a:torch.tensor([a],dtype=torch.float64)
    logp=(sum(env['emission'](x[8:],val(e),val(d),l,h,'both'))[0]*env['WG']).log()
    a=logp[0]
    for step in logp[1:]:a=step+a.flip(0).logcumsumexp(0).flip(0)
    check=float(torch.logsumexp(a,0));print('Repaired extreme case 侯 T 65 S 5: original fit_safe ll nan; extended retries',int(ext),'V',v,'ll',ll,'log-space check',check,'abs error',abs(ll-check))
    assert ext>0 and abs(ll-check)<1e-6

def sample(gens,obs,gap):
    with open('observed.json','w') as f:json.dump({'obs':obs,'gap':gap},f)
    with open('worlds.tsv','w',buffering=1) as f:
        print('family\tsplit\tbin\trep\tarm\tG\tr\tV\tQ\tB\tC\tT\tHan\ttypes\tunion_hash\tT_hash\torder_counts_hash\textended',file=f)
        def record(w,arm):
            x=w.x(); res=vfit(x); v=res[0]; q=tail(x)
            u=[a+b for a,b in zip(w.b,w.c)]
            hx=lambda a:hashlib.sha256(str(a).encode('ascii')).hexdigest()
            print(key,split,w.bin,rep,arm,w.g,w.r,v,q,w.nb,w.nc,sum(w.t),len(x),sum(a>0 for a in u),hx(u),hx(w.t),hx(x),int(res[-1]),sep='\t',file=f)
        for k,(key,gen) in enumerate(gens.items()):
            for j,(split,limit) in enumerate([('fit',96),('test',80)]):
                if key=='U' and split=='fit':continue
                seed=1562700+10*k+j;gen.seed(seed); counts=Counter();draws=0
                print('Starting',key,split,'seed',seed,flush=True)
                while sum(counts.values())<len(BINS)*limit:
                    w=gen.draw();draws+=1
                    if w.bin not in BINS or counts[w.bin]>=limit:continue
                    rep=counts[w.bin]; counts[w.bin]+=1
                    record(w,'natural')
                    if split=='test' and key!='U' and rep<40:
                        lo,hi=corners(w,1563000+k*10000+w.bin*100+rep)
                        record(lo,'low');record(hi,'high')
                    if sum(counts.values())%200==0:clock(f'{key} {split} accepted {sum(counts.values())}')
                print('drawn',draws,'accepted',key,split,sorted(counts.items()));clock('block complete')
    print('worlds.tsv',sha('worlds.tsv'))
    old=rows('attempt1.tsv'); new=rows('worlds.tsv')
    assert all(all(r[k]==new[i][k] for k in r if k!='V') for i,r in enumerate(old))
    print('Prior successful prefix',len(old),'max abs V change',max(abs(float(r['V'])-float(new[i]['V'])) for i,r in enumerate(old)))
    for arm in ('natural','low','high'):
        a=[r for r in new if r['arm']==arm];print('used extended at least once',arm,sum(int(r['extended'])>0 for r in a),'of',len(a))
    print('Invariants checked: nonnegative A,B,C,T,S, L1=gross*(1-r); each low/natural/high triple has identical T, u=B+C by sign, B and C lengths, S Han support and tie coins.')

@torch.inference_mode()
def run():
    print('D156. Paired crossover of D36 vs cut1; original D36-repl is a separate follow-through. No historical direction assumed.')
    guard('PRE'); print('simulate.py',sha('simulate.py'))
    model=load(threads=1)
    gens,obs,gap=generators(model); repaired_case(); witness();sample(gens,obs,gap)
    text=poem(model,seed=20261227);Path('poem.txt').write_text(text+'\n')
    print('stock ritual seed 20261227, poem.txt',sha('poem.txt'))
    guard('POST');clock('SIMULATION COMPLETE, weights and PREREG unchanged')

if __name__=='__main__':
    with open('simulation.txt','w',buffering=1) as fh, contextlib.redirect_stdout(fh): run()
