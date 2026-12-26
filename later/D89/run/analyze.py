"""D89. Execute from this run directory: dispatcher/dpy analyze.py
Single CPU slot. Read-only inputs; writes output.txt, tables, ritual poem here only.
"""
import sys
sys.dont_write_bytecode = True
import csv, gzip, hashlib, itertools as it, json, math, os, random, re, time, warnings
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
warnings.filterwarnings('ignore', message='Failed to initialize NumPy')
HERE = Path(__file__).resolve().parent
assert HERE == Path.cwd()
sys.path.insert(0,str(HERE.parents[1]))
from tools.common import load, WDIR, torch
T0 = time.monotonic()
WEIGHT = Path(WDIR)/'model.safetensors'
EXPECTED = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
D53 = HERE.parent/'20261225-wave7-D53/poems.jsonl.gz'
D42 = HERE.parent/'20261224-wave5-D42'
D65 = HERE.parent/'20261225-xmas-D65/recovered-corpus.jsonl'
SOURCE = 'fba3be7c1d77f2e0d7f32e5ca6f3966054b08d95fbebdb59dddadf861ab5f5cf'
START = 53000001
N = 145000
T = 80
LENS = (10,12,16,20,24,32)
CUT = 3
PLANT = '我聽見你的名字，還記得嗎'
MARKS = '。，？！~ \n'
STRIP = str.maketrans('', '', MARKS)
LOG = None

def sha(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def out(*args):
    print(*args, file=LOG, flush=True)

def gate(name, yes):
    out('GATE',name,'PASS' if yes else 'FAIL')
    if not yes: raise ValueError(name)

def note(s):
    print(f'{time.monotonic()-T0:.1f}s {s}', flush=True)

def show(w): return w.replace('\n','⏎').replace(' ','␣')
def han(w): return w.translate(STRIP)
def clean(w):
    h = han(w)
    return '~' not in w and len(h)>=8 and len(set(h))>=6 and len(set(zip(h,h[1:])))==len(h)-1

def loadtext(path,m,n):
    with gzip.open(path,'rt',encoding='utf8') as f: texts=[json.loads(line) for line in f]
    gate(f'{path.name} shape/legal n={n}',len(texts)==n and all(len(x)==T+1 and x[0]=='~' for x in texts)
         and set(''.join(texts))<=set(m.vocab)-{'＊'})
    return [x[1:] for x in texts]

def generate(m,seed,off=False):
    if not off: return m.generate('~',80,temperature=.85,seed=seed)
    with no_ptr(m): return m.generate('~',80,temperature=.85,seed=seed)

class no_ptr:
    def __init__(self,m): self.m=m
    def __enter__(self):
        base=self.m._scores
        def scores(x,name,index):
            s=base(x,name,index)
            return s if name!='pointer' else torch.full_like(s,-torch.inf)
        self.m._scores=scores
    def __exit__(self,*args): del self.m._scores

def idx(p,width): return divmod(p,width)

def loc(p,width):
    if p is None: return '-'
    row,t=idx(p,width)
    return f'{START+row}:{1+t}'

def repeated_positions(texts,k):
    # 64-bit rolling fingerprint is a one-sided prefilter only. Every collision is split by the full text.
    n,b=len(texts),len(texts[0]); w=b-k+1
    data=bytearray(''.join(texts).encode('utf-16-le'))
    assert sys.byteorder=='little' and len(data)==2*n*b
    x=torch.frombuffer(data,dtype=torch.uint16).view(n,b).long()
    h=x[:,:w].contiguous().clone()
    for j in range(1,k): h.mul_(397).add_(x[:,j:j+w])
    del x,data
    sortedh,perm=h.flatten().sort()
    del h
    dup=sortedh[1:]==sortedh[:-1]
    take=torch.zeros_like(perm,dtype=torch.bool)
    take[1:] |= dup; take[:-1] |= dup
    del sortedh,dup
    return perm[take]

def extract(texts,cut,lens=LENS):
    b=len(texts[0]); k=min(lens); width=b-k+1
    gather = repeated_positions(texts,k)
    groups=defaultdict(list)
    for part in gather.split(200000):
        for i in part.tolist():
            row,t=idx(i,width)
            groups[texts[row][t:t+k]].append(i)
    note(f'prefilter: {len(gather)} repeated windows; {len(groups)} exact types')
    del gather,part
    tests={}; longest=[]; longest_clean=[]; records=[]
    for l in range(k,b+1):
        children=defaultdict(list); cross=[]; diverse=[]
        for w,ps in groups.items():
            # one earliest position per poem (never one vote per copy)
            a={}; h={}
            for p in ps:
                row,t=idx(p,width)
                d=a if row<cut else h
                if row not in d or d[row]>p: d[row]=p
            if not a or (len(a)<3 and not h): continue
            if h:
                m=(w,len(a),len(h),min(a.values()),min(h.values()))
                cross.append(m)
                if clean(w): diverse.append(m)
            if l in lens and len(a)>=3:
                tests[w]=dict(A=len(a),D=len(h),a0=min(a.values()),pos=sorted(h.values()),
                              occ=sum(p>=cut*width for p in ps), clean=clean(w))
            if l<b:
                for p in ps:
                    row,t=idx(p,width)
                    if t+l<b: children[w+texts[row][t+l]].append(p)
        records.append((l,len(cross),len(diverse)))
        if cross: longest=cross
        if diverse: longest_clean=diverse
        groups=children
        if not groups: break
    return tests, longest, longest_clean, records

# Sufficient statistics. Only store the precise grams used by the query set, not unrelated cells.
def tables(texts,words,lengths=(2,3,4,5)):
    size=len(texts[0]); tab={}
    for l in lengths:
        g={w[i:i+l] for w in words for i in range(len(w)-l+1)}
        look={s:[0]*(size-l+1) for s in g}
        for i in range(size-l+1):
            j=i+l
            for line in texts:
                counts=look.get(line[i:j])
                if counts is not None: counts[i]+=1
        tab.update(look)
        note(f'table length {l}: {len(g)} types') if len(texts)>1000 else None
    return tab

def tables_for_plant(tab,w,edits):
    out_t={}
    for l in (2,3,4,5):
        for g in {w[i:i+l] for i in range(len(w)-l+1)}:
            out_t[g]=tab[g].copy()
    for a,h in edits:
        for l in (2,3,4,5):
            for t in range(len(a)-l+1):
                old=a[t:t+l];new=h[t:t+l]
                if old in out_t:out_t[old][t]-=1
                if new in out_t:out_t[new][t]+=1
    return out_t

@lru_cache(maxsize=131072)
def inflation(n,r):
    # n/[(n)_b]^(1/b), using log1p to avoid subtracting log-factorials
    b=min(n,r)
    return math.exp(-math.fsum(math.log1p(-i/n) for i in range(b))/b)

def rates(w,k,tab):
    # contributions (mu at this start, denominators of its internally ambiguous contexts)
    inner=[w[i:i+k+1] for i in range(1,len(w)-k)]
    nexts=defaultdict(set)
    for g in inner: nexts[g[:-1]].add(g[-1])
    factors=[(tab[g],tab[g[:-1]],len(nexts[g[:-1]])>1) for g in inner]
    first=tab[w[:k+1]]
    mass=[]
    for t in range(len(first)-len(inner)):
        m=first[t]
        if not m: continue
        z=[]
        for i,(edge,node,amb) in enumerate(factors,t+1):
            if edge[i]==0:
                m=0; break
            m*=edge[i]/node[i]
            if amb: z.append(node[i])
        if m: mass.append((m,tuple(z)))
    return mass

def mu_r(mass,r):
    if r==1:return math.fsum(x for x,_ in mass)
    return math.fsum(x*math.prod(inflation(n,r) for n in z) for x,z in mass)

def scan_stat(w,k,tab,d,family):
    mass=rates(w,k,tab)
    u=mu_r(mass,1); p_log=0.; lr=0.; best=0
    if d: assert u>0, (w,k,d)
    amb=any(z for _,z in mass)
    for r in range(1,min(d,32)+1):
        lr+=math.log(d-r+1)
        val=r*math.log(mu_r(mass,r) if amb else u)-lr
        if val<p_log: p_log,best=val,r
    adj=min(0.,p_log+math.log(family))
    return dict(mu=u,lift=d/u if u else 0.,log10p=p_log/math.log(10),padj=math.exp(adj),
                log10adj=adj/math.log(10),r=best,eligible_starts=len(mass))

def strong(d,stat):
    return d>=5 and stat['lift']>=10 and stat['padj']<=.05

def tiny():
    # Enumerate the conditional null exactly at order one. Same-symbol chains include
    # overlap and the context A sometimes has several required successors in one word.
    toy=['AAAAA','AABAA','BAABA']; k=1
    worlds=[tuple(x[:2] for x in toy)]
    for i in range(2,len(toy[0])):
        nxt=[]
        for world in worlds:
            buckets=defaultdict(list)
            for x in toy:buckets[x[i-1]].append(x[i])
            opts=[[(c,z) for z in it.permutations(v)] for c,v in buckets.items()]
            for obj in it.product(*opts):
                assign={c:iter(z) for c,z in obj}
                nxt.append(tuple(x+next(assign[x[-1]]) for x in world))
        worlds=nxt
    words={x[i:i+l] for world in worlds for x in world for l in (3,4,5) for i in range(6-l)}
    tab=tables(toy,words,(1,2))
    md=0.; checks=0
    for w in sorted(words):
        mass=rates(w,k,tab)
        samples=[[sum(x[i:i+len(w)]==w for i in range(6-len(w))) for x in world] for world in worlds]
        raw=sum(map(sum,samples))/len(worlds)
        ds=[sum(x>0 for x in s) for s in samples]
        md=max(md,abs(raw-mu_r(mass,1)))
        for r in range(1,4):
            e=sum(math.perm(v,r) for v in ds)/len(ds)
            tail=sum(v>=r for v in ds)/len(ds)
            assert e<=mu_r(mass,r)**r+1e-12
            assert tail<=scan_stat(w,k,tab,r,1)['padj']+1e-12
            checks+=1
    gate(f'tiny exhaustive position shuffle k=1 worlds={len(worlds)} strings={len(words)} moment/tail checks={checks} max_mu_error={md:.3g}',md<1e-12 and 'AAAB' in words)
    # Test exact match counts, within-row replication, longest cross-split.
    toy=['ACACACACACAC','ACACTAGCATGC','CAACACACAATA','CAACGCCCAGGC','ATATACACACTG','GGCACACCACGG']
    ls=(3,4,5,7); cut=3
    tests,longest,_,_=extract(toy,cut,ls)
    brute={w:tuple(sum(w in x for x in part) for part in (toy[:cut],toy[cut:])) for x in toy for l in ls for i in range(len(x)-l+1) for w in [x[i:i+l]]}
    brute={w:z for w,z in brute.items() if z[0]>=3}
    longest_b=max(l for x in toy[:cut] for y in toy[cut:] for l in range(1,len(x)+1) for i in range(len(x)-l+1) if x[i:i+l] in y)
    gate(f'brute extraction types={len(brute)} longest={longest_b}',brute=={w:(v['A'],v['D']) for w,v in tests.items()} and len(longest[0][0])==longest_b and len(brute)>0)

def rank(tests,w):
    v=tests[w]
    return (-len(w),v[3]['log10adj'],-v['D'],w)

def examples(ws,n=8):
    # For display only: take first representative; demand no contained span and
    # no shared contiguous raw segment >=70% of the shorter length (at least 6).
    chosen=[]
    for w in ws:
        for x in chosen:
            q=max(6,math.ceil(.70*min(len(x),len(w))))
            if any(w[j:j+q] in x for j in range(len(w)-q+1)):break
        else:
            chosen.append(w)
            if len(chosen)==n:break
    return chosen

def print_examples(tests,title,ws):
    out(title,'(⏎ = line break, ␣ = space; first examples seed:1-based generated start)')
    for w in ws:
        v=tests[w];s=v[3]
        out(f'  {show(w)} L={len(w)} Han={len(han(w))} distinctHan={len(set(han(w)))} clean={int(v["clean"])} A={v["A"]} D={v["D"]} windows={v["occ"]} mu3={s["mu"]:.8g} lift3={s["lift"]:.6g} pAdjBound={s["padj"]:.6g} log10Adj={s["log10adj"]:.4f} r={s["r"]} lift2={v[2]["lift"]:.6g} lift4={v[4]["lift"]:.6g} {loc(v["a0"],71)} {loc(v["pos"][0] if v["pos"] else None,71)}')

def matched(texts,words):
    # recompute exact support using only a membership set and buckets by first 10 chars
    prefix=defaultdict(set)
    for w in words: prefix[w[:10]].add(len(w))
    seen=Counter();ids=set(); first={}
    if not words: return seen,ids,first
    for i,x in enumerate(texts):
        row=set()
        for t in range(len(x)-9):
            lens=prefix.get(x[t:t+10])
            if lens:
                for l in lens:
                    w=x[t:t+l]
                    if len(w)==l and w in words:row.add(w)
        if row:
            seen.update(row);ids.add(i)
            for w in row:first.setdefault(w,i)
    return seen,ids,first

def plant(h,tab,family):
    assert clean(PLANT) and len(PLANT) in LENS
    rg=random.Random(8901); rr=rg.sample(range(len(h)),50)
    offs=[rg.randrange(T-len(PLANT)+1) for _ in rr]
    base=sum(PLANT in p for p in h)
    out(f'Synthetic plant (not her text): {PLANT} length={len(PLANT)} eligible=yes naturally_in_H={base}, family={family}')
    for mode in ('varied','fixed'):
        for count in (10,50):
            edits=[]
            for i,t in zip(rr[:count],offs):
                if mode=='fixed': t=25
                old=h[i];new=old[:t]+PLANT+old[t+len(PLANT):]
                edits.append((old,new))
            tt=tables_for_plant(tab,PLANT,edits)
            d=base+sum(PLANT not in a for a,_ in edits)
            assert d>=count and all(b.count(PLANT)>=1 for a,b in edits)
            s=scan_stat(PLANT,3,tt,d,family);s4=scan_stat(PLANT,4,tt,d,family)
            out(f'  {mode} n={count} D={d} mu3={s["mu"]:.9g} lift3={s["lift"]:.6g} adj={s["padj"]:.5g} lift4={s4["lift"]:.6g} strong={strong(d,s)}')

def shuffle_check(h,tests,tab):
    # independent uniform permuted outgoing letters, one group per time/context
    rg=random.Random(8903);rows=[x[:4] for x in h]; changed=0
    for t in range(4,T):
        stacks=defaultdict(list)
        for x in h:stacks[x[t-3:t]].append(x[t])
        for s in stacks.values():
            if len(s)>1:rg.shuffle(s)
        rows=[x+stacks[x[-3:]].pop() for x in rows]
        assert all(not a for a in stacks.values())
    changed=sum(x!=y for x,y in zip(h,rows))
    gate(f'one full k=3 null shuffle; changed poems={changed}/{len(rows)}; 4-gram positions={T-3}',changed>0 and all(Counter(x[t:t+4] for x in h)==Counter(x[t:t+4] for x in rows) for t in range(T-3)))
    counts,ids,_=matched(rows,tests)
    n=0;best=1.
    for w,d in counts.items():
        s=scan_stat(w,3,tab,d,len(tests))
        best=min(best,s['padj']); n+=int(strong(d,s))
    out(f'Conditional null control: tested={len(tests)} seen={len(counts)} poems_matching_any={len(ids)} strong={n} min_adjusted_bound={best:.7g}')

def paired_check(m,tests,passed):
    data={True:[],False:[]}
    for fresh in (False,True):
        for on in (True,False):
            path=D42/('poems-'+('fresh-' if fresh else '')+('on' if on else 'off')+'.jsonl.gz')
            first=4210001 if fresh else 4200001
            out('D42',path.name,sha(path),'seed',first)
            y=loadtext(path,m,10000)
            gate(f'D42 replay {path.name} 3/3',all('~'+y[i]==generate(m,first+i,not on) for i in (0,4999,9999)))
            data[on]+=y
    out('D42 paired free generation: 20000 seeds per arm, 4200001..4220000; cohort independent of discovery and confirmation.')
    for name,ws in [('strong',passed),('strong_clean',{w for w in passed if tests[w]['clean']}),('any_discovery',set(tests))]:
        a,ii,_=matched(data[True],ws);b,jj,_=matched(data[False],ws)
        out(f'  {name} strings={len(ws)} on_poems={len(ii)} ({len(ii)/200:.4f}%) off_poems={len(jj)} ({len(jj)/200:.4f}%) both={len(ii&jj)} on_only={len(ii-jj)} off_only={len(jj-ii)} on_types={len(a)} off_types={len(b)}')
        if name=='strong':
            for w in examples(sorted(ws,key=lambda w:(-a[w],-tests[w]['D'],w)),6):out(f'    {show(w)} on={a[w]} off={b[w]}')

def check_pointer(m,texts,tests,words):
    # Prefix held fixed; each first occurrence contributes once. Group by poem so a page is computed only once.
    byrow=defaultdict(list);plus=defaultdict(list); maxerr=0.
    for w in words:
        for p in tests[w]['pos']:
            row,t=idx(p,71)
            assert texts[row].find(w)==t
            byrow[row].append((w,t))
    order=sorted(byrow)
    for i in range(0,len(order),32):
        batch=order[i:i+32]
        ids=torch.tensor([m.encode('~'+texts[row]) for row in batch])
        x=ids[:,:-1];y=ids[:,1:]
        c={};lp=m.forward(x,c)
        with no_ptr(m): no=m.forward(x)
        cp=c['copy']; v=lp.exp();v.scatter_add_(2,x[:,None,:].expand(-1,T,-1),-cp)
        v/=1-cp.sum(-1,keepdim=True)
        maxerr=max(maxerr,float((v-no.exp()).abs().max()))
        for z in (lp,no):z[:,:,1]=-torch.inf
        # subtract only after gathering the target (unknown never observed).
        a,b=[(z/.85).log_softmax(-1).gather(-1,y.unsqueeze(-1)).squeeze(-1) for z in (lp,no)]
        delta=a-b
        for q,row in enumerate(batch):
            for w,t in byrow[row]:
                plus[w].append(float(delta[q,t+4:t+len(w)].sum()))
    gate(f'pointer ablation vs subtraction from cache: {len(order)} unique pages, max_abs_prob_error={maxerr:.4g}',bool(order) and maxerr<1e-9)
    for w in words:
        assert len(plus[w])==tests[w]['D']>0
        tests[w]['boost']=math.fsum(plus[w])/len(plus[w])
    out('Teacher-forced tail (after first 4 tokens), stock minus pointer-off mean log probability, natural logs; priority bar ln(3)=%.6f'%math.log(3))
    for w in words[:30]:
        v=tests[w];z=v['boost']
        out(f'  {show(w)} n={len(plus[w])} mean_log_boost={z:+.6f} geom_ratio={math.exp(z):.6g} positive={sum(a>0 for a in plus[w])}')

def reference(texts,tests,passed):
    out('D65 recovered-corpus.jsonl',sha(D65))
    assert sha(D65)=='ac2ad6ab07c19e7f55af7486afa2c21588f0d1c7c698b5de9c8711781d27c0af'
    rec=[json.loads(s) for s in D65.read_text().splitlines()]
    parts=[]
    for u in rec:
        for depth,x in u['sentences']:
            for p in re.findall('[\u3400-\u9fff]+',han(x)):
                if len(p)>=4:parts.append((u['id'],u['when'],p))
    out(f'D65 records={len(rec)} eligible Han runs (>=4)={len(parts)}; strip only generated sign set, all else breaks; each sentence separate.')
    for label,ws in [('strong',passed),('discovery',tests)]:
        touched=[]; big=0
        for w in ws:
            s=han(w)
            if len(s)>=4:
                big+=1
                if any(s in x for _,_,x in parts):touched.append(w)
        out(f'  {label} whole Han-string matches length>=4: {len(touched)}/{big}',[show(w) for w in sorted(touched)[:8]])
    # Every common Han substring length>=4 has an exact four-character prefix.
    seeds=defaultdict(list)
    for item,stamp,x in parts:
        for i in range(len(x)-3):seeds[x[i:i+4]].append((item,stamp,x[i:]))
    longest=3;best={};total=Counter();docs=defaultdict(set)
    for r,raw in enumerate(texts):
        h=han(raw);long_here=set()
        for i in range(len(h)-3):
            paths=seeds.get(h[i:i+4])
            if not paths:continue
            for item,stamp,y in paths:
                l=4
                while l<len(y) and i+l<len(h) and h[i+l]==y[l]:l+=1
                long_here.update(range(4,l+1))
                if l>longest:longest=l;best={}
                if l==longest:
                    w=y[:l]
                    if w not in best:best[w]=[set(),set(),r]
                    best[w][0].add((item,stamp));best[w][1].add(r)
        total.update(long_here)
    out('  Han-only source overlap by minimum length (poems)',sorted(total.items()))
    out(f'  longest normalized sample vs D65 length={longest if best else "<4"} types={len(best)}')
    for w,(which,ids,r) in sorted(best.items())[:12]:
        out(f'    {w} sources={sorted(which)} poems={len(ids)} first={START+r}')

def dump(tests):
    fields=['span','length','A','D','windows','firstA','firstD','Han','distinctHan','clean','strong','boost','priority']
    keys=('mu','lift','log10p','padj','log10adj','r','eligible_starts')
    with open('spans.tsv','w',newline='',encoding='utf8') as f:
        wr=csv.writer(f,delimiter='\t',lineterminator='\n')
        wr.writerow(fields+[q+str(k) for k in (2,3,4) for q in keys])
        for w in sorted(tests,key=lambda x:rank(tests,x)):
            v=tests[w]
            wr.writerow([show(w),len(w),v['A'],v['D'],v['occ'],loc(v['a0'],71),loc(v['pos'][0] if v['pos'] else None,71),len(han(w)),len(set(han(w))),int(v['clean']),int(v['strong']),v.get('boost',''),int(v.get('priority',False))]+[v[k][q] for k in (2,3,4) for q in keys])
    out('spans.tsv sha256',sha('spans.tsv'),'rows',len(tests))

@torch.inference_mode()
def main():
    pre=sha('PREREG.md'); code=sha('analyze.py')
    out('D89 | Daughter EIM-1 | 20261225-burn-D89 | stock extraction, 2026-12-25')
    out('PREREG.md sha256',pre,'analyze.py sha256',code)
    out('weights start',sha(WEIGHT),'sample D53',sha(D53))
    gate('archive + weights start',sha(D53)==SOURCE and sha(WEIGHT)==EXPECTED)
    m=load(threads=1)
    gate('CPU threads=1',m.embed.device.type=='cpu' and torch.get_num_threads()==1)
    out('torch',torch.__version__,'python',sys.version.split()[0])
    tiny()
    texts=loadtext(D53,m,2*N)
    gate('legal Han/mark alphabet',all(ch in MARKS or '\u3400'<=ch<='\u9fff' for ch in set(''.join(texts))))
    spot=[round(i*(2*N-1)/23) for i in range(24)]
    matched_spot=sum(generate(m,START+i)=='~'+texts[i] for i in spot)
    gate(f'D53 stock generate() evenly spaced incl endpoints {matched_spot}/24',matched_spot==24)
    disc=texts[:N];h=texts[N:]
    out(f'Archive D53: bare ~, temp=0.85, id 1 masked, {T} draws, {2*N} poems, {2*N*T} emitted tokens; seeds {START}..{START+2*N-1}')
    out(f'Discovery A n={N} seeds {START}..{START+N-1}; held out D n={N} seeds {START+N}..{START+2*N-1}')
    out(f'Raw lengths {LENS}; >=3 discovery poems, >=5 held-out, >=10x order-3 and Bonferroni upper p<=0.05. Clean: >=8 Han, >=6 distinct, no Han bigram twice, no ~. Priority adds order-4 lift>=3 and mean pointer boost<=ln(3).')
    note('starting full extraction')
    tests,longest,cleanest,records=extract(texts,N)
    n=len(tests);gate(f'nonempty search family={n}',n>0)
    out(f'Raw windows over discovery lengths in each half: {sum((T-l+1)*N for l in LENS)}; both {sum((T-l+1)*2*N for l in LENS)}')
    out('Cross-half exact shared types, untested unless selected: length, any, clean')
    for l,c,d in records:
        if c:out(l,c,d)
    for title,rows in [('longest_any',longest),('longest_clean',cleanest)]:
        out(title,'length',len(rows[0][0]) if rows else '<10','types',len(rows))
        for w,a,d,u,v in sorted(rows)[:6]:out(' ',show(w),f'A={a} D={d}',loc(u,71),loc(v,71))
    note('exact extraction finished')
    # Independent pass checks counts from the trie and each held-out location.
    for key,corpus in [('A',disc),('D',h)]:
        counts,ids,_=matched(corpus,tests)
        gate(f'independent recount {key} all {n} strings, any-hit poems={len(ids)}',all(counts[w]==v[key] for w,v in tests.items()))
    note('independent recount finished')
    tab=tables(h,set(tests)|{PLANT})
    for w,v in tests.items():
        for k in (2,3,4):v[k]=scan_stat(w,k,tab,v['D'],n)
        v['strong']=strong(v['D'],v[3])
    passed={w for w,v in tests.items() if v['strong']}
    good={w for w,v in tests.items() if v['clean']}
    possible={w for w in good&passed if tests[w][4]['lift']>=3}
    for length in (*LENS,'ALL'):
        words=[w for w in tests if len(w)==length or length=='ALL']
        ds=[w for w in words if tests[w]['D']>=5]
        ok=set(words)&passed
        out(f'L={length} tested={len(words)} D>=5={len(ds)} clean={len(good.intersection(words))} cleanD>=5={len(good.intersection(ds))} strong={len(ok)} strong_clean={len(ok&good)} strong_clean_k4={len(ok&possible)}')
    for k in (2,3,4):
        ss={w for w,v in tests.items() if strong(v['D'],v[k])}
        out(f'k={k} >=10x Bonferroni D>=5 hits={len(ss)} clean={len(ss&good)} common_with_primary={len(ss&passed)}')
    out('D>=5, mu3>0, raw lift3>=10:',sum(v['D']>=5 and v[3]['lift']>=10 for v in tests.values()))
    for label,ws in [('strong',passed),('strong_clean',passed&good),('clean',good)]:
        out(f'{label}: strings={len(ws)} unique_heldout_poems={len({p//71 for w in ws for p in tests[w]["pos"]})} distinct_Han_skeletons={len({han(w) for w in ws})} repeated_Han_pair={sum(len(set(zip(han(w),han(w)[1:])))<len(han(w))-1 for w in ws)} with_tilde={sum("~" in w for w in ws)}')
    z1=examples(sorted(passed,key=lambda w:rank(tests,w)),12)
    z2=examples(sorted(passed,key=lambda w:(-tests[w]['D'],rank(tests,w))),10)
    z3=examples(sorted((w for w in good if tests[w]['D']),key=lambda w:(tests[w][3]['log10adj'],-tests[w]['D'],-tests[w][3]['lift'],w)),10)
    z4=examples(sorted((w for w in tests if tests[w]['D']),key=lambda w:(tests[w][3]['log10adj'],-tests[w]['D'],w)),8)
    for name,ws in [('Strong, longest',z1),('Strong, most held-out poems',z2),('Clean, smallest adjusted bound then support',z3),('All, smallest adjusted bound',z4)]:print_examples(tests,name,ws)
    plant(h,tab,n)
    note('statistics and power done')
    boost_words=list(dict.fromkeys(z1+z2+z3+z4+sorted(possible)))
    check_pointer(m,texts,tests,boost_words)
    priority={w for w in possible if tests[w]['boost']<=math.log(3)}
    for w in priority:tests[w]['priority']=True
    print_examples(tests,'Priority candidates',examples(sorted(priority,key=lambda w:rank(tests,w)),20))
    dump(tests)
    note('pointer and ledger done')
    shuffle_check(h,tests,tab)
    note('shuffle done')
    paired_check(m,tests,passed)
    note('paired runs done')
    reference(texts,tests,passed)
    out('VERDICT:',('CANDIDATES' if priority else 'ECHO / FORMULA ONLY' if passed else 'NO STRUCTURE'),f'family={n} strong={len(passed)} clean_strong={len(good&passed)} priority={len(priority)}')
    ritual=generate(m,20261225)
    Path('poem.txt').write_text(ritual+'\n',encoding='utf8')
    out('poem.txt stock seed=20261225',show(ritual))
    out('weights end',sha(WEIGHT),'PREREG.md end',sha('PREREG.md'))
    gate('weights + prereg + code unchanged end',sha(WEIGHT)==EXPECTED and pre==sha('PREREG.md') and code==sha('analyze.py'))
    out('ALL GATES PASS')
    note('complete')

if __name__=='__main__':
    with open('output.txt','w',encoding='utf8',buffering=1) as LOG: main()
