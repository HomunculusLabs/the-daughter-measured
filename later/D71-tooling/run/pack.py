"""D71 whole-item 0/1 packing by bounded within-theme annealing (Fable fallback)."""
import sys
sys.dont_write_bytecode=True
from admit import *

def choose(vectors,themes,engines,quota,z,seed,previous=(),conflicts=(),steps=400000):
    """All decisions binary, exact stratification. Minimize hard hinge first, weighted L1 second.
    Inputs are sparse token counts, never passages, probabilities or reviewer scores.
    """
    r=random.Random(seed); k=sum(quota.values()); n=len(vectors); groups=defaultdict(list)
    for i,h in enumerate(themes): groups[h].append(i)
    for h,t in quota.items(): require(len(groups[h])>=t,f'INFEASIBLE theme {h}: {len(groups[h])}<{t}')
    # Character rows, token total, engine caps and overlap with each previous selection.
    keys=list(z); codes={c:j for j,c in enumerate(keys)}
    lo=[]; hi=[]; goal=[]; weight=[]
    for c,t in z.items():
        a,b=band(c,t); lo.append(a); hi.append(b); goal.append(t); weight.append(1/math.sqrt(t+1))
    def add(a,b):
        j=len(lo); lo.append(a); hi.append(b); goal.append(None); weight.append(1); return j
    total=add(math.ceil(N*.98),math.floor(N*1.02)); eidx={e:add(0,k//2) for e in ENGINES}
    prior=[add(0,k//5) for _ in previous]; a=[]
    for i,v in enumerate(vectors):
        row={codes[c]:num for c,num in v.items() if num}; row[total]=sum(v.values()); row[eidx[engines[i]]]=1
        for p,s in zip(prior,previous):
            if i in s: row[p]=1
        a.append(row)
    graph=defaultdict(set)
    for i,j,*_ in conflicts: graph[i].add(j); graph[j].add(i)
    # Costs exactly zero on the feasible region except for small L1 tie-breaker.
    def cost(j,x):
        d=max(0,lo[j]-x,x-hi[j]); y=goal[j]
        return (1+d*weight[j]+.1*(d*weight[j])**2 if d else 0.)+(.00001*abs(x-y)*weight[j] if y is not None else 0.)
    def stale(j): return not lo[j]<=counts[j]<=hi[j]
    picked=[]; left={}; counts=[0]*len(lo); locations={}
    for h,t in quota.items():
        g=groups[h]; r.shuffle(g); g.sort(key=lambda i:sum(i in old for old in previous)); picked.extend(g[:t]); left[h]=g[t:]
        for j,i in enumerate(left[h]): locations[i]=j
    active=set(picked); pos={v:i for i,v in enumerate(picked)}
    for i in picked:
        for j,num in a[i].items(): counts[j]+=num
    contrib=[cost(j,x) for j,x in enumerate(counts)]
    value=sum(contrib)+2*sum(len(graph[i]&active) for i in graph if i in active)
    best=value; saved=picked[:]; bad={j for j in range(len(lo)) if stale(j)}
    possible=defaultdict(list)
    for i,row in enumerate(a):
        for j in row: possible[j].append(i)
    def biased(want):
        for _ in range(14):
            j=r.choice(sorted(bad))
            if (counts[j]<lo[j])!=want or not possible[j]: continue
            i=r.choice(possible[j]); h=themes[i]
            if left[h] and (i in active)!=want: return i
        return None
    for step in range(steps):
        if best<.95 and not bad: break
        i=b=None
        if bad and r.random()<.8:
            if r.random()<.60: b=biased(True)
            else: i=biased(False)
        if i is None and b is None: i=r.choice(picked)
        h=themes[i if i is not None else b]
        if not left[h]: continue
        if i is None:
            i=r.choice(groups[h]);
            if i not in active: continue
        if b is None: b=r.choice(left[h])
        # Prefer disjoint solutions. Only use the registered overlap allowance if
        # a quarter of this fixed search budget hasn't found one without reuse.
        if previous and 4*step<steps and any(b in old for old in previous): continue
        delta=dict(a[b]); change=0.
        for j,num in a[i].items(): delta[j]=delta.get(j,0)-num
        for j,d in delta.items():
            if d: change+=cost(j,counts[j]+d)-contrib[j]
        if graph:
            change+=4*(len(graph.get(b,set())&active)-int(i in graph.get(b,set()))-len(graph.get(i,set())&active))
        heat=.28*(.003**(step/steps))
        if change>0 and r.random()>=math.exp(-change/heat): continue
        value+=change
        for j,d in delta.items():
            counts[j]+=d; contrib[j]=cost(j,counts[j])
            if stale(j): bad.add(j)
            else: bad.discard(j)
        x=pos.pop(i); picked[x]=b; pos[b]=x
        x=locations.pop(b); left[h][x]=i; locations[i]=x
        active.remove(i); active.add(b)
        if value<best: best=value; saved=picked[:]
    require(len(set(saved))==k and Counter(themes[i] for i in saved)==Counter(quota),'packing invariant')
    # Recount independent of incremental scoring and always return actual, not cached, violations.
    count=Counter()
    for i in saved: count.update(vectors[i])
    faults=census(count,z)
    if not engine_mix([engines[i] for i in saved]): faults['engine']='cap/roster'
    if any(len(set(saved)&prior)*5>k for prior in previous): faults['overlap']='prior dream'
    if any(graph.get(i,set())&set(saved) for i in saved if i in graph): faults['similarity']='trigram'
    return saved,count,faults

def repair_cards(arm,round_no,ledger,pool_hash):
    """600 commissions, no fragments of admitted text or required words."""
    require(arm in ('S','T') and round_no in (1,2),'max 2 repairs'); z=target(arm); r=random.Random(SEED+round_no)
    short=[]; avoid=[]
    for c,t in z.items():
        a,b=band(c,t); delta=ledger[c]
        if delta<a: short.append((c,a-delta))
        if delta>b: avoid.append((c,delta-b))
    avoid=[show(c) for c,d in sorted(avoid,key=lambda q:-q[1])[:12]]
    table_rows=tsv(ROOT/'census_targets.tsv'); tags={q['sign']:set(q['tags'].split(',')) for q in table_rows}
    source=[]
    for i in range(1,61): source.extend(lines(ROOT/('twin' if arm=='T' else '')/'complement'/f'batch-{i:02}.jsonl'))
    affinity={x['theme']:set(x['tag_rows'].split(',')) for x in tsv(ROOT/'themes.tsv')}
    hash0=fingerprint(dict(ledger)); out=[]
    for j in range(600):
        opts=[]; focus=None
        if short:
            focus=r.choices([c for c,d in short],weights=[d/math.sqrt(z[c]+1) for c,d in short])[0]
            if han(focus): opts=[focus]
        subset=r.sample(source,32)
        c=dict(max(subset,key=lambda v:len(affinity[v['theme']]&tags[focus]) if opts else r.random()))
        if opts:
            partners=[q for q,d in short if q!=focus and han(q) and tags[q]&tags[focus]]
            if partners: opts.append(r.choice(partners))
        elif focus=='＊': c['oov_hint']=min(c['length']*15//100,c['oov_hint']+1)
        elif focus and focus in SIGNS:
            c['marks']={**c['marks'],show(focus):c['marks'].get(show(focus),0)+1}
        c.update(id=f'{arm}X{round_no}{j//60+1:02}-{j%60+1:02}',seed=SEED*100000+30000+round_no*1000+j,opportunities=opts,soft_avoid=avoid,round=round_no,pool_sha256=pool_hash,ledger_sha256=hash0)
        out.append(c)
    return out

def write_repair(where,arm,round_no,counts,pool_hash):
    cards=repair_cards(arm,round_no,counts,pool_hash); where.mkdir()
    save(where/'commission.json',dict(label=LABEL,round=round_no,arm=arm,counts=dict(counts),pool_sha256=pool_hash,protocol_sha256=PSHA))
    for j in range(10): dump(where/f'batch-{j+1:02}.jsonl',cards[60*j:60*j+60])

def verify_repairs(dirs,arm):
    for j,d in enumerate(dirs or [],1):
        p=Path(d); x=obj(p/'commission.json'); require(x['round']==j and x['arm']==arm and x['protocol_sha256']==PSHA,'repair history')
        want=repair_cards(arm,j,Counter(x['counts']),x['pool_sha256']); got=[]
        for i in range(1,11): got.extend(lines(p/f'batch-{i:02}.jsonl'))
        require(got==want,'altered repair prompts')

def run(poolfile,out,freeze,repairs=None):
    ph,pool=load_pool(poolfile,freeze,repairs); arm=ph['arm']; verify_repairs(repairs,arm)
    out.mkdir(exist_ok=False); quota=schedule(arm); z=target(arm); poolsha=sha(poolfile)
    es=[x['writer']['engines'][0] for x in pool]; ts=[x['card']['theme'] for x in pool]; ss=[x['row']['text'] for x in pool]; enc=[tokens(s,z) for s in ss]
    conflicts=overlaps(list(map(han,ss))); vectors=list(map(Counter,enc)); prior=[]
    print('pool',len(pool),'conflicts',len(conflicts),'round',ph['round'])
    for k,name in enumerate(('T',) if arm=='T' else ARMS[1:]):
        seed=SEED+100*k+ph['round']; idx,counts,fails=choose(vectors,ts,es,quota,z,seed,prior,conflicts)
        table(out/(name+'-ledger.tsv'),[dict(sign=show(c),target=t,got=counts[c],delta=t-counts[c],low=band(c,t)[0],high=band(c,t)[1]) for c,t in z.items()])
        print(name,'census + mix + conflicts',norm(fails))
        if fails:
            if '＊' in fails: print('STOP unknown-rate failure: D69 strict-zero restart under new freeze; no substitution'); return 3
            if ph['round']<2: write_repair(out/'recommission',arm,ph['round']+1,counts,poolsha)
            print('UNKNOWN: no feasible selection found within budget. No release.'); return 2
        prior.append(set(idx)); random.Random(seed+913).shuffle(idx)
        rows=[dict(id=pool[i]['row']['id'],text=enc[i]) for i in idx]
        h=header(name,[es[i] for i in idx],freeze,'selection'); h.update(pool_sha256=poolsha,round=ph['round'],payload_sha256=digest(''.join(x['text'] for x in rows).encode()),rows_sha256=fingerprint(rows),seed=seed)
        dump(out/(name+'.jsonl'),[h]+rows)
    print('FEASIBLE for packing constraints only; NOT validated.'); return 0
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('pool'); parser.add_argument('out',type=Path); parser.add_argument('--repairs',nargs='*'); args=parser.parse_args()
    sys.exit(run(args.pool,args.out,check_manifest(),args.repairs))
