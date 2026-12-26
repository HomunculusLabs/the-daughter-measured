"""Independent D64 counts, resampling, controls, decision checks. Run with dpy after replay.py."""
import sys
sys.dont_write_bytecode=True
import json,re,math,statistics as stats,time,traceback
from pathlib import Path
from collections import Counter,defaultdict
from fractions import Fraction as Q
from itertools import pairwise
from contextlib import redirect_stdout
from functools import lru_cache
from generate_stock import WDIR, here, digest, load, torch, prompts, cases, intact
import receipts as ar

weights=Path(WDIR)/'model.safetensors'
file_sha='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
pre=prompts(ar.source.name)
S=ar.s

def sound(m):
    # Forward-encode the previously recovered D15 table instead of relying on either inversion.
    data={}
    for line in (here.parent/'20261224-wave2-D15'/'sheet.tsv').read_text().splitlines()[1:]:
        char,_,_,fields=line.split('\t'); char={'⏎':'\n','␣':' '}.get(char,char)
        data[char]={int(k):float(v) for k,v in (pair.split(':') for pair in fields.split())}
    assert set(data)==set(m.vocab)
    china=[c for c in m.vocab if data[c].get(127)!=1]
    assert set(data)-set(china)==set('~＊。， \n！？') and len(china)==376
    raw=torch.tensor([[data[c].get(i,0.) for i in range(96,128)] for c in m.vocab],dtype=torch.float64)
    zeroed=raw-raw[m.encode(''.join(china)+'~')].mean(0)
    fixed=torch.nn.functional.normalize(zeroed,dim=1)/2
    err=(fixed-fixed.mean(0)-m.W['descriptors'][96:].T).abs().max().item()
    assert err<1e-6
    labels={}
    for char in china:
        full=[i for i in range(96,115) if data[char].get(i)==1.0]
        assert len(full)<=1
        labels[char]=full[0] if full else -1
    assert {c for c in china if labels[c]==-1}==set('兒而耳二')
    assert all(labels[c]==100 for c in '時絲詩')
    print('D15 sound values re-encoded against raw weights, max abs error',f'{err:.2e}', '372 primary (96-114), 4 er grouped separately, 8 signs. 時 絲 詩 row 100 weight 1.00.')
    return labels

def clauses(text):
    # Return one list per stanza; all but last stanza have an implicit closing '~'.
    assert text.startswith('~')
    stanzas=text[1:].split('~'); result=[]
    for h,z in enumerate(stanzas):
        chunks=re.split('[。，\n]',z)
        if h==len(stanzas)-1: chunks.pop() # incomplete trailer (possibly empty)
        result.append([f[-1] for part in chunks if (f:=''.join(c for c in part if c in row))])
    return result

def records(prime,generated):
    prior=clauses(prime)[0]
    pairs=[]; ends=[]
    # The last supplied end connects to generated stanza 0, never across '~'.
    for h,cl in enumerate(clauses('~'+generated)):
        left=prior[-1:] if not h else []
        pairs.extend((a,c,h) for a,c in pairwise(left+cl) if a!=c)
        ends.extend((c,h) for c in cl)
    return pairs,ends

def test_design(m):
    assert pre==prompts(ar.prior.name)==[(pid,r,a,b) for pid,r,style,a,b in ar.fetch_array(ar.source,'PRIME_PAIRS')]
    grp=Counter(t for _,t,_,_ in pre)
    assert len(grp)==8 and set(grp.values())=={3}
    for name,t,r,c in pre:
        assert len(r)==len(c)<=37 and Counter(r)==Counter(c) and 1 not in m.encode(r+c)
        marks=lambda text: [(i,d) for i,d in enumerate(text) if d in '~。，\n']
        assert marks(r)==marks(c) and r[0]=='~' and r[-1] in '。，\n'
        assert [[row[x] for x in e] for e in clauses(r)]==[[t]*4]
        cr={row[x] for x in clauses(c)[0]}; assert len(cr)==4 and t not in cr
    cx=intact(pre); assert all(len({row[c] for c in clauses(z)[0]})==4 for z in cx.values())
    print('Primes: 24 pairs across 8 families, 4 ends each; static constraints checked vs both preregs and both programs. Intact control: 23 four-character-clause primes; all 92 clauses conserved in aggregate; not within each pair.')
    # Test exact repeats, delimiters, signs, er class, empty lines, trailing cut and bridge.
    assert records('~時。','時。絲，\n~詩？。絲~春時')==([('時','絲',0),('詩','絲',1)],[('時',0),('絲',0),('詩',1),('絲',1)])
    assert records('~時。','~絲！~詩')==([],[('絲',1)])
    assert row['兒']==row['而'] and row['兒']!=row['時']
    print('Parser controls: PASS (repeats, empty lines, final cut, prompt boundary and stanza reset).')

@lru_cache(None)
def draws(n,seed):
    gen=torch.Generator().manual_seed(seed)
    sel=torch.randint(n,(2000,n),generator=gen)
    return torch.zeros(2000,n,dtype=torch.float64).scatter_add_(1,sel,torch.ones_like(sel,dtype=torch.float64))

def paired(table,seed=20261225):
    # Weighted cluster sums and independent stdlib interpolation rather than torch.quantile.
    W=draws(len(table),seed)
    a,b,c,d=(W@torch.tensor(table,dtype=torch.float64)).T
    assert b.min()>0 and d.min()>0
    rates=(a/b-c/d)*100
    bands=stats.quantiles(rates.tolist(),n=40,method='inclusive')
    nr,dr,nc,dc=map(sum,zip(*table))
    r=100*Q(nr,dr); c=100*Q(nc,dc)
    return (nr,dr,nc,dc),r,c,r-c,bands[0],bands[-1],stats.stdev(rates.tolist())

def shuffle(events,metric,obs):
    # Count integer hits after the same registered permutations; repeated pairs receive multiplicity.
    count=Counter(events)
    left=torch.tensor([idx[x] for x,y in count]); right=torch.tensor([idx[y] if metric=='T1' else y for x,y in count]); weights=torch.tensor(list(count.values()))
    comparator=perms[:,right] if metric=='T1' else right[None,:]
    null=((perms[:,left]==comparator)*weights).sum(dim=1)
    ge=int((null>=obs).sum())
    return Q(1+ge,1+len(null)),ge

def fpp(n): return f'{float(n):+.2f}'
def pct(n): return f'{float(n):.2f}%'

def measure(group,metric,zone='all',line=None,shuf=False):
    # T1: distinct-neighbour rate. T2: hits/all endings. Novel filters numerator only.
    vis=defaultdict(Counter); bydraw=defaultdict(Counter); shuffle_events=[]; er=Counter()
    for i,j,arm,prime,continuation,target in records_by_group[group]:
        pairs,ends=records(prime,continuation)
        take=lambda h: zone=='all' or (h==0 if zone=='primed' else h>0)
        if metric=='T1':
            events=[(a,b) for a,b,h in pairs if take(h)]
            hits=sum(row[a]==row[b] for a,b in events)
            er[arm]+=sum(row[a]==row[b]==-1 for a,b in events)
        else:
            events=[(c,target) for c,h in ends if take(h)]
            hits=sum(row[c]==t and (metric!='novel' or c not in prime) for c,t in events)
        for container in (vis[i],bydraw[j]):
            container[arm+'num']+=hits; container[arm+'den']+=len(events)
        if arm=='R': shuffle_events.extend(events)
    def grid(v): return [[v[k][a] for a in ('Rnum','Rden','Cnum','Cden')] for k in sorted(v)]
    nn,r,c,d,lo,hi,se=paired(grid(vis),20261248 if group=='E2' else 20261225)
    nr,dr,nc,dc=nn
    p,ge=shuffle(shuffle_events,metric,nr) if shuf else (None,None)
    fraction_r=f'{nr}/{dr} = {pct(r)}'; fraction_c=f'{nc}/{dc} = {pct(c)}'; ci=f'{fpp(d)} pp [95% {fpp(lo)} pp, {fpp(hi)} pp]'
    desc=f'{group} {metric} {zone} | R {fraction_r} | C {fraction_c} | gap {ci}'
    if shuf: desc+=f' | R p={float(p):.4f} (>= {ge}/2000 plus-one)'
    if metric=='T1': desc+=f' | er hits R,C={er["R"]},{er["C"]}'
    if line:
        assert fraction_r in re.sub('/ +','/',S[line]) and fraction_c in re.sub('/ +','/',S[line+1]),(line,desc)
        assert ci in S[line+2],(line,desc,S[line+2])
        if shuf: assert f'p={float(p):.4f}' in S[line],(line,desc)
        desc+=f' | D64 output {line}-{line+2} MATCH'
    print(desc)
    if group=='anchor' and metric=='T1' and zone=='all':
        alt=paired(grid(bydraw));print('Verifier diagnostic only: resample the 10 shared seeds, keeping prompts fixed (not registered inference):',f'95% [{alt[4]:+.2f}, {alt[5]:+.2f}] pp; prompt and seed bootstraps answer different questions.')
    return r,c,d,lo,hi,p,se

def checks(m):
    global row,idx,perms,records_by_group
    row=sound(m); test_design(m)
    idx={c:i for i,c in enumerate(row)}
    rng=torch.Generator().manual_seed(20261226)
    perm_indices=torch.stack([torch.randperm(len(idx),generator=rng) for _ in range(2000)])
    perms=torch.tensor(list(row.values()))[perm_indices]
    jobs=list(cases(pre)); outputs=[json.loads(x) for x in (here/'replay.jsonl').read_text().splitlines()]
    assert len(outputs)==len(jobs)==1910 and Counter(tuple(j[:-1]) for j in outputs)==Counter(jobs)
    assert digest(here/'replay.jsonl') in (here/'replay.log').read_text()
    stock=[json.loads(x) for x in (here/'stock.jsonl').read_text().splitlines()]
    verbatim={(p,seed):txt for group,i,j,arm,seed,p,t,txt in outputs}
    assert all(verbatim[p,seed]==txt for group,i,j,arm,seed,p,t,txt in stock)
    examples=re.findall(r'\[\d{3}-[a-c] [RC] seed 4801\] PROMPT: (.*)\n  CONT: (.*)',ar.orig)
    unvis=lambda s: s.replace('⏎','\n').replace('␣',' ')
    assert len(examples)==8 and all(verbatim[unvis(p),4801]==unvis(txt) for p,txt in examples)
    print('Replay independently matched all',len(stock),'stored stock outputs, plus',len(examples),'published D48 examples.')
    for x in stock: assert len(x[-1])==80
    records_by_group=defaultdict(list); seeds=defaultdict(Counter); u=[]; ut=[]
    for group,i,j,arm,seed,prime,t,cont in outputs:
        assert len(cont)==80 and 1 not in m.encode(prime+cont)
        seeds[group][seed]+=1
        if group=='U':
            pairs,ends=records(prime,cont); u.extend((a,b) for a,b,_ in pairs); ut.extend(c for c,_ in ends); continue
        if group=='E1' and arm=='R' and i>0:
            records_by_group['E2'].append((i,j,arm,prime,cont,t))
        records_by_group[group].append((i,j,'C' if arm=='Cx' else arm,prime,cont,t))
    print('Distinct generation seeds by condition:',{g:len(z) for g,z in seeds.items()})
    assert set(seeds['anchor'])==set(range(4801,4811)) and set(seeds['anchor'].values())=={48}
    for g,z in [('E1',480000),('fresh',640000)]:
        assert seeds[g]==Counter({z+100*i+j:2 for i in range(24) for j in range(10)})
    assert set(seeds['E2'])<set(seeds['E1']) and not set(seeds['fresh']).intersection(set(seeds['anchor'])|set(seeds['E1'])|set(seeds['U']))
    print('Seeds 4801..4810 reused; 480000 + 100*i + s and 640000 + 100*i + s paired within but disjoint between prompts; 10 seeds per pair. E2 reuses E1 R seeds for 23 pairs.')
    nh=sum(row[a]==row[b] for a,b in u); ub=100*Q(nh,len(u)); up=shuffle(u,'T1',nh)[0]
    targets={t for _,t,_,_ in pre}; ub2=100*Q(sum(row[c] in targets for c in ut),len(ut)*len(targets))
    print('Bare ~ U',f'{nh}/{len(u)} = {pct(ub)}',f'p={float(up):.4f}','mean target',pct(ub2))
    assert f'{nh}/{len(u)} = {pct(ub)}' in S[30] and f'p={float(up):.4f}' in S[30] and pct(ub2) in S[31]
    print('Paired percentile bootstrap, 2000 draws seed 20261225 (20261248 for 23); row permutation seed 20261226, one-sided, preserving all Chinese character class sizes.')
    scored={}
    for g,base,first,t2,novel in [('anchor',35,39,56,68),('E1',82,86,95,107),('fresh',140,144,148,156),('E2',163,167,None,None)]:
        full=measure(g,'T1','all',base,True); primed=measure(g,'T1','primed',first,True)
        post=measure(g,'T1','later',{'anchor':43,'E1':90}.get(g),True)
        if t2:
            tgt=measure(g,'T2','all',t2,True); short=measure(g,'T2','primed',{'anchor':60,'E1':99}.get(g),True)
            novel_r=measure(g,'novel','all',novel)
            scored[g]=(full,primed,tgt,short,novel_r)
        else: scored[g]=(full,primed)
    print('Rows lacking a source line are additional verifier diagnostics; no verdict use.')
    a=scored['anchor'][0]; e=scored['E1'][0]; fresh=scored['fresh'][0]
    drop=a[2]-e[2]; print('R minus baseline',fpp(a[0]-ub),'pp | drop',fpp(drop),'pp from exact',float(drop),'pp')
    assert f'{fpp(a[0]-ub)} pp' in S[37] and f'{fpp(drop)} pp' in S[115]
    for scores,lines in [(a,ar.old[55:57]),(e,[ar.old[257]])]:
        vals=[Q(f) for f in re.findall(r'\b\d+/\d+\b',' '.join(lines))]
        assert len(vals)==2
        fr=(100*vals[0],100*vals[1],100*(vals[0]-vals[1]))
        diff=tuple(abs(x-y) for x,y in zip(scores,fr));assert not any(diff)
        print('D48 exact replay |diff| R C gap:',*(f'{float(x):.4f} pp' for x in diff))
    def pos1(v): return v[0]>=8.5 and v[0]-ub>=2 and v[2]>=1.5 and v[3]>0 and v[5]<=0.01
    def pos2(v): return v[0]>=9 and v[0]-ub2>=2.5 and v[2]>=2 and v[3]>0 and v[5]<=0.01
    def opp(v,threshold):return v[2]<=-threshold and v[4]<0
    aa,az,at,atz=scored['anchor'][:4]
    no_structure=not (pos1(aa) or pos2(at) or (pos1(az) and pos2(atz)) or any(opp(x,1.5) for x in [aa,az]) or any(opp(x,2) for x in [at,atz]))
    assert no_structure
    print('D48 full T1 and T2 both fail, neither opposite, primed joint rule already fails on T1 and T2 regardless of T3a; NO STRUCTURE. Not a new pointer test.')
    near=lambda v,ref: max(abs(float(x)-y) for x,y in zip(v,ref))<=.25
    anchor_ok=near(a,[6.41,4.74,1.68]) and a[2]>0 and a[3]>0 and a[0]<8.5 and a[5]>.01 and a[0]-ub<2
    e1_ok=near(e,[6.59,6.56,.03]) and abs(e[2])<=.5 and drop>=1 and e[3]<0<e[4] and e[0]<8.5 and e[5]>.01
    print('D64 prereg tolerance 0.25 pp, |gap| <= 0.50 pp, drop >= +1.00 pp, CI straddles zero, R < 8.5%, p > 0.01. Anchor',anchor_ok,'collapse',e1_ok)
    assert anchor_ok and e1_ok
    print('D64 registered numerical decision REPLICATED. All gates supported in historical output, hashes checked here.')
    # Distinguish verification sensitivity from power to endorse the absence of a small effect.
    print('Verifier diagnostics only; not an additional source experiment:')
    for i,(_,t,r,c) in enumerate(pre):
        for a1,p in [('R',r),('C',c)]:
            records_by_group['designed primes'].append((i,0,a1,'~',p[1:],t))
            records_by_group['identical controls'].append((i,0,a1,'~',c[1:],t))
    positive=measure('designed primes','T1',shuf=True)
    negative=measure('identical controls','T1',shuf=True)
    assert pos1(positive) and not pos1(negative) and negative[2]==0
    assert not near(negative,[6.41,4.74,1.68]) and not near(fresh,[6.41,4.74,1.68]) and not near(a,[6.59,6.56,.03])
    print('Controls: registered T1 detects adjacent rhyme in supplied primes, rejects identical nonrhyming controls. Fresh run fails anchor tolerance, and coupled anchor fails E1 tolerance. Reproduction is not guaranteed by an arbitrary near-zero gap.')
    effective=max(Q('8.5'),ub+2)
    print(f'D48 T1 is stringent: R >= 8.5%, R - U >= +2.0 pp, R - C >= +1.5 pp with positive CI, p <= 0.01. At observed U, R must reach {pct(effective)}; at E1 C fixed that requires {fpp(effective-e[1])} pp even before the interval/permutation tests.')
    for name,v in [('E1',e),('fresh',fresh)]:
        print(f'{name}: descriptive paired bootstrap SE {v[6]:.3f} pp; approximate two-sided 5% normal 80%-power effect scale {v[6]*(stats.NormalDist().inv_cdf(.975)+stats.NormalDist().inv_cdf(.80)):.2f} pp (gap only; not joint-test power or prospective analysis).')
    print('No prospective power/equivalence gate. Intervals allow small effects. Same prompts recur, and sharing seeds across prompts is not isolated from changing their values. Null is a bar verdict, not an exact zero.')

def spot_gate(m):
    # Only after the independent analysis: run the actual D64 class against reference.generate,
    # on exactly its 18 reported spot checks. No execution of its main() and no file writes there.
    import runpy
    archived=runpy.run_path(str(ar.source/'analyze.py'))
    sampler=archived['BatchedDaughterSampler'](m)
    batches=defaultdict(list)
    for i,seed in [(0,4801),(1,4801),(2,4801),(3,4801),(14,481400),(19,481905),(0,480009),(23,642300)]:
        for prompt in pre[i][-2:]: batches[len(prompt)].append((prompt,seed))
    batches[1]=[('~',48001),('~',20261225)]
    independent={(p,seed):p+body for _,_,_,_,seed,p,_,body in map(json.loads,(here/'replay.jsonl').read_text().splitlines())}
    independent['~',20261225]=(ar.source/'poem.txt').read_text().removesuffix('\n')
    passed=0
    for batch in batches.values():
        prompts_,seeds=zip(*batch)
        ids=sampler.sample_batch(prompts_,seeds,n_gen=80,temperature=.85)
        for (p,seed),seq in zip(batch,ids.tolist(),strict=True):
            assert m.decode(seq)==independent[p,seed]==m.generate(p,80,temperature=.85,seed=seed)
            passed+=1
    print('Gate 4 independently replayed: historical sampler vs stock',str(passed)+'/18 verbatim (also equals local decoding or archived ritual poem).')
    assert passed==18

if __name__=='__main__':
    with (here/'output.txt').open('w',encoding='utf-8',buffering=1) as out, redirect_stdout(out):
        try:
            assert digest(weights)==file_sha
            ar.run()
            print('\nIndependent verifier / generation log:');print((here/'replay.log').read_text())
            torch.set_num_threads(1)
            m=load(threads=1)
            with torch.inference_mode():
                checks(m)
                spot_gate(m)
            print('Weights post-verification',digest(weights));assert digest(weights)==file_sha
            print('Verifier PREREG at end',digest(here/'PREREG.md'))
            print('ALL INDEPENDENT AUDIT CHECKS PASS')
        except BaseException:
            traceback.print_exc(file=out);raise
    print('ALL INDEPENDENT AUDIT CHECKS PASS — receipts in',here/'output.txt')
