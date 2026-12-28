"""D116-v. From the verifier dir use the card's dpy verify.py.
Only inputs from D116 are data, evidence and the saved Unihan lookup. No D116 or
D66 analysis code imported. All refits, conditioning and power are recomputed.
"""
import sys
sys.dont_write_bytecode = True
import csv, hashlib, json, re, math, bisect
from pathlib import Path
from contextlib import redirect_stdout
from collections import defaultdict, Counter
from fractions import Fraction as F
from itertools import combinations, chain, product
from statistics import median
from functools import lru_cache
from datetime import datetime
from math import comb, prod

HERE = Path(__file__).resolve().parent
assert HERE == Path.cwd()
TARGET = HERE.with_name('20261227-burn-D116')
PRIOR = HERE.with_name('20261225-burn-D66-repl')
WEIGHTS = Path('~/Projects/daughter-eim1/weights/daughter-eim1')
sys.path.insert(0, str(HERE.parents[1]))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs():
    return {p: sha(p) for p in [*sorted(TARGET.iterdir()), HERE/'PREREG.md', HERE/'verify.py',
                                PRIOR/'rederived.tsv', PRIOR/'anchor.py', WEIGHTS/'model.safetensors', WEIGHTS/'config.json']}


def tsv(name, root=TARGET):
    with (root / (name+'.tsv')).open(encoding='utf-8',newline='') as stream:
        return list(csv.DictReader(stream,delimiter='\t'))


def showtime(t):
    return datetime.fromtimestamp(t).astimezone().isoformat()


def gate():
    global report, source, start
    print('D116-v | 20261227-burn-D116 | D66-repl | registered verification | fresh code, same model')
    start=inputs()
    source=(TARGET/'output.txt').read_text()
    report=source.splitlines()
    assert source.strip().endswith('GATES PASS')
    assert start[WEIGHTS/'model.safetensors']=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    assert start[TARGET/'PREREG.md']=='b39f35a25c462868751bb75fcfae8d922e2c85f86b59f2c10002f90ee8e8cdc5'
    assert start[HERE/'PREREG.md']=='f50e7e773bbf7075db985c048f11926ee9e6a626f83027aec39db7279d4809c7'
    pre=(TARGET/'PREREG.md').read_text()
    for p,digest in start.items():
        print(p.parent.name, p.name, 'SHA256',digest)
        if p.parent==HERE or p.name in ('brief.md','output.txt','index_line.txt','check.py'): continue
        if p.parent!=TARGET or p.name in ('PREREG.md','kRSUnicode.txt','unicode-license.txt'):
            for s in ['START','END']:
                assert f'{s} sha256 {p.name} {digest} ok= True' in source
            if p.name not in ('PREREG.md','unicode-license.txt'): assert digest in pre
        else:
            assert digest in source, p
        if p.parent==TARGET and p.suffix=='.tsv':
            assert f'saved {p.name} records {len(tsv(p.stem))} sha256 {digest}' in source
    dates={p.name:p.stat() for p in TARGET.iterdir()}
    for name in ('kRSUnicode.txt','PREREG.md','analyze.py','assignment.tsv','cross_all.tsv','plants.tsv','vocabulary.tsv','output.txt','brief.md'):
        st=dates[name]
        print(name,'created',showtime(st.st_birthtime) if hasattr(st,'st_birthtime') else 'n/a', 'mtime',showtime(st.st_mtime))
    if hasattr(dates['output.txt'],'st_birthtime'):
        assert dates['PREREG.md'].st_mtime < dates['output.txt'].st_birthtime
    for attr in ['st_mtime']+(['st_birthtime'] if hasattr(dates['plants.tsv'],'st_birthtime') else []):
        order=[getattr(dates[n],attr) for n in ('PREREG.md','assignment.tsv','cross_all.tsv','plants.tsv','vocabulary.tsv','brief.md')]
        assert sorted(order)==order
    print('Timing consistent with prereg before first output, rerun with disclosed descriptive check; no proof of unseen earlier versions.')


def subsettext(ss):
    return ''.join(c for c in ordered if c in ss) or '-'


def assignment():
    global vocab, ordered, all_chars, rad, han, R
    vocab=json.loads((WEIGHTS/'config.json').read_text())['vocab']
    ordered=[{'\n':'⏎',' ':'␣'}.get(c,c) for c in vocab]
    all_chars=set(ordered)
    assert len(all_chars)==len(vocab)==384
    lookup={}
    # Use all codepoints in the pinned data, not only the Han range.
    for l in (TARGET/'kRSUnicode.txt').read_text().splitlines():
        points, value=l.split('\t')
        a,_,b=points.partition('..')
        for i in range(int(a,16),int(b or a,16)+1):
            assert i not in lookup
            lookup[i]=value
    rad={}
    rows=tsv('assignment')
    for i,(raw,c,row) in enumerate(zip(vocab,ordered,rows,strict=True),1):
        record=lookup.get(ord(raw),'NA')
        head=re.match(r'^(\d+)',record)
        rad[c]=int(head[1]) if head else None
        assert list(row.values())==[str(i),c,f'U+{ord(raw):04X}',record,str(rad[c] or 'NA')]
    han={s for s in ordered if 0x4e00<=ord(s)<=0x9fff}
    assert han=={s for s in rad if rad[s]}
    R={s for s in ordered if rad[s]==38}
    assert set('女好如')<=R
    print('Unicode 16.0.0 kRSUnicode saved source, first radical; coverage',len(rows),'Han',len(han),'distinct IDs',len(set(rad.values())-{None}),'non-Han',len(all_chars-han),subsettext(all_chars-han))
    print('Radical 38:',subsettext(R))


def stock():
    global torch, counts, tg, tags, T, model
    from tools.common import load
    import torch
    model=load(threads=1)
    assert list(model.vocab)==vocab and torch.get_num_threads()==1
    assert all(w.device.type=='cpu' for w in model.W.values())
    x=model.W['bias']
    assert torch.equal(x, x[0].expand_as(x))
    # Normalize by the known smoothed corpus size as a check on dividing by exp(min).
    observed=x[0].softmax(0)*57714
    alt=(x[0]-x[0].min()).exp()
    assert torch.equal(observed.round(),alt.round())
    assert (observed-observed.round()).abs().max()<0.02
    counts=dict(zip(ordered,(observed.round().to(torch.int64)-1).tolist(),strict=True))
    assert sum(counts.values())==57330
    tg={s:[] for s in ordered}
    tags=[]
    for k,values in enumerate(model.W['descriptors'][:96].tolist()):
        lo=min(values)
        members=set()
        for s,v in zip(ordered,values,strict=True):
            if v>lo+0.1:
                tg[s].append(k)
                members.add(s)
            else: assert v==lo
        tags.append(members)
    T=tags[7]
    cross=tsv('cross_all')
    assert len(cross)==len(set(rad.values()))+1
    assert {r['radical'] for r in cross}=={str(x or 'NA') for x in rad.values()}|{'ALL'}
    for row in cross:
        group={c for c in ordered if row['radical'] in ('ALL',str(rad[c] or 'NA'))}
        assert int(row['N'])==len(group)
        assert [row[k] for k in ('signs','T7','rest')]==[subsettext(h) for h in (group,group&T,group-T)]
        for i,tag in enumerate(tags): assert int(row[f'tag{i}'])==len(tag&group)
    print('Cross-tab all',len(cross),'rows ×',len(tags),'tags; row 7',subsettext(T),'only',subsettext(T-R),'R only',subsettext(R-T),'union',len(T|R))
    print('CPU threads',torch.get_num_threads(),'repeated bias census sum',sum(counts.values()),'~',counts['~'],'zeros',subsettext({c for c in counts if counts[c]==0}))


def initialize_fit():
    global grid, prior, fit_ids
    points=list(range(1,101))
    while points[-1]<20000: points.append(points[-1]*1.01)
    grid=torch.tensor(points,dtype=torch.float64)
    prior=1/grid.clamp(max=100)
    fit_ids=ordered[2:]


@lru_cache(None)
def density(y, mult):
    # New implementation: integrated error-function bin, channels and grid prior.
    sigma=(mult*grid*(.0575+.0522**2*grid)*2).sqrt()
    normal=.863/2*(torch.erf((y+.5-grid)/sigma)-torch.erf((y-.5-grid)/sigma))
    low=.123*(1/grid)*(grid>y)
    high=.014*(1/grid)*((grid<y)&(y<=2*grid))
    return torch.stack([prior*(normal+low+high),prior*low,prior*high])


def fit(data,mult=1):
    # Sum over decreasing latent count sequences. Prefix and suffix normalized
    # independently; omit the site's likelihood for predicting it from order.
    weight,lo,hi=torch.stack([density(data[c],mult) for c in fit_ids],dim=1)
    left=torch.ones_like(weight)
    right=torch.ones_like(weight)
    for i in range(1,len(fit_ids)):
        j=len(fit_ids)-1-i
        up=(left[i-1]*weight[i-1]).flip(0).cumsum(0).flip(0)
        down=(right[j+1]*weight[j+1]).cumsum(0)
        left[i]=up/up.max()
        right[j]=down/down.max()
    cavity=left*right
    z=(weight*cavity).sum(1)
    low=((lo*cavity).sum(1)/z).tolist()
    high=((hi*cavity).sum(1)/z).tolist()
    order_cdf=(cavity*prior).cumsum(1)
    thresh=order_cdf[:,-1:]*torch.tensor([.05,.50,.95],dtype=grid.dtype)
    q=grid[torch.searchsorted(order_cdf,thresh)].tolist()
    return dict(zip(fit_ids,zip(q,low,high),strict=True))


def classify(c,base,noise):
    if c not in base: return 'NONE'
    (a,_,b),p,q=base[c]
    _,u,v=noise[c]
    if b>1.5*a: return 'WIDE'
    if max(p,q)<.5: return 'in line'
    kind,s=('DEFICIT',u) if p>q else ('EXCESS',v)
    if max(p,q)<.9: return kind.lower()+'?'
    return kind+(' solid' if s>=.9 else ' likely')


def bins(universe,k=8):
    # Rational cut ranks and right bisection, preserving ties-to-even.
    cuts=[round(F(j*len(universe),k)) for j in range(1,k)]
    items=[s for s in ordered if s in universe]
    return {s:1+bisect.bisect_right(cuts,i) for i,s in enumerate(items)}


def reconstruct():
    global flags, solid, local, elig, octile, baseline
    initialize_fit()
    baseline=fit(counts)
    doubled=fit(counts,2)
    label={s:classify(s,baseline,doubled) for s in ordered}
    elig={s for s in han if label[s]!='WIDE'}
    flags={s for s in elig if baseline[s][1]>=.9}
    solid={s for s in flags if doubled[s][1]>=.9}
    octile=bins(elig)
    local=set()
    h=[s for s in ordered if s in han]
    for i,c in enumerate(h):
        neighbors=sorted((abs(i-j),j) for j in range(len(h)) if j!=i)[:10]
        if 4*(counts[c]+.5)<=3*median(counts[h[j]]+.5 for _,j in neighbors): local.add(c)
    worst=0
    for i,(s,r,ledger) in enumerate(zip(ordered,tsv('rederived',PRIOR),tsv('vocabulary'),strict=True),1):
        assert r['place']==ledger['place']==str(i) and s==r['sign']==ledger['sign']
        assert r['class']==ledger['D66']==label[s]
        assert r['T']==ledger['count']==str(counts[s])
        assert r['tag_rows']==ledger['tags']==','.join(map(str,tg[s]))
        assert ledger['radical']==str(rad[s] or 'NA') and int(ledger['row7'])==(s in T)
        assert int(ledger['eligible'])==(s in elig) and ledger['eighth']==str(octile.get(s,''))
        for k,universe,selected in [('local',han,local),('deficit',elig,flags),('solid',elig,solid)]:
            assert ledger[k]==(str(int(s in selected)) if s in universe else '')
        if s in baseline:
            (a,b,c),p,q=baseline[s]
            assert b==float(ledger['by_place'])==float(r['by_place'])
            assert a==float(r['place_low90']) and c==float(r['place_high90'])
            for check,expected in [(p,r['low']),(q,r['high']),(p,ledger['low_channel']),(doubled[s][1],r['low2']),(doubled[s][2],r['high2'])]:
                worst=max(worst,abs(check-float(expected)))
        else: assert ledger['by_place']==ledger['low_channel']==''
    assert worst < 1e-9
    print('Own fit vs pinned D66-repl and D116 ledger',len(label),'matched; max channel error',worst)
    print('Han eligible',len(elig),'excluded',subsettext(han-elig),'deficits',len(flags),'solid',len(solid),'local',len(local))
    for label,group in [('T7 & R',T&R),('T7 only',T-R),('R only',R-T),('neither',elig-T-R),('T7',T),('not T7',elig-T),('R',R),('not R',elig-R)]:
        print(label,f'{len(group&flags)}/{len(group)}',subsettext(group&flags),'noncalls' if len(group)<20 else '',subsettext(group-flags) if len(group)<20 else '')
    assert T&flags==R&flags==set('妳她姊妹女姐') and T-R==set('兒童') and R-T==set('如好')
    print('Shared shortfall pairs',len(set(combinations(sorted(T&flags),2))&set(combinations(sorted(R&flags),2))))
    print('octile sizes',sorted(Counter(octile.values()).items()),'calls',sorted(Counter(octile[s] for s in flags).items()))
    for c in subsettext(T|R):
        print('focus',c,'order',ordered.index(c)+1,'eighth',octile[c],'tags',tg[c],'radical',rad[c],'count',counts[c],'median',baseline[c][0][1],'label',classify(c,baseline,doubled))


def layouts(pool,k=8):
    b=bins(pool,k)
    return [{c for c in b if b[c]==i} for i in range(1,k+1)]


def restricted(g,subset):
    return [a&subset for a in g if a&subset]


def powerset(g):
    return (frozenset(sel) for size in range(len(g)+1) for sel in combinations(g,size))


def direct(A,B,k):
    # All flag vectors counted directly; no use of a hypergeometric formula.
    strata=restricted(layouts(elig,k),A)
    group=defaultdict(list)
    for z in powerset(A): group[tuple(len(b&z) for b in strata)].append(z)
    values={}
    for alternatives in group.values():
        score=[len(z&B) for z in alternatives]
        for z,v in zip(alternatives,score): values[z]=F(sum(x>=v for x in score),len(score))
    real=frozenset(A&flags)
    same=group[tuple(len(b&real) for b in strata)]
    print('Direct layouts',len(values),'k',k,'mixed',[(subsettext(b&B),subsettext(b-B)) for b in strata if b&B and b-B], 'observed',values[real], 'fixed_min',min(values[z] for z in same),'design_min',min(values.values()))
    if k in (1,8):
        name='A1_T7_in_R' if A==R else 'A2_R_in_T7'
        lines=[i for i,line in enumerate(report) if name+' assignments' in line]
        pos=lines[0 if k==8 else 1]
        assert f'assignments {len(values)} actual minimum {min(values.values())} ' in report[pos]
        for offset,(arm,bias,perfect) in enumerate([('null',set(),False),('T7',T,False),('R',R,False),('T7-perfect',T,True),('R-perfect',R,True)],1):
            rates={c:(F(c in bias) if perfect else F(2,3) if c in bias else F(2,25)) for c in A}
            prob={z:prod(rates[c] if c in z else 1-rates[c] for c in A) for z in values}
            assert sum(prob.values())==1
            powers=[sum(p for z,p in prob.items() if values[z]<=cut) for cut in (F(1,20),F(1,40))]
            receipt='nominal=%.8f adjusted=%.8f'%tuple(powers)
            assert report[pos+offset].split()[0]==arm and receipt in report[pos+offset]
            print(name,arm,receipt)
    return values[real],min(values.values())


# For larger tests distribute the TARGET labels rather than the deficit flags.
# Count choices from marked and unmarked slots; work in integer coefficient lists.
@lru_cache(None)
def poly(n,k,h):
    return [comb(h,j)*comb(n-h,k-j) for j in range(k+1)]


def mul(a,b):
    c=[0]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        for j,y in enumerate(b): c[i+j]+=x*y
    while not c[-1]: c.pop()
    return c


def test(blocks, target, hits):
    dist=[1]
    score=0
    for g in blocks:
        k=len(g&target)
        if not k: continue
        score+=len(g&target&hits)
        dist=mul(dist,poly(len(g),k,len(g&hits)))
    assert dist[score]>0
    denom=sum(dist)
    return dict(p=F(sum(dist[score:]),denom),design_min=F(1,denom),fixed_min=F(dist[-1],denom),hits=score,max=len(dist)-1,E=F(sum(i*x for i,x in enumerate(dist)),denom))


def dec(x):
    return f'{float(x):.12f}' if x>=F(1,10**10) or x==0 else f'{float(x):.12g}'


def check_source(name,z):
    row=next(line for line in report if line.startswith(name+' ') and 'fixed_min=' in line)
    for key in ('p','fixed_min','design_min'):
        assert f'{key}={dec(z[key])} ({z[key]})' in row, (name,z,row)
    assert f'E={float(z["E"]):.6f} max={z["max"]}' in row
    print(name,'p',dec(z['p']),z['p'],'design',z['design_min'],'observed margins',z['fixed_min'])


def focus():
    global strata, a_tests
    print('Binary power under global null, 0.08 vs 2/3 and noiseless plants. Nominal 0.05, adjusted 0.025.')
    for k in (8,4,1):
        for a,b,name in [(R,T,'A1_T7_in_R'),(T,R,'A2_R_in_T7')]:
            p,best=direct(a,b,k)
            z=test(restricted(layouts(elig,k),a),b,flags)
            assert (p,best)==(z['p'],z['design_min'])
            check_source(('' if k==8 else f'sensitivity bins={k} ')+name,z)
    for control,pool,outcome in [('solid',elig,solid),('local',han,local)]:
        print(control,'focal',subsettext(outcome&(T|R)),'removed',subsettext((flags-outcome)&(T|R)))
        for a,b,name in [(R,T,'A1_T7_in_R'),(T,R,'A2_R_in_T7')]:
            z=test(restricted(layouts(pool),a),b,outcome)
            check_source(control+' '+name,z)
    strata=layouts(elig)
    via_rad=defaultdict(set)
    via_membership=defaultdict(set)
    for s in elig:
        via_rad[octile[s],rad[s]].add(s)
        via_membership[octile[s],s in T].add(s)
    a_tests={'A1_T7_in_R':(restricted(strata,R),T),'A2_R_in_T7':(restricted(strata,T),R),
             'T7_order':(strata,T),'R_order':(strata,R),'T7_allRad_order':(list(via_rad.values()),T),
             'R_T7status_order':(list(via_membership.values()),R)}
    for name,(groups,target) in a_tests.items(): check_source(name,test(groups,target,flags))


def npairs(g):
    return sum(rad[x]==rad[y] for x,y in combinations(g,2))


def groups_and_pairs():
    global groups, pair_lut, pair_floor
    # Greedy tags via per-symbol inverted index; break ties explicitly.
    made=[]
    for ix,oct in enumerate(strata,1):
        if oct&T: made.append((ix,7,oct&T))
        rem=oct-T
        while rem:
            freq=Counter(r for c in rem for r in tg[c])
            if not freq or max(freq.values())<2:
                for c in subsettext(rem): made.append((ix,'',{c}))
                break
            best=min(r for r in freq if freq[r]==max(freq.values()))
            g={c for c in rem if best in tg[c]}
            made.append((ix,best,g))
            rem=rem-g
    groups=[g for _,_,g in made]
    assert Counter(chain.from_iterable(groups))==Counter(elig)
    pair_lut=[]
    pair_floor=F(1)
    for row,(ix,d,g) in zip(tsv('groups'),made,strict=True):
        records=[ix,d,len(g),subsettext(g),','.join(str(rad[c]) for c in subsettext(g)),subsettext(g&flags),npairs(g),npairs(g&flags)]
        assert list(row.values())==list(map(str,records))
        if npairs(g&flags): print('co-deficit pair group',ix,d,subsettext(g),subsettext(g&flags),npairs(g&flags))
        if not npairs(g): continue
        # Brute-force enumeration of all subsets of the actual group (not occupancy states).
        counts=defaultdict(Counter)
        for sub in powerset(g): counts[len(sub)][npairs(sub)]+=1
        by_size={m:[hist[j] for j in range(max(hist)+1)] for m,hist in counts.items()}
        pair_floor*=min(F(z[-1],sum(z)) for z in by_size.values())
        pair_lut.append((g,by_size))
    print('Groups',len(groups),'singleton',sum(len(g)==1 for g in groups),'with radical pairs',len(pair_lut),'total pairs',sum(map(npairs,groups)))
    z=pooled(flags)
    print('B pooled pair score',z,'design_min',pair_floor)
    assert f'pair score observed {z["hits"]} of {sum(map(npairs,groups))} possible; E {float(z["E"]):.6f} max {z["max"]} p {dec(z["p"])} {z["p"]} fixed_min {dec(z["fixed_min"])} {z["fixed_min"]} design_min {dec(pair_floor)} {pair_floor}' in source


def pooled(outcome):
    dist=[1]
    score=0
    for g,tbl in pair_lut:
        dist=mul(dist,tbl[len(outcome&g)])
        score+=npairs(g&outcome)
    return dict(hits=score,E=F(sum(i*w for i,w in enumerate(dist)),sum(dist)),max=len(dist)-1,p=F(sum(dist[score:]),sum(dist)),fixed_min=F(dist[-1],sum(dist)))


def check_row(row,blocks,g,ctl,mult):
    active=[b for b in blocks if g&b and ctl&b]
    act=set().union(*active)
    z=test(blocks,g,flags)
    data={'mixed_groups':len(active),'target_active':len(g&act),'controls_active':len(ctl&act),'hits':z['hits'],'max':z['max'],
          'p':dec(z['p']),'p_Bonf':dec(min(1,mult*z['p'])) if mult else '','fixed_min':dec(z['fixed_min']),'design_min':dec(z['design_min'])}
    if 'tag' in row:
        data.update(members=subsettext(g),calls=subsettext(g&flags),controls=subsettext(ctl),control_calls=subsettext(ctl&flags),tested=int(bool(mult)))
    else:
        perfect=test(blocks,g,g)['p']
        assert perfect==z['design_min']
        data.update(signs=subsettext(g),N=len(g),called=subsettext(g&flags),active_called=subsettext(act&flags),E=dec(z['E']),perfect_plant_p=dec(perfect))
    assert set(row)==set(data)|({'tag'} if 'tag' in row else set())|{'radical'}
    for key,val in data.items(): assert row[key]==str(val),(row,key,val)
    return z


def reverse():
    global ntests
    by_id=defaultdict(set)
    for s in elig: by_id[rad[s]].add(s)
    catalog={r:g for r,g in by_id.items() if len(g)>=2}
    ntests=len(catalog)+1
    alpha=F(1,20*ntests)
    data=tsv('radicals')
    assert Counter(int(row['radical']) for row in data)==Counter(catalog.keys())
    results={}
    for row in data:
        r=int(row['radical'])
        results[r]=check_row(row,groups,catalog[r],elig-catalog[r],ntests)
    print('Reverse correction family',ntests,'alpha',dec(alpha),'R raw',results[38]['p'],'pooled pass',pooled(flags)['p']<=alpha)
    for label in ('design_min','fixed_min','p'):
        feasible=sorted(r for r,z in results.items() if z[label]<=alpha)
        print('B',label,len(feasible),'of',len(results),f'{len(feasible)}/{len(results)}',feasible)
    universe={(k,r) for c in elig for k in tg[c] for r in [rad[c]]}
    selected={(k,r) for k,r in universe if len(tags[k]&by_id[r])>=2 and (tags[k]&elig)-by_id[r]}
    data=tsv('cells')
    assert Counter((int(row['tag']),int(row['radical'])) for row in data)==Counter(universe)
    checked=[]
    for row in data:
        k,r=int(row['tag']),int(row['radical'])
        u=tags[k]&elig
        z=check_row(row,restricted(strata,u),by_id[r]&u,u-by_id[r],len(selected) if (k,r) in selected else 0)
        if (k,r) in selected: checked.append(z)
    cut=F(1,20*len(checked))
    print('all represented cells',len(data),'tested',len(checked),'cut',dec(cut),'best raw',min(z['p'] for z in checked))
    for label in ('design_min','fixed_min','p'):
        print('secondary',label,f'{sum(z[label]<=cut for z in checked)}/{len(checked)}')


def count_power():
    tests={**a_tests,'B_R':(groups,R)}
    lev={s:round(baseline[s][0][1]) for s in T|R}
    reset=counts|lev
    print('Count refit: reset',len(lev),'to rounded omitted-site medians',[(c,lev[c]) for c in subsettext(lev)])
    table=tsv('plants')
    keys={(row['arm'],row['halved']):row for row in table}
    assert len(keys)==len(table)
    calls={}
    matched=[]
    for name,target,n in [('reset',set(),0),('T7',T,6),('R',R,6),('fullT7',T,len(T)),('fullR',R,len(R))]:
        num=0
        detected=0
        totals=Counter()
        for subset in combinations(sorted(target),n):
            cut=set(subset)
            key=(name,subsettext(cut))
            row=keys.pop(key)
            num+=1
            # Identical lesions, if shared by both arms, have identical fitted calls.
            if key[1] not in calls:
                planted=reset|{s:lev[s]//2 for s in cut}
                out=fit(planted)
                wide={s for s in elig if out[s][0][2]>1.5*out[s][0][0]}
                hits={s for s in elig-wide if out[s][1]>=.9}
                calls[key[1]]=(wide,hits)
            wide,hits=calls[key[1]]
            caught=len(hits&cut)
            detected+=caught
            assert int(row['caught'])==caught and int(row['new_wide'])==len(wide)
            assert row['called_in_union']==subsettext(hits&(T|R)) and int(row['outside_changed'])==len((hits^flags)-(T|R))
            assert not wide and hits==(flags-(T|R))|cut
            scores={k:test(blocks,g,hits)['p'] for k,(blocks,g) in tests.items()}
            scores['B_pairs']=pooled(hits)['p']
            if hits==flags:
                matched.append(key)
                assert all(test(blocks,g,flags)['p']==scores[k] for k,(blocks,g) in tests.items())
            for k,p in scores.items():
                assert row['p_'+k]==dec(p),(key,k,p,row['p_'+k])
                threshold=F(1,20*(ntests if k.startswith('B') else 2 if k.startswith('A') else 1))
                totals[k]+=p<=threshold
        summary=f'arm={name} refits={num} planted_called={detected}/{num*n} nonplant_union_calls=0 new_wide=0 outside_union_changed_calls=0'
        print(summary)
        assert summary in source
        offset=next(i for i,line in enumerate(report) if summary in line)
        for k,count in totals.items():
            text=f'{k} {count}/{num}'
            print(' ',text)
            assert any(text+' (' in line for line in report[offset+1:offset+1+len(scores)])
    assert not keys and len(matched)==2
    print('All',len(table),'rows; distinct alternative count vectors refitted',len(calls),'matched observed call pattern',matched)


def receipts():
    # Hand-mapped source line numbers per claim, verified against the recomputations.
    refs={2:[1],4:[1],10:[1,17,22,23,113],12:[3,4,11,13,15,16,22,23,192,193],14:[114,128],15:[18,19,115,116,117],16:[118,147,148],
          18:[26,27,34,35,41,132,133,134,139,140],20:[60,61,62,72,73,74,75,76,81,82,83,84,85,109,113],
          22:[147,148,153,154,155,156,157,158,159,160],24:[32,33,164,165,166,168,169,181,183,184],28:[78,87,150]}
    idx=[1,17,18,19,26,27,72,73,74,75,76,81,82,83,84,85,114,115,116,132,139,169]
    brief=(TARGET/'brief.md').read_text()
    assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D116')
    assert re.findall(r'^## (.*)$',brief,re.M)==['Verified','What it means','Open questions']
    for f in ('brief.md','index_line.txt'):
        lines=(TARGET/f).read_text().splitlines()
        if f=='index_line.txt': assert len(lines)==1
        nums=[]
        for i,line in enumerate(lines,1):
            tokens=re.findall(r'\d+(?:[./]\d+)*',line)
            if not tokens: continue
            locations=refs[i] if f=='brief.md' else idx
            evidence='\n'.join(report[j-1] for j in locations)
            print(f,'line',i,'tokens',tokens,'D116 output lines',locations)
            for tok in tokens: assert tok in evidence,(i,tok)
            nums.extend(tokens)
        print(f,'numeric receipts',len(nums),'missing',sum(tok not in source for tok in nums))
    text=model.generate('~',80,temperature=.85,seed=20261227)+'\n'
    assert text.encode()==(TARGET/'poem.txt').read_bytes()
    print('Stock poem seed 20261227 n=80 temperature=0.85 byte-identical.')
    assert start==inputs()
    print('D116 file hashes unchanged:',sum(p.parent==TARGET for p in start),'files. End model SHA256',sha(WEIGHTS/'model.safetensors'))
    print('Registration and test agreement: A NON-IDENTIFIABLE; B NO DETECTION. Evidence checks PASS.')


def main():
    gate()
    assignment()
    stock()
    reconstruct()
    focus()
    groups_and_pairs()
    reverse()
    count_power()
    receipts()


if __name__=='__main__':
    with open('output.txt','w',encoding='utf-8',buffering=1) as out,redirect_stdout(out): main()
    print('Verification complete. See output.txt')
