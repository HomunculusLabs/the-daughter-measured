"""Independent D178 audit. From D178-v with campaign dpy, after replay.py. Standard library only."""
import sys
sys.dont_write_bytecode=True
import hashlib, json, csv, random, re, os, statistics as st, math, unicodedata, itertools as it
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime
from contextlib import redirect_stdout
from fractions import Fraction

here=Path.cwd()
assert here==Path(__file__).resolve().parent and here.name=='20261227-burn-D178-v' and __debug__
work=here.with_name('20261227-burn-D178'); archive=here.with_name('20261227-burn-D108'); corrected=here.with_name('20261227-burn-D108-v')
tasks=Path('dispatcher/tasks')
model=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
expected='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p): return json.loads(p.read_text())
def lines(p): return p.read_text().splitlines()
def rows(p): return list(csv.DictReader(lines(p),delimiter='\t'))
def report(s): return f'{100*s:+.2f}'
def mean(x): return float(st.mean(x))
def shared(*ts):
    strings=[''.join(x for x in t if unicodedata.name(x,'').startswith('CJK UNIFIED IDEOGRAPH-')) for t in ts]
    return len(os.path.commonprefix(strings))
def rev(ts):
    index={s:(int(seed),arm) for seed,byarm in ts.items() for arm,s in byarm.items()}
    assert len(index)==len(ts)*2==240 and all(len(s)==81 and s[0]=='~' and '＊' not in s for s in index)
    return index
def decode(p,index,paired):
    # Preserve spaces, even at ends. Match text to seed and arm without using study allocation.
    result=[]
    for i,line in enumerate(lines(p)):
        tag=f'{i//2+1:03d} {"AB"[i%2]}  ' if paired else f'{i+1:03d}  '
        assert line.startswith(tag)
        result.append(index[line[len(tag):]])
    assert len(set(result))==len(result)==120
    return result
runlog=(work/'output.txt').read_text()
def receipt(s):
    assert s in runlog,'not receipted in D178: '+s
    print(s)

def check_frozen():
    print('D178-v fresh-instance audit — same model, no new grades or readers')
    assert sha(here/'PREREG.md')=='109691a37fdfdc487d4c70ec083f8d1ff7b70fc89c55858fcbaf3bb9018f2d3a'
    print('Verifier preregistration',sha(here/'PREREG.md'))
    assert sha(model)==expected
    for root in [archive,work]:
        m=load(root/'manifest.json')
        assert len(m['inputs'])==22 and all(sha(root/k)==v for k,v in m['inputs'].items())
        assert m['weights_start']==m['weights_end']==expected
        assert (root/'PREREG.md').stat().st_mtime<(root/'prepare.py').stat().st_mtime<datetime.fromisoformat(m['start']).timestamp()<datetime.fromisoformat(m['locked']).timestamp()<(root/'analyze.py').stat().st_mtime<(root/'output.txt').stat().st_mtime<(root/'brief.md').stat().st_mtime
        print(root.name,'preregistration',m['inputs']['PREREG.md'],'precedes code and outcomes by local mtime; sealed inputs',len(m['inputs']),'manifest sha',sha(root/'manifest.json'))
    task=(tasks/'D178.md').read_text(); prev=(tasks/'D108.md').read_text()
    for s in [task,prev,(tasks/'D178-v.md').read_text()]: assert 'Start no further agents unless your card says you may.' in s
    grant='this card may start its own reader sessions'
    assert grant not in task and grant in prev and grant not in (tasks/'D178-v.md').read_text()
    assert load(corrected/'followups.json')[0]['goal'] in task
    assert sha(tasks/'D178.md')==load(work/'manifest.json')['task_sha']
    print('Explicit grant in D108 only; D178 card digest',sha(tasks/'D178.md'))
    assert sha(work/'PREREG.md')=='41e757d46a4a3af63e1f3b47d98938a9b789eb95771eea4f97a808113df972ec'
    for name in ['PREREG.md','analyze.py','manifest.json','poem.txt','historical.tsv']:
        assert sha(work/name) in runlog
    for name in ['brief.md','index_line.txt','output.txt','HANDOFF.md','NOTES.md','prepare.py','analyze.py','checks.py','arithmetic.js']:
        print('audited D178',name,sha(work/name))
    print((here/'model.txt').read_text(),end=''); assert '240/240' in (here/'model.txt').read_text() and 'model replay PASS sha end '+expected in (here/'model.txt').read_text()


def check_new():
    print('\nPANEL: read the actual poems and prompts in randomized slot order')
    ts=load(work/'texts.json'); idx=rev(ts); keys=load(work/'key.json'); seeds=sorted(map(int,ts)); assert seeds==list(range(917802001,917802121))
    older=load(archive/'texts.json'); assert not (set(idx)&set(rev(older))) and not set(ts)&set(older)
    sched=keys['schedule']; assert [n for n,b in sched]==lines(work/'order.txt')
    assert set(p.name for p in (work/'sessions').iterdir())==set(n for n,b in sched) and len(sched)==8
    assert sorted(b for n,b in sched)==sorted(c+i for c in 'AGCU' for i in '01')
    assert not (work/'receipts.json').exists() and not list((work/'sessions').rglob('votes.txt'))
    receipt('Fresh ballots 0/8'); receipt('BLOCKED — D178 requests isolated reading but does not grant new agents.')
    base=(archive/'r426bdb1192'/'BRIEF.md').read_text().split('The sheet has')[0]
    assert all(x in base for x in ['0 = broken.', '1 = almost.', '2 = reads well.'])
    prompts={}; items={}; placement={}; pair_lengths=defaultdict(list); counts=Counter()
    for name,b in sched:
        f=work/'sessions'/name; c=b[0]; paired=c!='A'
        assert sorted(p.name for p in f.iterdir())==['BRIEF.md','poems.txt']
        p=(f/'BRIEF.md').read_text(); assert p.startswith(base) and 'one short verbatim cue per poem: 2–6 consecutive Chinese characters' in p
        assert ('choose A or B' in p)==('choice A or B' in p)==(c=='C')
        assert ('both can have the same grade' in p)==paired
        assert ('120 independently displayed poems' in p)==(not paired)
        assert prompts.setdefault(c,p)==p
        ids=decode(f/'poems.txt',idx,paired); items[b]=ids
        assert ids==[tuple(pair) for row in keys['books'][b] for pair in row]
        assert Counter(a for s,a in ids)=={'OFF':60,'ON':60}
        assert len(set(s for s,a in ids))==(120 if c in 'AU' else 60)
        for i,x in enumerate(ids):
            assert (c,x) not in placement
            placement[c,x]=(b[-1],i%2 if paired else None); counts[c]+=1
        if paired:
            assert sum(a=='OFF' for s,a in ids[::2])==30
            for (s,a),(t,d) in zip(ids[::2],ids[1::2]):
                assert a!=d and (s==t)==(c in 'GC')
                pair_lengths[c].append(shared(ts[str(s)][a],ts[str(t)][d]))
        receipt('slot '+name+' '+b+' poems 120 OFF 60 ON 60 unique seeds '+('120' if c in 'AU' else '60')+' OFF first/second '+('30/30' if paired else 'NA'))
    assert prompts['G']==prompts['U']==prompts['C'].replace(' Then choose the poem you would rather hand to a reader. Prefer natural Chinese first, then how the lines fit together; choose A or B even when close.','').replace(' choice A or B,','')
    assert len(placement)==960 and counts=={c:240 for c in 'AGCU'}
    for j in '01':
        assert items['G'+j]==items['C'+j] and set(items['U'+j])==set(items['A'+j])
    for x in idx.values():
        assert placement['G',x]==placement['C',x] and placement['U',x][1]==placement['G',x][1]
        assert placement['A',x][0]==placement['U',x][0]
    assert len(keys['dyads'])==60 and Counter(s for p,h,x,y in keys['dyads'] for s in (x,y))==Counter(seeds)
    assert Counter((p,h) for p,h,_,_ in keys['dyads'])==dict.fromkeys(it.product([0,1],repeat=2),15)
    for p,h,x,y in keys['dyads']:
        for j,(s,t) in enumerate(((x,y),(y,x))):
            a=('OFF','ON')[h]; d=('ON','OFF')[h]
            assert placement['G',(s,a)]==(str(p),0)
            u=items['U'+str(j)]; at=u.index((s,a)); assert at%2==0 and u[at+1]==(t,d)
    # Reconstruct the dyad sequence and each permutation from entropy, independently of design().
    r=random.Random(keys['nonce']); r.shuffle(seeds); stream=iter(reversed(seeds))
    source=defaultdict(list)
    for i,(p,h,x,y) in enumerate(keys['dyads']):
        assert divmod(i//15,2)==(p,h) and (x,y)==(next(stream),next(stream))
        a,d=(('OFF','ON'),('ON','OFF'))[h]
        source['G'+str(p)].extend([[(x,a),(x,d)],[(y,a),(y,d)]])
        source['U0'].append([(x,a),(y,d)]); source['U1'].append([(y,a),(x,d)])
    labels=[c+j for c in 'AGCU' for j in '01']
    for b in labels:
        if b[0]=='C': continue
        z=source[b] if b[0]!='A' else [[u] for pair in source['U'+b[1]] for u in pair]
        order=list(range(len(z))); r.shuffle(order)
        assert [item for i in order for item in z[i]]==items[b]
    r.shuffle(labels); assert sched==[[f'r{r.getrandbits(48):012x}',l] for l in labels]
    print('Nonce replay PASS; full G/C order equality; G/U same grades-only prompt; U/A same pools; 60 balanced dyads; 960 unique condition × poem exposures. Rubric, grade and cue burdens fixed.')
    assert pair_lengths['G']==pair_lengths['C'] or sorted(pair_lengths['G'])==sorted(pair_lengths['C'])
    for c in 'GU':
        seq=pair_lengths[c]; n=len(seq)
        summary=f'Manipulation {c} shared initial Han (delete non-Han) mean {mean(seq):.3f} median {st.median(seq):.1f};'
        for k in [1,4]:
            v=sum(x>=k for x in seq); summary+=f' >={k} {v}/{n} ({v/n:.2%})'
        receipt(summary)
    receipt('Planning only: two-sided normal 5% test, 80% power, discordance 40%, per arm.')
    z=st.NormalDist().inv_cdf(.975)-st.NormalDist().inv_cdf(.2)
    for n in [120,60]:
        v=.4/n
        receipt(f'independent units {n}, approximate detectable shift {100*z*v**.5:.2f} pp; plus session SD {100*z*math.sqrt(v+2*(.05**2)/2):.2f} pp')
    swaps=list(it.product([-1,1],repeat=sum(b.startswith('G') for b in items)))
    assert len(swaps)==4 and all(tuple(-v for v in x) in swaps for x in swaps)
    receipt(f'Prospective G/C swaps: {len(swaps)} assignments; minimum two-sided p={2/len(swaps):.2f}.')
    print('Exact matched n per nonempty session intersection (pooled)')
    for cut in ['GA','CG','UA','GU','CA','CAG']:
        bins=Counter(''.join(placement[c,x][0] for c in cut) for x in idx.values())
        print(cut,dict(sorted(bins.items())))
    return base


def reconstruct_old(base):
    print('\nD108: archive reconstructed from ballot fields and text IDs, no conditioning on picks')
    seal=load(archive/'seal.json'); k=load(archive/'key.json'); ts=load(archive/'texts.json'); idx=rev(ts); seeds=sorted(map(int,ts))
    assert seeds==list(range(810812001,810812121)) and sha(archive/'manifest.json')==seal['manifest']
    assert seal['launched']==seal['returned']==lines(archive/'order.txt')==[row[0] for row in k['schedule']]
    assert sha(archive/'seal.json') in (archive/'output.txt').read_text()
    assert sha(archive/'readers.sh')==seal['files']['readers.sh'] and '-m gpt-6.3-astra ' in (archive/'readers.sh').read_text()
    assert sha(archive/'ledger.tsv')==sha(corrected/'ledger.tsv') and sha(corrected/'ledger.tsv') in runlog
    tab={}; book={}; side={}; ledger={}; observed={}
    for name,b,rubric in k['schedule']:
        p=archive/name; prompt=(p/'BRIEF.md').read_text(); paired=b[0]=='P'; cell='C' if paired else 'A'
        assert ('Scored examples' in prompt)==(rubric=='C') and prompt.startswith(base.rstrip())
        assert ('choose A or B' in prompt)==paired
        assert sha(p/'votes.txt')==seal['files'][name+'/votes.txt']==(archive/'dispatch'/(name+'.sha256')).read_text().split()[0]
        ident=decode(p/'poems.txt',idx,paired)
        assert observed.setdefault(b,ident)==ident
        assert ident==[(s,a) for s,arms in k['books'][b] for a in arms]
        votes=lines(p/'votes.txt'); size=2 if paired else 1
        assert len(votes)*size==120
        for j,row in enumerate(votes,1):
            tokens=row.split(); assert tokens[0]==f'{j:03d}' and len(tokens)==(6 if paired else 3)
            assert not paired or tokens[3] in ('A','B')
            source=ident[(j-1)*size:j*size]
            for i,(s,a) in enumerate(source):
                z=int(tokens[i+1]); cue=tokens[-size+i]; label='AB'[i] if paired else '-'
                assert z in range(3) and re.fullmatch(r'[\u3400-\u9fff]{2,6}',cue) and cue in ts[str(s)][a]
                assert (rubric,cell,s,a) not in tab
                tab[rubric,cell,s,a]=z
                if rubric=='U':
                    book[cell,s,a]=b[1]
                    if paired: side[s,a]=label
                ledger[name,b,rubric,j,label,s,a]=(z,cue,'1','1')
    oldrows=rows(corrected/'ledger.tsv')
    ref={(v['session'],v['book'],v['calibration'],int(v['id']),v['side'],int(v['seed']),v['arm']):(int(v['grade']),v['cue'],v['verbatim'],v['form']) for v in oldrows}
    assert ref==ledger and len(tab)==len(ledger)==len(oldrows)==960
    receipt('archived ballot grades rebuilt and matched 960/960; cues valid.')
    for r,name in [('U','basic'),('C','calibrated')]:
        for cell in 'AC':
            for which in ('both','OFF','ON'):
                hv=Counter(v for (cal,typ,s,a),v in tab.items() if (cal,typ)==(r,cell) and which in ('both',a)); n=sum(hv.values())
                receipt('D108 '+name+' '+cell+' '+which+' '+' '.join(f'grade{j}={hv[j]}/{n} ({hv[j]/n:.2%})' for j in range(3)))
    # D108's allocation: re-derive the stratum labels from the shuffled position, not the key.
    rng=random.Random(k['nonce']); draw=seeds.copy(); rng.shuffle(draw)
    groups=defaultdict(list); checkbook=defaultdict(list)
    for i,s in enumerate(draw):
        p,h,j=i//60,(i//2)%2,i%2
        tag=f'{p}{h}{j}'
        assert k['strata'][str(s)]==tag==book['C',s,'ON']+str(int(side[s,'ON']=='B'))+book['A',s,'ON']
        assert book['C',s,'ON']==book['C',s,'OFF'] and book['A',s,'ON']!=book['A',s,'OFF'] and side[s,'ON']!=side[s,'OFF']
        groups[tag].append(s)
        for a,c in enumerate(('ON','OFF')): checkbook['S'+str(j^a)].append([(s,c)])
        checkbook['P'+str(p)].append([(s,('ON','OFF')[h]),(s,('OFF','ON')[h])])
    for b in ['S0','S1','P0','P1']:
        val=checkbook[b]; rng.shuffle(val)
        assert [x for row in val for x in row]==observed[b]
    order=['S0','S1','P0','P1'];rng.shuffle(order); restore=[]
    for b in order:
        first=rng.getrandbits(1)
        for ui in [first,1-first]: restore.append([f'r{rng.getrandbits(40):010x}',b,'UC'[ui]])
    assert restore==k['schedule'] and len(groups)==8 and all(len(g)==15 for g in groups.values())
    print('D108 nonce replay PASS: all session/order/arm assignments, 8 × 15 strata')
    h=rows(work/'historical.tsv'); out=[]; prefix={}; delta={}
    for s in seeds:
        prefix[s]=shared(*ts[str(s)].values())
        for a in ('OFF','ON'):
            z1,z2=tab['U','A',s,a],tab['U','C',s,a]
            delta[s,a]=int(z2==0)-int(z1==0)
            out.append(list(map(str,[s,a,book['C',s,a],book['A',s,a],side[s,a],prefix[s],z1,z2,delta[s,a]])))
    assert list(h[0])=='seed arm paired_book singleton_book paired_side prefix_han alone pair_choice delta_zero'.split()
    assert [list(x.values()) for x in h]==out
    receipt('historical.tsv '+sha(work/'historical.tsv')); print('verified every field for',len(h),'rows')
    return seeds,tab,delta,book,side,prefix,[sorted(groups[g]) for g in sorted(groups)]


def archive_stats(seeds,tab,d,book,side,prefix,groups):
    print('\nARCHIVAL grade-0 change = paired with choice minus solo; simultaneous bootstrap within groups.')
    # Replicate Random.choices stream by drawing independent uniform indices directly.
    b=20000; rng=random.Random(178108); draws={who:[] for who in ['both','OFF','ON']}
    byseed={s:(d[s,'OFF'],d[s,'ON']) for s in seeds}; blocks=[[byseed[s] for s in group] for group in groups]
    for _ in range(b):
        off=on=0
        for block in blocks:
            for _ in block:
                a,bv=block[math.floor(rng.random()*len(block))]; off+=a; on+=bv
        draws['OFF'].append(off); draws['ON'].append(on); draws['both'].append(off+on)
    receipt('95% seed interval from 20,000 within-stratum draws. Fixed sessions.')
    def select(who): return [(s,a) for s,a in d if who in (a,'both')]
    for who in draws:
        targets=select(who); n=len(targets)
        transitions=Counter((tab['U','A',s,a],tab['U','C',s,a]) for s,a in targets)
        print(who,'raw transition counts A row × C col in 0/1/2 order',[[transitions[i,j] for j in range(3)] for i in range(3)])
        az=sum(v for (i,j),v in transitions.items() if i==0); cz=sum(v for (i,j),v in transitions.items() if j==0)
        cuts=st.quantiles(draws[who],n=40,method='inclusive'); lo=cuts[0]/n; hi=cuts[-1]/n
        receipt(f'{who} A {az}/{n} ({az/n:.2%}) C {cz}/{n} ({cz/n:.2%}) C-A {report((cz-az)/n)} [{report(lo)}, {report(hi)}] pp')
        ups=transitions[0,1]+transitions[0,2]; downs=transitions[1,0]+transitions[2,0]
        receipt(f'0 to nonzero {ups} (0 to 1: {transitions[0,1]} 0 to 2: {transitions[0,2]} ) nonzero to 0 {downs} unchanged zero-status {n-ups-downs} net fewer {ups-downs}')
        obs=[(float(Fraction(g-az,n)),float(Fraction(cz-g,n))) for g in range(n+1)]
        assert all(abs(x+y-(cz-az)/n)<1.e-12 for x,y in obs)
        v,q=zip(*obs); receipt(f'sharp marginal V bounds [{report(min(v))}, {report(max(v))}] Q bounds [{report(min(q))}, {report(max(q))}] pp; V+Q fixed at {report((cz-az)/n)}')
        intersections=defaultdict(list)
        for s,a in targets: intersections[book['C',s,a]+book['A',s,a]].append(d[s,a])
        pts=[mean(vals) for vals in intersections.values()]
        receipt('matched sessions CA '+' '.join(f'{code}:{report(mean(val))}(n={len(val)})' for code,val in sorted(intersections.items()))+f' range [{report(min(pts))}, {report(max(pts))}]')
    double=[s for s in seeds if all(tab['U','A',s,a]==0 for a in ['ON','OFF'])]
    moved=[s for s in double if all(tab['U','C',s,a]>0 for a in ['ON','OFF'])]
    receipt(f'Both sides 0 alone {len(double)}/{len(seeds)} ({len(double)/len(seeds):.2%}) both then above 0 {len(moved)}/{len(double)} ({len(moved)/len(double):.2%})')
    print('both left 0, source seeds',moved)
    med=st.median(prefix.values()); receipt(f'D108 shared Han prefix median {med:.1f} nonrandom, descriptive')
    for flag,name in [(False,'short'),(True,'long')]:
        keep={s for s in seeds if (prefix[s]>=med)==flag}
        receipt(f'{name} seeds {len(keep)} '+' '.join(w+' '+report(mean(d[s,a] for s,a in select(w) if s in keep)) for w in draws)+' pp')
    for bk in ['all','0','1']:
        for w in draws:
            vals=[[d[s,a] for s,a in select(w) if side[s,a]==mark and bk in ('all',book['C',s,a])] for mark in 'AB']
            x,y=map(mean,vals); assert len(vals[0])==len(vals[1])
            receipt(f'book {bk} {w} per side {len(vals[0])} first {report(x)} second {report(y)} first-second {report(x-y)} pp')
    # Conditional null distribution: choose the first-side ON subset within each fixed allocation.
    # Group differences by -1,0,1 then count all assignments by hypergeometric multiplicities.
    cells=defaultdict(Counter); stat=0
    for s in seeds:
        value=d[s,'ON']-d[s,'OFF']; cells[book['C',s,'ON'],book['A',s,'ON']][value]+=1
        stat+=value if side[s,'ON']=='A' else -value
    laws=[]
    for cell,c in sorted(cells.items()):
        a,z,bv=c[-1],c[0],c[1]; assert a+z+bv==30
        poly=Counter()
        for m in range(a+1):
            for p in range(bv+1):
                u=15-m-p
                if 0<=u<=z: poly[2*(p-m)-(bv-a)]+=math.comb(a,m)*math.comb(bv,p)*math.comb(z,u)
        assert sum(poly.values())==math.comb(30,15)
        laws.append(poly)
        print('side conditional stratum',cell,'ON minus OFF -1/0/+1 counts',a,z,bv)
    allways=math.comb(30,15)**len(laws)
    # Count non-extreme combinations; use a partial sum lookup in the final group.
    center=0
    for triplet in it.product(*(law.items() for law in laws[:-1])):
        mid=sum(x for x,n in triplet); factor=math.prod(n for x,n in triplet)
        center+=factor*sum(laws[-1][t-mid] for t in range(1-abs(stat),abs(stat)))
    tail=allways-center
    receipt(f'Exact sum statistic {stat}/{len(seeds)} = {report(stat/len(seeds))} pp; p={tail/allways:.6f} ({tail}/{allways})')


def numeric_map():
    print('\nD178 numeric audit — source output line numbers; repeated tokens grouped by literal')
    for name in ['brief.md','index_line.txt']:
        t=(work/name).read_text()
        if name=='brief.md':
            assert t.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D178')
            assert re.findall(r'^## (.*)$',t,re.M)==['Verified','What it means','Open questions']
        else: assert len(t.splitlines())==1
        tokens=re.findall(r'D?[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?%?',t)
        print(name,len(tokens),'tokens counting repetitions')
        for token in dict.fromkeys(tokens):
            hits=[str(i) for i,x in enumerate(runlog.splitlines(),1) if token in x]
            assert hits,(name,token)
            print(' ',token,'→',','.join(hits[:8]))
    print('All numeric strings in the original brief and index found. Context verified by independent tables above.')

if __name__=='__main__':
    with (here/'output.txt').open('w') as out, redirect_stdout(out):
        check_frozen(); base=check_new(); data=reconstruct_old(base); archive_stats(*data); numeric_map()
        assert sha(model)==expected
        print('End weights',sha(model)); print('INDEPENDENT CHECKS PASS. D178 panel remains BLOCKED, not a null.')
    print((here/'output.txt').read_text(),end='')
