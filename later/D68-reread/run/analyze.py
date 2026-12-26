"""D68-reread | After lock only. dpy anchor.py once, then dpy analyze.py.

All scores are externally written (judgments-*.txt); no scoring model here.
To audit the randomization, this script replays the sealed key, never rerolls a sheet.
"""
import sys
sys.dont_write_bytecode=True
import csv, gzip, io, json, math, statistics, collections as co
from contextlib import redirect_stdout
from pathlib import Path
import torch
from blind import (ARMS, LAB, WEIGHT, TARGET, SRC, COR, OLD, N, NB, BATCH,
                   marks, make, asbytes, sha, digest, display, first)
from anchor import FORK, EXPECT, inputs

torch.set_num_threads(1)
torch.set_grad_enabled(False)
assert torch.get_num_threads()==1
COMMIT='a5c26066569f4e2423c914eb5392dc3d3291b88a6d6c050bcafa3374ee2027bb'
JLOCK='23d8eb31e69d437bfed3f0105d8491f7d51f4554855ddba96da4e646b93bce99'
SSRC='bd7a79eb63401424d8c76f2c0a44ac0ce7d8aaa568e1012fd335720077dc25e9'
F='fork'; S='stock'; Z=statistics.NormalDist().inv_cdf(.975)

def read(p): return json.loads(Path(p).read_text())
def interval(lo,hi): return f'[{lo:+.4f}, {hi:+.4f}]'
def diffstring(d,lo,hi): return f'{d:+.4f} {interval(lo,hi)} = {d*100:+.2f} pp [{lo*100:+.2f}, {hi*100:+.2f}]'
def ratio(n,d): return f'{n}/{d} ({n/d:.4f}; {100*n/d:.2f}%)'
def eligible_keys(es): return {(s,a):ts[j] for s,ts in es for j,a in enumerate(ARMS)}

def check_locks():
    assert sha('lock.json')==JLOCK
    lock=read('lock.json'); info=read('construction.json')
    assert sha('construction.json')==lock['commit']
    assert sha('PREREG.md')==lock['prereg']==info['prereg']==COMMIT
    assert sha('blind.py')==info['blind'] and sha('sheet.txt')==info['sheet']
    ratings,files=marks(True)
    assert files==lock['files'] and asbytes(ratings)==Path('ratings.json').read_bytes() and sha('ratings.json')==lock['marks']
    assert len(ratings)==N==info['count'] and len(files)==NB
    assert sha('key.json')==info['key']
    assert sha(WEIGHT)==TARGET==info['weights'] and sha(FORK)==EXPECT
    print('D68-reread | Daughter EIM-1 (daughter-eim1) | runner-astra vs original Opus | source runs/'+SRC.name)
    print('Registration SHA256',COMMIT,'\nConstruction',info['date'],'sha256',lock['commit'])
    print('Lock',lock['date'],'sha256',JLOCK)
    for p in ['blind.py','sheet.txt','key.json','ratings.json','analyze.py']: print(p,sha(p))
    print('weights at construction',TARGET,'fork at post-lock replay',EXPECT)
    print('LOCK PASS: 20 judgment files, 480/480 IDs, marks, verbatim witnesses and guesses; ID order and sheet checked.')
    print('Procedure note: ID 084 witness-only transcription correction before lock; no mark/guess change. No prereg deviations.')
    print('General cat/ghost context known; edit list, arms, old marks, prior result withheld until lock. Batch-end guesses before final lock.')
    prior=(SRC/'output-stage1.txt').read_text(); check=(SRC/'verify.txt').read_text()
    assert check.strip().endswith('ALL PASS') and 'exit 0' in prior
    assert [sha(p) for p in COR]==info['corpus']
    for p in COR:
        assert any(str(p.name) in ln and sha(p) in ln for ln in prior.splitlines())
        print(p.name,sha(p),'matches D68 output-stage1.txt')
    eligible=first(); key=read('key.json')
    kb,sb=make(key['random_seed'],eligible)
    assert kb==Path('key.json').read_bytes() and sb==Path('sheet.txt').read_bytes()
    print('PASS randomization replay seed',key['random_seed'])
    print('D68: ~ + 80 draws at T=0.85; 40,000 per arm; seeds 68000001..68040000; divergence within first 40 draws.')
    print(f'Chosen first {N} such seeds: {eligible[0][0]}..{eligible[-1][0]}; overlap through {eligible[OLD-1][0]}; extension from {eligible[OLD][0]}.')
    anchor=read('anchor.json')
    assert anchor['inputs']==inputs() and anchor['start']>=lock['date'] and anchor['matched']==2*N
    rt=''.join(f'{seed}\t{arm}\t{digest(t.encode())}\n' for (seed,arm),t in eligible_keys(eligible).items())
    assert rt==Path('regenerated.tsv').read_text() and sha('regenerated.tsv')==anchor['replay']
    assert sha('poem.txt')==anchor['ritual'] and Path('poem.txt').read_text().split('\n',1)[1].strip() in (SRC/'poem.txt').read_text()
    print('PASS separate dpy anchor.py',anchor['start'],anchor['end'],'torch',anchor['torch'],'threads',anchor['threads'])
    print('Stock and fork generate() replayed',f'{len(eligible)}/{N} per arm; {len(rt.splitlines())}/{2*N} texts total. SHA256 of per-text digest ledger',anchor['replay'])
    print('Both weight hashes fixed through replay; bias only, 128 rows × 16 columns as designed:',anchor['edit'])
    print('Stock ritual seed 20261225 matches D68; poem.txt sha256',anchor['ritual'])
    rows=[]
    for label,rating,(i,t) in zip(key['rows'],ratings,[ln.split(' ',1) for ln in sb.decode().splitlines()],strict=True):
        assert label['n']==rating['n']==int(i)
        row=label|rating|{'text':t}
        assert row['batch']==(row['n']-1)//BATCH+1
        rows.append(row)
    assert len(set(r['seed'] for r in rows))==N==len(set(r['text'] for r in rows))
    for b in range(1,NB+1):
        for a in ARMS:
            for c,n in [('overlap',3),('extension',9)]:
                assert sum((r['batch'],r['arm'],r['cohort'])==(b,a,c) for r in rows)==n
    print('PASS 480 distinct poems, 480 distinct seeds, 0 twins; 20 batches of 24, 12/arm in every batch (3 overlap, 9 extension).')
    return eligible,rows,set(anchor['edit'])

def source(eligible,rows):
    print('\nORIGINAL D68 B3 | paired, 120 seeds, both versions; NOT an independent-arm interval')
    registered=(SRC/'PREREG.md').read_text(); txt=(SRC/'output.txt').read_text()
    assert sha(SRC/'sheet-key.tsv')==SSRC
    for p in ['sheet.txt','ratings.txt','guesses.txt']:
        h=sha(SRC/p);assert h in registered and h in txt
        print('source lock',p,h)
    print('D68 sheet-key.tsv',SSRC,'output.txt',sha(SRC/'output.txt'))
    assert 'original weights sha256 unchanged at the end: OK' in txt
    assert all(a+': these poems stand in the saved corpus: OK' in txt for a in ARMS)
    raw=eligible_keys(eligible[:OLD]); original={}; oldsheet=[]
    with (SRC/'sheet-key.tsv').open() as f:
        tab=list(csv.DictReader(f,delimiter='\t'))
    rm=(SRC/'ratings.txt').read_text().splitlines(); gm=(SRC/'guesses.txt').read_text().splitlines()
    for i,(d,m,g) in enumerate(zip(tab,rm,gm,strict=True),1):
        assert int(d['number'])==i and int(d['mark']) in range(3) and d['guess'] in ['F','S']
        k=(int(d['seed']),ARMS[LAB.index(d['label'])]);assert k in raw and k not in original
        t=display(raw[k]); oldsheet.append(f'#{i}\n{t}\n\n')
        assert m.split()==[str(i),d['mark'],t[1:3]] and g.split()==[str(i),d['guess']]
        original[k]=dict(old_n=i,old_mark=int(d['mark']),old_guess=d['guess'],text=t)
    assert ''.join(oldsheet)==(SRC/'sheet.txt').read_text() and original.keys()==raw.keys()
    for r in rows:
        k=(r['seed'],r['arm']); assert (k in original)==(r['cohort']=='overlap')
        if k in original:
            assert r['text']==original[k]['text']; r.update(original[k])
    print('PASS source joins: all 240 texts, seeds, ratings, guesses, both twins of first 120; 120/120 identical-text overlap; 360 disjoint extension seeds.')
    old={a:[original[s,a]['old_mark'] for s,_ in eligible[:OLD]] for a in ARMS}
    for a,x in old.items():
        print('original',a,'marks 0/1/2',counts(x),'read well',ratio(x.count(2),len(x)))
        assert f'{a:5s}  2: {x.count(2)}  1: {x.count(1)}  0: {x.count(0)}' in txt
    d=torch.tensor([int(f==2)-int(s==2) for f,s in zip(old[F],old[S])],dtype=torch.double)
    # Replay same seed-draw stream as D68 without its matrix-count implementation.
    gen=torch.Generator().manual_seed(20261225+4)
    draws=torch.cat([torch.randint(OLD,(100,OLD),generator=gen) for _ in range(20)])
    bs=d[draws].mean(1); lo,hi=torch.quantile(bs,torch.tensor([.025,.975],dtype=torch.double)).tolist()
    est=d.mean().item(); ref=f'fork minus stock: reads well {est:+.3f} [{lo:+.3f}, {hi:+.3f}]'
    assert ref in txt and f'B3 reads well, lower end above -0.15: {lo>-.15}' in txt
    print('PASS original 2,000 paired bootstrap:',ref,'B3',lo>-.15,'(original PARTIALLY SUPPORTED; failed to establish bound)')
    print('original contrast',diffstring(est,lo,hi))
    right=sum(r['old_guess']==a[0].upper() for (_,a),r in original.items())
    assert f'arm guessed right for {right} of {len(original)}' in txt
    print('original guesses',ratio(right,len(original)))
    for h in [0,1]:
        half=[(a,r) for (_,a),r in original.items() if (r['old_n']-1)//OLD==h]
        print('original half',h+1,'read well',ratio(sum(r['old_mark']==2 for _,r in half),len(half)),'fork shown',sum(a==F for a,r in half))
    return est

def wilson(k,n):
    p=k/n; mid=(p+Z*Z/(2*n))/(1+Z*Z/n)
    rad=Z*math.sqrt(p*(1-p)/n+Z*Z/(4*n*n))/(1+Z*Z/n)
    return mid-rad,mid+rad

def newcombe(kf,nf,ks,ns):
    a=kf/nf; b=ks/ns
    l1,u1=wilson(kf,nf);l2,u2=wilson(ks,ns)
    return a-b,a-b-math.hypot(a-l1,u2-b),a-b+math.hypot(u1-a,b-l2)

def call(lo,hi): return 'SUPPORTED' if lo>-.15 else ('REFUTED' if hi<-.15 else 'INCONCLUSIVE')
def counts(a):return '/'.join(str(a.count(i)) for i in range(3))
def split(rows,field='mark'):return [[r[field] for r in rows if r['arm']==a] for a in [F,S]]
def rates(title,rows,field='mark'):
    f,s=split(rows,field)
    print(title,'n =',len(rows),'total 2',ratio((f+s).count(2),len(rows)))
    for a,x in [(F,f),(S,s)]: print(' ',a,'0/1/2',counts(x),'reads well',ratio(x.count(2),len(x)),'mean',f'{statistics.mean(x):.4f}')
    d,l,u=newcombe(f.count(2),len(f),s.count(2),len(s)); print('  F-S',diffstring(d,l,u))
    return d,l,u

def power(n):
    def pmf(p): return [math.comb(n,i)*p**i*(1-p)**(n-i) for i in range(n+1)]
    ps=pmf(.35);pfvals=[.35,.32,.20,.15]
    thresholds=[(s,f) for s in range(n+1) for f in range(n+1) if newcombe(f,n,s,n)[1]>-.15]
    for pf in pfvals:
        pp=pmf(pf); result=math.fsum(ps[s]*pp[f] for s,f in thresholds)
        print(f'  n/arm={n}  stock .35  fork {pf:.2f}  P(clear B3)={result:.5f} ({result*100:.2f}%)')

def agreement(rows):
    tab=[[0]*3 for _ in range(3)]
    for r in rows: tab[r['old_mark']][r['mark']]+=1
    n=len(rows); print('same-text 3x3 (rows Opus 0/1/2; columns Astra 0/1/2)')
    for i,line in enumerate(tab):print(' ',i,':',*line)
    def kappa(binary):
        dis=lambda i,j: int((i==2)!=(j==2)) if binary else abs(i-j)
        obs=exp=exact=0
        for i in range(3):
            for j in range(3):
                dist=dis(i,j)
                obs+=tab[i][j]*dist;exact+=tab[i][j]*int(dist==0)
                exp+=sum(tab[i])*sum(t[j] for t in tab)*dist
        k=1-n*obs/exp if exp else math.nan
        print(('  binary' if binary else '  ordinal'),'agreement',ratio(exact,n),('Cohen kappa' if binary else 'linear-weighted kappa'),f'{k:.4f}')
    kappa(False);kappa(True)
    for who in [None,F,S]:
        sub=[r for r in rows if not who or r['arm']==who]
        cells=[sum((r['old_mark']==2,r['mark']==2)==(a,b) for r in sub) for a,b in [(1,1),(1,0),(0,1),(0,0)]]
        print('  top mark',who or 'both arms','both / Opus only / Astra only / neither:',*cells)

def bootstrap(rows):
    # Fixed cell sizes; order 1..20, overlap then extension, fork then stock.
    reps=20000; rng=torch.Generator().manual_seed(681224)
    sumdif=torch.zeros(reps,3,dtype=torch.int64)
    for b in range(1,NB+1):
        for j,c in enumerate(['overlap','extension']):
            for a,sign in [(F,1),(S,-1)]:
                cell=[r for r in rows if (r['batch'],r['cohort'],r['arm'])==(b,c,a)]
                idx=torch.randint(len(cell),(reps,len(cell)),generator=rng)
                read2=lambda field:torch.tensor([int(r[field]==2) for r in cell])[idx].sum(1)
                sumdif[:,j]+=sign*read2('mark')
                if j==0:sumdif[:,2]+=sign*read2('old_mark')
    ov,ext,ref=sumdif.T
    print('Stratified bootstrap: 20,000 draws, seed 681224. Sensitivity only; tiny within-cell samples.')
    for label,h,size in [('all',ov+ext,N),('overlap',ov,OLD),('extension',ext,N-OLD),('Opus same texts',ref,OLD),('Astra minus Opus contrast',ov-ref,OLD)]:
        lo,hi=torch.quantile(h.double()/(size//2),torch.tensor([.025,.975],dtype=torch.double)).tolist()
        print(' ',label,'95% CI',interval(lo,hi),f'[{lo*100:+.2f}, {hi*100:+.2f}] pp')

def correct(r):return int(r['guess']==r['arm'][0].upper())
def conditional_test(rows):
    # Uniform fork assignment conditional on cohort-by-batch membership.
    # If g guesses F and k of those are F, n/2-g+k stock guesses are right.
    hist={0:1}; total=1
    cells=co.defaultdict(list)
    for r in rows: cells[r['batch'],r['cohort']].append(r)
    for cell in cells.values():
        n=len(cell); m=n//2; g=sum(r['guess']=='F' for r in cell)
        assert m==sum(r['arm']==F for r in cell) and n==2*m
        ways={m-g+2*k:math.comb(g,k)*math.comb(n-g,m-k) for k in range(max(0,g-m),min(m,g)+1)}
        assert sum(ways.values())==math.comb(n,m)
        nh=co.Counter()
        for i,a in hist.items():
            for j,b in ways.items():nh[i+j]+=a*b
        hist=nh;total*=math.comb(n,m)
    assert sum(hist.values())==total and sum(i*v for i,v in hist.items())*2==len(rows)*total
    hit=sum(map(correct,rows));dist=abs(2*hit-len(rows))
    p=sum(v for i,v in hist.items() if abs(2*i-len(rows))>=dist)/total
    return hit,p

def guesses(rows):
    print('\nBLIND DIAGNOSTIC (not an adjustment): conditional exact two-sided assignment test within 40 cohort x batch cells.')
    for label,part in [('all',rows),('half 1',rows[:N//2]),('half 2',rows[N//2:])]:
        h,p=conditional_test(part)
        print(label,'hit',ratio(h,len(part)),'called F',sum(r['guess']=='F' for r in part),f'p={p:.6f}',f'flag p<.05: {p<.05}')
        for a in [F,S]:
            sub=[r for r in part if r['arm']==a]
            print(' ',a,'correct',ratio(sum(map(correct,sub)),len(sub)))

def extra(rows,ed,eligible):
    print('\nEXPLORATORY AFTER LOCK: no weight in the registered verdict.')
    hits={a:sum(bool(ed.intersection(r['text'])) for r in rows if r['arm']==a) for a in ARMS}
    print('Post-lock oracle, predict fork iff ANY edit character present. F with edit',hits[F],'S with edit',hits[S],'correct',ratio(hits[F]+N//2-hits[S],N))
    print('All 480 seed pairs first split on an edit in fork:',sum(next(t for s,t in zip(*ts) if s!=t) in ed for _,ts in eligible))
    for a in [F,S]:
        for g in ['F','S']:
            part=[r for r in rows if r['arm']==a and r['guess']==g]
            print(a,'guessed',g,'read well',ratio(sum(r['mark']==2 for r in part),len(part)))
    # Sensitivity to the one concrete cue the earlier research context could have supplied.
    cat=[r for r in rows if '貓' in r['text']]
    print('貓 clue: n',len(cat),'fork',sum(r['arm']==F for r in cat),'called fork',sum(r['guess']=='F' for r in cat))
    noc=[r for r in rows if '貓' not in r['text']]
    print('No-cat guesses right',ratio(sum(map(correct,noc)),len(noc)),'(descriptive only)')
    rates('No-cat (post-treatment filter, not causal)',noc)
    # Count divergences, not ratings, in the saved D68 universe.
    bins=co.Counter()
    with gzip.open(COR[0],'rt') as s,gzip.open(COR[1],'rt') as f:
        for a,b in zip(s,f,strict=True):
            x,y=json.loads(a)['text'],json.loads(b)['text']
            bins['equal' if x==y else 'early' if x[:41]!=y[:41] else 'late']+=1
    print('D68 frame (40,000 seeds):')
    for k in ['early','late','equal']: print(' ',k,ratio(bins[k],sum(bins.values())))
    print('By new 24-poem batch: #, reads well total, fork, stock, correct guesses')
    for b in range(1,NB+1):
        part=[r for r in rows if r['batch']==b];f,s=split(part)
        print(b,(f+s).count(2),f.count(2),s.count(2),sum(map(correct,part)))
    # Grounded illustrations, selected by first blind ID in each cell, not evidence for a rate.
    print('First overlap ID per old/new cell in blind order; source label after lock; layout from blind sheet')
    seen=set()
    for r in rows:
        if 'old_mark' not in r: continue
        cell=(r['old_mark'],r['mark'])
        if cell in seen: continue
        seen.add(cell); print(f"  Opus {cell[0]} Astra {cell[1]} #{r['n']:03} {r['arm']} {r['seed']} {r['text']}")

def earlier_attempt(rows):
    # A distinct, unfinished campaign attempt, not our source reader. No pooling.
    # Seen only after lock. Recount its main rows and join exact shared texts.
    path=Path('../20261225-burn-D68-reread.cut1')
    if not (path/'joined.tsv').exists():
        print('Exploratory prior-attempt check unavailable: sibling .cut1 directory absent.')
        return
    print('\nEXPLORATORY context from earlier attempt',path.name,'(not the registered comparator)')
    print('joined.tsv sha256',sha(path/'joined.tsv'))
    assert sha(path/'joined.tsv')=='356f7f2a7a34d4d200b58253c6e1220de28b546f65f6e1a81116ccd7541fef97'
    with (path/'joined.tsv').open() as file:
        prev=[r for r in csv.DictReader(file,delimiter='\t') if r['raw']!='']
    assert len(prev)==len(set(r['seed'] for r in prev))==480
    assert sorted(int(r['rawid']) for r in prev)==list(range(1,481))
    priorout=(path/'output.txt').read_text()
    assert 'LOCKS PASS' in priorout and 'shield intersection 12' in priorout
    print('Previous exposed reader: 12 edits among prior cues, main masked then intact pass; not independent evidence.')
    for field in ['shield','raw']:
        f,s=split(prev,field)
        i,j=f.count('2'),s.count('2')
        assert f'good={i}/{len(f)}' in priorout and f'good={j}/{len(s)}' in priorout
        print(f'  prior {field}: fork {i}/{len(f)}, stock {j}/{len(s)}',diffstring(*newcombe(i,len(f),j,len(s))))
    mine={(r['seed'],r['arm']):r for r in rows}
    pairs=[(r,mine[int(r['seed']),r['arm']]) for r in prev if (int(r['seed']),r['arm']) in mine]
    assert all(i['text']==j['text'] for i,j in pairs)
    print('Earlier intact vs this reading: same seeds',len(set(int(r['seed']) for r in prev)&set(r['seed'] for r in rows)),'same poems',len(pairs))
    for arm in [F,S]:
        same=[(i,j) for i,j in pairs if i['arm']==arm]
        print(' ',arm,'n',len(same),'top grade prior',sum(i['raw']=='2' for i,j in same),'now',sum(j['mark']==2 for i,j in same))
    print('No causal attribution to masking, advance cues, rereading, choice of poems, or reader calibration.')

def main():
    es,rows,ed=check_locks();old=source(es,rows)
    print('\nNEW READING | 2 reads well, 1 almost, 0 broken (D68 via D24). Newcombe 95% independent proportion difference; F=fork S=stock.')
    print('Registered bound: lower > -0.15 (-15 pp), not equality/nonzero difference.')
    ov=[r for r in rows if r['cohort']=='overlap']; ex=[r for r in rows if r['cohort']=='extension']
    d,l,u=rates('PRIMARY Astra',rows); print('B3 bound',call(l,u))
    a=rates('Astra overlap',ov)[0]; rates('Astra extension',ex)
    for i,sub in enumerate([rows[:N//2],rows[N//2:]],1):rates('Astra half '+str(i),sub)
    print('\nREADER COMPARISON | exact same 120 poems')
    o=rates('Opus rerestricted to same texts',ov,'old_mark')[0]
    print(f'Opus subset minus Opus paired point = {o-old:+.4f} ({100*(o-old):+.2f} pp)')
    print(f'Astra minus Opus contrast on shared texts = {a-o:+.4f} ({100*(a-o):+.2f} pp)')
    print('Same texts total Opus vs Astra:',ratio(sum(r['old_mark']==2 for r in ov),OLD),ratio(sum(r['mark']==2 for r in ov),OLD))
    agreement(ov);bootstrap(rows);guesses(rows)
    print('\nPOWER under independent binomials (exact sum, model approximation)')
    for n in [N//2,OLD//2]:power(n)
    extra(rows,ed,es);earlier_attempt(rows)
    with Path('comparison.tsv').open('w',newline='') as f:
        w=csv.DictWriter(f,['n','batch','cohort','seed','arm','mark','witness','guess','old_n','old_mark','old_guess','text'],delimiter='\t',lineterminator='\n')
        w.writeheader();w.writerows(rows)
    print('comparison.tsv',sha('comparison.tsv'))
    assert sha(WEIGHT)==TARGET and sha(FORK)==EXPECT and sha('lock.json')==JLOCK
    print('END PASS | untouched stock',sha(WEIGHT),'unchanged fork',sha(FORK))

if __name__=='__main__':
    out=io.StringIO()
    with redirect_stdout(out):main()
    Path('output.txt').write_text(out.getvalue())
    print(out.getvalue(),end='')
