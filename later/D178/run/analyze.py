"""D178: dpy analyze.py in the run directory. With no new ballots, produces only design
checks, historical analysis and a BLOCKED verdict. Starts no reader; no API or model calls.
For authorized later intake see HANDOFF.md. Standard library only.
"""
import sys
sys.dont_write_bytecode=True
import math, re, csv, statistics, itertools, random, contextlib, io, os
from collections import Counter,defaultdict
from pathlib import Path
from prepare import (OLD,OLDV,W,H,TASK,OM,OS,OL,PRE,CARD,SEEDS,ALL,ARMS,CONDITIONS,BOOKS,
                     sha,read,loadj,js,checkbase,design,prompt,base,sheet)
MAN='b70ee5e4963baf327e9c4be8bc4063b9daaf109426e708a8a83f278ff4e32eb9'
B=20000
AR=('both','OFF','ON')
CUTS={'visibility G-A':{'G':1,'A':-1},'announcement C-G':{'C':1,'G':-1},
      'generic U-A':{'U':1,'A':-1},'related G-U':{'G':1,'U':-1},
      'combined C-A':{'C':1,'A':-1},'announcement minus visibility':{'C':1,'A':1,'G':-2}}

def put(f,t):
    # Only derived outputs in this run. No changes to preregistration, sheets or ballots.
    p=Path(f); tmp=Path('.'+p.name+'.new'); tmp.write_text(t,encoding='utf8'); os.replace(tmp,p)
def pct(x,n): return f'{x}/{n} ({100*x/n:.2f}%)'
def pp(x): return f'{100*x:+.2f}'
def interval(lo,hi): return f'[{pp(lo)}, {pp(hi)}]'
def avg(v): return statistics.mean(list(v))
def prefix(a,b):
    u,v=(re.sub('[^\u3400-\u9fff]','',s) for s in (a,b))
    return sum(1 for _ in itertools.takewhile(lambda x:x[0]==x[1],zip(u,v)))
def nzero(grades,ids): return sum(grades[x]==0 for x in ids)
def records(ids,arm): return sorted(t for t in ids if arm=='both' or t[1]==arm)
def counts(g,ids):
    n=len(ids); h=Counter(g[t] for t in ids); assert sum(h.values())==n and set(h)<={0,1,2}
    return ' '.join(f'grade{j}='+pct(h[j],n) for j in range(3))

def validate():
    checkbase(); assert sha('manifest.json')==MAN
    m=loadj('manifest.json'); assert m['task_sha']==TASK
    assert m['weights_start']==m['weights_end']==sha(W)==H
    assert m['threads']==1 and m['device']=='cpu' and m['on_mass']>m['off_mass']==0
    assert m['anchor_matched']==2 and m['anchor_sha']==sha(OLD/'texts.json')
    assert all(sha(f)==h for f,h in m['inputs'].items())
    assert m['sampler_sha']==sha(W.parents[2]/'daughter.py')
    k=loadj('key.json'); text=loadj('texts.json'); books=k['books']
    assert set(text)==set(map(str,SEEDS)) and all(set(t)==set(ARMS) for t in text.values())
    assert k==design(k['nonce']) and sorted(b for n,b in k['schedule'])==sorted(BOOKS)
    assert read('order.txt').splitlines()==[n for n,b in k['schedule']]
    assert sorted(f.name for f in Path('sessions').iterdir())==sorted(n for n,b in k['schedule'])
    fresh=[text[str(s)][a] for s,a in ALL]
    old=loadj(OLD/'texts.json'); archive={w for p in old.values() for w in p.values()}
    assert not set(old).intersection(text)
    assert all(len(t)==81 and t.startswith('~') and '＊' not in t and '\n' not in t for t in fresh)
    print('D178 | Daughter EIM-1 | design validation and independent D108 archive analysis')
    print('PREREG.md',PRE,'analyze.py',sha('analyze.py'))
    print('D178.md at preparation',TASK,'manifest.json',MAN,'input hashes verified',len(m['inputs']))
    print('weights SHA256 start',m['weights_start']); print('generation',m['start'],'locked',m['locked'],'torch',m['torch'])
    print('CPU threads=1; D108 anchor seed',m['anchor_seed'],'matched',str(m['anchor_matched'])+'/2; cached upstream equal',m['cached_equal'],'probe copy ON/OFF',m['on_mass'],m['off_mass'])
    print('Fresh ~ + 80 draws, temperature 0.85, all seeds',min(SEEDS),'to',max(SEEDS),'n=',len(SEEDS),'targets',len(fresh),'distinct',len(set(fresh)),'exact overlaps D108',len(set(fresh)&archive))
    print('Date poem 20261227 held out, sha256',sha('poem.txt'))
    print('A=individual rows G=sibling grades C=sibling grades + forced choice U=unrelated grades')
    membership={}; sides={}; armrows={}; prefixes=defaultdict(list); cues=0; repeats=0
    for n,b in k['schedule']:
        c=b[0]; folder=Path('sessions')/n; rows=books[b]
        assert set(f.name for f in folder.iterdir())<= {'BRIEF.md','poems.txt','votes.txt'}
        assert read(folder/'BRIEF.md')==prompt(c) and read(folder/'poems.txt')==sheet(rows,text)
        assert ('choose A or B' in prompt(c))==(c=='C') and base() in prompt(c)
        assert len(rows)==(120 if c=='A' else 60)
        ids=[tuple(t) for row in rows for t in row]; membership[b]=set(ids)
        assert len(ids)==len(set(ids))==120 and Counter(a for s,a in ids)=={'OFF':60,'ON':60}
        words={text[str(s)][a] for s,a in ids}; repeats+=len(ids)-len(words); assert len(words)==120
        assert len({s for s,a in ids})==(120 if c in 'AU' else 60)
        if c in 'GCU':
            assert Counter(row[0][1] for row in rows)=={'OFF':30,'ON':30}
            for (s,a),(t,d) in rows:
                assert (s==t)==(c!='U') and a!=d
                sides[c,s,a]=0; sides[c,t,d]=1
                prefixes[c].append(prefix(text[str(s)][a],text[str(t)][d]))
        armrows[b]=Counter(a for s,a in ids); cues+=len(ids)
        print(' slot',n,b,'poems',len(ids),'OFF',armrows[b]['OFF'],'ON',armrows[b]['ON'],'unique seeds',len({s for s,a in ids}),'OFF first/second',('30/30' if c!='A' else 'NA'))
    for c in CONDITIONS:
        assert not membership[c+'0'] & membership[c+'1']
        assert membership[c+'0'] | membership[c+'1']==set(ALL)
    for j in '01':
        assert membership['A'+j]==membership['U'+j] and books['G'+j]==books['C'+j]
    assert all(sides['C',s,a]==sides['G',s,a]==sides['U',s,a] for s,a in ALL)
    assert Counter((p,h) for p,h,x,y in k['dyads'])==Counter({i:15 for i in itertools.product(range(2),repeat=2)})
    for p,h,x,y in k['dyads']:
        assert all((s,a) in membership[f'G{p}'] for s in (x,y) for a in ARMS)
        assert [[x,ARMS[h]],[y,ARMS[1-h]]] in books['U0'] and [[y,ARMS[h]],[x,ARMS[1-h]]] in books['U1']
    print('PASS: 8 slots; 2 per condition, each 120 poems + 120 cues; paired OFF first/second 30/30; exact G/C order; U/A same pools; repetitions in session',repeats)
    print('All targets occur once per condition:',len(ALL),'per condition;',cues,'planned marks/cues;',sum(len(books[b]) for b in ('C0','C1')),'planned choices;',len(k['dyads']),'dyads')
    assert prefixes['G'] and sorted(prefixes['G'])==sorted(prefixes['C'])
    for c in 'GU':
        x=prefixes[c]; print('Manipulation',c,'shared initial Han (delete non-Han) mean %.3f median %.1f; >=1'% (avg(x),statistics.median(x)),pct(sum(v>0 for v in x),len(x)),'>=4',pct(sum(v>=4 for v in x),len(x)))
    print('Planning only: two-sided normal 5% test, 80% power, discordance 40%, per arm. Session SD 5 pp assumes 2 independent sessions in each condition, no covariance.')
    z=statistics.NormalDist().inv_cdf(.975)+statistics.NormalDist().inv_cdf(.8)
    for n in (120,60):
        print(f' independent units {n}, approximate detectable shift {100*z*math.sqrt(.4/n):.2f} pp; plus session SD {100*z*math.sqrt(.4/n+.05**2):.2f} pp')
    return k,text

def parse(lines,rows,c,text):
    # C: only verify the choice field is present and well-formed. Never retain its value.
    if len(lines)!=len(rows): raise ValueError('missing/extra lines')
    g={}; issues=0
    for i,(line,row) in enumerate(zip(lines,rows,strict=True),1):
        v=line.split(); arity=1 if c=='A' else 2
        if len(row)!=arity or len(v)!=1+2*arity+int(c=='C') or v[0]!=f'{i:03d}': raise ValueError('ID or row shape')
        if c=='C' and v[3] not in ('A','B'): raise ValueError('missing forced choice')
        for j,(s,a) in enumerate(row):
            if v[1+j] not in ('0','1','2') or (s,a) in g: raise ValueError('grade/duplicate')
            cue=v[-arity+j]; issues+=int(cue not in text[str(s)][a] or not re.fullmatch('[\u3400-\u9fff]{2,6}',cue))
            g[s,a]=int(v[1+j])
    return g,issues

def bootstrap(features,strata,seed):
    # rows: equally weighted independent clusters; columns: crossed contrasts.
    keys=list(features); n=len(keys); tags=sorted(set(strata.values()))
    groups=[[i for i,k in enumerate(keys) if strata[k]==tag] for tag in tags]
    assert set(features)==set(strata) and all(groups)
    cols=list(zip(*(features[k] for k in keys),strict=True)); sims=[[] for _ in cols]; rng=random.Random(seed)
    for _ in range(B):
        sample=[i for g in groups for i in rng.choices(g,k=len(g))]
        for c,l in zip(cols,sims): l.append(sum(map(c.__getitem__,sample))/n)
    res=[]
    for c,l in zip(cols,sims):
        l.sort()
        def quant(p):
            w=p*(B-1); i=int(w); return l[i]+(w-i)*(l[i+1]-l[i])
        res.append((avg(c),quant(.025),quant(.975)))
    return res

def overlap(grades,bookid,ids,weights,arm):
    # Keep only the same exact poems across all selected whole sessions.
    values=[]; labels=[]; names=list(weights)
    for which in itertools.product('01',repeat=len(names)):
        keep=[t for t in records(ids,arm) if all(bookid[c][t]==b for c,b in zip(names,which))]
        if keep:
            val=sum(weights[c]*nzero(grades[c],keep) for c in names)/len(keep)
            labels.append(''.join(which)+':'+pp(val)+f'(n={len(keep)})'); values.append(val)
    assert values
    return values,(''.join(names)+' '+' '.join(labels)+' range '+interval(min(values),max(values)))

def load_archive():
    # The corrected D108-v ballot ledger is byte-identical. Check the original seals and reconstruct grades.
    print('\nARCHIVE ONLY — D108. Here U in the original ledger meant basic, not unrelated. S becomes A; P becomes C.')
    assert sha(OLDV/'brief.md')=='70055b8ceaeb6a4e62fab45ba3eed979442960e41dbd366550a2c39187d21587'
    assert sha(OLDV/'ledger.tsv')==sha(OLD/'ledger.tsv')==OL
    ma=loadj(OLD/'manifest.json'); seal=loadj(OLD/'seal.json')
    assert seal['manifest']==OM and seal['returned']==seal['launched']
    for f,h in ma['inputs'].items(): assert sha(OLD/f)==h
    k=loadj(OLD/'key.json'); text=loadj(OLD/'texts.json'); seeds=sorted(map(int,text))
    assert seeds==list(range(810812001,810812121))
    ids=list(itertools.product(seeds,ARMS)); result={}; tally={}; bookid={c:{} for c in 'AC'}; side={}
    assert [n for n,b,r in k['schedule']]==seal['returned']
    for n,b,r in k['schedule']:
        c='A' if b[0]=='S' else 'C'; sub=Path(n)/'votes.txt'; source=OLD/sub
        assert sha(source)==seal['files'][str(sub)]
        rows=[[[s,a] for a in arms] for s,arms in k['books'][b]]
        assert read(OLD/n/'poems.txt')==sheet(rows,text)
        if r=='U': assert base() in read(OLD/n/'BRIEF.md')
        marks,issues=parse(read(source).splitlines(),rows,c,text)
        assert len(marks)==120 and not issues
        for j,row in enumerate(rows,1):
            for h,(s,a) in enumerate(row):
                t=(s,a); tally[n,b,r,j,'AB'[h] if c=='C' else '-',s,a]=marks[t]
                if r=='U':
                    bookid[c][t]=b[1]
                    if c=='C': side[t]=h
                d=result.setdefault(r,{'A':{},'C':{}})[c]; assert t not in d; d[t]=marks[t]
    with (OLDV/'ledger.tsv').open(encoding='utf8') as f:
        original=list(csv.DictReader(f,delimiter='\t'))
    assert len(original)==len(tally)==960
    assert tally=={(q['session'],q['book'],q['calibration'],int(q['id']),q['side'],int(q['seed']),q['arm']):int(q['grade']) for q in original}
    assert all(set(g)==set(ids) for r in result.values() for g in r.values())
    strata={int(s):v for s,v in k['strata'].items()}
    for s in seeds:
        assert side[s,'ON']+side[s,'OFF']==1
        assert bookid['C'][s,'ON']==bookid['C'][s,'OFF'] and bookid['A'][s,'ON']!=bookid['A'][s,'OFF']
        assert strata[s]==bookid['C'][s,'ON']+str(side[s,'ON'])+bookid['A'][s,'ON']
    assert sorted(Counter(strata.values()).values())==[15]*8
    print('D108 original and -v ledger SHA256',OL,'| archived ballot grades rebuilt and matched',str(len(tally))+'/960; cues valid. Choice identity discarded.')
    return seeds,ids,bookid,side,strata,text,result

def side_test(ids,bookid,side,change):
    # Conditional on paired book and singleton allocation, randomly put OFF first on half the seeds.
    groups=defaultdict(list); obs=0
    for s,a in ids:
        if a!='OFF': continue
        x=change[s,'OFF']-change[s,'ON']
        obs+=x*(1-2*side[s,'OFF'])
        groups[bookid['C'][s,'OFF'],bookid['A'][s,'OFF']].append(x)
    dist=Counter({0:1}); total=1
    for xs in groups.values():
        assert len(xs)==30
        ways=Counter({(0,0):1})
        for x in xs:
            w=Counter()
            for (m,y),n in ways.items():
                w[m+1,y+x]+=n; w[m,y-x]+=n
            ways=w
        d={y:n for (m,y),n in ways.items() if m==15}
        assert sum(d.values())==math.comb(30,15)
        new=Counter()
        for y,n in dist.items():
            for z,v in d.items(): new[y+z]+=n*v
        dist=new; total*=math.comb(30,15)
    assert len(groups)==4 and sum(dist.values())==total and dist[obs]>0 and all(dist[z]==dist[-z] for z in dist)
    tail=sum(n for y,n in dist.items() if abs(y)>=abs(obs))
    print('\nD108 basic side test: combined grade-0 shift for first minus second. Exact inclusive two-sided conditional randomization; no spillovers assumed.')
    for b in ('all','0','1'):
        for arm in AR:
            t=[x for x in records(ids,arm) if b=='all' or bookid['C'][x]==b]
            vals=[[change[x] for x in t if side[x]==h] for h in range(2)]
            assert len(vals[0])==len(vals[1])
            z=avg(vals[0])-avg(vals[1]); print(' book',b,arm,'per side',len(vals[0]),'first',pp(avg(vals[0])),'second',pp(avg(vals[1])),'first-second',pp(z),'pp')
            if b=='all' and arm=='both': assert abs(z-obs/120)<1e-12
    print(f'Exact sum statistic {obs}/120 = {pp(obs/120)} pp; p={tail/total:.6f} ({tail}/{total}); side only, not announcement.')

def archive():
    seeds,ids,bookid,side,strata,text,result=load_archive(); g=result['U']; a=g['A']; c=g['C']
    for r,label in [('U','basic'),('C','calibrated')]:
        for condition,v in result[r].items():
            for arm in AR:
                ts=records(ids,arm); print('D108',label,condition,arm,counts(v,ts))
            if r=='U':
                for j in '01':
                    keep=[t for t in ids if bookid[condition][t]==j]
                    print('  session',condition+j,counts(v,keep))
    assert [nzero(v,records(ids,'OFF')) for v in (a,c)]==[76,33]
    assert [sum(v[t]==2 for t in records(ids,'OFF')) for v in (a,c)]==[1,2]
    change={t:int(c[t]==0)-int(a[t]==0) for t in ids}
    features={s:[avg(change[t] for t in records([(s,u) for u in ARMS],r)) for r in AR] for s in seeds}
    cis=bootstrap(features,strata,178108)
    print('\nD108 basic: grade-0 combined C-A; pp, 95% seed interval from 20,000 within-stratum draws. Fixed sessions. Session ranges are not CIs.')
    for arm,(delta,lo,hi) in zip(AR,cis):
        t=records(ids,arm); n=len(t); z=Counter(change[x] for x in t)
        az=nzero(a,t)/n; cz=nzero(c,t)/n
        assert abs(delta-(cz-az))<1e-12
        print(arm,'A',pct(nzero(a,t),n),'C',pct(nzero(c,t),n),'C-A',pp(delta),interval(lo,hi),'pp')
        print('  0 to nonzero',z[-1],'(0 to 1:',sum(a[x]==0 and c[x]==1 for x in t),'0 to 2:',sum(a[x]==0 and c[x]==2 for x in t),') nonzero to 0',z[1],'unchanged zero-status',z[0], 'net fewer',z[-1]-z[1])
        _,line=overlap(g,bookid,ids,{'C':1,'A':-1},arm); print('  matched sessions',line)
        print('  unknown grades-only G=0% to 100%: sharp marginal V bounds',interval(-az,1-az),'Q bounds',interval(cz-1,cz),'pp; V+Q fixed at',pp(delta))
        print('  G identical to A gives (V,Q)=(0.00, '+pp(delta)+'); G identical to C gives ('+pp(delta)+', 0.00). Same observed grades in either case.')
    double=sum(all(change[s,r]==-1 for r in ARMS) for s in seeds)
    both=sum(all(a[s,r]==0 for r in ARMS) for s in seeds)
    print('Both sides 0 alone',pct(both,len(seeds)),'both then above 0',pct(double,both),'of double-zero seeds;',pct(double,len(seeds)),'of all seeds. Not a causal classification.')
    side_test(ids,bookid,side,change)
    pr={s:prefix(text[str(s)]['ON'],text[str(s)]['OFF']) for s in seeds}; med=statistics.median(pr.values())
    print('D108 shared Han prefix median',med,'nonrandom, descriptive')
    for name,flag in [('short',False),('long',True)]:
        t=[x for x in ids if (pr[x[0]]>=med)==flag]
        if not t: print(name,'NA'); continue
        print(name,'seeds',len(t)//2,' '.join(r+' '+pp(avg(change[x] for x in records(t,r))) for r in AR),'pp')
    rows=['seed\tarm\tpaired_book\tsingleton_book\tpaired_side\tprefix_han\talone\tpair_choice\tdelta_zero']
    for x in ids:
        s,r=x; rows.append(f'{s}\t{r}\t{bookid["C"][x]}\t{bookid["A"][x]}\t{"AB"[side[x]]}\t{pr[s]}\t{a[x]}\t{c[x]}\t{change[x]}')
    put('historical.tsv','\n'.join(rows)+'\n')
    print('historical.tsv',sha('historical.tsv'))

def fresh_stats(k,grades,bookid):
    # All shifts are within the same exact poem. Dyads cluster unrelated-context exposures.
    for c in CONDITIONS:
        assert set(grades[c])==set(ALL)
        for j in ('both','0','1'):
            for r in AR:
                ts=[x for x in records(ALL,r) if j=='both' or bookid[c][x]==j]
                print('D178',c,j,r,counts(grades[c],ts))
    def effect(t,weights): return sum(w*int(grades[c][t]==0) for c,w in weights.items())
    features={}; strata={}
    for p,h,x,y in k['dyads']:
        values=[]; ids=list(itertools.product([x,y],ARMS))
        for weights in CUTS.values():
            block=[avg(effect(t,weights) for t in records(ids,arm)) for arm in AR]
            values.extend(block+[block[1]-block[2]])
        features[x]=values; strata[x]=p,h
    ci=iter(bootstrap(features,strata,17827))
    print('Fresh 95% matched dyad intervals, sessions fixed; 20,000 draws. Session ranges are sensitivity, not confidence limits.')
    for label,weights in CUTS.items():
        for arm in AR:
            est,lo,hi=next(ci); vals,details=overlap(grades,bookid,ALL,weights,arm)
            assert abs(est-avg(effect(t,weights) for t in records(ALL,arm)))<1e-10
            print(label,arm,pp(est),interval(lo,hi),details)
            if arm=='both' and label in list(CUTS)[:2]:
                verdict='PANEL DECREASE' if max(hi,max(vals))<0 else ('PANEL INCREASE' if min(lo,min(vals))>0 else 'UNRESOLVED')
                print('co-primary',label,verdict)
        est,lo,hi=next(ci); print('OFF minus ON',pp(est),interval(lo,hi))
    q=[sum(effect(t,CUTS['announcement C-G']) for t in ALL if bookid['G'][t]==j) for j in '01']
    draws=[sum(i*j for i,j in zip(x,q)) for x in itertools.product((-1,1),repeat=2)]
    print('Announcement exact session swap p',sum(abs(v)>=abs(sum(q)) for v in draws)/len(draws),'from',len(draws),'assignments')

def intake(k,text):
    print('\nD178 new panel intake')
    files={n:Path('sessions')/n/'votes.txt' for n,b in k['schedule']}; found=sum(f.is_file() for f in files.values())
    print('Fresh ballots',str(found)+'/8')
    if found==0:
        print('BLOCKED — D178 requests isolated reading but does not grant new agents. No sessions launched. 0 fresh grades. No simulated or investigator ballots.')
        print('V=G-A NA; Q=C-G NA; U-A NA; G-U NA; C-A NA. No fresh seed intervals or session effects estimable.')
        print('Prospective G/C swaps: 4 assignments; minimum two-sided p=0.50. Minimum is not an observed p-value.')
        return
    if found!=8 or not Path('receipts.json').is_file():
        print('INCOMPLETE: need every original ballot and external receipts. No estimates.'); return
    rec=loadj('receipts.json'); assert rec['manifest']==MAN and rec['authorization'].strip()
    assert [r['folder'] for r in rec['slots']]==list(files) and len({r['session_id'] for r in rec['slots']})==8
    assert all(r['session_id'].strip() and r['engine'].strip() and r['isolated'] is True and r['sha256']==sha(files[r['folder']]) for r in rec['slots'])
    print('External receipt digest',sha('receipts.json'),'(provenance requires human verification)')
    grades={c:{} for c in CONDITIONS}; bookid={c:{} for c in CONDITIONS}
    try:
        for n,b in k['schedule']:
            c=b[0]; g,issues=parse(read(files[n]).splitlines(),k['books'][b],c,text)
            print(b,'grades',len(g),'cue issues',issues)
            grades[c].update(g); bookid[c].update(dict.fromkeys(g,b[1]))
    except ValueError as err:
        print('INCOMPLETE:',err); return
    fresh_stats(k,grades,bookid)

def main():
    buf=io.StringIO()
    with contextlib.redirect_stdout(buf):
        k,text=validate(); intake(k,text); archive()
        checkbase(); print('\nweights SHA256 end',sha(W),'unchanged. PREREG SHA256 unchanged',sha('PREREG.md'))
    print(buf.getvalue(),end=''); put('output.txt',buf.getvalue())

if __name__=='__main__': main()
