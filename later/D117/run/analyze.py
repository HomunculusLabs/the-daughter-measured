"""D117. Replay design, validate locked inputs, join raw ballots and calculate results.
From THIS folder: dispatcher/dpy analyze.py
Never dispatches readers. On replay checks that existing outputs match; does not edit inputs.
"""
import sys
sys.dont_write_bytecode=True
import io,contextlib,math,itertools,statistics,datetime,collections,random,csv
from prepare import P,ST,FK,COR,K,SIZE,D,read,sha,js,write,design,verify_pins,validate_book

G='RVL'; half=K//2

def emit(path,content):
    if P(path).exists(): assert P(path).read_bytes()==content.encode(),path
    else:write(path,content)

def pct(num,den):return f'{100*num/den:.2f}%'
def pp(x):return f'{x:+.2f}' if abs(x)>=.005 else '+0.00'
def avg(xs):return statistics.mean(xs)
def rng95(x):
    x=sorted(x); n=len(x)
    return x[math.ceil(.025*n)-1],x[math.ceil(.975*n)-1]
def bracket(bounds):return '['+', '.join(map(pp,bounds))+']'
def stamp(t):return datetime.datetime.fromisoformat(t.split()[0])
def filelog(p,k):return P('logs/'+p['id']+'.'+k)
def log(p,k):return filelog(p,k).read_text().strip()

def audit():
    print('D117 | intact text | 2026-12-27 | D68 fork F vs stock S | D24 0/1/2 | primary: share marked 2')
    print('PRE-OUTCOME DESIGN')
    print(P('POWER.txt').read_text(),end='')
    draw=read('draw.json'); lock=read('locked.json'); key=read('key.json'); anchor=read('anchor.json')
    verify_pins();assert draw['time']<lock['time'] and sha('draw.json')==lock['draw']
    for manifest in (draw['pins'],draw['files'],anchor['inputs'],lock['marks']):
        for name,digest in manifest.items():assert sha(name)==digest,name
    assert sha('poem.txt')==anchor['ritual']
    assert design(key['nonce'])==key
    assert [x['id'] for x in key['people']]==P('grade.order').read_text().split()+P('guess.order').read_text().split()
    for file in ['PREREG.md','POWER.txt','prepare.py','readers.sh','key.json','draw.json','locked.json','anchor.json','poem.txt','analyze.py']:
        print(file,'sha256',sha(file))
    print('Draw',draw['time'],'grade lock',lock['time'],'locked files',len(lock['marks']))
    for name,path,cor in zip(['stock','fork'],[ST,FK],COR):
        print('Weights',name,'pinned at draw, anchor start/end and analysis:',sha(path),'corpus',sha(cor))
    print('Anchor start/end',anchor['start'],anchor['end'],'torch',anchor['torch'],'CPU threads',anchor['threads'],'stock ritual seed 20261227')
    assert anchor['threads']==1 and len(anchor['columns'])==16
    assert anchor['direct']==[[x['seed'],lab] for x in key['rows'][::K] for lab in ('stock','fork')]
    print('Only bias changed; tensors',anchor['count'],'bias shape',anchor['bias_shape'],'increased columns',len(anchor['columns']),'16 characters',key['lists']['true'])
    print('Direct generate() spot checks, both versions of first seed per construction block:',len(anchor['direct']),'/',len(anchor['direct']),'matched')
    info=key['info']; rows=key['rows']; people=key['people']; print('D68 bare ~ + 80 draws, T=0.85, early divergence within first 40 draws:',info['early'],'of 40000 seeds (68000001..68040000)')
    print('Previous sheet sizes original / reread / cut1 incl supplement',info['previous_sizes'],'union',info['excluded'],'unused eligible',info['available'])
    assert len(rows)==len(set(x['seed'] for x in rows))==len(set(x['text'] for x in rows))==sum(SIZE.values())
    print('Randomly sampled unique seeds = intact texts =',len(rows),'overlap with excluded sheet seeds 0 | twins shown 0')
    for panel,n in SIZE.items():
        ix=[i for i,x in enumerate(rows) if x['panel']==panel]
        used=[p for p in people if panel in p];assert len(ix)==n
        for p in used:
            seq=p[panel];assert sorted(seq)==ix
            for j in range(0,n,K):
                bit=[rows[i] for i in seq[j:j+K]]
                assert len({x['block'] for x in bit})==1 and sum(x['arm']=='F' for x in bit)==half
        print(panel,n,'poems per session',n//2,'per true arm',n//K,'blocks of',K,'each 12 F / 12 S; same text in',len(used),'unique orders')
    print('Matched placebo lists (all in D68 in-line Han controls, no overlap with any edit or each other):')
    print('Match format: edit(stock count):control(stock count)')
    for g in G:
        print(g,key['lists'][g],' '.join(f'{e}({n}):{c}({m})' for group,e,n,c,m in key['matches'] if group==g))
    print('READER RECEIPTS | gpt-6.3-astra, openai-codex, high, one-shot, file-only | timestamps local')
    times=[];order=[]
    for p in people:
        isg='B' not in p; validate_book(key,p,'G' if isg else 'AB')
        d=P(p['id']);start=stamp(log(p,'start'));end=stamp(log(p,'end'));assert start<end and log(p,'end').split()[1]=='0'
        needed={'BRIEF.md','poems.txt'}|({'guesses.txt'} if isg else {'NEXT.md','marks.txt','extra.txt'})
        assert {z.name for z in d.iterdir()}==needed
        assert all(z.is_file() and not z.is_symlink() for z in d.iterdir())
        if isg:
            assert start>stamp(lock['time']); names=[('g','guesses.txt')]
        else:
            names=[('a','marks.txt'),('b','extra.txt')]
            assert stamp(draw['time'])<start<stamp(log(p,'seal'))<end<stamp(lock['time'])
            assert (d/'marks.txt').stat().st_mtime_ns<=(d/'NEXT.md').stat().st_mtime_ns<=(d/'extra.txt').stat().st_mtime_ns
            assert all(str(d/k) in lock['marks'] for _,k in names)
        print('session',p['slot'],p['id'],p['condition'],'B='+p.get('list','NA'),'start',log(p,'start'),'seal A',log(p,'seal') if not isg else 'NA','exit',log(p,'end'))
        for k,name in names:
            path=d/name; assert log(p,k+'.sha').split()[0]==sha(path);print(' ',path,sha(path))
        times.extend([(start,1),(end,-1)]);order.append((start,end))
    peak=max(itertools.accumulate(x for t,x in sorted(times)))
    assert peak<=2 and len(people)==8 and max(b for a,b in order[:6])<min(a for a,b in order[6:])
    print('PASS replay, source and book hashes, sequential display IDs without seed/arm labels, local locks, timings. Sessions',len(people),'peak simultaneous',peak)
    print('Grading sessions 6 | 2 per group | separate classification sessions 2 | late ratings never replace primary marks')
    return key

def ballots(key):
    data={}; ev=[]; errs=[]; checks=collections.Counter(); report=io.StringIO()
    wr=csv.writer(report,delimiter='\t',lineterminator='\n')
    wr.writerow(['session','reader','task','instruction','seed','true_arm','panel','block','order_id','response','cue','cue_found'])
    for p in key['people']:
        j=p['slot']; d=P(p['id'])
        for tag,name in ([('A','marks.txt'),('B','extra.txt')] if 'B' in p else [('G','guesses.txt')]):
            panel=tag if tag!='G' else 'A';n=SIZE[panel]; cond=p['condition'] if tag!='B' else p['list']
            seq=p[panel]; lines=(d/name).read_text().strip().splitlines();entries={}
            for line in lines:
                if not line.strip():continue
                fields=line.split(maxsplit=2);loc=int(fields[0]);vote=fields[1];cue=fields[2].strip() if len(fields)==3 else ''
                assert loc not in entries and 1<=loc<=n and vote in (list('FS') if tag=='G' else list('012')),(d,name,line)
                i=seq[loc-1];x=key['rows'][i];ok=bool(cue) and cue in x['text']
                checks[(tag,'all')]+=1; checks[(tag,'cue')]+=int(ok);checks[(tag,'length')]+=int(2<=len(cue)<=5)
                if not ok:errs.append((j,tag,loc,cue,x['seed']))
                entries[loc]=vote;wr.writerow([j,p['id'],tag,cond,x['seed'],x['arm'],panel,x['block'],loc,vote,cue,int(ok)])
            assert sorted(entries)==list(range(1,n+1)),(d,tag,'missing or extra ID')
            assert list(entries)==sorted(entries)
            data[j,tag]={seq[k-1]:v if tag=='G' else int(v) for k,v in entries.items()}
    emit('ledger.tsv',report.getvalue());print('ledger.tsv',sha('ledger.tsv'))
    for tag in 'ABG':print(tag,'complete responses',checks[tag,'all'],'witness matches',checks[tag,'cue'],'length 2..5',checks[tag,'length'])
    print('Grades A+B',checks['A','all']+checks['B','all'],'grader witness matches',checks['A','cue']+checks['B','cue'],'nonverbatim cues (all tasks)',len(errs))
    for e in errs:print('cue mismatch retained (slot, task, id, cue, seed)',e)
    return data

def grade(key,v):
    rs=key['rows'];ps=key['people'][:6]; groups={g:[p['slot'] for p in ps if p['condition']==g] for g in G}
    assert all(len(j)==2 for j in groups.values())
    def ids(tag,arm=None):return [i for i,x in enumerate(rs) if x['panel']==tag and (not arm or x['arm']==arm)]
    def top(j,t,i):return int(v[j,t][i]==2)
    def cnt(j,t,ii):return sum(top(j,t,i) for i in ii)
    def dif(j,t,ii):return sum(top(j,t,i)*(1 if rs[i]['arm']=='F' else -1) for i in ii)
    def row(lab,t,jj):
        totals=[]; parts=[];n=SIZE[t]//2*len(jj)
        for arm in 'FS':
            a=collections.Counter(v[j,t][i] for j in jj for i in ids(t,arm));totals.append(a[2]);parts.append(f'{arm} {a[2]}/{n} ({pct(a[2],n)}) grades 0/1/2={a[0]}/{a[1]}/{a[2]}')
        gap=100*(totals[0]-totals[1])/n
        print(t,lab,' | '.join(parts),f'| F-S {pp(gap)} pp | overall {sum(totals)}/{2*n} ({pct(sum(totals),2*n)})')
        return gap
    print('PANEL A: ALL MARKS, F MINUS S | session labels R=rubric V=notice L=list | pooled counts are judgments, not independent replicates')
    a=ids('A');blocks=sorted({rs[i]['block'] for i in a});scores={};chunks={};gaps={}
    for g,jj in groups.items():
        for j in jj:
            p=ps[j-1];assert p['slot']==j
            row(f'{g} session {j}','A',[j]); scores[j]=dif(j,'A',a)
            chunks[j]=[dif(j,'A',[i for i in a if rs[i]['block']==b]) for b in blocks];assert sum(chunks[j])==scores[j]
            halves=[p['A'][:len(a)//2],p['A'][len(a)//2:]]
            print('   top marks by displayed half:',[cnt(j,'A',z) for z in halves],'of',len(a)//2,'; gaps pp',[pp(200*dif(j,'A',z)/len(z)) for z in halves])
        gaps[g]=row(f'{g} combined','A',jj)
        print('   same-group binary disagreement',sum(top(jj[0],'A',i)!=top(jj[1],'A',i) for i in a),'/',len(a))
    print('Same-text variation: how many of six graders assigned 2 (histogram 0..6)')
    for arm in ('F','S',None):
        z=collections.Counter(sum(top(j,'A',i) for j in scores) for i in ids('A',arm)); print(arm or 'both',[z[k] for k in range(7)],'split',sum(z[k] for k in range(1,6)),'of',sum(z.values()))
    print('Paired same-poem differences: rows of two grades per group; gain/loss counts count changed NET votes per text.')
    comps=['LR','VR','LV']
    for x,y in comps:
        for arm in 'FS':
            changes=[sum(top(j,'A',i) for j in groups[x])-sum(top(j,'A',i) for j in groups[y]) for i in ids('A',arm)]
            print(x+'-'+y,arm,'vote difference histogram -2..+2',[changes.count(k) for k in range(-2,3)],'more/same/less texts',sum(z>0 for z in changes),changes.count(0),sum(z<0 for z in changes),'net votes',sum(changes),'pp',pp(100*avg(changes)/2))
    print('READER RANDOMIZATION | primary conditional L-R on gaps | distinct six-session labels')
    def total(jj):return sum(scores[j] for j in jj)
    def between(grid):return sum(total(jj)**2 for jj in grid)  # proportional to between SS up to constant; equal sizes
    pool=groups['L']+groups['R'];ob=abs(total(groups['L'])-total(groups['R']))
    ref=[abs(2*total(pair)-total(pool)) for pair in itertools.combinations(pool,2)]
    nlarge=sum(z>=ob for z in ref);print(f'Conditional exact two-sided p={nlarge/len(ref):.4f} ({nlarge}/{len(ref)}) | best possible p={2/len(ref):.4f}')
    ref2=[];ob2=between(groups.values())
    for r in itertools.combinations(scores,2):
        for l in itertools.combinations(set(scores)-set(r),2):ref2.append(between([r,l,set(scores)-set(r)-set(l)]))
    assert len(ref)==6 and len(ref2)==90
    nlarge=sum(z>=ob2 for z in ref2);print(f'Omnibus exact p={nlarge/len(ref2):.4f} ({nlarge}/{len(ref2)}) | best possible p={6/len(ref2):.4f}')
    print('CROSSED BOOTSTRAP | 20000 draws | RNG 117272 | empirical central 95% spreads (not calibrated confidence intervals)')
    r=random.Random(117272); crossed={c:[] for c in comps};fixed={c:[] for c in comps}
    for _ in range(20000):
        idx=r.choices(range(len(blocks)),k=len(blocks)); sums={j:sum(values[b] for b in idx) for j,values in chunks.items()}
        boot={g:sum(sums[j] for j in r.choices(pair,k=2)) for g,pair in groups.items()}; fix={g:sum(sums[j] for j in pair) for g,pair in groups.items()}
        for c in comps:
            x,y=c
            crossed[c].append(100*(boot[x]-boot[y])/len(a));fixed[c].append(100*(fix[x]-fix[y])/len(a))
    for c in comps:
        x,y=c; spread=rng95(crossed[c]);one=[200*(scores[j]-scores[k])/len(a) for j in groups[x] for k in groups[y]]
        assert abs(avg(one)-(gaps[x]-gaps[y]))<1e-10
        print(x+'-'+y,pp(avg(one)),'pp | crossed',bracket(spread),'| fixed-readers blocks',bracket(rng95(fixed[c])),'| individual reader contrasts',bracket((min(one),max(one))),'all',list(map(pp,one)))
        if c=='LR':print('D117 VERDICT: UNDERPOWERED PILOT —','UNRESOLVED' if spread[0]<=0<=spread[1] else 'SUGGESTIVE ONLY','| no equivalence or confirmatory claim')
    print('PANEL B | later disjoint placebo panel, within earlier instruction pairs | not new readers')
    effects=[]
    for g,jj in groups.items():
        j,k=sorted(jj,key=lambda j:ps[j-1]['list']!='true');assert ps[j-1]['list']=='true' and ps[k-1]['list']==g
        z=row(f'after {g} true session {j}','B',[j])-row(f'after {g} placebo session {k}','B',[k]);effects.append(z)
        print('B true-minus-placebo gap after',g,pp(z),'pp')
    for lab in ['true','placebo']:row('all '+lab,'B',[p['slot'] for p in ps if (p['list']=='true')==(lab=='true')])
    print('Placebo contrast mean of 3 pairs',pp(avg(effects)),'pp | restricted to R,V prior (2 pairs)',pp(avg(effects[:2])),'pp')

def benchmark(rs,guess):
    # Under blockwise exchangeability, TP ~ Hypergeom(K, K/2, #guessed F).
    # Sum correct = K/2 - #guessed F + 2*TP. Integer convolution.
    blocks=sorted({rs[i]['block'] for i in guess});pmf={0:1}
    for b in blocks:
        ids=[i for i in guess if rs[i]['block']==b];assert len(ids)==K
        m=sum(guess[i]=='F' for i in ids); w=collections.Counter()
        for hits in range(max(m-half,0),min(m,half)+1):
            weight=math.comb(m,hits)*math.comb(K-m,half-hits)
            for j,n in pmf.items():w[j+half-m+2*hits]+=n*weight
        pmf=w
    den=sum(pmf.values());assert den==math.comb(K,half)**len(blocks)
    assert all(pmf.get(len(guess)-u)==n for u,n in pmf.items())
    ok=[sum(guess[i]==arm==rs[i]['arm'] for i in guess) for arm in 'FS'];t=sum(ok);n=len(guess)
    pv=sum(m for q,m in pmf.items() if abs(2*q-n)>=abs(2*t-n))/den
    return f'correct {t}/{n} ({pct(t,n)}) F {ok[0]}/{n//2} S {ok[1]}/{n//2} p={pv:.6g} | F calls {sum(x=="F" for x in guess.values())}'

def guesses(key,v):
    rs=key['rows'];a=range(SIZE['A']);print('DISTINGUISHABILITY | classification sessions only | exact two-sided balanced permutation benchmark vs 50%')
    for p in key['people'][6:]:
        votes=v[p['slot'],'G'];print(p['condition'],'session',p['slot'],benchmark(rs,votes))
    print('CONTROL | any listed character predicts F. Hit = presence, regardless of grade. Decoys unedited, not known to classifiers.')
    for group,lst in key['lists'].items():
        for panel in 'AB':
            rule={i:'F' if set(lst).intersection(x['text']) else 'S' for i,x in enumerate(rs) if x['panel']==panel}
            cnt=[sum(x=='F' and rs[i]['arm']==arm for i,x in rule.items()) for arm in 'FS']; n=len(rule)//2
            print('panel',panel,'list',group,f'present F {cnt[0]}/{n} S {cnt[1]}/{n} |',benchmark(rs,rule))
            if group=='true' and panel=='A':
                for p in key['people'][6:]:print('   agreement with rule',p['condition'],sum(v[p['slot'],'G'][i]==rule[i] for i in a),'of',len(a))

def main():
    key=audit();v=ballots(key);grade(key,v);guesses(key,v)
    verify_pins();print('END: both archive and weight hashes unchanged. No weights written, no fine-tuning. No human or cross-engine validation.')
    return key,v

def exploratory(key,v):
    print('EXPLORATORY | added after first results | level vs cue presence, panel A only')
    groups={g:[p['slot'] for p in key['people'][:6] if p['condition']==g] for g in G}
    rows=key['rows']; a=list(range(SIZE['A'])); s=[i for i in a if rows[i]['arm']=='S']
    edits=set(key['lists']['true']); present=[i for i in s if edits.intersection(rows[i]['text'])]
    absent=sorted(set(s)-set(present))
    for label,ix in [('all',a),('S absent',absent),('S present',present)]:
        totals={j:sum(v[j,'A'][i]==2 for i in ix) for g in G for j in groups[g]}
        parts={g:sum(totals[j] for j in groups[g]) for g in G};den=2*len(ix)
        print(label,len(ix),'distinct poems |',' | '.join(f'{g} {parts[g]}/{den} ({pct(parts[g],den)})' for g in G),'| L-R',pp((parts['L']-parts['R'])*100/den),'pp')
        if label=='all':
            pool=groups['R']+groups['L'];obs=abs(parts['L']-parts['R'])
            vals=[abs(2*sum(totals[j] for j in pair)-parts['L']-parts['R']) for pair in itertools.combinations(pool,2)]
            print('All grades: exploratory two-sided reader p on overall share marked 2, L vs R',f'{sum(t>=obs for t in vals)/len(vals):.4f}')
    print('No effect of cue presence identified: occurrence is not randomized. No change to preregistered verdict.')

if __name__=='__main__':
    out=io.StringIO()
    with contextlib.redirect_stdout(out):key,v=main()
    old_report='855523978d80b12fe60cdfae4ed628605f4dfce85b030dcac1b96056b0cd7dc7'
    old_code='c9f64a8dca1a734a0d6cd769ffdc79e76e6cd518c4f2d626d58b2504727b87f8'
    path=P('output.txt');orig=P('registered_output.txt')
    if path.exists() and sha(path)==old_report and not orig.exists():path.rename(orig)
    assert sha(orig)==old_report and orig.read_text().replace(old_code,sha('analyze.py'))==out.getvalue()
    with contextlib.redirect_stdout(out):
        print('First analysis (registered_output.txt) replayed apart from program SHA256:',old_report)
        exploratory(key,v)
    emit('output.txt',out.getvalue());print(out.getvalue(),end='')
