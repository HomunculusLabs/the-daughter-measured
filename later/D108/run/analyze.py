"""D108. From study root, using campaign dpy: prepare.py; bash readers.sh;
analyze.py seal; analyze.py (replays the sealed readout, saves output.txt).
No API use here. stdlib only; never read beyond study inputs and the specified archived D24 artifacts.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import hashlib, csv, itertools, json, io, math, re, random, contextlib, statistics
from collections import Counter, defaultdict
from prepare import (SEEDS, ARMS, BOOKS, W, WEIGHT, VH, PRE, stamp, sha, js, create, historical,
                     design, sheet, brief, CAL, HOME)

MAN='cdc3d5de3f21af793afdfe538afe186a28d16901ee658231078aec812260d232'
D=Path('dispatch')
N=len(SEEDS); B=20000
CELLS=('SU','PU','SC','PC')

def read(f): return Path(f).read_text(encoding='utf-8')
def get(f): return json.loads(read(f))
def freq(x,n): return f'{x}/{n} ({x*100/n:.2f}%)' if n else 'NA'
def n2(g): return sum(v==2 for v in g.values())
def wilson(x,n):
    z=1.96
    mid=(x+z*z/2)/(n+z*z)
    rad=z*math.sqrt(x*(n-x)/n+z*z/4)/(n+z*z)
    return mid-rad,mid+rad

def check():
    assert sha('manifest.json')==MAN and sha('PREREG.md')==PRE
    m=get('manifest.json')
    assert all(sha(path)==dig for path,dig in m['inputs'].items())
    assert m['weights_start']==m['weights_end']==sha(W)==WEIGHT
    assert m['check']['stock_copy']>m['check']['off_copy']==0 and m['D24_anchor']['exact']==2
    assert m['device']=='cpu' and m['threads']==1
    k=get('key.json'); t=get('texts.json')
    assert k==design(k['nonce']) and set(t)==set(map(str,SEEDS))
    assert all(set(q)==set(ARMS) and all(len(x)==81 and x.startswith('~') and '\n' not in x for x in q.values()) for q in t.values())
    assert Counter(k['strata'].values())==Counter({f'{i:03b}':15 for i in range(8)})
    assert read('order.txt').splitlines()==[row[0] for row in k['schedule']]
    assert sorted((b,c) for name,b,c in k['schedule'])==sorted(itertools.product(BOOKS,'UC'))
    count=Counter()
    for name,b,c in k['schedule']:
        book=k['books'][b]
        assert (Path(name)/'BRIEF.md').read_text()==brief(b,c)
        assert (CAL in brief(b,c))==(c=='C')
        assert (Path(name)/'poems.txt').read_text()==sheet(book,t)
        assert len({s for s,aa in book})==len(book)==(120 if b[0]=='S' else 60)
        assert Counter(aa[0] for s,aa in book)==Counter(dict.fromkeys(ARMS,len(book)//2))
        for s,aa in book:
            assert len(aa)==(1 if b[0]=='S' else 2) and len(set(aa))==len(aa)
            for arm in aa: count[b[0]+c,s,arm]+=1
    assert count==Counter(itertools.product(CELLS,SEEDS,ARMS))
    return m,k,t

def receipts(k):
    files={'readers.sh':sha('readers.sh')}; launched=[]; complete=[]; intervals=[]
    for name,b,c in k['schedule']:
        start=D/(name+'.start'); end=D/(name+'.end'); log=D/(name+'.log')
        path=Path(name)/'votes.txt'; mark=D/(name+'.sha256')
        if start.exists():
            assert end.exists() and log.exists(), 'wait for sessions to exit before sealing'
            launched.append(name)
            for fn in [start,end,log]: files[str(fn)]=sha(fn)
            a=read(start).strip(); z=read(end).split()[0]
            assert a<=z
            intervals.append((a,z))
        if path.exists():
            assert name in launched and path.stat().st_size and read(mark).split()[0]==sha(path)
            complete.append(name)
            for fn in [path,mark]: files[str(fn)]=sha(fn)
    for j in range(2,len(intervals),2): assert min(x for x,y in intervals[j:j+2])>=max(y for x,y in intervals[j-2:j])
    assert len(launched)<=8
    return dict(launched=launched,returned=complete,files=files,manifest=MAN)

def seal():
    m,k,t=check(); rec=receipts(k)
    assert len(rec['launched'])>0
    create('seal.json',js(dict(at=stamp(),**rec)))
    print('Sealed before readout:',len(rec['launched']),'attempts;',len(rec['returned']),'ballots;',sha('seal.json'))

def hist():
    rows=historical()
    print('\nD24 historical, not new cells. Verified reread ledger SHA256',VH)
    wins=[]; good=[]
    for form,title in [('o','Opus paired'),('n','Astra singleton grades then direct choice')]:
        a=[r[form+'grade'] for r in rows]
        h=[sum(q[j]=='2' for q in a) for j in range(2)]
        choices=sum(r[form+'c']=='OFF' for r in rows)
        wins.append(choices); good.append(sum(h))
        print(title,'grade 2',freq(sum(h),2*N),'OFF',freq(h[0],N),'ON',freq(h[1],N),'direct OFF',freq(choices,N))
    delta=(good[0]-good[1])/(2*N)
    print(f'Historical crossed grade-2 difference = {good[0]-good[1]}/{2*N} = {100*delta:+.2f} pp; both readers picked same poem {sum(r["oc"]==r["nc"] for r in rows)}/{N}. NOT a fixed-display engine contrast.')
    assert good==[99,12] and wins==[75,76]
    return delta

def sensitivity(d):
    print('\nDesign sensitivity, NOT votes. Wilson z=1.96; independent seed choices only.')
    cut=min(x for x in range(N+1) if wilson(x,N)[0]>.50)
    print(f'Combined cutoff {cut}/{N}; also require both component books >30/60; two calibration arms must each pass.')
    for p in [.50,.625]:
        mass=[math.comb(60,k)*p**k*(1-p)**(60-k) for k in range(61)]
        wil=sum(a*b for i,a in enumerate(mass) for j,b in enumerate(mass) if i+j>=cut)
        book=sum(a*b for i,a in enumerate(mass) for j,b in enumerate(mass) if i+j>=cut and min(i,j)>30)
        print(f'p={p:.3f} one-arm Wilson pass {wil:.5f}; with book constraint {book:.5f}; BOTH arms pass if independent {book**2:.5f} (actual arms share seeds)')
    print('Sensitivity reference only: approximate two-sided normal power, equal base .05, independent Bernoulli rates; no reader effects. Effective n=120 for twins perfectly correlated, 240 independent, not actual CIs.')
    nd=statistics.NormalDist()
    for q in [d,.1]:
        for n in (N,2*N):
            se=math.sqrt((.05*.95+(.05+q)*(.95-q))/n)
            power=nd.cdf(-1.96-q/se)+nd.cdf(q/se-1.96)
            print(f'n={n}, delta {q*100:.2f} pp SE {se*100:.2f} pp approx power {power:.5f}')
    print('Whole-book randomization: 4 coins; 16 swaps; minimum inclusive two-sided p=0.125. No well-powered session test of small shifts.')

def inspect_design(m,k,t):
    print('D108 | 2026-12-27 | Daughter EIM-1 | role = investigator, no investigator votes')
    print('gpt-6.3-astra, openai-codex, high requested via isolated agent-cli one-shots. Opus not available.')
    print('PREREG.md',PRE,'manifest.json',MAN,'locked',m['locked'])
    print('inputs checked:',len(m['inputs']),'key SHA256',sha('key.json'),'texts SHA256',sha('texts.json'))
    print('model start',m['weights_start'],'end generation',m['weights_end'],'torch',m['torch'],'CPU threads=1')
    print('Anchor: D24 seed',m['D24_anchor']['seed'],'old pair',m['D24_anchor']['pair'],'2/2 text + side equality; cache control',m['check'])
    print(f'{N} fresh seeds {SEEDS[0]}–{SEEDS[-1]}, bare ~ + 80, T=0.85; ON stock vs OFF copy logits -inf; display newline → ⏎.')
    print('Ritual stock seed 20261227 held separately: poem.txt',sha('poem.txt'))
    distinct=len({v for row in t.values() for v in row.values()})
    print(f'Unique fresh poems {distinct}/240; exact twin matches {sum(q["ON"]==q["OFF"] for q in t.values())}; no exclusions.')
    print('8 planned sessions, 4 matched book doublets, 2 simultaneous max. 4 cells × 240 poems = 960 planned grades. 2 × 120 = 240 planned direct votes.')
    print('PASS key RNG replay, every text once per cell, 0 twin exposures in singleton books. Two S books: each 120 seeds (60 ON / 60 OFF). Two P books: each 60 seeds (30 OFF A / 30 OFF B). 8 strata × 15 seeds.')
    print('U base; C adds identical 4 scored Chinese examples + allowance up to 3 odd lines; 4 or more caps grade at 1; about half broken or stuck = 0. Calibration bytes sha256',hashlib.sha256(CAL.encode()).hexdigest())
    print('OPEN: G[S,U], G[P,U], G[S,C], G[P,C] = Opus minus Astra at fixed display, changes and interactions. No use of prior cells as substitute.')
    delta=hist(); sensitivity(delta)
    # Report a mask risk that is not a literary judgement.
    def big(txt): return len(set(zip(txt,txt[1:])))
    diffs={int(s):big(row['OFF'])-big(row['ON']) for s,row in t.items()}
    wins=sum(x>0 for x in diffs.values()); ties=sum(x==0 for x in diffs.values())
    print('\nMask diagnostic (not a reader): choose OFF as more distinct adjacent pairs, all 80 positions, all signs included.')
    print(f'OFF more {freq(wins,N)}, tied {ties}/{N}, ON more {N-wins-ties}/{N}. Random tie break expected {(wins+.5*ties)/N:.2%}.')
    return diffs

def parse_one(name,b,c,book,t):
    lines=read(Path(name)/'votes.txt').splitlines(); n=len(book); paired=b[0]=='P'
    byid=defaultdict(list); bad=0; order=[]
    for line in lines:
        cols=line.strip().split()
        if not cols: continue
        if not cols[0].isdecimal() or not 1<=int(cols[0])<=n:
            bad+=1; continue
        j=int(cols[0]); byid[j].append(cols); order.append(j)
    G={}; V={}; R=[]; unexplained=[]; contra=0; first=0; votesA=0
    for j,(s,arms) in enumerate(book,1):
        parts=byid[j]
        if len(parts)!=1: unexplained.append(j); continue
        f=parts[0]
        if len(f)<(4 if paired else 2) or not all(v in ['0','1','2'] for v in f[1:1+len(arms)]) or (paired and f[3] not in ('A','B')):
            unexplained.append(j); continue
        if len(f)!=(6 if paired else 3) or f[0]!=f'{j:03d}': bad+=1
        if paired:
            take='AB'.index(f[3]); votesA+=take==0
            V[s]=arms[take]; contra+=int(f[1+take])<int(f[2-take])
        for side,arm in enumerate(arms):
            grade=int(f[1+side]); idx=(4 if paired else 2)+side
            cue=f[idx] if idx<len(f) else ''
            matches=bool(cue) and cue in t[str(s)][arm]
            ok=bool(re.fullmatch('[\u3400-\u9fff]{2,6}',cue))
            G[s,arm]=grade
            first+=j<=n//2 and grade==2
            R.append([name,b,c,j,'AB'[side] if paired else '-',s,arm,grade,V.get(s,'-'),cue,int(matches),int(ok)])
    grade_count=len(G); two=n2(G); exact=sum(r[-2] for r in R); form=sum(r[-1] for r in R)
    print(f'{name} {b} {c} unique parsed {grade_count}/120 grades | 2s {freq(two,grade_count)} | early/late 2s {first}/{two-first} | exact cues {exact}/{grade_count}; format {form}/{grade_count}; row flags {bad}, orderOK={order==list(range(1,n+1))}; missing/ambiguous {unexplained}')
    if paired: print('  OFF chosen',freq(sum(v=='OFF' for v in V.values()),len(V)),'chose A',freq(votesA,len(V)),'against higher grade',contra)
    return G,V,R

def describe_cell(label,G,V):
    print('\nCell',label,'Astra: 0 broken, 1 almost, 2 reads well. All grade 2',freq(n2(G),len(G)))
    for a in ['OFF','ON']:
        h=Counter(q for (s,x),q in G.items() if x==a)
        print(a,[h[i] for i in range(3)],'grade 2',freq(h[2],h.total()))
    eligible=[s for s in SEEDS if (s,'ON') in G and (s,'OFF') in G]
    comp=[G[s,'OFF']-G[s,'ON'] for s in eligible]
    if comp: print('OFF higher/equal/lower',sum(x>0 for x in comp),sum(x==0 for x in comp),sum(x<0 for x in comp),'among',len(comp))
    if V:
        print('OFF direct',freq(sum(v=='OFF' for v in V.values()),len(V)))

def quant(x,p):
    u=p*(len(x)-1); i=int(u); return x[i]+(u-i)*(x[i+1]-x[i])

def intervals(G,V,k):
    # One row contains all grades and choices for one seed; columns from different books stay joined.
    clusters=defaultdict(list)
    for s in SEEDS:
        vec=[int(G[l][s,a]==2) for l in CELLS for a in ARMS]+[int(V[c][s]=='OFF') for c in 'UC']
        clusters[k['strata'][str(s)]].append(vec)
    blocks=[clusters[q] for q in sorted(clusters)]
    def calc(rows):
        x=list(map(sum,zip(*rows)))
        rates=[(x[j]+x[j+1])*50/N for j in range(0,8,2)]
        u,p,c,d=rates; hu=p-u; hc=d-c
        vv=dict(zip(CELLS,rates)); vv.update({'H[U]':hu,'H[C]':hc,'H change':hc-hu,'absolute attenuation':abs(hu)-abs(hc),'calibration S':c-u,'calibration P':d-p,'calibration mean':(d-p+c-u)/2})
        for j,l in enumerate(CELLS): vv[l+' OFF-ON']=(x[2*j+1]-x[2*j])*100/N
        vv.update({'pick U':x[8]*100/N,'pick C':x[9]*100/N,'pick change':(x[9]-x[8])*100/N})
        return vv
    point=calc(sum(blocks,[])); rng=random.Random(10827); draws={l:[] for l in point}
    for _ in range(B):
        res=calc([row for block in blocks for row in rng.choices(block,k=len(block))])
        for l,v in res.items(): draws[l].append(v)
    out={}
    print('\nSeed bootstrap conditional on sessions: 20000 draws within 8 strata, RNG 10827, 95% percentile intervals. Rates %; deltas pp. H=P-S. No independent-poem pseudoreplication.')
    for l,v in point.items():
        vals=sorted(draws[l]); lo,hi=quant(vals,.025),quant(vals,.975); out[l]=(v,lo,hi)
        print(f'{l:24s} {v:+.2f} [{lo:+.2f}, {hi:+.2f}]')
    return out

def sessions(S,ci):
    print('\nWhole-session sensitivity: all paired-book minus single-book combinations. Full book 120 vs 120; exact overlap 60 vs 60. Descriptive, not independent replicates.')
    vals=defaultdict(list)
    for p,s in itertools.product(['P0','P1'],['S0','S1']):
        for kind in ('full','overlap'):
            hs=[]
            for c in 'UC':
                a,b=S[p,c],S[s,c]; common=a.keys()&b.keys(); assert len(common)==60
                if kind=='full': h=(n2(a)-n2(b))*100/120
                else: h=sum(int(a[r]==2)-int(b[r]==2) for r in common)*100/60
                hs.append(h)
            for q,z in zip(['U','C','change'],hs+[hs[1]-hs[0]]): vals[kind,q].append(z)
            print(f'{p} vs {s} {kind} H[U]={hs[0]:+.2f}, H[C]={hs[1]:+.2f}, change={hs[1]-hs[0]:+.2f} pp')
    for (kind,q),z in vals.items(): print(f'{kind} {q} range [{min(z):+.2f}, {max(z):+.2f}] pp')
    dif=[n2(S[b,'C'])-n2(S[b,'U']) for b in BOOKS]
    for b,z in zip(BOOKS,dif): print(f'{b} paired calibration lift {z:+d}/120 = {100*z/120:+.2f} pp')
    # Whole-book Fisher randomization, sharp null that changing the package affects no output.
    print('Inclusive two-sided swap distribution under sharp no-calibration null, 16 whole-session assignments')
    for label,coef,denom in [('calibration mean',[1,1,1,1],480),('H change',[-1,-1,1,1],240)]:
        draws=[sum(q*x*z for q,x,z in zip(v,coef,dif)) for v in itertools.product([-1,1],repeat=4)]
        obs=draws[-1]; assert math.isclose(obs*100/denom,ci[label][0],abs_tol=1e-9)
        extreme=sum(abs(z)>=abs(obs) for z in draws)
        print(label, 'numerators',sorted(draws),f'over {denom}; p={extreme}/16 = {extreme/16:.4f}')
    raw,lo,hi=ci['H[U]']; after,cl,ch=ci['H[C]']
    verdict='POSITIVE' if lo>0 and min(vals['full','U'])>0 else ('REVERSE' if hi<0 and max(vals['full','U'])<0 else 'UNRESOLVED')
    closure=abs(raw)>=10 and ci['absolute attenuation'][1]>0 and cl>-10 and ch<10 and all(abs(v)<10 for v in vals['full','C'])
    print('Raw presentation lift:',verdict,'; closure at ±10 pp:',('YES' if closure else 'NO LARGE OBSERVED RAW GAP TO CLOSE' if abs(raw)<10 else 'NOT ESTABLISHED'))
    print('Calibration directional rise (all books):',min(dif)>0 and all(ci['calibration '+b][0]>0 for b in 'SP'))

def prefs(V,books,k):
    print('\nDirect preference (Wilson 95% on seeds; session majorities also required):')
    wins=[]; pool=[]
    for c in 'UC':
        count=sum(a=='OFF' for a in V[c].values()); lo,hi=wilson(count,N)
        comp=[sum(a=='OFF' for a in books[b,c].values()) for b in ('P0','P1')]
        wins.append(lo>.50 and min(comp)>30); pool.append(hi<.50 and max(comp)<30)
        print(f'{c} OFF {freq(count,N)} [{100*lo:.2f}%, {100*hi:.2f}%]; sessions {comp[0]}/60, {comp[1]}/60')
        for side in range(2):
            seeds=[s for b in ('P0','P1') for s,aa in k['books'][b] if aa[side]=='OFF']
            print('  OFF at','AB'[side],freq(sum(V[c][s]=='OFF' for s in seeds),len(seeds)))
    matrix=Counter((V['U'][s],V['C'][s]) for s in SEEDS)
    print('Same choice U/C',freq(sum(matrix[a,a] for a in ARMS),N),'U rows C columns OFF then ON',[[matrix[a,b] for b in ARMS[::-1]] for a in ARMS[::-1]])
    print('Registered preference:', 'SURVIVES' if all(wins) else 'REVERSED' if all(pool) else 'UNRESOLVED')

def descriptive(G,V):
    print('\nDescriptive only (NOTES.md; outside registered verdicts). Matched item threshold changes:')
    for x,y in [('SU','PU'),('SC','PC'),('SU','SC'),('PU','PC')]:
        h=Counter((G[x][key]==2,G[y][key]==2) for key in G[x])
        print(f'{x} -> {y}: both top {h[True,True]}, lost {h[True,False]}, gained {h[False,True]}, neither {h[False,False]}; discordant {freq(h[True,False]+h[False,True],2*N)}')
    for c in 'UC':
        g=G['P'+c]
        tied=[s for s in SEEDS if g[s,'ON']==g[s,'OFF']]
        print(c,'paired grades tied',freq(len(tied),N),'OFF picks among ties',freq(sum(V[c][s]=='OFF' for s in tied),len(tied)),
              'winners with grade 2',freq(sum(g[s,a]==2 for s,a in V[c].items()),N))
    marg=[Counter(V[c].values()) for c in 'UC']
    pe=sum(marg[0][a]*marg[1][a] for a in ARMS)/N**2
    pa=sum(V['U'][s]==V['C'][s] for s in SEEDS)/N
    print(f'Direct choice agreement: {100*pa:.2f}%, margins-only expectation {100*pe:.2f}%, kappa {(pa-pe)/(1-pe) if pe<1 else math.nan:.4f}; same order and sides across calibration.')

def save_or_check(file,data):
    if Path(file).exists(): assert read(file)==data, f'existing artifact differs: {file}'
    else: create(file,data)

def report():
    m,k,t=check(); lock=get('seal.json'); when=lock.pop('at'); assert receipts(k)==lock
    diffs=inspect_design(m,k,t)
    print('\nSealed',when,sha('seal.json'),'| attempts',len(lock['launched']),'returned',len(lock['returned']))
    print('Dispatch script',sha('readers.sh'),'| analysis',sha('analyze.py'))
    S={}; Picks={}; G={l:{} for l in CELLS}; V={c:{} for c in 'UC'}; rows=[]; sessions_seen=set()
    for name,b,c in k['schedule']:
        if name not in lock['launched']:
            print(name,b,c,'not launched'); continue
        print(name,b,c,read(D/(name+'.start')).strip(),read(D/(name+'.end')).strip(),'end timestamp then exit status')
        found=re.search('^Session: ([^\\s]+)',read(D/(name+'.log')),re.MULTILINE)
        if found: sessions_seen.add(found.group(1))
        if name not in lock['returned']:
            print(name,b,c,'missing ballot'); continue
        gg,vv,rr=parse_one(name,b,c,k['books'][b],t); rows.extend(rr)
        assert not (G[b[0]+c].keys()&gg.keys()) and not (V[c].keys()&vv.keys())
        G[b[0]+c].update(gg); V[c].update(vv); S[b,c]=gg; Picks[b,c]=vv
    print('Distinct session identifiers logged:',len(sessions_seen))
    print('Parsed',len(rows),'/ 960 grades,',sum(map(len,V.values())),'/ 240 choices. Exact cues',sum(r[-2] for r in rows),'of',len(rows))
    if rows:
        header='session book calibration id side seed arm grade picked_arm cue verbatim form'.split()
        buf=io.StringIO(); w=csv.writer(buf,delimiter='\t',lineterminator='\n'); w.writerows([header]+rows)
        save_or_check('ledger.tsv',buf.getvalue()); print('Fresh ledger SHA256',sha('ledger.tsv'))
        for label in CELLS:
            if G[label]: describe_cell(label,G[label],V[label[1]] if label[0]=='P' else {})
    if len(rows)!=960 or any(len(d)!=N for d in V.values()):
        print('INCOMPLETE panel. No registered panel verdict or imputation.')
    else:
        ci=intervals(G,V,k); sessions(S,ci); prefs(V,Picks,k); descriptive(G,V)
    print('Final model SHA256',sha(W),'unchanged PASS'); assert sha(W)==WEIGHT
    print('\nPer-seed mask diagnostics, # distinct adjacent pairs OFF minus ON (positive calls OFF correctly):')
    for s in SEEDS: print(s,diffs[s])

if __name__=='__main__':
    if sys.argv[1:]==['seal']: seal()
    else:
        assert len(sys.argv)==1
        buf=io.StringIO()
        with contextlib.redirect_stdout(buf): report()
        result=buf.getvalue(); save_or_check('output.txt',result)
        print(result.partition('Per-seed mask diagnostics')[0],end='')
        print('output.txt',sha('output.txt'))
