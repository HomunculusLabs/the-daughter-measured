"""D88-v graph and claim audit. Run via dpy audit.py after dpy replay.py.
The graph comes from independent stock argmaxes. Find cycles by global in-degree
peeling rather than a per-start search. No D88 scripts imported or executed.
"""
from pathlib import Path
from collections import Counter, defaultdict, deque
import csv, hashlib, json, math, statistics, random, re
from types import SimpleNamespace as Row
from datetime import datetime
from os import getcwd
HERE=Path(getcwd()); SRC=HERE.with_name('20261225-burn-D88')
assert HERE.name=='20261225-burn-D88-v'
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def text(name): return (SRC/name).read_text()
def records(name):
    with (SRC/name).open(newline='',encoding='utf8') as f: return list(csv.DictReader(f,delimiter='\t'))
def show(s): return s.replace(' ','␠').replace('\n','⏎')
def pct(p): return f'{100*p:.2f}%'
def frac(k,n): return f'{k}/{n} = {pct(k/n)}'
logfile=(HERE/'output.txt').open('w',encoding='utf8')
def log(*a):
    print(*a,file=logfile,flush=True); print(*a,flush=True)
ver=(HERE/'replay.log').read_text(); assert ver.endswith('REPLAY PASS\n')
log(ver.rstrip()); log('\nD88-v | global graph, tables, controls and claims')
files=json.loads(Path('source_initial.json').read_text())
assert files=={f.name:digest(f) for f in SRC.iterdir() if f.is_file()}
log('All',len(files),'D88 files unchanged vs source_initial.json; original output.txt',files['output.txt'])
receipt=text('output.txt'); lines=['']+receipt.splitlines()
assert receipt.startswith(text('compute.log')) and receipt.endswith('DONE | checks PASS | analyzed all registered arms\n')
for f in ('PREREG.md','analyze.py','report.py','edges.jsonl','samples.jsonl','alphabet.json','poem.txt','openings.tsv','samples.tsv','orbits.tsv','basins.tsv'):
    assert files[f] in receipt
    log('authenticated against D88 output',f,files[f])
when=lambda f: datetime.fromtimestamp((SRC/f).stat().st_mtime).astimezone()
chrono=['PREREG.md','analyze.py','alphabet.json','edges.jsonl','samples.jsonl','compute.log','report.py','output.txt','brief.md']
assert [when(f) for f in chrono]==sorted(when(f) for f in chrono)
log('Compatible chronology (not independent timestamping):','; '.join(f+' '+when(f).isoformat(timespec='seconds') for f in chrono))
abc=json.loads(text('alphabet.json')); N=len(abc); assert N==384
idx={c:i for i,c in enumerate(abc)}
def order(s): return tuple(idx[c] for c in s)
def root(block):
    # Test divisors by direct concatenation; canonicalize by token IDs only.
    for d in range(1,len(block)+1):
        if len(block)%d==0 and block[:d]*(len(block)//d)==block:
            return min(((block+block)[k:k+d] for k in range(d)),key=order)
    raise AssertionError('empty block')
def love(p): return any(a=='愛' and b=='你' for a,b in zip(p,p[1:]+p[:1]))
def decompose(nxt):
    assert set(nxt.values())<=set(nxt)
    incoming=Counter(nxt.values()); q=deque(v for v in nxt if not incoming[v]); dead=[]
    while q:
        v=q.popleft(); dead.append(v); w=nxt[v]; incoming[w]-=1
        if incoming[w]==0: q.append(w)
    bare=set(nxt)-set(dead); loops={}; route={}
    while bare:
        first=next(iter(bare)); v=first; cyc=[]
        while True:
            bare.remove(v); cyc.append(v); v=nxt[v]
            if v==first: break
        key=min(cyc,key=order); loops[key]=cyc
        for v in cyc: route[v]=(key,0,v)
    for v in reversed(dead):
        key,dist,page=route[nxt[v]]; route[v]=(key,dist+1,page)
    return loops,route
# Engine controls: distinct phases spelling the same cyclic text, shared suffix,
# long transient that must not be mistaken for a proof within the cap, seam.
a=('我你'*33)[:65]; b=('你我'*33)[:65]; fake='愛'+a[1:]
control={a:a,b:b,fake:a}; previous=fake
for tok in abc[100:165]: control[tok*65]=previous; previous=tok*65
cl,cr=decompose(control)
assert len(cl)==2 and cr[a][0]!=cr[b][0] and cr[fake]==(a,1,a) and cr[previous][1]+1>64
assert root(a[:64])==root(b[:64]) and root('我我我愛')!=root('我我我我')
assert love('你。愛') and not love('你。愛。')
log('Synthetic controls PASS: independent phases; shared last 64 but not a cycle; chain beyond cap; perturbed period; seam-only 愛你.')
E={r['state']:r for r in map(json.loads,Path('scored.jsonl').read_text().splitlines())}
def out(s): return E[s]['out']
nextpage={s:(s+out(s))[64:] for s in E if len(s)==65}
assert all(len(x)==65 for x in nextpage.values())
loops,route=decompose(nextpage)
# Read the *first* 64 characters of each recurrent page, not the emitted word.
# These are consecutive tiles of the infinite cyclic text at a different origin.
word={k:root(''.join(s[:64] for s in cyc)) for k,cyc in loops.items()}
for k,cyc in loops.items():
    P=word[k]; L=len(P)
    assert len(cyc)==math.lcm(64,L)//64 and root(''.join(out(s) for s in cyc))==P
    assert all((s+out(s))[1:]==(s+out(s))[1:L+1]*(128//L)+(s+out(s))[1:1+128%L] if L<=128 else True for s in cyc)
log('Peeled',len(nextpage),'slide states;',sum(map(len,loops.values())),'cyclic states in',len(loops),'state orbits,',len(set(word.values())),'primitive text cycles across all regimes.')
forms=['raw','marked']; design=[('raw',.05,8),('marked',.05,8),('raw',.10,4),('raw',.85,1)]
G={}; M={}; reaches=set(); maxproof=0

def classify(x):
    global maxproof
    k,d,entry=route[x]; proof=d+len(loops[k])
    assert proof<=64
    maxproof=max(maxproof,proof)
    for it in range(proof): reaches.add(x); x=nextpage[x]
    assert x==entry
    return k,d,entry
for form in forms:
    for i,c in enumerate(abc):
        prompt=('~' if form=='marked' else '')+c
        stem=prompt+out(prompt); assert len(stem)==129
        initial=stem[64:]; k,h,entry=classify(initial); p=word[k]; d=len(p)
        proof=129+64*(h+len(loops[k])); entrylen=129+64*h
        # Reject an onset with even one mismatch d letters ahead through two returns.
        seq=stem
        while len(seq)<max(proof+64*len(loops[k]),257): seq+=out(seq[-65:])
        gen=seq[len(prompt):]; j=max((z+1 for z in range(len(gen)-d) if gen[z]!=gen[z+d]),default=0)
        lead=gen[j:j+d]
        assert seq[entrylen-65:entrylen]==entry==seq[proof-65:proof] and j+len(prompt)<=entrylen
        assert root(lead)==p and gen[j:]==(lead*(len(gen)//d+1))[:len(gen)-j]
        init=math.exp(E[prompt]['lp05']); stay=math.prod(math.exp(E[s]['lp05']) for s in (entry,nextpage[entry]))
        G[form,i]=Row(f=form,i=i,c=c,prompt=prompt,s=initial,k=k,p=p,h=h,proof=proof,entry=entry,entrylen=entrylen,skip=j,lead=lead,seq=seq,init=init,stay=stay)
for r in map(json.loads,text('samples.jsonl').splitlines()):
    f,t,a,i,seq=(r[n] for n in ('form','temp','rep','id','text'))
    g=G[f,i]; k,h,entry=classify(seq[192:]); p=word[k]
    diff=next((z+1-len(g.prompt) for z,c in enumerate(seq) if g.seq[z]!=c),0)
    assert diff>=0 and (diff or g.k==k)
    key=f,t,a,i; assert key not in M
    M[key]=Row(f=f,t=t,a=a,i=i,c=abc[i],k=k,p=p,h=h,diff=diff,seed=r['seed'],g=g,same=g.p==p)
assert set(M)=={(f,t,r,i) for f,t,n in design for r in range(n) for i in range(N)}
assert reaches==set(nextpage)
log('Greedy',len(G),'sampled',len(M),'max edges to proof',maxproof,'cap 64; censored 0; all stored states reachable.')
# Cross-check all summary maps, deriving their IDs only by actual contents.
O=records('orbits.tsv'); B=records('basins.tsv'); R=records('openings.tsv'); S=records('samples.tsv')
assert (len(O),len(B),len(R),len(S))==(len(loops),len(set(word.values())),len(G),len(M))
ck={x['page65']:x['orbit'] for x in O}; pk={x['canonical']:x['motif'] for x in B}
assert len(set(ck.values()))==len(O) and len(set(pk.values()))==len(B)
C={k:ck[show(k)] for k in loops}; P={p:pk[show(p)] for p in word.values()}
bykey={r['orbit']:r for r in O}; bytext={r['motif']:r for r in B}
raw=[G['raw',i] for i in range(N)]; marked=[G['marked',i] for i in range(N)]
def arm(f,t): return [v for (ff,tt,_,_),v in M.items() if (ff,tt)==(f,t)]
allsets={'raw':raw,'marked':marked,**{f+'_'+format(t,'.2f'):arm(f,t) for f,t,n in design}}
occ={f:Counter(x.k for x in xs) for f,xs in allsets.items()}; use={f:Counter(x.p for x in xs) for f,xs in allsets.items()}
errs=[]
def near(a,b):
    e=abs(float(a)-b); errs.append(e); assert e<1e-10,(a,b,e)
for k,cyc in loops.items():
    row=bykey[C[k]]; p=word[k]
    assert row['motif']==P[p] and int(row['letters'])==len(p) and int(row['blocks'])==len(cyc)
    for v in ['05','10']: near(row['p'+v+'_whole_return'],math.exp(math.fsum(E[s]['lp'+v] for s in cyc)))
    assert all(int(row[f])==occ[f][k] for f in allsets)
for p,label in P.items():
    row=bytext[label]
    assert len(show(p))==len(p)==len(row['read_as'])==int(row['period_letters']) and row['read_as'] in show(p+p)
    assert sorted(row['orbits'].split())==sorted(C[k] for k in loops if word[k]==p)
    assert all(int(row[f])==use[f][p] for f in allsets)
    for f in forms: assert row[f+'_openers']==show(''.join(g.c for g in allsets[f] if g.p==p))
seen=set()
for row in R:
    key=row['form'],int(row['id']); x=G[key]; assert key not in seen; seen.add(key)
    assert (row['input'],row['orbit'],row['motif'],row['rotation_at_onset'],row['first_257_incl_prompt'])==(show(x.prompt),C[x.k],P[x.p],show(x.lead),show(x.seq[:257]))
    assert tuple(int(row[n]) for n in ('period_letters','period_blocks','skip_generated','entry_total','proof_total'))==(len(x.p),len(loops[x.k]),x.skip,x.entrylen,x.proof)
    near(row['p_verbatim_to_length129_T005'],x.init); near(row['p_verbatim_next128_from_entry_T005'],x.stay)
    for t in [.05,.1,.85]:
        assert row['destinations_T'+format(t,'.2f')].split()==[P[M[f,t,a,x.i].p] for f,tt,n in design if (f,tt)==(x.f,t) for a in range(n)]
seen=set()
for row in S:
    key=row['form'],float(row['T']),int(row['rep']),int(row['id']); x=M[key]; assert key not in seen; seen.add(key)
    assert (int(row['seed']),row['input'],row['first_differing_draw'],row['greedy_motif'],row['freeze_orbit'],row['freeze_motif'])==(x.seed,show(x.g.prompt),str(x.diff or ''),P[x.g.p],C[x.k],P[x.p])
    assert tuple(int(row[n]) for n in ('on_orbit_at_257','extra_blocks_until_entry','same_orbit','same_motif'))==(x.h==0,x.h,x.g.k==x.k,x.same)
log('All TSV fields checked: openings',len(R),'samples',len(S),'orbits',len(O),'basins',len(B),'max probability difference',max(errs))
# Check statements at the actual output lines, not by isolated numeric substrings.
checks=0
def at(line,*parts):
    global checks
    for val in parts:
        assert str(val) in lines[line],(line,val,lines[line]); checks+=1

def omit(c): return c in '~＊\n 。，？！'
log('\nIndependent recalculation | original output line references')
for form,title,lineno in [('raw','raw',53),('marked','marked',76),('raw','raw_no_signs',99),('marked','marked_no_signs',122)]:
    xs=[x for x in allsets[form] if title==form or not omit(x.c)]
    n=len(xs); cnt=Counter(x.p for x in xs); top5=sum(v for _,v in cnt.most_common(5)); unique=len(set(x.s for x in xs)); orbs=len(set(x.k for x in xs))
    singleton=sum(v==1 for v in cnt.values()); first=sum(x.h==0 for x in xs); latest=max(x.proof for x in xs); rapid=sum(x.proof<=1025 for x in xs)
    loves=sum(love(x.p) for x in xs); echo=sum(x.c in x.p for x in xs); period=Counter(len(x.p) for x in xs); skips=[x.skip for x in xs]
    start=statistics.mean(x.init for x in xs); stay=statistics.mean(x.stay for x in xs)
    at(lineno,f'GREEDY {title} N {n} unique_first_pages {unique} orbits {orbs} motifs {len(cnt)} singleton_motifs {singleton} ')
    at(lineno+1,f'by_1025 {rapid}/{n}',f'on_first_slide {first}/{n}',f'confirmation_max_length {latest}')
    at(lineno+2,f'top5 {top5}/{n} = {top5/n:.6f} = {pct(top5/n)}')
    at(lineno+3,f'愛你 {loves}/{n} = {loves/n:.6f} = {pct(loves/n)}',f'contains_opening {echo}/{n}')
    at(lineno+4,'period_char_hist '+' '.join(f'{k}:{period[k]}' for k in sorted(period)))
    at(lineno+6,f'median {statistics.median(skips)} max {max(skips)} ')
    at(lineno+7,f'draws {129-len(xs[0].prompt)} {start:.8f} on cycle 128 {stay:.8f}')
    log(f'L{lineno} {title} N={n} unique first pages {unique} orbits {orbs} refrains {len(cnt)} singleton {singleton}, on first slide 129 {first}/{n}; proof by 1025 {rapid}/{n} latest {latest}; periods {min(period)} to {max(period)}, skip median {statistics.median(skips)} max {max(skips)}')
    log('top five',frac(top5,n),'愛你',frac(loves,n),'opening in refrain',frac(echo,n),'mean initial and on-cycle',f'{start:.8f} {stay:.8f}')
    if title=='raw':
        A=rapid/n>=.90 and top5/n>=.50; Btest=loves/n>=.50; D=stay>=.95 and stay-start>=.15
        at(273,f'A {A} repeated_by_1025 {rapid/n:.6f} bar 0.90; top5 {top5/n:.6f} bar 0.50')
        at(274,f'B {Btest} circular 愛你 {loves/n:.6f} bar 0.50')
        at(276,f'D {D} P_exact_first_128 {start:.8f} = {pct(start)} P_exact_cycle_128 {stay:.8f} = {pct(stay)} bar 0.95; gap {stay-start:+.8f}', 'bar 0.15')
        log('L276 D',D,'T=0.05 128 draws',pct(start),pct(stay),'difference',f'{100*(stay-start):+.2f} pp')
        for rank,(p,k) in enumerate(cnt.most_common(5),1):
            name=bytext[P[p]]['read_as']; at(62+rank,'BASIN '+P[p]+' '+name+' canonical '+show(p),f'size {k}/{n} ')
            log('  raw rank',rank,name,k)
shared=sum(a.p==b.p for a,b in zip(raw,marked)); at(145,f'same_opening_same_motif {shared}/{N} '); log('L145 raw/marked same text',frac(shared,N))
for line,pr in [(153,'愛'),(160,'春'),(178,'~春')]:
    g=G['marked' if len(pr)>1 else 'raw',idx[pr[-1]]]; s=show(g.seq[len(pr):][:32]); at(line,f'input {pr} first32_generated {s} skip {g.skip} repeats_from_here {show(g.lead)} canonical {show(g.p)}')
    log('L'+str(line),pr,s,'skip',g.skip,'repeat',g.lead,'rotation',bytext[P[g.p]]['read_as'])
assert G['raw',idx['愛']].seq.startswith('愛你。~我也聽見了。我也聽見了。')
for f,pr,unit in [('raw','春','我也愛你。~'),('marked','春','春來了。'),('raw','愛','我也聽見了。')]: assert G[f,idx[pr]].p==root(unit)
# Exploratory examples independently checked, including equality of the actual entry pages.
worst=min(raw,key=lambda x:x.stay); rare=[x for x in raw if x.p==worst.p]; assert len({x.entry for x in rare})==1 and worst.p==root('君。~君。')
trial=[x for x in arm('raw',.05) if x.g.p==worst.p]; kept=sum(x.same for x in trial); switched=sum(x.p==root('君。~') for x in trial); names=''.join(g.c for g in rare)
at(186,f'P128 cycle entry {worst.stay:.8f} = {pct(worst.stay)}',f'君。~君。 openers {names} own_retention {kept}/{len(trial)}',f'君。~:{switched},')
log('L186 raw weakest',names,'common page for 君。~君。 P128',pct(worst.stay),'own',frac(kept,len(trial)),'to 君。~',switched)
h=G['marked',idx['喚']]
per=next(i for i in range(1,65) if all(h.s[j]==h.s[j%i] for j in range(65)))
breakat=next(j for j in range(129,len(h.seq)) if h.seq[j]!=h.seq[j-per]); predicted=h.seq[breakat-per]; actual=h.seq[breakat]
at(182,f'input ~喚 skip {h.skip} ','repeats_from_here '+show(h.lead)); at(188,f'period {per} still_matches_after_page_for {breakat-129} first_wrong_total {breakat+1}',f'expected {predicted} actual {actual} eventual 喚我。喚你。')
log('L182,188 ~喚 first slide period',per,'further matches',breakat-129,'next predicted',predicted,'actual',actual,'skip generated',h.skip,'true',h.lead)
log('\nNear-zero recomputation: chance by averaging each actual destination’s match over all candidate opener labels.')
for (form,t,r),line in zip(design+[('raw',.05,8)],[192,208,224,240,254]):
    clean=line==254; label=form+('_no_signs' if clean else '')
    sample=[x for x in arm(form,t) if not clean or not omit(x.c)]; base=[g for g in allsets[form] if not clean or not omit(g.c)]
    n=len(sample); assert n==r*len(base)
    own=sum(x.same for x in sample); on=sum(not x.h for x in sample); same=sum(not x.diff for x in sample)
    diverged=[x for x in sample if x.diff]; cameback=sum(x.same for x in diverged); early=sum(x.diff<=16 for x in diverged)
    q={p:statistics.mean(p==y.p for y in base) for p in set(x.p for x in sample)}
    chance=statistics.fmean(q[x.p] for x in sample); lift=own/n-chance
    byrep=[sum(x.a==a and x.same for x in sample)/len(base) for a in range(r)]
    at(line,f'MC {label} T {t:.2f} replicates {r} draws_per_sample {257-len(base[0].prompt)} N {n} ')
    at(line+1,f'on_cycle {on}/{n} = {on/n:.6f} = {pct(on/n)} ')
    at(line+2,f'own_text_basin {own}/{n} = {own/n:.6f} = {pct(own/n)} marginal_chance {chance:.6f} = {pct(chance)} lift {lift:+.6f}')
    at(line+3,f'verbatim {same}/{n} = {same/n:.6f} = {pct(same/n)} broke_then_same_text {cameback}/{len(diverged)}',f'diverged_by_draw_16_among_divergences {early}/{len(diverged)}')
    at(line+4,f'range {pct(min(byrep))} to {pct(max(byrep))}')
    log('L'+str(line),label,f'T={t:.2f} reps {r} to length 257 draws {257-len(base[0].prompt)}','on',frac(on,n),'same motif',frac(own,n),'chance',pct(chance),'verbatim',frac(same,n))
    log('replicate range',pct(min(byrep)),'to',pct(max(byrep)),'diverged then same',frac(cameback,len(diverged)),'by draw 16',frac(early,len(diverged)))
    if r>1:
        for j in [0,1]:
            vals=defaultdict(list)
            for x in sample: vals[x.i].append(int(x.same)-j*q[x.p])
            ss=math.fsum(sum((v-statistics.fmean(vv))**2 for v in vv) for vv in vals.values())
            se=math.sqrt(ss/(r*(r-1)))/len(base); at(line+5+j,f'SE {se:.6f}')
            log('fixed-opener',('retention','lift')[j],f'SE={se:.6f}')
    ctest=own/n>=.60 and lift>=.15
    if line==192:
        Ctest=ctest; at(275,f'C {Ctest} T=0.05 own basin {own/n:.6f} bar 0.60; lift {lift:.6f} bar 0.15')
        # Extra power check: simultaneous, one-sided 95% Hoeffding bounds under
        # independent draws, no identical-probability assumption across openers.
        # Per-draw lift is 1{g(i)=Y} - P_uniform_opener(g=Y), bounded in [-qmax,1].
        bound=math.sqrt(math.log(2/.05)/(2*n)); qmax=max(Counter(g.p for g in base).values())/len(base)
        log('Audit-only simultaneous 95% lower limits if tapes independent: retention',pct(own/n-bound),'vs 60%; lift',f'{100*(lift-(1+qmax)*bound):.2f} pp vs 15 pp')
        assert own/n-bound>=.60 and lift-(1+qmax)*bound>=.15
        # Permute identities at the opener level, keeping all replicates of an
        # opener together. Counts and dependencies within an opener are preserved.
        rng=random.Random(88261225); labs=[g.p for g in base]; perm=[]
        for _ in range(500):
            rng.shuffle(labs); perm.append(sum(labs[x.i]==x.p for x in sample)/n)
        log('Audit-only shuffled labels (seed 88261225): mean',pct(statistics.mean(perm)),'max',pct(max(perm)),'passing C',sum(v>=.60 and v-chance>=.15 for v in perm),'of',len(perm))
    log('Would pass registered raw T=0.05 C thresholds:',ctest, '(descriptive only outside primary arm)')
verdict_tests=[A,Btest,Ctest,D]
cut='SUPPORTED' if all(verdict_tests) else ('PARTIALLY SUPPORTED' if any(verdict_tests) else 'REFUTED')
at(277,f'VERDICT {cut} {sum(verdict_tests)}/4')
log('L273-277 raw registered A B C D:',verdict_tests,cut,f'{sum(verdict_tests)}/4')
# The worker's floating-point discrepancy is a historical instrument reading, not
# the numerical difference between our own rerun and the generator.
at(38,"'replayed_argmax': 221248", "'reused_MC': 1523123", "'replayed_MC': 538189",'max_abs_logp_err 1.2e-14','unique_edges_including_prompts 2695')
at(50,f'{len(G)} greedy, {len(M)} sampled; censored 0')
assert 1523123+538189==2061312 and 221248+538189+5*(128+127+64)==761032
for line in (8,10,12,14,16,18): at(line,'DIRECT stock _push all characters match','[65, 129, 193]')
log('D88 L38 original instrument max_abs_logp_err 1.2e-14 as logged (analyze.py:121-133,219-220); threshold 1e-9. Counts reconcile. Direct checks L8,10,12,14,16,18.')
log('Checked',checks,'labeled source fragments against recalculated statistics and original gates.')
# Exhaustive numeric token audit by brief line, with source lines pinned. These
# include identifiers; mapping checks are IN ADDITION to the semantic tests above.
anchors={2:[1],4:[1],8:[1,5,53,277],10:[47],12:[47,53,54,57,59],14:[55],18:[63],19:[64],20:[65],21:[66],22:[67],24:[56],26:[192],30:[192,193,194,195],31:[224,225,226,227],32:[240,241,242,243],34:[192,194,195,196,256],36:[186,276],38:[47,56,76,79,145,208,210],40:[38,50],44:[192,195],46:[182,188]}
idxlines=[1,5,53,54,55,56,76,192,194,277]
regex=r'(?:\d+/)?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][-+]?\d+)?%?'
for name in ('brief.md','index_line.txt'):
    num=0
    for lineno,row in enumerate(text(name).splitlines(),1):
        tokens=re.findall(regex,row)
        if not tokens: continue
        ref=anchors[lineno] if name=='brief.md' else idxlines
        for value in tokens:
            assert any(value in lines[l] for l in ref),(name,lineno,value,ref)
        log(name,lineno,'→ D88 output',','.join(map(str,ref)),':',' '.join(tokens))
        num+=len(tokens)
    atokens=f'{num}/{num}'
    assert 'PASS '+name+' numeric strings in output.txt: '+atokens in text('verify.txt')
    log(name,'numeric occurrences',atokens)
assert all(s in text('brief.md') for s in ['tags: [daughter-eim1, brief, runner-astra]','## Verified','## What it means','## Open questions'])
assert len(text('index_line.txt').splitlines())==1
assert files=={f.name:digest(f) for f in SRC.iterdir() if f.is_file()}
log('Source integrity after audit PASS. AUDIT COMPLETE.')
logfile.close()
