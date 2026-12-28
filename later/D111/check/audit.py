"""Independent paired replay for D111. Use the card's dpy here after replay.py.
No D111 imports, no launches, no source writes. Rebuild from random assignment and the raw answer files.
"""
import sys, os, json, re, hashlib, csv, random, math, statistics, itertools, io
from collections import Counter,defaultdict
from pathlib import Path as P
from datetime import datetime as DT, timezone
sys.dont_write_bytecode=True
import torch
torch.set_num_threads(1)
assert os.nice(0)>=15 and torch.get_num_threads()==1
D=P('../20261227-burn-D111').resolve()
A=P('../20261225-burn-D34-reread-v/redo_candidates.jsonl')
B=P('../20261224-wave4-D34/sheet1.txt')
W=P('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_bytes())
def lines(p):return list(map(json.loads,p.read_text().splitlines()))
def dt(t): return DT.fromisoformat(t).timestamp()
def mt(p):return p.stat().st_mtime
out=(D/'output.txt').read_text()
output=io.StringIO()
def emit(*v): print(*v,file=output);print(*v,flush=True)
def match(t):
    assert t in out,('missing or inconsistent source output',t)
    emit('OK',t)
rep=P('replay.txt').read_text()
assert all(sha(p) in rep for p in [W,A,D/'candidates.jsonl',P('PREREG.md'),D/'poem.txt'])
emit(rep.rstrip())
emit('D111-v document, provenance and independent stats audit; D111 output hash',sha(D/'output.txt'))
for p in ['analyze.py','analyze-registered.py','output-registered.txt','joined.tsv','PREREG.md','poem.txt']:
    assert sha(D/p) in out
assert out.startswith((D/'output-registered.txt').read_text()) and (D/'generation.log').read_text() in out
assert mt(D/'PREREG.md') < dt((D/'generation.log').read_text().split()[2]) < mt(D/'candidates.jsonl')
emit('D111 PREREG sha256',sha(D/'PREREG.md'),'precedes generation. Registered output is byte prefix. Generation log, source versions and table hashes match.')
locks=['generation.lock','g.book.lock','grades.lock','i.book.lock','guesses.lock']
stamps={}; nh=0
for nm in locks:
    lk=load(D/nm); stamps[nm]=dt(lk['at'])
    assert sha(D/nm) in out and lk['at'] in out
    for name,h in lk['hash'].items():
        p=D/name
        assert p.resolve().is_relative_to(D) and not p.is_symlink() and sha(p)==h and mt(p)<=mt(D/nm),name
        nh+=1
    emit(nm,lk['at'],len(lk['hash']),'hashes valid')
assert all(stamps[x]<stamps[y] for x,y in itertools.pairwise(locks))
assert mt(D/'guesses.lock')<mt(D/'joined.tsv')
assert 'grades.lock' in load(D/'i.book.lock')['hash']
assert {'key.json','PREREG.md'}<=set(load(D/'g.book.lock')['hash'])
assert len(list(D.glob('*.started')))==len(list(D.glob('*.ended')))==8
ids=set(); times=[]
for role,letter in itertools.product('gi','abcd'):
    tag=role+letter; fd=D/tag
    st,en=(load(D/(tag+ex)) for ex in ['.started','.ended'])
    t1,t2=dt(st['at']),dt(en['at'])
    assert en['rc']==0 and st['stdin']=='/dev/null'
    assert st['command']==['agent-cli','-p','profile','chat','--oneshot','--ignore-user-config','-t','file','-m','gpt-6.3-astra','--provider','openai-codex','--reasoning','high','--in',str(fd),'-q','Read BRIEF.md and carry it out completely.']
    assert stamps[role+'.book.lock']<=t1<t2<=stamps['grades.lock' if role=='g' else 'guesses.lock']
    times += [(t1,1),(t2,-1)]
    banner=(D/(tag+'.log')).read_text().splitlines()[0];assert banner.startswith('Session: ');ids.add(banner)
    assert sha(fd/'BRIEF.md')==sha(D/(role+'a')/'BRIEF.md')
    assert set(f.name for f in fd.iterdir())=={'BRIEF.md',*(f'{k}{i}.txt' for k in ['answer','page'] for i in range(1,5))}
    assert mt(fd/'BRIEF.md')<=t1
    if role=='i': assert mt(fd/'BRIEF.md')>mt(D/'grades.lock')
    at={}
    for i in range(1,5):
        assert mt(fd/f'page{i}.txt')<=t1
        at[i]=mt(fd/f'answer{i}.txt'); assert t1<=at[i]<=t2+0.001
    emit(tag,'final answer mtime order',sorted(at,key=at.get),'span %.3f s'%(max(at.values())-min(at.values())), 'UTC',*(DT.fromtimestamp(t,timezone.utc).isoformat() for t in at.values()))
assert len(ids)==8
peak=max(itertools.accumulate(delta for t,delta in sorted(times)))
assert peak<=2
emit(nh,'hash references,',len(ids),'session banners, peak',peak,'grade lock before identification books before guess lock before joined table. No read trace; time metadata cannot prove page-opening order or subjective blindness.')
emit('Process caveat: grade BRIEFs request writing each answer before reading the next page. gb final files out of order; gc final files very closely spaced. Rewrites or batching cannot be distinguished. This is not the registered global two-stage lock.')

# Reconstruct layout by spans between the original non-layout characters.
def disp(t):
    assert t[0]=='~' and '/' not in t
    j=[i for i,c in enumerate(t) if c not in {'~',' ','\n'}]
    return ''.join(t[a]+('/' if b-a>1 and t[a] not in '。，？！' else '') for a,b in itertools.pairwise(j))+t[j[-1]]
assert sha(B)=='049d5dd37832dfc192123772a6887b50fa7e0b0eaffd297849a331bdb75a0477'
old=[line[4:] for line in B.read_text().splitlines() if line and line[0]!='#']
oldviews=[(disp(a),disp(b)) for k,s,ok,a,b in lines(A) if k==1 and ok]
assert Counter(old)==Counter(itertools.chain.from_iterable(oldviews))
l=list(map(len,old)); budget=round(statistics.mean(l))
match(f'D34 sheet1: n={len(l)} displayed mean={statistics.mean(l):.4f} median={statistics.median(l):.1f} range={min(l)}..{max(l)}; nearest integer mean = {budget}')
match(f'D34-reread historical, not fresh: shorter identifies CUT {sum(len(b)<len(a) for a,b in oldviews)}/{sum(len(b)!=len(a) for a,b in oldviews)}')
assert budget==73
allraw=lines(D/'candidates.jsonl'); keep={}; views={}
for i,(s,ok,a,b) in enumerate(allraw):
    assert s==111270001+i and len(a)==len(b)==97
    pair=[disp(t[:81]) for t in (a,b)]; other=[disp(t)[:budget] for t in (a,b)]
    assert min(map(len,pair))>=40 and all(len(v)==budget for v in other)
    assert all(os.path.commonprefix((r,v))==min([r,v],key=len) for r,v in zip(pair,other))
    assert (len(os.path.commonprefix(pair))<40)==ok==(other[0][:40]!=other[1][:40])
    if ok:
        keep[s]=(a,b); views[s,'R']=pair; views[s,'V']=other
S=list(keep); N=len(S)
assert N==192 and S[-1]==allraw[-1][0] and set(old).isdisjoint(itertools.chain.from_iterable(views.values()))
match(f'Fresh consecutive seeds {allraw[0][0]} through {S[-1]} candidates {len(allraw)} excluded by divergence only {len(allraw)-N} retained {N} extended beyond 96 draws 0')
match('Internal ~ in raw draws ON / CUT '+' '.join(str(sum(arms[j][1:81].count('~') for arms in keep.values())) for j in [0,1]))
for j,arm in enumerate(['ON','CUT']):
    r,v=[[views[s,f][j] for s in S] for f in 'RV']; lens=list(map(len,r)); dx=[budget-x for x in lens]
    match(f'{arm} R mean {statistics.mean(lens):.4f} min {min(lens)} max {max(lens)} V mean {statistics.mean(map(len,v)):.4f} V-R mean {statistics.mean(dx):+.4f} V shorter/same/longer {sum(x<0 for x in dx)} {dx.count(0)} {sum(x>0 for x in dx)} removed/added code points {sum(max(-x,0) for x in dx)} {sum(max(x,0) for x in dx)}')
    for f,texts in zip('RV',[r,v]):
        match(f'{f} slashes total {sum(t.count("/") for t in texts)} terminal slash {sum(t.endswith("/") for t in texts)} mean non-punctuation non-layout {statistics.mean(len(re.sub("[。，？！/]","",t)) for t in texts):.4f}')
changed=sum(views[s,'R']!=views[s,'V'] for s in S)
match(f'both texts identical between formats {N-changed} at least one changed {changed}')

# Reconstruct design independently, with phase and sheet-specific id numbers obtained by replaying shuffles.
g=random.Random(1113427); order=S.copy(); g.shuffle(order)
assign=defaultdict(list)
for block in range(4):
    comb=list(itertools.product('AB',repeat=2))*12; g.shuffle(comb)
    for s,(x,y) in zip(order[48*block:48*(block+1)],comb,strict=True):
        for session,side,fmt in zip(('ab','cd')[block//2],(x,y),('RV','VR')[block%2]): assign[session].append((s,fmt,side))
key=load(D/'key.json'); data={}; cues=0
for session in 'abcd':
    u=assign[session][:48]; v=assign[session][48:]; g.shuffle(u);g.shuffle(v)
    assert len(set(s for s,_,_ in u+v))==96
    assert Counter((f,x) for s,f,x in u+v)=={z:24 for z in itertools.product('RV','AB')}
    for page in range(1,5):
        ix=12*(page-1); items=u[ix:ix+12]+v[ix:ix+12];g.shuffle(items)
        assert Counter(f for s,f,c in items)=={'R':12,'V':12}
        pg=D/('g'+session)/f'page{page}.txt'; pi=D/('i'+session)/pg.name
        assert pg.read_bytes()==pi.read_bytes()
        pages=pg.read_text().rstrip('\n').split('\n\n')
        answers=[(D/(r+session)/f'answer{page}.txt').read_text().splitlines() for r in 'gi']
        for num,((seed,f,cut),q,ga,ia) in enumerate(zip(items,pages,*answers,strict=True),start=24*(page-1)+1):
            assert key[session][num-1]==dict(seed=seed,fmt=f,cut=cut)
            ontext,cuttext=views[seed,f]; texts={'AB'[cut=='A']:ontext,cut:cuttext}
            assert q==f'{num:03d}\nA  {texts["A"]}\nB  {texts["B"]}'
            gid,a,b,pr,why,cue=ga.split(); iid,guess,basis=ia.split()
            assert gid==iid==f'{num:03d}' and a in '012' and b in '012' and pr in ('A','B','=')
            assert guess in ('A','B') and basis in list('lsrou')
            marks=dict(A=int(a),B=int(b)); on=marks['AB'[cut=='A']]; ct=marks[cut]
            assert ((pr=='=' and why=='-' and a==b) or (pr!='=' and marks[pr]==max(marks.values()) and why in list('srh')))
            assert 2<=len(cue)<=8 and any(cue in t for t in texts.values()); cues+=1
            winner=0.5 if pr=='=' else int(texts[pr]==cuttext)
            lon=len(ontext);lcut=len(cuttext)
            short='tie' if lon==lcut else ('ON' if lon<lcut else 'CUT')
            assert (seed,f) not in data
            data[seed,f]=dict(seed=seed,fmt=f,sheet=session,num=num,cut_side=cut,on=on,cut=ct,top_delta=(ct==2)-(on==2),preference=pr,win=winner,reason=why,cue=cue,cue_exact=1,guess=guess,correct=int(texts[guess]==cuttext),basis=basis,short=short,lon=lon,lcut=lcut,ontext=ontext,cuttext=cuttext)
assert set(data)==set(views) and set(key)==set('abcd') and all(len(key[x])==96 for x in key)
assert all(data[s,'R']['sheet']!=data[s,'V']['sheet'] for s in S)
with (D/'joined.tsv').open() as file:
    tab=list(csv.DictReader(file,delimiter='\t'))
    assert tab==[{k:str(v) for k,v in data[idx].items()} for idx in sorted(data)]
emit('1113427 assignment, all role pages and key exactly recovered. 4 graders + 4 guessers; each session 48 R + 48 V, 24 per side by format, 12 R + 12 V per page, no repeated seed. 2 cohorts of 96. All 4 side patterns 12 times per cohort by direction.')
emit('joined.tsv',len(tab),'rows x',len(tab[0]),'fields exact. Grades',2*len(tab),'preferences',len(tab),'guesses',len(tab),'cue excerpts exact',cues)
match('joined.tsv sha256 '+sha(D/'joined.tsv'))

# Independent statistical computations, in counts. Wilson via inverting score-test quadratic.
z=1.959964
def wi(k,n):
    aa=n*n+z*z*n; bb=2*n*k+z*z*n; cc=k*k
    return tuple((bb+j*math.sqrt(bb*bb-4*aa*cc))/(2*aa) for j in (-1,1))
def rate(k,n):
    lo,hi=wi(k,n);return f'{k}/{n} = {k*100/n:.2f}% [{lo*100:.2f}, {hi*100:.2f}]'
# Rather than indexing each variable for each draw, resample weights once and use integer dot products.
bootweights={}
def boot(v):
    n=len(v)
    if n not in bootweights:
        indices=torch.randint(n,(10000,n),generator=torch.Generator().manual_seed(0))
        bootweights[n]=torch.zeros_like(indices).scatter_add_(1,indices,torch.ones_like(indices))
    assert all(type(t)==int for t in v)
    b=sorted((bootweights[n]@torch.tensor(v,dtype=torch.int64)).tolist())
    return tuple(t/n for t in (sum(v),b[250],b[9749]))
def interval(v):
    p,l,h=boot(v);return f'{100*p:+.2f} pp [{100*l:+.2f}, {100*h:+.2f}]'
def exact(k,n):
    return sum(math.comb(n,i) for i in range(n+1) if abs(n-2*i)>=abs(n-2*k))/2**n
def field(fmt,var,seeds=S): return [data[s,fmt][var] for s in seeds]
def diff(var,seeds=S):return [data[s,'V'][var]-data[s,'R'][var] for s in seeds]
def p3(f,seeds):
    w=field(f,'win',seeds); k=w.count(1); n=len(w)-w.count(.5)
    return boot(field(f,'top_delta',seeds))[1]>-.15 and n>0 and wi(k,n)[1]>=.5
for f in 'RV':
    emit('FORMAT',f)
    for name in ['on','cut']:
        r=field(f,name); top=r.count(2)
        match(f'{name.upper()} marks 2/1/0 {top} {r.count(1)} {r.count(0)} top '+rate(top,N))
    topgap=field(f,'top_delta');win=field(f,'win');acc=field(f,'correct')
    match('top-mark change CUT minus ON '+interval(topgap)+f' gains {topgap.count(1)} losses {topgap.count(-1)} same {topgap.count(0)} excludes -5 pp loss {boot(topgap)[1]>-.05}')
    n=N-win.count(.5); assert n==N
    match('preference CUT '+rate(sum(win),n)+f' ON {n-sum(win)} ties {N-n} reasons '+str(dict(Counter(field(f,'reason')))))
    match('forced identification CUT correct '+rate(sum(acc),N)+' cue counts '+str(dict(Counter(field(f,'basis')))))
    match('prefer A among decisions '+rate(field(f,'preference').count('A'),n)+' guess A '+rate(field(f,'guess').count('A'),N))
    assert p3(f,S) and wi(sum(acc),N)[0]>.5
    match(f+' P3 PASS (lower > -0.15: True decisions and preference upper >= 0.5: True ) ID HIGH')
    match(f+' stress: zero CUT top marks, actual ON; change '+interval([-int(v==2) for v in field(f,'on')])+' passes lower > -15 pp True')
    for k in 'abcd':
        ss=[s for s in S if data[s,f]['sheet']==k]; summ=[field(f,z,ss).count(2) for z in ['on','cut']]
        match(f'sheet {k} n {len(ss)} ON/CUT top {summ[0]} {summ[1]} CUT wins / ties / right IDs / reported length '+ ' '.join(map(str,[sum(field(f,'win',ss)),field(f,'win',ss).count(.5),sum(field(f,'correct',ss)),field(f,'basis',ss).count('l')])))
    subs=[data[s,f] for s in S if data[s,f]['short']!='tie']; m=len(subs); short=sum(x['short']=='CUT' for x in subs)
    if m:
        match('shorter = CUT '+rate(short,m)+f' shorter = ON {m-short} equal lengths {N-m} tie-half score {short+(N-m)//2}/{N}')
        match('shorter guessed CUT '+rate(sum(x['guess']==(x['cut_side'] if x['short']=='CUT' else 'AB'[x['cut_side']=='A']) for x in subs),m)+' shorter preferred '+rate(sum(x['win']==(x['short']=='CUT') for x in subs),m))
    else: assert f=='V' and m==0
    emit('Shorter cue eligible',m,'top-mark -15 pp and preference 0.5 P3 rule; always-1 always-A insensitive grade also passes:',boot([0]*N)[1]>-.15 and wi(field(f,'cut_side').count('A'),N)[1]>=.5)
match('D111 P3 persistence: BOTH PASS | R identification HIGH | V identification HIGH')
pvals={}
for var in ('correct','win'):
    delta=diff(var);k=delta.count(1);j=delta.count(-1);n=k+j
    pvals[var]=exact(k,n)
    pairs=Counter(zip(field('R',var),field('V',var)))
    match(f'{var} n {N} both 0 {pairs[0,0]} R only {j} V only {k} both 1 {pairs[1,1]} agree {N-n} change '+interval(delta)+f' p={pvals[var]:.6f}')
adj={};mx=0
for idx,(v,p) in enumerate(sorted(pvals.items(),key=lambda a:a[1])):
    mx=min(1,max(mx,(len(pvals)-idx)*p));adj[v]=mx
match('Holm p: identification %.6f preference %.6f'%(adj['correct'],adj['win']))
match('top-rate gap V minus R '+interval(diff('top_delta')))
match('Winners agree %d/%d; forced ID correct in both %d/%d.'%(diff('win').count(0),N,sum(x*y for x,y in zip(field('R','correct'),field('V','correct'))),N))
for s in S[:3]:
    for f in 'RV':
        a,b=views[s,f]; w=['ON','CUT'][data[s,f]['win']]
        match(f'{s} {f} ON {len(a)} {a[-18:]} CUT {len(b)} {b[-18:]} winner {w} ID correct {data[s,f]["correct"]}')
assert views[111270006,'R'][1].endswith('風聲。') and views[111270006,'V'][1].endswith('風聲。我們的花。我')
assert all(data[111270006,f]['win']==0 for f in 'RV')
for cat,keyname,tags in [('shorter','short',['CUT','ON','tie']),('reader','sheet',list('abcd')+['ab','cd'])]:
    for tag in tags:
        sub=[s for s in S if data[s,'R'][keyname] in tag]; totals=[sum(field(f,var,sub)) for var in ['correct','win','top_delta'] for f in 'RV']
        match(f'R {cat} {tag} {len(sub)} '+' '.join(map(str,totals)))

# Exact discrete planning; integrate all rejection cells, not the source threshold search.
def mass(n,k,p):return math.comb(n,k)*(p**k)*((1-p)**(n-k))
high=[k for k in range(N+1) if wi(k,N)[0]>.5]
match(f'n {N} high Wilson flag >= {min(high)}')
for prob in [.55,.6,.65]:
    match(f'high ID flag probability if true {prob:.2f}: {math.fsum(mass(N,k,prob) for k in high):.4f}')
reject={n:[k for k in range(n+1) if exact(k,n)<=.05] for n in range(N+1)}
for disco,diffsize in itertools.product([.25,.50],[.05,.1,.15]):
    q=(disco+diffsize)/(2*disco)
    power=math.fsum(mass(N,n,disco)*mass(n,k,q) for n,ks in reject.items() for k in ks)
    match(f'paired exact two-sided power at discordance {disco:.2f} abs change {diffsize:.2f}: {power:.4f}')
match(f'top mark gap approximate 95% halfwidth if discordance 38/120 at null: {z*math.sqrt(38/120/N):.4f}')

# Audit the actual brief and proposed follow-up; retain contextual anchors for numeric receipts.
for fname in ['brief.md','index_line.txt','followups.json']:
    body=(D/fname).read_text(); nums=re.findall(r'[+\-]?\d+(?:\.\d+)?(?:/\d+)?%?',body)
    missed=[t for t in nums if t not in out]
    assert not missed,(fname,missed)
    if fname=='brief.md':
        assert body.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ') and re.findall('^## (.+)$',body,re.M)==['Verified','What it means','Open questions']
    if fname=='index_line.txt':assert len(body.splitlines())==1
    if fname=='followups.json':
        follow=load(D/fname);assert len(follow)==1 and set(follow[0])=={'title','goal'}
    emit(fname,sha(D/fname),f'numeric tokens {len(nums)}/{len(nums)}, none missing:',*nums)

# Supplementary verifier-only sensitivity, not substitute decision rules.
emit('Additional checks (not registered D111 outcomes):')
for f in 'RV':
    # For a no-cue null, hold guess sides fixed within format and session. CUT is a uniform 24-subset per session. Convolve numbers of correct calls.
    null={0:1};den=1
    for ch in 'abcd':
        ss=[s for s in S if data[s,f]['sheet']==ch]; a=field(f,'guess',ss).count('A');acc=Counter()
        for both in range(max(0,a-24),min(24,a)+1):
            ways=math.comb(a,both)*math.comb(48-a,24-both)
            for t,w in null.items():acc[t+24-a+2*both]+=w*ways
        den*=math.comb(48,24);null=acc
    assert sum(null.values())==den
    hits=sum(field(f,'correct'))
    p=sum(w for t,w in null.items() if abs(t-96)>=abs(hits-96))/den
    emit(f,'identification sharp no-cue null conditional on session A totals; two-sided exact balanced-side p=%.8g'%p)
    ss=[s for s in S if data[s,f]['sheet'] in 'ad']
    emit(f,'grade sensitivity: a,d only (not matched across formats); n',len(ss),'top delta',interval(field(f,'top_delta',ss)),'preference',rate(sum(field(f,'win',ss)),len(ss)),'P3',p3(f,ss))
    ss=[s for s in S if all(data[s,b]['sheet'] in 'ad' or data[s,b]['num']<=24 for b in 'RV')]
    emit(f,'paired subset if dropping pages after first in b,c: n',len(ss),'top delta',interval(field(f,'top_delta',ss)),'preference',rate(sum(field(f,'win',ss)),len(ss)),'P3',p3(f,ss))
emit('Paired subset V-R preference',interval(diff('win',ss)), 'not a replacement analysis.')
emit('D111-v original computational checks completed. D111-v deviations: none. Weights SHA256 final',sha(W))
assert sha(W) in rep
P('output.txt').write_text(output.getvalue())
