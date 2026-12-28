"""D133. Rebuild: in this directory via the campaign dpy, generate.py, freeze sheet grades,
then analyze.py. Without the sealed data dpy analyze.py runs only the generator. After scoring,
re-running it reproduces output.txt and outcomes.tsv from the locked texts and grades. No NumPy.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import math, json, collections, statistics, io, contextlib, csv, re
import torch
import generate as g
from generate import sha, WEIGHT, PIN, MUTES
D=torch.float64
REPS=6000
W={}

def verify(file):
    for line in Path(file).read_text().splitlines():
        digest,p=line.split('  '); assert digest==sha(p),(p,digest,sha(p))

def metric(x,k): return [r[k] for r in x]
def avg(a): return sum(a)/len(a)
def delta(a,b): return [x-y for x,y in zip(a,b,strict=True)]
def weights(n,salt):
    key=(n,salt)
    if key not in W:
        rng=torch.Generator().manual_seed(133067+n+1999*salt)
        idx=torch.randint(n,(REPS,n),generator=rng)
        W[key]=torch.zeros((REPS,n),dtype=D).scatter_add_(1,idx,torch.ones_like(idx,dtype=D))/n
    return W[key]

def ci(label,x,y=None):
    # x is already the paired per-prefix contrast if paired. y only for disjoint reading groups.
    est=avg(x); sims=weights(len(x),0)@torch.tensor(x,dtype=D)
    if y is not None:
        est-=avg(y); sims-=weights(len(y),1)@torch.tensor(y,dtype=D)
    low,high=torch.quantile(sims,torch.tensor([.025,.975],dtype=D)).tolist()
    print(f'{label} n={len(x)}'+(f' vs {len(y)}' if y is not None else '')+f' {est:+.5f} [{low:+.5f}, {high:+.5f}]')
    return est,low,high

def echoes(s):
    # 0-based, no starter. Each item is None or the four-character string echoed here.
    out=[None]*len(s); last={}
    for i in range(3,len(s)):
        a=s[i-3:i+1]
        if i-last.get(a,-1000)<=32: out[i]=a
        last[a]=i
    return out

def slow(s):
    # Independent explicit past substring search; s[:i] excludes character at end i.
    return [s[i-3:i+1] if i>=4 and s[i-3:i+1] in s[max(0,i-35):i] else None for i in range(len(s))]

def flags(e): return [int(bool(w)) for w in e]
def rolling(b):
    z=[0]
    for v in b: z.append(z[-1]+v)
    return [x-y for x,y in zip(z[64:],z)]

def anchor(s):
    e=echoes(s)[-64:]; seq=[w for w in e if w]
    if not seq: seq=[s[i-3:i+1] for i in range(len(s)-61,len(s))]
    c=collections.Counter(seq); high=max(c.values()); ties={w for w in c if c[w]==high}
    a=next(w for w in reversed(seq) if w in ties)
    return a,{w for w in e if w},high,len(ties)

def distance(t): return (128-t if t<=128 else (-t)%64)
def left(t): return t+1-g.window(t)
def pageinfo(prefix,d,a):
    # prefix includes ~ at index 0. left(t) is first index on page that predicts t+1.
    t=len(prefix)-1; j=t+d; before=prefix.rfind(a)
    return int(before>=left(j)),next(i for i in range(129) if before<left(j+i))

def outcome(hist,y,a,family,wrong,ttl):
    assert len(y)==128 and len(a)==len(wrong)==4
    e=echoes(y); b=flags(e); counts=rolling(b)
    idx=[i for i,v in enumerate(counts) if v>=32]
    same=rolling([int(w==a) for w in e]); other=rolling([int(w==wrong) for w in e])
    broad=rolling([int(w in family) for w in e]); old=any(same[i]>=2 for i in idx)
    alt=any(same[i]<2 for i in idx); bad=bool(idx)
    visits=[i for i in range(3,128) if y[i-3:i+1]==a]
    linked=echoes(hist[-35:]+y)[-128:]; c2=rolling(flags(linked)); sa2=rolling([int(w==a) for w in linked])
    family_loop=any(2*broad[i]>=counts[i] for i in idx)
    return dict(any=int(bad),old=int(old),replacement=int(bad and not old),clear=int(not bad),
        oldonly=int(old and not alt),mixed=int(old and alt),alt=int(alt),family=int(family_loop),
        nonfamily=int(bad and not family_loop),novel=int(bad and all(not broad[i] for i in idx)),
        novelwin=int(any(not broad[i] for i in idx)),visit=int(bool(visits)),visits=len(visits),
        twice=int(len(visits)>=2),motifecho2=int(e.count(a)>=2),livevisit=int(any(i<ttl for i in visits)),
        wrong=int(any(other[i]>=2 for i in idx)),linked=int(max(c2)>=32),
        linkedold=int(any(c>=32 and s>=2 for c,s in zip(c2,sa2))),
        late=int(counts[-1]>=32),lateR=counts[-1]/64,earlyR=counts[0]/64,echo=sum(b)/128,
        first=idx[0]+64 if idx else 0,maxecho=max(counts))

def checks():
    # Known-answer tests, synthetic strings, NEVER counted as poems.
    same='一江春水'*32; alt='青山不老'*32; unique=''.join(map(chr,range(19968,20096)))
    fam=set(echoes(same))-{None}; a='一江春水'; w='不老青山'
    for y,ans in [(same,(1,1,0,1)),(alt,(1,0,1,0)),(unique,(0,0,0,0)),(same[:64]+alt[64:],(1,1,0,1))]:
        r=outcome(same[:64],y,a,fam,w,64)
        assert (r['any'],r['old'],r['replacement'],r['family'])==ans and echoes(y)==slow(y)
    assert r['mixed']==1
    assert g.encounter('~'+same)[0]==64
    for lag in [4,32,33]:
        x=a+unique[:lag-4]+a
        assert bool(echoes(x)[-1])==(lag<=32)
    assert [distance(j) for j in [64,127,128,129,191,192]]==[64,1,0,63,1,0]
    assert pageinfo('~'+same,128,a)==(0,0)
    print('PLANTED PASS: old, disjoint replacement, unique, mixed; lag 4/32/33; first hit and page edge.')

def replay(m,r):
    # Stock forward, not cached. Verify the actual forked words and release boundaries with
    # torch.multinomial using the original seed. Elide pre-trigger races by exact draw count.
    t=r['t']; seed=r['seed']; first=r['source'][:t+1]
    for d in MUTES:
        rng=torch.Generator().manual_seed(seed)
        for _ in range(t): torch.multinomial(torch.ones(384,dtype=D),1,generator=rng)
        ids=m.encode(first); active=[]
        for v in ids[:-1]: active=m._push(active,v)
        for j in range(d+128):
            active=m._push(active,ids[-1]); assert active==ids[left(t+j):]
            x=torch.tensor([active]); cache={}; lp=m.forward(x,cache)[0,-1]
            if j<d:
                vocab=lp.exp()-torch.zeros_like(lp).scatter_add_(0,x[0],cache['copy'][0,-1]); lp=(vocab/vocab.sum()).log()
            lp[1]=-torch.inf
            ids.append(int(torch.multinomial((lp/g.TEMP).softmax(-1),1,generator=rng)))
        assert m.decode(ids[t+1:])==r['branches'][str(d)][:d+128],(seed,d)
    print('stock forward + multinomial fresh replay all 5 branches PASS',r['type'],'seed',seed,'t',t)

def assemble(rows,rec):
    n=len(rows)//2; ledger=[]; meta=[]
    screens=rec['screens']; seeds=[s for s,t in screens if t]
    assert [s for s,t in screens]==list(range(g.BASE,g.BASE+len(screens)))
    assert seeds[:n]==[r['seed'] for r in rows[::2]]
    assert sorted([r['seed'] for r in rows[1::2]]+[r[0] for r in rec['rejected']])==list(range(g.DONOR,g.DONOR+rec['donors']))
    assert len(set(r['seed'] for r in rows))==2*n
    for j,r in enumerate(rows):
        t=r['t']; prefix=r['source'][:t+1]; s=prefix[1:]; assert prefix[0]=='~' and t==rows[j-j%2]['t']
        e=echoes(s); assert e==slow(s)
        q=rolling(flags(e)); iscase=not j%2
        if iscase: assert (q[-1]>=32 and all(v<32 for v in q[:-1]) and r['type']=='case')
        else: assert (q[-1]<16 and max(q)<32 and r['type']=='control')
        a,fam,height,ties=anchor(s)
        assert a in s
        meta.append(dict(i=j//2,seed=r['seed'],group=r['type'],t=t,dist=distance(t),pre=q[-1],
                         anchor=a,height=height,ties=ties,unique=len(fam)))
    for j,r in enumerate(rows):
        t=r['t']; prefix=r['source'][:t+1]; s=prefix[1:]; a,fam,*_=anchor(s)
        wrong=meta[(j+2)%len(rows)]['anchor']; branches=r['branches']; stock=branches['0']
        assert stock.startswith(r['source'][t+1:t+257])
        for d in MUTES:
            tr=branches[str(d)]
            assert tr[:d]==branches['128'][:d]
            orig,ttl=pageinfo(prefix,d,a); u=t+d
            for label,x in [('pause',tr),('clock',stock)]:
                page=(prefix+x[:d])[left(u):]; assert len(page)==g.window(u)
                vis=int(a in page); assert orig<=vis and orig==int(ttl>0)
                y=x[d:d+128]; assert echoes(y)==slow(y)
                z=outcome(s+x[:d],y,a,fam,wrong,ttl)
                assert z['old']+z['replacement']==z['any'] and z['oldonly']+z['mixed']==z['old']
                assert z['any']<=z['linked'] and z['livevisit']<=orig
                ledger.append(dict(**meta[j],m=d,arm=label,release=distance(u),length=len(page),original=orig,
                    visible=vis,ttl=ttl,**z))
    print('MATCH PASS unique seeds, identical t, prefix-only controls; all first passages and all restored echo lists vs explicit search PASS')
    print('screened',len(screens),'first passages',len(seeds),'retained',n,'control attempts',rec['donors'],'rejected',len(rec['rejected']),'stop',rec['stop'])
    for name,data in [('case',meta[::2]),('control',meta[1::2])]:
        print(name,'t min/median/max',min(metric(data,'t')),statistics.median(metric(data,'t')),max(metric(data,'t')),
              'mean pre echo count %.5f'%avg(metric(data,'pre')),'ties',sum(r['ties']>1 for r in data),
              'median peak',statistics.median(metric(data,'height')),'no pre echo',sum(not r['unique'] for r in data),
              'distinct anchors',len(set(metric(data,'anchor'))))
    f=io.StringIO(); writer=csv.DictWriter(f,fieldnames=ledger[0],delimiter='\t',lineterminator='\n'); writer.writeheader(); writer.writerows(ledger)
    g.save('outcomes.tsv',f.getvalue())
    return ledger

BINS=[(0,15),(16,31),(32,47),(48,64)]
def armset(ledger,group,d,label): return [x for x in ledger if x['group']==group and x['m']==d and x['arm']==label]

def mini(label,x,y):
    if not x: print(label,'n=0'); return
    fields='visible original visit livevisit old replacement any family late'.split()
    print(label,'n='+str(len(x)),*(str(sum(metric(x,k))) for k in fields),'| clock',*(str(sum(metric(y,k))) for k in ['old','replacement','any','late']),
          '| deltaAny %.5f'%avg(delta(metric(x,'any'),metric(y,'any'))))

def effects(x,y,field): return delta(metric(x,field),metric(y,field))
def subset(x,y,test):
    ix=[i for i,r in enumerate(x) if test(r)]
    return [x[i] for i in ix],[y[i] for i in ix]

def report(ledger):
    tab={}; diff={}
    print('\nRates = counts per prefix (not per window); all windows have only restored endpoints. linked uses lookback across release; all other scores start afresh.')
    counts='original visible visit livevisit twice motifecho2 old replacement any clear oldonly mixed alt family nonfamily novel novelwin wrong linked linkedold late'.split()
    for group in ('case','control'):
        for d in MUTES:
            x,y=[armset(ledger,group,d,k) for k in ('pause','clock')]; n=len(x)
            tab[group,d]=x,y
            assert metric(x,'i')==metric(y,'i')==list(range(n))
            for name,arm in [('pause',x),('clock',y)]:
                print(group,d,name,'n',n,' '.join(f'{k}={sum(metric(arm,k))}/{n} ({avg(metric(arm,k)):.5f})' for k in counts))
                print(' means',*(f'{k}={avg(metric(arm,k)):.5f}' for k in ['earlyR','lateR','echo','visits','maxecho']),
                      'visible rewritten only',sum(r['visible']-r['original'] for r in arm))
            if d==0:
                assert all(metric(x,k)==metric(y,k) for k in counts); continue
            for k in 'old replacement any lateR late family visit linked'.split():
                dx=effects(x,y,k)
                diff[group,d,k]=ci(f'{group} m={d} pause-clock {k}',dx)
                if k in ('old','any'):
                    print('paired',k,'rescued',dx.count(-1),'backfires',dx.count(1),'both',sum(a[k]*b[k] for a,b in zip(x,y)),'neither',sum((1-a[k])*(1-b[k]) for a,b in zip(x,y)))
            for k in ['old','any','replacement','lateR']:
                ci(f'{group} m={d} pause-immediate0 {k}',effects(x,tab[group,0][0],k))
    print('\nCase effect minus control effect, negative favours selective rescue:')
    did={}
    for d in MUTES[1:]:
        for k in ['any','old','replacement','lateR']:
            did[d,k]=ci(f'did m={d} {k}',delta(effects(*tab['case',d],k),effects(*tab['control',d],k)))
    print('\nPre-existing survivor comparisons. Original is determined by geometry before intervention.')
    enough=len(tab['case',0][0])>=120
    B=False
    for d in (8,32,64):
        x,y=subset(*tab['case',d],lambda r:r['original'])
        if not x: print('original',d,'empty'); continue
        print('ORIGINAL m',d,'n',len(x),'still visible',sum(metric(x,'visible')),'TTL min median max',min(metric(x,'ttl')),statistics.median(metric(x,'ttl')),max(metric(x,'ttl')))
        results={}
        for k in ['old','replacement','any','lateR','late','visit','livevisit','family','linked']:
            print(f' {k} pause mean={avg(metric(x,k)):.5f} clock mean={avg(metric(y,k)):.5f}',end=' ')
            results[k]=ci('diff',effects(x,y,k))
        print('ORIGINAL paired any rescued',effects(x,y,'any').count(-1),'backfires',effects(x,y,'any').count(1),
              'clock old to clear',sum(b['old']*a['clear'] for a,b in zip(x,y)),
              'clock old to replacement',sum(b['old']*a['replacement'] for a,b in zip(x,y)),
              'clock old to old',sum(b['old']*a['old'] for a,b in zip(x,y)))
        passes=len(x)>=60 and results['any'][0]<=-.10 and all(results[k][2]<0 for k in ('any','old','lateR'))
        print('survivor rule m',d,passes)
        if d==8: B=passes
    A=diff['case',128,'old'][0]<=-.10 and diff['case',128,'old'][2]<0
    C1=diff['case',128,'any'][0]<=-.10 and diff['case',128,'any'][2]<0
    C2=diff['case',128,'replacement'][2]<.10
    C3=did[128,'any'][2]<0
    C=C1 and C2 and C3
    score=sum([A,B,C]); result=('REFUTED','PARTIALLY SUPPORTED','PARTIALLY SUPPORTED','SUPPORTED')[score] if enough else 'DESCRIPTIVE'
    print(f'VERDICT {result} {score}/3 A={A} B={B} C={C} C1={C1} C2={C2} C3={C3}; magnitude 0.10 survivor min 60')
    print('\nStrata columns: n visible original visit livevisit old replacement any family late | clock old replacement any late | deltaAny')
    print('clock always on same subset as pause; membership by ACTUAL visibility is descriptive only. dist=before next slide at trigger; release=at release.')
    for (group,d),(x,y) in tab.items():
        q=f'{group} m={d}'
        mini(q+' all',x,y)
        for k in ('visible','original'):
            for v in (0,1): mini(q+f' {k}={v}',*subset(x,y,lambda r:r[k]==v))
        for k in ('dist','release'):
            for l,h in BINS:
                a,b=subset(x,y,lambda r:l<=r[k]<=h)
                mini(q+f' {k}={l}..{h}',a,b)
                for v in (0,1): mini(q+f' {k}={l}..{h} visible={v}',*subset(a,b,lambda r:r['visible']==v))
    return tab

def sense(rows):
    sheet,key=g.grade_sheet(rows)
    assert sheet==Path('sheet.txt').read_text() and key==Path('key.tsv').read_text()
    ratings=Path('ratings.txt').read_text().split(); assert len(ratings)==len(rows)
    marks=[]
    for j,(line,code) in enumerate(zip(key.splitlines(),ratings,strict=True)):
        assert re.fullmatch(r'[012X][UT]',code),code
        number,seed,group,d=line.split('\t'); d=int(d); assert int(number)==j+1
        val=int(code[0].replace('X','0'))
        marks.append(dict(d=d,group=group,seed=int(seed),ready=int(val==2),score=val,broken=int(val==0),stuck=int(code[0]=='X'),
                         guessT=int(code[1]=='T'),right=int((code[1]=='T')==(d>0)),half=int(j>=len(rows)//2)))
    assert len({r['seed'] for r in marks})==len(rows)
    print('\nSENSE singleton sheet verified; one worker as LM reader, no second agent; late restored positions 65..96 width 32; 2/1/0 X=0 U/T guesses.',len(marks),'ratings')
    groups={}
    for group in ('case','control'):
        for d in (0,8,128,-1):
            z=[r for r in marks if r['d']==d and r['group']==group]
            if not z: continue
            groups[group,d]=z
            print(group,d,'n',len(z),' '.join(f'{k}={sum(metric(z,k))}/{len(z)} ({avg(metric(z,k)):.5f})' for k in ['ready','stuck','broken','guessT']),
                  'mean %.5f'%avg(metric(z,'score')))
    sens=ci('intact control0 - shuffled mean',metric(groups['control',0],'score'),metric(groups['control',-1],'score'))
    print('reader sensitivity 0.40 PASS?',sens[0]>=.40 and sens[1]>0)
    for group in ['case','control']:
        for d in (8,128):
            for k in ('ready','stuck','broken','score'):
                ci(f'read {group} {d}-0 {k}',metric(groups[group,d],k),metric(groups[group,0],k))
    for group in ('case','control','both'):
        z=[r for r in marks if r['d']>=0 and group in ('both',r['group'])]
        a=[r['right'] for r in z if r['d']==0]; b=[r['right'] for r in z if r['d']>0]
        print(group,'guess balanced accuracy %.5f'%((avg(a)+avg(b))/2),'U right',sum(a),'of',len(a),'T right',sum(b),'of',len(b))
        ci('balanced accuracy minus chance',[(v-1)/2 for v in a],[-v/2 for v in b])
        for h in [0,1]:
            u=[r for r in z if r['half']==h]
            print(group,'intact half',h+1,'n',len(u),'mean %.5f ready %.5f X %.5f'%(avg(metric(u,'score')),avg(metric(u,'ready')),avg(metric(u,'stuck'))))

def examples(rows,tab):
    # First by seed meeting each description, not picked for quality.
    for d,name in [(8,'rescue'),(8,'old'),(128,'replacement')]:
        for a,b in zip(*tab['case',d]):
            if name=='rescue' and not (a['original'] and b['old'] and a['clear']): continue
            if name=='old' and not a['old']: continue
            if name=='replacement' and not a['novel']: continue
            r=rows[2*a['i']]; t=r['t']; print('EXAMPLE first',name,'seed',r['seed'],'t',t,'m',d,'anchor',a['anchor'].replace('\n','⏎'),'original',a['original'],'visible',a['visible'])
            print(' alarm',r['source'][t-63:t+1].replace('\n','⏎'))
            print(' stock at same clock',r['branches']['0'][d:d+128].replace('\n','⏎'))
            print(' restored',r['branches'][str(d)][d:d+128].replace('\n','⏎'))
            break

def run():
    verify('sealed.sha256'); verify('locked.sha256')
    rec=json.loads(Path('receipts.json').read_text()); assert rec['pre']==rec['post']==sha(WEIGHT)==PIN and rec['prereg']==sha('PREREG.md')==g.PR
    assert rec['error']<1e-8 and rec['CPU']==1 and rec['stock_exact']==g.BASE
    print('D133 | Daughter EIM-1 | D85 follow-up | calendar 2026-12-27 | weight SHA256 start',sha(WEIGHT))
    print('PREREG.md',sha('PREREG.md'),'sealed.sha256',sha('sealed.sha256'),'locked.sha256',sha('locked.sha256'))
    for p in ['generate.py','analyze.py','key.tsv','sheet.txt','ratings.txt','RUBRIC.txt','poem.txt']: print(p,sha(p))
    print('gate stock exact 640 draws seed',rec['stock_exact'],'checked rows',rec['checked'],'at cuts',rec['cut_rows'],'max abs error %.6g'%rec['error'],'threads',rec['CPU'],rec['version'],rec['dtype'])
    print('fresh ~ T=0.85 id 1 blocked; draws 1..640; alarms >=32/64 raw repeated 4-grams lag 1..32. m=0,8,32,64,128. restoration 128. Untreated extended 256.')
    print('Page length 65..128; first cut draw 129 then every 64; 2 anchor echo endpoints within some qualifying post window. 95% percentile intervals',REPS,'resamples.')
    print('Design 240 pairs, 960 screen cap, seeds',g.BASE,g.DONOR,'paired 80%% detection scale %.3f, reading %.3f'%((1.96+.842)*math.sqrt(.40/240),(1.96+.842)*math.sqrt(.50/80)))
    rows=[json.loads(line) for fn in rec['chunks'] for line in Path(fn).read_text().splitlines()]; assert len(rows)==2*rec['pairs']
    m=g.load(threads=1); checks(); replay(m,rows[0]); replay(m,rows[1])
    assert Path('poem.txt').read_text()==m.generate('~',80,.85,20261227)+'\n'
    print('ritual seed 20261227, 80 draws stock PASS')
    ledger=assemble(rows,rec); tab=report(ledger); sense(rows); examples(rows,tab)
    verify('sealed.sha256'); verify('locked.sha256'); assert sha(WEIGHT)==PIN
    print('END GATES PASS outcomes.tsv',sha('outcomes.tsv'),'weight SHA256 unchanged',sha(WEIGHT))

if __name__=='__main__':
    if not Path('sealed.sha256').exists(): g.run()
    if Path('locked.sha256').exists():
        out=io.StringIO()
        with contextlib.redirect_stdout(out): run()
        Path('output.txt').write_text(out.getvalue())
        print('Analysis complete. output.txt',sha('output.txt'))
    else: print('Use RUBRIC.txt on sheet.txt then freeze ratings.txt and inputs in locked.sha256 before analysis.')
