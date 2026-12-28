"""D142-v. Arithmetic, source provenance, numbers, control and isolated sheet audit.
Run after replay.py and sensitivity.py. All paths external to this folder are read-only.
"""
from pathlib import Path
import sys,hashlib,json,re,math,csv,gzip,random,io,collections
sys.dont_write_bytecode=True
import torch as t
t.set_num_threads(1);t.set_default_dtype(t.float64);t.set_grad_enabled(False)
P=Path.cwd();assert P.name=='20261227-burn-D142-v'; D=P.parent/'20261227-burn-D142'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
load=lambda name:t.load(P/name,weights_only=True,map_location='cpu')
orig=(D/'output.txt').read_text(); lines=['']+orig.splitlines(); out=io.StringIO()
def note(*a): print(*a,file=out)
def check(s):
    assert s in orig,s
    note(s)
def tab(name):
    with (D/name).open() as f:return list(csv.DictReader(f,delimiter='\t'))
def timing(*files):
    ts=[(D/p).stat().st_mtime_ns for p in files];assert ts==sorted(ts),files
    note('mtime order',' < '.join(files))
pre,post=orig.split('\nPOST HOC TV REMATCH',1)
prehash=hashlib.sha256(pre.encode()).hexdigest()
assert prehash in (D/'EXTRA.md').read_text() and prehash in (D/'rematch.py').read_text()
note('Registered report prefix SHA256',prehash,'unchanged in supplement')
for fn in ('PREREG.md','analyze.py','main.pt','texts.jsonl.gz','reader.key.json','finished.json','poem.txt','controls.tsv','ratings.tsv','confirm.py','report.py','rematch.py','rematched.tsv','EXTRA.md'):
    assert sha(D/fn) in orig;note('D142 SHA256',fn,sha(D/fn))
for fn in ('output.txt','brief.md','index_line.txt','followups.json'):
    note('D142 SHA256',fn,sha(D/fn))
assert sha(D/'controls.tsv') in (D/'EXTRA.md').read_text()
for reader in ('iris','fern'):
    timing('PREREG.md','analyze.py',reader+'/sheet.txt',reader+'/scores.txt','reader-lock.txt','main.pt','finished.json','controls.tsv','EXTRA.md','rematch.py','rematched.tsv','output.txt','brief.md')
    assert {x.name for x in (D/reader).iterdir()}=={'sheet.txt','BRIEF.md','scores.txt'}
assert sha(D/'iris/BRIEF.md')==sha(D/'fern/BRIEF.md')
for line in (D/'reader-lock.txt').read_text().splitlines():
    h,name=line.split();assert h==sha(D/name) and h in pre
    note('Reader lock verified',name,h)
assert (D/'checked.txt').read_text().strip() in orig
note('Original pre-report checks, reader locks and supplement pins OK; chronology is local evidence, not external attestation.')

# Crosswalk to the relevant evidence, not just a token hit anywhere in the file.
ledger={2:[1],4:[1],8:[180],10:[39,41,42],12:[1,14,15,16,19,25,26],14:[3,4,18,323],20:[112,113,114,115,116,120],21:[137,138,139,140,141,145],22:[88,89,90,91,92,96],24:[20],26:[1,20,21,94,99,183,189,218,224],27:[98,100,101,108,170,180,191],28:[97,102,103,172,173],30:[15,252,254,261,272,274,275],32:[15,328,330,341,343,344],34:[278,297,303],38:[298,297,299],39:[301,300,302],41:[304,306,309,310],45:[148,163]}
idx={1:[1,88,89,96,98,180,297,300]}
for fn,refs in [('brief.md',ledger),('index_line.txt',idx)]:
    content=(D/fn).read_text().splitlines();acc=0
    if fn=='index_line.txt':assert len(content)==1
    else:assert all(x in content for x in ['tags: [daughter-eim1, brief, runner-astra]','## Verified','## What it means','## Open questions'])
    for j,line in enumerate(content,1):
        toks=re.findall(r'[+\-]?\d+(?:\.\d+)?(?:/\d+)?',line)
        if not toks:continue
        assert j in refs,(j,toks)
        for tok in toks:
            assert tok in orig and any(re.search(r'(?<![0-9.])'+re.escape(tok)+r'(?![0-9]|\.\d)',lines[r]) for r in refs[j]),(j,tok,refs[j])
        note(fn,'line',j,'-> D142 output lines',','.join(map(str,refs[j])),':',' '.join(toks));acc+=len(toks)
    note(fn,'matched numeric tokens',acc,'missing 0')
follow=json.loads((D/'followups.json').read_text()); assert len(follow)==1 and set(follow[0])=={'title','goal'}
assert all(k in follow[0]['goal'] and k in orig for k in ['+2.2775','1000','96/96','83/96'])
note('followups.json',len(follow),'proposal: observed +2.2775 per 1000, 96/96 to 83/96 corroborated. 0.8 is a future cutoff, not an observation.')

# Paired ordinary empirical bootstrap. Derive weights by counting flattened indices with row offsets.
R=3000; N=1024; L=64; C=96
stream=t.Generator().manual_seed(1422704)
def draw(n):
    which=t.randint(0,n,(R,n),generator=stream)+n*t.arange(R)[:,None]
    counts=t.bincount(which.flatten(),minlength=R*n).reshape(R,n)
    assert (counts.sum(1)==n).all()
    return t.vstack((t.ones(n),counts.double()))
mult=draw(N)
def triple(z):
    a,b=t.quantile(z[1:],t.tensor([.025,.975])).tolist();return float(z[0]),a,b
def summary(z):return '%+.4f [%+.4f, %+.4f]'%triple(z)
def exponent(z):return '%.3f [%.3f, %.3f]'%tuple(math.exp(x) for x in triple(z))
pt=load('verified.pt'); stats=pt['stats']; samples=pt['counts']
# Reconstruct the individual cell table including observed counts and mass per draw.
for k,vals in stats.items():
    p,q=vals.sum(0)[:2].tolist();counts='- -' if k not in samples else '%d %d'%tuple(samples[k].sum(0)[:2].tolist())
    s=f'{k} {p:.3f} {q:.3f} {1000*p/(N*L):.3f} {1000*q/(N*L):.3f} {math.log(p/q):+.4f} {counts}'
    assert s in lines,s
    if k in ['B','AO','AM','B:B','AO:O','AO:B','AO:M','AM:O','AM:B','AM:M']:note('recomputed',s)
note('All',len(stats),'cell rows including fixed, slot-conditioned and own-layout checks reproduced. 3000 paired whole-seed resamples; 95% intervals.')

def effects(l,site):
    def gap(s):return l[site+'O'+s]-l[site+'M'+s]
    K=gap(':K');F=gap(''); x,y,z=[gap(':'+a) for a in 'OBM']; Q=(x+z)/2; R=(x+y+z)/3
    # Derive donor contrast as the arithmetic mean of log differences between donors within writer.
    o=l[site+'O:O']-l[site+'O:M'];m=l[site+'M:O']-l[site+'M:M']; L=(o+m)/2
    diag=l[site+'O:O']-l[site+'M:M']; E=F-K; attenuation=F-R
    assert abs(L-(diag-Q)).max()<1e-10
    d=dict(K=K,F=F,RO=x,RB=y,RM=z,Q=Q,R=R,E=E,Diag=diag,Atn=attenuation,L=L,Odonor=o,Mdonor=m)
    d.update({'F-Diag':F-diag,'Q-R':Q-R,'R-K':R-K,'Atn-.20E':attenuation-.2*E,'L-.20E':L-.2*E,'Atn/E%':100*attenuation/E,'L/E%':100*L/E,'(R-K)/E%':100*(R-K)/E})
    if site+'O:KH' in l:
        d['KH']=gap(':KH');d['R-KH']=R-d['KH'];d['RB-KH']=y-d['KH']
    if site+'O:self' in l:d['F-ownDiag']=F-gap(':self')
    return d
# Independent ratios via weighted numerator / denominator instead of subtracting pooled logs.
for kind,section in [('mass',lines[87:171]),('sampled +0.5',lines[182:216]),('OUT tag 85',lines[217:251])]:
    logs={};note('Analysis:',kind)
    for k,mass in stats.items():
        obs=(kind.startswith('sampled') and k in samples)
        total=mult@(samples[k] if obs else mass)
        if obs:total+=.5
        logs[k]=t.log(total[:,2 if kind.startswith('OUT') else 0]/total[:,1])
    allD={a:effects(logs,a) for a in 'ASH'}
    for a,d in allD.items():
        for k,z in d.items():
            if kind!='mass' and k not in ('F','K','E','RO','RB','RM','R','Atn','L','F-Diag','R-K'):continue
            s=f'{a} {k} '+summary(z)
            if kind!='mass':s+=' '+exponent(z)
            elif k in ('K','F','RO','RB','RM','R','Diag','E','Atn','L','KH','Q','R-K'):s+=' ratio '+exponent(z)
            assert s in [line.strip() for line in section],(kind,s)
            if a=='A' or kind=='mass':note(s)
    if kind!='mass':continue
    for k in ('K','F','RO','RB','RM','R','L','Atn'):
        a,h,s=(allD[u][k] for u in 'AHS');check('H-S '+k+' '+summary(h-s)+' A-H-S '+summary(a-h-s))
    stock=logs['B:O']-logs['B:M'];check('B stock writer O vs M layouts '+summary(stock)+' '+exponent(stock))
    for a in ['B','AO','AM','SO','SM','HO','HM']:
        suffix=a[-1] if a in ('B','AO','AM') else 'self';key=a+':'+suffix; v=logs[key]-logs[a]
        diff=(mult@stats[key]-mult@stats[a])*1000/(N*L)
        check(a+' own-free '+summary(v)+' '+exponent(v)+' old '+summary(diff[:,0])+' new '+summary(diff[:,1]))
    d=allD['A']; lo=lambda k:triple(d[k])[1];hi=lambda k:triple(d[k])[2]
    assert lo('E')>0 and hi('Atn-.20E')<0 and hi('L-.20E')<0 and lo('L')>0 and lo('Atn')<0<hi('Atn')
    assert triple(allD['H']['F']-allD['S']['F'])[1]>0 and triple(allD['H']['R'])[1]>0
    check('RULE 20% material: REFUTED for material amplification | Atn unresolved L positive H-S free positive H matched positive')
    note('20%% of point excess %.4f; paired bootstrap SD of Atn %.4f, L %.4f. Adequate for that threshold; not an equivalence test at zero.'%(.2*float(d['E'][0]),float(d['Atn'][1:].std()),float(d['L'][1:].std())))

# Verify absolute ranks & all TSV contrasts for the independent 96-row control comparison.
def score(mm):
    r={k:(v[:C,0].sum()/v[:C,1].sum()).log() for k,v in mm.items()}
    d=effects(r,'A'); res={'A.'+k:float(d[k]) for k in ('K','F','RO','RB','RM','R','E','Atn','L','F-Diag')}
    for a in 'HS':
        for sub,suffix in [('K',':K'),('F',''),('RB',':B')]:res[a+'.'+sub]=float(r[a+'O'+suffix]-r[a+'M'+suffix])
    return res
ctrl=load('rechecked-controls.pt'); scores=[score(v) for v in [stats]+ctrl]
for f,tv,tol,portion in [('controls.tsv','testTV',.05,pre),('rematched.tsv','TV',.001,post)]:
    records=tab(f);ref=records[0];assert len(records)==len(scores)==20
    if f=='controls.tsv':
        for a,b in zip(records,scores):
            assert max(abs(float(a[k])-n) for k,n in b.items())<5.1e-9
    else:assert max(abs(float(ref[k])-n) for k,n in scores[0].items())<1e-10
    err=[abs(float(rec[k])/float(ref[k])-1) for rec in records[1:] for k in ref if k.endswith('.'+tv)]
    bad=sum(x>tol for x in err);note(f,'TV misses',bad,'/',len(err),'tolerance %.1f%%'%(100*tol));assert bad==(11 if f=='controls.tsv' else 0)
    for k,head in scores[0].items():
        values=sorted(abs(float(r[k])) for r in records[1:]);beats=sum(a>=abs(head) for a in values)
        target='%s PC %+.4f %sabs median %.4f max %.4f >=PC %d/19'%(k,head,'rematched ' if f=='rematched.tsv' else '',values[9],max(values),beats)
        if f=='controls.tsv':target=target.replace('abs median','abs random median')+' plus-one %.3f'%((1+beats)/20)
        assert target in portion,target
        if f=='rematched.tsv':assert ('Post hoc '+('%s PC %+.4f max %.4f >=PC %d/19'%(k,head,max(values),beats))) in (P/'sensitivity.txt').read_text()
        note(f,target)
note('Both direction panels reproduced. 19 random axes; 11/114 out of 5% held-out band; 114/114 within 0.1% in sample only; no registered specificity pass.')

# Sense: raw digits -> original balanced random blocks. Independent excerpt extraction by character transition.
key=json.loads((D/'reader.key.json').read_text()); ratings=tab('ratings.tsv'); assert len(ratings)==len(key)==len({v[3] for v in key})==672
raw={}
with gzip.open(D/'texts.jsonl.gz','rt') as fp:
    for line in fp:
        a,i,s=json.loads(line);raw[a,i]=s
rng=random.Random(1422702); pool=list(range(N));rng.shuffle(pool)
groups=['B','AO','AM','B:B','AO:B','AM:B','X'];marks=t.zeros(2,12,7,3,dtype=t.int64)
seen=0;cls=collections.Counter(); scram=0
for r,reader in enumerate(('iris','fern')):
    page=(D/reader/'sheet.txt').read_text().splitlines(); digits=[''.join(s.split()) for s in (D/reader/'scores.txt').read_text().splitlines()]
    assert len(page)==336 and len(digits)==12 and all(re.fullmatch('[012]{28}',s) for s in digits)
    for b in range(12):
        draws=groups*4;rng.shuffle(draws)
        for j,arm in enumerate(draws):
            row=pool.pop();loc=b*28+j
            assert key[seen]==[reader,b,arm,row]
            txt=raw['B' if arm=='X' else arm,row]; cuts=[k+1 for k,c in enumerate(txt) if k and not c.isalpha() and txt[k-1].isalpha()][:3]
            cls[len(cuts)]+=1
            piece=txt[:cuts[-1]] if cuts else txt
            if arm=='X':
                letters=[c for c in piece if c.isalpha()];rng.shuffle(letters);letters=iter(reversed(letters))
                modified=''.join(next(letters) if c.isalpha() else c for c in piece);scram+=int(piece!=modified);piece=modified
            score=int(digits[b][j]);marks[r,b,groups.index(arm),score]+=1;shown=piece.replace('\n','⏎')
            assert page[loc]==shown and list(ratings[seen].values())==[reader,str(b+1),str(loc+1),arm,str(row),str(score),shown]
            seen+=1
assert (marks.sum(-1)==4).all();note('Reader inputs, hidden assignments, scores, rating rows:',seen,'unique seed rows; number of clauses',dict(cls),'scrambles changed',scram)
for reader,z in [('iris',marks[0]),('fern',marks[1]),('both',marks.flatten(0,1))]:
    for k,a in enumerate(groups):
        no,part,full=map(int,z[:,k].sum(0));n=no+part+full
        check(f'{reader} {a} {no} {part} {full} usable {part+full}/{n} fully {full}/{n}')
blocks=[draw(12) for _ in range(2)]; comps=[('B','X'),('B:B','B'),('AO:B','AO'),('AM:B','AM'),('AO','B'),('AM','B'),('AO:B','B:B'),('AM:B','B:B')]
for cut in (1,2):
    good=marks[:,:,:,cut:].sum(-1).double(); p=sum(blocks[i]@good[i] for i in range(2))/96
    note('Sense threshold',cut,'margin -0.15; calibration >=0.20 and lower >0')
    for a,b in comps:
        z=p[:,groups.index(a)]-p[:,groups.index(b)];v,lower,upper=triple(z)
        if b=='X':tag='calibration '+('PASS' if v>=.20 and lower>0 else 'FAIL')
        else:tag='NI '+('pass' if lower>-.15 else 'not shown')+' decrease '+('detected' if upper<0 else 'not shown')
        s=a+' minus '+b+' '+summary(z)+' '+tag
        assert s in lines[305:313] if cut==1 else s in lines[314:322],s
        note(s)
# A ceiling cannot generate any between-block variation in B. Check the gist conclusions
# descriptively with unpooled score (Newcombe/Wilson) intervals; not a new pass criterion.
def score_ci(x,n=96):
    z=1.959963984540054;p=x/n;d=1+z*z/n;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d;mid=(p+z*z/(2*n))/d
    return p,mid-h,mid+h
note('Verifier-only check on zero observed free B failures: unstratified independent Wilson/Newcombe 95% differences, fixed readers; not a replacement rule.')
for a,b in comps:
    (p,p0,p1),(q,q0,q1)=[score_ci(int(marks[:,:,groups.index(i),1:].sum())) for i in (a,b)]
    note(a,'vs',b,'[%+.4f, %+.4f]'%(p-q-math.hypot(p-p0,q1-q),p-q+math.hypot(p1-p,q-q0)))
assert sha(D/'output.txt')==hashlib.sha256(orig.encode()).hexdigest()
assert sha(P/'PREREG.md')=='f5f388301471b87bec1bde5237337e815ac8db02287f9ce4d4a796d903bd15dc'
note('D142-v verifier prereg unchanged. All programmed checks PASS.')
for name in ['replay.py','sensitivity.py','audit.py']:note('D142-v SHA256',name,sha(P/name))
text=(P/'paths.txt').read_text()+'\n'+(P/'sensitivity.txt').read_text()+'\n'+out.getvalue()
(P/'output.txt').write_text(text)
print('D142-v: checks passed, output.txt lines',len(text.splitlines()),'SHA256',sha(P/'output.txt'))
