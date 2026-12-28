"""Auditor for the D133 cold restart experiment. dpy audit.py after replay.py, in -v only.
No import of the generating or scoring programs; derive all fields from texts.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from hashlib import sha256
from collections import Counter, defaultdict, deque
from math import sqrt
import csv,json,tarfile,re,random,statistics
import torch
from functools import lru_cache
torch.set_num_threads(1)
root=Path('../20261227-burn-D133')
src=(root/'output.txt').read_text(); lines=src.splitlines()
sha=lambda b: sha256(b).hexdigest()
read=lambda name:(root/name).read_bytes()
out=Path('output.txt').open('w',encoding='utf8')
def report(*args):
    print(*args,file=out,flush=True); print(*args,flush=True)
report('D133-v independent verification | 2026-12-27 | D85 follow-up | fresh same-model check')
for p in ('blind.sha256','replay.log'):
    s=Path(p).read_text().strip(); report(s)
    if p=='blind.sha256':
        for l in s.splitlines():
            h,name=l.split('  '); assert h==sha(Path(name).read_bytes())
    else: assert 'REPLAY PASS' in s
for name in ('sealed.sha256','locked.sha256'):
    ledger=read(name); assert sha(ledger) in lines[1]
    for l in ledger.decode().splitlines():
        h,f=l.split('  '); assert sha(read(f))==h
    report('Lock verified',name,sha(ledger))
for l in lines[2:9]:
    f,h=l.split(); assert sha(read(f))==h
with tarfile.open(root/'pre-fix.tar') as tar:
    get=lambda x:tar.extractfile(x).read()
    lock=get('locked.sha256'); add=read('PREREG-addendum.md')
    assert sha(lock).encode() in add and sha(read('pre-fix.tar')).encode() in add
    for l in lock.decode().splitlines():
        h,p=l.split('  '); assert sha(get(p))==h
        assert get(p)==(read(p).replace(b'80%% detection',b'80% detection') if p=='analyze.py' else read(p))
    assert get('PREREG.md')==read('PREREG.md') and get('generate.py')==read('generate.py')
    assert sha(read('ratings.txt')).encode() in add
    assert lock.replace(sha(get('analyze.py')).encode(),sha(read('analyze.py')).encode())==read('locked.sha256')
    assert get('analyze.py').index(b'80% detection')<get('analyze.py').index(b'rows=[json.loads')
report('Archive verified: only percent escape + analyzer digest changed. Earlier lock',sha(lock))
assert sha(src.split('\nSUPPLEMENT D133')[0].encode()).encode() in read('continuity.py')
assert sha(read('outcomes.tsv')) in src and sha(read('outcomes.tsv')).encode() in read('continuity.py')
report('Original output SHA256',sha(src.encode()),'table',sha(read('outcomes.tsv')))
for f in ('brief.md','index_line.txt','followups.json'):
    body=read(f).decode(); nums=re.findall(r'[-+]?\d+(?:\.\d+)?%?',body); ratios=re.findall(r'\d+/\d+',body)
    missing=set(t for t in nums+ratios if t not in src)
    report(f,'numeric mentions',len(nums),'distinct',len(set(nums)),'fractions',len(ratios),'missing',sorted(missing))
    assert not missing
    for q in re.findall(r'`([^`]+)`',body):
        if not q.isascii(): assert q in src
assert len(read('index_line.txt').splitlines())==1 and len(json.loads(read('followups.json')))==1
assert re.findall('^## .*$',read('brief.md').decode(),re.M)==['## Verified','## What it means','## Open questions']
rec=json.loads(read('receipts.json'))
assert rec['prereg']==sha(read('PREREG.md')) and rec['stock_exact']==13327001 and rec['error']<1e-8 and rec['cut_rows']>0
report('Author gate: seed',rec['stock_exact'],'cache vs stock rows',rec['checked'],'including cuts',rec['cut_rows'],'max error',rec['error'])
assert all(str(x) in lines[9] for x in (rec['checked'],rec['cut_rows'],f"{rec['error']:.6g}",rec['version'],rec['dtype']))
rows=[]
for p in rec['chunks']:
    part=[json.loads(l) for l in read(p).decode().splitlines()]; assert len(part)==96
    rows+=part
assert len({r['seed'] for r in rows})==len(rows)==480
bank={r['seed']:r for r in rows}; cases=rows[::2]; ctrls=rows[1::2]
assert all(c['t']==r['t'] and c['type']=='case' and r['type']=='control' for c,r in zip(cases,ctrls))
screen=rec['screens']; hits=[(s,t) for s,t in screen if t is not None]
assert [s for s,t in screen]==list(range(13327001,13327001+len(screen)))
assert hits[:240]==[(r['seed'],r['t']) for r in cases] and len(hits)==245 and len(screen)==720
assert len(screen)%24==0 and sum(t is not None for s,t in screen[:-24])<240
# Replay the exact FIFO donor assignment from rejection evidence.
bad={s:(t,a,n) for s,t,a,n in rec['rejected']}; donor=13347001
for lo in range(0,len(cases),48):
    wait=deque(range(lo,lo+48))
    while wait:
        ix=wait.popleft(); t=cases[ix]['t']
        if donor in bad:
            k,alarm,n=bad[donor]; assert t==k and (n>=16 or alarm is not None); wait.append(ix)
        else: assert ctrls[ix]['seed']==donor
        donor+=1
assert donor-13347001==rec['donors']==len(bad)+240
report('Sampler: bare ~, 0.85, first alarm drawn through 640, screened',len(screen),'alarms',len(hits),'kept',len(cases),'controls',len(ctrls),'attempts',rec['donors'],'rejected',len(bad),'FIFO matching PASS')
# Reference implementation: an echo at an endpoint iff the four chars ending
# there occur in the 35 characters strictly to its left (32 possible starts).
def echo(s):
    return ['']*3+[s[j:j+4] if s[j:j+4] in s[max(0,j-32):j+3] else '' for j in range(len(s)-3)]
def blocks(e):
    return [[v for v in e[j:j+64] if v] for j in range(len(e)-63)]
def select(s):
    trigger=[v for v in echo(s)[-64:] if v]
    words=trigger or [s[j:j+4] for j in range(len(s)-64,len(s)-3)]
    c=Counter(reversed(words)); key,high=c.most_common(1)[0]
    return key,set(trigger),high,sum(v==high for v in c.values())
# Simulate the real page starts without using the author's phase formula.
L=[]; next_cut=[]; pos=0
for k in range(1200):
    if k-pos==128: pos+=64
    L.append(pos); next_cut.append(pos+128)
# distance before a cut is defined just BEFORE pushing draw t into the page predicting t+1.
def gap(t):return next_cut[t-1]-t
assert [gap(i) for i in (64,127,128,129,192)]==[64,1,0,63,0]
assert echo('一'*5)[4]=='一'*4 and echo('春夏秋冬'+'水'*28+'春夏秋冬')[-1] and not echo('春夏秋冬'+'水'*29+'春夏秋冬')[-1]
assert max(map(len,blocks(echo('我唱了。'*32))))==64
assert not max(map(len,blocks(echo(''.join(map(chr,range(19968,20096)))))))
report('Echo boundaries: 4-gram, overlap yes, lags 1/32 yes, 33 no. 64-endpoint rolling blocks with >=32; old needs >=2 anchor echoes. Both copies inside 128 on reset.')

def evaluate(prefix,bridge,y,a,fam,decoy):
    t=len(prefix)-1; u=t+len(bridge); s=prefix+bridge+y
    assert len(y)==128
    pages=[s[L[j]:j+1] for j in range(t,len(s))]
    keep=[a in prefix[L[j]:] for j in range(u,len(s))]
    live=keep.index(False); orig=keep[0]
    vis=a in pages[len(bridge)]
    seen=[j for j in range(3,len(y)) if y[j-3:j+1]==a]
    hits=echo(y); wins=blocks(hits); strong=[w for w in wins if len(w)>=32]
    cross=[w for w in blocks(echo(s[1:])[-128:]) if len(w)>=32]
    old=any(w.count(a)>=2 for w in strong); alt=any(w.count(a)<2 for w in strong)
    loop=bool(strong); family=any(sum(z in fam for z in w)*2>=len(w) for w in strong)
    allnew=[not fam.intersection(w) for w in strong]
    count=list(map(len,wins)); during=all(a in pg for pg in pages)
    q=dict(release=gap(u),length=len(pages[len(bridge)]),original=orig,visible=vis,ttl=live,
        any=loop,old=old,replacement=loop and not old,clear=not loop,oldonly=old and not alt,mixed=old and alt,
        alt=alt,family=family,nonfamily=loop and not family,novel=loop and all(allnew),novelwin=any(allnew),
        visit=bool(seen),visits=len(seen),twice=len(seen)>=2,motifecho2=hits.count(a)>=2,livevisit=any(keep[j] for j in seen),
        wrong=any(w.count(decoy)>=2 for w in strong),linked=bool(cross),linkedold=any(w.count(a)>=2 for w in cross),
        late=count[-1]>=32,lateR=count[-1]/64,earlyR=count[0]/64,echo=sum(bool(x) for x in hits)/128,
        first=next((i+64 for i,v in enumerate(count) if v>=32),0),maxecho=max(count))
    return q,during,set().union(*strong)

with (root/'outcomes.tsv').open(newline='') as stream:
    table=list(csv.DictReader(stream,delimiter='\t'))
assert len(table)==4800
arms=(0,8,32,64,128); by=defaultdict(list); tallied=0; checked=0
motifs=[select(r['source'][1:r['t']+1]) for r in rows]
for i,r in enumerate(rows):
    seed=r['seed']; t=r['t']; prefix=r['source'][:t+1]; x=prefix[1:]; e=echo(x)
    sizes=list(map(len,blocks(e))); assert max(sizes[:-1],default=0)<32
    assert sizes[-1]>=32 if r['type']=='case' else sizes[-1]<16
    a,fam,h,nt=motifs[i]; decoy=motifs[(i+2)%len(rows)][0]
    dct=r['branches']; assert dct['0'].startswith(r['source'][t+1:t+257]); assert set(dct)==set(map(str,arms))
    for m in arms:
        assert dct[str(m)][:m]==dct['128'][:m]
        for kind in ('pause','clock'):
            text=dct[str(m) if kind=='pause' else '0']
            q,cont,qualified=evaluate(prefix,text[:m],text[m:m+128],a,fam,decoy)
            q.update(i=i//2,seed=seed,group=r['type'],t=t,dist=gap(t),pre=sizes[-1],anchor=a,height=h,ties=nt,unique=len(fam),m=m,arm=kind)
            cmp=table[tallied]; assert cmp.keys()==q.keys(); tallied+=1
            for field,val in q.items():
                expected=cmp[field]; val=int(val) if isinstance(val,bool) else val
                assert str(val)==expected,(tallied,field,val,expected)
                checked+=1
            q['continuous']=cont
            by[r['type'],m,kind].append(q)
            if r['type']=='case' and m==128 and kind=='pause' and qualified:
                report('Long-pause replacement',seed,'anchor',repr(a),'qualifying echoes common to trigger block',sorted(fam&qualified),'common to ANY pre-fork echo',sorted(qualified&set(e)))
                if seed==13327072:
                    assert a=='。\n月兒' and '\n一年。'*2 in text[m:]
                    report('Example 13327072 verified: 。⏎月兒 -> runs of ⏎一年。')
report('Source files checked:',len(rec['chunks']),'cohorts;',tallied,'outcomes;',checked,'cells; mismatches 0')
ties=sum(nt>1 for _,_,_,nt in motifs[::2]); assert ties==87
report('Trigger ties',ties,'distinct case anchors',len(set(a for a,_,_,_ in motifs[::2])))
# Look up every printed stratum, including joint distance x visibility rows.
def vals(arr,k):return [int(z[k]) if type(z[k])==bool else z[k] for z in arr]
def total(arr,k):return sum(vals(arr,k))
def av(arr,k):return total(arr,k)/len(arr)
def sub(a,b):return [u-v for u,v in zip(a,b,strict=True)]
def pair(g,m):return by[g,m,'pause'],by[g,m,'clock']
def diff(g,m,k):return sub(*(vals(rr,k) for rr in pair(g,m)))
strata=[r for r in lines if re.match(r'^(?:case|control) m=\d+ (?:all|visible=|original=|dist=|release=)',r)]
for l in strata:
    group,opt,rest=l.split(' ',2); m=int(opt[2:]); x,y=pair(group,m)
    rule,payload=rest.split(' n='); inds=list(range(len(x)))
    if rule!='all':
        for op in rule.split():
            k,s=op.split('='); lo,*tail=map(int,s.split('..')); hi=tail[0] if tail else lo
            inds=[i for i in inds if lo<=x[i][k]<=hi]
    xx=[x[i] for i in inds]; yy=[y[i] for i in inds]
    if not inds: assert payload=='0'; continue
    h1,h2,h3=payload.split(' | ')
    assert list(map(int,h1.split()))==[len(inds)]+[total(xx,k) for k in 'visible original visit livevisit old replacement any family late'.split()]
    assert list(map(int,h2.split()[1:]))==[total(yy,k) for k in ['old','replacement','any','late']]
    assert abs(float(h3.split()[1])-(av(xx,'any')-av(yy,'any')))<5.01e-6
assert len(strata)==290
report('All printed phase, release, visibility, original-survival and joint stratum rows matched',len(strata))
# Check the original table and central statements explicitly, not just the presence of digits.
for line,m in zip(read('brief.md').decode().splitlines()[17:22],arms,strict=True):
    xx,yy=pair('case',m)
    data=[m]+[total(xx,k) for k in ('original','old','replacement','any')]+[total(yy,'any')]
    assert list(map(int,re.findall(r'\d+',line)))==data
    report('Table pause | original | old | replacement | any | clock any:',*data)
    for k in ('visible','visit','old','replacement','any','family','linked','late','wrong','novel'):
        for arm,A in [('pause',xx),('clock',yy)]:
            text=next(l for l in lines if l.startswith(f'case {m} {arm} n 240 '))
            assert f' {k}={total(A,k)}/240 ' in text
    report('Case clock -> pause','; '.join(f'{k} {total(yy,k)}/240 -> {total(xx,k)}/240' for k in ['visible','visit','old','replacement','any','family','linked','late','wrong','novel']))
    report('Late echo',f"{av(yy,'lateR'):.5f} -> {av(xx,'lateR'):.5f}")
    rescue=[a for a,b in zip(xx,yy) if b['any'] and not a['any']]
    rs=sum(a['continuous'] for a in rescue)
    report('Any prevented',len(rescue),'caused',diff('case',m,'any').count(1),'continuous rescue',f'{rs}/{len(rescue)}' if rescue else 'n/a','reduction pp %.2f'%((total(yy,'any')-total(xx,'any'))*100/240))
    if m==8:
        assert rs==33 and len(rescue)==58
        for l,h in [(0,15),(16,31),(32,47),(48,64)]:
            A,B=[[r for r in R if l<=r['dist']<=h] for R in [xx,yy]]
            report('Trigger distance',l,h,'clock -> pause',f"{total(B,'any')}/{len(A)}",f"{total(A,'any')}/{len(A)}")
    if m==64:
        for v in [False,True]:
            A=[q for q in xx if q['visible']==v]; report('64 actual visibility',v,'any',f"{total(A,'any')}/{len(A)}")
u,v=pair('control',128)
report('Controls matched first passage age, no prior alarm, <16 echoes. 128 clock -> pause any',f"{total(v,'any')}/240 -> {total(u,'any')}/240")
report('One-sided zero-event 95% upper bound',f'{1-.05**(1/240):.2%}', 'if iid')
report('80% normal power scale with paired discordance 0.40 and independent binary arms worst variance',f'{2.802*sqrt(.4/240):.3f}',f'{2.802*sqrt(.5/80):.3f}')
# Paired bootstrap from raw observations, independent seed as well as original index RNG.
@lru_cache(maxsize=10)
def boot_indices(n,which,independent):
    seed=(892761+n+70*which if independent else 133067+n+1999*which)
    return torch.randint(n,(6000,n),generator=torch.Generator().manual_seed(seed))
def boot(x,y=None,ind=False):
    def means(a,w):
        return torch.tensor(a,dtype=torch.float64)[boot_indices(len(a),w,ind)].mean(dim=1)
    point=sum(x)/len(x); d=means(x,0)
    if y is not None: point-=sum(y)/len(y); d-=means(y,1)
    return (point,*torch.quantile(d,torch.tensor([.025,.975],dtype=torch.float64)).tolist())
def fmt(z):return '%+.5f [%+.5f, %+.5f]'%tuple(z)
def check_ci(s,x,y=None,printline=False):
    expected=next(l for l in lines if l.startswith(s+' n='))
    triple=boot(x,y); comp=list(map(float,re.findall('[+-]\\d+\\.\\d+',expected)))
    assert all(abs(a-b)<.00000501 for a,b in zip(comp,triple,strict=True)),(s,comp,triple)
    if printline:report(s,fmt(triple))
    return triple
report('95% intervals, 6000 draws, original random indices with independent computation (direct row means)')
reported=0
for name in ['case','control']:
    for m in arms[1:]:
        for k in 'old replacement any lateR late family visit linked'.split():
            check_ci(f'{name} m={m} pause-clock {k}',diff(name,m,k),printline=(name=='case' and k in ('any','old','lateR','replacement'))); reported+=1
        for k in 'old any replacement lateR'.split():
            check_ci(f'{name} m={m} pause-immediate0 {k}',sub(vals(pair(name,m)[0],k),vals(pair(name,0)[0],k))); reported+=1
for m in arms[1:]:
    for k in 'old replacement any lateR'.split():
        check_ci(f'did m={m} {k}',sub(diff('case',m,k),diff('control',m,k)),printline=(m==128 and k=='any')); reported+=1
report('Checked paired intervals',reported)
for ind in [False,True]:
    a=boot(diff('case',128,'old'),ind=ind)
    b=[boot(diff('case',8,k),ind=ind) for k in ('any','old','lateR')]
    c=[boot(diff('case',128,k),ind=ind) for k in ('any','replacement')]+[boot(sub(diff('case',128,'any'),diff('control',128,'any')),ind=ind)]
    assert total(pair('case',8)[0],'original')==240>=60 and len(cases)>=120
    passes=[a[0]<=-.10 and a[2]<0,b[0][0]<=-.10 and max(v[2] for v in b)<0,c[0][0]<=-.10 and c[0][2]<0 and c[1][2]<.10 and c[2][2]<0]
    assert all(passes)
    report(('Independent resampling' if ind else 'Original indices'),'A B C',*passes,'SUPPORTED',f'{sum(passes)}/3')
    if ind: report('A old, B any/old/lateR, C any/replacement/did:',*[fmt(t) for t in (a,*b,*c)])

# Reconstruct anonymous assignment by block; every snippet is from the indicated seed,
# every shuffled control preserved the exact multiset and punctuation slots.
sheet=read('sheet.txt').decode().splitlines(); key=read('key.tsv').decode().splitlines()
orig=read('ratings.txt').decode().split(); raw=[]
for p in sorted((root/'marks').glob('*.txt')):
    for l in p.read_text().splitlines():
        tag,*codes=l.split(); assert int(tag)==len(raw)+1 and len(codes)==6; raw.extend(codes)
assert orig==raw
new=[c for p in sorted(Path().glob('read?.txt')) for c in p.read_text().split()]
assert len(new)==len(sheet)==len(key)==len(orig)==480 and all(re.fullmatch('[012X][UT]',z) for z in new+orig)
seen=set(); ix=defaultdict(list); rng=random.Random(533880133)
for b in range(0,len(key),24):
    packet=[]
    for which,targets in enumerate([[0,8,128]*4,[0,8,128,-1]*3]):
        rng.shuffle(targets)
        for r,j in zip(rows[b+which:b+24:2],targets,strict=True):
            d=max(0,j); excerpt=r['branches'][str(d)][d+64:d+96]
            if j==-1:
                han=re.findall('[一-鿿]',excerpt); rng.shuffle(han)
                excerpt=re.sub('[一-鿿]',lambda _:han.pop(),excerpt)
            packet.append((r['type'],r['seed'],j,excerpt.replace('\n','⏎')))
    rng.shuffle(packet)
    for k,(g,s,j,w) in enumerate(packet,b):
        assert s not in seen and len(w)==32 and sheet[k]==f'{k+1:03d} '+w
        assert key[k].split('\t')==[f'{k+1:03d}',str(s),g,str(j)]
        seen.add(s); ix[g,j].append(k)
report('Sheet and key regenerated exactly: 480 singleton seeds in 20 balanced blocks; 32 raw characters each at restored draws 65–96; original marks -> locked ratings PASS')
for id_,codes in [('author',orig),('verifier',new)]:
    report('Independent-group sensitivity and arm comparisons:',id_)
    def grade(g,m,k,half=None):
        return [dict(ready=int(codes[i][0]=='2'),stuck=int(codes[i][0]=='X'),broken=int(codes[i][0] in 'X0'),score=int(codes[i][0].replace('X','0')),guessT=int(codes[i][1]=='T'))[k] for i in ix[g,m] if half is None or half==(i>=240)]
    def reader_ci(label,x,y):
        if id_=='author':return check_ci(label,x,y,True)
        z=boot(x,y,True); report(label,fmt(z));return z
    for g in ['case','control']:
        for m in (0,8,128,-1):
            if not ix[g,m]:continue
            n=len(ix[g,m]); figures=' '.join(f'{k}={sum(grade(g,m,k))}/{n}' for k in ('ready','stuck','broken','guessT'))
            avg=f"mean {sum(grade(g,m,'score'))/n:.5f}"
            if id_=='author':
                line=next(z for z in lines if z.startswith(f'{g} {m} n {n} ready='))
                assert all(z in line for z in figures.split()) and avg in line
            report(g,m,figures,avg)
        a=[1-v for v in grade(g,0,'guessT')]; b=grade(g,8,'guessT')+grade(g,128,'guessT')
        acc=(sum(a)/len(a)+sum(b)/len(b))/2
        if id_=='author':assert f'{g} guess balanced accuracy {acc:.5f}' in src
        report(g,'balanced accuracy',f'{acc:.5f}','correct U/T',sum(a),sum(b))
        for half in (False,True):
            score=[x for d in (0,8,128) for x in grade(g,d,'score',half)]
            report(g,'half',int(half)+1,'intact mean',f'{sum(score)/len(score):.5f}')
        for d in (8,128):
            for k in ('ready','stuck','broken','score'):
                reader_ci(f'read {g} {d}-0 {k}',grade(g,d,k),grade(g,0,k))
    gate=reader_ci('intact control0 - shuffled mean',grade('control',0,'score'),grade('control',-1,'score'))
    report('Disruption gate (>=0.40 and CI lower >0)',gate[0]>=.40 and gate[1]>0)
for subset,which in [('sheet',range(480)),('case',sorted(i for j in [0,8,128] for i in ix['case',j]))]:
    for title,fn in [('grade',lambda v:v[0]),('ready',lambda v:v[0]=='2'),('stuck',lambda v:v[0]=='X')]:
        u=[fn(orig[i]) for i in which]; v=[fn(new[i]) for i in which]; n=len(u)
        hits=sum(l==r for l,r in zip(u,v)); exp=sum(Counter(u)[k]*Counter(v)[k] for k in set(u))/n**2
        report('Concordance',subset,title,f'{hits}/{n}','kappa %.5f'%((hits/n-exp)/(1-exp)))
report('All main gates and cross-checks PASS. Readers knew the question, same model; grades locked before opening labels. Not evidence of whole-poem quality.')
out.close()
