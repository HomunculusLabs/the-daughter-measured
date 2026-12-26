"""D68-reread-v. Own extraction and test code; no imports from reader, D68, or cut1.
Run model_check.py first, then this, both via campaign dpy. Never regenerate a source file.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path as P
from collections import Counter, defaultdict
from datetime import datetime
from functools import cache
from statistics import quantiles
from random import Random
import re, json, gzip, csv, math, hashlib
import torch
torch.set_num_threads(1)
assert torch.get_num_threads()==1
R=P('../20261225-burn-D68-reread')
O=P('../20261225-xmas-D68')
C=P('../20261225-burn-D68-reread.cut1')
F,S='fork','stock'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def j(p):return json.loads(p.read_bytes())
def tab(p):
    with p.open(newline='') as f:return list(csv.DictReader(f,delimiter='\t'))
def rendered(t):return t.translate(str.maketrans({'\n':'⏎',' ':'␣'}))
def mtime(name):return (R/name).stat().st_mtime_ns
out=(R/'output.txt').read_text()
source=(O/'output.txt').read_text()
reg=(R/'PREREG.md').read_text()
print('D68-reread-v checking',R.name,'against',O.name,'and exploratory',C.name)
print('Verifier PREREG.md',sha(P('PREREG.md')),'analyze.py',sha(P('analyze.py')),'model_check.py',sha(P('model_check.py')))
print('Target prereg hash, construction and locks; all local (no independent chronology attestation)')
construction=j(R/'construction.json'); lock=j(R/'lock.json'); anchor=j(R/'anchor.json')
assert construction['prereg']==sha(R/'PREREG.md')==lock['prereg']=='a5c26066569f4e2423c914eb5392dc3d3291b88a6d6c050bcafa3374ee2027bb'
assert sha(R/'construction.json')==lock['commit']
for name,key in [('sheet.txt','sheet'),('blind.py','blind'),('key.json','key')]: assert sha(R/name)==construction[key]
assert sha(R/'ratings.json')==lock['marks']
for name in ['PREREG.md','blind.py','construction.json','key.json','sheet.txt','lock.json','ratings.json','analyze.py','regenerated.tsv','poem.txt','comparison.tsv']:
    h=sha(R/name); assert h in out; print(name,h)
for name in ['brief.md','index_line.txt','output.txt']:print(name,sha(R/name))
for name,h in anchor['inputs'].items():assert sha(R/name)==h
assert anchor['replay']==sha(R/'regenerated.tsv') and anchor['ritual']==sha(R/'poem.txt') and anchor['matched']==960 and anchor['threads']==1
assert construction['date']<lock['date']<anchor['start']<anchor['end']
assert (R/'PREREG.md').stat().st_mtime_ns < mtime('blind.py') <= mtime('construction.json')
assert max(mtime(x) for x in ['sheet.txt','key.json'])<=mtime('construction.json')
jfiles=sorted(R.glob('judgments-*.txt'))
assert len(jfiles)==len(lock['files'])==20 and {p.name:sha(p) for p in jfiles}==lock['files']
assert all(mtime('construction.json')<mtime(p.name)<mtime('ratings.json') for p in jfiles)
assert mtime('ratings.json')<=mtime('lock.json')<mtime('anchor.py')<mtime('anchor.json')<=mtime('output.txt')<mtime('brief.md')
for n in ['PREREG.md','construction.json',jfiles[0].name,jfiles[-1].name,'lock.json','anchor.json','output.txt','brief.md']:
    print(n,'mtime',datetime.fromtimestamp(mtime(n)/1e9).astimezone().isoformat())
assert (O/'verify.txt').read_text().strip().endswith('ALL PASS')
assert 'original weights sha256 unchanged at the end: OK' in source
assert sha(O/'output.txt') in out and sha(O/'sheet-key.tsv') in out
for n in ['sheet.txt','ratings.txt','guesses.txt']:
    assert all(sha(O/n) in x for x in [out,source,(O/'PREREG.md').read_text()])
print('D68 verification, original locks, reader lock and 20 raw batch hashes OK')

# Frame and lookup table built directly from the compressed corpus, not the reader key.
labels={S:'stock (original weights)', F:'fork (daughter-furnished, D68)'}
poem={};start=68000001
for z,arm in enumerate([S,F]):
    p=O/f'{arm}-poems.jsonl.gz';h=sha(p)
    assert h==construction['corpus'][z] and h in out and h in (O/'output-stage1.txt').read_text()
    print(p.name,h)
    with gzip.open(p,'rt') as fp:
        for seed,line in enumerate(fp,start):
            v=json.loads(line);t=v['text']
            assert seed==v['seed'] and v['label']==labels[arm] and t.startswith('~') and len(t)==81
            poem[seed,arm]=rendered(t)
    assert seed==68040000
allseeds=range(start,seed+1)
def split(k):
    for i,(x,y) in enumerate(zip(poem[k,S],poem[k,F],strict=True)):
        if x!=y:return i
    return None
first={k:split(k) for k in allseeds}
early=[k for k,v in first.items() if v is not None and 1<=v<=40]
print('D68 stock/fork 40,000 per arm; first disagreement in draws 1..40:',f'{len(early)}/{len(first)}','equal',list(first.values()).count(None))
assert f'{len(early)}/{len(first)}' in out
sel=early[:480]; shared=set(sel[:120]);assert len(sel)==construction['count']==480
ed={r['char'] for r in j(O/'design.json')['edit']};assert len(ed)==16 and ed==set(anchor['edit'])
assert all(poem[k,F][first[k]] in ed for k in sel)
print('Selected first',len(sel),'early seeds; overlap',len(shared),'extension',len(sel)-len(shared),'boundary',sel[0],sel[119],sel[120],sel[-1])
# Reconstruct old arms and seed IDs by matching literal text, then check labels, coin and order.
bytext={poem[k,a]:(k,a) for k in shared for a in (F,S)}
assert len(bytext)==240
oldsheet=(O/'sheet.txt').read_text().strip().split('\n\n')
oldmarks=(O/'ratings.txt').read_text().splitlines();oldguess=(O/'guesses.txt').read_text().splitlines()
old={}; g=torch.Generator().manual_seed(68024)
coin=torch.randint(2,(120,),generator=g).tolist()
original_order=[(sel[i],F if h==coin[i] else S) for h in [0,1] for i in torch.randperm(120,generator=g).tolist()]
for n,(entry,m,gg,ref) in enumerate(zip(oldsheet,oldmarks,oldguess,tab(O/'sheet-key.tsv'),strict=True),1):
    ident,t=entry.splitlines();k,a=bytext[t];mark=int(m.split()[1]);guess=gg.split()[1]
    assert ident=='#'+str(n) and (k,a)==original_order[n-1] and (k,a) not in old
    assert m.split()==[str(n),str(mark),t[1:3]] and gg.split()==[str(n),guess]
    assert ref==dict(number=str(n),label=labels[a],seed=str(k),mark=str(mark),guess=guess)
    old[k,a]=(n,mark,guess)
assert len(old)==240 and set(old)==set(original_order)
# Independently permute actual seed values; half of each block's ranks go to fork, then mix.
key=j(R/'key.json'); rand=Random(key['random_seed']);pools=[sel[:120],sel[120:]]
for pool in pools:rand.shuffle(pool)
order=[]
for b in range(1,21):
    items=[]
    for pool,size in zip(pools,[6,18]):
        candidates=pool[(b-1)*size:b*size];rand.shuffle(candidates)
        items.extend(zip(candidates,[F]*(size//2)+[S]*(size//2)))
    rand.shuffle(items);order.extend(items)
assert len({k for k,a in order})==480 and len({poem[x] for x in order})==480
newkeys=[];sheet=[];raw=[]
for i,(s,a) in enumerate(order,1):
    newkeys.append(dict(n=i,seed=s,cohort='overlap' if s in shared else 'extension',arm=a,batch=1+(i-1)//24))
    sheet.append('%03d %s\n'%(i,poem[s,a]))
assert key==dict(rows=newkeys,random_seed=key['random_seed'])
assert ''.join(sheet).encode()==(R/'sheet.txt').read_bytes()
assert (json.dumps(key,ensure_ascii=False,sort_keys=True,indent=1)+'\n').encode()==(R/'key.json').read_bytes()
for p in jfiles:
    lines=p.read_text().splitlines();calls=''.join(lines.pop().split());assert len(lines)==len(calls)==24
    for line,guess in zip(lines,calls):
        i,y,w=line.split();i=int(i)
        assert i==len(raw)+1 and y in ('0','1','2') and w in poem[order[i-1]] and guess in ('F','S')
        raw.append(dict(n=i,mark=int(y),witness=w,guess=guess))
assert raw==j(R/'ratings.json')
rows=[]
for item,grade,record in zip(newkeys,raw,tab(R/'comparison.tsv'),strict=True):
    ka=(item['seed'],item['arm']);nn,yy,gg=old.get(ka,('','',''))
    r=dict(**item,old_n=nn,old_mark=yy,old_guess=gg,text=poem[ka]);r.update(grade)
    assert {k:str(v) for k,v in r.items()}==record
    rows.append(r)
print('Randomization, raw witnesses, grades and guesses = locked files = comparison.tsv; 480/480 one per seed, 0 twins; 20 batches of 24; 12/arm, 3 shared and 9 additional each.')
print('Raw display grade anchors D24 / D68: 0 broken, 1 almost, 2 reads well.')
print('PREREG disclosure: cat / ghost context and no full list reported. Masking and absence of actual key inspection rely in part on reader testimony.')

# Independent score inversion by solving 2*normal_tail(|p_hat-p|/SE(p)) = .05.
@cache
def widths(k,n):
    center=k/n
    def radius(endpoint):
        hi=abs(endpoint-center);lo=0.
        for _ in range(56):
            d=(hi+lo)/2;x=center+(-d if endpoint==0 else d)
            pv=math.erfc(d*math.sqrt(n/(2*x*(1-x)))) if 0<x<1 else 0.
            if pv>.05:lo=d
            else:hi=d
        return lo
    return radius(0),radius(1)
def interval(f,n,s,m):
    x,y=widths(f,n);z,w=widths(s,m);gap=f/n-s/m
    return gap,gap-math.sqrt(x*x+w*w),gap+math.sqrt(y*y+z*z)
def pp(v):return f'{100*v:+.2f}'
def ci_text(d,lo,hi):return f'{pp(d)} pp [{pp(lo)}, {pp(hi)}]'
def summarize(title,group,field='mark'):
    args=[];print(title)
    for arm in [F,S]:
        vals=[r[field] for r in group if r['arm']==arm];h=[vals.count(k) for k in range(3)]
        assert sum(h)==len(vals)
        args.extend((h[2],len(vals)));line=f'{arm} 0/1/2 '+ '/'.join(map(str,h))+f' reads well {h[2]}/{len(vals)}'
        assert line in out,line
        print(line)
    result=interval(*args);msg=ci_text(*result);assert msg in out,msg
    print('Newcombe 95% F-S',msg);return result

def bootci(reps):
    x=quantiles(reps,n=40,method='inclusive');return x[0],x[-1]
def original():
    data={a:[int(old[k,a][1]==2) for k in sel[:120]] for a in (F,S)}
    totals=[sum(data[a]) for a in (F,S)]
    diff=torch.tensor(data[F])-torch.tensor(data[S]);prng=torch.Generator().manual_seed(20261225+4)
    # One stream of paired seed indices, integral counts before conversion to shares.
    sample=torch.randint(120,(2000,120),generator=prng)
    hist=diff[sample].sum(1).tolist();lo,hi=bootci([v/120 for v in hist]);d=(totals[0]-totals[1])/120
    assert f'fork minus stock: reads well {d:+.3f} [{lo:+.3f}, {hi:+.3f}]' in source and ci_text(d,lo,hi) in out
    assert lo<=-.15 and 'B3 reads well, lower end above -0.15: False' in source
    print('D68 original paired Opus fork and stock',*(f'{v}/120' for v in totals),'2,000 paired bootstrap',ci_text(d,lo,hi),'B3 not cleared')
    hits=sum(guess==a[0].upper() for (_,a),(_,_,guess) in old.items());assert f'{hits}/240' in out
    print('Old guesses',f'{hits}/240')
    for i in [0,1]:
        keys=original_order[120*i:120*(i+1)];n=sum(old[p][1]==2 for p in keys);nf=sum(a==F for _,a in keys)
        print('Original half',i+1,f'{n}/120','shown fork',nf)
        assert f'original half {i+1} read well {n}/120' in out and f'fork shown {nf}' in out
    return d
old_d=original()
print('Noninferiority margin -15 pp, Newcombe 95%; SUPPORTED if lower > -0.15; REFUTED if upper < -0.15, else INCONCLUSIVE.')
all_d,low,high=summarize('Astra primary',rows)
verdict='SUPPORTED' if low>-.15 else 'REFUTED' if high<-.15 else 'INCONCLUSIVE'
assert 'B3 bound '+verdict in out
print('Reread B3',verdict)
ov=[r for r in rows if r['seed'] in shared];ext=[r for r in rows if r['seed'] not in shared]
assert len(ov)==120 and len(ext)==360
ovd=summarize('Astra shared',ov)[0];summarize('Astra extension',ext)
opus=summarize('Opus shared',ov,'old_mark')[0]
print('Opus subset shift',pp(opus-old_d),'Astra - Opus shared contrasts',pp(ovd-opus))
for h,group in enumerate([rows[:240],rows[240:]],1):
    n=sum(r['mark']==2 for r in group);assert f'{n}/240' in out
    summarize(f'Astra half {h} top {n}/240',group)

a=[r['old_mark'] for r in ov];b=[r['mark'] for r in ov]
print('Shared top marks: Opus',a.count(2),'Astra',b.count(2))
for k in range(3):
    v=[list(zip(a,b)).count((k,l)) for l in range(3)]
    print('Opus',k,'to Astra 0/1/2:',*v);assert f'{k} : '+ ' '.join(map(str,v)) in out
for name,dist in [('Linear weighted',lambda x,y:abs(x-y)),('Binary',lambda x,y:int((x==2)!=(y==2)))]:
    agreement=sum(dist(x,y)==0 for x,y in zip(a,b));numerator=sum(dist(x,y) for x,y in zip(a,b))
    independent=sum(dist(x,y) for x in a for y in b)/len(a)
    kap=1-numerator/independent
    print(name,f'{agreement}/{len(a)} kappa {kap:.4f}');assert f'kappa {kap:.4f}' in out and f'{agreement}/{len(a)}' in out

# Replicate sensitivity with one common vector of resampled indices for each cell, aggregating differently.
grouped=defaultdict(list)
for row in rows:grouped[row['batch'],row['cohort'],row['arm']].append(row)
assert len(grouped)==80
prng=torch.Generator().manual_seed(681224);draws=20000
acc=defaultdict(lambda:torch.zeros(draws,dtype=torch.long))
for (batch,c,a),cell in sorted(grouped.items(),key=lambda kv:(kv[0][0],kv[0][1]!='overlap',kv[0][2])):
    n=len(cell);assert n==(3 if c=='overlap' else 9)
    samples=torch.randint(n,(draws*n,),generator=prng)
    for f in (['mark','old_mark'] if c=='overlap' else ['mark']):
        yes=torch.tensor([r[f]==2 for r in cell]);acc[f,c,a]+=yes.index_select(0,samples).reshape(draws,n).sum(1)
print('Sensitivity 20,000 draws, seed 681224; paired grades within each overlap item')
def dif(c,f='mark'):return acc[f,c,F]-acc[f,c,S]
u=dif('overlap');v=dif('extension');o=dif('overlap','old_mark')
for name,sums,n in [('all',u+v,240),('overlap',u,60),('extension',v,180),('Opus same texts',o,60),('Astra minus Opus contrast',u-o,60)]:
    lo,hi=bootci([s/n for s in sums.tolist()]);msg=f'[{pp(lo)}, {pp(hi)}] pp';print(name,msg)
    assert any(line.strip().startswith(name+' 95% CI') and line.endswith(msg) for line in out.splitlines()),(name,msg)

# Exact randomization by explicit enumeration of every balanced bit pattern within a cell.
# No hypergeometric formula. Pool tail counts as integer coefficients.
@cache
def masks(n):return [x for x in range(1<<n) if 2*x.bit_count()==n]
def blind_test(group,mode='actual'):
    dist=Counter({0:1});hits=0;strata=defaultdict(list);arms=Counter()
    for r in group:strata[r['batch'],r['cohort']].append(r)
    bits=lambda v:sum(int(x)<<i for i,x in enumerate(v))
    for cell in strata.values():
        n=len(cell);actual=bits(r['arm']==F for r in cell);assert actual in masks(n)
        guess=bits(r['guess']=='F' for r in cell) if mode=='actual' else (actual if mode=='perfect' else 0)
        hits+=n-(actual^guess).bit_count()
        for i,r in enumerate(cell):arms[r['arm']]+=int(not ((actual^guess)>>i & 1))
        hist=Counter(n-(m^guess).bit_count() for m in masks(n));new=Counter()
        for k,v in hist.items():
            for x,y in dist.items():new[x+k]+=v*y
        dist=new
    n=len(group);den=sum(dist.values());assert sum(k*v for k,v in dist.items())*2==n*den
    p=sum(c for k,c in dist.items() if abs(k-n/2)>=abs(hits-n/2))/den
    print('Exact blind diagnostic',mode,'cells',len(strata),f'{hits}/{n} ({hits/n:.2%}), fork {arms[F]}/{n//2} stock {arms[S]}/{n//2}, p={p:.6f}',f'({p:.12g})')
    if mode=='actual':
        assert any(f'hit {hits}/{n} ' in line and f'p={p:.6f}' in line for line in out.splitlines())
        assert all(f'{a} correct {arms[a]}/{n//2}' in out for a in (F,S))
    return p
p=blind_test(rows);blind_test(rows[:240]);blind_test(rows[240:]);print('Perceptual blind flag p<.05',p<.05)
print('Verifier-only test controls: all-stock guesses and oracle labels, not reader measurements')
assert blind_test(rows,'constant')==1 and blind_test(rows,'perfect')<.05

def binom(n,p):
    masses=[(1-p)**n]
    for i in range(n):masses.append(masses[-1]*(n-i)/(i+1)*p/(1-p))
    assert abs(sum(masses)-1)<1e-12;return masses
for n in (60,240):
    stock_p=binom(n,.35)
    # For each fork count, integrate the permitted share of the stock distribution.
    passes=[math.fsum(prob for s,prob in enumerate(stock_p) if interval(f,n,s,n)[1]>-.15) for f in range(n+1)]
    for pf in (.35,.32,.20,.15):
        power=math.fsum(x*y for x,y in zip(passes,binom(n,pf)))
        print(f'P(clear B3) n/arm={n} stock 0.35 fork {pf:.2f} {power:.5f} ({power:.2%})')
        assert f'P(clear B3)={power:.5f} ({power:.2%})' in out

print('Exploratory diagnostics only')
cat=[r for r in rows if '貓' in r['text']];others=[r for r in rows if '貓' not in r['text']]
assert all(r['arm']==F and r['guess']=='F' for r in cat)
hit=sum(r['arm'][0].upper()==r['guess'] for r in others)
rule=sum(bool(ed.intersection(r['text']))==(r['arm']==F) for r in rows)
print('貓 all fork and correctly guessed:',len(cat),f'no-cat {hit}/{len(others)}','edit rule',f'{rule}/{len(rows)}')
assert f'貓 clue: n {len(cat)} fork {len(cat)} called fork {len(cat)}' in out and f'{hit}/{len(others)}' in out and f'{rule}/{len(rows)}' in out
for k,a,phrases in [(68000228,F,['知音。知你。']),(68000099,S,['在歌。在歌。在歌。','我問我時也誰'])]:
    r,=[r for r in ov if r['seed']==k and r['arm']==a]
    assert all(s in r['text'] and s in out and s in (R/'brief.md').read_text() for s in phrases)
    assert f"Opus {r['old_mark']} Astra {r['mark']} #{r['n']:03d} {a} {k} {r['text']}" in out
    print(a,k,*phrases,'Opus',r['old_mark'],'Astra',r['mark'])
# Prior cut1 comparison only. Check actual intact grades and prior cue overlap rather than trusting joined.tsv.
assert sha(C/'joined.tsv') in out
prep=j(C/'prep-lock.json');last=prep['time']
for file,h in prep.items():
    if file not in ('weights','time'):assert sha(C/file)==h
for n in ['shield','guess','raw']:
    rec=j(C/(n+'-lock.json'));assert rec['time']>last;last=rec['time']
    assert all(sha(C/x)==h for x,h in rec['hashes'].items())
prior_cues=set(re.search(r'CUES=\x27([^\x27]+)',(C/'prepare.py').read_text()).group(1));print('cut1 prior cues covering',len(ed&prior_cues),'edited characters')
assert len(ed&prior_cues)==12
prior_sheet=(C/'raw.txt').read_text().splitlines();prior_marks=[]
for file in sorted(C.glob('raw[0-9][0-9].txt')):
    for ln in file.read_text().splitlines():
        ident,marks,quote=ln.split();assert int(ident)==len(prior_marks)+1 and quote in prior_sheet[int(ident)-1]
        prior_marks.extend(map(int,marks))
assert len(prior_marks)==len(prior_sheet)==480
prior=[]; cjoin=tab(C/'joined.tsv')
for r in j(C/'key.json')['rows']:
    if 'rawid' not in r:continue
    k,a,idx=r['seed'],r['arm'],r['rawid'];t=poem[k,a];assert prior_sheet[idx-1]==f'{idx:03d} {t}'
    m=prior_marks[idx-1];row=cjoin[r['id']-1]
    assert (int(row['seed']),row['arm'],row['text'],int(row['raw']))==(k,a,t,m)
    prior.append(dict(text=t,seed=k,arm=a,mark=m))
prtext={r['text'] for r in prior}; matched=prtext.intersection(r['text'] for r in rows)
assert len(prtext)==len(prior)==480 and len(matched)==len({(r['seed'],r['arm']) for r in prior}.intersection(order))
print('cut1 raw shared exact texts',len(matched));assert f'same poems {len(matched)}' in out
args=[]
for a in [F,S]:
    aa=[r['mark'] for r in prior if r['arm']==a];args.extend([aa.count(2),len(aa)])
print('cut1 raw F/S',args,ci_text(*interval(*args)));assert ci_text(*interval(*args)) in out

# Literal tests complement the source joins above; do not substitute for contextual validation.
for file in ('brief.md','index_line.txt'):
    text=(R/file).read_text();nums=re.findall(r'[+-]?\d+(?:[./,]\d+)*%?',text);quotes=re.findall(r'「([^」]+)」',text)
    missing=[x for x in nums+quotes if x not in out]
    print(file,'numeric literals',len(nums),'quotes',len(quotes),'not in output.txt',missing)
    assert not missing
    if file.startswith('brief'):assert text.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ') and all('## '+h in text.splitlines() for h in ['Verified','What it means','Open questions'])
    else:assert len(text.splitlines())==1
print('Target scope: one reader, early-changing seeds only. No equality or clean blind conclusion. No score adjustment for guesses.')
model=P('model_check.txt').read_text();assert 'MODEL CHECK PASS' in model;print(model,end='')
for name,h in anchor['inputs'].items():assert sha(R/name)==h
print('All tested numerical, source, integrity, allocation, and analysis checks PASS.')
