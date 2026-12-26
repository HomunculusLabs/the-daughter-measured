"""D71-tooling-v independent recalculation, using NO worker modules. Read-only outside this directory."""
import sys
sys.dont_write_bytecode=True
import csv, gzip, hashlib, math, json, random, re, statistics, itertools, os
from pathlib import Path
from collections import Counter,defaultdict
from fractions import Fraction
from datetime import datetime, timezone
V=Path.cwd(); R=V.parent; F=R/'20261225-burn-D71-tooling'; D=R/'20261225-xmas-D69'; WD=Path('~/Projects/daughter-eim1/weights/daughter-eim1'); W=WD/'model.safetensors'
assert V.name=='20261225-burn-D71-tooling-v'
def h(b):return hashlib.sha256(b).hexdigest()
def sha(p):return h(p.read_bytes())
def js(p):return json.loads(p.read_bytes())
def tab(p):return list(csv.DictReader(p.read_text().splitlines(),delimiter='\t'))
def han(s):return ''.join(c for c in s if '\u3400'<=c<='\u4dbf' or '\u4e00'<=c<='\u9fff' or '\U00020000'<=c<='\U0002ebef')
def utc(p):return datetime.fromtimestamp(p.stat().st_mtime,tz=timezone.utc).isoformat()
print('Independent 2026-12-25 D71-tooling-v verification. D69 §§3.1 3.2 3.4 3.5. Scope: synthetic counterfactual planning only; no writing/training.')
print('Verifier PREREG.md sha256',sha(V/'PREREG.md'),'mtime',utc(V/'PREREG.md'))
print('START weights SHA-256',sha(W)); expected_w='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'; assert sha(W)==expected_w
out=(F/'output.txt').read_text(); outlines=out.splitlines();
pat=r'(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])|fca8458d|\d+(?:,\d{3})*(?:\.\d+)?%?'
for fn in ('brief.md','index_line.txt'):
    raw=(F/fn).read_text(); print(fn,'sha256',sha(F/fn))
    for no,line in enumerate(raw.splitlines(),1):
        nums=re.findall(pat,line)
        if nums:print(f'{fn} L{no}',nums)
    absent=[x for x in re.findall(pat,raw) if x not in out];print('literal lookup',fn,len(re.findall(pat,raw)),'absent',absent);assert not absent
    nums2=re.findall(pat.replace('fca8458d|',''),raw);print('worker-style numeric count',len(nums2))
print('Worker output.txt sha256',sha(F/'output.txt'))
# Each group of quantitative statements is tied to relevant source lines, not arbitrary substring hits.
for group,ns in [('seal',[197,198,215,224]),('target',[7,8,9,40,195]),('cards',[42,43,45,46,48,185,189,193,194,195]),('rehearsal',[110,111,121,122,173,174,175,180]),('reference',[22,23,35,36,227]),('protocol',[3,4,5,196])]:
    for i in ns:print('Worker',group,'output L'+str(i),outlines[i-1])
for fn in ('calibration.log','planning.log','rehearsal.log','diagnostic.log','seal.log','verify.log'):
    assert (F/fn).read_text().rstrip() in out
print('All quoted worker log blocks present')
# Freeze, prereg, dependency list. Refuse unrelated paths.
fm=F/'MANIFEST.sha256'; rows=[s.split('  ',1) for s in fm.read_text().splitlines()]; bypath={s:b for b,s in rows}; deps=js(F/'inputs.json'); ext={k:v for k,v in bypath.items() if Path(k).is_absolute()}; assert ext==deps
for k,b in bypath.items():
    p=(F/k).resolve(); assert p.is_relative_to(F) or p.is_relative_to(D) or p in [WD/'config.json',W, WD.parent.parent/'daughter.py',R.parent/'tools/common.py',Path('/usr/sbin/opencc').resolve(),Path('/usr/share/opencc/jieba_dict/jieba.dict.utf8').resolve(),R/'20261224-wave2-D13/raw/openai-report-fulltext.txt',R/'20261224-wave4-D36/displacement.tsv',R/'20261225-xmas-D58/output.txt',R/'20261225-xmas-D66/alphabet.tsv',R/'20261225-xmas-D66/clauses.txt',R/'20261225-xmas-D68/stock-poems.jsonl.gz'],k
    assert sha(p)==b,k
assert len(bypath)==len(rows) and sha(fm) in out
print('MANIFEST.sha256',sha(fm),'unique files',len(rows),'local',len(rows)-len(ext),'external',len(ext),'mismatches 0')
print('Worker local files newer than MANIFEST (unsealed reporting artifacts)',sorted(p.name for p in F.iterdir() if p.stat().st_mtime>fm.stat().st_mtime))
for fn in ('PREREG.md','calibration.log','planning.log','rehearsal-attempt1.log','diagnostic.log','rehearsal.log','MANIFEST.sha256','brief.md','output.txt'):
    print('worker mtime',fn,utc(F/fn))
prereg=(F/'PREREG.md').read_bytes(); prefix=prereg.partition(b'\n## Deviations')[0];assert h(prefix).encode() in prereg and h(prefix) in out
print('PREREG initial text',h(prefix),'with deviations',h(prereg),'text match only; not an independent date seal')
pro=(D/'CONSENSUS-PROTOCOL.md').read_bytes(); manifest=re.findall(r'^([a-f0-9]{64})  (\S+)$',pro.decode(),re.M); selfclaim=manifest[0][0];pre=pro.split(b'## MANIFEST (computed')[0]
print('D69 embedded',selfclaim,'complete',h(pro),'literal prefix',h(pre),'single-LF',h(pre.rstrip()+b'\n'))
assert selfclaim not in (h(pro),h(pre),h(pre.rstrip()+b'\n'))
hits=[i for i in range(len(pro)+1) if h(pro[:i])==selfclaim]; print('matching literal byte-prefix lengths',hits)
for hx,name in manifest[1:]:assert hx==sha(D/'proposals'/name)
print('proposal/review/salvage hashes verified',len(manifest)-1)
# Derive the count tables with exact rational arithmetic. D36 contains Han only.
a=tab(R/'20261225-xmas-D66/alphabet.tsv'); old={d['character']:d for d in tab(R/'20261224-wave4-D36/displacement.tsv')}; labels=Counter(d['class'] for d in a); print('D66 classes',labels)
v=js(WD/'config.json')['vocab']; assert v==js(F/'vocab.json') and len(a)==len(v)==len(set(v))==384
Vmap={'␣':' ','⏎':'\n'}; assert [Vmap.get(x['sign'],x['sign']) for x in a]==v
T=[int(x['read']) for x in a]; N=sum(T);K=T[0]; assert (N,K)==(57330,1689)
assert len(old)==376 and all(int(row['training_count'])==T[v.index(c)] and int(row['place'])==v.index(c)+1 for c,row in old.items())
def apportion(s,amount):
    mass=sum(s); q,r=zip(*(divmod(t*amount,mass) for t in s)); result=list(q)
    for j in sorted(range(len(s)),key=lambda i:-r[i])[:amount-sum(q)]: result[j]+=1
    return result
S=T.copy(); free=[]; values=[]; pin=[]
for i,d in enumerate(a[2:],2):
    x=Fraction(d['expected'])
    if d['class'] in ('in line','WIDE'):
        free.append(i); values.append(x); S[i]=0
    else:
        pin.append(i); S[i]=math.floor(x+Fraction(1,2))
rest=N-sum(S); allocation=apportion(values,rest)
for i,y in zip(free,allocation):S[i]=y
print('D36 training match',len(old),'D66 flagged median pins',len(pin),'control signs',2,'Hamilton rows',len(free),'remainder',rest,'factor',float(rest/sum(values)))
assert len(pin)==44
for arm,x,fn in [('S',S,'census_targets.tsv'),('T',T,'twin_targets.tsv')]:
    rows=tab(F/fn);assert len(rows)==len(x) and sum(x)==N
    for i,(d,source,c,t) in enumerate(zip(rows,a,v,x)):
        assert (int(d['id']),int(d['unicode'],16),d['sign'],int(d['target']),int(d['read']))==(i,ord(c),source['sign'],t,T[i]),(i,c,t)
        assert (d['D36_place'],d['D66_expected'],d['low90'],d['high90'],d['classification'],d['tags'])==(old.get(c,{}).get('place_suggests',''),source['expected'],source['exp_low90'],source['exp_high90'],source['class'],source['tag_rows']),c
        delta=0 if not i or t==0 else 1 if t<20 else (20 if t<100 else 10)*t//100
        assert [int(d[k]) for k in ['low','high']]==[t-delta,t+delta]
    print(arm,'independent targets rows',len(x),'bounds & provenance OK, sum',sum(x),'bytes',sum(t*len(c.encode()) for t,c in zip(x,v)),'examples',[(c,x[v.index(c)]) for c in '~＊妹姊貓幸酒滴髮頭老白唱'])
# Cross-check official theme source AND the Astra design table, then every card and deck.
report=(R/'20261224-wave2-D13/raw/openai-report-fulltext.txt').read_text().splitlines()[559]
proto=(D/'proposals/D69-astra.md').read_text(); rs=re.findall(r'^\| ([^|]+) \| (\d+) \| (\d+) \| \d+ \|$',proto,re.M)
theme=tab(F/'themes.tsv'); order=[x['theme'] for x in theme]; assert [(x['theme'],x['twin'],x['sister']) for x in theme]==rs
assert all(re.search(re.escape(k)+r'[\d.]+%'+t,report) for k,t,_ in rs)
quotas={a:[int(x[col]) for x in theme] for a,col in [('S','sister'),('T','twin')]}
assert all(sum(q)==K for q in quotas.values())
print('themes',len(theme),'D13 report and D69-astra match, S/T',quotas,'Names and family',quotas['S'][-1],quotas['T'][-1])
lex=(F/'WORDS.txt').read_text().split(); assert len(lex)==len(set(lex)) and all(2<=len(w)<=4 and set(w)<=set(v) and han(w)==w for w in lex)
lookup=tab(F/'collocations.tsv'); assert [d['head'] for d in lookup]==list(han(''.join(v))) and all(d['choices'] and d['choices'].split()==[w for w in lex if d['head'] in w] for d in lookup)
print('lexicon distinct',len(lex),'heads',len(lookup),'all in-vocab')
plan=tab(F/'batches.tsv'); cards=defaultdict(list); ids=set(); assignment=defaultdict(Counter); all_seeds=defaultdict(set)
assert set(d['file'] for d in plan)=={p for p in bypath if p.endswith('.jsonl')}
for batch in plan:
    p=F/batch['file']; group=batch['first'][:2]; arm,g=group; i=int(batch['first'][2:4]); assert p.name==f'batch-{i:02}.jsonl'
    expectedfolder=('twin/' if arm=='T' else '')+dict(A='cards',B='complement',R='reserve')[g]; assert p.parent==F/expectedfolder
    assert batch['sha256']==sha(p) and batch['arm']==arm and batch['phase']==('top-up' if g=='R' else 'initial') and batch['engine']==('astra' if g=='A' else ('neon' if i%2==0 else 'opus'))
    body=list(map(json.loads,p.read_text().splitlines()));assert len(body)==int(batch['count'])==60 and body[0]['id']==batch['first'] and body[-1]['id']==batch['last']
    assignment[(arm,batch['phase'])][batch['engine']]+=len(body); x=S if arm=='S' else T
    for j,r in enumerate(body,1):
        assert set(r)==set('id seed theme form length opportunities refrain move turn address marks oov_hint'.split()) and r['id']==f'{group}{i:02}-{j:02}' and r['id'] not in ids
        assert r['seed'] not in all_seeds[arm] and type(r['refrain'])==bool and 12<=r['length']<=80 and 0<=100*r['oov_hint']<=15*r['length']
        assert r['theme'] in order and r['form'] in ('letter','prose-poem','stanza') and r['address'] in ('你','妳','汝','君','open')
        hints=r['opportunities'];assert len(hints)==len(set(hints))<=3 and all(han(c) and 0<x[v.index(c)]<=60 for c in hints)
        assert all(k in '。，？！⏎␣' and y>=0 for k,y in r['marks'].items()) and sum(r['marks'].values())<=.33*(r['length']-1)
        ids.add(r['id']);all_seeds[arm].add(r['seed']);cards[group].append(r)
for g,deck in sorted(cards.items()):
    n=len(deck);freq=Counter(c['theme'] for c in deck);ls=[c['length'] for c in deck]; nr=sum(c['refrain'] for c in deck)
    assert [freq[k] for k in order]==apportion(quotas[g[0]],n)
    assert nr*5==n and sum(ls)==round(Fraction(n*N,K)) and n==(1200 if g[1]=='R' else 3600)
    assert Counter(r['form'] for r in deck)==Counter({'letter':n//2,'prose-poem':n//5,'stanza':3*n//10})
    print(g,'batches',n//60,'cards',n,'refrain',nr,'20%','length sum',sum(ls),'mean',statistics.mean(ls),'family',freq['Names and family'],'max optional',max(len(c['opportunities']) for c in deck))
for k in 'ABR':
    assert all(x[f]==y[f] for x,y in zip(cards['S'+k],cards['T'+k]) for f in ['seed','length','form','refrain'])
for key,mix in sorted(assignment.items()):print(key,dict(mix))
print('unique ids',len(ids),'batches',len(plan),'S/T paired schedule; exact mean',N/K,'pool minimum',4*K,'engine cap 50% per pool and',K//2,'per selection')
# Extract from primary D58 output, not the tooling tables. Verification of shares, quantiles and anchor copy.
lines=(R/'20261225-xmas-D58/output.txt').read_text().splitlines(); d58={s[:3]:lines[i+1].strip().replace(' / ','\n') for i,s in enumerate(lines) if re.match('Z[0-9][0-9] ',s)}; a=js(F/'ref/anchors.json')
assert len(d58)==33 and all(a[k]==s for k,s in d58.items()); print('D58 exclusion excerpts exact',len(d58),'anchor records',len(a))
ids=[1,2,3,4,5,6,7,9,12,15,17]; txt={f'Z{i:02}':han(d58[f'Z{i:02}']) for i in ids}
assert len(set(txt.values()))==len(txt)
prose=''.join(txt[f'Z{i:02}'] for i in (2,3,4,5,12,15))
def share(s):return len(set(zip(s,s[1:])))/(len(s)-1),len(set(s))/len(s)
print('six prose Z02–Z05 Z12 Z15',len(prose),'unique pairs',len(set(zip(prose,prose[1:]))),'denominator',len(prose)-1,'D2 TTR',share(prose)); assert str(share(prose)[0]) in out
cf=js(F/'thresholds.json'); seed=20261225; assert cf['seed']==seed
loo=js(F/'leave_one_out.json'); assert len(loo)==len(txt)+1
refbounds=[]
for key,row in zip(['none']+list(txt),loo):
    assert row['omit']==key; texts=[s for k,s in txt.items() if k!=key]; assert sum(map(len,texts))==row['N']
    rr=random.Random(seed); samples=[]
    for _ in range(2048):
        picked={};n=0
        while n<230:
            j=rr.choice(range(len(texts)))
            if j not in picked: picked[j]=texts[j];n+=len(texts[j])
        samples.append(share(''.join(picked.values())[:230]))
    di,typ=zip(*samples); within=[share(s) for s in texts if len(s)>=20]; p1,p2=zip(*within)
    bounds=[sorted(typ)[int(q*(len(typ)-1))] for q in (.025,.975)];refbounds.append(bounds)
    res=[statistics.mean(x) for x in [di,typ,p1,p2]]+bounds
    assert res==[row[k] for k in ['bundle_D2','bundle_ttr','passage_D2','passage_TTR','lo','hi']]
    if key=='none':
        assert [min(p1),max(p1)]==cf['passage_D2'] and [min(p2),max(p2)]==cf['passage_TTR']
        print('D58 mixed references',len(texts),'Han',row['N'],'D2@230, TTR, within, bounds',res,'draws',len(di),'gate [0.70,0.80]','production draws',cf['bundle_draws'])
        print('first production-sized draw mean',statistics.mean(di[:cf['bundle_draws']]))
assert [min(x[0] for x in refbounds),max(x[1] for x in refbounds)]==cf['TTR_at_230']
print('Full + LOO D2/TTR rows reproduced',len(loo),'LOO means over 0.80',sum(r['bundle_D2']>.8 for r in loo[1:]),'range',min(r['bundle_D2'] for r in loo[1:]),max(r['bundle_D2'] for r in loo[1:]))
# Local-only exclusion archive count and independent sample extraction, no external download.
cl=js(F/'ref/classical.json'); print('classical sources',len(cl['url_sha256_n']),'record sum',sum(z[2] for z in cl['url_sha256_n']))
for fn in ['classical.txt.gz','classical-s.txt.gz']:
    with gzip.open(F/'ref'/fn,'rb') as f: sets=Counter(h(line.strip()) for line in f if line.strip())
    print(fn,'nonempty records',sets.total(),'distinct literal',len(sets)); assert sets.total()==cl['documents']==sum(z[2] for z in cl['url_sha256_n'])
stock=[];qseen=0
with gzip.open(R/'20261225-xmas-D68/stock-poems.jsonl.gz','rt') as f:
    for line in f:
        item=json.loads(line);s=item['text']; assert item['label']=='stock (original weights)' and s[0]=='~';qseen+=1
        if len(stock)<4096:stock.extend(re.findall(r'(?<=~)[^~]{11,79}~',s))
stock=stock[:4096];print('stock poems',qseen,'selected uncensored passages',len(stock));assert len(stock)==4096 and qseen==40000
print('static checks PASS',flush=True)
# One read-only job, independent length-bucketed forward instead of worker padded batches.
sys.path.insert(0,str(R.parent/'tools')); from common import load
import torch
m=load(threads=1);assert m.vocab==v and torch.get_num_threads()==1
bias=m.W['bias']; assert torch.equal(bias,bias[:1].expand_as(bias))
recovered=(bias[0].softmax(0)*(N+len(v))).round().long()-1
assert recovered.tolist()==T
print('stock bias via softmax normalization: rows',len(bias),'D66 match',len(T),'mismatch 0','threads',torch.get_num_threads(),'device',bias.device)
# Check only the mapping being used, not a claim of true phonology.
rhy=js(F/'rhyme.json'); groups='發花 梭坡 乜斜 一七 一七 一七 姑蘇 懷來 灰堆 言前 言前 人辰 人辰 江陽 中東 中東 中東 遙條 由求'.split()
assert {c:groups[int(m.W['descriptors'][96:115,i].argmax())] for i,c in enumerate(v) if han(c)}==rhy
print('rhyme groups',len(set(rhy.values())),'Han signs',len(rhy),'match descriptor map')
@torch.inference_mode()
def score(texts):
    bylen=defaultdict(list)
    for ix,s in enumerate(texts):bylen[len(s)].append(ix)
    result=[None]*len(texts)
    for length,idx in sorted(bylen.items()):
        for start in range(0,len(idx),32):
            take=idx[start:start+32]; t=torch.tensor([m.encode(texts[j]) for j in take]); x=torch.zeros_like(t); x[:,1:]=t[:,:-1]
            scores=m.forward(x); lp=scores[torch.arange(len(t))[:,None],torch.arange(length)[None,:],t]
            for i,r in zip(take,(-lp).mean(1).tolist()):result[i]=r
    return result
vals=score(stock); qq=[sorted(vals)[math.floor(p*(len(vals)-1))] for p in (.025,.975)]; print('independent stock NLL length-stratified',qq,'PPL',list(map(math.exp,qq)),'max diff',max(abs(x-y) for x,y in zip(qq,cf['mean_NLL'])))
assert all(math.isclose(x,y,rel_tol=0,abs_tol=1e-12) for x,y in zip(qq,cf['mean_NLL']))
# Descriptive diagnostic only: same-count permutations within complete stock passages, fixing all separators.
rng=random.Random(seed)
def shuffle(s):
    chars=list(han(s));rng.shuffle(chars); return ''.join(chars.pop() if han(c) else c for c in s)
permuted=[shuffle(s) for s in stock];assert all(Counter(a)==Counter(b) for a,b in zip(stock,permuted))
null=score(permuted)
def agg(arr):return sum(len(s)*l for s,l in zip(stock,arr))/sum(map(len,stock))
print('descriptive only: stock token-weighted NLL',agg(vals),'position-preserving punctuation, within-passage scrambled Han NLL',agg(null),'null inside NLL band',qq[0]<=agg(null)<=qq[1])
print('end weights SHA-256',sha(W));assert sha(W)==expected_w
print('INDEPENDENT NUMERIC CHECKS PASS')
