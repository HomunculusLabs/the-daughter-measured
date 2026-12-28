"""D192-v: provenance, complete table + bootstrap, vote and text crosswalk.
After dpy replay.py, use dpy audit.py from this directory. Does not run worker code.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import csv, hashlib, re, gzip, random, json, math, itertools, statistics, datetime
from collections import Counter
import torch as t
sys.path.insert(0,str(Path.cwd().parents[1]/'tools'))
from common import load, WDIR, ROOT

t.set_grad_enabled(False); t.set_num_threads(1); t.set_default_dtype(t.float64)
run=Path.cwd(); assert run.name=='20261227-burn-D192-v'
a=run.parent/'20261227-burn-D192'
source=run.parent/'20261225-burn-D77'/'pages.jsonl.gz'
lex=run.parent/'20261227-burn-D122'/'lexicon.tsv'
weights=Path(WDIR)/'model.safetensors'
log=(a/'output.txt').read_text(); replay=Path('replay.log').read_text()
assert 'Replay complete' in replay
out=open('output.txt','w')
def p(*args): print(*args,file=out,flush=True)
def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def readtsv(path):
    with path.open() as f:return list(csv.DictReader(f,delimiter='\t'))
def fmt(x):return f'{float(x):+.6f}'
def assure(target,pattern):
    assert pattern in target,pattern
cues='我你愛的來是月花'; modes=['dot','hanSigns','hanWords']
p('D192-v | 2026-12-27 | same-model check. Original is read-only; all recomputation is local.');p(replay.strip())
for path in [Path('PREREG.md'),Path('replay.py'),Path('audit.py')]:
    p('local sha256',path.name,digest(path))
    if path.name!='audit.py':assure(replay,digest(path))
original_hashes={f.name:digest(f) for f in a.iterdir() if f.is_file()}
assert len(original_hashes)==10
for k in sorted(original_hashes):p('D192 file sha256',k,original_hashes[k])
for f in [weights,Path(WDIR)/'config.json',Path(ROOT)/'daughter.py',source,lex,a/'PREREG.md',a/'analyze.py']:
    sha=digest(f);p('input check',f.name,sha)
    for end in ('start','end'):assure(log,f'{end} {f.name} sha256 {sha}')
    if f==source or f==lex:assure((f.parent/'output.txt').read_text(),sha)
for name in ('poem.txt','frame_scores.tsv','frames.tsv'):assure(log,original_hashes[name])
assert digest(weights) in replay
chron=['PREREG.md','analyze.py','frames.tsv','frame_scores.tsv','output.txt','brief.md']
stamps=[(a/k).stat().st_mtime for k in chron]; assert stamps==sorted(stamps)
for k,when in zip(chron,stamps):p('D192 mtime',k,datetime.datetime.fromtimestamp(when).astimezone().isoformat())
assure(log,'GATES PASS hashes unchanged; D192 completed.')
assert 'PASS'==json.loads((lex.parent.with_name(lex.parent.name+'-v')/'VERDICT.json').read_text())['verdict']
for arm,x in [('P','+0.08684'),('off','+0.08614')]:
    ln=next(s for s in (lex.parent/'output.txt').read_text().splitlines() if s.startswith('Matched older share - matched latest, '+arm+' '))
    assure(ln,'crossed '+x);p('D122 primary source',ln)

# Re-derive frame inputs from source order and the registered seeded draw.
model=load(threads=1); assert t.get_num_threads()==1
with gzip.open(source,'rt') as f:stock=[r for r in map(json.loads,f) if r['arm']=='stock']
assert len(stock)==2048 and [r['seed'] for r in stock]==list(range(7700000,7702048))
for i in [0,1,2,3,319,630,1001,1279]:
    assert stock[i]['text']==model.generate('~',80,temperature=.85,seed=stock[i]['seed'])
p('D77 stock exact 8/8, including first 4/4, seed 7700000 to 7701279 used, temperature 0.85')
frames=readtsv(a/'frames.tsv'); n=len(frames); assert n==320
previous={int(r['first_seed'])+j for r in readtsv(lex) for j in range(4)}
prng=random.Random(19227); counts=Counter(); seen=set()
for i,r in enumerate(frames):
    offset=i*4; segment=stock[offset:offset+4]; page=[x['text'] for x in segment]
    assert all(len(s)==81 for s in page)
    assert int(r['frame'])==i and int(r['firstSeed'])==segment[0]['seed']
    seen.update(x['seed'] for x in segment)
    cue=cues[i%len(cues)]; assert cue==r['hanCue']
    groups=[re.findall('[\u4e00-\u9fff]+',s) for s in page]
    continuous=sum(groups,[]); cleaned=[''.join(g) for g in groups]; bank=''.join(cleaned)
    locked={cue}; leads=[]
    for label,parts in [('intact',continuous),('stripped',cleaned)]:
        if len(leads)==3:break
        candidates=[]
        for s in parts:
            for j in range(5,len(s)+1):
                w=s[j-5:j]
                if len(set(w+cue))==6:candidates.append(w)
        prng.shuffle(candidates)
        for w in candidates:
            if set(w)&locked:continue
            leads.append((w,label)); locked|=set(w)
            if len(leads)==3:break
    while len(leads)<3:
        unused=sorted(set(bank)-locked); assert len(unused)>=5
        new=''.join(prng.sample(unused,5)); leads.append((new,'draw')); locked|=set(new)
    prng.shuffle(leads)
    assert leads==list(zip((r['A'],r['B'],r['C']),r['leadSources'].split(',')))
    counts.update(kind for _,kind in leads)
    following=''.join(prng.sample(sorted(set(bank)-locked),2)); locked.update(following)
    assert r['hanFollowers']==following and len(locked)==18
    pool=''.join(c for c in bank if c not in locked)
    assert len(pool)>=21 and ''.join(prng.sample(pool,21))==r['pad'] and locked.isdisjoint(r['pad'])
assert len(seen)==4*n and not (seen&previous)
for label,num in counts.items():assure(log,repr((label,num)))
p('Frames reproduced exactly',n,'of',n,'seed count',len(seen),'overlap with D122',len(previous&seen),'sources',dict(counts),'no vocab/filler fallback')
p('Frame 0',frames[0]); p('Cue counts',dict(Counter(r['hanCue'] for r in frames)))

# Every stored value vs independent forward run, including all patch paths.
raw=readtsv(a/'frame_scores.tsv'); assert len(raw)==n
records=[{} for i in range(n)]
for mode in modes:
    data=Path(mode+'.jsonl.gz'); assure(replay,digest(data))
    with gzip.open(data,'rt') as fp:rows=[json.loads(line) for line in fp]
    assert len(rows)==n
    for i,record in enumerate(rows):records[i].update({mode+'.'+key:val for key,val in record.items()})
cols=sorted(records[0]); assert len(cols)==609
for i,(rr,rr0) in enumerate(zip(records,raw)):
    assert rr.keys()==records[0].keys() and int(rr0.pop('frame'))==i and rr0.keys()==rr.keys()
x=t.tensor([[rr[k] for k in cols] for rr in records]); saved=t.tensor([[float(rr[k]) for k in cols] for rr in raw])
assert t.isfinite(x).all() and t.isfinite(saved).all()
err=(saved-x).abs(); where=int(t.argmax(err)); row,field=divmod(where,len(cols)); extreme=float(err.max())
p('D192 entire frame ledger',n,'frames x',len(cols),'columns =',err.numel(),'entries; max absolute difference',f'{extreme:.6g}','frame',row,cols[field],'errors > 1e-10',int((err>1e-10).sum()))
assert extreme<1e-10
print('Provenance + all ledger entries confirmed',err.numel(),extreme,flush=True)
# Alternate aggregation via bincount and explicit percentile interpolation of sorted draws.
rng=t.Generator().manual_seed(1922026); reps=5000
indices=t.randint(low=0,high=n,size=(reps,n),generator=rng)
mult=t.bincount((indices+n*t.arange(reps)[:,None]).flatten(),minlength=reps*n).reshape(reps,n).double()
assert (mult.sum(1)==n).all()
def quant(y,u):
    h=(len(y)-1)*u; low=int(h); return y[low]+(h-low)*(y[low+1]-y[low])
def info(x):
    boot=((mult @ x)/n).sort(dim=0).values
    return t.stack([x.mean(0),*[quant(boot,q) for q in (.025,.975,.005,.995)],x.std(0)],dim=-1)
res=info(x); M=dict(zip(cols,res.tolist()))
def series(col):return x[:,cols.index(col)]
get=lambda name:M['dot.stock.'+name]
lines={}
for line in log.splitlines():
    if line.startswith(tuple(s+' ' for s in modes)) and '  99% [' in line and 'SD=' in line:
        key='.'.join(line.split()[:3]); assert key not in lines; lines[key]=line
assert set(lines)==set(cols)
max_format=0.; mismatches=[]
for key,(m,l,h,ll,hh,sd) in M.items():
    observed=lines[key]; expect=' '.join(key.split('.',2))+f' {m:+.6f}   95% [{l:+.6f}, {h:+.6f}]   99% [{ll:+.6f}, {hh:+.6f}]   SD={sd:.6f}'
    if observed!=expect:mismatches.append((key,observed,expect))
    vals=list(map(float,re.findall(r'[+-]?\d+\.\d{6}',observed.split(maxsplit=3)[3])))
    assert len(vals)==6
    mx=max(abs(a1-b1) for a1,b1 in zip(vals,M[key])); max_format=max(mx,max_format)
    assert mx<=.000000500001,(key,mx)
p('Registered resampling: torch seed 1922026; 5000 whole-frame draws; checked',len(M),'means, SDs, 95% and 99% bounds;',res.numel(),'fields, max rounding error',f'{max_format:.12g}','printed line differences',len(mismatches))
for key,obs,exp in mismatches:
    p('Rounding',key,obs,exp)
    assert key.endswith('_wins') and t.equal(series(key),saved[:,cols.index(key)])
    exact=M[key]; printed=list(map(float,re.findall(r'[+-]?\d+\.\d{6}',obs.split(maxsplit=3)[3])))
    ties=[a1 for a1,b1 in zip(exact,printed) if fmt(a1)!=fmt(b1)]
    assert ties and all(abs(y*1e6-round(y*1e6)-.5)<1e-8 or abs(y*1e6-round(y*1e6)+.5)<1e-8 for y in ties)
    p('tie values (resample integer counts then divide)',*[format(y,'.17g') for y in ties])
# Extra literal reproduction: normalize multiplicities before summing, not after.
# Use the original panel widths and column order for the BLAS product.
rounded=0
for mode in modes:
    for v in ['stock','noL1H1']:
        in_order=[k for k in raw[0] if k.startswith(mode+'.'+v+'.')]
        vals=saved[:,[cols.index(k) for k in in_order]]
        qq=t.quantile((mult/n) @ vals,t.tensor([.025,.975,.005,.995]),dim=0)
        for key,(l,h,ll,hh),m,sd in zip(in_order,qq.T.tolist(),vals.mean(0).tolist(),vals.std(0).tolist()):
            exact=' '.join(key.split('.',2))+f' {m:+.6f}   95% [{l:+.6f}, {h:+.6f}]   99% [{ll:+.6f}, {hh:+.6f}]   SD={sd:.6f}'
            assert exact==lines[key],(exact,lines[key]); rounded+=1
assert rounded==len(cols)
p('Normalize counts before matrix multiplication (source order): exact formatted summary lines',rounded,'of',len(cols))
# Verify the detailed 8-column effect lines, including cells not separately given CIs.
nt=0
for mode in modes:
    for v in ('stock','noL1H1'):
        header=' '+mode+' '+v+' T vs C;'
        chunk=log.split(header)[1].split('Frame means and paired')[0].splitlines()[2:]
        assert len(chunk)==10
        data={}
        for cell in ('none','last','stem','all'):
            prefix=mode+'.'+v+'.'+cell
            data[cell]=t.tensor([0. if ext=='dist' else M[prefix+ext][0] for ext in ('','_delay','_follow','dist','_share','_cover','_joint','_wins')])
        data['B']=data['all']-data['last']; data['E']=data['stem']-data['none']; data['L']=data['last']-data['none']
        data['interaction']=data['B']-data['E']; data['lastMinusStem']=data['last']-data['stem']; data['allMinusNone']=data['all']-data['none']
        for s in chunk:
            key,*tokens=s.split(); got=t.tensor([float(z) for z in tokens]); assert len(tokens)==8
            assert (got-data[key]).abs().max()<=.000000500001,(mode,v,s,data[key]);nt+=len(tokens)
p('Static cell x component tables: checked',nt,'values including contrasts, copy coverage and joint contribution')
# Planning, negative and positive controls and power diagnostics.
cdist=model.W['position.2'][41,28]-model.W['position.2'][41,35]
for kind,lst,exact in [('distance',0.,0.),('last_only',.20,0.),('last_plus_extra',.20,.02)]:
    cells={key:[] for key in ('none','last','stem','all')}
    for st,lt,sf,lf,position,sign in itertools.product([0,1],repeat=6):
        cell=(('none','last'),('stem','all'))[st==sf][lt==lf]
        score=float(cdist)*(1-2*position)+lst*(lt==lf)+exact*((st,lt)==(sf,lf))
        cells[cell].append(score)
    mean={k:statistics.mean(values) for k,values in cells.items()}
    L=mean['last']-mean['none']; B=mean['all']-mean['last']
    assert abs(L-lst)<1e-12 and abs(B-exact)<1e-12
    control=f'control {kind} L={L:+.6f} B={B:+.6f}';assure(log,control);p(control)
B=series('dot.stock.B')
coin=t.randint(0,2,(reps,n),generator=t.Generator().manual_seed(19229)).bool()
null=t.where(coin,B,-B).mean(1).sort().values
exceed=int((null>=B.mean()).sum())
nulltext=f'dot B random sign check, {reps} relabelings, central 99% [{fmt(quant(null,.005))}, {fmt(quant(null,.995))}], at least actual={exceed}, plus-one upper-tail fraction={(exceed+1)/(reps+1):.6f}'
assure(log,nulltext);p(nulltext)
width=(get('B')[4]-get('B')[3])/2
assure(log,'dot B observed 99% half-width '+f'{width:.6f}')
z=statistics.NormalDist().inv_cdf(.995)
p('Design half-width if SD 0.12',f'{z*.12/math.sqrt(n):.6f}','observed 99% half-width',f'{width:.6f}','observed SD',fmt(get('B')[5]))
p('Sensitivity check, not a new vote: center observed B residuals, shift by +0.020000, 99% bootstrap interval',*[fmt(y-get('B')[0]+.02) for y in get('B')[3:5]])
for c in ('B','L','E','allMinusNone','reverse4','reverse3','reverse2','site1','site2','site3','site4','site5'):
    assure(log,f'odds ratio exp(mean gap change) {c} {math.exp(get(c)[0]):.6f}')
p('Key estimands derived from the independent replay:')
for key,row in M.items():
    mode,v,stat=key.split('.',2)
    if mode=='dot' and v=='stock' or stat in ('B','all_cover','patch_majority','reverse4'):
        p(lines[key])
for mode in modes:
    weights_by_cue=[]
    for i,cue in enumerate(cues):
        values={field:float(series(mode+'.stock.'+field)[i::len(cues)].mean()) for field in ('B','L','E','reverse4','all_cover','all_joint')}
        block='block '+mode+' '+cue+' '+' '.join(k+'='+fmt(v) for k,v in values.items()); assure(log,block);p(block)
        weights_by_cue.append(values['B'])
    count=sum(v>0 for v in weights_by_cue);ct='transfer diagnostic '+mode+f' positive B block means {count} of {len(cues)}';p(ct);assure(log,ct)
    assert count==8
    if mode!='dot':
        delta=info(series(mode+'.stock.B')-B).tolist(); p('Verifier contrast '+mode+' B minus dot B, 99% interval',fmt(delta[0]),fmt(delta[3]),fmt(delta[4])); assert delta[3]>0
for v in ('stock','noL1H1'):
    pos=[int((series('dot.'+v+'.'+k)>0).sum()) for k in ('B','E')]
    line=f'{v} dot B frame positive {pos[0]} of {n} stem-only positive {pos[1]} of {n}';p(line);assure(log,line);assert pos==[n,n]
for c in ['B_older.NS','B_older.SN','B_newer.NS','B_newer.SN']:assert get(c)[3]>0
votes=[min(get('L')[3],get('lastMinusStem')[3]),get('B')[3],get('reverse4')[3],min(get('B')[3],get('patch_majority')[3]),min(M[mode+'.stock.B'][3] for mode in modes)]
assert min(votes)>0 and get('B')[4]>.02
for j,lower in enumerate(votes,1):p('vote',j,'minimum 99% lower bound',fmt(lower),'PASS')
sites=[get('site'+str(j)) for j in range(1,6)]
assert all(r[3]>0 for r in sites) and sites[0][3]>max(r[4] for r in sites[1:])
for title,y in [('site5 minus site4',series('dot.stock.site5')-series('dot.stock.site4')),('site1 minus site2',series('dot.stock.site1')-series('dot.stock.site2'))]:
    m,_,_,l,h,_=info(y).tolist();p('Verifier contrast',title,fmt(m),'99%',fmt(l),fmt(h));assert l>0
p('D192 SUPPORTED 5/5. Single-site 99% lower bounds all positive; no estimate past lag 5.')
# Map quoted figures to named fields, not just digit substrings. Unlabelled rates
# use unsigned decimals in the brief. Source D122 and design receipts are separate.
brief=(a/'brief.md').read_text(); idx=(a/'index_line.txt').read_text(); more=(a/'followups.json').read_text()
assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D192')
assert re.findall('^## (.+)$',brief,re.M)==['Verified','What it means','Open questions']
assert len(idx.splitlines())==1 and idx.startswith('D192 — SUPPORTED 5/5')
follow=json.loads(more); assert len(follow)==1 and set(follow[0])=={'title','goal'} and all(isinstance(z,str) and z for z in follow[0].values())
for fname,text in [('brief.md',brief),('index_line.txt',idx),('followups.json',more)]:
    numbers=re.findall(r'D\d+|L\dH\d|[+-]?\d+(?:\.\d+)?(?:e[-+]?\d+)?(?:/\d+|%)?',text)
    missing=[v for v in numbers if v not in log];p('numeric crosswalk',fname,len(numbers),'missing',missing,'tokens',*numbers);assert not missing

def num(k):return fmt(get(k)[0])
def ci(k):return f'{fmt(M[k][0])} [{fmt(M[k][3])}, {fmt(M[k][4])}]'
for text in [brief,idx]:assure(text,'SUPPORTED, 5/5' if text==brief else 'SUPPORTED 5/5')
for name,field in [('None','none'),('Last only','last'),('First four only, last different','stem'),('All five','all')]:
    assure(brief,f"| {name} | {num(field)} | {get(field+'_share')[0]:.6f} |")
for name,field in [('Both earlier stops','cues'),('Both following signs','signs'),('Current stop','Qhistory')]:
    assure(brief,'| '+name+' | '+' | '.join(num('patch_'+v+'_'+field) for v in ('fromMinus','toPlus','sym'))+' |')
for name,row in zip(('Last','Second','Third','Fourth','Fifth'),sites):assure(brief,f'| {name} | {fmt(row[0])} | [{fmt(row[3])}, {fmt(row[4])}] |')
for frag in ['last alone added '+num('L'),'first four alone added '+num('E'),ci('dot.stock.B'),'320 of 320 frames','share by '+num('B_share'),'both pointer paths left '+fmt(M['dot.noL1H1.B'][0]),ci('dot.stock.reverse4'),'alignment benefit of '+num('reverse2'),'split the '+num('B'),num('patch_sym_T')+' at the test stop','offset by '+num('patch_sym_C'),'reversed the advantage to '+num('patch_remain_otherCues'),'as well gave '+num('patch_remain_both'),ci('hanSigns.stock.B'),ci('hanWords.stock.B'),'8 of 8 cues ('+cues+')',f"{M['hanWords.stock.all_cover'][0]:.6f} of all copying on fully matched all-Han contests versus {get('all_cover')[0]:.6f}"]:
    assure(brief.replace('**',''),frag)
for frag in ['added '+num('B')+' nats',num('patch_sym_cues')+' through earlier stop states','reversal by '+num('reverse4'),'gain was '+fmt(M['hanWords.stock.B'][0])]:assure(idx,frag)
assure(more,num('site5')+' nats five Han before 。 versus '+num('site4')+' four back')
r=frames[0];ex=[r['B'],r['B'][:-1]+r['A'][-1],r['A'][:-1]+r['B'][-1],r['A']]
for word in ex:assure(brief,word);assure(log,'~'+r['pad']+r['A']+'。⏎'+r['C']+'。~'+word+'。')
# Generated contest and bridge counts, empirical worst discrepancy in worker's own gate log.
for mode,num_pairs in zip(modes,(58,22,22)):
    npage=num_pairs*4*n; assure(log,f'PANEL {mode} T/F templates {num_pairs} x orders 4 x frames {n} prefixes {npage}'); assure(replay,mode+' prefixes '+str(npage)+' '); assure(brief,str(npage));p(mode,'prefixes',npage)
refper=4096+(58+22+22)*4*8
errs=[float(z) for z in re.findall(r'^check \S+ PASS \d+ calls, worst (\S+)',log,re.M)]
worst=f'{max(errs):.3e}';assert len(errs)==len(re.findall(r'^check ',log,re.M)) and max(errs)<1e-10
p('Original check lines',len(errs),'worst check',worst,'API prefixes per arm',refper)
assure(log,f'stock_API_pages {refper} noL1H1_API_pages {refper} worst check {worst}')
for frag in ['99% paired bootstraps, 5000 resamples of whole frames','+0.08684 (+0.08614 without L1H1)','versus the reverse, gave -0.02552','+0.000000 extra gain; a planted +0.020000','covered '+str(refper)+' prefixes each','Worst check error '+worst]:assure(brief,frag)
for k in ('+0.08684','+0.08614','-0.02552'):assure(replay,k)
p('Brief, index, example strings, patches, denominators and follow-up crosswalk passed. Poem matched in replay.')
assert original_hashes=={f.name:digest(f) for f in a.iterdir() if f.is_file()}
assert digest(weights)=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
p('Original files unchanged. Final weight sha256',digest(weights));p('D192-v all audit gates PASS')
print('D192-v all audit gates PASS',flush=True)
