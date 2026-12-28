"""Output formatting and arithmetic checks on completed D102 artifacts, no model run.
Use dpy receipts.py after analyze.py, then again with final brief/index in place.
Keeps the original output intact; appends its rounded display once.
"""
import csv, gzip, hashlib, json, math, re, sys
from collections import Counter, defaultdict
from pathlib import Path
sys.dont_write_bytecode=True
root=Path(__file__).resolve().parent
assert root==Path.cwd() and __debug__
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
log=Path('output.txt')
marker='\nDISPLAY | receipts.py | rounded from full-precision output and event files\n'
text,sep,old=log.read_text().partition(marker)
assert 'D102 COMPLETE' in text and 'STOPPED' not in text
for f in ('PREREG.md','analyze.py','poems.jsonl','poem.txt'):
    assert sha(f) in text
lines=text.splitlines()
result=[]
def record(s): result.append(s)
def get(prefix):
    match,=[line for line in lines if line.startswith(prefix)]
    return match

def numline(prefix,key):
    v=re.search('(?:^| )'+re.escape(key)+r' ([-+0-9.]+) \[([-+0-9.]+), ([-+0-9.]+)\]',get(prefix))
    return tuple(float(s) for s in v.groups())
def fm(x,d=3): return f'{x:.{d}f}'
def interval(trio,d=3):
    a,b,c=[fm(x,d) for x in trio]
    return f'{a} [{b}, {c}]'
def check_mean(trio,xs):
    assert abs(trio[0]-math.fsum(xs)/len(xs))<.000000501, (trio[0],math.fsum(xs)/len(xs))

poems={d['seed']:d['text'][:80] for d in map(json.loads,Path('poems.jsonl').read_text().splitlines())}
assert list(poems)==list(range(1271020000,1271026400))
first,last=min(poems),max(poems)
assert all(s.startswith('~') and len(s)==80 and '＊' not in s for s in poems.values())
counts=Counter(''.join(poems.values()))
cues=get('Grid first ').split()[-1]
used=set('相聽夢見')
for i,c in enumerate('相聽夢'):
    picked=cues[3+3*i:6+3*i]
    chosen=sorted([x for x in counts if '\u4e00'<=x<='\u9fff' and x not in used],key=lambda x:abs(math.log(counts[x]/counts[c])))
    assert sorted(counts[x] for x in chosen[:3])==sorted(counts[x] for x in picked)
    used.update(picked)

# Independently sum the call ledger against the text and per-poem totals.
ledger={}
with open('calls-or-targets.tsv') as f:
    for r in csv.DictReader(f,delimiter='\t'):
        s,k=int(r['seed']),int(r['t']); c=poems[s][k]
        call=float(r['activation'])>=0.714310359104622
        assert r['char']==repr(c) and int(r['call'])==call and int(r['target'])==(c=='相')
        assert (call or c=='相') and (s,k) not in ledger
        ledger[s,k]=(call,c=='相')
hits=calls=targets=0
with open('read.tsv') as f:
    for row in csv.DictReader(f,delimiter='\t'):
        s=int(row['seed']); y=poems[s]
        h=b=0
        for k,c in enumerate(y):
            if c=='相': assert (s,k) in ledger
            on,target=ledger.get((s,k),(False,False))
            h+=on and target; b+=on
        a=y.count('相')
        assert [int(row[key]) for key in ('hits','calls','targets','false_positive','miss')]==[h,b,a,b-h,a-h]
        hits+=h; calls+=b; targets+=a
assert targets==counts['相']
for what,n in (('precision',calls),('recall',targets)):
    vals=numline('percent precision',what)
    check_mean(vals,[100*hits/n]); record(f'READ {what} {hits}/{n} {interval(vals,2)} %')
record(f'READ prevalence {100*targets/sum(counts.values()):.3f}% shifted hits {sum(1 for (s,k),(on,y) in ledger.items() if on and poems[s-1 if s>min(poems) else max(poems)][k]=="相")}')

for mode in ('natural','grid'):
    path=mode+'-events.tsv.gz'; assert sha(path) in text
    seen=set(); sz=Counter(); rows=defaultdict(list)
    with gzip.open(path,'rt') as f:
        for r in csv.DictReader(f,delimiter='\t'):
            s=int(r['seed']); k=int(float(r['pos'])); c=r['cue']; a=float(r['act'])
            assert (s,k,c) not in seen; seen.add((s,k,c));sz[c]+=1
            assert int(float(r['poem']))==s-first and cues[int(float(r['cue_index']))]==c
            if mode=='natural':
                assert poems[s][k]==c
                if c=='相' or a>=0.714310359104622: assert ledger[s,k]==(a>=0.714310359104622,c=='相')
            else:
                assert s-first<1264 and k==1+(s-first)%79
            assert (a>=0.714310359104622)==bool(float(r['high']))
            for lab,d in (('clip',float(r['excess'])),('mute',a)):
                pp=100*(float(r['stock'])-float(r[lab]))
                assert abs(pp-float(r[lab+'_pp']))<1e-10 and (d>0 or abs(pp)<1e-10)
                if float(r[lab+'_n'])>0:
                    assert d>0 and 0<=float(r[lab+'_beat'])<=1 and math.isfinite(float(r[lab+'_donor_pp']))
                else: assert r[lab+'_donor_pp']=='NA'
            rows[c].append(r)
    assert all(sz[c]==(counts[c] if mode=='natural' else 1264) for c in cues)
    record(f'{mode} receipt PASS events={len(seen)} cues={cues}')
    for c in cues:
        prefix=mode+' '+c+' '; rr=rows[c]
        high=sum(int(float(r['high'])) for r in rr)
        fields=[]
        for k in ('stock','clip','mute'):
            v=numline(prefix+'P stock ',k); vals=[float(r[k]) for r in rr]; check_mean(v,vals)
            fields.append(f'{100*math.fsum(vals)/len(vals):.3f}')
        for k in ('clip','mute'):
            v=numline(prefix+'loss_pp',k); check_mean(v,[float(r[k+'_pp']) for r in rr]); fields.append(interval(v))
        record(f'{mode} {c} high={high}/{len(rr)} P% stock/clip/mute '+ ' / '.join(fields[:3])+' loss pp clip '+fields[3]+' mute '+fields[4])
        if c=='相':
            record(prefix+'clip/full percent '+interval(numline(prefix+'clip/full','clip/full %'),2))
            for lab in ['clip','mute']:
                elig=[r for r in rr if float(r[lab+'_n'])>0]; pref=prefix+lab+' matched='
                target=[float(r[lab+'_pp']) for r in elig]; other=[float(r[lab+'_donor_pp']) for r in elig]
                gap=[x-y for x,y in zip(target,other,strict=True)]
                parts=[]
                for key,xs in [('self_pp',target),('other_pp',other),('gap_pp',gap)]:
                    v=numline(pref,key); check_mean(v,xs); parts.append(key+' '+interval(v))
                record(prefix+lab+f' matched {len(elig)} '+ ' '.join(parts))
                line=get('OUTPUT '+prefix+lab+' ')
                vals=re.findall(r"'(.)':([+-]?[0-9.]+)",line)
                record(prefix+lab+' output top pp '+' '.join(ch+' '+fm(float(x)) for ch,x in vals))
        if mode=='grid' and c in '相聽夢':
            record(prefix+'forced 0.10 pp '+ interval(numline(prefix+'equal forced','pp'))+' log odds '+interval(numline(prefix+'equal forced','Δ log odds')))
        if mode=='natural' and c=='聽': record('natural 聽 n64 pp '+interval(numline(prefix+'loss_pp','n64 mute')))
for group in ('相 暖青願','聽 字月名','夢 得說歌'):
    prefix='GRID control mean for '+group
    record(prefix+' loss pp clip '+interval(numline(prefix,'clip'),6)+' mute '+interval(numline(prefix,'mute'),6))
for c in '聽夢':
    line=get('SHARED 97.5% intervals natural/grid mute '+c)
    raw=re.findall(r'([+-]?[0-9.]+) \[([+-]?[0-9.]+), ([+-]?[0-9.]+)\]',line)
    assert len(raw)==2
    record('SHARED 97.5% mute '+c+' natural / grid pp '+' / '.join(interval(list(map(float,v))) for v in raw))
record('D102 arithmetic and display checks PASS; PRE/POST integrity gates above.')
extra='\n'.join(result)+'\n'
if sep: assert old==extra
else:
    with log.open('a') as f: f.write(marker+extra)
print(extra)
if Path('brief.md').exists():
    for file in ('brief.md','index_line.txt','followups.json'):
        value=Path(file).read_text()
        if file=='brief.md':
            assert value.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
            for s in ('## Verified','## What it means','## Open questions'): assert s in value
        if file=='index_line.txt': assert len(value.splitlines())==1
        if file=='followups.json':
            follow=json.loads(value); assert len(follow)<=2 and all(set(item)=={'title','goal'} for item in follow)
        nums=re.findall(r'[-+]?\d+(?:\.\d+)?',value)
        missing=[x for x in nums if x not in text+extra]
        print(file,'number tokens',len(nums),'absent',missing)
        assert not missing
    print('FORMAT + NUMERIC RECEIPTS PASS')
