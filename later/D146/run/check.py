"""Mechanical receipt checks only. Run with campaign dpy after analysis and drafting."""
import sys
sys.dont_write_bytecode=True
import csv, gzip, hashlib, re, math
from pathlib import Path

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
O=Path('output.txt').read_text()
assert 'ALL GATES PASS' in O
for name in ['PREREG.md','analyze.py','poem_stats.tsv']:
    assert sha(name) in O,name
raw=gzip.decompress(Path('poems.txt.gz').read_bytes())
assert hashlib.sha256(raw).hexdigest() in O
poems=raw.decode().splitlines(); n=len(poems)
assert n==1536 and all(len(p)==81 and p[0]=='~' and '＊' not in p for p in poems)
assert len(Path('poem.txt').read_text()[:-1])==81
with open('poem_stats.tsv') as f:
    rows=csv.DictReader(f,delimiter='\t'); sums={k:0 for k in rows.fieldnames}
    count=0
    for i,row in enumerate(rows):
        count+=1
        p=poems[i][1:]; assert int(row['seed'])==146827001+i
        assert int(row['n.all'])==len(p)
        for sym in '~。⏎？！ ，'.replace(' ','␣'):
            assert p.count(sym)==int(row['n.'+sym])
        assert sum(c in '~。⏎？！' for c in p)==int(row['n.five'])
        assert int(row['n.seven'])+int(row['n.words'])==len(p)
        assert int(row['n.open'])==1+p[:-1].count('~')
        assert int(row['n.love'])==p.count('愛')+p.count('你')
        for mode in ['full','global','column']:
            for rep in 'RNP':
                tag=mode+'.'+rep+'.'
                for which in (['draw','two','mismatch','top'] if mode=='full' else ['draw','two']):
                    key=tag+which+'.'
                    assert sum(int(row[key+z]) for z in 'KCSOT')==len(p)
                    if which=='two': assert int(row[key+'C'])==0
                    if which!='top':
                        assert int(row[key+'S'])==int(row[key+'S.five'])+int(row[key+'S.rest'])
                assert float(row[tag+'draw.costC'])==float(row['full.R.draw.costC'])
        for arm in ['both','in','out']:
            for c in ['five','~','⏎','。','？','！']:
                key='center.'+arm+'.'+c+'.'
                assert math.isclose(float(row[key+'total']),float(row[key+'any'])+float(row[key+'which']),abs_tol=1e-10)
        for k,v in row.items(): sums[k]+=float(v)
assert count==n
for mode in ['full','global','column']:
    for rep in 'RNP':
        tag=mode+'.'+rep
        for target,label in [('draw',''),('two','K vs S, no census vote '),('top','eligible top-1 '),('mismatch','mismatched ')]:
            if mode!='full' and target in ['top','mismatch']: continue
            vals=[sums[tag+'.'+target+'.'+z] for z in 'KCSOT']
            assert tag+' '+label+' '.join(f'{z}={int(x)}({100*x/(n*80):.4f}%)' for z,x in zip('KCSOT',vals)) in O
        for sym in ['~','⏎','five','rest']:
            x=sums[tag+'.draw.S.'+sym]/sums['n.'+sym]
            assert f'{x*100:.4f}' in O
for sym in ['~','⏎','five']:
    for z in ['total','any','which']:
        x=sums['center.both.'+sym+'.'+z]/sums['n.'+sym]
        assert f'{x:.6f}' in O
print('poem/ledger alignment, every row, vote counts, census constancy, center log decomposition, receipt digests OK')
for name in ['brief.md','index_line.txt','followups.json']:
    text=Path(name).read_text()
    if name=='brief.md':
        assert text.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
        for h in ['## Verified','## What it means','## Open questions']: assert '\n'+h+'\n' in text
    elif name=='index_line.txt': assert len(text.splitlines())==1
    else:
        import json
        follow=json.loads(text)
        assert len(follow)<=2 and all(set(e)=={'title','goal'} for e in follow)
    nums=re.findall(r'\d+(?:\.\d+)?(?:[eE][+-]?\d+)?',text)
    missing=[x for x in nums if x not in O]
    print(name,len(nums),'numeric mentions; missing in output.txt:',missing)
    assert not missing
print('mechanical checks passed')
