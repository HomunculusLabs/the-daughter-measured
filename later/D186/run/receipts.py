"""Run-local integrity and numerical receipt checks. No model work."""
import csv, hashlib, json, re, statistics as stats
from collections import defaultdict
from pathlib import Path

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return Path(p).read_text(encoding='utf8')
log=read('output.txt')
for file in ['PREREG.md','analyze.py','sensitivity.py','POSTHOC.md','paired.tsv','neurons.tsv','controls.tsv','sets.json','pages.jsonl','poem.txt']:
    assert sha(file) in log,file
assert hashlib.sha256(log.split('\n=== D186 exploratory')[0].encode()).hexdigest() in log
print('Registered inputs, primary segment, code and data hashes found.')
for file in ['brief.md','index_line.txt','followups.json']:
    s=read(file)
    tokens=re.findall(r'[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?(?:/\d+)?',s)
    missing=set(x for x in tokens if not re.search(r'(?<![.\d])'+re.escape(x)+r'(?!\d|\.\d)',log))
    print(file,'numeric receipts',len(tokens),'missing',sorted(missing))
    assert not missing
assert len(read('index_line.txt').splitlines())==1
assert all(v in read('brief.md') for v in ['tags: [daughter-eim1, brief, runner-astra]','## Verified','## What it means','## Open questions'])
assert 1<=len(json.loads(read('followups.json')))<=2
assert len({json.loads(s)['prefix'] for s in read('pages.jsonl').splitlines()})==320

def table(p):
    with open(p,encoding='utf8') as f: yield from csv.DictReader(f,delimiter='\t')
rows=defaultdict(list); null=defaultdict(list); n=0
for r in table('paired.tsv'):
    n+=1
    assert abs(float(r['live'])-float(r['Tfixed'])-float(r['Cfixed'])-float(r['RMSodds']))<3e-10
    assert abs(float(r['live'])-float(r['Tfixed'])-float(r['Tscale'])-float(r['Clive']))<3e-10
    for k in ['live','fixed','Tfixed','Cfixed','RMSodds']:
        rows[r['starter']+r['target'],r['edit'],k].append(float(r[k]))
assert n==192*11*2*6 and all(len(a)==192 for a in rows.values())
for r in table('controls.tsv'):
    for key in ['Live','Fixed']:
        null[r['destination'],r['list'],r['family'],key.lower()].append(float(r['mean'+key]))
assert len(null)==16 and all(len(a)==255 for a in null.values())
for d in ['聲音','時候']:
    for g in ['A','B']:
        for k in ['live','fixed']:
            val=stats.mean(rows[d,g,k]); z=[f'{val:+.4f}']
            for which in ['layer','response']:
                controls=null[d,g,which,k]
                bar=stats.quantiles(controls,n=100,method='inclusive')[94]
                z.extend([f'{bar:+.4f}',str(sum(x<val for x in controls))+'/255'])
                assert any(line.startswith(f'{d} {g} {which} {k} {z[0]} ') and z[-2] in line and z[-1] in line for line in log.splitlines())
            print('from tables',d,g,k,*z)
        cross=(d,g) in [('時候','A'), ('聲音','B')]
        for k in (['live','fixed','Tfixed','Cfixed','RMSodds'] if cross else ['live','fixed']):
            assert f'{stats.mean(rows[d,g,k]):+.4f}' in read('brief.md')
    for g in ['E','A_all','overlap','minLive']:
        assert f'{stats.mean(rows[d,g,"live"]):+.4f}' in read('brief.md')
    for k in ['Tfixed','Cfixed','RMSodds']:
        assert f'{stats.mean(rows[d,"A_all",k]):+.4f}' in read('brief.md')
assert len(list(table('neurons.tsv')))==512
print('Receipt checks passed; data rows',n)
