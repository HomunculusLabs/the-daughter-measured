"""Mechanical delivery check: run with the same dpy launcher after split.py."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import hashlib, json, re, csv

def read(fn): return Path(fn).read_text(encoding='utf8')
out=read('output.txt')
assert 'D139 COMPLETE | ALL INTEGRITY GATES PASS' in out
assert out.rstrip().endswith('D139 POSTHOC COMPLETE | ALL INTEGRITY GATES PASS')
for f in ['PREREG.md','analyze.py','pages.tsv','pairs.tsv','POSTHOC.md','split.py','poem.txt']:
    assert hashlib.sha256(Path(f).read_bytes()).hexdigest() in out, f
for fn in ['brief.md','index_line.txt','followups.json']:
    tokens=re.findall(r'(?:D)?\d+(?:[./]\d+)?(?:%|×)?',read(fn))
    missing=[n for n in tokens if n not in out]
    print(fn,'numeric tokens',len(tokens),'unmatched',missing)
    assert not missing
b=read('brief.md')
assert b.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D139')
assert re.findall('^## (.+)$',b,re.M)==['Verified','What it means','Open questions']
assert len(read('index_line.txt').splitlines())==1
items=json.loads(read('followups.json'))
assert len(items)<=2 and all(set(t)=={'goal','title'} for t in items)
with open('pairs.tsv',encoding='utf-8') as f:
    rows=list(csv.DictReader(f,delimiter='\t'))
for mode in ('sampler-ON','sampler-OFF'):
    pairs=[r for r in rows if r['panel']=='primary' and r['mode']==mode and r['X'] not in '年年 日日 夜夜 天天 時時 小貓'.split() and r['Y'] not in ('名字','小貓')]
    assert len({(r['X'],r['Y']) for r in pairs})==len(pairs)==240 and all(r['archive_U']==r['archive_M']=='0' for r in pairs)
    won=sum(float(r['geo_我的Y_U/M'])>1 for r in pairs)
    block=out.split('==== primary '+mode+' ====')[1].split('====')[0]
    assert f'positive pair means {won}/{len(pairs)} ' in block
    print(mode,'unseen pair wins',won,'of',len(pairs))
print('Delivery checks PASS')
