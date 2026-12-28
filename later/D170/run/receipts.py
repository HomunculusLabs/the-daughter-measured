"""Local mechanical delivery checks for D170. No model or verdict assignment."""
from pathlib import Path
import re, json, csv, hashlib, statistics

def read(f):return Path(f).read_text(encoding='utf8')
log=read('output.txt')
assert 'D170 PARTIALLY SUPPORTED 1/2' in log and 'numerical gates PASS' in log
for f in ['brief.md','index_line.txt','followups.json']:
    nums=re.findall(r'[-+]?\d+(?:\.\d+)?',read(f))
    misses=[n for n in nums if not re.search(r'(?<![\d.])'+re.escape(n)+r'(?!\d|\.\d)',log)]
    print(f,len(nums),'numeric tokens; missing',misses)
    assert not misses
brief=read('brief.md')
assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D170')
assert re.findall(r'^## (.+)$',brief,flags=re.M)==['Verified','What it means','Open questions']
assert len(read('index_line.txt').splitlines())==1
fu=json.loads(read('followups.json'));assert len(fu)<=2 and all(set(q)=={'title','goal'} for q in fu)
for name in ('PREREG.md','analyze.py','sample.py','POSTHOC.md','explain.py','pages.jsonl','blocks.tsv','pairs.tsv.gz','extra.tsv','poem.txt'):
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() in log,name
with open('blocks.tsv',encoding='utf8') as f:
    rows=[r for r in csv.DictReader(f,delimiter='\t') if r['panel']=='mark']
assert len(rows)==48 and sum(int(r['n']) for r in rows)==5294
for arm in 'ME':
    a,h=[],[]
    for r in rows:
        def x(k):return float(r[k])
        a.append((x(arm+'_A')-x('P_A'),x('N_A')-x('P_A')))
        h.append(((x('P_PR')-x(arm+'_PR'))/x('N_PR'),(x('P_PR')-x('R_PR'))/x('N_PR')))
    for name,pairs in [('agreement',a),('patch',h)]:
        top,bot=map(statistics.mean,zip(*pairs)); value=f'{100*top/bot:.3f}'
        assert all(value in read(f) for f in ('brief.md','index_line.txt','output.txt'))
        print(arm,name,value)
print('Format, receipts, archived hashes, headline arithmetic OK')
