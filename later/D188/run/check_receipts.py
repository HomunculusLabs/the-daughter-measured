"""Mechanical contract, quote and ledger integrity checks. No model or independent assessment."""
from pathlib import Path
import re,hashlib,json,gzip,csv
from collections import Counter

def text(s):return Path(s).read_text(encoding='utf8')
def digest(b):return hashlib.sha256(b).hexdigest()
log=text('output.txt')
assert 'D119 ANCHOR PASS' in log and 'PASS gates, source, PREREG and weights unchanged. DONE' in log
assert 'D188 EXPLORATORY PASS' in log and 'D188 PARTIALLY SUPPORTED 3/4' in log
first,post=log.split('\nmain-only log sha256 ')
assert digest(first.encode())==post.split()[0]
for p in ['PREREG.md','analyze.py','SUPPLEMENT.md','cross.py','fresh.jsonl','sites.tsv.gz']:
    assert log.count(digest(Path(p).read_bytes()))>=2,p
assert repr(text('poem.txt').removesuffix('\n')) in log
for p in ('brief.md','index_line.txt','followups.json'):
    s=text(p)
    if p=='brief.md':
        assert s.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D188')
        assert re.findall('^## (.*)$',s,re.M)==['Verified','What it means','Open questions']
    if p=='index_line.txt':assert len(s.splitlines())==1 and 'PARTIALLY SUPPORTED 3/4' in s
    if p=='followups.json':assert 0<len(json.loads(s))<=2 and all(set(x)=={'title','goal'} for x in json.loads(s))
    toks=re.findall(r'D\d+|L\d+H\d+|[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?',s)
    missing=[x for x in toks if x not in log]
    intervals=re.findall(r'([+-]\d+\.\d+ \[[+-]\d+\.\d+, [+-]\d+\.\d+\])',s)
    print(p,'tokens',len(toks),'unlocated',missing,'complete estimates with intervals',len(intervals),'missing', [x for x in intervals if x not in log])
    assert not missing and all(x in log for x in intervals)
source=[json.loads(s) for s in text('fresh.jsonl').splitlines()]
assert len(source)==1024
counts=Counter();sums=Counter()
with gzip.open('sites.tsv.gz','rt',encoding='utf8') as f:
    rows=csv.DictReader(f,delimiter='\t')
    for page in source:
        s=page['text'];assert len(s)==81
        for t,ch in enumerate(s[:80]):
            if ch!='。':continue
            previous=s[:t]; group='hasLF' if '\n' in previous else 'noLF'
            for target in ('LF','~','我','ordinary'):
                r=next(rows)
                assert (int(r['seed']),int(r['t']),r['target'])==(page['seed'],t,target)
                assert (int(r['nLF']),int(r['nDotLF']),int(r['nDotTilde']))==(previous.count('\n'),previous.count('。\n'),previous.count('。~'))
                def val(k):return float(r[k])
                I=val('Y11_total')-val('Y10_total')-val('Y01_total')+val('Y00_total')
                assert abs(I-val('I_total'))<1e-9
                assert abs(I-val('I_redirected')-val('I_copied'))<1e-9
                assert abs(I-val('R_total')-val('X_total')-val('U_total'))<1e-9
                if target=='LF':counts[group]+=1;sums[group]+=I
    assert next(rows,None) is None
for group,n in counts.items():
    estimate=f'{100*sums[group]/n:+.4f}'
    assert f'{group} stops={n} ' in log and re.search(rf'^{group} I total +{re.escape(estimate)} ',log,re.M)
    print('ledger',group,n,estimate)
print('Mechanical checks passed; evidence prefix digest',digest(first.encode()))
