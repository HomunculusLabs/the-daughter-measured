"""Mechanical receipt and artifact checks, no model or judgments."""
from pathlib import Path
import re,hashlib,json
out=Path('output.txt').read_text(encoding='utf8')
assert 'D187 PASS gates, inputs unchanged, DONE' in out and 'size control PASS' in out
for f in ('brief.md','index_line.txt','followups.json'):
    s=Path(f).read_text(encoding='utf8'); assert s.strip()
    if f=='brief.md':
        assert s.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D187')
        assert all('\n## '+k+'\n' in s for k in ['Verified','What it means','Open questions'])
    elif f=='index_line.txt':assert len(s.splitlines())==1
    else:
        j=json.loads(s);assert 0<len(j)<=2 and all(set(x)=={'title','goal'} for x in j)
    nums=set(re.findall(r'[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?(?:/\d+)?',s))
    missing=sorted(n for n in nums if n not in out)
    print(f,'distinct numeric tokens',len(nums),'missing from output.txt',missing)
    assert not missing
for f in ('analyze.py','PREREG.md','main.jsonl','calibration.jsonl','sites.tsv','size_control.py','SUPPLEMENT.md'):
    h=hashlib.sha256(Path(f).read_bytes()).hexdigest();assert h in out;print(f,'digest in log OK')
assert 'D187 PARTIALLY SUPPORTED 1/3' in out and 'D187 — PARTIALLY SUPPORTED 1/3' in Path('index_line.txt').read_text()
print('Artifact checks PASS')
