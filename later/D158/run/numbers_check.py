"""Check that brief/index figures occur literally in this run's receipt."""
import re
from pathlib import Path
receipt=Path('output.txt').read_text()
for name in ('brief.md','index_line.txt','followups.json'):
    s=Path(name).read_text()
    if name=='index_line.txt':assert len(s.strip().splitlines())==1
    elif name=='followups.json':
        import json
        rows=json.loads(s);assert 0<len(rows)<=2 and all(set(row)=={'title','goal'} for row in rows)
    else:
        assert s.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
        assert all(('\n## '+k+'\n') in s for k in ['Verified','What it means','Open questions'])
    figures=re.findall(r'(?<![\d.])[-+]?\d+(?:\.\d+)?',s)
    missing=[token for token in figures if token not in receipt]
    print(name,'numeric occurrences',len(figures),'missing',missing)
    assert not missing
print('Number receipts and structure PASS')
