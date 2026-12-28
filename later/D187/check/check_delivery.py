"""Final contract check via dpy, no model load or writes."""
import json,re
from pathlib import Path
v=json.loads(Path('VERDICT.json').read_text())
assert set(v)=={'verdict','notes'} and v['verdict']=='PASS' and isinstance(v['notes'],str) and v['notes']
log=Path('output.txt').read_text()
assert log.endswith('All checks PASS.\n') and 'D187 decision common, identity, special True False False' in log
for f in ['AUDIT.md','VERDICT.json']:
    ns=re.findall(r'D\d+|L\dH\d|[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?(?:/\d+)?',Path(f).read_text())
    missing=[x for x in ns if x not in log]
    assert not missing,(f,missing)
    print(f,'all numbers greppable in output.txt')
print('VERDICT.json schema and vote match: PASS')
