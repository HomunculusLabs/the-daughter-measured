from pathlib import Path
import hashlib,json,re
p=Path.cwd();assert p.name=='20261227-burn-D126-v'
v=json.loads(Path('VERDICT.json').read_text());assert set(v)=={'verdict','notes'} and v['verdict']=='PASS' and v['notes']
x=Path('output.txt').read_text();assert 'Independent audit PASS.' in x and 'exact replay PASS' in x
for s in ('VERDICT.json','AUDIT.md'):
    f=Path(s).read_text(); tokens=re.findall(r'D\d+(?:-v)?|n\d+|L\d+|[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?(?:/\d+)?',f)
    missing=[a for a in tokens if a not in x]; assert not missing,(s,missing)
    print(s,'all numeric tokens receipted')
assert hashlib.sha256(Path('PREREG.md').read_bytes()).hexdigest() in x
assert (p.parent/'20261227-burn-D126'/'output.txt').read_text() in x
print('Verified deliverable:',v['verdict'],Path('VERDICT.json').resolve())
