"""Check the filing schema, the verifier's numeric citations, and read-only scope."""
from pathlib import Path
import hashlib, json, re
p=Path.cwd();assert p.name=='20261227-burn-D124-v'
x=json.loads(Path('VERDICT.json').read_text());assert set(x)=={'verdict','notes'} and x['verdict']=='PASS' and str(x['notes']).strip()
o=Path('output.txt').read_text()
assert 'All source artifacts unchanged; D124-v numerical and design audit passed.' in o
for f in ['VERDICT.json','AUDIT.md']:
    numbers=re.findall(r'D\d+|[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?',Path(f).read_text())
    missing=[n for n in numbers if n not in o];assert not missing,(f,missing)
    print(f, 'all numeric citations present')
for f in p.with_name('20261227-burn-D124').iterdir():
    if f.is_file():assert 'Source '+f.name+' '+hashlib.sha256(f.read_bytes()).hexdigest() in o
w=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
assert hashlib.sha256(w.read_bytes()).hexdigest()=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
print('Verdict schema valid; source and weights unchanged.')
