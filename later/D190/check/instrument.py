"""Reproduce the original implementation-specific stock check, not the independent run.
Load the reviewed, pinned author file as a module using this workspace as HERE;
never invoke its main or any export logic. Reconstruct the four original sites from D53.
"""
import sys
sys.dont_write_bytecode=True
import hashlib,gzip,json,io,importlib.util
from pathlib import Path
here=Path.cwd(); assert here.name=='20261227-burn-D190-v'
source=here.parent/'20261227-burn-D190'
file=source/'analyze.py'
assert hashlib.sha256(file.read_bytes()).hexdigest()=='97907be80384f08ca49f518cf71744d79f765e472df3144bff644b73cb4ebe47'
# Bind the module to the checker directory for its path assertion, exactly as a local copy would be.
spec=importlib.util.spec_from_file_location('author_d190',file)
d=importlib.util.module_from_spec(spec);d.__file__=str(here/'analyze.py');spec.loader.exec_module(d)
d.t.set_grad_enabled(False);d.t.set_default_dtype(d.t.float64);d.OUT=io.StringIO()
d.make_tables()
assert d.t.get_num_threads()==1
with gzip.open(d.ARCH,'rt') as f:pg=[json.loads(a) for a in f]
with gzip.open(source/'natural.json.gz','rt') as f: ix=json.load(f)
ribbons=d.ribbons(pg,2048,384)
d.check_cases([d.construct(ribbons,3)[0],d.construct(ribbons,16)[32]])
def get(b):
    key,j,e=ix['full'][b][0]
    return d.Site(key-d.SEED,j,pg[key-d.SEED][:e+1])
d.check_cases([get(b) for b in ('short','long')])
assert all(d.CHECKS[x]==72 for x in d.EDITS)
original=(source/'output.txt').read_text()
for key in ['prob vs stock edits','attention vs stock edits','log vs stock edits','stock minus copy','sham K','sham U']:
    assert 'max error %s %.4e'%(key,d.ERR[key]) in original
assert all(row in original for row in d.OUT.getvalue().splitlines())
report='D190 original stock-check-only replay (separate from independent replay.py):\n'+d.OUT.getvalue()
report+='original unpadded check counts '+str(dict(d.CHECKS))+'\n'
report+='original max probability error at reported precision %.4e; max log error %.4e; PASS\n'%(d.ERR['prob vs stock edits'],d.ERR['log vs stock edits'])
assert d.sha(Path(d.WDIR)/'model.safetensors')==d.PINS[Path(d.WDIR)/'model.safetensors']
report+='stock SHA256 after probe '+d.sha(Path(d.WDIR)/'model.safetensors')+'\n'
print(report)
with open('output.txt','a') as f:f.write(report)
