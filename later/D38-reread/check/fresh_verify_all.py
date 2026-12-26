"""Execute this verifier's fresh pass in one dpy slot, then validate the exact deliverable."""
import sys
sys.dont_write_bytecode=True
import runpy, json, re, hashlib, contextlib, io
from pathlib import Path
sig=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
R=Path('../20261225-burn-D38-reread')
source={p:sig(p) for p in R.iterdir() if p.is_file()}
W=Path.home()/'Projects/daughter-eim1/weights/daughter-eim1/model.safetensors'
pre=sig(W)
for step in ['fresh_data.py','fresh_statistics.py','fresh_citations.py','fresh_record.py']:
    with contextlib.redirect_stdout(io.StringIO()):runpy.run_path(step,run_name='__main__')
    print(step,'OK')
assert source=={p:sig(p) for p in R.iterdir() if p.is_file()} and pre==sig(W)
evidence=Path('output.txt').read_text().split('--- Fresh independent verification',1)[1]
result=json.loads(Path('VERDICT.json').read_text())
assert set(result)=={'verdict','notes'} and result['verdict'] in ('PASS','FAIL','FIX') and isinstance(result['notes'],str) and result['notes']
assert 'Fresh verification '+result['verdict']+':' in evidence
assert 'PARTIALLY 4/6' in evidence and 'all checks passed' in evidence
assert not [s for s in re.findall(r'[+\-]?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?%?',result['notes']) if s not in evidence]
print('VERDICT.json schema and numbers OK; decision:',result['verdict'],'output.txt',sig(Path('output.txt')))
print('Unchanged reread files',len(source),'weight SHA256',sig(W))
