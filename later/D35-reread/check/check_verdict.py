"""Cross-file gate on the verifier decision. Run via dpy; no writes."""
import hashlib,json,re
from pathlib import Path
root=Path.cwd(); target=root.parent/'20261225-burn-D35-reread'
report=(root/'output.txt').read_text(); verdict=json.loads((root/'VERDICT.json').read_text())
assert set(verdict)=={'verdict','notes'} and verdict['verdict']=='PASS' and isinstance(verdict['notes'],str)
assert 'Verdict of this verification: PASS' in report and report.endswith('The registered result in the study itself is PARTIAL 2/3.\n')
assert (root/'fresh.txt').read_text() in report and (root/'upstream.txt').read_text() in report
num=re.findall(r'[+-]?\d+(?:\.\d+)?(?:/\d+)?%?',verdict['notes']); missing=[n for n in num if n not in report];assert not missing,missing
for f in ['PREREG.md','output.txt','brief.md','index_line.txt','all.lock','ratings.lock','key.json','paired.tsv','delivery.tsv','consensus-scrolls.txt']:
    assert hashlib.sha256((target/f).read_bytes()).hexdigest() in report
weights=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
assert hashlib.sha256(weights.read_bytes()).hexdigest() in report
assert 'PARTIAL 2/3' in (target/'index_line.txt').read_text() and 'VERDICT PARTIAL 2/3 [True, True, False]' in (target/'output.txt').read_text()
print('Cross-file verdict schema, notes, receipts, target inputs and weights PASS:',root/'VERDICT.json')
