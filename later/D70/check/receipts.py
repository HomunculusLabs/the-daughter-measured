"""Plain documentary packager. Run after the native replay for the final log."""
from pathlib import Path
import re, hashlib, json, sys
from datetime import datetime
D=Path('../20261225-xmas-D70');B=Path('../20261225-burn-D70-brief')
base=[Path.home()/'Projects/daughter-eim1/weights/daughter-eim1/model.safetensors',Path.home()/'Projects/daughter-furnished/model.safetensors']
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
verdict=json.loads(Path('VERDICT.json').read_text());assert set(verdict)=={'verdict','notes'} and verdict['verdict']=='FIX'
docs=Path('documents.log').read_text(); src=(D/'output.txt').read_text();assert src in docs
fix=Path('corrected.log').read_text().split('Source evidence,')[0]
assert 'TABLE VERIFIED 32 checks' in fix and 'TABLE VERIFIED 32 checks' in docs
assert sha(B/'brief.md') in docs and sha(B/'index_line.txt') in docs and sha(D/'output.txt') in docs
brief=Path('brief.md').read_text();idx=Path('corrected_index_line.txt').read_text()
assert 'runner-astra' in brief.split('---')[1]
assert re.findall('^## (.+)',brief,re.M)==['Verified','What it means','Open questions','Verification']
assert idx.count('\n')==1 and idx.endswith('\n') and 'D70 - the consistency battery|' in idx
assert 'ALL PASS' in Path('original-check.log').read_text()
print('D70-brief-v | Independent filing audit |',datetime.now().astimezone().isoformat())
print('VERDICT:',verdict['verdict'],'; no change to the registered finding. See VERDICT.json for scope.')
print('Document check run directory:',Path.cwd())
print('No local candidate output.txt was found; all claims were tested against the actual primary receipt in',D,'and primary sources.')
print('Candidate checker re-run without modification:');print(Path('original-check.log').read_text())
print('Original verification scope and anchors:');print((D/'verify.txt').read_text())
print('Relevant protocol and code receipts:')
selected={D/'PREREG.md':[34,35,36,37,43,68,69,77,79,85,101,102,108,109,110,111,137,138,139,140,141,142,143,144,145,146],D/'analyze.py':[43,134,135,141,175,205,324,325,333,379,388,496,591,603,692,693,694,715,734,736,740,883,934,938,978,1015,1068],D.parent/'20261225-xmas-D69/CONSENSUS-PROTOCOL.md':[21,24],D.parent/'20261225-xmas-D68/output.txt':[45,66,70,71,76],D.parent/'20261225-xmas-D63/output.txt':[33,49],D.parent/'20261224-wave1-D06/output.txt':[88],D.parent/'20261224-wave3-D18/output.txt':[57],D.parent/'20261225-xmas-D58/output.txt':[562],D/'poem.txt':[1,5,9,11]}
receipts=''
for file,ix in selected.items():
    lines=file.read_text().splitlines()
    receipts+='\n'.join(f'{file} L{i}: {lines[i-1]}' for i in ix)+'\n'
print(receipts)
print('Native model job 1, partial: models.py (stopped for budget as noted in PREREG; subsequent targeted replay is separate).')
print(Path('models.log').read_text()); print('Native model job 2: primary.py (plus slim.py) — independent counts, vector fits and replay:')
replay=Path('replay.log').read_text();print(replay)
if Path('additional.log').is_file():
    replay+='\n'+Path('additional.log').read_text();print('Additional run:');print(Path('additional.log').read_text())
assert 'text stats passed' in replay
if '--final' in sys.argv:
    assert 'targeted forward complete' in replay
    series={};tab=json.loads((D/'result.json').read_text())['table']
    for row in replay.splitlines():
        if not row.startswith('independent '):continue
        _,metric,*vals=row.split();assert len(vals)==5
        for name,val in zip(('stock','fork','diff','lo','hi'),vals):assert abs(float(val)-tab[metric][name])<1e-8
        series[metric]=vals
    assert 'Control anchor reruns complete' in replay
    print('Independent recomputations of both arm estimates, differences and paired bounds:',len(series),sorted(series))
    print('Remaining registered checks: source output, original verification, code and rule audit rather than independent full paired rerun:',len(set(tab)-set(series)),sorted(set(tab)-set(series)))
    print('Scope: partial models.py stopped for budget; primary.py first stopped on label formatting (primary.log), then passed on unchanged inputs. The separation controls test sensitivity to architectural edits, not power to reconstruct history from copied upstream tensors.')
print('DOCUMENTARY RECONCILIATION OF THE ORIGINAL, followed by the primary output as a labeled excerpt:');print(docs)
print('CORRECTED DOCUMENT TABLE:');print(fix)
print('Unrounded same-page, table and calibration receipts are in',D/'result.json')
# Every number in the corrected copy must occur in actual receipts. IDs, links, dates and folder names are not measurements.
def tokens(x):
    x=re.sub(r'\[\[.*?\]\]|\b(?:D|P|X|L|n|[a-g])\d+(?:H\d+)?\b|\b\d{8}-[\w-]+|\d{4}-\d\d-\d\d|[a-f0-9]{8}…',' ',x)
    return re.findall(r'(?<![a-zA-Z0-9])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:e[-+]?\d+)?(?!\d)',x)
for name,text in [('brief.md',brief.split('---',2)[2]),('corrected_index_line.txt',idx),('VERDICT.json',verdict['notes'])]:
    nums=tokens(text);miss=set(nums)-set(tokens(src+'\n'+receipts+'\n'+(D/'verify.txt').read_text()+'\n'+replay))
    print(name,sha(Path(name)),len(nums),'numeric tokens; no receipt:',sorted(miss));assert not miss
for f in base:
    h=sha(f);assert h in src;print('Live weight SHA256:',h,'unchanged')
print('END D70-brief-v: document checks PASS, filing verdict FIX.')
