from pathlib import Path
import json,re,hashlib
D=Path('../20261227-burn-D185');v=Path('.')
def h(path):return hashlib.sha256(path.read_bytes()).hexdigest()
assert h(D/'output.txt')=='ad64c8b8b4c9daed74aab74426e63f9102e0b9233005b51f9b9470e1a0893e64'
assert h(D/'brief.md')=='3aef5b9d977e28e694c8d3d6f3a1071c466999e9b54b7b182bf2282a5beeb6d7'
assert h(D/'index_line.txt')=='66b3733e843539b1082985583df5a65e355814414e04547603fa9609864dae4c'
assert h(v/'PREREG.md')=='304941911ea45a5e55ca80e4130adbe56fbf229162c5fff3ac96930c7cd751d0'
for f in ['PREREG.md','output.txt','recount.py','audit.py','test_intake.py','HANDOFF.md','intake/analyze.py','intake/ballots.py','intake/output.txt','brief.md','corrected_index_line.txt','VERDICT.json']:
    assert (v/f).stat().st_size
body=(v/'brief.md').read_text();idx=(v/'corrected_index_line.txt').read_text();verdict=json.loads((v/'VERDICT.json').read_text());o=(v/'output.txt').read_text()
assert body.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D185')
assert re.findall(r'^## (.*)$',body,re.M)==['Verified','What it means','Open questions','Verification']
assert len(idx.splitlines())==1 and 'BLOCKED' in idx
assert set(verdict)=={'verdict','notes'} and verdict['verdict']=='FIX' and isinstance(verdict['notes'],str)
for fn,txt in [('brief.md',body),('corrected_index_line.txt',idx),('VERDICT.json',verdict['notes']),('HANDOFF.md',(v/'HANDOFF.md').read_text())]:
    tok=re.findall(r'D\d+|\d+(?:\.\d+)?(?:[–/]\d+)?',txt);miss=[t for t in tok if not re.search(r'(?<!\d)'+re.escape(t)+r'(?!\d)',o)]
    assert not miss,(fn,miss);print(fn,'receipted',len(tok),'of',len(tok))
assert all(q in o for q in ['stock replay 6/6','E jade before thinning disjoint witnesses respecting seed & clause caps 6 same ordered lengths 1','E frozen panel jade rows 9 edges 5 upper 4 ordered length edges 0 nonjade edges 149','E jade 4 moon/flower 42 disjoint pairs',"('E', 'free'): 154",'53243602 81023252 gap 0.01668158 equal shape True selection alone clause','0/3 answer pages 0/69','D185 --seal refused absent returns','D185 --score refused absent returns','old word','Directional'.lower()])
for name in ['capacity.json','old-occurrences.tsv','preflight.txt','frozen.sha256']:
    assert h(D/name)==h(v/'intake'/name)
for root in (D,v/'intake'):
    for ln in (root/'frozen.sha256').read_text().splitlines():
        pin,p=ln.split('  ');assert h(root/p)==pin
    assert not list((root/'sessions').rglob('answers*')) and not (root/'fresh.lock').exists()
assert h(Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors'))=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
print('PASS delivery: FIX, corrected brief/index, corrected prospective intake bundle, original receipts and weights unchanged.')
