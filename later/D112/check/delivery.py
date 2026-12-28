from pathlib import Path
import json,re,hashlib
verdict=json.loads(Path('VERDICT.json').read_text())
assert set(verdict)=={'verdict','notes'} and verdict['verdict']=='PASS' and verdict['notes']
receipt=Path('output.txt').read_text()
for p in ('VERDICT.json','AUDIT.md'):
    words=Path(p).read_text()
    missing={s for s in re.findall(r'[+-]?(?:\d*\.\d+|\d+)(?:e[+-]\d+|/\d+)?%?',words) if s not in receipt}
    assert not missing,missing
for path in ('PREREG.md','ADDENDUM.md','primary.txt','output.txt','brief.md','index_line.txt','followups.json','matches.tsv','dual-matches.tsv'):
    assert hashlib.sha256((Path('../20261227-burn-D112')/path).read_bytes()).hexdigest() in receipt
assert receipt.startswith(Path('source.txt').read_text()) and 'PASS numeric, timing-order, ledger, hash, and procedural checks' in receipt
print('Delivery schema and number checks PASS; source digests still match.',Path('VERDICT.json').resolve())
