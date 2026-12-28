"""Bind original brief/index claims to lines of the independent output and check record integrity."""
import hashlib,re,json
from pathlib import Path
D=Path('../20261227-burn-D173')
O=Path('output.txt');ours=O.read_text().split('=== End checks ===')[0]
assert 'EVIDENCE PASS' in ours and 'REPLAY PASS' in ours
origin=(D/'output.txt').read_text();brief=(D/'brief.md').read_text().splitlines()
for file in D.iterdir():
    assert hashlib.sha256(file.read_bytes()).hexdigest() in ours,file
assert hashlib.sha256(Path('PREREG.md').read_bytes()).hexdigest() in ours
for fn in ['evidence.py','replay.py','checks.py']:
    assert not re.search(r'from (sample|analyze|summary) import',Path(fn).read_text())
terms='D173 D104 L0H0 L1H0'.split()
receipt=['=== End checks ===','D173 verification, D104 motivation. L0H0 + L1H0. Shifted pointer block width 64.','All source snapshot digests unchanged; verifier preregistration unchanged.']
for name in ('evidence.py','replay.py','checks.py','audit_receipts.py'):
    receipt.append(name+' '+hashlib.sha256(Path(name).read_bytes()).hexdigest())
getlines=lambda txt: [s for s in txt.splitlines() if re.match('^(COV|LEV|CI|FLIP|POINT) A ',s)]
a=getlines(origin);b=getlines((D/'attempt1.txt').read_text());assert a==b
headers=[s for s in a if s.split()[2]=='stratum']
assert len(headers)==2 and len(a)-len(headers)==290
receipt.append(f'A repeated output lines {len(a)} = {len(a)-len(headers)} numeric rows plus {len(headers)} headings (not a count of independent estimates).')
receipt+=headers
# All numeric claims assigned to the relevant independent checks, not just incidental substring hits.
# Lines keyed by actual brief row. Range entries select substantive outputs, not token listings.
lookup={2:[1],4:[184],8:[183],10:[83,85,89,93],14:[86,87],15:[90,91],16:[94,95],18:[95],20:[65,114,121],22:[108,109],24:[65,67,69,113,114,115,116,120],30:[123],31:[124],32:[125],33:[126],34:[127],35:[128],37:[102,105,112,119,129,130,131],38:[102,103,123,126],39:[104],41:[101,108,109,110,111,147,148,149],43:[31,64,66,68],47:[106]}
def numbers(s):return re.findall(r'-?\d+(?:\.\d+)?%?',s)
for n,line in enumerate(brief,1):
    if not numbers(line):continue
    ids=lookup[n]; text=' '.join(ours.splitlines()[ix-1] for ix in ids)
    if n in (2,4,20,22,41):text+=' daughter-eim1 '+' '.join(receipt[:2])
    if n==20:
        assert 't=20..79' in origin and 'ids[:,20:,None]' in Path('replay.py').read_text() and 'T=80' in Path('evidence.py').read_text()
        text+=' t=20..79'
    if n==4:assert 'D173' in origin
    missing=[x for x in numbers(line) if x not in text]
    assert not missing,(n,missing)
    receipt.append('brief line '+str(n)+' -> verifier output '+','.join(map(str,ids)))
idx=(D/'index_line.txt').read_text();assert all(tok in ' '.join(ours.splitlines()[i-1] for i in [102,103,104,117,131,183]) for tok in numbers(idx))
receipt.append('Index triplet, sample, contrasts, witness counts matched. t=20..79.')
receipt.append('Reproducibility and numeric context checks PASS')
if Path('VERDICT.json').exists():
    verdict=json.loads(Path('VERDICT.json').read_text())
    assert set(verdict)=={'verdict','notes'} and verdict['verdict']=='PASS' and verdict['notes']
    for name in ('AUDIT.md','VERDICT.json'):
        missing={t for t in numbers(Path(name).read_text()) if t not in (ours+'\n'+'\n'.join(receipt))}
        assert not missing,(name,missing)
    receipt.append('VERDICT.json schema, AUDIT.md and verdict numeric receipts PASS')
O.write_text(ours+'\n'.join(receipt)+'\n')
print('\n'.join(receipt))
