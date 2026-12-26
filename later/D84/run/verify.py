"""Validate artifact consistency and number coverage with standard library only. Run via dpy."""
from pathlib import Path
import re,hashlib,csv,sys
sys.dont_write_bytecode=True
root=Path(__file__).parent.resolve()
assert Path.cwd()==root
out=Path('output.txt').read_text()
assert 'END D84' in out and 'PREREGISTERED VERDICT' in out
assert not any('FAILED' in l for l in out.splitlines() if l.startswith('GATE'))
for name in ['analyze.py','poem.txt']:
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() in out,name
reg=Path('PREREG.md').read_text().split('\n## Dated notes',1)[0]
frozen='a26fad15dc50c2d53b5fda56c9d040af0fdc17e3c0425e9f60c4c89262bd814d'
assert hashlib.sha256(reg.encode()).hexdigest()==frozen
assert frozen in out or hashlib.sha256(Path('PREREG.md').read_bytes()).hexdigest() in out
if 'END D84 EXPLORATION' in out:
    assert hashlib.sha256(Path('paths.py').read_bytes()).hexdigest() in out
    assert 'D84 full-sequence crosscheck PASS' in out
rows=list(csv.DictReader(open('neurons.tsv'),delimiter='\t'))
assert len(rows)==256 and len(set(r['unit'] for r in rows))==256
assert Path('neurons.tsv').read_text() in out
verdict=out.split('PREREGISTERED VERDICT: ')[1].splitlines()[0].strip()
print('Verifying against',verdict)
for name in ['brief.md','index_line.txt']:
    t=Path(name).read_text()
    if name=='brief.md':
        assert t.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D84')
        assert all(x in t for x in ('## Verified','## What it means','## Open questions'))
    else: assert len(t.splitlines())==1
    assert verdict in t
    # Numeric strings including ids, percentages and cited rounded precision; exact substring check for each.
    items=re.findall(r'(?:D\d+|L\d+[Hn]\d+|\d+\.\d+(?:e[-+]?\d+)?|\d+/\d+|\d+)%?',t)
    missing=[x for x in items if x not in out]
    print(name,'number references',len(items),'unique',len(set(items)),'missing',missing)
    assert not missing
print('Artifacts, numbered claims, preregistration, executable and poem receipts PASS')
