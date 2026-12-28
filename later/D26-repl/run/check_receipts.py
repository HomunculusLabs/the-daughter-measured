"""D26-repl final text/receipt lint. No model computation."""
from pathlib import Path
import re,hashlib

output=Path('output.txt').read_text()
brief=Path('brief.md').read_text()
index=Path('index_line.txt').read_text()
assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
assert [x for x in brief.splitlines() if x.startswith('## ')]==['## Verified','## What it means','## Open questions']
assert len(index.splitlines())==1
verdict=re.search(r'D26-repl behavioral verdict: (REPLICATED|PARTIALLY|FAILED)\n',output)[1]
assert verdict in brief and verdict in index
assert 'INTERNAL NUMERICAL CHECKS PASS' in Path('check.txt').read_text()
assert output.strip().endswith('END fresh analysis')
assert all(s in output for s in ('PHASE 1 ANCHOR PASS','sample gate PASS fresh'))
lines=output.splitlines()
log=[]; bad=[]
for name,text in [('brief.md',brief),('index_line.txt',index)]:
    # Include identifiers and tag numbers: even non-quantitative numbers must appear.
    tokens=set(re.findall(r'[+-]?\d+(?:\.\d+)?%?',text))
    for s in sorted(tokens):
        rx=re.compile(r'(?<![\d.])'+re.escape(s)+r'(?!\d|\.\d)')
        hits=[str(i) for i,line in enumerate(lines,1) if rx.search(line)]
        if not hits: bad.append((name,s))
        log.append(f"{name} {s} -> output.txt L{','.join(hits[:6]) if hits else 'MISSING'}")
    log.append(f'{name} checked {len(tokens)} distinct numeric tokens')
for p in ('PREREG.md','sample.py','analyze.py','probe.py','output.txt','check.py','check.txt','brief.md','index_line.txt','poem.txt'):
    log.append(f'{p} sha256 {hashlib.sha256(Path(p).read_bytes()).hexdigest()}')
log.append('NUMBER COVERAGE '+(str(bad) if bad else 'PASS'))
Path('verify.txt').write_text('\n'.join(log)+'\n')
print('\n'.join(log))
assert not bad
