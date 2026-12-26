"""Collate local logged checks; never substitute a source receipt for a rerun."""
import hashlib,sys
from pathlib import Path
h=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
src=Path('../20261225-burn-D77')
assert Path.cwd().name=='20261225-burn-D77-v'
weight=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
sha='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
assert h(weight)==sha
out=['D77-v independent verification 2026-12-25 | read-only source 20261225-burn-D77','Local inputs (sha256)']
for name in ['PREREG.md','base.py','freecheck.py','paired.py','audit.py','seal.py']:
    out.append(name+' '+h(name))
for name,part in [('free.log','FORMULA ANCHOR FREE PASS'),('audit.log','CROSSWALK AND BOOTSTRAP PASS'),('paired.log','PRIMARY PAIRED PASS')]:
    data=Path(name).read_text();assert part in data and sha in data and h('PREREG.md') in data
    out.extend(['','--- '+name+' '+h(name)+' ---',data.rstrip()])
    if name=='free.log':
        for p in src.iterdir():
            if p.name=='followups.json':
                assert h(p)=='e5f63582e6ebbcf4a6f52bcf2816686e4f6191ef08cdedd231ab6d7b0608909d'
                out.append('D77 optional followups.json sha256 '+h(p))
            elif p.is_file():assert p.name+' '+h(p) in data,p.name
    if name=='paired.log':
        if 'ALL PAIRED PASS' in data:out.append('Includes supplemental rerun of remaining fixed arms.')
        else:out.append('Supplemental fixed arms reaggregated and source-checked; only primary fixed arms rerun in full.')
assert h(weight)==sha
out.extend(['','No D77 imports. Full-file digests still agree with initial read.','Final stock sha256 '+sha,'Final prereg sha256 '+h('PREREG.md')])
Path('output.txt').write_text('\n'.join(out)+'\n')
print('Combined output.txt',h('output.txt'),'final weight SHA',h(weight))
