"""Collect the independent checks, only if complete. Run via dpy after replay.py and audit.py."""
import hashlib,re,json
from pathlib import Path
A=Path('../20261225-burn-anthology')
get=lambda path:Path(path).read_text(encoding='utf8')
sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
assert Path.cwd().name==A.name+'-v'
match=get('model.txt');audit=get('audit.txt');words=get('reading.md')
assert match.splitlines()[-1].startswith('MODEL PASS ') and audit.endswith('STATIC PASS\n')
assert sha('PREREG.md') in match and sha('PREREG.md') in audit
assert sha('audit.py') in audit
assert all(sha(p) in audit for p in A.iterdir() if p.is_file())
assert sha('poem.txt')==sha(A/'poem.txt')
wt=Path.home()/'Projects/daughter-eim1/weights/daughter-eim1/model.safetensors'
assert sha(wt) in match and sha(wt) in audit
for line in ['full causal replay 19328 / 19328 poems 1546240 draws. Mismatched rows 0','picks 24/24','L scores 38660','S scores 5495','pointer-on source mismatches 24 of 24','temperature-1 source mismatches 24 of 24']:
    assert line in match
assert match.count('rank differences 0')==2
assert 'picks found in saved shortlists 23 of 24' in audit and '48 of 48' in audit
assert 'match L3918 cup seed 81509600' in audit
assert all('missing []' in line for line in audit.splitlines() if 'numeric occurrences' in line)
assert 'L3918' not in ''.join(p.read_text() for p in A.glob('read-*.txt'))
assert (A/'ranked-L.tsv').read_text().splitlines()[3918].split('\t')==['L3918','0.12655601322297536','81509600','28','37','我的名字，未歸來。']
assert '6.938893903907228e-17' in match and '5.551115123125783e-17' in match
summary='''ANTHOLOGY-V | PASS | File the original brief and index unchanged. Separate same-model verification, not a second engine or human review.
No change to verifier PREREG. The writer's time guard is allowed. No undisclosed switch of criteria found. Not all editorial choices were preregistered.
Every brief and index number checked against the writer's output and source evidence. Full pool causal RNG replay 19328/19328 (1546240 draws); separate uncached generation 24/24 selections. All 43723 distinct candidates rescored, 0 rank changes. Source, book, deck and offline proof checks passed. No weight file changes detected.
23/24 picks located in the saved motif sheets. L3918 is in the full rank table, not those sheets. Neither protocol nor brief requires exclusive selection from the sheets. Editorial target only, not evidence of typical quality, original authorship, or permission to distribute.
'''
files=['replay.py','audit.py','finish.py','reading.md','model.txt','audit.txt','poem.txt']
info='\n'.join(f'{f} sha256 {sha(f)}' for f in files)+f'\nweights final sha256 {sha(wt)}\n'
text='\n'.join([summary,info,'=== Independent model and controls ===',match,'=== Independent source, extraction, output, numbers and cross-format checks ===',audit,'=== Protocol, power and editorial scope ===',words,'FINAL PASS\n'])
Path('output.txt').write_text(text,encoding='utf8')
print(summary,info,'output.txt sha256',sha('output.txt'))
if Path('VERDICT.json').exists():
    v=json.loads(get('VERDICT.json')); assert set(v)=={'verdict','notes'} and v['verdict']=='PASS' and v['notes']
    values=re.findall(r'\d+(?:\.\d+)?',v['notes']);assert all(n in text for n in values)
    print('VERDICT.json schema and numeric coverage PASS',sha('VERDICT.json'))
