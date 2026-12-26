"""Concatenate original logs without editing, checking their provenance. No model run."""
from pathlib import Path
import hashlib,sys,datetime

def sha(file): return hashlib.sha256(Path(file).read_bytes()).hexdigest()
state=sys.argv[1]
sequence=['replay.log','anchor.log','fresh.log','results.log','delete.log','joint.log']
last={'anchor':2,'primary':4,'delete':5,'joint':6}[state]
logs=sequence[:last]
reg=sha('PREREG.md'); supp=sha('SUPPLEMENT.md'); weight=sha('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
assert reg=='56fca5f29e960758e176607d89b031caba2c6129f7d91d2d2e4a642fa67b5b20'
assert supp=='efc411ef511cbfc7213ceac914c44fcbd225cb369404b4877d2a2b1e7e15d275'
assert weight=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
prolog=['D27-repl | runner-astra | Daughter EIM-1 | D27 original 20261224-wave4-D27 | run 20261225-burn-D27-repl',
        'Four arms; probabilities at temperature 0.85 after masking ＊; ON minus OFF in percentage points (pp).',
        'Depth: positions since ~, late 41..79, early 1..5. Reader order A B C D: ON/ON ON/OFF OFF/ON OFF/OFF (writer/reader).',
        'Anchor then fresh. Slotted CPU dpy threads=1 nice=15; intervals are 95% paired seed bootstraps (2000 resamples).',
        'Warnings re unavailable NumPy are emitted by torch at import; these jobs do not use NumPy.',
        'PREREG.md sha256 '+reg,'SUPPLEMENT.md sha256 '+supp]
seen=''; parts=['\n'.join(prolog)]
for file in logs:
    text=Path(file).read_text()
    assert text.count(reg)>=2 and text.count(weight)>=2 and 'Traceback' not in text
    assert ' END ' in text
    if file=='replay.log': assert 'REPLAY PASS' in text
    if file=='anchor.log': assert 'FINAL ANCHOR PASS' in text
    if file=='fresh.log': assert 'FRESH PASS' in text and sha('anchor.log') in text
    if file=='results.log':
        assert 'FINAL ' in text
        final=text.split('FINAL ')[-1].strip()
    if file in ['joint.log','delete.log']: assert supp in text
    parts.append('===== '+file+' sha256 '+sha(file)+' =====\n'+text)
    seen+=text
scripts=['support.py','replay.py','analyze.py','collect.py']
if last>=4: scripts+=['fresh.py','rotate.py']
if last>=5: scripts+=['supplement.py']
for script in scripts: assert sha(script) in seen,script
parts.append('All archived log and script checks passed. Weights sha256 '+weight+' unchanged. PREREG.md sha256 '+reg+' unchanged.\n'+('D27-repl verdict: '+final if last>=4 else 'Anchor only.'))
Path('output.partial').write_text('\n\n'.join(parts)+'\n')
Path('output.partial').replace('output.txt')
print('Bundled',logs,'output.txt',sha('output.txt'),datetime.datetime.now().astimezone().isoformat(timespec='seconds'))
