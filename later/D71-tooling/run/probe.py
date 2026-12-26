import hashlib, importlib.util, sys
from pathlib import Path
print(sys.version, 'scipy',bool(importlib.util.find_spec('scipy')), 'highspy',bool(importlib.util.find_spec('highspy')))
x=Path('../20261225-xmas-D69/CONSENSUS-PROTOCOL.md').read_bytes().split(b'## MANIFEST (computed')[0].rstrip()
full=Path('../20261225-xmas-D69/CONSENSUS-PROTOCOL.md').read_bytes()
print('actual whole and pre-append',len(full),repr(full[len(x)-75:len(x)+50]),hashlib.sha256(full).hexdigest(),hashlib.sha256(full.split(b'## MANIFEST (computed')[0]).hexdigest())
for n,line in enumerate(full.splitlines(keepends=True)):
    z=b''.join(full.splitlines(keepends=True)[:n]); h=hashlib.sha256(z).hexdigest()
    if h==full.split(b'## MANIFEST (computed')[1].splitlines()[1].split()[0]: print('verified prefix',n,len(z),h)
