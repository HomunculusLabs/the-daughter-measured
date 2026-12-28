"""Recheck the corrected bundle locally. No D185 votes, no crossing reader tasks before a lock."""
import sys
sys.dont_write_bytecode=True
import os,json,contextlib,io,inspect
from pathlib import Path
from hashlib import sha256

root=Path.cwd(); assert root.name=='20261227-burn-D185-v'
T=root.parent/'20261227-burn-D185';new=root/'intake';D=root.parent/'20261227-burn-D112'
notes=[]
def say(*xs):
    msg=' '.join(map(str,xs));notes.append(msg);print(msg)
def h(p):return sha256(p.read_bytes()).hexdigest()
assert not (new/'fresh.lock').exists()
assert h(new/'frozen.sha256')==h(T/'frozen.sha256')
for row in (T/'frozen.sha256').read_text().splitlines():
    pin,p=row.split('  ');assert h(new/p)==pin==h(T/p)
assert h(new/'preflight.txt')==h(T/'preflight.txt') and h(new/'capacity.py')==h(T/'capacity.py')
os.chdir(new);sys.path.insert(0,str(new))
import design
# This bundle is one level deeper in the verifier than in the documented deployment.
# Resolve the unchanged original D112 dependency here, not through an external write.
design.PARENT=root.parent;design.OLD=D
import analyze as a, ballots as b
assert a.ROOT==new and a.OLD==D and a.PARENT==root.parent
with contextlib.redirect_stdout(io.StringIO()):a.main()
for name in ['old-occurrences.tsv','capacity.json']:assert h(new/name)==h(T/name)
original=(T/'output.txt').read_text();replay=(new/'output.txt').read_text()
for name in ['analyze.py','ballots.py']:
    assert h(T/name) in original and h(new/name) in replay
    original=original.replace(h(T/name),h(new/name));say('Corrected intake/'+name,'sha256',h(new/name))
assert replay==original
say('Corrected no-answer replay reproduced the entire D185 receipt except the two updated code digests. Unchanged panel, all frozen files and both analysis tables verified.')
panel,freq=a.lockcheck()
for mode in ['--seal','--score']:
    try:a.handle(panel,freq,mode)
    except AssertionError as exc:assert str(exc)=='all answer pages required'
    else:raise AssertionError('missing answers accepted')
    assert not Path('fresh.lock').exists() and not list(new.glob('fresh-*'))
    say('D185',mode,'refused absent returns, no fresh output or lock.')
# Use only real archived sheets from the prior experiment. Track executed parser lines to
# ensure the validation-only path never enters the cross-sheet join or derives a winner.
code,start=inspect.getsourcelines(b.read_by_text)
first_join=start+next(i for i,line in enumerate(code) if 'out=[]' in line)
for arm,panelname in [('main','panel.json'),('dual','dual.json')]:
    folders=a.OLD_FOLDERS[arm];rows=json.loads((D/panelname).read_text());files=b.answers(D,folders)
    locked=''.join((D/(t+'.lock')).read_text() for t in folders.values())
    assert a.manifest_of(files).replace(str(D)+'/', '')==locked
    executed=set()
    def trace(frame,event,arg):
        if event=='line' and frame.f_code==b.read_by_text.__code__:
            executed.add(frame.f_lineno)
            if 'result' in frame.f_locals:assert frame.f_locals['result'] is None
        return trace
    sys.settrace(trace)
    try:assert b.read_by_text(D,folders,rows,join=False) is None
    finally:sys.settrace(None)
    assert max(executed)<first_join and a.manifest_of(files).replace(str(D)+'/', '')==locked
    joined=b.read_by_text(D,folders,rows);assert len(joined)==len(rows)
    say('D112',arm,'validated real archived rows without building cross-sheet records',len(rows),'; separately joined after manifest check',len(joined))
assert 'join=False' in inspect.getsource(a.handle)
assert not any((new/'sessions').rglob('answers*'))
assert h(a.W)==a.WSHA;say('Original weights post-check',h(a.W))
assert h(T/'output.txt')=='ad64c8b8b4c9daed74aab74426e63f9102e0b9233005b51f9b9470e1a0893e64'
say('D185-v verification 2026-12-27. Correction preserves BLOCKED. Real fresh-ballot scoring untested.')
output=root/'output.txt';header='\n--- Corrected intake checks ---\n'
output.write_text(output.read_text().partition(header)[0]+header+'\n'.join(notes)+'\n')
