"""Check D69's own hash using the structural boundary, not a guessed byte count."""
import hashlib, subprocess
from pathlib import Path
src=Path('../20261225-xmas-D69/CONSENSUS-PROTOCOL.md')
raw=src.read_bytes()
intro=b'## MANIFEST (computed at freeze, 2026-12-25)'
body,sep,app=raw.partition(b'\n\n'+intro+b'\n')
assert sep and not body.endswith(b'\n')
claim,filename=app.splitlines()[0].decode().split()
assert filename==src.name
print('D69 structural split: full bytes',len(raw),'before blank line + heading',len(body),'suffix bytes',len(raw)-len(body))
print('Boundary bytes, last line before second heading',repr(body.splitlines()[-1]),'then heading',repr(sep))
print('D69 embedded SHA-256',claim)
hits=[]
for desc,data in [('0 LF',body),('1 LF',body+b'\n'),('2 LF',body+b'\n\n'),('through heading without LF',body+sep[:-1]),('through heading with LF',body+sep),('full on disk',raw)]:
    v=subprocess.run(['sha256sum'],input=data,capture_output=True,check=True).stdout.decode().split()[0]
    assert v==hashlib.sha256(data).hexdigest() and raw.startswith(data)
    print(desc,'bytes',len(data),'sha256sum = hashlib',v,'matches embedded:',v==claim)
    if v==claim: hits.append((desc,len(data)))
print('D69 positive identity at',hits,'no edits or normalization. Historical time is not established by this identity.')
assert len(hits)==1
n=hits[0][1]
print('ends after line',len(raw[:n].splitlines()),'bytes before and after',repr(raw[:n][-54:]),repr(raw[n:n+25]))
assert (raw[:n]==raw.partition(claim.encode())[0] and raw[:n].endswith(intro+b'\n'))
