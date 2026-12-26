"""Append completed fresh D96-v receipts, retaining the pre-dispatch output byte for byte as a prefix."""
import sys
sys.dont_write_bytecode=True
import hashlib,json,re
from pathlib import Path
root=Path.cwd();assert root==Path(__file__).resolve().parent and root.name=='20261225-burn-D96-v'
sha=lambda a:hashlib.sha256(a).hexdigest()
oldhash='54e868f4d4f63b40f12f288e55082186b9739243268ec908f8d98df8ff28ba6a'
origplan='dd943aa6ce409367660f9ec73b6bc3d9adfeecbae576e6a33f226868c76c5b6a'
reg=Path('PREREG.md').read_bytes();assert sha(reg)=='3fc29ef92613b3b5d4f03d6315504434f2729a1b0393d5732cd83ebb77c29e07'
assert sha(reg.split(b'\n## Fresh verification pass',1)[0])==origplan
log=root/'output.txt';marker=b'\n==== D96-v fresh verification, 2026-12-25 ====\n'
prev=log.read_bytes().split(marker,1)[0];assert sha(prev)==oldhash
bundle=[marker,'Prior verifier output prefix SHA-256: '+oldhash+'\n','Prior plan prefix SHA-256: '+origplan+'\n','Appended preregistration SHA-256: '+sha(reg)+'\n']
for stem,end in [('fresh_joint','Fresh intervention gates PASS'),('fresh_static','Fresh static gates PASS'),('fresh_receipts','Fresh receipt checks PASS')]:
    logbytes=Path(stem+'.log').read_bytes()
    assert logbytes.decode().strip().endswith(end) and b'Traceback' not in logbytes
    bundle += ['\n'+stem+'.py SHA-256 '+sha(Path(stem+'.py').read_bytes())+'\n',stem+'.log SHA-256 '+sha(logbytes)+'\n', logbytes]
# Ensure all reported literal values are present in the new receipt, independent of the earlier run.
body=b''.join(v if isinstance(v,bytes) else v.encode() for v in bundle)
for path in ('brief.md','index_line.txt'):
    text=(root.parent/'20261225-burn-D96'/path).read_text()
    values=re.findall(r'\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][-+]?\d+)?',text)
    assert all(x.encode() in body for x in values)
wt=sha(Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors').read_bytes())
assert wt=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
body+=('Final weight SHA-256 '+wt+'\nFresh D96-v receipts complete.\n').encode()
if marker not in log.read_bytes():
    with log.open('ab') as f:f.write(body)
assert log.read_bytes()==prev+body
print('Retained previous output prefix:',sha(prev),'fresh receipt bytes',len(body),'output SHA-256',sha(prev+body))
if '--verdict' in sys.argv:
    rec=json.loads(Path('VERDICT.json').read_bytes());assert set(rec)=={'verdict','notes'} and rec['verdict']=='PASS' and rec['notes']
    values=re.findall(r'\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][-+]?\d+)?',rec['notes'])
    assert all(x.encode() in body for x in values)
    print('Valid VERDICT.json, fresh output supports all numeric tokens in notes:',rec['verdict'])
