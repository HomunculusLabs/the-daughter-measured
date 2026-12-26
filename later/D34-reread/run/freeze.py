from pathlib import Path
from hashlib import sha256
p=Path('output.txt').read_bytes()
assert sha256(p).hexdigest()=='9575dfd4fdd0a05c214823b33ad940de5feb0cbced49f68158c64d4e07a5d9f7'
with Path('output-first.txt').open('xb') as f: f.write(p)
print('preserved first output:',len(p),'bytes')
