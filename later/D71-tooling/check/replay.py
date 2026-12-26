"""Read-only in-process replay; do not invoke the 'seal' or pre-freeze CLI branches."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import io,contextlib,json,hashlib
here=Path.cwd(); src=here.parent/'20261225-burn-D71-tooling'
sys.path.insert(0,str(src))
import freeze,rehearsal
assert freeze.ROOT==src and rehearsal.ROOT==src
h=freeze.check_manifest()
assert h=='ec41de698c2df396fded309652565604f0f730dc96117e63eb19ebf44fd9e8c7'
print('Original freeze audit (read-only)',h,flush=True)
freeze.audit()
print('Full rehearsal with fresh archive scan',flush=True)
buf=io.StringIO()
with contextlib.redirect_stdout(buf): answer=rehearsal.checks(full=True)
b=buf.getvalue().encode(); print(b.decode(),end='')
assert answer==json.loads((src/'rehearsal.json').read_bytes()) and b==(src/'replay.log').read_bytes()
assert [s for s in b.splitlines() if not s.startswith(b'reference-only')]==(src/'rehearsal.log').read_bytes().splitlines()
assert freeze.check_manifest()==h
print('PASS replay byte-for-byte',hashlib.sha256(b).hexdigest(), 'cases',len(answer['cases']), 'weights',freeze.sha(freeze.W))
