"""Non-model audit of the reporting layer, including exact literal numerals and sealed hashes."""
import sys
sys.dont_write_bytecode=True
from core import *
import re
out=Path('output.txt').read_text()
for fn in ('brief.md','index_line.txt'):
    s=Path(fn).read_text()
    allnums=re.findall(r'(?<![a-zA-Z0-9])[a-f0-9]{64}(?![a-zA-Z0-9])|\d+(?:,\d{3})*(?:\.\d+)?%?',s)
    missing=[x for x in allnums if x not in out]
    print(fn,'numeric tokens',len(allnums),'missing',missing)
    require(not missing,fn)
require(check_manifest() in out,'manifest')
require(sha(W)==WSHA and WSHA in out,'weights')
require(sha(PROTOCOL)==PSHA and PSHA in out,'protocol')
require(len(Path('index_line.txt').read_text().splitlines())==1,'index')
print('PASS: report, index and sealed references; no further model work')
