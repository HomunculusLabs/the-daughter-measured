"""D75-v: contextual numeric receipts. Read the run, never execute its scripts.
Call after samples.py, analyze.py, atlas.py using dpy.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import hashlib,re,json
from datetime import datetime
from collections import defaultdict

src=Path('../20261225-burn-D75'); outfile=Path('output.txt')
res=outfile.read_text().split('D75-v context crosswalk')[0]
original=(src/'output.txt').read_text(); lines=['']+original.splitlines()
assert '>=.5' in Path('analyze.py').read_text() and '>=0.50' in (src/'PREREG.md').read_text()
assert 'temperature=0.85' in Path('samples.py').read_text() and '0.85' in (src/'PREREG.md').read_text()
# Map brief line -> receipt lines + producing regions of analyze.py (S = supplement.py).
# The line-level alignment prevents a global grep from matching an unrelated metric.
refs={
4:('2','18-25'),6:('2 45 98 114 184 212','203-238 308-343 358-385 545-547'),
10:('8 11 16-19','63-76 105-116 131-164'),
14:('28 228 249-250 277 282 389 394','391-394 408-432 449-453 487-497'),
15:('226-227 305-313 389-391 417','387-389 400-401 413-419 436-438 456-459 494-499'),
16:('318-319 346-348 419-420','437 441-443 474-485 498-499'),
17:('2 9 309 337 421 452 456 464-465','22-23 405-406 417 444-445 501-509'),
21:('24','170-199'),23:('24 31-36 40-43','203-238'),25:('34-38','219-227'),
29:('48 75 79','78-80 278-298 308-325'),31:('58 75 82 85 98 123 147','308-331'),
32:('79-88','285-296 318-325'),33:('76-78 91 94','286-298 318-325'),
37:('98-106 114','240-259 332-342'),39:('107 109-112','260-276'),
43:('164-166','18-21 345-369'),45:('168 170 175 184','345-356 370-377'),
46:('170 174 176-177 498','345-377 S64-75'),47:('198-202 207-208','345-356 380-385'),
51:('499','S76-95'),53:('509 520-523','S11-30 S50-55 S96-101'),54:('524-530','S11-30 S41-56 S102-103'),
58:('28 228 475-476 487','460-462 510-525 S61-63'),60:('15-19 478-484 501 533-538','43-47 170-186 550-552 S37-46 S55-58 S94 S108')}
index_map={1:('2 35 36 176 184 212 282','203-238 345-377 424-431 545-547')}

def hashof(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pick(region):
    ii=[]
    for s in region.split():
        v=s.split('-');ii+=list(range(int(v[0]),int(v[-1])+1))
    return ii

def log(*a):
    print(*a)
    with outfile.open('a') as f:print(*a,file=f)

assert original.count('D75 COMPLETE:')==1 and 'D75 extension COMPLETE' in original
assert not any('FAIL' in s for s in lines if s.startswith('GATE'))
assert sum(s.startswith('GATE') for s in lines[:485])==26
assert all(t in res for t in ['sampling end','analysis end','atlas end','D75 independent scoring A B C D True False False False 1/4'])
log('D75-v context crosswalk | the references below name original D75 output and code lines. Independent numbers above.')
for filename in ['PREREG.md','analyze.py','output.txt','edges.tsv','atlas.tsv','supplement.py','SUPPLEMENT.md','brief.md','index_line.txt']:
    p=src/filename; h=hashof(p)
    if filename not in ['output.txt','brief.md','index_line.txt']:assert h in original
    if filename=='PREREG.md':assert original.count(h)==4 and h in Path('PREREG.md').read_text()
    if filename=='output.txt':assert h=='22e27a8ffb42565ec133af8cd5983db0b1932188327bdd4e95b960d62fe94e33'
    log('D75',filename,'sha256',h,'mtime',datetime.fromtimestamp(p.stat().st_mtime).isoformat())
assert (src/'PREREG.md').stat().st_mtime<(src/'analyze.py').stat().st_mtime<(src/'output.txt').stat().st_mtime
for p in ['model.safetensors','config.json']:
    d=hashof(Path('~/Projects/daughter-eim1/weights/daughter-eim1')/p)
    assert original.count(d)==4 and d in res
    log('unchanged hash in main and extension start/end and live',p,d)
# Identify Dxx and LxHy as identifiers, not sample statistics. Extract all numeric occurrences otherwise.
pat=re.compile(r'[+-]?\d+(?:\.\d+)?(?:e[-+]?\d+)?(?:/\d+)?')
seen=[];numeric=[];miss=[];notrerun=[]
for name,grid in [('brief.md',refs),('index_line.txt',index_map)]:
    body=(src/name).read_text()
    if name=='index_line.txt':assert len(body.splitlines())==1
    else:assert all(y in body for y in ('tags: [daughter-eim1, brief, runner-astra]','## Verified','## What it means','## Open questions'))
    for num,txt in enumerate(body.splitlines(),1):
        identifiers=re.findall(r'D\d+|L\d+H\d+|eim\d+',txt)
        for ident in identifiers:
            assert ident in original or ident=='eim1'
        tokens=pat.findall(re.sub(r'D\d+|L\d+H\d+|eim\d+','',txt))
        if not tokens:continue
        orig,code=grid[num]; location=pick(orig); contexts='\n'.join(lines[l] for l in location)
        log(name,'line',num,'D75 output',orig,'source',code,'tokens',' '.join(tokens))
        for number in tokens:
            seen.append(number)
            # permit a prose magnitude matching the signed value; do not turn a negative into a positive.
            expr=r'(?<![.\d])'+re.escape(number)+r'(?!\d)'
            if number not in original or not re.search(expr,contexts):miss.append((name,num,number))
            if '.' in number and 'e' not in number and number not in {'0.85','0.50'}:
                numeric.append(number)
                if not re.search(expr,res):notrerun.append((name,num,number))
log('numeric occurrences excluding identifiers',len(seen),'distinct',len(set(seen)),'context mismatches',miss)
log('estimated decimal occurrences',len(numeric),'distinct',len(set(numeric)),'not present in independent results',notrerun,'(design constants 0.85 and 0.50 checked against preregistration and code)')
# Confirm full original signed CI strings in the verifier rerun for cited intervals (on the original RNG stream).
intervals=re.findall(r'[+-]?\d+\.\d+ \[[+-]\d+\.\d+,[+-]\d+\.\d+\]',(src/'brief.md').read_text())
log('full signed/absolute interval strings checked',len(intervals),'missing in rerun', [i for i in intervals if i not in res])
assert not miss
assert not notrerun
assert not [i for i in intervals if i not in res]
log('Receipt details: error magnitudes (1.776e-15 and 5.690e-15) refer to D75 instrumentation, not verifier roundoff. Original 26 primary gates PASS. Identifiers D44, D47, D75 and L1H1 checked in context. D75-v has not executed D75 code.')
log('Verifier file hashes:',*(f'{p}={hashof(Path(p))}' for p in ['PREREG.md','samples.py','analyze.py','atlas.py','evidence.py']))
