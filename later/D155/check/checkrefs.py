"""Context anchored source crosswalk for EVERY printed numeric occurrence including dates/IDs. See analyze.py for the independent numeric checks."""
import sys
sys.dont_write_bytecode=True
import json
from utility import *
from datetime import datetime
from collections import Counter

check('BEGIN references')
lines=['']+LOG.splitlines()
assert lines[15].endswith('REPRODUCED')
inputs=['PREREG.md','ADDENDUM.md','lab.py','anchor.py','generate.py','analyze.py','layout.py','poem.txt','draws.pt','per_seed.tsv']
for name in inputs:
    h=H(D/name);assert h in LOG
    emit(name,h,datetime.fromtimestamp((D/name).stat().st_mtime).astimezone().isoformat())
start=[datetime.fromisoformat(l.split()[1]).timestamp() for l in lines if l.startswith('start ')]
end=[datetime.fromisoformat(l.split()[1]).timestamp() for l in lines if l.startswith('end ')]
assert len(start)==len(end)==4
for i,file in enumerate(['anchor.py','generate.py','analyze.py','layout.py']):
    assert (D/file).stat().st_mtime<=start[i]+1 and start[i]<end[i]
    if i:assert start[i]>end[i-1]
    assert lines.count(['ANCHOR','GENERATION','ANALYSIS','LAYOUT'][i]+' COMPLETE')==1
assert LOG.count(ORIG)==8 and LOG.count(WT)==8
assert (D/'PREREG.md').stat().st_mtime<start[0]
assert end[0]<(D/'ADDENDUM.md').stat().st_mtime<start[1]
assert end[2]<(D/'RUN.md').stat().st_mtime<start[3]
assert end[3]<(D/'brief.md').stat().st_mtime
emit('Chronology consistent: PREREG before prior check, ADDENDUM between prior check and generation, RUN post hoc before layout; each script hash matches logged phase. No external timestamp attestation assumed.')
for key in ('brief.md','index_line.txt','followups.json','RUN.md','receipts.py','output.txt'):
    emit(key,H(D/key))
assert H(D/'output.txt')=='9be07decd33bb5bdcdf61a2fa9f16c9ce11d8f0022346fdacef1902596814b42'
brief=(D/'brief.md').read_text()
assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D155')
assert re.findall('^## (.*)$',brief,re.M)==['Verified','What it means','Open questions']
assert len((D/'index_line.txt').read_text().splitlines())==1
jobs=json.loads((D/'followups.json').read_text())
assert len(jobs)==1 and all(set(j)=={'title','goal'} and all(isinstance(v,str) and v for v in j.values()) for j in jobs)
assert 'position.2' in jobs[0]['goal'] and 'D155' in jobs[0]['goal']
emit('Structure OK, followups.json',len(jobs),jobs[0]['title'])
# Order in each list is the mention order, one exact source line per token.
tokens=re.compile(r'[-+]?\d+(?:\.\d+)?(?:e[+-]?\d+)?%?')
links={2:[2],4:[2],12:[293],14:[5,26,5,42,42],18:[293,293],20:[286,287],
       **{n:[286,287,288,62,289] for n in range(22,26)},
       27:[94]+[95]*4+[99]*4,29:[224,224,224,224]+[229]*3+[222]*3+[227]*3,
       31:[70,70,78,78,285,292,292,292,198,198,198],
       35:[123,123,124,132,132,132,133,133,133,132],37:[285,285],
       **{n:[118,121,122] for n in range(39,43)},44:[242]*3+[237]*3+[239]*3+[217],
       48:[6,6,6,8,10,10,10,11,12,12,13,13],**{n:[163,164,165,167,168] for n in range(54,58)},
       59:[170,171,176,176,176,180,180,180,180],61:[290]*3+[276]*3+[277]*3,63:[28,30]}
index={1:[2,176,224,285,229,289,289,239,239,239,217]}
for name,refs in [('brief.md',links),('index_line.txt',index),('followups.json',{4:[2,293]})]:
    doc=(D/name).read_text(); nums=tokens.findall(doc); visited=[];cis=0
    emit('Mention verification',name,'| document line -> values and original output.txt line references')
    for i,line in enumerate(doc.splitlines(),1):
        ns=tokens.findall(line)
        if not ns: continue
        assert i in refs and len(ns)==len(refs[i]),(name,i,ns,refs.get(i))
        for v,l in zip(ns,refs[i]):
            assert v in lines[l],(name,i,v,l,lines[l])
            visited.append(v)
        emit(i,' '.join(f'{v}@{l}' for v,l in zip(ns,refs[i])))
        for triple in re.findall(r'-?\d+\.\d+ \[-?\d+\.\d+, -?\d+\.\d+\]',line):
            assert any(triple in lines[l] for l in refs[i]);cis+=1
    assert visited==nums
    emit(name,'numeric occurrences',len(nums),'distinct',len(set(nums)),'missing',0,'intact intervals',cis)
assert 'PRIMARY AND SECONDARY CHECKS COMPLETE' in Path('output.txt').read_text() and 'END gate' in Path('output.txt').read_text()
emit('SOURCE CROSSWALK COMPLETE')
check('END references')
