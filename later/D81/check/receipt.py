"""D81-v trace every numeric occurrence to its relevant output lines and verified code. Run via dpy after the independent checks."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import re,json,hashlib,time
from collections import Counter
from itertools import chain
import os
assert os.nice(0)==15
child=Path('../20261225-burn-D81'); folder=Path('dispatcher')
output=(child/'output.txt').read_text().splitlines(); b=(child/'brief.md').read_text().splitlines(); i=(child/'index_line.txt').read_text().splitlines()
assert b[:3]==['---','tags: [daughter-eim1, brief, runner-astra]','---'] and b[3].startswith('# D81')
assert [line for line in b if line.startswith('## ')]==['## Verified','## What it means','## Open questions'] and len(i)==1
assert not any('BLOCKED' in line for line in output)
assert 'REPLICATED' in i[0] and 'REPLICATED' in b[7] and 'timing deviation' in b[7] and 'timing deviation' in i[0]
marks={'data.log':'D81-v data gates PASS','stats.log':'D81-v bootstrap/paired/power computations PASS','controls.log':'D81-v specificity and binomial PASS','overlap.log':'Overlap check PASS'}
logs={f:Path(f).read_text() for f in marks}
for f,txt in logs.items(): assert marks[f] in txt,(f,marks[f])
# Each sequence names specific output lines in order of the quoted numbers, not just a global grep.
links={
2:('project name','analyze.py:190', [31]),
4:('card','prepare.py:232',[1]),
8:('decision','analyze.py:117-128; prepare.py:131-137; PREREG.md:16',[48,62,62,62,62,62,62,62,12,12,64,65,92,66]),
10:('population','prepare.py:59-102; analyze.py:41-95,122-124',[51,63,63,63,52,52,63,63]),
12:('word partition','analyze.py:106-114,150-170',[167,167,167,172,172,170,170,170,170,170,169,169,169,169,169,238,239]),
14:('ranks and contrasts','analyze.py:130-148; D51 analyze.py:1175-1188',[91,91,91,70,91,10,91,91,77,77,77,77,62,62,62,92,92,93,93,93,97,97,97,97,97,98,98,98,98,98,96]),
16:('power','analyze.py:97-114; power.py:33-68',[53,53,101,117,117,117,126,126,126,110,110,121,121,125,125,125,125,125,125,153,153,153,154,154]),
18:('specificity','power.py:70-110',[163,163,162,162,163,160,160,160]),
20:('receipts and timing','prepare.py:108-137,192-245; timed.py:12-42; analyze.py:178-214',[10,10,10,12,12,18,18,47,47,44,46,46,51,51,47,47]),
24:('distance','prepare.py:94-102; analyze.py:78-84,171-176',[243,242,243,243,243,243,242,244,244,244]),
30:('open question row identifiers','analyze.py:23-24,134-137',[83,85]),
'index':('one-line index','same sources as the brief',[1,48,44,62,62,62,62,62,62,12,12,167,243,126,126,126,126])}
# No contiguous number or decimal-fragment hits. An ID may be joined to text as in EIM1.
pat=re.compile(r'D\d+|(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?')
nums=lambda text:pat.findall(text)
found={k:nums(ln) for k,ln in enumerate(b,1) if nums(ln)};found['index']=nums(i[0]);assert found.keys()==links.keys()
report=[]
for ln,vals in found.items():
    desc,src,locations=links[ln];assert len(locations)==len(vals),(ln,list(zip(vals,locations)),vals[len(locations):],locations[len(vals):])
    trace=[]
    for value,num in zip(vals,locations):
        assert value in nums(output[num-1]),(ln,value,num,output[num-1],vals)
        trace.append(f'{value}@L{num}')
    report.append(f'{ln} {desc} | {src} | '+ ' '.join(trace))
# Check the ancillary numerical appearances not captured by the main table assertions.
for no,parts in [(5,['音君心新今金盡雲琴親信尋']),(10,['450711','316418','52375','238701','30,000']),(12,['232','147.494725','1.57']),(44,['120000','120,000']),(46,['103279','103000']),(47,['81000001..81103000','16/16','0.85','80']),(51,['3.43x','817,637']),(52,['754/103000','0.732%']),(53,['2000','1030','100 whole']),(62,['775','495.68','1.564','95% [1.465, 1.668]','1.414, 1.728']),(63,['0.0948%','0.0606%','2.712','1000']),(239,['904964','831','503.74','1.650']),(242,['>=3','>=2']),(252,['No swap'])]:
    assert all(q in output[no-1] for q in parts),(no,output[no-1])
# Preserve the independent logs plus source map. No copying the worker's result as our own.
def sha(file):return hashlib.sha256(Path(file).read_bytes()).hexdigest()
weights=Path.home()/'Projects/daughter-eim1/weights/daughter-eim1/model.safetensors'
assert sha(weights)=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
assert sha('PREREG.md')=='58c110e7d89ba75ce226a2f99a16897eed49e5b225552871176bedaef8b538b7' and sha(child/'PREREG.md')=='462f5c50472ef12bf68d611745a81499f88eafc4361df7e550f159047a7ca9a6'
assert sha(child/'output.txt')=='b0494a18c3e95346a2ee2377540ac006e7e8ca0c68d0d612437690fecaefac49' and sha(child/'brief.md')=='3b2c780057ab5dccc829f9c94c1fd25d4e258f6b0fc3fa49c5676c472a748770' and sha(child/'index_line.txt')=='d9ed26de98b26a8c3994a3984107c4e3dcb134522901ca1c607aa2036f325aca'
with Path('output.txt').open('w') as f:
    def emit(*args):print(*args,file=f);print(*args,flush=True)
    emit('D81-v | independent audit |',time.strftime('%F %T %Z'))
    emit('Original brief, index, results SHA256',*[sha(child/x) for x in ('brief.md','index_line.txt','output.txt')])
    emit('Not a generation rerun: all saved D81 and D51 texts reanalyzed; spread and collision samples regenerated with stock. No D81 module executed.')
    emit('Source check: D51 analyze.py:86-99,182-210,244-273,442-468,1163-1188,1244-1279,1300-1311 and D51 output.txt:32,258,261,510,547-550,566. Stock daughter.py:46-84 vs D81 prepare.py:139-227.')
    emit('Timing: research and verifier clocks from dispatch.py:24,90-96. Assignment-specific, not a daily tick.')
    for li in (folder/'dispatch.py').read_text().splitlines():
        if li.startswith('BUDGET = '):
            import ast
            lim=ast.literal_eval(li.split('=',1)[1].strip());emit('research',lim['research'],'s',lim['research']//60,'minutes; verifier',lim['verify'],'s',lim['verify']//60,'minutes')
    for li in (folder/'dispatch.log').read_text().splitlines():
        if 'LAUNCH D81 ' in li or 'END D81 ' in li or 'LAUNCH D81-v ' in li:emit(li)
    emit(Path('audit-notes.txt').read_text().strip())
    for file,txt in logs.items():print('\n'+file+'\n'+txt,file=f)
    emit('Original numeric crosswalk: brief line / index, source, value@D81 output line. Includes repeated mentions and IDs.')
    for item in report:emit(item)
    briefnums=nums('\n'.join(b)); idxnums=nums(i[0]);emit('PASS original numeric occurrences incl IDs and metadata: brief',len(briefnums),'index',len(idxnums),'total',len(briefnums+idxnums),'missing 0')
    emit('End SHA256 stock / D81-v PREREG / D81 PREREG',sha(weights),sha('PREREG.md'),sha(child/'PREREG.md'))
    emit('Checks PASS. Original decision on the achieved prefix only, not completion of registered minimum. No inference of a rhyme mechanism.')
