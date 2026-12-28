"""D109-v: match each numeric mention to a specific original output line,
not arbitrary substrings. Run dpy receipts.py after replay.py and recompute.py.
With argument final, validate the delivery and read-only pins only.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import json,re,hashlib
here=Path.cwd(); src=here.with_name('20261227-burn-D109')
assert here.name=='20261227-burn-D109-v'
read=lambda p:p.read_text(encoding='utf8')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
original=read(src/'output.txt').splitlines(); local=read(here/'output.txt')
assert {p.name:sha(p) for p in src.iterdir() if p.is_file()}==json.loads(read(here/'source_sha256.json'))
model=Path.home()/'Projects/daughter-eim1/weights/daughter-eim1/model.safetensors'
assert sha(model)=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
assert sha(here/'PREREG.md')=='fbd17e925a1de7d9dda1ba55232ce7ed3e1858e3d09c5275805ad7f21eb52445'
assert 'PASS fresh stock teacher-forced seeded draws' in local and 'PASS unchanged D109 source snapshot' in local
if sys.argv[1:]==['final']:
    opinion=json.loads(read(here/'VERDICT.json'))
    assert set(opinion)=={'verdict','notes'} and opinion['verdict']=='PASS' and opinion['notes'].strip()
    assert 'Complete contextual numeric crosswalk PASS' in local
    vals=re.findall(r'[+-]?\d+(?:\.\d+)?',opinion['notes'])
    assert all(v in local for v in vals)
    assert all(v in local for v in re.findall(r'[+-]?\d+(?:\.\d+)?',read(here/'AUDIT.md')))
    print('VERDICT.json',opinion['verdict'],'schema, report receipts, source snapshot, registration and weight PASS')
    sys.exit()
assert len(sys.argv)==1
assert read(src/'brief.md').startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D109')
assert re.findall(r'^## (.+)$',read(src/'brief.md'),re.M)==['Verified','What it means','Open questions']
assert len(read(src/'index_line.txt').splitlines())==1
follow=json.loads(read(src/'followups.json')); assert len(follow)==1 and set(follow[0])=={'title','goal'} and all(follow[0].values())
# Each output row below is a semantic source, ordered as mentioned. Fixed
# metadata tag eim1 is a name; its digit is recorded separately as such.
refs={
 'brief.md':{2:[6],4:[296],10:[7,7,7,42,42,42,42],12:[167],16:[168,177],17:[169,178],18:[170,179],
       20:[165,177,177,296,184,184,184,219,219,218,218],
       22:[172,173,170,176,171,185,185,185,185,185,183,183,183],
       24:[192,193,194,192,193,194,200,200,214,214,215,215,215],
       26:[195,195,195,196,196,196,197,197,197,198,198,198,217,217,217,217],
       28:[227,237,237,237,231,291,291,291,275,143,150,146],
       30:[13,43,165,165,46,8,8],38:[225,285]},
 'index_line.txt':{1:[296,42,167,177,237,170,176,171,214]},
 'followups.json':{4:[296,7,7,7,225,285,171,231]}}
ledger=['document\tline\tordinal\tvalue\tsource_output_line\tcontext']
counts={}; log=[]
for doc,lines in refs.items():
    n=0
    for lineno,line in enumerate(read(src/doc).splitlines(),1):
        values=re.findall(r'[+-]?\d+(?:\.\d+)?',line)
        if not values: continue
        assert len(values)==len(lines[lineno]),(doc,lineno,values,lines[lineno])
        for j,(token,sourceno) in enumerate(zip(values,lines[lineno]),1):
            row=original[sourceno-1]
            assert re.search(r'(?<![0-9.])'+re.escape(token)+r'(?![0-9]|\.\d)',row),(doc,lineno,token,sourceno,row)
            note=row if not (doc=='brief.md' and lineno==2) else 'eim1 metadata, not a statistic; D109 dpy model line'
            ledger.append(f'{doc}\t{lineno}\t{j}\t{token}\t{sourceno}\t{note}')
            n+=1
        log.append(f'{doc}:{lineno} numerals '+', '.join(values)+' | original output lines '+', '.join(map(str,lines[lineno])))
    counts[doc]=n
assert 'REFUTED' in original[295] and 'REFUTED' in read(src/'index_line.txt') and 'REFUTED' in read(src/'brief.md')
assert '你妳我他她吾汝君自人誰兒女童姊姐娘妹' in original[6] and '你妳我他她吾汝君自人誰兒女童姊姐娘妹' in read(src/'brief.md')
Path('crosswalk.tsv').write_text('\n'.join(ledger)+'\n')
log+=['Complete contextual numeric crosswalk PASS (including metadata and identifiers) '+str(counts)+' total '+str(sum(counts.values())),
    'Source snapshot and before/after weights PASS '+sha(model)]
with Path('output.txt').open('a',encoding='utf8') as f: print(*log,sep='\n',file=f)
print(*log,sep='\n')
