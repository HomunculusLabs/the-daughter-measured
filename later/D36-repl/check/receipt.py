"""Build line-level number crosswalk and receipt, using completed rerun logs as evidence.
Run from this directory via dpy after audit.py, world_check.py and sampling.py.
"""
from pathlib import Path
from hashlib import sha256
from collections import defaultdict
import re, json, os
here=Path.cwd();target=here.parent/'20261225-burn-D36-repl';orig=here.parent/'20261224-wave4-D36'
assert here.name=='20261225-burn-D36-repl-v' and os.nice(0)>=15
def dig(p):return sha256(p.read_bytes()).hexdigest()
def get(p):return p.read_text(encoding='utf8')
files=['audit.txt','worlds_check.txt','sampling.txt'];a,b,c=(get(here/f) for f in files)
assert 'PASS anchor comparisons' in a and '12,000/12,000' in b and 'PASS stock checks' in c
assert dig(target/'output.txt')=='80fd7820d58f201231771a7cbfc6a4781fcc2234df7b463daaf40a7902cc2377'
assert dig(target/'brief.md')=='d031aaa126cad13097f393a58712f1c49a088960765c245d0b9838aab86089f2'
assert dig(target/'index_line.txt')=='7940bf50321b6a58219680926eadf91a782a4dbbfff5da3de87197f1c5f2257b'
assert dig(here/'PREREG.md')=='7ce5762668d10b85f43dfdbe3dc3e678659e1cf8d2bd2d046efd27ccc5c352cd'
worker=get(target/'output.txt');wl=worker.splitlines();pr=get(target/'PREREG.md').splitlines()
assert len(wl)==160 and len(pr)==32 and all(s in wl for s in c.splitlines()[:3]);assert '95th' in pr[27]
assert '90% interval' in wl[27] and '95%' in pr[29] and '0.025' in get(orig/'analyze.py')
# s-line -> output lines. PREREG for calculation rules; O for original Opus source; A for worker analysis, S simulation.
line_map={2:'1',4:'1',6:'1 35 130 154 160',10:'1 6 7 8 57',12:'9 19 28 34 35 36',14:'9 34 43 54 55',16:'59 65 66 70 71',18:'72 74',
          20:'1',22:'10 74',23:'11 74',24:'12 74',25:'13 74',26:'14 74',27:'15 74',28:'16 74',30:'76 77 78 79 80 81 84',34:'91 92 93 94 95',36:'103 106 108 113 122 123 132 137 146 147 P28',38:'106',40:'128 152',41:'128 152',42:'128 152',43:'125 128 149 152',45:'111 113 115 116 122 124 127 129 135 137 139 140 146 148 151 153',49:'91 108 115 119 126 130 132 139 143 150 154',51:'3 56 60 64 65 102 104 157 158',55:'19 20 68 69',59:'114'}
# Only numeric substrings are required by the lane. Also report any weaker metadata-only matches.
num=re.compile(r'\d+(?:,\d{3})*(?:\.\d+)?')
def tokens(s):return num.findall(s)
idx='1 9 34 35 70 71 74 113 115 119 128 129 130 137 139 143 152 153 154'
record=[];count=[]
for f in ['brief.md','index_line.txt']:
    source=get(target/f);alls=tokens(source);assert all(t in worker for t in alls)
    for line,s in enumerate(source.splitlines(),1):
        lits=tokens(s)
        if not lits:continue
        refs=(line_map[line] if f=='brief.md' else idx).split();cut='\n'.join(pr[int(z[1:])-1] if z[0]=='P' else wl[int(z)-1] for z in refs)
        assert all(k in cut for k in lits),(f,line,[(k) for k in lits if k not in cut]);record.append(f'{f}:{line} | {" ".join(lits)} | {" ".join(refs)}')
    count.append(f'Worker {f}: {len(alls)} numeric occurrences; {len(set(alls))} distinct literals, none absent; all matched to cited lines.')
assert '95th' not in worker and '95th' in get(target/'PREREG.md')
# Do not use text from a draft as support for its own numbers.
old=[1,6,7,8,9,19,20,28,34,35,36,43,54,55,57,59,65,66,68,70,71,72,74,76,77,78,79,80,81,84,89,91,103,104,108,114,125,127,128,129,130,139,149,151,152,153,154,155,157,158,160]
evidence='\n'.join(['D36-repl-v / verification receipt; run 20261225-burn-D36-repl-v. Verifier and worker: Astra. Original D36: Opus.',
    'Methods: audit.py -> audit.txt (binary census, numerical R2 rerun, order and tag nulls, fresh stock), world_check.py -> worlds_check.txt (independent simulation), sampling.py -> sampling.txt (cache replay, D19 stock). All via dpy, one at a time.',
    'The full slow Opus run was compared to the supplied replay, not rerun in full here. Its observed-data R2 fit was rerun. The worker replication was rederived independently.',
    'Conditional histogram test: training counts for ~, ＊, 。 are not descending. Exempt the 2 reserved tokens for 2,673; literal all-sign addition 16,578.',
    'Astra worker output.txt SHA256 '+dig(target/'output.txt'),
    'Original Opus R2 median/90%: analyze.py lines 854-879. Opus simulation ranges: lines 951-977, central 95% (2.5% through 97.5%).',
    '\n[Independent receipt A, B, anchor and stock checks]',a,'[Independent receipt C and D]',b,'[Sampling checks]',c,
    '[Worker PREREG.md excerpts for decision rules — unchanged SHA in audit.txt]',*['P%d %s'%(i,pr[i-1]) for i in (9,14,16,18,20,24,25,26,28,30,32)],
    '\n[Selected worker output.txt receipts; numbers prefixed with original output line numbers]',*['L%d %s'%(i,wl[i-1]) for i in old]])
corrected=get(here/'brief.md');index=get(here/'corrected_index_line.txt');verdict=json.loads(get(here/'VERDICT.json'))
assert corrected.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D36-repl') and all(f'## {s}\n' in corrected for s in ['Verified','What it means','Open questions','Verification'])
assert len(index.splitlines())==1 and 'PARTIALLY' in corrected and 'PARTIALLY' in index
assert set(verdict)=={'verdict','notes'} and verdict['verdict']=='FIX' and 'in progress' not in verdict['notes']
for ident,text in [('corrected brief.md',corrected),('corrected_index_line.txt',index),('VERDICT.json',verdict['notes'])]:
    vals=tokens(text);missing=sorted(set(t for t in vals if t not in evidence));assert not missing,(ident,missing)
    count.append(f'{ident}: {len(vals)} numeric occurrences; {len(set(vals))} distinct literals. All greppable in evidence before the crosswalk.')
for ident in ('audit.py','world_check.py','sampling.py','receipt.py','PREREG.md','brief.md','corrected_index_line.txt','VERDICT.json'):
    count.append(ident+' sha256 '+dig(here/ident))
assert dig(here/'fresh.txt.gz')==dig(target/'fresh.txt.gz')
model=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors');assert dig(model)=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
count.append('Final weights SHA256 '+dig(model)+' unchanged')
count.append('VERDICT FIX (scope and interpretation only); registered PARTIALLY retained; check complete.')
result=evidence+'\n\n[Worker number crosswalk: original brief line | numeric occurrences | worker output lines; P = worker plan. 95th percentile as a rule is explicit in P28.]\n'+'\n'.join(record)+'\n\n[Final checks]\n'+'\n'.join(count)+'\n'
(here/'output.txt').write_text(result,encoding='utf8')
print('\n'.join(count));print('output.txt',len(result.encode()),'bytes',dig(here/'output.txt'))
