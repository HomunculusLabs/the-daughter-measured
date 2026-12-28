"""D185 delivery requirements and receipt references, not a peer review."""
from pathlib import Path as P
import re,hashlib,json

def h(f):return hashlib.sha256(P(f).read_bytes()).hexdigest()
out=P('output.txt').read_text();brief=P('brief.md').read_text();line=P('index_line.txt').read_text()
assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D185')
assert re.findall(r'^## (.+)$',brief,re.M)==['Verified','What it means','Open questions']
assert len(line.splitlines())==1 and 'BLOCKED' in line
for f in ['brief.md','index_line.txt','analyze.py','PREREG.md','output.txt','checks.txt','HANDOFF.md','poem.txt']:
    assert P(f).stat().st_size>0
for name,s in [('brief',brief),('index',line)]:
    nums=re.findall(r'D\d+|\d+(?:\.\d+)?(?:[–/]\d+)?',s)
    missing=[x for x in nums if not re.search(r'(?<![0-9])'+re.escape(x)+r'(?![0-9])',out)]
    assert not missing,missing
    print(name,'numeric receipt coverage',len(nums),'of',len(nums),'distinct',sorted(set(nums)))
for q in ['E all unique 210 pre-thin upper 75 panel 98 ceiling 46 tighter 0.075 32 ordered lengths 25','B all unique 1406 pre-thin upper 668 panel 1206 ceiling 593 tighter 0.075 554 ordered lengths 517','EB all unique 1616 pre-thin upper 743 panel 1304 ceiling 639 tighter 0.075 586 ordered lengths 542','E jade pairs 4 moon/flower pairs 42 out of 46','D112 dual mixed bare less frequent bare wins 8/10','D112 dual mixed bare second bare wins 8/11','D112 dual mixed all bare wins 20/23','N share 4/265','N share 0/99','B all free seen local_N local_NP 593 41','E all free seen local_N local_NP 46 46 30 0','75 of 106 and misses 31','173 of 239 and misses 66','0/3 answer pages 0/69','exact stock spot replays 6/6','Fresh positive controls 35','negatives 30','D112 seeds overlap 0, D112/D35 wordings overlap 0']:
    assert q in out,q
jade=[row for row in out.splitlines() if re.match('E [花月玉]{2} unique',row) and '玉' in row];assert len(jade)==4 and all(row.endswith('ordered lengths 0') for row in jade)
for f in ['PREREG.md','analyze.py','capacity.py','ballots.py','panel.json','preflight.txt','old-occurrences.tsv','capacity.json','frozen.sha256']:assert h(f) in out,f
assert h('output.txt') in P('checks.txt').read_text()
assert 'BLOCKED' in out and h('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors') in out
assert not list(P('sessions').rglob('answers*'))
print('Format, key receipts, hashes, original missing-ballot status: PASS')
