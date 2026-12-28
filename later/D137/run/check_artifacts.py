"""Mechanical receipt checks only. Run with the same dpy after routes.py."""
import re,json,csv,hashlib
from pathlib import Path
from collections import Counter
from math import gcd

def read(n): return Path(n).read_text(encoding='utf8')
def lines(n): return map(json.loads,read(n).splitlines())
def check_terms(text,log):
    parts=re.findall(r'\d+(?:\.\d+)?(?:/\d+)?',text)
    missing=[p for p in parts if not re.search(r'(?<!\d)'+re.escape(p)+r'(?!\d)',log)]
    assert not missing,missing
    print('Number strings located in output.txt:',len(parts),'of',len(parts))

log=read('output.txt'); brief=read('brief.md'); index=read('index_line.txt')
assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D137')
assert re.findall(r'^## (.*)$',brief,flags=re.M)==['Verified','What it means','Open questions']
assert len(index.splitlines())==1 and index.startswith('D137')
assert 'COMPUTE PASS\n' in log and log.endswith('EXPLORATORY COMPUTE PASS\n')
leads=json.loads(read('followups.json')); assert len(leads)<=2 and all(set(s)=={'title','goal'} for s in leads)
check_terms(brief,log); check_terms(index,log); check_terms(read('followups.json'),log)
for name in ['PREREG.md','analyze.py','routes.py','EXPLORATORY.md','paths.jsonl','edges.jsonl','probes.tsv']:
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() in log,name
assert json.loads(re.search(r'n=80 (.+)',log).group(1))+'\n'==read('poem.txt')
assert sum(1 for r in csv.DictReader(read('probes.tsv').splitlines(),delimiter='\t'))==144
edges={(r['rule'],r['state']):r['out'] for r in lines('edges.jsonl')}
seen=set(); counts=Counter(); keys=set()
for r in lines('paths.jsonl'):
    assert len(r['page'])==129 and r['page'].startswith(r['prompt'])
    key=r['condition'],r['i']; assert key not in keys; keys.add(key)
    s=r['page'][-65:]; pages=[]; chars=''
    while s not in pages:
        pages.append(s); seen.add((r['rule'],s)); assert len(pages)<=64
        y=edges[r['rule'],s]; assert len(y)==64
        chars+=s[:-1]; s=(s+y)[-65:]
    u=pages.index(s); assert u==r['skip'] and len(pages)-u==r['blocks']
    # Use first 64 of each recurrent page, not 64 emitted from it.
    m=r['motif']; cyc=chars[64*u:]
    assert (m*(len(cyc)//len(m))) in cyc*2 and len(cyc)%len(m)==0
    assert (m+m).index(m,1)==len(m) and len(m)//gcd(len(m),64)==r['blocks']
    assert (r['x'] in cyc)==r['y']
    if r['rule']=='ban': assert '~' not in r['page'][2:]+chars
    counts[r['condition']]+=r['y']
assert seen==set(edges) and len(keys)==40*384
for k,n in counts.items(): assert 'CENSUS '+k+' Y '+str(n)+'/384' in log
print('All saved closures, survival counts, slide edges, table shape, poem, digests and deliverable headers PASS.',len(keys),'rows.')
