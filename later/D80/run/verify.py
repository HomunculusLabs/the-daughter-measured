"""File-only checks. Run via dpy verify.py once brief.md and index_line.txt exist."""
from pathlib import Path
import re, itertools, gzip, hashlib, sys
R=Path(__file__).resolve().parent
assert R==Path.cwd()
o=(R/'output.txt').read_text()
b=(R/'brief.md').read_text(); line=(R/'index_line.txt').read_text()
def check(ok,msg):
    if not ok: raise AssertionError(msg)
    print('PASS',msg)

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
for f in ['PREREG.md','analyze.py']:
    check(sha(R/f) in o,f+' digest')
check('GATE D37 anchor PASS' in o and 'ALL GATES PASS' in o and 'unchanged: True' in o,'gates')
check(b.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D80') and all('\n## '+s+'\n' in b for s in ('Verified','What it means','Open questions')),'brief structure')
check(len(line.splitlines())==1,'one line')
verdict=o.split('VERDICT: ')[1].splitlines()[0].strip()
check(all(verdict in x for x in (b,line)),'verdict in brief and index '+verdict)
for f,txt in [('brief',b),('index',line)]:
    tokens=set(re.findall(r'[+-]?\d+(?:\.\d+)?(?:%|pp)?',txt))
    bad=[k for k in tokens if k not in o]
    check(not bad, f+' numbers literal in output: '+str(len(tokens))+' unique, missing '+repr(bad))
    # Also require complete decimal tokens with signs rather than substrings.
    for k in tokens:
        if '.' not in k: continue
        check(bool(re.search(r'(?<![.\d-])'+re.escape(k)+r'(?!\d)',o)),f+' '+k)

# Read the text archives directly. No weights, no saved probability arrays.
for src,arm in [('20261224-wave4-D37',a) for a in ('intact','table','m0','m1','ptr','own')]+[('20261224-wave4-D30','on')]:
    p=R.parent/src/f'corpus-{arm}.txt.gz'; check(sha(p) in o,arm+' archive digest')
    with gzip.open(p,'rt',encoding='utf8') as f: poems=[s.rstrip('\n') for s in f]
    check(all(len(t)==81 and t.startswith('~') for t in poems),arm+' dimensions')
    for c in '冬歲':
        n=sum(t[:-1].count(c) for t in poems); uses=sum(t.count(c+'月') for t in poems)
        if arm=='on':
            np=sum(c in t[:-1] for t in poems); key=f'{c} sites {n} poems {np} sampled 月 {uses}'
        else: key=f'D37 free {arm} {c} {uses}/{n} = {100*uses/n:.2f}%'
        check(key in o,key)

# Average marginal differences over permutations directly (not the subset formula).
for prefix,names in [('D',['table','M0','M1','P']),('N',['A0','M0','A1','M1','P'])]:
    block=o.split('coalitions '+prefix+' switches')[1].split(prefix+' GATE')[0]
    vals={k:tuple(map(float,(x,y,g))) for k,x,y,g in re.findall(r'^([01]+) ([\d.]+)% ([\d.]+)% ([+-][\d.]+)pp',block,re.M)}
    n=len(names); check(len(vals)==2**n,prefix+' full factorial')
    effect={name:[] for name in names}
    for order in itertools.permutations(range(n)):
        state='0'*n
        for i in order:
            after=state[:i]+'1'+state[i+1:]
            effect[names[i]].append([u-v for u,v in zip(vals[after],vals[state])]); state=after
    for name in names:
        est=[sum(v)/len(v) for v in zip(*effect[name])]
        reported=[float(x) for x in re.findall(r'([+-]\d+\.\d+)pp',block.split(prefix+' Shapley '+name+' ')[1].splitlines()[0])]
        check(len(reported)==3 and max(abs(a-b) for a,b in zip(est,reported))<0.0061,prefix+' '+name+' values from permutation average')

cells=[float(x) for x in re.findall(r'(\d+\.\d+)%',o.split('stock H冬:')[1].splitlines()[0])]
aa,ab,ba,bb=cells; fields=[float(x) for x in re.findall(r'([+-]\d+\.\d+)pp',o.split('stock gap ')[1].splitlines()[0])]
check(abs(aa-bb-fields[0])<.016 and abs((aa-ab+ba-bb)/2-fields[1])<.016 and abs((aa-ba+ab-bb)/2-fields[2])<.016,'crossed effects from cell means')
check((R/'poem.txt').read_text().removesuffix('\n').replace('\n','⏎') in o,'ritual poem')
print('ALL CHECKS PASS')
