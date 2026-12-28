"""Trace each D147 brief/index/follow-up numeral to a context-appropriate record.
Run after replay.py, via dpy. Files outside this directory are only read.
"""
from pathlib import Path
import re,hashlib,json,os,contextlib,datetime,csv,statistics
from collections import defaultdict
here=Path.cwd();src=here.with_name('20261227-burn-D147');proof=(here/'replay.log').read_text()
assert proof.rstrip().endswith('replay complete')
rd=lambda k:(src/k).read_text()
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
source=rd('output.txt');bulk,appendix=source.split('\nPost-results appendix.');lines=['']+source.splitlines()
reg='6f962ea6d24f003e0155ced45d147d411cfac4485c7b0a2811af28e4744b709d'
assert sha(src/'PREREG.md')==reg and reg in rd('sampling.log') and source.count(reg)>=6
assert sha(src/'output.txt')=='536437af7963fd4770e831727d6ba4c7c7b21deb915d0b531c163f720c12f6ae'
assert sha(src/'brief.md')=='32bf9a5ca39b2aa60e9557ce3888b607819faf982c7f5f4aa46d1ad2bfd9c349'
assert sha(src/'index_line.txt')=='032d66c7d4ef80fe4e9ad83c9abc14056a889179daadb49465752942fc04d059'
assert sha(src/'followups.json')=='2d3b8bbc7c438f537d5a641fe18c4dc47dc28f580bb6a7745234873ed1305dc5'
assert rd('sampling.log') in source and rd('sampling.log').endswith('BANK COMPLETE\n')
assert repr(rd('poem.txt')[:-1]) in bulk
assert rd('brief.md').startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D147')
assert all(('\n## '+key+'\n') in rd('brief.md') for key in ['Verified','What it means','Open questions'])
assert len(rd('index_line.txt').splitlines())==1
follow=json.loads(rd('followups.json'));assert 0<len(follow)<=2 and all(set(a)=={'title','goal'} and all(isinstance(v,str) and v for v in a.values()) for a in follow)
assert not any(tag in source for tag in ['BLOCKED',' FAIL','Traceback'])
digest=hashlib.sha256(bulk.encode()).hexdigest();assert digest in appendix and digest in rd('EXPLORATORY.md')
for k in ['analyze.py','sampling.py','reader.py','PREREG.md','slots.tsv','fresh.txt']:assert sha(src/k) in bulk
for k in ['extra.py','EXPLORATORY.md']:assert sha(src/k) in appendix
age=lambda k:(src/k).stat().st_mtime_ns
assert age('PREREG.md')<age('sampling.py')<age('fresh.txt')<age('analyze.py')<age('slots.tsv')<age('EXPLORATORY.md')<age('extra.py')<age('output.txt')<age('brief.md')
# Contexts keyed by line of the inspected document, not a global substring search.
brief={4:[1],8:[630],10:[611,613,614],14:[20,21,35,54],16:[46,71],17:[71,72,342,65],22:[73],23:[344],25:[90,98,60],29:[68,77],31:[61,337,325],35:[265,270,536,541,181,182,452,453],37:[47,22],41:[35,166,176,178],43:[641,642,643],47:[649,650]}
plan={'brief.md':brief,'index_line.txt':{1:[630,54,71,73,344]},'followups.json':{4:[630]}}
num=r'D[0-9]+|(?<![\w.])[+\-]?[0-9]+(?:\.[0-9]+)?(?:%|/[0-9]+)?'
def match(token,ln):return re.search(r'(?<![0-9.])'+re.escape(token)+r'(?![0-9]|\.[0-9])',ln) is not None
seen=set();evidence=[]
for k,ledger in plan.items():
    total=0
    for j,text in enumerate(rd(k).splitlines(),1):
        # row-59 is an unsigned identifier, not a negative statistic.
        tokens=re.findall(num,text.replace('row-59','row 59'))
        if not tokens:continue
        anchors=[]
        for val in tokens:
            hits=[a for a in ledger[j] if match(val,lines[a])];assert hits,(k,j,val)
            anchors.append(val+'@'+','.join(map(str,hits)));seen.add(val);total+=1
        evidence.append(f"{k}:{j}  "+' '.join(anchors))
    evidence.append(f'{k} numeric occurrences {total} untraced 0')
# Cross-check sign directions and comparator performance from all real uses,
# not just a near-tie at one printed precision. No further model calls.
agg=defaultdict(list)
with (src/'slots.tsv').open() as fp:
    for row in csv.DictReader(fp,delimiter='\t'):
        if row['bank']=='first':agg[row['donor'],row['mode']].append(row)
checks=[]
for (d,mode),records in agg.items():
    mean=lambda name:statistics.fmean(float(v[name]) for v in records)
    stats=[mean(k) for k in ['placement','card-cat','add-card','add-cat','G','D','cardKL']]
    rendered=' '.join(f'{k}={v:+.5f}' for k,v in zip('P H A Net G D K'.split(),stats))
    label=f'FIRST {d} all {mode} n={len(records)} '
    table=' '.join(v for v in lines if v.startswith(label));assert all(part+' ' in table for part in rendered.split()),(label,rendered)
    checks.append(label+rendered+f' removed {100*stats[-2]/stats[-1]:.2f}%')
with open('output.txt','w') as fh,contextlib.redirect_stdout(fh):
    print('D147-v | source integrity and number crosswalk (same-model verifier)')
    print('Worker PREREG predates sampling files; digest present in sampling.log. Core output digest also matches EXPLORATORY.md and appended marker:',digest)
    print('Dates below are filesystem mtimes, not independent proof of chronology.')
    for f in sorted(src.iterdir(),key=lambda f:f.stat().st_mtime_ns):
        print('target',f.name,datetime.datetime.fromtimestamp(f.stat().st_mtime).astimezone().isoformat(),sha(f))
    print('Source headings and index format OK; follow-up objects',len(follow),'title:',follow[0]['title'])
    print('Numbers @ D147/output.txt line(s) including signs, ratios and percentages. Frontmatter tag daughter-eim1 is an identifier.')
    print(*evidence,sep='\n');print('Distinct numeric strings traced',len(seen))
    print('D147-v code and plan hashes')
    for k in ['PREREG.md','replay.py','tests147.py','receipts.py','replay.log']:print(k,sha(here/k))
    print('Independent model recreation from stock, not imported D147 code:');print(proof,end='')
    print('Additional slot vs source checks, per-donor actual uses:');print(*checks,sep='\n')
    print('No input or weight edits written to D147. Crosswalk and artifact checks complete.')
print('D147 verifier receipts complete:',len(seen),'distinct numeric strings, zero missing')
