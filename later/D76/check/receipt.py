"""Text-only audit and receipts. Run from D76-v after replay.py and audit.py.
Mappings key ORIGINAL file line numbers to ORIGINAL output lines, not all output
numbers as an undifferentiated set. Semantic checks in the source annotations.
"""
from pathlib import Path
from datetime import datetime
import hashlib,re,json,sys
here=Path(__file__).resolve().parent
assert here==Path.cwd() and here.name=='20261225-burn-D76-v'
origin=here.with_name('20261225-burn-D76')
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
log=[]
def put(*a):log.append(' '.join(str(b) for b in a))
brief=(origin/'brief.md').read_text()
idx=(origin/'index_line.txt').read_text()
follow=(origin/'followups.json').read_text()
record=(origin/'output.txt').read_text()
L=[None]+record.splitlines()
assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D76')
assert all(brief.count('## '+h+'\n')==1 for h in ['Verified','What it means','Open questions'])
assert len(idx.splitlines())==1 and len(json.loads(follow))<=2
assert sha(origin/'output.txt')=='c9681345529ebb595b5b27ae487cf41ca2b603b82a30ab8e767da972c7314e23'
assert sha(origin/'brief.md')=='3ed81f5d57ea5ce85d73a09684ca1e62c3376bb3a32b2ced894d5951f90a4005'
assert sha(origin/'index_line.txt')=='b023673591a061ec9f128282a49baf003551f216764edcd043add8c8004f1c1c'
assert sha(here/'PREREG.md')=='dc481a1961843f9454566aced31818d63d5dd73361c821d2e63d4761e34897ba'
put('D76-v | independent filing audit of runs/20261225-burn-D76 | 2026-12-25')
put('D76-v PREREG sha256',sha(here/'PREREG.md'))
for name in ('PREREG.md','analyze.py','output.txt','poem.txt','trace.tsv','predict.py','verify.py','verify.txt','brief.md','index_line.txt','followups.json'):
    f=origin/name
    put('original',name,'mtime',datetime.fromtimestamp(f.stat().st_mtime).astimezone().isoformat(),'sha256',sha(f))
chronology=[(origin/name).stat().st_mtime_ns for name in ('PREREG.md','analyze.py','poem.txt','output.txt','brief.md')]
assert chronology==sorted(chronology)
path=Path('~/Projects/daughter-eim1')
for src in [path/'daughter.py',path/'weights/daughter-eim1/model.safetensors',*[origin/x for x in ('PREREG.md','analyze.py','poem.txt','trace.tsv')]]:
    assert sha(src) in record,src
    put('hash matches original output',src.name,sha(src))
put('D01 and D09 anchors checked directly; previous run excerpts:')
for relative,line in [('20261223-224632',8),('20261223-224632',13),('20261224-wave1-D09',5),('20261224-wave1-D09',7),('20261224-wave1-D09',173),('20261224-wave1-D09',177),('20261224-wave3-D25',198)]:
    put(relative,'output.txt:'+str(line),(here.parent/relative/'output.txt').read_text().splitlines()[line-1])
put('\nExact worker-code replay: replay.py via dpy, copied original analyze.py and PREREG.md inside this run, adjusted only loader search path outside the script.')
put((here/'replay/comparison.txt').read_text().rstrip())
def undated(x):return re.sub(r'(elapsed|wall)=[0-9.]+s',r'\1=<time>',x)
assert undated(record)==undated((here/'replay/output.txt').read_text())
for name in ('trace.tsv','poem.txt','PREREG.md','analyze.py'):
    assert sha(origin/name)==sha(here/'replay'/name)
put('\nNumeric claim ledger. Every occurrence, including identifiers and source ranges. Evidence references original output rows, not the verifier results. Lettered tests here refer to D76 PREREG.')
refs={2:([1],'EIM identifier'),4:([1],'D76'),8:([171,142],'verdict and noninitial ~ (matched ~ because prompt is ~), not fraction of all g > 0.5'),
12:([7],'daughter.py:23-25,38-44,46-70,73-88 independently inspected'),
14:([8,18,19],'dictionary dimensions and invariant bias'),15:([21,12],'pointer split, zero predecessor, dot scale, causal cutoff'),
16:([8,9,22],'no separate gate tensor; count verified from weights'),17:([22],'mixture and id 1 before sampling, not before competition'),
19:([6,43,41,32,34,25,2,5,169,170],'machine errors are for the worker code, reproduced exactly, not verifier errors'),
23:([27,28,66,67,46],'independent seeds, full prefix rows, raw g and conditional CI design'),
25:([69,70,75,71,76,73,29,94,74],'R2s, paired gains, fixed-effect fits, transport, internal max diagnostic'),
26:([46,48,49,50,51,59,60,61,62,63],'features analyzed at analyze.py:243-265 and predict.py:11-37'),
27:([144,145,146,147],'longest repeated suffix strata, capped at 3'),
31:([117,118,115,1],'adjacent changes exclude poem boundaries; levels count and D25 reference'),
32:([128,129,130,131,132,134,135,139,140],'matched rows, after, deletion, uniform, excess, cyclic and non-sign; shuffling is alignment only'),
33:([156,167],'current 我 at t=1,65 and full example columns'),
37:([1],'D09 reference'),39:([123,124],'mean g on adjacent steps, mean score changes, not a replacement intervention')}
num=re.compile(r'D[0-9]+|[+-]?[0-9]+(?:\.[0-9]+)?(?:e[+-]?[0-9]+)?')
for fname,text,mapping in [('brief.md',brief,refs),('index_line.txt',idx,{1:([171,70,28,69,118,129,130,135],'all headline figures')}),('followups.json',follow,{4:([1],'D76')})]:
    n=0
    for lineno,ln in enumerate(text.splitlines(),1):
        nums=num.findall(ln)
        if not nums:continue
        n+=len(nums)
        lines,kind=mapping[lineno]
        missing=[x for x in nums if not any(x in L[i] for i in lines)]
        assert not missing,(fname,lineno,missing)
        put(f'{fname}:{lineno} -> output:{",".join(map(str,lines))} |',', '.join(nums),'|',kind)
    put(f'{fname}: checked {n} numeric tokens; missing 0')
put('Verifier bookkeeping: first numeric ledger invocation pointed the bootstrap citation at blank output line 45, corrected to line 46. This did not affect either rerun or the registration.')
put('Source output rows, verified by exact replay:')
for i in [30,32,34,41,43,46,88,119,136,171]:put(i,L[i])
put('\nIndependent program audit.py (with regenerate.py), via dpy. Raw bid sums and independent QK, VO products; fixed-effect Schur complement and normal equations, bootstrap by indexing poems; rotate weights rather than masks. Sampler draws and RNG streams repeated for strict comparison. Uniform control split and analytical bound are additional verification checks only.')
for f,marker in [('regeneration.txt','Independent generation PASS'),('independent.txt','Independent verification PASS')]:
    s=(here/f).read_text(); assert marker in s
    put(s.rstrip())
ind=(here/'independent.txt').read_text()
# Compare every non-epsilon decimal in the actual brief also to the independent statistics,
# in addition to original context and full replay. Temperatures come from generation.
gen=(here/'regeneration.txt').read_text()
for line in brief.splitlines():
    for token in re.findall(r'(?<![.0-9])[+-]?\d+\.\d+(?:e[+-]?\d+)?',line):
        if 'e' in token:continue
        assert token in ind or token in gen,token
put('\nChecks complete: all original output lines reproduced except elapsed times, all brief and index numbers traced, non-epsilon decimal claims present in independent results. No change to the registration. No new threshold used.')
for name in ['replay.py','regenerate.py','audit.py','receipt.py']:
    put('verifier source sha256',name,sha(here/name))
(here/'output.txt').write_text('\n'.join(log)+'\n')
print('Claim audit passed. Receipts:',here/'output.txt')
