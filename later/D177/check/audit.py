"""dpy audit.py, after both checks. Artifact validation + line-by-line numeral audit."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import re,hashlib,json,contextlib,datetime
from collections import Counter
BASE=Path('../20261227-burn-D177'); EX=Path('../20261225-burn-D15-repl'); OLD=Path('../20261227-burn-D107'); MODEL=Path('~/Projects/daughter-eim1')
W=MODEL/'weights/daughter-eim1/model.safetensors'; S=(BASE/'output.txt').read_text(); L=S.splitlines()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify_sources():
    assert sha('PREREG.md')=='055ae2aea07832a943ec23a3377614c3d662a75fab00439134a360b92cd1bc92'
    assert sha(BASE/'output.txt')=='e9c0d7e634f829f9abb813eefffb7a5f01f3a0b37bdb52e211968f573830d8e7'
    assert sha(W)=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    print('D177-v / 20261227-burn-D177-v | fresh same-model reproduction of D177, no D177 code executed')
    print('Order: dpy check_model.py ; dpy check_stats.py ; dpy audit.py. New files only here. Source receipts below use D177/output.txt line numbers.')
    print('SHA256 verification inputs:')
    for p in [Path(k) for k in ('PREREG.md','WORDING.md','check_model.py','check_stats.py','audit.py','model.log','stats.log')]: print(p,sha(p))
    assert 'Traceback' not in S and S.count('D177 END PASS')==1
    for p in sorted(BASE.iterdir()):
        assert p.is_file()
        stamp=datetime.datetime.fromtimestamp(p.stat().st_mtime).astimezone().isoformat()
        asserted=p.name not in ('brief.md','index_line.txt','README.md','receipts.py','followups.json','output.txt')
        if asserted: assert sha(p) in S
        print('source',p.name,stamp,'sha256',sha(p),'matches source log' if asserted else 'archived here')
    deps=[W,MODEL/'daughter.py',Path('../../tools/common.py'),EX/'sampler.py',EX/'measures.py',EX/'fresh.txt.gz',Path('../20261224-wave2-D15/pinyin.tsv'),*(OLD/q for q in ('fit.tsv.gz','test.tsv.gz','prefixes.txt.gz')),BASE/'PREREG.md',BASE/'sample.py']
    for p in deps:
        for k in ('pre-generation','post-generation','pre-analysis','post-analysis','pre-statistics','post-statistics'):
            assert any(x.startswith(k+' ') and x.endswith(p.name+' sha256 '+sha(p)) for x in L),(k,p)
        print('six-stage pins match',p,sha(p))
    assert all((BASE/f).read_text() in S for f in ('generate.log','measure.log'))
    primary=S.split('\nPRECISION APPENDIX')[0]; h=hashlib.sha256(primary.encode()).hexdigest()
    assert h in S and h in (BASE/'PRECISION.md').read_text()
    print('Primary results prior to appendix SHA256',h,'exactly pinned in PRECISION.md')
    def order(*filenames):
        times=[(BASE/n).stat().st_mtime_ns for n in filenames]; assert times==sorted(times)
    order('PREREG.md','sample.py','prefixes.txt.gz','generate.log','analyze.py','fit.tsv.gz','test.tsv.gz','stats.py','pairs.tsv.gz','measure.log','PRECISION.md','precision.py','output.txt','brief.md')
    assert datetime.datetime.fromisoformat(L[0].split()[0]).timestamp()>(BASE/'PREREG.md').stat().st_mtime
    assert datetime.datetime.fromisoformat(L[465].split()[0]).timestamp()<(BASE/'PRECISION.md').stat().st_mtime
    print('Chronology consistent: PREREG before generation; same through all logged gates; primary PASS before the post hoc precision note; no contemporaneous external timestamp claim.')

def audit_prose():
    # A manual map to semantically relevant source-output lines (not mere substring hits).
    sources={
      'brief.md':{2:[15],4:[15],12:[62],14:[15,64,146,147,148],18:[63,73,123],20:[473,474,476,157,475],21:[66,178,479,480],25:[66,69],31:[300,301],32:[302,303],34:[309,310],36:[502,503,504,505],37:[295,512,389,392,513,515],38:[328,329,330,331],40:[314,525],42:[121,122,90]},
      'index_line.txt':{1:[15,473,474,479,66,504,515,328,329,330]},
      'followups.json':{4:[15,329,330]}}
    print('Numeral crosswalk: D177 / brief, index, follow-up → worker output lines. Identifiers eim1, D177 and D107 are not measurements.')
    num=re.compile(r'[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?%?')
    used=set(); total=0
    for f,mapping in sources.items():
        text=(BASE/f).read_text(); ns=0
        if f=='brief.md':
            assert text.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D177')
            assert [x for x in text.splitlines() if x.startswith('## ')]==['## Verified','## What it means','## Open questions']
        if f=='index_line.txt': assert len(text.splitlines())==1
        if f=='followups.json':
            arr=json.loads(text); assert 0<len(arr)<=2 and all(set(x)=={'title','goal'} and all(x.values()) for x in arr)
        for lno,line in enumerate(text.splitlines(),1):
            tokens=num.findall(line)
            if not tokens: continue
            idx=mapping[lno]; used.update(idx); found=[]
            for z in tokens:
                candidates=[k for k in idx if z in num.findall(L[k-1])]
                assert candidates,(f,lno,z,idx); found.append(f'{z}@{candidates[0]}'); ns+=1
            print(f'{f}:{lno}',*found)
        assert ns==len(num.findall(text)); print(f,ns,'numeric occurrences, absent 0'); total+=ns
    print('All numeric occurrences checked',total,'absent 0')
    print('Selected original D177 output for traceability (not additional measurements)')
    for k in sorted(used|{16,28,65,70,81,89,105,293,326,415,451,466}): print(f'D177 source {k}',L[k-1])

def combine():
    verify_sources(); audit_prose()
    for f,gate in [('model.log','MODEL CHECK PASS'),('stats.log','STATS PASS')]:
        val=Path(f).read_text(); assert val.strip().endswith(gate) and 'Traceback' not in val
        print('\nIndependent replay:',f); print(val,end='')
    data=Path('model.log').read_text(); z=re.findall(r'compared (\d+) max abs ([^ ]+) over tolerance 0',data); assert len(z)==5
    print('Total saved floating-point cells rechecked',sum(int(n) for n,m in z),'worst absolute difference',max(float(m) for n,m in z),'tolerance 1e-10')
    print('Identity error in the worker is specific to its unnormalized-mass path (source line 90); independent replay uses normalized ratios. It need not have identical roundoff.')
    print('Final weights sha256',sha(W),'subject PREREG sha256',sha(BASE/'PREREG.md'),'review PREREG sha256',sha('PREREG.md'))
    print('D177-v receipts complete')
if __name__=='__main__':
    with open('output.txt','w') as f,contextlib.redirect_stdout(f): combine()
    print('output.txt',sha('output.txt'),len(Path('output.txt').read_text().splitlines()),'lines, receipts complete')
