"""Non-model artifact consistency checks. Run after brief/index; stdout via verify.txt."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import math, re, hashlib, csv, contextlib
from collections import defaultdict

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    out=Path('output.txt').read_text()
    assert 'D75 COMPLETE:' in out and 'GATE D44 preregistered anchor PASS' in out
    assert not any('FAIL' in line for line in out.splitlines() if line.startswith('GATE'))
    assert 'D75 extension COMPLETE' in out
    for f in ['PREREG.md','analyze.py','SUPPLEMENT.md','supplement.py','edges.tsv','atlas.tsv','~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors']:
        digest=sha(f); assert digest in out,(f,digest)
        print('SHA256 in output',f,digest)
    poem=Path('poem.txt').read_text().replace('\n','⏎').replace(' ','␣')
    assert len(poem)==81 and poem in out
    print('PASS: stock poem verbatim in output with separators rendered')
    with open('atlas.tsv') as fp: atlas={r['char']:r for r in csv.DictReader(fp,delimiter='\t')}
    assert len(atlas)==384 and sum(int(r['n']) for r in atlas.values())==2048*80
    for r in atlas.values():
        assert r['staticOV+/-'] and ((int(r['n'])==0)==(r['TV']=='NA'))
        for k in list(r)[10:]:
            if int(r['n']): assert math.isfinite(float(r[k]))
            else: assert r[k]=='NA'
    print('PASS: counts; finite natural data where sampled; NA otherwise')
    sums=defaultdict(lambda:defaultdict(float)); seen=defaultdict(set)
    with open('edges.tsv') as fp:
        for z in csv.DictReader(fp,delimiter='\t'):
            c=z['query_or_source']; d=z['target']; n=int(z['n']); a=atlas[c]
            assert d in atlas and d not in seen[c] and n==int(a['n']); seen[c].add(d)
            assert math.isfinite(float(z['staticOV']))
            if not n:
                assert all(z[k]=='NA' for k in list(z)[4:]); continue
            assert all(math.isfinite(float(z[k])) for k in list(z)[4:])
            for field in ('dP','dV','pastMass','posMass'): sums[c][field]+=float(z[field])
            if d in ('~','。','⏎'):
                tok={'~':'~','。':'DOT','⏎':'NL'}[d]
                for field,lab in [('pastMass','past'),('posMass','pos_past'),('dP','dP'),('dV','dV')]:
                    assert abs(float(z[field])-float(a[lab+tok]))<1e-7,(c,d,lab)
    assert len(seen)==384 and all(len(v)==384 for v in seen.values())
    for c,acc in sums.items():
        assert abs(acc['dP'])<1e-6 and abs(acc['dV'])<1e-6
        assert abs(acc['pastMass']+float(atlas[c]['self'])-1)<1e-6
        assert abs(acc['posMass']+float(atlas[c]['pos_self'])-1)<1e-6
    print('PASS: complete ordered pairs; all natural rows conserve mass; sign fields agree across tables')
    results=re.search(r'D75 verdict=(.*?) (\d/4) A=(True|False) B=(True|False) C=(True|False) D=(True|False)',out)
    assert results
    verdict,fraction,*terms=results.groups()
    assert fraction==str(terms.count('True'))+'/4'
    for t,val in zip('ABCD',terms): assert '\n'+t+(' PASS ' if val=='True' else ' FAIL ') in out
    print('PASS: verdict aggregation',verdict,fraction)
    brief=Path('brief.md').read_text(); index=Path('index_line.txt').read_text()
    assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D75')
    for tag in ['## Verified','## What it means','## Open questions']: assert tag in brief
    assert len(index.splitlines())==1
    for path,s in [('brief.md',brief),('index_line.txt',index)]:
        assert verdict in s and fraction in s
        # Exact substrings including signs, decimals, exponents and ratios. Exclude hyphens used as word separators.
        nums=set(re.findall(r'(?<![\w])[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?(?:/\d+)?|\d+(?:\.\d+)?',s,flags=re.ASCII))
        missing=[v for v in nums if v not in out]
        print(path,'greppable:',len(nums)-len(missing),'of',len(nums),'missing',missing)
        print('tokens:',' '.join(sorted(nums)))
        assert not missing
    print('PASS: required sections, one-line index, literal-number coverage. Mechanical checks only.')
if __name__=='__main__':
    with open('verify.txt','w',encoding='utf-8') as fp,contextlib.redirect_stdout(fp): main()
