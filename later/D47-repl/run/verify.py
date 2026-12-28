"""Mechanical delivery checks (not independent peer review). Does not write to shared locations."""
import sys
sys.dont_write_bytecode=True
import re,hashlib,gzip,json
from pathlib import Path
import math


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test():
    out=Path('output.txt').read_text();brief=Path('brief.md').read_text();idx=Path('index_line.txt').read_text()
    assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
    assert all('\n## '+s+'\n' in brief for s in ('Verified','What it means','Open questions'))
    assert len(idx.splitlines())==1
    verdict=re.search(r'D47-repl verdict (\w+);',out).group(1)
    assert verdict in ('REPLICATED','PARTIALLY','FAILED') and verdict in brief and verdict in idx
    print('sections, one index line and recorded verdict:',verdict)
    for label,doc in [('brief',brief),('index',idx)]:
        # Include integers in IDs and percentages. Check compounds by individual numeric tokens, as well as literal strings.
        numbers=re.findall(r'\d+(?:\.\d+)?',doc)
        missing=[v for v in numbers if v not in out]
        print(label, 'numeric literals',len(numbers),'unique',len(set(numbers)),'missing',missing)
        assert not missing
        fractions=re.findall(r'\d+/\d+',doc)
        assert all(f in out for f in fractions)
    for token in ('Phase 1 ANCHOR PASS','D47 exact counts + published point anchors PASS','D42 exact counts + published point anchors PASS','Calibration gates PASS','unchanged PASS','L1 identity','0/800000','POST weights sha256'):
        assert token in out
    assert out.count('bootstrap endpoints 24/24')==2 and out.count('draw mismatches 0/800000')==2
    pin=json.loads(Path('replayed.json').read_text())['reg']
    assert pin['weights']==digest('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
    assert pin['prereg']==digest('PREREG.md')
    for key in ('prereg','weights'): assert out.count(pin[key])>=2
    for f,h in pin['sources'].items():assert digest(Path('..')/f)==h
    for f,h in json.loads(re.search('Code sha256 (.*)',out).group(1)).items():assert digest(f)==h
    print('weights, preregistration, recorded code and original archives pinned')
    # Recount fresh 2x2 margins via regex split instead of the production parser,
    # then explicit enumeration of unlike opening pairs (arithmetic cross-check).
    images=set(re.search(r'images \(51\): (\S+)',out).group(1)); persons=set('我你妳君')
    fresh=out.split('NEW: ')[1]; receipts=json.loads(Path('generated.json').read_text())
    for arm in ('on','off'):
        path='fresh-'+arm+'.jsonl.gz'
        assert digest(path)==receipts['hashes'][arm]
        people=[];observed=expected=paired_a=paired_b=paired_w=0.
        starts=clauses=done=long=both=0
        with gzip.open(path,'rt',encoding='utf-8') as r:
            for i,line in enumerate(r):
                s=json.loads(line);assert len(s)==81 and s[0]=='~' and '＊' not in s
                exposure=[]
                for st in s[1:].replace(' ','').split('~'):
                    parts=[x for x in re.split('[。，？！\n]',st) if x]
                    starts+=bool(parts);clauses+=len(parts)
                for match in re.finditer(r'[^~]+[~]|[^~]+$',s[1:].replace(' ','')):
                    seq=re.findall(r'([^。，？！\n~]+)[。，？！\n~]',match[0])
                    done+=len(seq);long+=len(seq)>=4
                    if len(seq)>=2 and not persons.intersection(seq[0]):
                        exposure.append((seq[0][0] in images,bool(persons.intersection(seq[1]))))
                n=len(exposure)
                if n<2:continue
                ex=[int(q) for p,q in exposure if p];un=[int(q) for p,q in exposure if not p]
                observed+=sum(ex);expected+=len(ex)*(sum(ex)+sum(un))/n
                both+=int(bool(ex and un))
                for a in ex:
                    for b in un:
                        paired_w+=1/n;paired_a+=a/n;paired_b+=b/n
        assert i+1==12000
        block=fresh.split('NEW '+arm+' | ')[1].split('laterL1 ')[0]
        assert f'{starts} {clauses} {done} {long} ' in block
        assert f'mixed poems={both} ' in block
        checks={'L1':observed/expected,'L1_rr':paired_a/paired_b,'L1_exposed':paired_a/paired_w,'L1_other':paired_b/paired_w}
        for key,val in checks.items():assert f'\n{key} {val:.5f} ' in block,(key,val)
        print(arm,i+1,'poems: regex recount of starts, clauses, complete, long, mixed count + enumerated risk/lift PASS')
    assert digest('poem.txt') in out
    print('Mechanical checks PASS')

if __name__=='__main__':
    import contextlib
    with Path('verify.txt').open('w') as f, contextlib.redirect_stdout(f):test()
    print(Path('verify.txt').read_text(),end='')
