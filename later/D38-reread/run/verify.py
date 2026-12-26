"""Deterministic artifact checks; independent standard-library arithmetic on the exported table."""
import sys
sys.dont_write_bytecode=True
from collections import Counter,defaultdict
from pathlib import Path
from fractions import Fraction as F
from statistics import mean
import csv,re,hashlib,json

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def check(text):
    print('OK:',text)

def verify():
    out=Path('output.txt').read_text()
    assert 'VERDICT PARTIALLY 4/6' in out and 'deviations: none' in out
    for name in ('analyze.py','poem.txt','paired.tsv','confidence.json','key.json','PREREG.md','marks-locked.sha256'):
        assert sha(name) in out, name
    assert sha('paired.tsv')=='1edbc655c011e808ccd70bca159c39d647a28d05a5d2c1378cd4c7eafbfde02e'
    assert sha('marks-locked.sha256')=='f4b8a0349a1532ed922a3dd8b00b01481074bf0a0895208b0d6c539c68732e14'
    for l in Path('marks-locked.sha256').read_text().splitlines():
        h,p=l.split('  ');assert sha(p)==h
    assert sha(Path.home()/'Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    check('weights, key commitment, locked ratings, code and data hashes')
    with open('paired.tsv') as f: tab=list(csv.DictReader(f,delimiter='\t'))
    assert len(tab)==len(set(r['id'] for r in tab))==1139
    seen={}
    for p in Path().glob('*.marks'):
        for l in p.read_text().splitlines():
            start,*items=l.split()
            for j,mark in enumerate(items,int(start)):
                bid=p.name[0]+str(j); assert bid not in seen
                seen[bid]=mark[0]+('-' if mark[0]=='2' else mark[1])
    assert seen=={r['id']:r['astra']+r['fault'] for r in tab}
    for prefix in 'SP':
        lines=Path(prefix+'.txt').read_text().splitlines()
        assert lines==[r['id'][1:]+' '+r['text'] for r in tab if r['id'][0]==prefix]
    check('all blind rows and manually transcribed score tokens equal export')
    conf=json.loads(Path('confidence.json').read_text())['scores']
    for r in tab:
        if r['id'] in conf: assert float(r['conf'])==conf[r['id']]
    for q in [1,2,3,0]:
        group=[r for r in tab if (0 if r['plant']=='True' else int(r['sheet']))==q]
        n=len(group);a=[int(r['opus']) for r in group];b=[int(r['astra']) for r in group]
        d=sum(abs(x-y) for x,y in zip(a,b));d0=sum(abs(x-y) for x in a for y in b)
        k=1-F(d*n,d0);agree=sum(x==y for x,y in zip(a,b))
        assert f'linear kappa {float(k):+.3f}' in out
        dmin=sum(abs(sum(x<=j for x in a)-sum(x<=j for x in b)) for j in (0,1))
        ceiling=1-F(dmin*n,d0)
        assert f'maximum linear kappa {float(ceiling):.3f}; observed {float(k):.3f}' in out
        assert f'exact {agree}/{n}' in out
        check(f'sheet {q or "plant"}: exact {agree}/{n}, linear kappa {float(k):.3f}')
        if q==0:continue
        byarm=defaultdict(list)
        for r in group:
            for arm in r['setting'].split('+'):byarm[F(arm)].append(r)
        x=sorted(byarm); den=len(byarm[x[0]])
        for j,v in enumerate(x):
            assert v==F(j,4) and len({r['seed'] for r in byarm[v]})==den
        for who in ['opus','astra']:
            y=[F(sum(int(r[who]) for r in byarm[v]),den) for v in x]
            numer=sum((u-mean(x))*(v-mean(y)) for u,v in zip(x,y))
            slope=numer/sum((u-mean(x))**2 for u in x)
            top=[sum(r[who]=='2' for r in byarm[t]) for t in x]
            section=out.split('B sheet '+str(q)+' '+who+' n ',1)[1].split('\n\n',1)[0]
            assert 'good counts '+' / '.join(map(str,top))+' of '+str(den) in section
            assert f'OLS mean-mark change per unit {float(slope):+.3f}' in section
            check(f'{who}: {top} of {den}, slope {float(slope):+.3f}')
            if q!=3:
                losses=[]
                for why in 'rsh':
                    fault='orig_fault' if who=='opus' else 'fault'
                    flags=[sum(r[fault]==why for r in byarm[u]) for u in x]
                    by=[sum(2-int(r[who]) for r in byarm[u] if r[fault]==why) for u in x]
                    part=-sum((u-mean(x))*v for u,v in zip(x,by))/(den*sum((u-mean(x))**2 for u in x))
                    losses.append(part)
                    assert f'{who} {why} flags by arm {flags} points lost {by} slope {float(part):+.3f}' in out
                assert sum(losses)==slope
        if q>1:
            L=[];R=[]
            for arm in x:
                c=sorted(byarm[arm],key=lambda r:-float(r['conf']))
                L+=c[:den//3];R+=c[den//3:]
            for label,judges in [('opus',['opus']),('astra',['astra']),('both',['opus','astra'])]:
                vals=[f"{sum(all(r[j]=='2' for j in judges) for r in grp)}/{len(grp)}" for grp in [L,R]]
                assert any(l.startswith(label+' good | surest') and all(v in l for v in vals) for l in out.splitlines())
                check(f'confidence {label} {vals}')
    plans=json.loads(Path('followups.json').read_text())
    assert len(plans)<=2 and all(set(row)=={'title','goal'} and all(row.values()) for row in plans)
    for p in ['brief.md','index_line.txt']:
        s=Path(p).read_text()
        if p=='brief.md':
            assert s.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
            assert re.findall(r'^## .*',s,re.M)==['## Verified','## What it means','## Open questions']
        else: assert len(s.splitlines())==1
        nums=re.findall(r'[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/\d+)?%?',s)
        missing=sorted(set(t for t in nums if t not in out))
        print(p,len(nums),'numeric tokens; missing',missing)
        assert not missing
        for t in re.findall(r'[\u4e00-\u9fff][\u4e00-\u9fff。，！？⏎]+',s):assert t in out,t
    check('all numbers literal substrings of output.txt, quotes verbatim, format valid')
    print('ALL PASS')

if __name__=='__main__':
    from contextlib import redirect_stdout
    with open('verify.txt','w') as f,redirect_stdout(f):verify()
    print(Path('verify.txt').read_text(),end='')
