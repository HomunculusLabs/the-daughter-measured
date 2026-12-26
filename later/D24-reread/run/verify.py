"""Run with dpy after unblinding. Evidence checks only, not a substitute for external review.
Uses the ORIGINAL unblinded report as an independent map from visible texts to arms.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import csv, hashlib, json, re, io, contextlib, math
from collections import Counter
from fractions import Fraction
from itertools import chain

assert __debug__
read=lambda f:Path(f).read_text(encoding='utf8')
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
mt=lambda f:Path(f).stat().st_mtime_ns

def run():
    out=read('output.txt')
    bf=read('brief.md'); idx=read('index_line.txt')
    assert bf.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
    assert re.findall('^## (.*)$',bf,re.M)==['Verified','What it means','Open questions']
    assert len(idx.splitlines())==1 and 'REPLICATED' in idx
    assert 0<len(json.loads(read('followups.json')))<=2
    for f in ['brief.md','index_line.txt']:
        nums=re.findall(r'\d+(?:\.\d+)?(?:e[+-]?\d+)?(?:/\d+)*%?',read(f)); missing=[z for z in nums if z not in out]
        assert not missing,(f,missing)
        print(f,'numeric tokens',len(nums),'all greppable PASS')
    assert read('ledger.tsv') in out
    for f in ['PREREG.md','analyze.py','readout.py','key.json','prepared.json','seal-s.json','seal-p.json','singles.txt','pairs.txt','poem.txt']:
        assert sha(f) in out, f
    print('hashes PASS | brief',sha('brief.md'),'output',sha('output.txt'))
    b=range(1,13)
    assert mt('PREREG.md') < mt('key.json') <= mt('prepared.json') < mt('s01.txt')
    for i in b:
        assert mt(f's{i:02d}.txt')<mt('seal-s.json')<mt(f'p{i:02d}.txt')<mt(f'g{i:02d}.txt')<mt('seal-p.json')<mt('output.txt')
        if i<12: assert mt(f'g{i:02d}.txt')<mt(f'p{i+1:02d}.txt')
    print('local mtimes: prereg, key creation, masked material, grades, first seal, all blocks preference before guess, second seal, output PASS')
    print('key committed hash',sha('key.json'))
    source=Path('../20261224-wave3-D24/output.txt')
    print('original output sha256',sha(source))
    first=read(source).split('SHEET 1 UNBLINDED',1)[1].split("the brief's example",1)[0].split('\n')
    stored={}
    for i,line in enumerate(first):
        if not line.startswith('#'): continue
        m=re.fullmatch(r'#(\d+) (matched|heat) seed (\d+)  preferred: (\w+)  reason: ([shr])  guess: (right|wrong)',line)
        assert m,line
        oid,group,seed,winner,why,guess=m.groups(); arms={}; grades={}
        for row in first[i+1:i+3]:
            a,mark,text=row.split(maxsplit=2); arms[text]=a; grades[a]=mark
        assert len(arms)==2
        assert seed not in stored
        stored[seed]=(oid,group,winner,why,str(int(guess=='right')),arms,grades)
    assert len(stored)==180
    entries=list(csv.DictReader(io.StringIO(read('ledger.tsv')),delimiter='\t'))
    assert len(entries)==len(stored)==len({e['seed'] for e in entries})
    single={n:grade for j in b for n,grade,_ in [r.split() for r in read(f's{j:02}.txt').splitlines()]}
    pref=[r.split() for j in b for r in read(f'p{j:02}.txt').splitlines()]
    guesses=''.join(''.join(read(f'g{j:02}.txt').split()) for j in b)
    solo={int(n):t for n,t in (r.split(' ',1) for r in read('singles.txt').splitlines())}
    pairs=read('pairs.txt').splitlines()
    board={'matched':[],'heat':[]}
    for i,(e,p,g) in enumerate(zip(entries,pref,guesses,strict=True)):
        oid,group,win,why,guess,arms,grades=stored[e['seed']]
        other='ON' if group=='matched' else 'HOT'
        assert [oid,win,why,guess,other]==[e[x] for x in ['orig','oc','oreason','oguess','other']]
        assert p==[e[x] for x in ['id','pick','reason','strength','cue']]
        sides={}; new={}; rep={}
        for direction,row in zip('AB',pairs[2*i:2*i+2],strict=True):
            n,a,t=row.split(' ',2); assert n==e['id'] and direction==a
            sid=int(e['sid'+a]); assert t==solo[sid]
            sides[a]=arm=arms[t]
            new[arm]=single[f'{sid:03}']
            closed=re.sub('[~。，？！⏎\\s]','|',t).split('|')[:-1]
            rep[arm]='1' if any(len(z)>1 and closed.count(z)>1 for z in set(closed)) else '0'
        assert sides['A']==e['armA'] and sides[p[1]]==e['nc']
        assert str(int(sides[g]=='OFF'))==e['nguess']
        for name,d in [('ngrade',new),('ograde',grades),('repeat',rep)]:
            assert e[name]==d['OFF']+d[other]
        board[group].append((win,sides[p[1]],sides[g],new,grades,p[2]))
    print('Text lookup vs original unblinded archive (without key or torch RNG): all texts, arms, seeds, choices, grades, reasons, condition guesses, repeat flags PASS')
    for group,rr in board.items():
        cells=Counter((w=='OFF',z=='OFF') for w,z,*_ in rr)
        a,b1,c,d=[cells[i,j] for i in (True,False) for j in (True,False)]
        assert f'[[{a}, {b1}], [{c}, {d}]]' in out
        n=len(rr); observed=Fraction(a+d,n); expected=Fraction((a+b1)*(a+c)+(b1+d)*(c+d),n*n)
        kappa=(observed-expected)/(1-expected)
        assert f'kappa {float(kappa):.4f}' in out
        # Reverse the hypergeometric construction: fix new votes and draw original votes.
        ph=sum(Fraction(math.comb(a+c,k)*math.comb(b1+d,a+b1-k),math.comb(n,a+b1)) for k in range(a,a+b1+1))
        assert f'p={float(ph):.6g}' in out
        # Independent recurrence for exact two-sided binomial p under a fair coin.
        def binpv(k,n):
            t=Fraction(1,2**n); S=t
            for i in range(1,min(k,n-k)+1):
                t=t*(n+1-i)/i; S+=t
            return min(1.,float(2*S))
        for col in [0,1,2]:
            k=sum(r[col]=='OFF' for r in rr)
            assert f'p={binpv(k,n):.6g}' in out and f'{k}/{n}' in out
        assert f'McNemar p={binpv(c,b1+c):.6g}' in out
        if group=='matched':
            assert (a,b1,c,d)==(61,14,15,30)
            assert sum(r[2]=='OFF' for r in rr)==113
            assert [sum(r[j][arm]=='2' for r in rr) for j in (3,4) for arm in ('OFF','ON')]==[6,6,59,40]
            assert [sum(r[3][arm]=='0' for r in rr) for arm in ('OFF','ON')]==[23,45]
            for reason,x,y in [('s',51,62),('r',12,12),('h',13,46)]:
                assert sum(r[-1]==reason for r in rr)==y and sum(r[-1]==reason and r[1]=='OFF' for r in rr)==x
            assert sum(r[3][r[1]]=='2' for r in rr)==11
            for seed,quote,arm in [('240016','一天，一聲。萬月，一弦','ON'),('240053','唱我呀，唱我呀，唱我呀','OFF')]:
                old=stored[seed]; e=next(q for q in entries if q['seed']==seed)
                assert old[2]==e['nc']==arm and any(quote in t and ab=='ON' for t,ab in old[5].items()) and quote in out
        print(group,'agreements',a+d,'of',n,'kappa',float(kappa),'overlap p',float(ph),'PASS')
    # Full replay calls load(threads=1) only for the separate ritual.
    import analyze
    result=io.StringIO()
    with contextlib.redirect_stdout(result): analyze.unblind()
    assert result.getvalue()==out
    print('Full byte-identical report replay, including ritual and unchanged weights: PASS')
    print('ALL CHECKS PASS')

if __name__=='__main__':
    log=io.StringIO()
    with contextlib.redirect_stdout(log): run()
    print(log.getvalue(),end='')
    Path('verify.txt').write_text(log.getvalue(),encoding='utf8')
