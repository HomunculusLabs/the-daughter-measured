"""D34-reread, post-lock analysis. From this directory run with dpy analyze.py.
Do not reroll blind.py make: book.txt, key.json, read*.txt, guesses.txt and *.lock
are the fixed human-interface data of this read. Not a new generation experiment.
"""
import sys
sys.dont_write_bytecode = True
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
import csv
import json
import math
import re
from pathlib import Path
import torch
from blind import (HERE, SRC, W, WSHA, check_book, filehash, guess_lock, originals,
                   source_hashes, now)

torch.set_num_threads(1)
sys.path.insert(0,str(HERE.parent.parent / 'tools'))
import common

OLD,NEW='Opus','Astra'
ARMS=('ON','CUT')
R=10000

def load_records():
    # No read of assignment or source before both locks check out.
    grades,guess=guess_lock(check=True)
    commit=check_book()
    assert filehash('guesses.lock')=='e0328d61c38772096ecac527904f3388ebc3a89f0b2eb115c99bb8f0d994d566'
    assert filehash('key.json')==commit['key_sha256']
    assert commit['inputs']==source_hashes() and commit['weights']==WSHA
    for f in ['make.lock','grades.lock','guesses.lock']:
        print('COMMIT',f,filehash(f),json.loads(Path(f).read_text())['time'])
    for f in ['PREREG.md','blind.py','book.txt','key.json','guesses.txt','cues.py','analyze.py']:
        print('SHA256',f,filehash(f))
    for f,h in commit['inputs'].items(): print('SOURCE',SRC.name,f,h)
    key=json.loads(Path('key.json').read_text()); book=Path('book.txt').read_text().splitlines()
    assert len(key)==180 and len(book)==360
    out=(SRC/'output.txt').read_text()
    assert 'weights sha256 at the end: '+WSHA+', unchanged' in out and 'weights sha256 after the follow-up: unchanged' in out
    assert '1. weights sha256 '+WSHA in out and 'P3 passes (reads well, CUT minus ON, stays above -0.15: True; preference not wholly below 0.5: True): True' in out
    assert '4. anchors' in out and '(D16: 3425 17.8 33.5)' in out and '(D22: 0.508 959 0.217 9668)' in out
    for a in ARMS:
        assert f'writer, {a}: 40 of 40 poems identical to stock generate()' in out
        assert f'3000 {a} poems: max abs log-prob difference 1.776e-15 (limit 1e-6)' in out
    print('SOURCE gate lines present (writer, forward, anchors, P3, both weight checks); not rerun.')
    sources={}; seen=set()
    for k,n,shuf in [(1,120,340034),(2,60,340035)]:
        rows=originals(k)
        def fetch(stem):
            data=[line.split() for line in (SRC/f'{stem}{k}.txt').read_text().splitlines() if line.strip()]
            assert sorted(int(x[0]) for x in data)==list(range(1,n+1))
            return {int(line[0]):line[1:] for line in data}
        scores,oldguess=fetch('ratings'),fetch('guess')
        # Original side assignment reconstructed independently of old output text.
        rng=torch.Generator().manual_seed(shuf)
        perm=torch.randperm(n,generator=rng).tolist()
        flips=torch.randint(0,2,(n,),generator=rng).tolist()
        order=sorted(x['seed'] for x in rows.values())
        for j,row in rows.items():
            assert row['seed']==order[perm[j-1]] and row['arms'][0]==ARMS[flips[j-1]]
            tag2arm=dict(zip(row['tags'],row['arms']))
            tag,x,y,why=scores[j]; guessarm=tag2arm[oldguess[j][0]]
            assert row['oldmarks']==dict(zip(row['arms'],[int(x),int(y)]))
            assert row['oldpref']==tag2arm.get(tag,'tie') and why==row['why'] and row['right']==(guessarm=='CUT')
            row['oldguess']=guessarm
            sources[k,j]=row
    rec=[]
    for i,r in enumerate(key,1):
        k,j=r['sheet'],r['number']; source=sources[k,j]; g=grades[i]
        assert r['id']==i and k==(1 if i<=120 else 2) and (k,j) not in seen
        seen.add((k,j)); assert r['seed']==source['seed'] and {r['A'],r['B']}==set(ARMS)
        for d,s in enumerate('AB'):
            assert book[(i-1)*2+d]==(f'{i:03d} A ' if s=='A' else '    B ')+source['text'][r[s]]
        old=dict(source['oldmarks'],choice=source['oldpref'],guess=source['oldguess'],first=source['arms'][0],reason=source['why'])
        new=dict({r[s]:g[s] for s in 'AB'},choice=r.get(g['choice'],'tie'),guess=r[guess[i]],first=r['A'],reason=g['why'])
        for d in [old,new]:
            assert (d['choice']=='tie' and d['CUT']==d['ON']) or (d['choice'] in ARMS and d[d['choice']]==max(d[a] for a in ARMS))
        rec.append(dict(id=i,sheet=k,number=j,seed=r['seed'],text=source['text'],note=g['note'],Opus=old,Astra=new))
    assert seen==set(sources) and len(set(r['seed'] for r in rec))==len(rec)
    print(f'JOIN PASS: {len(rec)} unique seeds, {2*len(rec)}/{2*len(rec)} exact displayed texts; all original orders, tags, marks, reasons, choices, guesses match. Fresh grades = {len(grades)*2}, preferences = {len(grades)}, forced guesses = {len(guess)}.')
    print('Samples: sheet 1 masked 120 pairs (240 poems) of 221 tried; sheet 2 layout 60 pairs (120 poems) of 97 tried. Divergence by character 40. D34 setting ~, 80 characters, T=0.85, pointer on.')
    assert '221 tried' in out and '97 tried' in out
    return rec,out

def wil(k,n):
    if not n: return (math.nan,math.nan)
    z=1.959964; p=k/n; den=1+z*z/n
    center=(p+z*z/(2*n))/den
    h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return center-h,center+h

def rate(k,n):
    if not n: return 'n/a (0/0)'
    l,h=wil(k,n)
    return f'{k}/{n} = {k/n:.3f} [{l:.3f}, {h:.3f}]'

def tensor(v): return torch.as_tensor(v,dtype=torch.float64)

def interval(x):
    assert len(x)==R and torch.isfinite(x).all()
    y=x.sort().values
    return y[250].item(), y[9749].item()

def boot(v,ix):
    t=tensor(v)
    return (t.mean().item(),*interval(t[ix].mean(1)))

def diff(v): return f'{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]'

def pp(v): return f'{100*v[0]:+.1f} pp [{100*v[1]:+.1f}, {100*v[2]:+.1f}]'

def paired_changes(rows,who,f):
    return [int(f(r[who]['CUT']))-int(f(r[who]['ON'])) for r in rows]

def split(sub,who):
    ok=[r[who] for r in sub if r[who]['choice'] in ARMS]
    return f"CUT chosen {sum(s['choice']=='CUT' for s in ok)}/{len(ok)}, good ON {sum(r[who]['ON']==2 for r in sub)}/{len(sub)}, CUT {sum(r[who]['CUT']==2 for r in sub)}/{len(sub)}"

def reader(rows,who,ix,source):
    n=len(rows); q=[r[who] for r in rows]; k=rows[0]['sheet']
    print('\n'+who)
    marks={a:Counter(r[a] for r in q) for a in ARMS}
    for a in ARMS:
        c=marks[a]
        print(f'{a}: marks 0/1/2 = {c[0]}/{c[1]}/{c[2]}, reads well {rate(c[2],n)}, mean {sum(r[a] for r in q)/n:.3f}')
    d=paired_changes(rows,who,lambda x:x==2); b=boot(d,ix)
    print(f'CUT minus ON reads well: {diff(b)} = {pp(b)}; gained {d.count(1)}, lost {d.count(-1)}, same {d.count(0)}')
    print('CUT minus ON broken:',diff(boot(paired_changes(rows,who,lambda x:x==0),ix)),'; mean mark:',diff(boot(paired_changes(rows,who,int),ix)))
    decisions=[r for r in q if r['choice'] in ARMS]; m=len(decisions)
    cw=sum(x['choice']=='CUT' for x in decisions); right=sum(x['guess']=='CUT' for x in q)
    print(f'Preferred CUT {cw}, ON {m-cw}, ties {n-m}, CUT win {rate(cw,m)}')
    print(f'Correct CUT guesses {rate(right,n)}; same as preferred {sum(x["choice"]==x["guess"] for x in decisions)}/{m}')
    for good in (True,False):
        sub=[x for x in decisions if (x['guess']=='CUT')==good]
        print(f'  guess {"correct" if good else "wrong"}, CUT wins {rate(sum(x["choice"]=="CUT" for x in sub),len(sub))}')
    print('First shown preferred',rate(sum(x['choice']==x['first'] for x in decisions),m),'CUT shown first',sum(x['first']=='CUT' for x in q))
    print('Reasons s/r/h',*[sum(x['reason']==z for x in decisions) for z in 'srh'])
    order=sorted(rows,key=lambda r:r['id' if who==NEW else 'number'])
    for name,sub in [('first',order[:n//2]),('last',order[n//2:])]: print('Reading order',name,'half:',split(sub,who))
    l,h=wil(right,n); flag=l>0.5 or h<0.5
    p3a=b[1]>-0.15; p3b=m>0 and wil(cw,m)[1]>=0.5
    print('Identification flagged:',flag,'; 5 pp loss excluded:',b[1]>-0.05)
    if k==1: print(f'P3 good (> -0.15) {p3a}, preference upper (>= 0.5) {p3b}, P3 pass {p3a and p3b}')
    if who==OLD:
        subset=source.split(f'sheet {k}, ',1)[1].split('main reason when ON won:',1)[0]
        def orig_share(x,n):
            lo,hi=wil(x,n);return f'{x/n:.3f} ({x} of {n}) [{lo:.3f}, {hi:.3f}]'
        for a in ARMS:
            c=marks[a]
            assert f'{a:3s}  reads well (2) {orig_share(c[2],n)}, almost (1) {c[1]}, broken (0) {c[0]}' in subset
        assert f'preferred: CUT {cw}, ON {m-cw}, cannot choose {n-m}; CUT\'s share of the decided pairs {orig_share(cw,m)}' in subset
        assert f'CUT minus ON, reads well: {diff(b)}' in subset and f'CUT poem picked out: {orig_share(right,n)}' in subset
        if k==1: assert p3a and p3b and not flag
        print('ANCHOR PASS: original arm totals, marks, preference and guess intervals, paired contrast interval and (if primary) P3 reproduced from rows.')
    return dict(p3=p3a and p3b,blind=flag,against=b[2]<=-0.15 or (m and wil(cw,m)[1]<0.5),d=d,b=b)

def cross(x,y,levels):
    return [[sum(a==i and b==j for a,b in zip(x,y)) for j in levels] for i in levels]

def kappa(mat):
    n=sum(map(sum,mat)); agree=sum(row[j] for j,row in enumerate(mat))
    e=sum(sum(a)*sum(b) for a,b in zip(mat,zip(*mat)))/(n*n)
    return agree,n,e,(agree/n-e)/(1-e) if e!=1 else math.nan

def binary_boot(x,y,ix):
    a,b=[tensor(v).reshape(-1,2) for v in (x,y)]
    u,v=[z.mean(1)[ix].mean(1) for z in (a,b)]; e=u*v+(1-u)*(1-v)
    raw=(a==b).double().mean(1)[ix].mean(1)
    return interval((raw-e)/(1-e))

def fixed_margin(mat):
    n=sum(map(sum,mat)); old=sum(mat[1]); new=sum(x[1] for x in mat); both=mat[1][1]
    # With margins fixed, more matches iff more joint CUT votes.
    return sum(math.comb(old,i)*math.comb(n-old,new-i) for i in range(both,min(old,new)+1))/math.comb(n,new)

def agree(rows,ix,stats):
    print('\nInter-reader comparison; rows old, columns fresh. Chance = product of marginals summed on diagonal.')
    c=[r for r in rows if all(r[w]['choice'] in ARMS for w in (OLD,NEW))]
    def same(r): return r[OLD]['choice']==r[NEW]['choice']
    matrix=cross(*[[r[w]['choice'] for r in c] for w in (OLD,NEW)],ARMS)
    ok,m,p0,k=kappa(matrix); p=fixed_margin(matrix)
    print('Preference table ON/CUT',matrix)
    print(f'Preference agreement {rate(ok,m)}; discordant {m-ok}/{m}; chance {p0:.3f}; kappa {k:.3f}; exact one-sided p={p:.6g} ({p:.12f})')
    test_choice=ok/m>=0.65 and p<0.05
    print('Preference gate >= 0.65 and p < 0.05:',test_choice)
    for what,f in [('old marks differ',lambda r:r[OLD]['CUT']!=r[OLD]['ON']),('old marks equal',lambda r:r[OLD]['CUT']==r[OLD]['ON']),('old called loser looping',lambda r:r[OLD]['reason']=='r'),('old reason not looping',lambda r:r[OLD]['reason']!='r'),('new called loser looping',lambda r:r[NEW]['reason']=='r'),('new reason not looping',lambda r:r[NEW]['reason']!='r'),('both saw same side first',lambda r:r[OLD]['first']==r[NEW]['first']),('reversed sides',lambda r:r[OLD]['first']!=r[NEW]['first'])]:
        sub=[r for r in c if f(r)]
        print(f'  {what}: {rate(sum(same(r) for r in sub),len(sub))}')
    x,y=[[r[w][a] for r in rows for a in ARMS] for w in (OLD,NEW)]
    mat=cross(x,y,range(3)); hits,t,chance,kap=kappa(mat)
    print('Marks table 0/1/2',mat)
    print(f'Exact marks {hits}/{t} = {hits/t:.3f}; chance {chance:.3f}; unweighted kappa {kap:.3f}')
    for i in range(3): print(f'  Old mark {i}: retained {mat[i][i]}/{sum(mat[i])}; old count {sum(mat[i])}; new count {sum(row[i] for row in mat)}')
    xb,yb=[[v==2 for v in scores] for scores in [x,y]]
    bm=cross(xb,yb,[False,True]); both,t,chance,kb=kappa(bm); lo,hi=binary_boot(xb,yb,ix)
    print('Good table no/yes',bm)
    print(f'Good agreement {both}/{t} = {both/t:.3f}; chance {chance:.3f}; binary kappa {kb:.3f} [{lo:.3f}, {hi:.3f}]')
    print(f'Good Opus {sum(xb)}/{t}, Astra {sum(yb)}/{t}; both good {bm[1][1]}/{t}; only Opus {bm[1][0]}, only Astra {bm[0][1]}, neither {bm[0][0]}; both/union {bm[1][1]}/{t-bm[0][0]}')
    test_good=kb>=0.30 and lo>0
    print('Binary kappa gate >= 0.30 and lower > 0:',test_good)
    shift=boot([new-old for new,old in zip(stats[NEW]['d'],stats[OLD]['d'])],ix)
    print('Reader shift [Astra minus Opus] of CUT-ON good contrast:',diff(shift),'=',pp(shift))
    level=boot([(int(yb[j])+int(yb[j+1])-int(xb[j])-int(xb[j+1]))/2 for j in range(0,t,2)],ix)
    print('Reader level shift in all good ratings:',diff(level),'=',pp(level))
    if m==len(rows):
        print('Reader shift of CUT win share:',diff(boot([int(r[NEW]['choice']=='CUT')-int(r[OLD]['choice']=='CUT') for r in rows],ix)))
    print('Guesses: both right, only old, only new, neither',*[sum((r[OLD]['guess']=='CUT',r[NEW]['guess']=='CUT')==target for r in rows) for target in [(True,True),(True,False),(False,True),(False,False)]])
    if rows[0]['sheet']==1:
        for flag in [True,False]:
            candidates=[r for r in c if same(r)==flag]
            if not candidates: continue
            r=min(candidates,key=lambda a:a['id'])
            print(f"First {'agreement' if flag else 'disagreement'}: new #{r['id']:03}, original #{r['number']}, seed {r['seed']}")
            for a in ARMS: print(a,r['text'][a],f"Opus {r[OLD][a]}, Astra {r[NEW][a]}")
            print(f"Opus chose {r[OLD]['choice']} ({r[OLD]['reason']}), Astra chose {r[NEW]['choice']} ({r[NEW]['reason']}): {r['note']}")
    return test_choice,test_good

def mask_audit(records):
    print('\nEXPLORATORY ONLY: masked sheet 1; post-unblinding, not used as a correction.')
    a=[r for r in records if r['sheet']==1]
    gap=lambda r:len(r['text']['ON'])-len(r['text']['CUT'])
    nt=[r for r in a if gap(r)!=0]
    correct=sum(gap(r)>0 for r in nt)
    print('Call the shorter display CUT (including /):',rate(correct,len(nt)),'ties skipped',len(a)-len(nt),'half-credit accuracy',f'{(correct+0.5*(len(a)-len(nt)))/len(a):.3f}')
    for who in (OLD,NEW):
        for label in ('guess','choice'):
            same=sum((r[who][label]=='CUT')==(gap(r)>0) for r in nt if r[who][label]!='tie')
            print(who,label,'matches shorter text:',rate(same,sum(r[who][label]!='tie' for r in nt)))
    print('Reader CUT guesses agree:',rate(sum(r[OLD]['guess']==r[NEW]['guess'] for r in a),len(a)))
    for num,kind in [(2,'both right'),(1,'guesses differ'),(0,'both wrong')]:
        group=[r for r in a if sum(r[w]['guess']=='CUT' for w in (OLD,NEW))==num and all(r[w]['choice'] in ARMS for w in (OLD,NEW))]
        print(kind,'same preference',rate(sum(r[OLD]['choice']==r[NEW]['choice'] for r in group),len(group)))
    print('END EXPLORATORY')

def save_table(records):
    fields=['id','sheet','number','seed']
    attrs=['ON','CUT','choice','reason','guess','first']
    with open('comparison.tsv','w',encoding='utf8',newline='') as f:
        writer=csv.writer(f,delimiter='\t',lineterminator='\n')
        writer.writerow(fields+[f'{w}_{a}' for w in (OLD,NEW) for a in attrs]+['note'])
        for r in records: writer.writerow([r[v] for v in fields]+[r[w][a] for w in (OLD,NEW) for a in attrs]+[r['note']])
    print('comparison.tsv',len(records),'pairs sha256',filehash('comparison.tsv'))

def run():
    print('D34-reread — L0H0 opening-~ link | P3 | D24 rubric | Daughter EIM-1 | runner-astra')
    print('Run',HERE.name,'original',SRC.name,'analysis',now())
    print('Weights sha256 start',filehash(W)); assert filehash(W)==WSHA
    records,out=load_records()
    print('CPU threads',torch.get_num_threads(),'; bootstrap 10000 resamples in original order with torch seed 0, 95% interval; Wilson z=1.959964')
    for k in (1,2):
        print('\nSHEET',k,'primary | layout masked' if k==1 else 'secondary | visible layout, descriptive, no verdict weight')
        rows=sorted([r for r in records if r['sheet']==k],key=lambda r:r['number'])
        n=len(rows); ix=torch.randint(n,(R,n),generator=torch.Generator().manual_seed(0))
        stats={w:reader(rows,w,ix,out) for w in (OLD,NEW)}
        c,g=agree(rows,ix,stats)
        if k==1:
            fresh=stats[NEW]; blind=fresh['blind']; passes=fresh['p3']
            verdict=('REPLICATED' if passes and not blind and c and g else 'REFUTED' if (not blind and fresh['against']) else 'PARTIAL' if passes or blind else 'INCONCLUSIVE')
            result=f'P3={passes}; blind flag={blind}; choice gate={c}; good gate={g}. VERDICT {verdict}'
        else:
            dt=[r['text']['CUT'].count('~')-r['text']['ON'].count('~') for r in rows]
            print('Visible-layout cue audit (descriptive): more ~ in CUT, ON, ties',sum(v>0 for v in dt),sum(v<0 for v in dt),dt.count(0))
    save_table(records)
    print('\nPRIMARY',result)
    mask_audit(records)
    print('Deviations: none to rules. Pre-lock correction to cue text #112 only, see NOTES.md. No claim of equivalence or human-reader inference.')
    model=common.load(threads=1)
    poem=common.poem(model,seed=20261225)
    assert poem.startswith('~') and len(poem)==81
    data=poem+'\n'
    if Path('poem.txt').exists(): assert Path('poem.txt').read_text()==data
    else: Path('poem.txt').write_text(data)
    assert filehash(W)==WSHA and check_book()['inputs']==source_hashes()
    print('Weights sha256 end',filehash(W),'unchanged; source unchanged; PASS')
    print('Ritual only: stock seed 20261225, not in sample; poem.txt sha256',filehash('poem.txt'))
    print(poem)

if __name__=='__main__':
    buf=StringIO()
    with redirect_stdout(buf): run()
    Path('output.txt').write_text(buf.getvalue())
    print(buf.getvalue(),end='')
