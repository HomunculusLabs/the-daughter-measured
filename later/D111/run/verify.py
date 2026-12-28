"""Mechanical consistency checks for recording/filing. No model calls or reader judgments.
Run after analyze.py. Optional --report also checks all numbers in brief and index.
"""
from pathlib import Path
import hashlib, json, csv, collections, math, re, sys, statistics
P=Path
assert P.cwd()==P(__file__).resolve().parent
out=P('output.txt').read_text()

def h(p):return hashlib.sha256(P(p).read_bytes()).hexdigest()
def mask(t):
    return re.sub(r'([。，？！])/',r'\1','/'.join(re.split('[ ~\n]+',t.strip(' ~\n'))))
for lock in ['generation','g.book','grades','i.book','guesses']:
    f=lock+'.lock'; assert h(f) in out
    for p,x in json.loads(P(f).read_bytes())['hash'].items(): assert h(p)==x,(f,p)
assert h('analyze.py') in out and h('joined.tsv') in out
print('PASS lock hashes, joined ledger and analysis hashes')
records=list(csv.DictReader(open('joined.tsv'),delimiter='\t'))
items={}; rows={}; i=0
for line in P('candidates.jsonl').read_text().splitlines():
    s,keep,*texts=json.loads(line); assert s==111270001+i; i+=1
    raw=[mask(text[:81]) for text in texts]; vis=[mask(text)[:73] for text in texts]
    assert (raw[0][:40]!=raw[1][:40])==keep
    if keep:
        items[s,'R']=raw; items[s,'V']=vis
assert keep and len(items)==384 and len(records)==384
for x in records:
    s,f=int(x['seed']),x['fmt']; k=x['sheet']; num=int(x['num']); pair=items[s,f]
    assert pair[0]==x['ontext'] and pair[1]==x['cuttext'] and pair[0]!=pair[1]
    assert (s,f) not in rows
    p=(num-1)//24+1; j=(num-1)%24
    page=P('g'+k)/f'page{p}.txt'; idpage=P('i'+k)/page.name
    assert page.read_bytes()==idpage.read_bytes()
    q,A,B=page.read_text().strip().split('\n\n')[j].splitlines(); assert int(q)==num
    left=A.split()[1]; right=B.split()[1]; assert sorted([left,right])==sorted(pair)
    idx=['A','B'][[left,right].index(pair[1])]; assert x['cut_side']==idx
    gid,m1,m2,pref,why,cue=(P('g'+k)/f'answer{p}.txt').read_text().splitlines()[j].split()
    iid,guess,basis=(P('i'+k)/f'answer{p}.txt').read_text().splitlines()[j].split()
    assert int(gid)==num==int(iid)
    assert [pref,why,cue,guess,basis]==[x[z] for z in ['preference','reason','cue','guess','basis']]
    by_text={left:m1,right:m2}
    assert by_text[pair[1]]==x['cut'] and by_text[pair[0]]==x['on']
    win=.5 if pref=='=' else int(pref==idx); correct=int(guess==idx)
    assert win==float(x['win']) and correct==int(x['correct'])
    rows[s,f]=(win,correct,int(x['on']=='2'),int(x['cut']=='2'),k)
assert set(items)==set(rows)
print('PASS anonymous pages and all judgments rejoined by rendered text and ledger, without opening key:',len(rows))
seeds=sorted({s for s,f in rows})
for k in 'abcd':
    u=[s for s,f in rows if rows[s,f][-1]==k]; assert len(u)==len(set(u))==96
for s in seeds: assert rows[s,'V'][-1]!=rows[s,'R'][-1]
print('PASS session separation, no repeated seed per folder')
for f in 'RV':
    q=out.split('\n'+f+': D34 P3')[1].split('\n\n')[0]
    wins,ids,on,cut,k=zip(*(rows[s,f] for s in seeds))
    decisions=len(wins)-wins.count(.5); prefs=wins.count(1)
    assert f'preference CUT {prefs}/{decisions}' in q and f'forced identification CUT correct {sum(ids)}/{len(ids)}' in q
    assert f'top {sum(cut)}/{len(cut)}' in q and f'top {sum(on)}/{len(on)}' in q
    top=100*(sum(cut)-sum(on))/len(cut)
    assert f'top-mark change CUT minus ON {top:+.2f}' in q
    print('PASS',f,'counts, top-mark difference')
for i,label in enumerate(['win','correct']):
    a=[rows[s,'V'][i]-rows[s,'R'][i] for s in seeds if .5 not in [rows[s,z][i] for z in 'RV']]
    b=a.count(1); c=a.count(-1); d=b+c
    p=min(1,sum(math.comb(d,k) for k in range(d+1) if abs(d-2*k)>=abs(b-c))/2**d)
    qa=next(line for line in out.splitlines() if line.startswith(label+' n '))
    assert f'R only {c} V only {b}' in qa and f'p={p:.6f}' in qa and f'change {100*statistics.mean(a):+.2f} pp' in qa
    print('PASS',label,'switches, effect, two-sided exact p')
if '--report' in sys.argv:
    for f in ['brief.md','index_line.txt']:
        data=P(f).read_text()
        if f=='brief.md':
            assert data.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
            for sect in ['## Verified','## What it means','## Open questions']: assert sect in data
        else: assert len(data.splitlines())==1
        nums=re.findall(r'[+-]?\d+(?:\.\d+)?(?:/\d+)?%?',data)
        missing=[x for x in nums if x not in out]
        print(f,'numeric tokens',len(nums),'missing',missing); assert not missing
    print('PASS structure and numeric literal receipts')
