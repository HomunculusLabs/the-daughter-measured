"""Independent corpus pass for D26-repl: count strings, inspect every eligible character,
review the discretion of each rule, and reconstruct the paired poem bootstrap."""
import sys
sys.dont_write_bytecode=True
import json,gzip,csv,math,statistics,traceback
from pathlib import Path
from collections import Counter,defaultdict
import torch as th
th.set_num_threads(1); th.set_num_interop_threads(1)
here=Path.cwd(); assert Path(__file__).resolve().parent==here
R=here.parent/'20261225-burn-D26-repl'
file=open('census.txt','w',encoding='utf8',buffering=1)
def say(*a): print(*a,flush=True); print(*a,file=file)
def readtab(name):
    with (R/name).open(encoding='utf8') as f: return list(csv.DictReader(f,delimiter='\t'))
def glyph(x):return {'\n':'⏎',' ':'␣'}.get(x,x)
people=set('你妳我他她吾汝君自人誰兒女童姊姐娘妹')
pron=set('我你妳'); body=set('頭心手身眼髮'); hard=body-{'心'}
close=set('~。，？！\n 了嗎呢啊呀嘛吧啦麼')

def labels(a,b,d):
    if a in hard:return 1
    if b in people or b=='愛' or (b in '了著過' and d in people):return 0
    if a=='心' or (b in close and a not in people):return 1
    return 2

def diverg(seq,ref,step):
    # Count JSD using an overlap-only expression: disjoint bins cost one bit,
    # reduced by the entropy of the source conditional on the shared glyph.
    out=[]
    for i in range(0,min(step*40,len(seq)-step+1),step):
        cnt=Counter(seq[i:i+step]); terms=[]
        for g in cnt.keys()&ref.keys():
            p,q=cnt[g]/step,ref[g]
            terms.append(p*math.log2(1+q/p)+q*math.log2(1+p/q))
        out.append(1-.5*math.fsum(terms))
    return statistics.fmean(out)

def ranks(poems,arm,first):
    k=100 if first else 200
    name=arm+('-first' if first else '')
    before=defaultdict(list); after=defaultdict(list); counts=defaultdict(lambda:[0,0,0])
    poemcounts=Counter(); hard_immediate=Counter(); triad=Counter()
    for w in poems:
        seen=set(); line=w+'\0\0'
        for j in range(1,len(w)):
            c=line[j]
            if c not in seen:poemcounts[c]+=1; seen.add(c)
            elif first:continue
            a=line[j-1];before[c].append(a)
            if j==len(w)-1:continue
            b=line[j+1]; after[c].append(b)
            cl=labels(a,b,line[j+2]); counts[c][cl]+=1
            if b in people and a not in hard: hard_immediate[c]+=1
            if c in '疼愛' and a in pron and b in pron: triad[a+c+b]+=1
    valid=[c for c in after if c not in '~愛' and len(after[c])>=k]
    byside=[]; n=len(valid)
    for seq,which in ((before,'before'),(after,'after')):
        ref={g:x/len(seq['愛']) for g,x in Counter(seq['愛']).items()}
        scores={c:diverg(seq[c],ref,k) for c in valid}
        order=sorted(valid,key=scores.get); indices={c:i for i,c in enumerate(order,1)}
        byside.append((scores,indices))
        say(name,which,'rank',indices['疼'],'of',n,'JS',f"{scores['疼']:.6f}",'top 5%?',indices['疼']<=.05*n)
    values={}; primary=[]; immediate=[]; strict=[]
    t_pass=[0,0,0]
    for c in valid+['愛']:
        a,b=Counter(before[c]),Counter(after[c]); prev,nxt=a.total(),b.total()
        pr=sum(a[g] for g in pron);bd=sum(a[g] for g in body);pers=sum(b[g] for g in people)
        ok,pain,other=counts[c]; assert ok+pain+other==nxt
        if c in '疼愛尋給喚教':
            say(name,c,'wrote',prev,'in',poemcounts[c], 'poems, nonfinal',nxt,'CHERISH/ACHE/UNCLEAR',ok,pain,other, f'{ok/nxt:.1%} {pain/nxt:.1%} {other/nxt:.1%}', 'pron',f'{pr}/{prev} {pr/prev:.1%}', 'body',f'{bd}/{prev} {bd/prev:.1%}','心',a['心'],'你',f"{b['你']}/{nxt} {b['你']/nxt:.1%}",'person',f'{pers}/{nxt} {pers/nxt:.1%}')
        if c=='愛': continue
        (js1,r1),(js2,r2)=byside; t1=3*ok>=2*nxt;t2=pr>=3*max(.5,bd);t3=max(r1[c],r2[c])<=.05*n
        for ind,v in enumerate([t1,t2,t3]): t_pass[ind]+=int(v)
        if t2 and t3:
            if t1:primary.append(c)
            if 3*pers>=2*nxt:immediate.append(c)
            if 3*hard_immediate[c]>=2*nxt:strict.append(c)
        values[glyph(c)]=(prev,nxt,js1[c],r1[c],js2[c],r2[c],pr,bd,pers,ok,pain,other,int(t1),int(t2),int(t3))
    say(name,'T1/T2/T3 clearances',t_pass,'of',n,'all',''.join(primary),'immediate-person',''.join(immediate),'retaining hard exception',''.join(strict))
    assert '疼' in primary
    if not first:
        say(name,'body background',f'{sum(len([x for x in w[:-1] if x in body]) for w in poems)/(len(poems)*80):.3%}','我疼你',triad['我疼你'],'頭疼',sum(w.count('頭疼') for w in poems))
        assert all(f'{key}:{count}' in (R/('analysis-'+arm+'.txt')).read_text() for key,count in triad.items())
        hist=[Counter(s[c]) for c in '疼愛' for s in [before,after]]
        bucket={glyph(c):[int(x[c]) for x in hist] for c in set().union(*hist)}
        tab=readtab(arm+'-neighbors.tsv'); assert len(tab)==384
        for row in tab:
            key=row.pop('char'); assert list(map(int,row.values()))==bucket.pop(key,[0]*4)
        assert not bucket
    rows=readtab(name+'-ranks.tsv'); assert len(rows)==n
    worst=0.
    for row in rows:
        c=row.pop('token'); a=values.pop(c); b=list(row.values()); assert len(a)==len(b)
        for i,(x,y) in enumerate(zip(a,b)):
            if i in (2,4):worst=max(worst,abs(x-float(y)))
            else:assert x==int(y),(c,i,x,y)
    assert not values and worst<1e-11
    say(name,'checked all counts, scores and rank fields; max JS difference',worst)

def pairs(poems,seed):
    # Direct draws of whole rows; same resampling stream as target, no weight matrix.
    per=th.tensor([(w[:-1].count('疼'),w.count('疼你'),w[:-1].count('愛'),w.count('愛你')) for w in poems],dtype=th.int32)
    def delta(X):
        n,t,m,a=X.double().unbind(-1)
        return 100*(t/n-a/m)
    size=len(poems); gen=th.Generator().manual_seed(seed)
    samples=[]
    for _ in range(100):
        idx=th.randint(size,(20,size),generator=gen)
        samples.extend(delta(per[idx].sum(1)).tolist())
    low,*_,high=statistics.quantiles(samples,n=20,method='inclusive')
    p=delta(per.sum(0)); n,t,m,a=per.sum(0).tolist()
    say('paired bootstrap',len(samples),'seed',seed, '你 ratio',f'{(t/n)/(a/m):.3f}', 'gap',f'{p:+.2f}',f'90% CI [{low:+.2f}, {high:+.2f}] margin (-10,+10)')
    assert low>-10 and high<10
    return f'{p:+.2f} 90% CI [{low:+.2f}, {high:+.2f}]'

def run():
    for arm,seed in [('anchor',202612250),('fresh',17260301)]:
        with gzip.open(R/(arm+'.jsonl.gz'),'rt',encoding='utf8') as f: poems=[json.loads(x) for x in f]
        assert len(poems)==20000 and all(w[0]=='~' and len(w)==81 and '＊' not in w for w in poems)
        for first in [False,True]: ranks(poems,arm,first)
        assert pairs(poems,seed) in (R/('analysis-'+arm+'.txt')).read_text()
    say('INDEPENDENT CORPUS CHECKS PASS')

if __name__=='__main__':
    try:run()
    except Exception:
        say(traceback.format_exc()); raise
