"""Independent full archive recount, exact strata and whole-poem influence functions."""
import sys
sys.dont_write_bytecode=True
from checks import *
from array import array
from collections import defaultdict,Counter
from math import fsum,sqrt
import random,gzip

m=model()
print('D98-v 2026-12-25 archive',sha(archive));assert sha(archive) in log
with gzip.open(archive,'rt') as f: poems=list(map(json.loads,f))
N=len(poems);start=53000001
assert N==290000 and all(len(t)==81 and t[0]=='~' for t in poems)
assert set(''.join(poems))<=set(m.vocab)-{'＊'}
for i in range(10):
    j=i*(N-1)//9
    assert poems[j]==m.generate('~',80,temperature=.85,seed=start+j)
assert (orig/'poem.txt').read_text()==m.generate('~',80,temperature=.85,seed=20261225)
tick('stock archive',N,'bare ~, 80 draws T=0.85, replay 10 of 10 plus ritual seed=20261225 OK')
assert [(x,y) for x,y,*_ in lines('~ 你問誰？  ~我也 來。\n我？ 你呢')]==[('你問誰','？'),('我也來','。'),('我','？')]
assert endpoint('你還在嗎',' ~ ~我也在。')[4] and not any(endpoint('愛','~  你 愛我'))
# Keep exact-stem statistics separately. No dependence on matched cells.
stems=set()
for t in poems:
    if '嗎' in t:
        for w,d,*_ in lines(t):
            if len(w)>1 and d=='？' and w.endswith('嗎'):stems.add(w[:-1])
stemd={k:[0]*4 for k in stems}
class Cell:
    __slots__='stats','infl'
    def __init__(self):
        self.stats=[[0]*7 for _ in range(4)]
        self.infl=[array('I'),array('I')]
    def add(self,p,arm,a,b,d):
        q,diff,me,up,iu,mark=metrics(a,b,d)
        rr=self.stats[arm]
        rr[0]+=1;rr[1]+=q;rr[2]+=diff;rr[3]+=me;rr[4]+=up;rr[5]+=iu;rr[6]+=mark
        self.infl[bool(arm)].append(4*p+2*diff+me)
        return diff
C=defaultdict(Cell); total=Counter(); signs=Counter(); eligible=Counter(); raw=defaultdict(Counter)
firstexample=None; pool={'U':[],'S':[]}; dropped=Counter(); no_future=Counter()
for pid,t in enumerate(poems):
    ls=list(lines(t)); seen=set(); plain=set()
    for k,(w,d,j,fresh,hist,left) in enumerate(ls):
        qt=letters.find(w[-1])+1
        if not qt and (d=='？' or not ban.isdisjoint(w)):continue
        you='你' in w or '妳' in w; me='我' in w
        total[qt]+=1;signs[qt,d]+=1
        if you and not me and d==('？' if qt else '。'):
            grp='U' if qt else 'S'
            if grp not in plain and t[j-1]==' ': dropped[grp]+=1
            plain.add(grp)
            if grp not in seen and t[j-1]!=' ':
                pool[grp].append((pid+start,j,w));seen.add(grp)
                no_future[grp]+=k+1==len(ls)
        if k+1>=len(ls):continue
        b,e=ls[k+1][:2];eligible[qt]+=1
        key=(min(6,len(w)),min(3,len(set(w)-stop)),you,me,fresh,(j>27)+(j>54),hist,'P' if d in '。？！' else d)
        diff=C[key].add(pid,qt,w,b,e)
        if qt:raw[qt][b+e]+=1
        if qt==1 and diff and firstexample is None:firstexample=(pid+start,t[left:ls[k+1][2]+1])
        if qt==1 and d=='？' and len(w)>1:
            r=stemd[w[:-1]];r[0]+=1;r[1]+=diff
        if not qt and d=='。' and w in stems:
            r=stemd[w];r[2]+=1;r[3]+=diff
    if (pid+1)%100000==0:tick('parsed',pid+1)
tick('complete Q',sum(total[r] for r in (1,2,3)),'with successor',sum(eligible[r] for r in (1,2,3)), 'first different 嗎',firstexample)
assert str(firstexample[0])+' '+repr(firstexample[1]) in log
for r,l in enumerate(letters,1):
    pct=100*signs[r,'？']/total[r];top=raw[r].most_common(1)[0]
    print(l,total[r],signs[r,'？'],f'{pct:.3f}%',top)
    assert f'{l} sign_？ {pct:.3f}%' in log and f'raw most common {l}-> [{top}' in log
print('first addressed source pools', {k:len(v) for k,v in pool.items()},'potential first dropped by adjacency',dropped,'without complete successor included',no_future)
g=random.Random(98025); used=set()
for typ,n in [('U',4096),('S',2048)]:
    sel=sorted(g.sample([x for x in pool[typ] if x[0] not in used],n),key=lambda x:x[1])
    saved=rows(typ); assert len(saved)==n and len({x[0] for x in sel})==n
    assert all((d['seed'],d['position'],d['source'])==s and poems[s[0]-start][:s[1]]==d['prefix'] for s,d in zip(sel,saved))
    used.update(x[0] for x in sel);print(typ,n,'all prefixes and selection order verified; no poem overlap, no outcome filter')

def strata(label):
    for k,c in C.items():
        if label=='content' and k[1]==0:continue
        if label in ('U','N') and (k[3] or k[2]!=(label=='U')):continue
        if label in letters: q=c.stats[1+letters.index(label)]
        else:q=list(map(sum,zip(*c.stats[1:])))
        if q[0] and c.stats[0][0]>=10:yield c,q,c.stats[0]

def se(vec):
    assert abs(fsum(vec))<1e-8
    return sqrt(fsum(i*i for i in vec)*N/(N-1))

def run(label):
    strata_list=list(strata(label)); nq=sum(q[0] for c,q,s in strata_list);ns=sum(s[0] for c,q,s in strata_list)
    print(label,'q',nq,'s',ns,'cells',len(strata_list))
    assert f'kept_Q={nq} ' in log and f'S={ns} cells={len(strata_list)}' in log
    if label=='pooled': print('coverage %.3f%%'%(100*nq/sum(eligible[r] for r in (1,2,3))))
    for z,feature in enumerate(('Q','diffQ','我','uptake','Iuptake','qsign'),1):
        a=sum(q[z] for c,q,s in strata_list)/nq
        b=fsum(q[0]*s[z]/s[0] for c,q,s in strata_list)/nq
        audit=f'{label} {feature} Q={100*a:.3f}% S={100*b:.3f}%'
        print(audit,f'ratio={a/b:.3f}');assert audit in log and f'ratio={a/b:.3f}' in next(x for x in log.splitlines() if x.startswith(audit))
    if label not in ('pooled','U','N'):return
    col,bit,mult=(2,2,2) if label=='pooled' else (3,1,1)
    # Direct derivative of the contrast sum_h [Q_success_h - mult * Q_count_h * S_mean_h]/Nq.
    effect=fsum(q[col]-mult*q[0]*s[col]/s[0] for c,q,s in strata_list)/nq
    infl=[0.]*N
    for c,q,s in strata_list:
        m0=s[col]/s[0]; wt=-mult*q[0]/s[0]/nq
        for x in c.infl[0]:infl[x//4]+=wt*(bool(x&bit)-m0)
        for x in c.infl[1]:infl[x//4]+=(bool(x&bit)-mult*m0-effect)/nq
    err=se(infl);print('cluster IF',label,ci(effect,err),'SE_pp %.5f MDE80_pp %.5f'%(100*err,280*err));assert ci(effect,err) in log
    return effect,infl
A,ai=run('pooled');u,ui=run('U');n,ni=run('N'); bd=se([i-j for i,j in zip(ui,ni)])
print('A',A-1.96*se(ai)>0,'U-N',ci(u-n,bd),'B',u-1.96*se(ui)>.03 and u-n-1.96*bd>0)
assert ci(u-n,bd) in log
for lab in ('content',*letters):run(lab)
supported=[v for v in stemd.values() if v[0] and v[2]>=10]; nn=sum(v[0] for v in supported)
ss=f'sameStem嗎？vs。 diffQ Q={100*sum(v[1] for v in supported)/nn:.3f}% S={100*fsum(v[0]*v[3]/v[2] for v in supported)/nn:.3f}%'
print(ss,'n',nn,'cells',len(supported));assert ss in log
gate('END'); tick('FULL NATURAL + COHORT AUDIT PASS')
