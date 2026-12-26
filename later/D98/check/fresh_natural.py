"""D98-v session B: rebuild from stock text. No imports from D98 or session A."""
import sys
sys.dont_write_bytecode=True
import re, gzip, json, hashlib, random, math, time, os
from collections import defaultdict,Counter
from array import array
from pathlib import Path
from itertools import pairwise
from statistics import mean,stdev
root=Path('../20261225-burn-D98'); archive=Path('../20261225-wave7-D53/poems.jsonl.gz')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
txt=(root/'output.txt').read_text()
first=53000001
breaks=re.compile('[。？，！~\n]')
Q='嗎呢誰'; forbidden=set('嗎呢誰何怎麼哪'); stop=set('嗎呢吧啊呀啦嘛麼誰的了也我吾你妳汝君她他們')
def split(t):
    start=0; opened=True; question_seen=False
    for m in breaks.finditer(t):
        j=m.start(); w=t[start:j].replace(' ',''); end=t[j]
        if w:
            yield w,end,j,opened,question_seen
            opened=False
        if end=='~': opened=True
        if end=='？':question_seen=True
        start=j+1

def flags(source,tar,sign):
    q=tar[-1] in Q; speaker='我' in tar
    shared= (sign=='。' and forbidden.isdisjoint(tar) and tar!=source and bool((set(tar)&set(source))-stop))
    return q,q and tar!=source,speaker,shared,shared and speaker,sign=='？'

def rows(arm):return list(map(json.loads,(root/('pairs-'+arm+'.jsonl')).read_text().splitlines()))

def natural():
    start=time.time(); print('D98-v SESSION B / independent natural recount',sha(Path('PREREG.md')),time.ctime(),flush=True)
    print('D53 archive',sha(archive)); assert sha(archive) in txt
    with gzip.open(archive,'rt') as fin: poems=list(map(json.loads,fin))
    n=len(poems); assert n==290000 and all(len(p)==81 and p[0]=='~' for p in poems)
    print('stock',n,'seeds',first,first+n-1,'draws',len(poems[0])-1)
    stemset={w[:-1] for t in poems if '嗎' in t for w,sg,*_ in split(t) if w.endswith('嗎') and sg=='？' and len(w)>1}
    exact=defaultdict(lambda:[0]*4)
    c=Counter(); cs=Counter(); follow=defaultdict(Counter); ex=None
    cells=defaultdict(lambda:[array('I'),array('I'),array('I'),array('I')]); pools={'U':[],'S':[]}
    eligible=0; qpoems=0
    for k,t in enumerate(poems):
        seq=list(split(t)); seen=set(); qpm=False
        for i,(w,sg,j,opened,history) in enumerate(seq):
            q=w[-1] in Q
            if not q and (sg=='？' or not forbidden.isdisjoint(w)): continue
            you='你' in w or '妳' in w; me='我' in w
            if q:
                qpm=True; c[w[-1]]+=1; cs[w[-1]]+=(sg=='？')
            key='U' if q else 'S'
            if key not in seen and you and not me and sg==('？' if q else '。') and t[j-1]!=' ':
                seen.add(key); pools[key].append((k+first,j,w))
            if i==len(seq)-1: continue
            v,b,*_=seq[i+1]; y=flags(w,v,b); z=set(w)-stop
            if q:
                eligible+=1; follow[w[-1]][v+b]+=1
                if w[-1]=='嗎' and y[1] and not ex: ex=(first+k,w+sg+v+b)
            if sg=='？' and w.endswith('嗎') and len(w)>1:
                r=exact[w[:-1]]; r[0]+=1;r[1]+=int(y[1])
            if sg=='。' and not q and w in stemset:
                r=exact[w];r[2]+=1;r[3]+=int(y[1])
            stratum=(min(len(w),6),min(len(z),3),you,me,opened,(j>27)+(j>54),history,sg if sg not in '。？！' else '*')
            code=(k<<6) | (y[0]<<0) | (y[1]<<1) | (y[2]<<2) | (y[3]<<3) | (y[4]<<4) | (y[5]<<5)
            cells[stratum][Q.index(w[-1])+1 if q else 0].append(code)
        qpoems+=int(qpm)
    print('Q',sum(c.values()),'poems',qpoems,'with complete next',eligible)
    assert f'anyQ poems {qpoems} Q lines {sum(c.values())}' in txt
    for mark in Q:
        top=follow[mark].most_common(1)[0]; rate=100*cs[mark]/c[mark]
        print(mark,c[mark],cs[mark],f'{rate:.3f}%',top)
        assert f'{mark} sign_？ {rate:.3f}%' in txt and f'raw most common {mark}-> [{top!r}' in txt
    print('First different after 嗎',ex);assert str(ex[0])+' '+repr(ex[1]) in txt
    rng=random.Random(98025); used=set()
    for key,ct in [('U',4096),('S',2048)]:
        pick=rng.sample([a for a in pools[key] if a[0] not in used],ct); used.update(a[0] for a in pick)
        assert len(used)==(4096 if key=='U' else 6144)
        expected=sorted(pick,key=lambda a:a[1]);got=rows(key)
        assert expected==[(d['seed'],d['position'],d['source']) for d in got]
        assert all(d['prefix']==poems[d['seed']-first][:d['position']] for d in got)
        print(key,'pool',len(pools[key]),'paired prefix+sampling+order identical',len(got),'final',Counter(d['source'][-1] for d in got).most_common(3))
    del pools,poems
    good=[r for r in exact.values() if r[0] and r[2]>=10]; nstem=sum(r[0] for r in good)
    a=sum(r[1] for r in good)/nstem; b=math.fsum(r[0]*r[3]/r[2] for r in good)/nstem
    print('sameStem',nstem,len(good),f'{a*100:.3f}% {b*100:.3f}%');assert f'sameStem嗎？vs。 diffQ Q={100*a:.3f}% S={100*b:.3f}%' in txt
    del exact,stemset
    valid={k:v for k,v in cells.items() if len(v[0])>=10 and any(v[1:])}
    nt=sum(len(t) for v in valid.values() for t in v[1:]); ns=sum(len(v[0]) for v in valid.values());cov=nt/eligible
    print('kept',nt,f'{100*cov:.3f}%','controls',ns,'cells',len(valid),'threshold',10)
    assert f'MATCH pooled: eligible_Q={eligible} kept_Q={nt} coverage={cov*100:.3f}% S={ns} cells={len(valid)}' in txt
    labels=('Q','diffQ','我','uptake','Iuptake','qsign')
    # Sum first then estimate stratum means. Bits stand for only the six outcomes being checked.
    sums={}
    for k,v in valid.items():
        sums[k]=[]
        for a in v:
            ctr=Counter(x&63 for x in a)
            sums[k].append([sum(m for x,m in ctr.items() if x&(1<<b)) for b in range(6)])
    result={}; which={'pooled':lambda k:True,'U':lambda k:k[2] and not k[3],'N':lambda k:not(k[2] or k[3]),'content':lambda k:k[1]>0}
    for grp in (*which,*Q):
        ids=[Q.index(grp)+1] if grp in Q else [1,2,3]
        ks=[k for k in valid if grp in Q or which[grp](k)]
        per={k:sum(len(valid[k][i]) for i in ids) for k in ks}; total=sum(per.values())
        for ix,lab in enumerate(labels):
            if grp in Q and lab!='diffQ':continue
            qa=sum(sums[k][i][ix] for k in ks for i in ids)/total
            sa=math.fsum(per[k]*sums[k][0][ix]/len(valid[k][0]) for k in ks)/total
            phrase=f'{grp} {lab} Q={100*qa:.3f}% S={100*sa:.3f}% delta_pp {100*(qa-sa):+.3f}'; print(phrase,f'ratio={qa/sa:.3f}'); assert phrase in txt
            result[grp,lab]=(qa,sa)
    # Build clustered estimating equations for the tests. The control mean in the numerator
    # depends on stratum question frequency as well as on control observations.
    influence={};est={}; control=0; rnd=random.Random(980238)
    for name,grp,ix,mult in [('A','pooled',1,2),('U','U',2,1),('N','N',2,1)]:
        vct=[0.0]*n; qa,sa=result[grp,labels[ix]]; base=qa-mult*sa; norm=0
        for k,(ctrl,*qsets) in valid.items():
            if not which[grp](k):continue
            m=sum(map(len,qsets));norm+=m; p=sums[k][0][ix]/len(ctrl); adjust=base+mult*p; scale=mult*m/len(ctrl)
            for part in qsets:
                for z in part: vct[z>>6]+=((z>>ix)&1)-adjust
            for z in ctrl:vct[z>>6]-=scale*(((z>>ix)&1)-p)
            if name=='A':
                # Diagnostic unrelated control: scramble successor diffQ indicator within cell.
                mix=bytearray((z>>1)&1 for group in [ctrl,*qsets] for z in group);rnd.shuffle(mix)
                control+=sum(mix[:m])-scale*sum(mix[m:])
        influence[name]=[x/norm for x in vct];est[name]=base
        if name=='A':print('post hoc shuffled diffQ minus twice S',f'{100*control/norm:+.3f} pp')
    influence['U-N']=[u-v for u,v in zip(influence['U'],influence['N'])]; est['U-N']=est['U']-est['N']
    passes={}
    for name,z in influence.items():
        assert abs(math.fsum(z))<1e-9
        e=math.sqrt(n/(n-1)*math.fsum(v*v for v in z)); lo=est[name]-1.96*e
        key=f'{100*est[name]:+.3f} [{100*lo:+.3f}, {100*(est[name]+1.96*e):+.3f}]'
        print('clustered',name,key,f'SE_pp={100*e:.4f} approxMDE80_pp={280*e:.4f}');assert key in txt
        passes[name]=lo>(.03 if name=='U' else 0)
    print('rederived A',passes['A'],'B',passes['U'] and passes['U-N'],'adequate coverage',cov>=.70,'natural PASS seconds',round(time.time()-start,2),flush=True)

if __name__=='__main__':
    with open('fresh_natural.txt','w',buffering=1) as outf:
        sys.stdout=outf
        natural()
