"""Validate isolated sheets, raw returns and text joins; no reader invocation."""
from design import *
from math import comb
from collections import Counter

def numkey(path):return int(re.search(r'(\d+)\.txt$',path.name)[1])

def answers(base,folders):
    files=[]
    for t,name in folders.items():
        d=base/name;pages=sorted(d.glob('page*.txt'),key=numkey)
        assert pages and list(map(numkey,pages))==list(range(1,len(pages)+1))
        for p in pages:files.append(d/('answers%d.txt'%numkey(p)))
    return files

def read_by_text(base,folders,panel,with_answers=True,*,join=True):
    # D185-v: validate raw returns one sheet at a time without making a
    # cross-sheet record until after the raw-answer manifest is locked.
    keys={x['text'] for x in panel};assert len(keys)==len(panel)
    result={s:{} for s in keys} if join and with_answers else None
    for t,d in folders.items():
        seen=set();sn=0
        for p in sorted((base/d).glob('page*.txt'),key=numkey):
            lines=p.read_text().splitlines()
            returns=[s for s in p.with_name(f'answers{numkey(p)}.txt').read_text().splitlines() if s.strip()] if with_answers else [None]*len(lines)
            for line,ans in zip(lines,returns,strict=True):
                serial,text,*extra=line.split('\t');sn+=1
                assert serial==f'{sn:03}' and text in keys and text not in seen;seen.add(text)
                focus=''.join(c for c in text if c in L)
                if t=='r':assert extra==[focus] and focus
                if t=='o':assert len(extra)==1 and sorted(extra[0].split(' / '))==sorted(OBJECT.values())
                if t=='s':assert not extra
                if not with_answers:continue
                num,align,code=ans.split();assert num==serial and align==(focus if t=='r' else text[:2]),(p,num,align)
                if t=='r':assert len(code)==len(focus) and set(code)<=set('NPAO')
                if t=='o':assert code in OBJECT.values()
                if t=='s':assert code in ['0','1','2']
                if result is not None:result[text][t]=(num,code)
        assert seen==keys
    if result is None:return
    out=[]
    for v in panel:
        text=v['text'];f=''.join(c for c in text if c in L)
        (r,codes),(o,pick),(s,grade)=[result[text][t] for t in 'ros']
        g=''.join(c for c in f if c in M);assert (g or '-')==v['g']
        roles=''.join(k for c,k in zip(f,codes,strict=True) if c in M)
        item=dict(v,r=r,o=o,s=s,codes=codes,roles=roles,choice=pick,grade=int(grade),ready=grade=='2')
        item['side']=next((i for i,c in enumerate(g) if OBJECT[c]==pick),-1)
        item['winner']=roles[item['side']] if item['side']>=0 else 'none' if pick=='None' else 'other'
        out.append(item)
    return out

def one(vs,cal):
    # NP on the left, PN on the right. Maximizing cardinality then minimizing L1 cost:
    # crossing two edges cannot help when the caliper is common and scores sorted.
    x=[a for a in vs if a['roles']=='NP'];y=[a for a in vs if a['roles']=='PN']
    row=[(0,0.,())]*(len(y)+1)
    for a in x:
        new=[(0,0.,())]
        for j,b in enumerate(y):
            opt=min(row[j+1],new[j]);gap=abs(a['lp']-b['lp'])
            if gap<=cal:
                n,d,ids=row[j];opt=min(opt,(n-1,d+gap,ids+((a['id'],b['id']),)))
            new.append(opt)
        row=new
    return row[-1][2]

def match(rows,cal=CAL,shape=False):
    ids={a['id']:a for a in rows};pairs=[]
    for k,vs in bins(rows,shape):
        for i,j in one(vs,cal):
            a,b=ids[i],ids[j];assert a['roles']=='NP' and b['roles']=='PN' and compatible(a,b,cal)
            assert not shape or len(a['x'])==len(b['x']);pairs.append((a,b))
    assert len({v['seed'] for e in pairs for v in e})==len(pairs)*2
    return pairs

def pval(a,b):return min(1.,2*sum(comb(a+b,i) for i in range(min(a,b)+1))/2**(a+b))

def power(n,win,loss):
    return sum(comb(n,a)*comb(n-a,b)*win**a*loss**b*(1-win-loss)**(n-a-b) for a in range(n+1) for b in range(n-a+1) if 5*(a-b)>=n and pval(a,b)<.05)

def controls(rows):
    pos=[v for v in rows if v['arm']=='pos' and v['roles']=='P'];neg=[v for v in rows if v['arm']=='neg']
    ok=sum(v['choice']==OBJECT[v['g']] for v in pos);none=sum(v['choice']=='None' for v in neg)
    types=len(set(x['g'] for x in pos));valid=len(pos)>=20 and len(neg)>=20 and types>=2 and ok*4>=len(pos)*3 and none*10>=7*len(neg)
    return valid,f'physical recovery {ok}/{len(pos)}, motifs {types}, negative None {none}/{len(neg)}, control gate {valid}'

def choices(vs,freq):
    # Within matched pairs a glyph's frequency is exactly constant across partners.
    c=Counter(v['winner'] for v in vs);n=len(vs)
    early=sum(v['side']==0 for v in vs);freqwin=sum(v['choice']==OBJECT[max(v['g'],key=freq.get)] for v in vs)
    return f'n={n} first={early} frequent={freqwin} image={c["P"]} name={c["N"]} none={c["none"]} other={c["other"]} ready={sum(v["ready"] for v in vs)}'

def switch(pairs,valid):
    n=len(pairs);a=sum(v['winner']==w['winner']=='P' for v,w in pairs);b=sum(v['winner']==w['winner']=='N' for v,w in pairs)
    fixed=sum(v['side']==w['side']>=0 for v,w in pairs)
    assert all(v['g']==w['g'] and v['roles']=='NP' and w['roles']=='PN' for v,w in pairs)
    assert all((v['side']>=0 and w['side']>=0 and v['side']!=w['side'])==(v['winner']==w['winner'] and v['winner'] in ['N','P']) for v,w in pairs)
    gap=max((abs(v['lp']-w['lp']) for v,w in pairs),default=None)
    p=pval(a,b);net=f'{100*(a-b)/n:+.2f}' if n else 'NA'
    if not valid:result='UNINTERPRETABLE'
    elif n<NMIN:result='COVERAGE LIMIT'
    elif p<.05 and 5*abs(a-b)>=n:result='IMAGE' if a>b else 'NAME'
    else:result='UNRESOLVED'
    return result,f'pairs={n} image switches={a} name switches={b} fixed motif={fixed} off-menu-pair or None={n-a-b-fixed} net pp={net} exact p={p:.9g} max gap={gap}'

def fresh(rows,freq,log):
    valid,msg=controls(rows);log('Calibration',msg)
    vs=[v for v in rows if v['arm']=='test']
    log('New panel roles',sorted(Counter(v['roles'] for v in vs).items()))
    for sf in ('E','B'):
        sub=[v for v in vs if v['suffix']==sf]
        log(sf,'all',len(sub),'any ambiguous',sum('A' in v['roles'] for v in sub),'any other',sum('O' in v['roles'] for v in sub),'clear mixed',sum(v['roles'] in ('NP','PN') for v in sub))
        log('Grades across all',sf,sorted(Counter(v['grade'] for v in sub).items()))
    ledger=[]
    for name,cal,shape in [('main',CAL,False),('tight',.075,False),('clause-lengths',CAL,True)]:
        pairs=match(vs,cal,shape)
        for x,y in pairs:ledger.append(dict(design=name,NP=x['id'],PN=y['id'],g=x['g'],h=x['h'],suffix=x['suffix'],gap=abs(x['lp']-y['lp']),NP_choice=x['choice'],PN_choice=y['choice'],NP_grade=x['grade'],PN_grade=y['grade']))
        for label,sub in [('pooled',pairs),('E',[e for e in pairs if e[0]['suffix']=='E']),('B',[e for e in pairs if e[0]['suffix']=='B']),('both_ready',[(x,y) for x,y in pairs if x['ready'] and y['ready']])]:
            verdict,msg=switch(sub,valid);log(name,label,msg,verdict if name=='main' and label=='pooled' else 'descriptive only')
            for idx,k in enumerate(['NP','PN']):log(name,label,k,choices([e[idx] for e in sub],freq))
        if name=='main':
            for g in PAIRS:log('ordered',g,switch([(a,b) for a,b in pairs if a['g']==g],valid)[1])
    static('fresh-matches.tsv',tsv(ledger,'design NP PN g h suffix gap NP_choice PN_choice NP_grade PN_grade'.split()))
    static('fresh-items.json',textjson(rows))
